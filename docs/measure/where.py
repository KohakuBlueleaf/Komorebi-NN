"""Where one card's time goes in a step of the models of models.py: by kernel family,
and by the calls that take most of it. It needs the library that notes when each command
begins and ends, which timeline.py makes in FOLDER:

    python docs/measure/timeline.py prepare FOLDER             (no card; some minutes)
    python docs/measure/where.py FOLDER unet vae vit32 dit     (one card)

Writes FOLDER/where-<model>.txt. While several commands run beside each other, each is
given an equal share of the time, so that the parts add up to the step."""

import argparse
import collections
import ctypes
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from timeline import DONE_AT, NOTES, NOTES_AT, TICKS, kernels, opened, started  # noqa: E402  # noqa: E402

FAMILIES = {
    "copy": "move",
    "blocks": "move",
    "uneven_blocks": "move",
    "recode": "move",
    "pull": "move",
    "send": "exchange",
    "attention_backward": "attention",
    "attention_long_backward": "attention",
    "reduce_tiles": "reduce",
    "scatter_images": "scatter",
    "normalize_backward": "normalize",
    "normalize_groups": "normalize",
    "normalize_groups_backward": "normalize",
    "window": "move",  # an image made larger, in these models
    "lookup": "scatter",
}


def shares(begun, ended):
    """Each command's share of the time, and the time in which none ran."""
    order = np.argsort(np.concatenate([begun, ended]), kind="stable")
    times = np.concatenate([begun, ended])[order]
    count, running = len(begun), set()
    share, idle = np.zeros(count), 0.0
    for place, at, until in zip(order, times, [*times[1:], times[-1]], strict=True):
        if place < count:
            running.add(place)
        else:
            running.discard(place - count)
        if not running:
            idle += until - at
        for one in running:
            share[one] += (until - at) / len(running)
    return share, idle


def called(func, args):
    """An operator and the shapes of its tensors, as one line."""
    import torch  # noqa: PLC0415

    shapes = [list(x.shape) for x in args if isinstance(x, torch.Tensor)]
    name = re.sub(r"^_+|_overrideable$|^native_", "", func.overloadpacket.__name__)
    return name + " " + ", ".join(" x ".join(map(str, s)) or "1" for s in shapes)


def main():
    """Runs each model and writes its two tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--sdxl", default="KBlueLeaf/Kohaku-XL-Zeta")
    args = parser.parse_args()
    folder = args.folder.resolve()
    noting, places = opened(folder)
    import models  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC0415

    import komorebi_nn  # noqa: PLC0415

    args.device, args.compile = "tt", False
    channel = places[0][6]
    done = ctypes.c_uint32.from_address(channel + DONE_AT)
    notes = (ctypes.c_uint32 * (4 * NOTES)).from_address(channel + NOTES_AT)
    notes = np.ctypeslib.as_array(notes).reshape(-1, 4)
    queue = sys.modules["komorebi_nn.device"]._open
    kinds = {queue.kernel(k) & 0xFF: k for k in kernels()}
    ctypes.c_void_p.in_dll(noting, "done").value = channel + DONE_AT
    count_of = ctypes.c_int.in_dll(noting, "given")

    def given(name):  # given.c's numbers, of the calls since count_of was 0
        kept = (ctypes.c_uint32 * (1 << 17)).in_dll(noting, f"given_{name}")
        return np.ctypeslib.as_array(kept)[: count_of.value]

    class Named(TorchDispatchMode):
        """Notes which operator gave each command."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            komorebi_nn.synchronize()
            before = done.value
            out = func(*args, **(kwargs or {}))
            komorebi_nn.synchronize()
            names.extend([called(func, args)] * (done.value - before))
            return out

    for name in args.names:
        make, batch, trains = models.MODELS[name]
        torch.manual_seed(0)
        step, names = make(batch)(args, torch.bfloat16), []
        with torch.set_grad_enabled(trains):
            for _ in range(4):
                step()
            with Named():
                step()
            komorebi_nn.synchronize()
            first, count_of.value = done.value, 0
            step()
            komorebi_nn.synchronize()
        numbers = np.arange(first + 1, done.value + 1)
        rows = notes[numbers % NOTES].copy()
        if not np.array_equal(rows[:, 0], numbers) or len(rows) != len(names):
            raise SystemExit(f"{name}: {len(rows)} notes for {len(names)} commands")
        # from the first command's begin; the card's counter may wrap
        begun = (rows[:, 2] - rows[0, 2]).astype(np.int32) / TICKS
        ended = (rows[:, 3] - rows[0, 2]).astype(np.int32) / TICKS
        if not np.array_equal(given("call"), numbers):
            raise SystemExit(f"{name}: {count_of.value} calls given")
        begun = started(begun, ended, given("group"))
        share, idle = shares(begun, ended)
        family, call = collections.Counter(), collections.Counter()
        count, often = collections.Counter(), collections.Counter(names)
        within = {}  # a call's time by family
        for of, by, part in zip(rows[:, 1], names, share, strict=True):
            kind = kinds.get(int(of) & 0xFF, "pull")
            kind = FAMILIES.get(kind, kind)
            family[kind] += part
            count[kind] += 1
            call[by] += part
            within.setdefault(by, collections.Counter())[kind] += part
        whole = share.sum() + idle
        lines = [f"step\t{whole / 1e3:.2f}\t{len(rows)}"]
        lines += [f"{f}\t{t / 1e3:.2f}\t{count[f]}" for f, t in family.most_common()]
        lines += [f"nothing runs\t{idle / 1e3:.2f}\t0", ""]
        for c, t in call.most_common(12):
            most = within[c].most_common(1)[0][0]
            lines.append(f"{t / 1e3:.2f}\t{often[c]}\t{most}\t{c}")
        (folder / f"where-{name}.txt").write_text("\n".join(lines) + "\n")
        print(name, *lines, sep="\n", flush=True)
        del step
    komorebi_nn.close()


if __name__ == "__main__":
    main()
