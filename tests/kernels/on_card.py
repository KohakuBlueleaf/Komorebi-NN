"""The part of a kernel test that holds a card: sends an image of its memory, runs the
commands of commands.npz in order and saves the image after them (card.py)."""

import itertools
import json
import sys
import time
from pathlib import Path

import komorebi as km
import numpy as np

from komorebi_nn.kernels.local import Local, with_rare_steps
from komorebi_nn.session import KERNELS

NAMES = (
    "copy",
    "blocks",
    "uneven_blocks",
    "map",
    "reduce",
    "normalize",
    "reduce_tiles",
)
HANDLERS = {n: getattr(Local, k) for n, k in enumerate(KERNELS) if k in NAMES}
PAGES = 26  # nn::plan::Kernel::move_pages, which the device tells `map` of by args[1]


def tell_base(kept):
    """The bank address a session gives the arena, into the file `kept`."""
    with km.Session() as session:
        kept.write_text(hex(session.empty((8, 1024), "uint32").address))


def main():
    if sys.argv[1] == "--base":
        tell_base(Path(sys.argv[2]))
        return
    folder, base, repeat = Path(sys.argv[1]), int(sys.argv[2], 0), int(sys.argv[3])
    image = np.load(folder / "before.npy")
    listed = np.load(folder / "commands.npz")
    calls, sizes, blocks = (listed[name] for name in ("call", "sizes", "blocks"))
    marks = [("open", time.time())]
    us, failed = [], {}
    with km.Session(log=lambda line: print(line, flush=True)) as session:
        arena = session.empty(image.shape, "uint32")
        if arena.address != base:
            (folder.parent / "base.txt").write_text(hex(arena.address))
            sys.exit(
                f"the arena is at {arena.address:#x}, not {base:#x}; it is now kept: "
                "run the test again, without NN_TEST_BASE"
            )
        marks.append(("send", time.time()))
        arena.write(image)
        marks.append(("load", time.time()))
        made = with_rare_steps(Local(session=session, form="runtime", ordered=True))
        run = session.load(
            [made.slots(count=1, home=True, service="shared")], recover=False
        )
        run.wait(run.submit(Local.clear))  # as a session does
        marks.append(("run", time.time()))
        try:
            for call, (kernel, cores, size, room), block in zip(
                calls, sizes, blocks, strict=True
            ):
                best = None
                for _ in range(repeat):
                    if len(failed) > 3 or int(call) in failed:
                        break
                    handler = HANDLERS[kernel]
                    words = block[:size].tobytes()
                    group, args = (0, int(cores)), (int(room), int(kernel == PAGES))
                    handle = run.submit(handler, group, args, block=words)
                    event = run.wait(handle, timeout=5.0)
                    if event.kind != "done":
                        failed[int(call)] = f"{handler.name}: {event}"
                        print(f"call {call} failed: {event}", flush=True)
                    elif best is None or event.microseconds < best:
                        best = event.microseconds
                us.append(best)
        finally:
            marks.append(("stop", time.time()))
            run.stop()
        marks.append(("fetch", time.time()))
        after = session.read(arena)[0]
        marks.append(("close", time.time()))
    marks.append(("", time.time()))
    np.save(folder / "after.npy", after.view(np.uint32).reshape(image.shape))
    times = ", ".join(
        f"{name} {then - at:.1f}" for (name, at), (_, then) in itertools.pairwise(marks)
    )
    said = {"us": us, "failed": failed, "times": f"card job, seconds: {times}"}
    (folder / "said.json").write_text(json.dumps(said))


if __name__ == "__main__":
    main()
