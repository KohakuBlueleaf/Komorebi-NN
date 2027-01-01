"""When Python gives each call of a training step of examples/diffusion.py, and when one
card runs it. The library has no such notes: this makes a copy of it in FOLDER, whose
queue leaves room for them, and runs there with a noting thread (notes.c, given.c).

    python docs/measure/timeline.py prepare FOLDER     (no card; some minutes)
    python docs/measure/timeline.py run FOLDER         (one card)
    python docs/measure/timeline.py write FOLDER       (into docs/images/measured.py)
    python docs/measure/timeline.py stretch FOLDER     (CLOSER and WAITS alone)
"""

import collections
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STAGING = "#define KNQ_STAGING_AT (KNQ_CHANNEL_AT + 131072u)"
# abi.h's KNQ_CHANNEL_AT, where the status page begins with the count of calls done
DONE_AT = 1 << 20
# ticks: of the card's clock a microsecond
NOTES, NOTES_AT, TICKS = 32768, DONE_AT + 131072, 50.0
STAGES = ("forward", "backward", "clip", "update")
STEPS = 6
TIMES = 121  # of the two curves over the step
FIRST, CALLS = 62, 31  # of the step, for the figure's closer look
SHOWN = 16, 26  # of those, with what they wait for
LETTERS = {
    "copy": "v",
    "blocks": "v",
    "uneven_blocks": "v",
    "recode": "v",
    "pull": "v",  # an upload: Komorebi's own
    "attention_backward": "a",
    "attention": "a",
}


def prepare(folder):
    """The copy, its torch side and its kernels built."""
    for name in ("src", "examples", "docs", "setup.py", "pyproject.toml", "README.md"):
        source = REPO / name
        if source.is_dir():
            skip = shutil.ignore_patterns("*.so", "__pycache__")
            shutil.copytree(source, folder / name, ignore=skip, dirs_exist_ok=True)
        else:
            shutil.copy(source, folder / name)
    abi = folder / "src/komorebi_nn/native/queue/abi.h"
    text = abi.read_text()
    if STAGING not in text:
        raise SystemExit(f"{abi} has no line {STAGING!r}: where does staging begin?")
    behind = STAGING.replace("131072u", "1048576u")
    abi.write_text(text.replace(STAGING, behind))
    build = [sys.executable, "setup.py", "build_ext", "--inplace"]
    subprocess.run(build, cwd=folder, check=True)
    noting = [str(HERE / "given.c"), "-o", str(folder / "given.so")]
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", *noting], check=True)
    paths = [str(folder / "src"), os.environ.get("PYTHONPATH", "")]
    env = os.environ | {"PYTHONPATH": ":".join(paths), "KOMOREBI_NN_DEVICE": "cards"}
    script = str(folder / "docs/measure/timeline.py")
    command = [sys.executable, "-m", "komorebi.cli", "prebuild", "--cards"]
    for card in os.environ.get("TT_VISIBLE_DEVICES", "0").split(","):
        subprocess.run([*command, card, script, "open", str(folder)], env=env)


def opened(folder):
    """The noting library and the queue's first place, the device open."""
    sys.path.insert(0, str(folder / "src"))
    from komorebi_nn import session  # noqa: PLC0415

    session.THREAD = folder / "docs/measure/notes.c"
    noting = ctypes.CDLL(str(folder / "given.so"))
    noting.clock_us.restype = ctypes.c_double
    noting.store_through.restype = ctypes.c_uint64
    noting.store_through.argtypes = [ctypes.c_uint64]
    places, place = [], session.Cards._place

    def noted(cards, *args):
        places.append(place(cards, *args))
        places[-1][0] = noting.store_through(places[-1][0])
        return places[-1]

    session.Cards._place = noted
    import torch  # noqa: PLC0415

    torch.zeros(1, device="tt")
    return noting, places


def run(folder):
    """Steps of the example after a warm-up, each waited for; FOLDER/timeline.npz."""
    noting, places = opened(folder)
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415
    from torch.utils._python_dispatch import TorchDispatchMode  # noqa: PLC0415

    import komorebi_nn  # noqa: PLC0415

    sys.path.insert(0, str(folder / "examples"))
    from diffusion import CLASSES, DiT, flow_loss, update  # noqa: PLC0415

    channel = places[0][6]
    done = ctypes.c_uint32.from_address(channel + DONE_AT)
    ctypes.c_void_p.in_dll(noting, "done").value = channel + DONE_AT
    notes = (ctypes.c_uint32 * (4 * NOTES)).from_address(channel + NOTES_AT)
    notes = np.ctypeslib.as_array(notes).reshape(-1, 4)

    def given(name, kind):
        return np.ctypeslib.as_array((kind * (1 << 17)).in_dll(noting, f"given_{name}"))

    count = ctypes.c_int.in_dll(noting, "given")
    torch.manual_seed(0)
    images = torch.rand(128, 3, 32, 32).mul(2).sub(1)
    labels = torch.randint(0, CLASSES, (128,))
    model, ema = DiT().to("tt"), DiT().to("tt").requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    marks = []

    def step():
        at = [noting.clock_us()]
        batch, of = images.to("tt"), labels.to("tt")
        with torch.autocast("tt", dtype=torch.bfloat16):
            loss = flow_loss(model, batch, of)
        at.append(noting.clock_us())
        loss.backward()
        at.append(noting.clock_us())
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        at.append(noting.clock_us())
        optimizer.step()
        optimizer.zero_grad()
        update(ema, model, 0.999)
        marks.append([*at, noting.clock_us()])

    names, held = [], []

    class Named(TorchDispatchMode):
        """Names each call by the torch operator that gave it."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            komorebi_nn.synchronize()
            before = done.value
            out = func(*args, **(kwargs or {}))
            komorebi_nn.synchronize()
            names.extend([func.overloadpacket.__name__] * (done.value - before))
            held.extend([torch.tt.memory_allocated()] * (done.value - before))
            return out

    for _ in range(6):
        step()
    with Named():
        step()
    komorebi_nn.synchronize()
    marks.clear()
    count.value, first = 0, done.value
    for _ in range(STEPS):
        step()
        komorebi_nn.synchronize()
    last = done.value
    alone = torch.zeros(1024, device="tt")
    for _ in range(50):  # calls on an idle card, for the two clocks
        alone.add_(1.0)
        komorebi_nn.synchronize()
        time.sleep(0.0005)
    time.sleep(0.01)
    rows = notes[np.arange(first + 1, done.value + 1) % NOTES].copy()
    if not np.array_equal(rows[:, 0], np.arange(first + 1, done.value + 1)):
        raise SystemExit("the notes were overrun: fewer steps")
    queue = sys.modules["komorebi_nn.device"]._open
    kinds = {queue.kernel(k) & 0xFF: k for k in kernels()}
    at = {
        name: given(name, kind)[: count.value].copy()
        for name, kind in (
            ("call", ctypes.c_uint32),
            ("lines", ctypes.c_uint32),
            ("behind", ctypes.c_uint32),
            ("after", ctypes.c_uint32),
            ("group", ctypes.c_uint32),
            ("at", ctypes.c_double),
        )
    }
    whole = {"rows": rows, "marks": marks, "steps": last - first, "held": held}
    np.savez(folder / "timeline.npz", **whole, **at)
    (folder / "timeline.json").write_text(json.dumps([names, kinds]))
    komorebi_nn.close()


def kernels():
    """The handlers' names."""
    from komorebi_nn import session  # noqa: PLC0415

    return [*session.KERNELS, "send"]


def waited_for(number, after):
    """How many calls before itself each is that a call waits for, a list a call."""
    return [  # bit k % 32 is call k's
        [d for d in range(1, 32) if int(bits) >> int((call - d) % 32) & 1]
        for call, bits in zip(number.astype(np.int64), after, strict=True)
    ]


def started(begun, ended, groups):
    """When each command had its cores, as komorebi_nn.profile() has it: a card is given
    a command, which the notes call its begin, while those before it still run. A core
    takes them in the order they were given, whichever of them ends first."""
    begun, free = begun.copy(), np.zeros(256)
    for i in np.argsort(begun, kind="stable"):
        first, count = int(groups[i]) & 0xFFFF, int(groups[i]) >> 16
        mine = free[first : first + count]
        begun[i] = min(max(begun[i], mine.max()), ended[i])
        mine[:] = ended[i]
    return begun


def stretch(names, letter, times, kept, waits):
    """CLOSER and WAITS as text: of the step's calls from FIRST on."""
    given, begun, ended, submitted = times
    start, text = given[FIRST], "CLOSER = [\n"
    for i in range(FIRST, FIRST + CALLS):
        at = [round(float(t[i] - start)) for t in (given, begun, ended, submitted)]
        text += f'    ("{names[i]}", "{letter[i]}", {", ".join(map(str, at))}),\n'
    text += "]\nWAITS = [\n"
    for i in range(FIRST + SHOWN[0], FIRST + SHOWN[1]):
        lines, group = int(kept["lines"][i]), int(kept["group"][i])
        cores = f"{group & 0xFFFF}, {group >> 16}"
        text += f"    ({i}, {lines}, {cores}, {waits[i]}),\n"
    return text + "]\n"


def write(folder, whole_step=True):
    """The step nearest to the median, as docs/images/measured.py holds it."""
    kept = np.load(folder / "timeline.npz")
    names, kinds = json.loads((folder / "timeline.json").read_text())
    rows, steps = kept["rows"].astype(np.int64), int(kept["steps"])
    begun, ended = rows[:, 2] / TICKS, rows[:, 3] / TICKS
    shift = (kept["at"][steps:] - begun[steps:]).max()  # a call begins once it is given
    begun, ended, calls = begun + shift, ended + shift, steps // STEPS
    waits = waited_for(kept["call"][:steps], kept["after"][:steps])
    submitted = begun[:steps].copy()
    begun[:steps] = started(begun[:steps], ended[:steps], kept["group"])
    spans = [
        ended[k * calls : (k + 1) * calls].max() - kept["marks"][k][0]
        for k in range(STEPS)
    ]
    k = int(np.argsort(spans)[STEPS // 2])
    mine = slice(k * calls, (k + 1) * calls)
    begun, ended, given = begun[mine], ended[mine], kept["at"][:steps][mine]
    marks, zero = kept["marks"][k], kept["marks"][k][0]
    kind = [kinds.get(str(h & 0xFF), "pull") for h in rows[mine, 1]]
    letter = [LETTERS.get(name, name[0]) for name in kind]
    # the band: which family worked most in each of so many equal times
    whole, cuts = spans[k], 180
    share = [collections.Counter() for _ in range(cuts)]
    for of, b, e in zip(letter, begun - zero, ended - zero, strict=True):
        b, e = b / whole * cuts, e / whole * cuts
        for cut in range(max(0, int(b)), min(cuts, int(e) + 1)):
            share[cut][of] += max(0.0, min(e, cut + 1) - max(b, cut))
    band = "".join(c.most_common(1)[0][0] if c else "." for c in share)
    stages = []
    for i, name in enumerate(STAGES):
        own = (given >= marks[i]) & (given < marks[i + 1])
        ran = begun[own].min() - zero, ended[own].max() - zero
        times = (marks[i] - zero, marks[i + 1] - zero, *ran)
        stages.append((name, *(round(float(t) / 1e3, 1) for t in times)))
    # how long the card stood still because the next call was not given yet
    before = np.concatenate([[begun[0]], np.maximum.accumulate(ended)[:-1]])
    still = np.maximum(begun - before, 0)
    late = np.minimum(np.maximum(given - before, 0), still)
    lines = np.cumsum(kept["lines"][:steps][mine])
    gone = np.searchsorted(np.maximum.accumulate(ended), given)
    held = lines - np.where(gone > 0, lines[np.maximum(gone - 1, 0)], 0)
    times = given, begun, ended, submitted[mine]
    of_step = {name: kept[name][:steps][mine] for name in ("lines", "group")}
    closer = stretch(names, letter, times, of_step, waits[mine])
    page = REPO / "docs/images/measured.py"
    if not whole_step:
        old = r"(?<=\n)CLOSER = \[.*?(?=AHEAD = )"
        page.write_text(re.sub(old, lambda _: closer, page.read_text(), flags=re.S))
        print(closer)
        return
    # at equal times: calls given and not done, and the memory Python has taken, MB
    ticks = np.linspace(0, whole, TIMES) + zero
    done = np.sort(ended)
    ahead = [int((given <= t).sum() - (done <= t).sum()) for t in ticks]
    taken = [
        round(float(kept["held"][max((given <= t).sum() - 1, 0)]) / 1e6) for t in ticks
    ]
    text = f"STEP_MS = {whole / 1e3:.1f}\nSTEP = (\n"
    text += "".join(f'    "{band[i : i + 60]}"\n' for i in range(0, cuts, 60)) + ")\n"
    text += f"STAGES = {stages}\n"
    # the host's clock and the card's agree within some us, a line or two of the list
    text += f"STEP_CALLS = {calls}\nLIST_LINES = {min(int(held.max()), 2048)}\n"
    text += (
        f"LIST_CALLS = {int(np.median(kept['behind'][:steps][mine][held > 1900]))}\n"
    )
    text += f"WAITED_FOR_PYTHON_MS = {late.sum() / 1e3:.2f}\n{closer}"
    text += f"AHEAD = {ahead}\nTAKEN_MB = {taken}\n"
    from where import FAMILIES, shares  # noqa: PLC0415

    share, idle = shares(begun, ended)
    parts, times = collections.Counter(), collections.Counter()
    for name, part in zip(kind, share, strict=True):
        parts[FAMILIES.get(name, name)] += part / 1e3
        times[FAMILIES.get(name, name)] += 1
    spent = [(f, round(float(ms), 1), times[f]) for f, ms in parts.most_common()]
    text += f"SPENT = {spent}\nNOTHING_RAN_MS = {idle / 1e3:.1f}\n"
    page.write_text(
        re.sub(
            r"(?<=# timeline begins\n).*?(?=# timeline ends\n)",
            lambda _: text,
            page.read_text(),
            flags=re.S,
        )
    )
    print(text)
    print("steps, ms:", [round(span / 1e3, 1) for span in spans])


if __name__ == "__main__":
    what, where = sys.argv[1], Path(sys.argv[2]).resolve()
    if what == "stretch":
        write(where, whole_step=False)
    else:
        {"prepare": prepare, "open": opened, "run": run, "write": write}[what](where)
