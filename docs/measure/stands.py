"""Where every core stands at every moment of an SDXL transformer block, and why:

    python docs/measure/stands.py FOLDER [--weights BLOCK.pt]      (one card)

Three blocks 1,280 wide are given in a row at HiFi2 on a warm card; the middle one is
told, with the host ahead as in a model. The kernels are built with NN_WATCH and log
their waits (src/komorebi_nn/kernels/common/watch.hpp); the block is about a twentieth
slower for it. FOLDER gets the log (stands.npz), a page to look at (stands.html)
and the table by call (stands.txt). The log has no counters of the units: those are
cores.py's, for one command by itself."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MHZ = 1350
LOG, ROOM = 0x4E4E4C47, 1100  # watch.hpp's kLogMark; most records of a CPU
TOKEN, ROOMS, A, B, IDLE = 4, 5, 8, 9, 3  # its slots
BEFORE, TAKEN, PART, LEAVING = 11, 12, 13, 14
ARRIVAL, PLACE, TURN, DRAM = 2, 3, 4, 5  # its Whys: three times another core
STATES = [
    "computes",
    "waits for data from DRAM",
    "waits for a core of its own call",
    "writes its result",
    "waits for a call before, its own part of it done",
    "waits for a call before, in which it had no share",
    "has no command",
]


def collect(weights):
    """{records [core][CPU][record][4], counts, names, cores} of three blocks."""
    import torch  # noqa: PLC0415
    from diffusers.models.attention import BasicTransformerBlock  # noqa: PLC0415

    sys.path.insert(0, str(HERE))
    import cores  # noqa: PLC0415

    import komorebi_nn  # noqa: PLC0415
    from komorebi_nn import prebuild, session  # noqa: PLC0415

    session.kernels_for = lambda cards: cores.Watched
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    block = BasicTransformerBlock(
        1280, 20, 64, cross_attention_dim=2048, activation_fn="geglu"
    )
    if weights:
        block.load_state_dict(torch.load(weights)["state"])
    block.to(torch.bfloat16).eval().to("tt")
    x = torch.randn(1, 1024, 1280, dtype=torch.bfloat16).to("tt")
    text = torch.randn(1, 77, 2048, dtype=torch.bfloat16).to("tt")
    for _ in range(4):
        block(x, encoder_hidden_states=text)
    komorebi_nn.synchronize()
    opened = sys.modules["komorebi_nn.device"]._open
    card = opened.run.island(0).backend.card
    notes = cores.Notes(opened)
    notes()
    # L1 that no kernel uses: below the runtime's tensors, above the kernels' buffers,
    # which end `left` bytes under it. A log over them would hang the card.
    _, left = prebuild.done([f"0 {opened.log.path}"])
    room = min(ROOM, ((left or 0) - 576) // (5 * 16))
    if room < 100:
        komorebi_nn.close()
        raise SystemExit(f"no room for a log: the kernels leave {left} B of L1")
    base = int(card.module.lowest_l1(card.device)) - 5 * 16 * room - 512 & ~63
    tiles = [(x_, y_) for y_ in range(notes.rows) for x_ in range(notes.columns)]

    def words(cpu):
        return notes.at + 4 * (cpu * cores.WORDS + cores.WORDS - 5)

    for tile in tiles:
        for cpu in range(5):
            row = [LOG, base + 16 * room * cpu, 0, room]
            card.module.write_l1(card.device, *tile, words(cpu), row)
    komorebi_nn._C.time(True)
    held = [block(x, encoder_hidden_states=text) for _ in range(3)]
    komorebi_nn.synchronize()
    given = komorebi_nn._C.time(False)
    del held
    records = np.zeros((len(tiles), 5, ROOM, 4), np.int64)
    counts = np.zeros((len(tiles), 5), np.int64)
    for core, tile in enumerate(tiles):
        for cpu in range(5):
            n = counts[core, cpu] = notes.read(*tile, words(cpu), 4)[2]
            at = base + 16 * room * cpu
            if n:
                got = notes.read(*tile, at, 4 * int(n))
                records[core, cpu, :n] = got.reshape(-1, 4)
    komorebi_nn.close()
    return {
        "records": records,
        "counts": counts,
        "room": room,
        "names": np.array([str(row[0]) for row in given]),
        "cores": np.array([row[5] for row in given]),
    }


def marks(spans, begin, step, size):
    """For each step of time whether one of `spans` holds it."""
    out = np.zeros(size + 1, np.int32)
    for a, b in spans:
        i, j = (int(np.clip((v - begin) / step, 0, size)) for v in (a, b))
        out[i] += 1
        out[j] -= 1
    return np.cumsum(out)[:size] > 0


def told(log, step=0.25):
    """(state [core][time], call [core][time], calls, us a step) of the middle block."""
    records, counts = log["records"], log["counts"]
    count = len(log["names"]) // 3
    first = min(r[r[:, 2] & 255 == TAKEN][0, 3] for r in records[:, 0] if r[0, 1])
    commands = [{} for _ in records]  # core -> call -> its spans
    for core in range(len(records)):
        for cpu in range(2):
            now, waits = None, []
            for a, b, what, more in records[core, cpu, : counts[core, cpu]]:
                slot = what & 255
                if slot == BEFORE:  # it ended before the span it lies in
                    waits.append((a, b, int(more - first)))
                elif slot == TAKEN:
                    now = commands[core].setdefault(int(more - first), {})
                    now.setdefault("taken", []).append((a, b))
                    now.setdefault("waits", []).extend(waits)
                elif slot == LEAVING and now is not None:
                    now.setdefault("left", []).append((a, b))
                waits = [] if slot != BEFORE else waits
    left = {}
    for calls in commands:
        for call, spans in calls.items():
            if "left" in spans:
                end = max(b for _, b in spans["left"])
                left[call] = max(left.get(call, 0), end)
    begin, end = left[count - 1], left[2 * count - 1]
    cycles = step * MHZ
    size = int((end - begin) / cycles)
    state = np.full((len(records), size), 6, np.int8)
    where = np.full((len(records), size), -1, np.int16)
    for core, calls in enumerate(commands):
        by_cpu = [records[core, cpu, : counts[core, cpu]] for cpu in range(5)]

        def spans_of(cpu, *slots, by_cpu=by_cpu):
            rows = by_cpu[cpu]
            return rows[np.isin(rows[:, 2] & 255, slots)][:, :2]

        def why(cpu, *whys, by_cpu=by_cpu):
            """The spans in which a part of the mover waits for one of `whys`."""
            rows = by_cpu[cpu]
            rows = rows[rows[:, 2] & 255 == IDLE]
            some = np.zeros(len(rows), bool)
            for part in range(4):
                named = rows[:, 2] >> (8 + 4 * part) & 15
                some |= np.isin(named, [one + 1 for one in whys])
            return rows[some][:, :2]

        def at(spans):
            return marks(spans, begin, cycles, size)

        starved = at(spans_of(3, TOKEN, A, B))
        dram = at(why(0, DRAM)) | at(why(1, DRAM))
        others = [at(why(cpu, ARRIVAL, PLACE, TURN)) for cpu in (0, 1)]
        others = (others[0] | others[1]) & ~dram
        blocked = at(spans_of(4, ROOMS)) & starved
        works = at(spans_of(3, PART))
        for call, spans in calls.items():
            a = min(s for s, _ in spans["taken"])
            through = max(e for _, e in spans["taken"])
            b = max((e for _, e in spans.get("left", [])), default=end)
            inside = at([(through, b)])
            state[core][inside] = 3
            state[core][inside & works] = 0
            state[core][inside & works & starved] = 1
            state[core][inside & works & starved & others] = 2
            state[core][inside & blocked] = 3
            waits = at([(a, through)])
            state[core][waits] = 4
            where[core][waits | inside] = call - count
            for s, e, on in spans["waits"]:
                if on not in calls or not shared(by_cpu[3], calls[on]):
                    state[core][at([(s, e)]) & waits] = 5
    calls = [
        {
            "name": str(log["names"][count + i]).removeprefix("_").split(".")[0],
            "cores": int(log["cores"][count + i]),
            "from": (left[count + i - 1] - begin) / MHZ,
            "to": (left[count + i] - begin) / MHZ,
        }
        for i in range(count)
    ]
    return state, where, calls, step


def shared(math, spans):
    """Whether a core computed in a command: over 5 us of math's part of it, which may
    begin while the movers still wait."""
    a = min(e for _, e in spans["taken"])
    b = max((e for _, e in spans.get("left", [])), default=a)
    rows = math[(math[:, 2] & 255 == PART) & (math[:, 1] > a) & (math[:, 0] < b)]
    return bool(len(rows)) and (rows[:, 1] - np.maximum(rows[:, 0], a)).max() > 5 * MHZ


def table(state, calls, step):
    """The lines of the table: us of the whole card's time in each state, by call."""
    short = ["computes", "DRAM", "own call", "writes", "last cores", "no share", "none"]
    head = f"{'call':34}{'cores':>6}{'us':>8}" + "".join(f"{s:>11}" for s in short)
    lines, rows = [head], []
    for call in calls:
        part = state[:, int(call["from"] / step) : int(call["to"] / step)]
        us = [(part == s).sum() * step / len(state) for s in range(len(STATES))]
        rows.append(us)
        lines.append(
            f"{call['name'][:33]:34}{call['cores']:6}{call['to'] - call['from']:8.1f}"
            + "".join(f"{v:11.1f}" for v in us)
        )
    total = np.sum(rows, 0)
    whole = calls[-1]["to"] - calls[0]["from"]
    lines.append(
        f"{'the block':34}{'':6}{whole:8.1f}" + "".join(f"{v:11.1f}" for v in total)
    )
    lines.append(
        f"{'share of the time':48}" + "".join(f"{v / whole:11.2f}" for v in total)
    )
    waits = [
        (rows[i][s], calls[i]["name"], i, STATES[s])
        for i in range(len(calls))
        for s in range(1, len(STATES))
    ]
    lines += ["", "the longest waits, us of the whole card:"]
    for us, name, i, why in sorted(waits, reverse=True)[:8]:
        lines.append(f"  {us:6.1f}  while call {i} ({name}) runs: a core {why}")
    return lines


def runs(state, where):
    """[[state, call, steps]..] for each core."""
    out = []
    for s, w in zip(state, where, strict=True):
        cut = np.flatnonzero((np.diff(s) != 0) | (np.diff(w) != 0)) + 1
        edges = [0, *cut.tolist(), len(s)]
        pairs = zip(edges[:-1], edges[1:], strict=True)
        out.append([[int(s[a]), int(w[a]), b - a] for a, b in pairs])
    return out


def main():
    """Collects, or reads, a log, and writes the page and the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--weights", help="a file with the block's state")
    parser.add_argument("--again", action="store_true", help="of the log in FOLDER")
    parser.add_argument("--title", default="One SDXL transformer block")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.again:
        log = dict(np.load(folder / "stands.npz"))
    else:
        log = collect(args.weights)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "stands.npz", **log)
    room = int(log.get("room", ROOM))
    if log["counts"].max() >= room:
        print(f"{int((log['counts'] >= room).sum())} CPUs' logs are full at their end")
    try:
        state, where, calls, step = told(log)
    except KeyError:  # a call whose end no core noted
        raise SystemExit(
            f"{room} records a CPU end before the middle block does: the kernels leave "
            "too little L1 for more"
        ) from None
    lines = table(state, calls, step)
    (folder / "stands.txt").write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")
    data = {
        "title": args.title,
        "states": STATES,
        "calls": calls,
        "step": step,
        "runs": runs(state, where),
        "table": lines,
    }
    page = (HERE / "stands.html").read_text()
    page = page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    (folder / "stands.html").write_text(page)


if __name__ == "__main__":
    main()
