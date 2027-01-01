"""docs/images/ahead-{light,dark}.svg: a training step in time: Python, the calls that
are given and not done, the cores, the memory; 31 calls of it.
python docs/images/ahead.py"""

import measured
from card import (
    BOX_X,
    FAMILY,
    RIGHT,
    panel_frame,
    width,
    write_panels,
)
from draw import LETTER
from results import number, table

LEFT = BOX_X + 14
END = RIGHT - 14
X = LEFT + 74  # where time begins
X280 = "w"
FIRST = 62  # the number of CLOSER's first call in the step


def lane(s, y, high, name, note=None):
    """A line's name and its ground."""
    s.text(LEFT, y + high / 2 + (4 if note is None else -2), name, 12, None, True)
    if note:
        s.text(LEFT, y + high / 2 + 13, note, 12, s.c["mute"])
    s.rect(X, y, END - X, high, s.c["cell"], rx=0)


def curve(s, y, high, values, most, hue):
    """Values at equal times, as an area under a line."""
    step = (END - X) / (len(values) - 1)
    points = [(X + i * step, y + high * (1 - v / most)) for i, v in enumerate(values)]
    d = " L".join(f"{px:.1f},{py:.1f}" for px, py in points)
    line, fill = s.c[hue][0], s.c["dram"] if hue == "g" else s.c[hue][1]
    s.add(f'<path d="M{X},{y + high} L{d} L{END},{y + high} z" fill="{fill}"/>')
    s.add(f'<path d="M{d}" fill="none" stroke="{line}" stroke-width="1.8"/>')


def panel_step(s, y):
    """The whole step."""
    c, scale = s.c, (END - X) / measured.STEP_MS
    height = 366
    said = (
        f"one training step: {measured.STEP_CALLS:,} calls, {measured.STEP_MS:.0f} ms"
    )
    panel_frame(s, y, height, said, "docs/measure/timeline.py", X280)
    python, held, cores, memory = y + 58, y + 106, y + 196, y + 268
    lane(s, python, 24, "Python")
    for i, (name, given, gone, _, _) in enumerate(measured.STAGES):
        a, b = X + given * scale, X + gone * scale
        s.rect(a, python, b - a - 1, 24, c["k"][i % 2], rx=0)
        if name == "update":
            s.text(END, python - 7, name, 12, anchor="end")
        elif name == "forward":
            s.text(a, python - 7, f"forward, {gone - given:.1f} ms", 12)
        else:
            s.text((a + b) / 2, python - 7, name, 12, anchor="middle")
    lane(s, held, 70, "the list", "calls waiting")
    curve(s, held, 70, measured.AHEAD, max(measured.AHEAD) * 1.04, X280)
    s.text(
        X + 22 * scale,
        held + 52,
        f"the list is full, {measured.LIST_LINES:,} of 2,048 lines: Python stays about "
        f"{measured.LIST_CALLS} calls ahead",
        12,
    )
    lane(s, cores, 46, "cores")
    one = (END - X) / len(measured.STEP)
    for i, letter in enumerate(measured.STEP):
        if letter != ".":
            hue = c[FAMILY[LETTER[letter]]][0]
            s.rect(X + i * one, cores, one + 0.4, 46, hue, rx=0)
    for name, _, _, begun, ran in measured.STAGES:
        at = X + ran * scale
        s.line(at, cores - 4, at, cores + 50, "k", 1.6, head=False)
        if name in ("forward", "backward"):
            middle = X + (begun + ran) / 2 * scale
            said = f"{name}, {ran - begun:.0f} ms"
            s.text(middle, cores + 61, said, 12, anchor="middle")
    s.text(END, cores + 61, "clip, update", 12, anchor="end")
    lane(s, memory, 62, "memory", "GB taken")
    most = 3000
    curve(s, memory, 62, measured.TAKEN_MB, most, "g")
    peak = max(measured.TAKEN_MB)
    said = f"at most {peak / 1000:.1f} GB"
    s.text(X + 17 * scale, memory + 14, said, 12, None, True)
    s.text(
        X + 17 * scale + width(said, 12, True) + 8,
        memory + 14,
        "as Python has it: given back while the calls before still run",
        12,
    )
    base = memory + 62
    for ms in range(0, int(measured.STEP_MS) + 1, 20):
        at = X + ms * scale
        s.line(at, base, at, base + 5, c["mute"], 1, head=False)
        s.text(at, base + 18, f"{ms} ms", 12, c["mute"], anchor="middle")
    return height


def rows_of(calls):
    """A lane for each call, the lowest that is free."""
    free, out = [], []
    for *_, begun, ended, _ in calls:
        for row, until in enumerate(free):
            if begun >= until - 1:
                free[row] = ended
                break
        else:
            row = len(free)
            free.append(ended)
        out.append(row)
    return out


def panel_spent(s, y):
    """The step by family, and one call of some beside TT-NN's, both in DRAM."""
    c, spent = s.c, [row for row in measured.SPENT if row[1] >= 0.5]
    each, top = 31, y + 66
    height = 66 + each * len(measured.ONE_CALL) + 28 - 20
    said = "half of the step is maps"
    panel_frame(s, y, height, said, "docs/measure/where.py, operators.py", X280)
    s.text(LEFT, top - 14, f"where the {measured.STEP_MS:.0f} ms go", 12, None, True)
    s.text(LEFT + 330, top - 14, "calls", 12, c["mute"], anchor="end")
    most = max(ms for _, ms, _ in spent)
    for k, (name, ms, count) in enumerate(spent):
        ry = top + each * k
        s.text(LEFT, ry + 14, name, 12)
        wide = 150 * ms / most
        s.rect(LEFT + 68, ry, wide, 19, c[FAMILY[name]][0], rx=2)
        s.text(
            LEFT + 74 + wide,
            ry + 14,
            f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms",
            12,
            None,
            True,
        )
        s.text(LEFT + 330, ry + 14, str(count), 12, c["mute"], anchor="end")
    x, middle = LEFT + 372, LEFT + 634
    s.text(x, top - 14, "one call", 12, None, True)
    s.text(middle - 8, top - 14, "TT-NN is quicker", 12, c["mute"], anchor="end")
    s.text(middle + 8, top - 14, "ours is", 12, c["mute"])
    rows = {row["Operator"]: row for row in table("Operators")}
    for k, (name, sizes, family, row) in enumerate(measured.ONE_CALL):
        ours, theirs = (
            number(rows[row][side]) for side in ("Komorebi-NN", "TT-NN, in DRAM")
        )
        ry, times = top + each * k, theirs / ours
        s.text(x, ry + 9, name, 12)
        s.text(x, ry + 21, sizes, 12, c["mute"])
        wide = 18 * (times if times > 1 else 1 / times)
        hue = c[FAMILY[family]][0]
        if 0.965 < times < 1.03:  # runs differ by as much
            s.text(middle + 8, ry + 15, "even", 12, c["mute"])
        elif times > 1:
            s.rect(middle, ry + 2, wide, 17, hue, rx=2)
            s.text(middle + wide + 6, ry + 15, f"{times:.1f} x", 12, None, True)
        else:
            s.rect(middle - wide, ry + 2, wide, 17, hue, rx=2)
            said = f"{1 / times:.1f} x"
            s.text(middle - wide - 6, ry + 15, said, 12, None, True, anchor="end")
    s.line(
        middle,
        top - 6,
        middle,
        top + each * len(measured.ONE_CALL) - 2,
        "k",
        1.4,
        head=False,
    )
    return height


def panel_calls(s, y):
    """Each call's way from Python's line to its kernel."""
    c, calls = s.c, measured.CLOSER
    long = max(call[4] for call in calls)
    scale = (END - X) / long
    order = sorted(range(len(calls)), key=lambda i: calls[i][3])
    lanes = dict(zip(order, rows_of([calls[i] for i in order]), strict=True))
    count, high = max(lanes.values()) + 1, 25
    height = 176 + count * high - 20
    said = f"{len(calls)} calls closer: given at once, run one behind the other"
    panel_frame(s, y, height, said, f"calls {FIRST} to {FIRST + 30}", X280)
    python, cores = y + 44, y + 118
    lane(s, python, 22, "Python")
    lane(s, cores, count * high, "cores")
    shown = range(measured.WAITS[0][0], measured.WAITS[-1][0] + 1)
    for i, (_, letter, given, begun, ended, _) in enumerate(calls):
        hue = FAMILY[LETTER[letter]]
        x, b, e = (X + t * scale for t in (given, begun, ended))
        ry = cores + lanes[i] * high
        s.line(x, python + 22, b, cores, hue, 1, head=False)
        s.rect(x - 0.7, python, 1.4, 22, c["k"][0], rx=0)
        s.rect(b, ry, max(e - b - 0.8, 1), high - 2, c[hue][0], rx=0)
        if e - b > 15:
            name = str(FIRST + i)
            bold = FIRST + i in shown
            s.text((b + e) / 2, ry + 16, name, 12, c["ink"], bold, anchor="middle")
    gave = calls[-1][2] / 1e3
    s.text(X + gave * 1e3 * scale + 12, python + 15, f"given in {gave:.1f} ms", 12)
    base = cores + count * high
    for ms in range(0, long // 1000 + 1):
        at = X + ms * 1e3 * scale
        s.line(at, base, at, base + 5, c["mute"], 1, head=False)
        s.text(at, base + 18, f"{ms} ms", 12, c["mute"], anchor="middle")
    return height


SHOWN = ("map", "product", "attention", "normalize", "reduce", "move")
FIGURES = {
    "ahead-step": (
        panel_step,
        "A training step in time: Python gives the calls, the card runs them",
        [("f:" + name, name) for name in SHOWN],
    ),
    "ahead-spent": (
        panel_spent,
        "Where the time of a step goes, and one call beside TT-NN's",
        (),
    ),
    "ahead-calls": (
        panel_calls,
        "31 calls of the forward pass, given at once and run one after another",
        (),
    ),
}


if __name__ == "__main__":
    write_panels(FIGURES)
