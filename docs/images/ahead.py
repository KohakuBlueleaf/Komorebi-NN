"""docs/images/ahead-{light,dark}.svg: a training step in time: Python, the calls that
are given and not done, the cores, the memory; 31 calls of it; ten of them with what
they wait for. python docs/images/ahead.py"""

import measured
from card import (
    BOX_X,
    FAMILY,
    RIGHT,
    Frag,
    Svg,
    card_tiles,
    code_rows,
    core_at,
    key_row,
    lines,
    panel_frame,
    stack,
    width,
    write,
)
from draw import LETTER

LEFT = BOX_X + 14
END = RIGHT - 14
X = LEFT + 74  # where time begins
X280 = "w"
FIRST = 62  # the number of CLOSER's first call in the step
SHORT = {
    "_scaled_dot_product_fused_attention_overrideable": "attention",
    "native_layer_norm": "layer_norm",
}


def lane(s, y, high, name, note=None):
    """A line's name and its ground."""
    s.text(LEFT, y + high / 2 + (4 if note is None else -2), name, 12, None, True)
    if note:
        s.text(LEFT, y + high / 2 + 13, note, 11, s.c["mute"])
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
    height = 386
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
    s.text(
        LEFT,
        y + height - 12,
        f"Of the {measured.STEP_MS:.0f} ms the cores stand still for Python"
        f" {measured.WAITED_FOR_PYTHON_MS:.2f}.",
        12,
        c["mute"],
    )
    return height


def rows_of(calls):
    """A lane for each call, the lowest that is free."""
    free, out = [], []
    for *_, begun, ended in calls:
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
    """The step by family, and one call of some beside a V100."""
    c, spent = s.c, [row for row in measured.SPENT if row[1] >= 0.5]
    each, top = 31, y + 66
    height = 66 + each * len(measured.ONE_CALL) + 28
    said = "nearly half of the step is maps; the card is quicker at products"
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
    s.text(middle - 8, top - 14, "V100 is quicker", 12, c["mute"], anchor="end")
    s.text(middle + 8, top - 14, "the card is", 12, c["mute"])
    for k, (name, sizes, family, row) in enumerate(measured.ONE_CALL):
        ours, _, theirs = measured.OPERATORS_US[row]
        ry, times = top + each * k, theirs / ours
        s.text(x, ry + 9, name, 12)
        s.text(x, ry + 21, sizes, 11, c["mute"])
        wide = 24 * (times if times > 1 else 1 / times)
        hue = c[FAMILY[family]][0]
        if times > 1:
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
    s.text(
        LEFT,
        y + height - 10,
        f"In {measured.NOTHING_RAN_MS} ms no kernel runs. The card in bf16, the V100 in"
        " fp16, the fastest format it has in hardware.",
        12,
        c["mute"],
    )
    return height


def panel_calls(s, y):
    """Each call's way from Python's line to its kernel."""
    c, calls = s.c, measured.CLOSER
    long = max(end for *_, end in calls)
    scale = (END - X) / long
    order = sorted(range(len(calls)), key=lambda i: calls[i][3])
    lanes = dict(zip(order, rows_of([calls[i] for i in order]), strict=True))
    count, high = max(lanes.values()) + 1, 25
    height = 176 + count * high
    said = f"{len(calls)} calls closer: what does not wait runs beside the others"
    panel_frame(s, y, height, said, f"calls {FIRST} to {FIRST + 30}", X280)
    python, cores = y + 44, y + 118
    lane(s, python, 22, "Python")
    lane(s, cores, count * high, "cores")
    shown = range(measured.WAITS[0][0], measured.WAITS[-1][0] + 1)
    for i, (_, letter, given, begun, ended) in enumerate(calls):
        hue = FAMILY[LETTER[letter]]
        x, b, e = (X + t * scale for t in (given, begun, ended))
        ry = cores + lanes[i] * high
        s.line(x, python + 22, b, cores, hue, 1, head=False)
        s.rect(x - 0.7, python, 1.4, 22, c["k"][0], rx=0)
        s.rect(b, ry, max(e - b - 0.8, 1), high - 2, c[hue][0], rx=0)
        if e - b > 15:
            name = str(FIRST + i)
            bold = FIRST + i in shown
            s.text((b + e) / 2, ry + 16, name, 11, c["ink"], bold, anchor="middle")
    gave = calls[-1][2] / 1e3
    s.text(X + gave * 1e3 * scale + 12, python + 15, f"given in {gave:.1f} ms", 12)
    base = cores + count * high
    for ms in range(0, long // 1000 + 1):
        at = X + ms * 1e3 * scale
        s.line(at, base, at, base + 5, c["mute"], 1, head=False)
        s.text(at, base + 18, f"{ms} ms", 12, c["mute"], anchor="middle")
    s.text(
        LEFT,
        y + height - 12,
        "The casts of a layer's weights read nothing that is being made: they run long"
        " before their product.",
        12,
        c["mute"],
    )
    return height


def panel_waits(s, y):
    """Ten calls: their lines of the list, what they wait for, and when they run."""
    c = s.c
    each, table = 22, y + 60
    height = 62 + each * len(measured.WAITS) + 192
    said = "X280 1 starts a call when the calls it names are done"
    panel_frame(s, y, height, said, "queue/thread/queue.c", X280)
    time, skipped = LEFT + 442, (1330, 4200)  # us in which none of the ten runs
    begin, finish = 480, 5580
    scale = (END - time - 16) / (finish - begin - skipped[1] + skipped[0])

    def place(us):
        late = skipped[1] - skipped[0] - 16 / scale if us > skipped[0] else 0
        return time + (us - begin - late) * scale

    heads = ((0, "call"), (134, "lines of 64 B"), (244, "cores"), (292, "waits for"))
    for dx, name in heads:
        s.text(LEFT + dx, table - 8, name, 12, c["mute"])
    s.text(time, table - 8, "on the cores", 12, c["mute"])
    s.rect(time, table, END - time, each * len(measured.WAITS), c["cell"], rx=0)
    gap = place(skipped[1])
    s.rect(gap - 16, table - 2, 16, each * len(measured.WAITS) + 4, c["box"], rx=0)
    base = table + each * len(measured.WAITS)
    for ms in (1, 5):
        at = place(ms * 1000)
        s.line(at, base, at, base + 5, c["mute"], 1, head=False)
        s.text(at, base + 18, f"{ms} ms", 12, c["mute"], anchor="middle")
    s.text(gap - 8, base - 6, "···", 12, c["mute"], anchor="middle")
    middle = {}
    for k, (number, count, cores, _) in enumerate(measured.WAITS):
        name, letter, _, begun, ended = measured.CLOSER[number - FIRST]
        hue = FAMILY[LETTER[letter]]
        ry = table + k * each
        s.rect(LEFT, ry + 3, 26, 16, c[hue][0], rx=3)
        s.text(LEFT + 13, ry + 15, str(number), 11.5, c["ink"], True, anchor="middle")
        name = SHORT.get(name, name.strip("_"))
        s.text(LEFT + 32, ry + 15, name, 12, mono=True)
        for i in range(count):
            fill = c[X280][0] if i < 2 else c[X280][1]
            s.rect(LEFT + 134 + i * 9, ry + 4, 7.5, 14, fill, rx=1)
        s.text(LEFT + 276, ry + 15, str(cores), 12, anchor="end")
        a, b = place(begun), place(ended)
        s.rect(a, ry + 3, b - a, 16, c[hue][0], rx=2)
        middle[number] = (a, b, ry + 11)
    for k, (number, _, _, waits) in enumerate(measured.WAITS):
        ry = table + k * each
        names = [str(number - d) for d in waits if number - d >= FIRST]
        s.text(
            LEFT + 292,
            ry + 15,
            " ".join(names) or "none",
            12,
            None if names else c["mute"],
        )
        near = [number - d for d in waits if number - d in middle]
        if near:  # the last of them to end lets it go
            last = max(near, key=lambda n: middle[n][1])
            x = middle[last][1]
            s.poly(
                [
                    (x - 1, middle[last][2] + 8),
                    (x - 1, ry + 11),
                    (middle[number][0] + 1, ry + 11),
                ],
                "k",
                1.2,
            )
    # the X280 at it
    top = table + each * len(measured.WAITS) + 34
    frag = Frag(s, LEFT, top, [4, 5, 6, 7, 8], [3, 4, 5, 6, 7, 8, 9], 21, 19, False)
    x0, x1 = frag.box(8, 3), frag.box(8, 9)
    s.poly(
        [
            (x1[0] - 3, x1[1] + 9),
            (x1[0] - 11, x1[1] + 9),
            (x1[0] - 11, x0[1] + 14),
            (x0[0] - 3, x0[1] + 14),
        ],
        X280,
        2,
    )
    group = frag.box(6, 3)
    s.line(x0[0] - 2, x0[1] + 5, group[0] + 21, group[1] + 5, "a", 2)
    hot = {core_at(k): "a" for k in range(120)}
    card_tiles(s, frag, hot, compact=True)
    code_rows(
        s,
        LEFT + 134,
        top - 8,
        X280,
        lines(
            "src/komorebi_nn/native/queue/thread/queue.c",
            (
                "!(queue->waiting & bit(number)) || entry->after != 0u ||",
                True,
                "not yet",
            ),
            None,
            (
                "const int status = kmx_submit(&entry->command, &handle);",
                True,
                "start",
                "through X280 0, on its cores",
            ),
            None,
            (
                "queue->entry[lowest(left)].after &= ~mine;",
                True,
                "done",
                "its bit goes out of the others",
            ),
        ),
        limit=END,
    )
    s.text(
        LEFT + 124,
        top + 108,
        "What a call waits for is one word: a bit for each of the 31 calls before it.",
        12,
    )
    s.text(
        LEFT + 124,
        top + 126,
        "The host sets the bits from the memory a call reads and writes.",
        12,
        c["mute"],
    )
    return height


def draw(theme):
    """The figure in one theme."""
    s = Svg(
        theme, "A training step in time: Python gives the calls, the card runs them"
    )
    bottom = stack(s, [panel_step, panel_spent, panel_calls, panel_waits])
    c = s.c
    x, y = BOX_X + 4, bottom + 4
    for name in ("map", "product", "attention", "normalize", "reduce", "move"):
        s.rect(x, y, 22, 16, c[FAMILY[name]][0], rx=3)
        s.text(x + 30, y + 13, name, 12)
        x += 52 + width(name)
    end = key_row(
        s,
        y + 24,
        [
            (X280, "X280 1 to X280 0"),
            ("a", "to a call's cores"),
            ("k", "the last call waited for ends"),
        ],
        [
            "One recorded step of examples/diffusion.py, 7.4 M parameters, 128"
            " images, one card. A band's colour is the family that worked most."
        ],
    )
    return s.finish(int(end + 8))


if __name__ == "__main__":
    write("ahead", draw)
