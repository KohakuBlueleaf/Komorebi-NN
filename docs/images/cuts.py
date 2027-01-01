"""docs/images/cuts-{light,dark}.svg: what of a core's memory a command lays out, and
how the planner cuts the 120 cores for five shapes of one kernel.
python docs/images/cuts.py"""

import measured
from card import BOX_X, RIGHT, Svg, panel_frame, write

LEFT, END = BOX_X + 14, RIGHT - 14
A, B, K, OUT = "l", "e", "k", "a"  # a's rows, b's columns, the sum, the cores
PITCH, TILE, WIDE, HIGH = 17, 14.5, 250, 274

# Its line, its shapes, its name in CUTS, its multiplications, its name in OPERATORS_US.
CALLS = (
    ("a @ b", "1,024 x 1,024, 1,024 x 1,024", "1024 x 1024 x 1024", 1024**3, None),
    ("a @ b", "4,096 x 4,096, 4,096 x 4,096", "4096 x 4096 x 4096", 4096**3, None),
    ("a @ b", "32 x 4,096, 4,096 x 4,096", "32 x 4096 x 4096", 32 * 4096**2, None),
    ("a @ b", "128 x 896, 896 x 128", "128 x 896 x 128", 128 * 896 * 128, None),
    (
        "F.conv2d(a, b)",
        "3 x 3, 320 to 320, 64 x 64",
        "3 x 3, 320 to 320, 64 x 64",
        9 * 320**2 * 64**2,
        "conv2d 3x3, 320 ch, 64 x 64",
    ),
)


def memory(s, y):
    """A core's L1 to scale: what stays, and what each command lays out itself."""
    c = s.c
    whole, room, buffers, arena = measured.CORE_MEMORY
    scale, at = (END - LEFT) / whole, LEFT
    s.text(LEFT, y + 12, "a core's memory, 1.5 MB", 12, None, True)
    for size, hue, name in (
        (whole - room, "m", "program"),
        (buffers - arena, "g", ""),
        (arena, OUT, "each command lays out its own buffers"),
        (room - buffers, None, "free"),
    ):
        wide = size * scale
        fill, edge = (c[hue][2], c[hue][0]) if hue else ("none", c["line"])
        s.rect(
            at, y + 20, wide - 1.5, 28, fill, edge, rx=4, dash=None if hue else "3 3"
        )
        s.text(at + wide / 2, y + 38, name, 12, None, hue == "m", anchor="middle")
        at += wide
    s.text(LEFT, y + 66, "every kernel, there since the start", 12, c["m"][0], True)


class Cores:
    """The 120 cores in small, with room where k is shared out."""

    def __init__(self, x, y, plan):
        self.x, self.y, self.plan = x, y, plan
        self.half = plan["cell"][1] // plan["split"][1] if plan["split"][1] > 1 else 99

    def box(self, col, row):
        """A core's tile."""
        return (
            self.x + col * PITCH + (6 if col > 5 else 0),
            self.y + row * PITCH + (16 if row >= self.half else 0),
        )

    def mid(self, col, row):
        """Its middle."""
        x, y = self.box(col, row)
        return x + TILE / 2, y + TILE / 2


def grid(s, x, y, plan):
    """The cores in the tones of their rows, and the casts of a and of b."""
    c, cores = s.c, Cores(x, y, plan)
    (across, down), (rx, ry) = plan["cell"], plan["rect"]
    edge, fill, pale = c[OUT]
    used = 0
    for core in range(120):
        row, col = divmod(core, 12)
        px, py = cores.box(col, row)
        if col >= across or row >= down:
            s.rect(px, py, TILE, TILE, c["cell"], rx=3)
            continue
        used += 1
        high = down // ry // plan["split"][1]
        band = col // rx + row // ry % high
        s.rect(px, py, TILE, TILE, pale if band % 2 == 0 else fill, edge, rx=3)
        if plan["share"] == (1, 1):  # each core reads its own columns of b
            s.dot(px + TILE / 2, py + TILE / 2, B)
    assert used == plan["cores"]
    # a: from the caster to the cores with the same rows; b: to those with the same
    # columns, from the other end, on the other network
    for top in range(0, down, ry):
        x1, y1 = cores.mid(0, top)
        if rx > 1:
            x1, y1 = cores.mid(rx - 1, top + ry - 1)
            s.line(x1, y1, x1, cores.box(0, top)[1], A, 2.4)
            s.line(x1, y1, cores.box(0, top)[0], y1, A, 2.4)
            continue
        col = 2 if plan["share"][0] > 4 else 1
        x1, y1 = cores.mid(col, top)
        s.line(x1, y1, x1, cores.box(col, top + ry - 1)[1] + TILE, A, 2.4)
    if plan["share"][0] > 1:
        for top in range(0, down, ry):
            row = top + ry - 2
            x1, y1 = cores.mid(plan["share"][0] - 1, row)
            s.line(x1, y1, cores.box(0, row)[0], y1, B, 2.4)
    if plan["split"][1] > 1:
        at = (cores.mid(0, 0)[0] + cores.mid(across - 1, 0)[0]) / 2
        middle = cores.box(0, cores.half)[1] - 9
        left, right = cores.box(0, 0)[0], cores.box(across - 1, 0)[0] + TILE
        s.line(left, middle, right, middle, K, 1.2, "3 3", head=False)
        s.rect(at - 8, middle - 8, 16, 16, c[K][0], rx=8, layer=2)
        s.write(at, middle + 4.5, "+", 14, c["ink"], True, False, "middle", 2)


def call(s, x, y, line, shapes, name, work, known):
    """One call: its line, its cut, what a core takes at a time, its time."""
    c, plan = s.c, measured.CUTS[name]
    s.rect(x, y, WIDE, HIGH, c["bg"], c["rule"], rx=10, sw=1.5)
    s.text(x + 14, y + 21, line, 12, None, True, mono=True)
    s.text(x + 14, y + 38, shapes, 12)
    grid(s, x + 20, y + 48, plan)
    used = plan["cores"]
    m, n, k = plan["block"]
    rows = "k" if plan["block_t"] == 1 else f"k {plan['block_t']} x"
    size = f"{m} x {n} tiles, {rows} {k}"
    us = measured.OPERATORS_US[known or f"matmul {name}"][0]
    share = 100 * work / measured.MATRIX_UNITS / us
    base = y + HIGH - 28
    s.text(x + 14, base, f"{used} cores", 12, None, True)
    s.text(x + WIDE - 14, base, size, 12, anchor="end")
    s.text(x + 14, base + 17, f"{us:g} µs", 12, None, True)
    s.text(x + WIDE - 14, base + 17, f"{share:.0f} % of the units", 12, anchor="end")


def key(s, x, y):
    """What the tones and the lines of the grids say."""
    c = s.c
    rows = (
        ("tones", "one tone: the same rows of a"),
        (A, "a, cast to them"),
        (B, "b, cast to the same columns"),
        ("dot", "b, each core reads its own"),
        ("plus", "k in two parts, then summed"),
        ("idle", "not needed"),
    )
    for i, (kind, text) in enumerate(rows):
        top = y + 36 + 36 * i
        if kind == "tones":
            for j in range(2):
                s.rect(x + 14 + 17 * j, top, 14.5, 14.5, c[OUT][2 - j], c[OUT][0], rx=3)
        elif kind == "dot":
            s.rect(x + 22, top, 14.5, 14.5, c[OUT][2], c[OUT][0], rx=3)
            s.dot(x + 29, top + 7.2, B)
        elif kind == "plus":
            s.rect(x + 21, top - 1, 16, 16, c[K][0], rx=8)
            s.text(x + 29, top + 11.5, "+", 14, c["ink"], True, anchor="middle")
        elif kind == "idle":
            s.rect(x + 22, top, 14.5, 14.5, c["cell"], rx=3)
        else:
            s.line(x + 13, top + 7, x + 45, top + 7, kind, 2.4)
        s.text(x + 56, top + 11.5, text, 12)


def draw(theme):
    """The page."""
    s = Svg(theme, "Another shape: other words, the same program")
    gap = (END - LEFT - 3 * WIDE) / 2
    height = 118 + 2 * HIGH + 12 + 14
    title = "another shape: other words, the same program"
    panel_frame(s, 2, height, title, "docs/measure/deals.cpp", OUT)
    memory(s, 36)
    for i, one in enumerate(CALLS):
        row, col = divmod(i, 3)
        call(s, LEFT + col * (WIDE + gap), 120 + row * (HIGH + 12), *one)
    key(s, LEFT + 2 * (WIDE + gap), 120 + HIGH + 12)
    return s.finish(height + 4)


if __name__ == "__main__":
    write("cuts", draw)
