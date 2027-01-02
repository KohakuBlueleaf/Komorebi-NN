"""docs/images/own-cut-{light,dark}.svg, and its tall form for phones: two cuts of the
tiles of y = (x @ w1) * silu(x @ w2) for the 120 cores, as ByColumn and ByBlock of
examples/own_kernel_cut.py make them. python docs/images/own_cut.py"""

import measured
from card import Svg, W, write
from draw import width

ROWS, INNER, COLUMNS = 512, 32, 64  # tiles of x's height, of x's width, of y's width
HIGH, WIDE = 13, 6  # a block of y in tiles, as cut() of the example gives it
ROUNDS = -(-ROWS // (10 * HIGH))
X, WS, CORE, ONE = "l", "e", "a", "k"  # x, the weights, a core's tiles, the one shown
PITCH, TILE, PANEL, HEIGHT, TALL = 19, 16.5, 395, 330, 400
TENSOR = (28, 74, 34, 132)  # drawn: x's width, y's width, the weights' height, y's


def size(tiles):
    """The bytes of bf16 tiles, in words."""
    mib = tiles * 2048 / 2**20
    return f"{mib / 1024:.0f} GiB" if mib >= 1024 else f"{mib:.0f} MiB"


def part(s, x, y, w, h, hue, pieces):
    """A tensor, and the pieces of it that the core shown takes: (x, y, w, h)."""
    c = s.c
    s.rect(x, y, w, h, c["cell"], c["rule"], rx=2)
    for px, py, pw, ph in pieces:
        s.rect(x + px, y + py, pw, ph, c[hue][0], rx=1)


def tensors(s, x, y, columns, rows):
    """x, the weights over y, and of each what one core takes, as (from, to) in parts of
    the whole."""
    xw, yw, wh, yh = TENSOR
    left, top = x + xw + 8, y + wh + 24
    across = [(a * yw, 0, max((b - a) * yw, 3), wh) for a, b in columns]
    bands = [(a * yh, max((b - a) * yh, 3)) for a, b in rows]
    part(s, left, y, yw, wh, WS, across)
    part(s, x, top, xw, yh, X, [(0, t, xw, h) for t, h in bands])
    made = [(a[0], t, a[2], h) for a in across for t, h in bands]
    part(s, left, top, yw, yh, CORE, made)
    s.text(left, y - 6, "w1, w2", 12, s.c[WS][0], True, mono=True)
    s.text(x, top - 6, "x", 12, s.c[X][0], True, mono=True)
    s.text(left, top - 6, "y", 12, s.c[CORE][0], True, mono=True)


class Cores:
    """The 120 cores in small."""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def box(self, col, row):
        """A core's corner."""
        return self.x + col * PITCH + (6 if col > 5 else 0), self.y + row * PITCH

    def mid(self, col, row):
        """Its middle."""
        x, y = self.box(col, row)
        return x + TILE / 2, y + TILE / 2

    def draw(self, s, works, one):
        """All of them; those that have tiles of y, and the one shown."""
        c = s.c
        for core in range(120):
            row, col = divmod(core, 12)
            x, y = self.box(col, row)
            if not works(col, row):
                s.rect(x, y, TILE, TILE, c["cell"], rx=3)
                continue
            s.rect(x, y, TILE, TILE, c[CORE][1], c[CORE][0], rx=3)
        x, y = self.box(*one)
        s.rect(x, y, TILE, TILE, c[CORE][2], c[ONE][0], rx=3, sw=2.4)


def by_column(s, x, y):
    """A column of y a core; each reads all of x."""
    one = (3, 2)
    j = one[1] * 12 + one[0]
    tensors(s, x, y, [(j / COLUMNS, (j + 1) / COLUMNS)], [(0, 1)])
    cores = Cores(x + 138, y)
    cores.draw(s, lambda col, row: row * 12 + col < COLUMNS, one)
    for core in range(COLUMNS):
        at, over = cores.mid(core % 12, core // 12)
        s.dot(at - 3.6, over, X)
        s.dot(at + 3.6, over, WS)


def by_block(s, x, y):
    """A block of y a core and round; x goes along the rows, the weights up."""
    col, row = one = (4, 3)
    tensors(
        s,
        x,
        y,
        [(col * WIDE / COLUMNS, (col + 1) * WIDE / COLUMNS)],
        [
            ((10 * k + row) * HIGH / ROWS, (10 * k + row + 1) * HIGH / ROWS)
            for k in range(ROUNDS)
        ],
    )
    cores = Cores(x + 138, y)
    used = -(-COLUMNS // WIDE)
    cores.draw(s, lambda col, row: col < used, one)
    end = cores.box(used - 1, 0)[0] + TILE
    for r in range(10):
        here = r == row
        at, over = cores.mid(0, r)
        at -= 3.6 * (r == 9)  # the corner core reads both
        s.dot(at, over, X)
        s.line(at, over, end, over, X, 2.6 if here else 1, head=here)
    for k in range(used):
        here = k == col
        at, over = cores.mid(k, 9)
        at += 3.6 * (k == 0)
        s.dot(at, over, WS)
        s.line(at, over, at, cores.box(k, 0)[1], WS, 2.6 if here else 1, head=here)


CUTS = (
    (
        "cut by columns",
        by_column,
        (
            f"{COLUMNS} cores make a column each, {120 - COLUMNS} have none",
            f"each reads all of x, twice: {size(2 * COLUMNS * ROWS * INNER)} in all",
        ),
        "one core, by columns",
    ),
    (
        "cut by blocks",
        by_block,
        (
            f"{10 * -(-COLUMNS // WIDE)} cores make {HIGH} x {WIDE} tiles a round,"
            f" in {ROUNDS} rounds",
            f"x is read once, {size(ROWS * INNER)}, and passed on",
        ),
        "one core, by blocks",
    ),
)


def panel(s, x, y, cut):
    """One cut: a core's part, the cores, what is read, the time."""
    c = s.c
    title, draw, said, name = cut
    us = measured.OWN_US[name]
    s.rect(x, y, PANEL, HEIGHT, c["box"], c[CORE][0], rx=14, sw=1.75, layer=0)
    s.text(x + 14, y + 25, title, 16, c[CORE][0], True)
    s.text(x + PANEL - 14, y + 25, "the 120 cores", 12, c["mute"], anchor="end")
    draw(s, x + 14, y + 58)
    for k, line in enumerate(said):
        s.text(x + 14, y + 270 + 17 * k, line, 12.5)
    time = f"{us / 1000:.1f} ms"
    room = PANEL - 28 - width(time, 14, True) - 8
    long = room * us / max(measured.OWN_US[each[3]] for each in CUTS)
    s.rect(x + 14, y + 300, long, 16, c[CORE][0], rx=3)
    s.text(x + 14 + long + 8, y + 313, time, 14, None, True)


def key(s, x, y, limit):
    """What the dots and lines say; returns its end."""
    c = s.c
    for kind, text in (
        ("one", "its tiles are at the left"),
        (X, "reads x from DRAM"),
        (WS, "reads the weights"),
        ("cast", "passes them on"),
        ("idle", "no tiles of its own"),
    ):
        wide = (38 if kind == "cast" else 22) + 8 + width(text)
        if x + wide > limit:
            x, y = 6, y + 24
        if kind == "one":
            s.rect(x + 2, y, TILE, TILE, c[CORE][2], c[ONE][0], rx=3, sw=2.4)
        elif kind == "idle":
            s.rect(x + 2, y, TILE, TILE, c["cell"], rx=3)
        elif kind == "cast":
            s.line(x, y + 4, x + 32, y + 4, X, 2.2)
            s.line(x, y + 13, x + 32, y + 13, WS, 2.2)
        else:
            s.dot(x + 11, y + 8, kind)
        s.text(x + wide - width(text), y + 12.5, text, 12)
        x += wide + 20
    return y + 20


TITLE = "Two cuts of one computation for the 120 cores"


def wide_form(theme):
    """Both side by side."""
    s = Svg(theme, TITLE, markers=X + WS)
    for k, cut in enumerate(CUTS):
        panel(s, 2 + k * (W - 4 - PANEL), 2, cut)
    return s.finish(key(s, 6, HEIGHT + 14, W - 4) + 2)


def tall_form(theme):
    """One under the other."""
    s = Svg(theme, TITLE, markers=X + WS, width=TALL)
    for k, cut in enumerate(CUTS):
        panel(s, 2, 2 + k * (HEIGHT + 10), cut)
    return s.finish(key(s, 6, 2 * HEIGHT + 24, TALL - 4) + 2)


if __name__ == "__main__":
    write("own-cut", wide_form)
    write("own-cut-tall", tall_form)
