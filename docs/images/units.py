"""docs/images/core-units-{light,dark}.svg: the five processors of one core at work on
silu(x @ w + b), and what one call saves. python docs/images/units.py"""

import measured
from card import BOX_X, RIGHT, Svg, panel_frame, write
from draw import width

LEFT, END = BOX_X + 14, RIGHT - 14
X = LEFT + 104  # where time begins
SPAN = 5.05  # chunks
SLOT = (END - X) / SPAN  # the time of a chunk
A, B, OUT, ENDS = "w", "y", "a", "r"  # x, the weight, the sums, the formula


def part(s, lane, a, b, hue, text=None, full=False, high=26):
    """A piece of work from time a to b of a lane, in `hue`."""
    c = s.c
    x, w = X + a * SLOT, (b - a) * SLOT - 2
    s.rect(x, lane, w, high, c[hue][0 if full else 2], c[hue][0], rx=3)
    if text:
        ink = c["ink"] if full else c["fg"]
        s.text(x + w / 2, lane + high / 2 + 4, text, 12, ink, full, anchor="middle")


def lanes(s, y):
    """Three chunks through the core; returns the y under them."""
    c = s.c
    names = [
        ("mover A", "x", 0),
        ("mover B", "w, results", 36),
        ("unpack", "", 84),
        ("math", "x @ w", 120),
        ("Dst", "first half", 168),
        ("", "second half", 204),
        ("pack", "+ b, silu", 252),
    ]
    at = {}
    for name, note, down in names:
        top = y + down
        at[name or "second"] = top
        if name:
            s.text(LEFT, top + (12 if note else 17), name, 12, None, True)
        if note:
            s.text(LEFT, top + (26 if name else 17), note, 12, c["mute"])
        s.rect(X, top, END - X, 26, c["cell"], rx=3)
    for n in range(1, 4):  # the movers are a chunk ahead
        part(s, at["mover A"], n - 1, n - 0.5, A, f"read {n}")
        part(s, at["mover A"], n - 0.5, n, A, f"cast {n}", True)
        part(s, at["mover B"], n - 1, n - 0.755, B, "read")
        part(s, at["mover B"], n - 0.755, n - 0.5, B, "cast", True)
        part(s, at["mover B"], n + 1.54, n + 1.96, ENDS, "write")
        part(s, at["unpack"], n - 0.04, n + 0.92, "g", str(n))
        for half in range(2):  # math fills one half while pack empties the other
            lane = at["second" if half else "Dst"]
            begin = n + half / 2
            part(s, lane, begin, begin + 0.5, OUT, "sums", True)
            part(s, lane, begin + 0.5, begin + 1, ENDS, "silu", True)
            part(s, at["math"], begin, begin + 0.5, OUT, str(n), True)
            part(s, at["pack"], begin + 0.5, begin + 1, ENDS, str(n), True)
            x = X + (begin + (0.07 if half else 0.25)) * SLOT  # past the words
            s.line(x, at["math"] + 27, x, lane - 1, OUT)
            x = X + (begin + (0.75 if half else 0.93)) * SLOT
            s.line(x, lane + 27, x, at["pack"] - 1, ENDS)
    # a moment in which all of them work
    x, w = X + 2.5 * SLOT - 2, 0.5 * SLOT + 2
    s.rect(x, y - 8, w, 294, "none", c["fg"], rx=6, sw=1.75, dash="5 3", layer=2)
    return y + 284


def saved(s, y):
    """The product and the silu as two calls and as one, to scale."""
    c, us = s.c, measured.ENDS_US
    x, scale = X, (END - X - 70) / us["two"]
    first = us["product"] * scale
    s.text(LEFT, y + 18, "two calls", 12, None, True)
    s.rect(x, y, first - 12, 27, c[OUT][0], rx=3)
    s.text(x + first / 2, y + 18, "product", 12, c["ink"], True, anchor="middle")
    s.rect(x + first + 12, y, us["two"] * scale - first - 12, 27, c[ENDS][0], rx=3)
    middle = x + (first + us["two"] * scale) / 2
    s.text(middle, y + 18, "silu", 12, c["ink"], True, anchor="middle")
    s.text(x + us["two"] * scale + 8, y + 18, f"{us['two']} µs", 12, None, True)
    s.rect(x + first - 44, y + 46, 88, 22, c["dram"], rx=3)
    s.text(x + first, y + 61, "DRAM", 12, anchor="middle")
    s.line(x + first - 24, y + 28, x + first - 24, y + 44, B)
    s.line(x + first + 24, y + 45, x + first + 24, y + 29, B)
    s.text(LEFT, y + 98, "one call", 12, None, True)
    wide = us["one"] * scale
    s.rect(x, y + 80, wide, 13.5, c[OUT][0], rx=3)
    s.rect(x, y + 94.5, wide, 13.5, c[ENDS][0], rx=3)
    s.text(x + wide + 8, y + 98, f"{us['one']} µs", 12, None, True)
    s.text(END, y + 98, "2 x 1,024 x 1,280 to 5,120", 12, c["mute"], anchor="end")
    return y + 110


def draw(theme):
    """The page."""
    s = Svg(theme, "One core: five processors work at once")
    bottom = saved(s, lanes(s, 62) + 26)
    title = "one core, five processors, no waiting"
    panel_frame(s, 2, bottom + 12, title, "silu(x @ w + b)", OUT)
    items = [
        (A, "x"),
        (B, "the weight"),
        (OUT, "the sums"),
        (ENDS, "the formula and the result"),
    ]
    c, x, y = s.c, BOX_X + 4, bottom + 28
    for hue, name in items:
        s.rect(x, y, 22, 16, c[hue][0], rx=5)
        s.text(x + 30, y + 13, name, 12)
        x += 52 + width(name)
    s.rect(x, y, 22, 16, "none", c["fg"], rx=4, sw=1.75, dash="5 3")
    s.text(x + 30, y + 13, "all at work", 12)
    return s.finish(y + 20)


if __name__ == "__main__":
    write("core-units", draw)
