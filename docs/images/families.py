"""docs/images/families-{light,dark}.svg: torch's own table of operators as areas, one
for each kernel family that runs them, and how the cores of a family work together.
python docs/images/families.py"""

import measured
from card import (
    BOX_X,
    FAMILY,
    RIGHT,
    SANS,
    Frag,
    Svg,
    card_tiles,
    core_at,
    key_row,
    panel_frame,
    stack,
    width,
    write,
)

LEFT = BOX_X + 14
END = RIGHT - 14
HUE = {**FAMILY, "random": "w", "sort": "k", "view": "g", "scan": "b"}
# family -> (its name in the figure, operators of it)
SAID = {
    "map": ("maps", ["add, exp, gelu", "where, casts", "comparisons"]),
    "reduce": ("reductions", ["sum, mean", "amax, var"]),
    "view": ("views, no kernel", ["view, permute", "expand, chunk"]),
    "product": ("products", ["matmul, conv2d", "fft"]),
    "move": ("moves", ["cat, flip", "gather"]),
    "scatter": ("scatters", ["index_add"]),
    "random": ("draws", ["randn"]),
    "normalize": ("norms", ["softmax"]),
    "sort": ("sorts", ["topk"]),
    "scan": ("scans", ["cumsum"]),
    "attention": ("attention", []),
    "missing": ("missing", ["svd, inv, det", "special.bessel_j0"]),
}


def columns(sizes, x, y, w, h):
    """[(name, x, y, w, h)]: the areas in columns or rows, each as square as it gets."""
    left, total, out = list(sizes), sum(size for _, size in sizes), []
    while left:
        tall = w >= h  # the next strip stands at the left, else it lies on top
        side = h if tall else w
        best, worst = 1, float("inf")
        for n in range(1, len(left) + 1):
            part = sum(size for _, size in left[:n]) / total * w * h / side
            ratios = [part / (size / total * w * h / part) for _, size in left[:n]]
            ratio = max(max(r, 1 / r) for r in ratios)
            if ratio > worst:
                break
            best, worst = n, ratio
        strip, left = left[:best], left[best:]
        here = sum(size for _, size in strip)
        thick, at = here / total * (w if tall else h), 0
        for name, size in strip:
            long = size / here * side
            out.append(
                (name, x, y + at, thick, long)
                if tall
                else (name, x + at, y, long, thick)
            )
            at += long
        if tall:
            x, w = x + thick, w - thick
        else:
            y, h = y + thick, h - thick
        total -= here
    return out


def cell(s, name, x, y, w, h):
    """A family's area, its name, count and some operators where they fit."""
    c, count = s.c, measured.FAMILIES[name]
    title, some = SAID[name]
    x, y, w, h = x + 1, y + 1, w - 2, h - 2
    ink = c["ink"]
    if name in ("missing", "view"):
        ink = c["fg"]
        s.rect(x, y, w, h, c["bg"] if name == "missing" else c["cell"], c["rule"])
    else:
        s.rect(x, y, w, h, c[HUE[name]][0])
    if name == "missing":  # hatched
        for k in range(1, int((w + h) / 12)):
            a, b = k * 12, max(0, k * 12 - h)
            top, end = min(a, h), min(a, w)
            s.line(x + b, y + top, x + end, y + max(0, a - w), c["line"], 1, head=False)
        s.rect(x + 6, y + 6, w - 12, 60, c["bg"], layer=2)
        for k, line in enumerate((f"{title} {count}", *some)):
            s.add(
                f'<text x="{x + 12:.1f}" y="{y + 22 + 17 * k:.1f}" font-size="12" '
                f'font-family="{SANS}" fill="{ink}" '
                f'font-weight="{400 if k else 600}">{line}</text>',
                2,
            )
        return
    if width(f"{title} {count}", 12, True) + 12 > w:
        s.text(x + 5, y + 16, title, 11, ink, True)
        s.text(x + 5, y + 30, str(count), 11, ink)
        return
    s.text(x + 8, y + 18, f"{title} {count}", 12, ink, True)
    for i, line in enumerate(some):
        if y + 36 + 16 * i < y + h - 4 and width(line) < w - 12:
            s.text(x + 8, y + 35 + 16 * i, line, 12, ink)


def panel_table(s, y):
    """Torch's operators as areas."""
    counts, high = measured.FAMILIES, 222
    runs = sum(counts.values()) - counts["missing"]
    said = f"{runs} of the {sum(counts.values())} operators in torch's test table run"
    panel_frame(s, y, high + 46, said, "an area is a count of operators", "a")
    there = {k: v for k, v in counts.items() if k != "missing"}
    sizes = sorted(there.items(), key=lambda pair: -pair[1])
    wide = (END - LEFT) * runs / sum(counts.values())
    for place in columns(sizes, LEFT, y + 34, wide - 5, high):
        cell(s, *place)
    cell(s, "missing", LEFT + wide, y + 34, END - LEFT - wide, high)
    return high + 46


def between(s, frag, a, b, hue, dash=None, shift=0.0):
    """An arrow from the tile a to the tile b."""
    ax, ay, w, h = frag.box(*a)
    bx, by, _, _ = frag.box(*b)
    if ay == by:
        side = w if bx > ax else 0
        y = ay + h / 2 + shift
        s.line(ax + side, y, bx + w - side, y, hue, 1.8, dash)
    else:
        s.line(
            ax + w / 2 + shift,
            ay + h / 2,
            bx + w / 2 + shift,
            by + h / 2,
            hue,
            1.8,
            dash,
        )


def arrows(s, name, frag):
    """How a family's cores get and give, on the piece of the card."""
    if name == "map":
        between(s, frag, (0, 3), (3, 3), "y", shift=-3)
        between(s, frag, (3, 3), (0, 3), "w", shift=4)
        between(s, frag, (0, 5), (5, 5), "y", shift=-3)
        between(s, frag, (5, 5), (0, 5), "w", shift=4)
    elif name == "reduce":
        for column in range(1, 7):
            a, b = frag.box(column, 5), frag.box(column, 2)
            x = a[0] + a[2] / 2
            s.line(x, a[1] + 9, x, b[1] + b[3] + 1, "b", 1.8)
    elif name == "normalize":
        for row, column in ((2, 2), (4, 4)):
            between(s, frag, (0, row), (column, row), "y", shift=-3)
            between(s, frag, (column, row), (0, row), "r", shift=4)
    elif name == "move":
        for row in (2, 3, 5):
            a, b = frag.box(0, row), frag.box(4, 4)
            s.line(a[0] + a[2], a[1] + 8, b[0] - 1, b[1] + 4 + row, "y", 1.6)
        between(s, frag, (4, 4), (0, 4), "y", shift=5)
    elif name == "scatter":
        for row in range(2, 6):
            between(s, frag, (0, row), ((5, 2, 6, 3)[row - 2], row), "y")
    elif name == "sort":
        for row in (2, 3, 4, 5):
            for column in (2, 4, 6):
                between(s, frag, (column, row), (column - 1, row), "k")


def small(s, x, y, name):
    """One family: a piece of the card, a call, how it runs, its time."""
    c, hue = s.c, HUE[name]
    call, said, cores, us = HOW[name]
    s.rect(x, y, 379, 112, c["bg"], c["line"], rx=5)
    columns = [9, 11, 12, 13, 14, 15, 16] if name == "exchange" else list(range(7))
    rows = [8, 9, 10, 11] if name == "exchange" else [2, 3, 4, 5]
    frag = Frag(s, x + 10, y + 16, columns, rows, 21, 19, False)
    if name == "exchange":
        carry = frag.box(16, 11)
        s.line(
            frag.box(9, 11)[0] + 19,
            carry[1] + 14,
            frag.box(15, 11)[0] - 1,
            carry[1] + 14,
            "p",
            2,
        )
        s.line(
            carry[0] + 19, carry[1] + 9, carry[0] + 34, carry[1] + 9, "p", 2, tail=True
        )
        a = frag.box(14, 11)
        s.line(a[0] + 9, a[1] + 5, frag.box(15, 11)[0] + 1, a[1] + 5, "k", 1.4)
    else:
        arrows(s, name, frag)
    lit = range(cores) if name != "exchange" else [117]
    hot = {core_at(k): hue for k in lit}
    strong = {core_at(k) for k in range(8)} if name == "reduce" else set()
    if name == "exchange":
        strong = {core_at(117)}
    card_tiles(s, frag, hot, strong=strong, soft=set(hot) - strong, compact=True)
    if name == "exchange":
        for k, index in enumerate((118, 119)):
            px, py, w, h = frag.box(*core_at(index))
            s.rect(px, py, w, h, c["bg"], c["fg"], rx=3, sw=1.4)
            s.text(px + w / 2, py + 14, f"L{k}", 11, c["fg"], True, anchor="middle")
    tx = x + 176
    title = SAID[name][0] if name in SAID else "exchanges"
    s.text(tx, y + 19, title.split(",")[0], 12.5, c[hue][0], True)
    value = "no call" if us == 0 else "not measured yet" if us is None else micro(us)
    s.text(
        x + 369,
        y + 19,
        value,
        12.5,
        c["fg"] if us else c["mute"],
        bool(us),
        anchor="end",
    )
    s.text(tx, y + 38, call, 11, mono=True)
    for k, line in enumerate(said):
        s.text(tx, y + 58 + 17 * k, line, 12, c["mute"])


def micro(us):
    """A time in us or ms."""
    return f"{us:.0f} µs" if us < 1000 else f"{us / 1000:.3g} ms"


T = measured.FAMILY_US
# family -> (a call, how it runs, the cores of its first command, its time)
HOW = {
    "map": (
        "x + y",
        (
            "A core reads its pages of x",
            "and y and writes the same",
            "pages of the sum.",
        ),
        120,
        T["map"],
    ),
    "reduce": (
        "x.sum((0, 1))",
        (
            "120 cores sum a part each,",
            "8 cores add up the parts,",
            "one for each page made.",
        ),
        120,
        T["reduce"],
    ),
    "normalize": (
        "F.layer_norm(x, (256,))",
        (
            "A core holds whole rows and",
            "makes mean, spread and result",
            "from one reading of x.",
        ),
        120,
        T["normalize"],
    ),
    "move": (
        "y.copy_(x.mT)",
        (
            "A core makes whole pages and",
            "fetches each piece of them",
            "from the page it is in.",
        ),
        120,
        T["move"],
    ),
    "scatter": (
        "rows.index_add_(0, at, x)",
        (
            "86 cores own 3 pages of rows",
            "each. All read the index and",
            "add what lands in their own.",
        ),
        86,
        T["scatter"],
    ),
    "sort": (
        "line.sort()",
        (
            "114 cores sort 9,216 values",
            "each, then 7 rounds merge",
            "the runs two and two.",
        ),
        114,
        T["sort"],
    ),
    "exchange": (
        "mesh([0, 1])",
        (
            "One core names the pages,",
            "the link cores L carry them",
            "from DRAM to DRAM.",
        ),
        120,
        T["exchange"],
    ),
    "view": (
        "x.mT",
        (
            "Sizes and strides change, no",
            "number moves. The next call",
            "reads through them.",
        ),
        0,
        0,
    ),
}


def panel_cores(s, y):
    """How the cores of each family get and give."""
    height = 34 + 4 * 120 + 24
    said = "how the cores of a family work together, and one call's time"
    panel_frame(s, y, height, said, "docs/measure/families.py", "a")
    for k, name in enumerate(HOW):
        small(s, LEFT + k % 2 * 391, y + 34 + k // 2 * 120, name)
    s.text(
        LEFT,
        y + height - 9,
        "x, y: 128 x 256 x 256 in bf16. rows: 1,024 x 256. line: 1,048,576 in fp32."
        " The exchange: 4 MiB each way.",
        12,
        s.c["mute"],
    )
    return height


def draw(theme):
    """The figure in one theme."""
    s = Svg(
        theme, "Torch's operators by kernel family, and how each family's cores work"
    )
    bottom = stack(s, [panel_table, panel_cores])
    end = key_row(
        s,
        bottom + 2,
        [
            ("y", "read from DRAM"),
            ("b", "a part to the core that adds it, by DRAM"),
            ("p", "over the links"),
            ("dram", "DRAM bank"),
        ],
        [
            "The lit cores are the planner's for the call named"
            " (docs/measure/plans.cpp); products and attention have figures of their"
            " own."
        ],
    )
    return s.finish(int(end + 8))


if __name__ == "__main__":
    write("families", draw)
