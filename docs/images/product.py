"""docs/images/product-{light,dark}.svg: one kernel for matrix products and
convolutions: their common form, the card cut for one of them, a core at work, the
times. python docs/images/product.py"""

import math

import measured
from card import (
    BOX_X,
    RIGHT,
    Frag,
    Svg,
    card_tiles,
    code_rows,
    core_at,
    dram_name,
    key_row,
    lines,
    panel_frame,
    stack,
    write,
)

LEFT = BOX_X + 14
END = RIGHT - 14
KERNEL = "src/komorebi_nn/kernels/contract/"
A, K, B, OUT = "l", "k", "e", "a"  # a's rows, the sum, b's columns, the result
ROW = 98  # an operator's height
AX, AW = 330, 240  # a's row
BX, BH = 634, 74  # b's column
OX = 726  # the result


def shade(s, tap, taps):
    """A tap's colour: the same in the input and along k."""
    return s.c[K][0 if tap % 2 == 0 or taps == 1 else 1]


def matmul(s, x, y):
    """A matrix; row i is lit."""
    for row in range(6):
        fill = s.c[K][0] if row == 2 else s.c["cell"]
        s.rect(x, y + 4 + row * 12, 110, 9.5, fill, rx=2)


def one(s, x, y):
    """A line of places; three neighbours are lit."""
    for k in range(9):
        fill = shade(s, k - 3, 3) if 3 <= k < 6 else s.c["cell"]
        s.rect(x + k * 12.4, y + 22, 10.4, 34, fill, rx=2)


def two(s, x, y):
    """A square of places; three by three are lit."""
    for row in range(7):
        for k in range(7):
            r, q = row - 2, k - 2
            lit = 0 <= r < 3 and 0 <= q < 3
            fill = shade(s, r * 3 + q, 9) if lit else s.c["cell"]
            s.rect(x + 16 + k * 11.4, y + row * 11.4, 9.6, 9.6, fill, rx=2)


def three(s, x, y):
    """Three squares behind one another."""
    side = 10
    for depth in (2, 1, 0):
        ox, oy = x + 4 + depth * 25, y + 24 - depth * 11
        s.rect(ox - 2, oy - 2, 5 * side + 2, 5 * side + 2, s.c["bg"], s.c["line"], rx=3)
        for row in range(5):
            for k in range(5):
                r, q = row - 1, k - 1
                lit = 0 <= r < 3 and 0 <= q < 3
                fill = shade(s, depth * 9 + r * 3 + q, 27) if lit else s.c["cell"]
                s.rect(ox + k * side, oy + row * side, 8.4, 8.4, fill, rx=1.5)


FORMS = [
    ("matrix product", "row i", "F.linear, matmul", 1, matmul),
    ("1-D convolution", "3 places", "nn.Conv1d", 3, one),
    ("2-D convolution", "3 x 3 places", "nn.Conv2d", 9, two),
    ("3-D convolution", "3 x 3 x 3 places", "nn.Conv3d", 27, three),
]


def form(s, y, name, reads, called, taps, picture):
    """One operator as a row: what it reads, then a's row, b's column, the element."""
    c, middle = s.c, y + 42
    s.text(LEFT, y + 30, name, 12, None, True)
    s.text(LEFT, y + 47, reads, 12, c["mute"])
    s.text(LEFT, y + 64, called, 11.5, c["mute"], mono=True)
    picture(s, 168, y + 2)
    s.line(290, middle, AX - 8, middle, K)
    gap = 0 if taps > 9 else 1.5
    each = AW / taps
    s.rect(AX - 3, middle - 12, AW + 6, 24, "none", c[A][0], rx=4, sw=1.8)
    for t in range(taps):
        s.rect(AX + t * each, middle - 9, each - gap, 18, shade(s, t, taps), rx=1)
    length = f"k: {taps} places x channels" if taps > 1 else "k: channels"
    s.text(AX + AW / 2, middle + 29, length, 12, c["mute"], anchor="middle")
    s.text((AX + AW + BX) / 2, middle + 6, "×", 18, anchor="middle")
    s.rect(BX - 3, middle - BH / 2 - 3, 24, BH + 6, "none", c[B][0], rx=4, sw=1.8)
    for t in range(taps):
        top, high = middle - BH / 2 + t * BH / taps, BH / taps - gap / 2
        s.rect(BX, top, 18, high, shade(s, t, taps), rx=1)
    s.text((BX + 24 + OX) / 2, middle + 6, "=", 18, anchor="middle")
    s.rect(OX, middle - 38, 74, 76, c["cell"], rx=3)
    s.rect(OX, middle - 9, 74, 18, c[A][1], rx=0)
    s.rect(OX + 28, middle - 38, 18, 76, c[B][1], rx=0)
    s.rect(OX + 28, middle - 9, 18, 18, c[OUT][0], rx=2)


def panel_form(s, y):
    """Four operators as one sum."""
    c = s.c
    height = 62 + 4 * ROW + 28
    panel_frame(
        s,
        y,
        height,
        "out[i, j] = sum over k of a[i, k] b[k, j]",
        "contract/product.h",
        OUT,
    )
    s.text(168, y + 48, "what is read", 12, c[K][0], True)
    s.text(AX, y + 48, "a: row i", 12, c[A][0], True)
    s.text(BX - 20, y + 48, "b: column j", 12, c[B][0], True)
    s.text(OX + 74, y + 48, "out[i, j]", 12, c[OUT][0], True, anchor="end")
    for n, spec in enumerate(FORMS):
        top = y + 60 + n * ROW
        if n:
            s.line(LEFT, top - 4, END, top - 4, c["line"], 1, head=False)
        form(s, top, *spec)
    s.text(
        LEFT,
        y + height - 12,
        "The places under a convolution's window are laid end to end in row i. A table "
        "says which rows of the input they are.",
        12,
        c["mute"],
    )
    return height


def cells_on(s, frag, plan, named):
    """The cores in the plan's cells, their first makers full; each cell in a frame."""
    c = s.c
    across, down = plan["cell"]
    hot = {core_at(k): OUT for k in range(120)}
    hot[(8, 3)] = OUT
    soft = {
        core_at(k) for k in range(120) if (k % 12) // across % 2 == 1
    }  # neighbours told apart
    card_tiles(s, frag, hot, soft=soft, compact=not named)
    pad = 2 if named else 1.5
    for cell in range(plan["cells"]):
        first = 12 * 0 + cell * across
        columns = [core_at(first + k)[0] for k in range(across)]
        pieces = [[k for k in columns if k <= 6], [k for k in columns if k >= 11]]
        for piece in filter(None, pieces):
            a, b = frag.box(piece[0], 2), frag.box(piece[-1], 1 + down)
            s.rect(
                a[0] - pad,
                a[1] - pad,
                b[0] + b[2] - a[0] + 2 * pad,
                b[1] + b[3] - a[1] + 2 * pad,
                "none",
                c[OUT][0],
                rx=4,
                sw=1.8,
                layer=2,
            )


def panel_grid(s, y):
    """The card cut for 128 images, with one chunk on its way; the cut for 160."""
    c, (plan, other) = s.c, measured.PLANS
    big = Frag(
        s, LEFT + 20, y + 80, list(range(17)), list(range(12)), pitch=28, tile=25
    )
    height = big.bottom + 78 - y
    panel_frame(
        s,
        y,
        height,
        "the planner cuts the cores into cells; a row and a column share what they"
        " read",
        "",
        OUT,
    )
    s.text(LEFT, y + 48, "128 images: 4 cells of 3 x 10 cores", 12, None, True)
    s.text(LEFT + 238, y + 48, "each makes 256 of the 1,024 tile rows", 12, c["mute"])

    # the first chunk: a pair of banks to the makers, then cast
    def middle(index):
        x, top, w, h = big.box(*core_at(index))
        return x + w / 2, top + h / 2

    tile = big.tile
    across, down = plan["cell"]
    for cell, column in (
        (0, 0),
        (2, 9),
    ):  # a: a row's first core reads, its row gets it
        pair = {f"D{plan['banks'][cell][0] + k}" for k in range(2)}
        for row in (3, 10):
            assert dram_name(column, row) in pair  # the cell's first chunk is there
            index = 12 * (row - 2) + cell * across
            bank, (x, cy) = big.box(column, row), middle(index)
            s.line(bank[0] + tile - 9, cy + 8, x - 5, cy + 8, "y", 2.2)
            to = middle(index + across - 1)[0] + tile / 2 - 2
            s.line(x + 3, cy, to, cy, A, 2.8)
    for column in (4, 10):  # b: a column's first core reads, its ten get it
        x, top = middle(column)
        to = middle(column + 12 * (down - 1))[1] + tile / 2 - 2
        s.line(x, top + 4, x, to, B, 2.8)
    x, cy = middle(12 * 4 + 5)  # the result, back to every bank
    s.line(x + tile / 2 + 1, cy, big.box(9, 6)[0] - 2, cy, OUT, 2.4)
    cells_on(s, big, plan, True)
    banks = " · ".join(f"D{first[0]} D{first[0] + 1}" for first in plan["banks"])
    s.text(LEFT, big.bottom + 24, "first banks of the cells:", 12, None, True)
    s.text(LEFT + 158, big.bottom + 24, banks, 12, c["y"][0], True)
    s.text(
        LEFT,
        big.bottom + 42,
        "then each goes on to the next pair, so that two cells do not ask one bank at"
        " once.",
        12,
        c["mute"],
    )
    s.text(
        LEFT,
        big.bottom + 60,
        "Page p lies in bank p % 8, and a row has 8 channel tiles: k says the bank.",
        12,
        c["mute"],
    )
    # the same kernel, another shape
    x = big.right + 26
    s.text(x, y + 48, "160 images: 3 cells of 4 x 10", 12, None, True)
    small = Frag(
        s,
        x,
        y + 80,
        list(range(17)),
        list(range(12)),
        pitch=(END - x + 2) / 17,
        tile=(END - x + 2) / 17 - 2,
        heads=False,
    )
    plain(s, small, other)
    ty = small.bottom + 26
    facts = [
        ("", "128", "160"),
        ("tile rows", f"{plan['rows']:,}", f"{other['rows']:,}"),
        ("rows a core", "25 or 26", "42 or 43"),
        ("columns a core", str(plan["block"][1]), str(other["block"][1])),
        ("a block", "9 x 8 tiles", "11 x 6 tiles"),
        ("blocks", str(plan["down"]), str(other["down"])),
    ]
    for k, (name, first, second) in enumerate(facts):
        ry = ty + 19 * k
        bold = k == 0
        s.text(x, ry, name, 12, c["mute"])
        s.text(x + 186, ry, first, 12, None, bold, anchor="end")
        s.text(END, ry, second, 12, c[OUT][0], bold, anchor="end")
    return height


def plain(s, frag, plan):
    """The card in small, with a plan's cells and no labels."""
    c, (across, down) = s.c, plan["cell"]
    for row in range(12):
        for column in range(17):
            x, y, w, h = frag.box(column, row)
            if column in (0, 9):
                s.rect(x, y, w, h, c["dram"], rx=2)
            elif 2 <= row and (column <= 6 or column >= 11):
                offset = column - 1 if column <= 6 else column - 5
                cell = offset // across
                fill = c[OUT][1 if cell % 2 == 0 else 2]
                s.rect(x, y, w, h, fill, c[OUT][0], rx=2, sw=0.8)
            elif column == 8 and row in (3, 5, 7, 9):
                hue = OUT if row == 3 else "w"
                s.rect(x, y, w, h, c[hue][2], c[hue][0], rx=2, sw=1.2)
            else:
                s.rect(x, y, w, h, "none", c["line"], rx=2, dash="2 2")
    for cell in range(plan["cells"]):
        columns = [core_at(cell * across + k)[0] for k in range(across)]
        for piece in ([k for k in columns if k <= 6], [k for k in columns if k >= 11]):
            if piece:
                a, b = frag.box(piece[0], 2), frag.box(piece[-1], 1 + down)
                s.rect(
                    a[0] - 1,
                    a[1] - 1,
                    b[0] + b[2] - a[0] + 2,
                    b[1] + b[3] - a[1] + 2,
                    "none",
                    c[OUT][0],
                    rx=3,
                    sw=1.6,
                    layer=2,
                )


def panel_core(s, y):
    """A core's three processors, its memory, and the lines that do it."""
    c, plan = s.c, measured.PLANS[0]
    height = 372
    panel_frame(
        s,
        y,
        height,
        "a core: two movers bring, one matrix unit sums",
        "kernels/contract/",
        OUT,
    )
    # the memory, to scale, with who fills what
    spots = plan["memory"]
    whole = spots[-1][1]
    scale = (END - LEFT) / whole
    top = y + 166
    hues = {
        "sums": (OUT, "sums, fp32", "72 tiles"),
        "out": (OUT, "result, bf16", "72 tiles"),
        "bias": ("g", "", ""),
        "stage a": (A, "a, to cast", "2 chunks"),
        "stage b": (B, "b, to cast", "2 chunks"),
        "a": (A, "a, arrived", "3 chunks"),
        "b": (B, "b, arrived", "3 chunks"),
    }
    place = {}
    for (name, at), (_, after) in zip(spots, spots[1:], strict=False):
        hue, title, size = hues[name]
        x, w = LEFT + at * scale, (after - at) * scale
        place[name] = (x, w)
        s.rect(x, top, w - 1.5, 40, c[hue][1 if hue != "g" else 1], c[hue][0], rx=3)
        s.text(x + w / 2, top + 17, title, 12, None, True, anchor="middle")
        s.text(x + w / 2, top + 33, size, 11.5, c["mute"], anchor="middle")
    s.text(
        LEFT,
        top + 56,
        f"its memory for this product, {whole / 1000:.0f} KB, to scale; the bias is the"
        " narrow piece",
        12,
        c["mute"],
    )
    # who works on it
    boxes = [
        (
            LEFT,
            246,
            OUT,
            "matrix unit",
            "9 x 2 tiles by 2 x 8, onto the sums",
            "matmul_block, 4 of the sums at a time",
        ),
        (
            LEFT + 262,
            246,
            A,
            "mover A",
            "reads x's chunk in its turn, casts it",
            "along the row, 3 cores",
        ),
        (
            LEFT + 524,
            246,
            B,
            "mover B",
            "reads the weight's, casts it; writes",
            "down the column, 10 cores",
        ),
    ]
    for x, w, hue, name, does, how in boxes:
        s.rect(x, y + 38, w, 62, c["bg"], c[hue][0], rx=5, sw=1.6)
        s.text(x + 10, y + 55, name, 12, c[hue][0], True)
        s.text(x + 10, y + 73, does, 12)
        s.text(x + 10, y + 90, how, 11.5, c["mute"])

    def mid(name, part=0.5):
        x, w = place[name]
        return x + w * part

    s.line(mid("sums", 0.3), y + 101, mid("sums", 0.3), top - 2, OUT, tail=True)
    s.poly(
        [
            (LEFT + 210, y + 101),
            (LEFT + 210, y + 132),
            (mid("out"), y + 132),
            (mid("out"), top - 2),
        ],
        OUT,
    )
    s.line(mid("stage a"), y + 101, mid("stage a"), top - 2, A)
    s.poly(
        [
            (LEFT + 560, y + 101),
            (LEFT + 560, y + 124),
            (mid("stage b"), y + 124),
            (mid("stage b"), top - 2),
        ],
        B,
    )
    s.curve(
        mid("stage a", 0.6),
        top - 2,
        mid("stage b", 0.7),
        top - 30,
        mid("a", 0.4),
        top - 2,
        A,
        dash="5 3",
    )
    s.curve(
        mid("stage b", 0.7),
        top - 2,
        mid("a", 0.8),
        top - 48,
        mid("b", 0.5),
        top - 2,
        B,
        dash="5 3",
    )
    s.text(END, y + 116, "a cast lands in all of them", 12, c["mute"], anchor="end")
    # the lines
    rows = [
        *lines(
            "src/komorebi_nn/kernels/kernels.py",
            ("def product(self):", False, "one handler", "for all four", "kernels.py"),
        ),
        *lines(
            KERNEL + "stream.hpp",
            (
                "noc_async_write_multicast_loopback_src(",
                True,
                "cast",
                "by the mover that read it",
                "stream.hpp",
            ),
        ),
        *lines(
            KERNEL + "multiply.hpp",
            ("for (uint32_t i = 0; i < chunks; ++i, ++at) {", False),
            None,
            (
                "    if (!multiply(chunk, at, summed)) {",
                True,
                "sum",
                "one chunk onto the sums in L1",
                "multiply.hpp",
            ),
        ),
    ]
    code_rows(s, LEFT + 10, y + 236, OUT, rows, limit=END)
    s.text(
        LEFT,
        y + height - 12,
        "Four chunks of two channel tiles make a block of 9 x 8 tiles; three blocks"
        " make the core's part.",
        12,
        c["mute"],
    )
    return height


def panel_plot(s, y):
    """Time against multiplications, with the matrix units' own bound."""
    c = s.c
    height = 350
    panel_frame(
        s,
        y,
        height,
        "how near the matrix units' own speed",
        "docs/internals/kernels.md",
        OUT,
    )
    x0, x1, y0, y1 = LEFT + 50, LEFT + 470, y + 276, y + 46
    lx, hx, ly, hy = 8.8, 11.1, 0.7, 3.4

    def at(work, us):
        return (
            x0 + (math.log10(work) - lx) / (hx - lx) * (x1 - x0),
            y0 - (math.log10(us) - ly) / (hy - ly) * (y0 - y1),
        )

    for power, name in ((9, "10⁹"), (10, "10¹⁰"), (11, "10¹¹")):
        x = at(10**power, 10)[0]
        s.line(x, y0, x, y1, c["line"], 1, head=False)
        s.text(x, y0 + 18, name, 12, c["mute"], anchor="middle")
    for us in (10, 100, 1000):
        gy = at(1e9, us)[1]
        s.line(x0, gy, x1, gy, c["line"], 1, head=False)
        s.text(x0 - 8, gy + 4, f"{us:,}", 12, c["mute"], anchor="end")
    s.text(LEFT, y1 - 2, "µs", 12, c["mute"])
    s.text(
        (x0 + x1) / 2,
        y0 + 36,
        "multiplications and additions",
        12,
        c["mute"],
        anchor="middle",
    )
    speed = measured.MATRIX_UNITS
    least, most = 10**lx * 1.02, 10**hx * 0.98
    s.line(
        *at(least, least / speed), *at(most, most / speed), "g", 2, "6 4", head=False
    )
    bx, by = at(1.4e10, 1.4e10 / speed)
    s.text(bx + 10, by + 22, "the matrix units alone", 12, c["mute"])
    table = LEFT + 500
    s.text(table, y + 48, "one P150A, bf16", 12, None, True)
    s.text(END - 62, y + 48, "µs", 12, None, True, anchor="end")
    s.text(END, y + 48, "bound", 12, None, True, anchor="end")
    for k, (name, shape, work, us) in enumerate(measured.PRODUCT_TIMES):
        hue = OUT if shape == "" else K
        px, py = at(work, us)
        s.line(
            px, at(work, work / speed)[1], px, py + 4, c[hue][0], 1.2, "2 3", head=False
        )
        s.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{c[hue][0]}"/>', 2)
        # its number beside it: the two longest lie close together
        px, py = px + (15 if k == 4 else -15), py - (4 if k == 4 else 8)
        s.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="{c[hue][0]}"/>', 2)
        s.add(
            f'<text x="{px:.1f}" y="{py + 4:.1f}" font-size="11.5" font-weight="700"'
            ' font-family="sans-serif" text-anchor="middle"'
            f' fill="{c["ink"]}">{k + 1}</text>',
            2,
        )
        ry = y + 72 + 36 * k
        s.rect(table, ry - 12, 17, 17, c[hue][0], rx=8.5)
        s.text(table + 8.5, ry + 1, str(k + 1), 11.5, c["ink"], True, anchor="middle")
        s.text(table + 24, ry + 1, name, 12, None, True)
        s.text(table + 24, ry + 16, shape or "matrix product", 11.5, c["mute"])
        s.text(END - 62, ry + 1, f"{us:,}", 12, None, True, anchor="end")
        s.text(
            END, ry + 1, f"{100 * work / speed / us:.0f} %", 12, c["mute"], anchor="end"
        )
    s.text(table, y + 262, "The kernel alone, its operands in place.", 12, c["mute"])
    s.text(
        LEFT,
        y + height - 10,
        "The bound: 2,048 multiplications a cycle and core, three passes for a bf16 "
        "product, 120 cores at 1,350 MHz.",
        12,
        c["mute"],
    )
    return height


def draw(theme):
    """The figure in one theme."""
    s = Svg(
        theme, "One kernel for products and convolutions, on the card and in a core"
    )
    bottom = stack(s, [panel_form, panel_grid, panel_core, panel_plot])
    end = key_row(
        s,
        bottom + 2,
        [
            ("y", "read from DRAM"),
            ("l", "a's chunk, cast along its row"),
            ("e", "b's, down its column"),
            ("a", "the result, written"),
            ("group", "a cell's cores"),
            ("dram", "DRAM bank"),
        ],
        [
            (
                "The cut, the banks and the memory are the planner's for self.qkv(x) in"
                " examples/diffusion.py (docs/measure/words.cpp)."
            ),
        ],
    )
    return s.finish(int(end + 8))


if __name__ == "__main__":
    write("product", draw)
