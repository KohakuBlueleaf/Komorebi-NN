"""docs/images/product-{light,dark}.svg: one kernel for matrix products and
convolutions: their common form, a core at work, the times.
python docs/images/product.py"""

import math

import measured
from card import (
    BOX_X,
    RIGHT,
    code_rows,
    lines,
    panel_frame,
    write_panels,
)

LEFT = BOX_X + 14
END = RIGHT - 14
KERNEL = "src/komorebi_nn/kernels/contract/"
A, K, B, OUT = "l", "k", "e", "a"  # a's rows, the sum, b's columns, the result
ROW = 98  # an operator's height
AX, AW = 330, 240  # a's row
BX, BH = 634, 74  # b's column
OX = 708  # the result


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
    s.text(LEFT, y + 64, called, 12, c["mute"], mono=True)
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
    height = 62 + 4 * ROW + 28 - 20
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
    return height


def panel_core(s, y):
    """A core's three processors, its memory, and the lines that do it."""
    c, plan = s.c, measured.PLANS[0]
    height = 352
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
        "out": (OUT, "results", "3 blocks"),
        "bias": ("g", "", ""),
        "a": (A, "x's chunks", "8, each 2 x 8 tiles"),
        "b": (B, "the weight's", "1, of 8 x 5"),
    }
    place = {}
    for (name, at), (_, after) in zip(spots, spots[1:], strict=False):
        if after == at:
            continue  # this product needs none
        hue, title, size = hues[name]
        x, w = LEFT + at * scale, (after - at) * scale
        place[name] = (x, w)
        s.rect(x, top, w - 1.5, 40, c[hue][1 if hue != "g" else 1], c[hue][0], rx=3)
        s.text(x + w / 2, top + 17, title, 12, None, True, anchor="middle")
        s.text(x + w / 2, top + 33, size, 12, c["mute"], anchor="middle")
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
            A,
            "mover A",
            "reads x's chunk, casts it",
            "to 5 cores; writes 3 of 8 blocks",
        ),
        (
            LEFT + 262,
            246,
            OUT,
            "matrix unit",
            "2 x 8 tiles by 8 x 5",
            "4 tiles of the result at a time",
        ),
        (
            LEFT + 524,
            246,
            B,
            "mover B",
            "reads the weight's, casts it",
            "to 12 cores; writes 5 of 8 blocks",
        ),
    ]
    for x, w, hue, name, does, how in boxes:
        s.rect(x, y + 38, w, 62, c["bg"], c[hue][0], rx=5, sw=1.6)
        s.text(x + 10, y + 55, name, 12, c[hue][0], True)
        s.text(x + 10, y + 73, does, 12)
        s.text(x + 10, y + 90, how, 12, c["mute"])

    def mid(name, part=0.5):
        x, w = place[name]
        return x + w * part

    def down(x, name, part, level, hue):
        """From a box to a place in the memory."""
        to = mid(name, part)
        s.poly([(x, y + 101), (x, y + level), (to, y + level), (to, top - 2)], hue)

    down(LEFT + 200, "a", 0.3, 118, A)
    down(LEFT + 300, "out", 0.5, 138, OUT)
    down(LEFT + 690, "b", 0.5, 118, B)
    for name, part, x in (("a", 0.6, LEFT + 440), ("b", 0.2, LEFT + 480)):
        hue = A if name == "a" else B
        to = mid(name, part)
        s.poly([(to, top - 1), (to, y + 138), (x, y + 138), (x, y + 103)], hue)
    # the lines
    rows = [
        *lines(
            "src/komorebi_nn/kernels/kernels.py",
            ("def product(self):", False, "one handler", "for all four", "kernels.py"),
        ),
        *lines(
            KERNEL + "stream.hpp",
            (
                "broadcast(from, run.noc + to, bytes, run.others);",
                True,
                "cast",
                "by the mover that read it",
                "stream.hpp",
            ),
        ),
        *lines(
            KERNEL + "multiply.hpp",
            ("for (uint32_t at = number * chunks; …", False),
            None,
            (
                "    if (!multiply(chunk, at, summed…",
                True,
                "sum",
                "a chunk's products, in Dst",
                "multiply.hpp",
            ),
        ),
    ]
    code_rows(s, LEFT + 10, y + 236, OUT, rows, limit=END)
    return height


def panel_plot(s, y):
    """Time against multiplications, with the matrix units' own bound."""
    c = s.c
    height = 330
    panel_frame(
        s,
        y,
        height,
        "how near the matrix units' own speed",
        "docs/measured.md",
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
        s.write(px, py + 4, str(k + 1), 12, c["ink"], True, False, "middle", 2)
        ry = y + 72 + 36 * k
        s.rect(table, ry - 12, 17, 17, c[hue][0], rx=8.5)
        s.text(table + 8.5, ry + 1, str(k + 1), 12, c["ink"], True, anchor="middle")
        s.text(table + 24, ry + 1, name, 12, None, True)
        s.text(table + 24, ry + 16, shape or "matrix product", 12, c["mute"])
        s.text(END - 62, ry + 1, f"{us:,}", 12, None, True, anchor="end")
        s.text(
            END, ry + 1, f"{100 * work / speed / us:.0f} %", 12, c["mute"], anchor="end"
        )
    s.text(table, y + 262, "Called from torch, an image channels last.", 12, c["mute"])
    return height


FIGURES = {
    "product-form": (panel_form, "A matrix product and convolutions in one form", ()),
    "product-core": (panel_core, "Two movers and a matrix unit in one core", ()),
    "product-speed": (
        panel_plot,
        "How near products and convolutions come to the matrix units alone",
        (),
    ),
}


if __name__ == "__main__":
    write_panels(FIGURES)
