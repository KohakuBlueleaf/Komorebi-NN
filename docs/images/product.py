"""docs/images/product-{light,dark}.svg: a matrix product and convolutions in one, two
and three dimensions as one form, and the cores that share it.
python docs/images/product.py"""

from draw import Svg, write

W = 880
SMALL = 13.5
ALONG_I, ALONG_K, ALONG_J, OUT = "lime", "ink", "red", "orange"
ROW = 128  # units a row of the figure is high


def shade(s, tap, taps):
    """A tap's colour: the same in the input and along k."""
    return s.c[ALONG_K][0 if tap % 2 == 0 else 1] if taps > 1 else s.c[ALONG_K][0]


def matmul(s, x, y):
    """A matrix; row i is lit."""
    for row in range(6):
        s.rect(
            x, y + row * 15, 128, 12, shade(s, 0, 1) if row == 2 else s.c["cell"], rx=2
        )


def one(s, x, y):
    """A line of places; three neighbours are lit."""
    for k in range(9):
        fill = shade(s, k - 3, 3) if 3 <= k < 6 else s.c["cell"]
        s.rect(x + k * 14.5, y + 24, 12, 40, fill, rx=2)


def two(s, x, y, cells=7, at=(2, 2), side=13):
    """A square of places; three by three are lit."""
    for row in range(cells):
        for k in range(cells):
            r, q = row - at[0], k - at[1]
            lit = 0 <= r < 3 and 0 <= q < 3
            fill = shade(s, r * 3 + q, 9) if lit else s.c["cell"]
            s.rect(x + 18 + k * side, y + row * side, side - 2, side - 2, fill, rx=2)


def three(s, x, y):
    """Three squares behind one another."""
    side = 12
    for depth in (2, 1, 0):
        ox, oy = x + 6 + depth * 25, y + 26 - depth * 13
        s.rect(ox - 2, oy - 2, 5 * side + 2, 5 * side + 2, s.c["bg"], s.c["line"], rx=3)
        for row in range(5):
            for k in range(5):
                r, q = row - 1, k - 1
                lit = 0 <= r < 3 and 0 <= q < 3
                tap = depth * 9 + r * 3 + q
                fill = shade(s, tap, 27) if lit else s.c["cell"]
                s.rect(ox + k * side, oy + row * side, side - 2, side - 2, fill, rx=1.5)


FORMS = [
    ("matrix product", "row i", 1, matmul),
    ("1-D convolution", "3 places", 3, one),
    ("2-D convolution", "3 × 3 places", 9, two),
    ("3-D convolution", "3 × 3 × 3 places", 27, three),
]
AX, AW = 330, 250  # a's row
BX, BH = 650, 92  # b's column
OX = 776  # the result


def form(s, y, name, reads, taps, picture):
    """One operator as a row: what it reads, then a's row, b's column, the element."""
    c = s.c
    s.text(16, y + 40, name, 15.5, bold=True)
    s.text(16, y + 62, reads, SMALL, c["mute"])
    picture(s, 158, y + 4)
    middle = y + 50
    s.path([(294, middle), (322, middle)], ALONG_K, 2.5)
    gap = 0 if taps > 9 else 2
    each = AW / taps
    s.rect(AX - 3, middle - 14, AW + 6, 28, "none", c[ALONG_I][0], rx=4, sw=2)
    for t in range(taps):
        s.rect(AX + t * each, middle - 11, each - gap, 22, shade(s, t, taps), rx=1)
    length = f"{taps} × channels" if taps > 1 else "channels"
    s.text(AX + AW / 2, middle + 34, length, SMALL, c["mute"], anchor="middle")
    s.text((AX + AW + BX) / 2, middle + 7, "×", 22, anchor="middle")
    s.rect(BX - 3, middle - BH / 2 - 3, 28, BH + 6, "none", c[ALONG_J][0], rx=4, sw=2)
    for t in range(taps):
        top, high = middle - BH / 2 + t * BH / taps, BH / taps - gap / 2
        s.rect(BX, top, 22, high, shade(s, t, taps), rx=1)
    s.text((BX + 28 + OX) / 2, middle + 7, "=", 22, anchor="middle")
    s.rect(OX, middle - 46, 88, 92, c["cell"], rx=3)
    s.rect(OX, middle - 11, 88, 22, c[ALONG_I][2], rx=0)
    s.rect(OX + 33, middle - 46, 22, 92, c[ALONG_J][2], rx=0)
    s.rect(OX + 33, middle - 11, 22, 22, c[OUT][0], rx=2)


def cores(s, y):
    """The grid: a row shares a's chunk, a column b's."""
    c = s.c
    gx, cw, ch, row, column = 330, 44.8, 25, 3, 3
    for r in range(8):
        for k in range(12):
            both = r == row and k == column
            hue = (
                OUT
                if both
                else ALONG_I if r == row else ALONG_J if k == column else None
            )
            fill = c[hue][0 if both else 1] if hue else c["cell"]
            s.rect(gx + k * cw, y + 34 + r * ch, cw - 4, ch - 4, fill, rx=3)
    ry, cx = y + 34 + row * ch + ch / 2 - 2, gx + column * cw + cw / 2 - 2
    bottom, right = y + 34 + 8 * ch + 12, gx + 12 * cw - 4
    s.path([(gx - 14, y + 36), (gx - 14, bottom - 18)], ALONG_I, 2)
    s.text(
        gx - 14, bottom + 6, "i", 17, c[ALONG_I][0], True, mono=True, anchor="middle"
    )
    s.path([(gx + 2, bottom), (right - 20, bottom)], ALONG_J, 2)
    s.text(
        right - 6, bottom + 6, "j", 17, c[ALONG_J][0], True, mono=True, anchor="middle"
    )
    s.path([(gx - 60, ry), (gx - 22, ry)], ALONG_I, 3)
    s.path([(cx, y + 6), (cx, y + 29)], ALONG_J, 3)
    s.text(16, y + 22, "on the cores", 17, bold=True)
    s.text(16, ry - 5, "a row of cores shares", 14.5, c[ALONG_I][0], True)
    s.text(16, ry + 15, "the same rows of a", 14.5, c[ALONG_I][0], True)
    s.text(
        cx + 14,
        y + 20,
        "a column shares the same columns of b",
        14.5,
        c[ALONG_J][0],
        True,
    )
    s.text(16, y + 188, "each core sums its own", 14.5, c[OUT][0], True)
    s.text(16, y + 208, "block of the result", 14.5, c[OUT][0], True)


def draw(theme):
    """The figure in one theme."""
    height = 60 + 4 * ROW + 274
    s = Svg(theme, W, height, "A matrix product and three convolutions are one form")
    c = s.c
    s.text(158, 34, "what is read", 15.5, c[ALONG_K][0], True)
    s.text(AX, 34, "a: row i, along k", 15.5, c[ALONG_I][0], True)
    s.text(BX - 34, 34, "b: column j", 15.5, c[ALONG_J][0], True)
    s.text(W - 16, 34, "out[i, j]", 15.5, c[OUT][0], True, anchor="end")
    for n, spec in enumerate(FORMS):
        y = 56 + n * ROW
        if n:
            s.add(f'<path d="M16,{y - 8} H{W - 16}" stroke="{c["line"]}"/>')
        form(s, y, *spec)
    y = 56 + 4 * ROW + 6
    s.add(f'<path d="M16,{y - 8} H{W - 16}" stroke="{c["grey"][0]}" stroke-width="2"/>')
    cores(s, y + 6)
    return s


if __name__ == "__main__":
    write("product", draw)
