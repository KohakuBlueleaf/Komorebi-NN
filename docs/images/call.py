"""docs/images/call-{light,dark}.svg: one line of examples/diffusion.py on its way to
the cores, at two batch sizes. python docs/images/call.py"""

import measured
from draw import FAMILY, Svg, code, write

W, H = 880, 676
SMALL = 13.5
FILE = "examples/diffusion.py"
LINE = "q, k, v = self.qkv(x)…"
SHAPES = [("training", "128 images"), ("drawing pictures", "160 images")]
# the calls that lie in the queue around the two products
QUEUE = ["map", "product", "attention", "map", "product", "normalize", "reduce"]
KERNELS = ["product", "attention", "map", "normalize", "reduce", "move", "scatter"]


def page(s, x, y, w):
    """A command's words as cells: those the other shape has too are pale."""
    c, hue = s.c, FAMILY["product"]
    across, gap = 27, 3
    side = (w - gap * (across - 1)) / across
    for i in range(measured.WORDS):
        differs = i in measured.WORDS_THAT_DIFFER
        fill = c[hue][0] if differs else c["cell"]
        px, py = x + i % across * (side + gap), y + i // across * (side + gap)
        s.rect(px, py, side, side, fill, rx=2)
    return y + 4 * (side + gap)


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, W, H, "One line at two batch sizes: only words travel to the card")
    c, hue = s.c, FAMILY["product"]
    line, fill, pale = c[hue]
    wide, right = 416, W - 16 - 416
    for i, (name, images) in enumerate(SHAPES):
        x = (16, right)[i]
        s.rect(x, 16, wide, 204, c["box"], c["line"], rx=8)
        s.text(x + 16, 42, name, 17, bold=True)
        s.text(x + wide - 16, 42, images, 17, line, True, anchor="end")
        s.rect(x + 1, 56, wide - 2, 30, pale, rx=0)
        s.rect(x + 1, 56, 4, 30, line, rx=0)
        s.text(x + 16, 76, code(FILE, LINE), 14.5, mono=True)
        shape = f"x: {images.split()[0]} × 256 × 256"
        s.text(x + wide - 16, 76, shape, SMALL, c["mute"], anchor="end")
        s.text(x + 16, 112, "its command: a page of 106 words", 14.5, bold=True)
        end = page(s, x + 16, 124, wide - 32)
        rows, block = measured.PRODUCT_ROWS[i]
        said = f"{rows:,} tile rows, {block} to a block; addresses"
        s.rect(x + 16, end + 11, 11, 11, line, rx=2)
        s.text(x + 34, end + 21, said, SMALL)
    # only words travel
    for x in (16 + wide / 2, right + wide / 2):
        s.path([(x, 222), (x, 246), (96, 246), (96, 284)], hue, 3)
    s.rect(W / 2 - 120, 232, 240, 27, c["bg"], line, rx=13, sw=1.5)
    s.text(
        W / 2, 251, "only words travel: 424 bytes", 14.5, line, True, anchor="middle"
    )
    # the card
    top = 290
    s.rect(16, top, W - 32, H - top - 16, c["box"], c["grey"][0], rx=10, sw=2)
    s.text(36, top + 30, "queue", 17, bold=True)
    for i, name in enumerate(QUEUE):
        y = top + 46 + i * 34
        ours = name == "product"
        edge, _, soft = c[FAMILY[name]]
        s.rect(36, y, 120, 26, edge if ours else soft, edge, rx=5)
        ink = c["ink"] if ours else c["fg"]
        s.text(96, y + 18, name, SMALL, ink, ours, anchor="middle")
    s.text(36, top + 306, "a processor in the", SMALL, c["mute"])
    s.text(36, top + 324, "card starts each call", SMALL, c["mute"])
    s.path([(164, top + 93), (204, top + 93)], hue, 3)
    # the cores
    gx, gy, cw, ch = 214, top + 46, 28, 26.5
    s.text(gx, top + 30, "120 cores", 17, bold=True)
    for row in range(10):
        for k in range(12):
            s.rect(gx + k * cw, gy + row * ch, cw - 4, ch - 4, fill, line, rx=3)
    s.text(gx, top + 336, "all of them on this product", SMALL, c["mute"])
    # one core
    zx, zw = 612, W - 36 - 612
    s.rect(gx + 11 * cw, gy + 4 * ch, cw - 4, ch - 4, line, c["fg"], rx=3, sw=2)
    for a, b in ((gy + 4 * ch, gy), (gy + 5 * ch - 4, gy + 10 * ch - 4)):
        s.path([(gx + 12 * cw - 4, a), (zx, b)], "grey", 1.2, head=False)
    s.text(zx, top + 30, "what each core holds", 17, bold=True)
    s.rect(zx, gy, zw, 10 * ch - 4, c["bg"], c["grey"][0], rx=6, sw=1.5)
    for i, name in enumerate(KERNELS):
        edge, _, soft = c[FAMILY[name]]
        y, on = gy + 12 + i * 35, name == "product"
        s.rect(zx + 12, y, zw - 24, 28, edge if on else soft, edge, rx=4)
        ink = c["ink"] if on else c["fg"]
        s.text(zx + 24, y + 19, f"{name} kernel", SMALL, ink, on)
        if on:
            s.text(zx + zw - 24, y + 19, "runs", SMALL, ink, True, anchor="end")
    s.text(zx, top + 336, "compiled once, loaded at the start", SMALL, c["mute"])
    return s


if __name__ == "__main__":
    write("call", draw)
