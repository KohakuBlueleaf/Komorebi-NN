"""docs/images/cards-{light,dark}.svg: one training step on two cards: what each holds,
what crosses the links, and when it pays. python docs/images/cards.py"""

import measured
from draw import FAMILY, Svg, write

W, H = 880, 490
SMALL = 13.5
LINK = FAMILY["exchange"]


def grid(s, x, y, across, down, side, paint):
    """Small squares, each in the colour paint(column) gives."""
    for row in range(down):
        for k in range(across):
            px, py = x + k * side, y + row * side
            s.rect(px, py, side - 2, side - 2, paint(k), rx=1.5)


def card(s, x, w, which):
    """One card: its half of the batch, all parameters, the gradients it adds up."""
    c = s.c
    s.rect(x, 56, w, 246, c["box"], c["grey"][0], rx=10, sw=2)
    s.text(x + 18, 84, f"card {which}", 17, bold=True)
    mine = range(8 * which, 8 * which + 8)
    s.text(x + 18, 118, "images", 14.5, bold=True)
    s.text(x + 18, 137, "its 64 of 128", SMALL, c["mute"])
    lit, pale = c["lime"][0], c["cell"]
    grid(s, x + 124, 104, 16, 8, 11, lambda k: lit if k in mine else pale)
    s.text(x + 18, 224, "parameters", 14.5, bold=True)
    s.text(x + 18, 243, "all, the same", SMALL, c["mute"])
    grid(s, x + 124, 210, 16, 3, 11, lambda k: c["ink"][0])
    s.text(x + 18, 270, "gradients", 14.5, bold=True)
    s.text(x + 18, 289, "its half's", SMALL, c["mute"])
    grid(s, x + 124, 256, 16, 3, 11, lambda k: c[LINK][1])


def bars(s, x, y, w, title, times):
    """A model's step on one card and on two."""
    c, longest = s.c, max(ms for pair in measured.STEP_ON_CARDS for ms in pair[1:3])
    s.text(x, y, title, 14.5, bold=True)
    for i, (said, ms, hue) in enumerate(
        (("one card", times[0], "orange"), ("two cards", times[1], LINK))
    ):
        ry, wide = y + 12 + i * 27, (w - 200) * ms / longest
        s.text(x, ry + 15, said, SMALL)
        s.rect(x + 74, ry, wide, 20, c[hue][0], rx=3)
        s.text(x + 82 + wide, ry + 15, f"{ms:.0f} ms", SMALL, c[hue][0], True)
    faster = f"{times[0] / times[1]:.2f} times as fast"
    s.text(x + w, y, faster, 14.5, c[LINK][0], True, anchor="end")


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, W, H, "One training step on two cards")
    c, wide = s.c, 316
    right = W - 16 - wide
    s.text(16, 36, "one step, 128 images", 17, bold=True)
    card(s, 16, wide, 0)
    card(s, right, wide, 1)
    a, b, y = 16 + wide, right, 271
    s.path([(a + 8, y - 6), (b - 8, y - 6)], LINK, 3)
    s.path([(b - 8, y + 8), (a + 8, y + 8)], LINK, 3)
    mid = (a + b) / 2
    s.text(mid, y - 82, "added over", 14.5, c[LINK][0], True, anchor="middle")
    s.text(mid, y - 62, "the 4 links", 14.5, c[LINK][0], True, anchor="middle")
    crossed = [pair[3] for pair in measured.STEP_ON_CARDS]
    said = f"{crossed[0]:.0f} MB a step"
    s.text(mid, y - 38, said, 14.5, anchor="middle")
    s.text(
        mid,
        y - 20,
        f"({measured.STEP_ON_CARDS[0][0]})",
        SMALL,
        c["mute"],
        anchor="middle",
    )
    s.text(W - 16, 36, "both then take the same step", SMALL, c["mute"], anchor="end")
    s.add(f'<path d="M16,326 H{W - 16}" stroke="{c["line"]}"/>')
    s.text(16, 358, "when the second card pays", 17, bold=True)
    if measured.DRAFT:
        s.text(W - 16, 358, "draft", SMALL, c["pink"][0], True, anchor="end")
    half = (W - 32 - 40) / 2
    for i, (name, one, two, _) in enumerate(measured.STEP_ON_CARDS):
        bars(s, 16 + i * (half + 40), 394, half, name, (one, two))
    return s


if __name__ == "__main__":
    write("cards", draw)
