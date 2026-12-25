"""docs/images/right-{light,dark}.svg: how the numbers are checked: torch's own
samples, a training beside a V100's, and a picture beside its reference.
python docs/images/right.py
"""

import measured
from draw import Svg, picture, write

W = 880
SMALL = 13.5
LEFT, RIGHT = 70, W - 16


def samples(s, y):
    """Torch's samples as one bar: those a card runs, those it refuses."""
    c, wide = s.c, W - 32
    runs, refused, rounded, wrong = measured.SAMPLES
    whole = runs + refused
    s.text(16, y, "every operator, on torch's own samples", 17, bold=True)
    s.text(W - 16, y, f"{wrong} wrong", 17, bold=True, anchor="end")
    cut = wide * runs / whole
    s.rect(16, y + 16, cut - 2, 40, c["ink"][0], rx=4)
    s.rect(16 + cut, y + 16, wide - cut, 40, c["bg"], c["grey"][0], rx=4, dash="5 4")
    said = f"{runs:,} run; {rounded} differ by bf16's rounding"
    s.text(30, y + 41, said, 14.5, c["on"], True)
    s.text(16 + cut + 14, y + 41, f"{refused:,} refused by name", 14.5)


def curve(s, points, x, y, hue, sw, dash=None):
    """A line through the points; x and y give their places."""
    d = " L".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(points))
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    s.add(
        f'<path d="M{d}" fill="none" stroke="{s.c[hue][0]}" stroke-width="{sw}" '
        f'stroke-linejoin="round"{extra}/>'
    )


def training(s, y):
    """The two losses on each other, and their difference on the same scale."""
    c, card, v100 = s.c, measured.LOSS_CARD, measured.LOSS_V100
    s.text(16, y, "a long training, the same batches on both", 17, bold=True)
    most = max(*card, *v100)
    top, high = y + 24, 190
    scale = high / (0.1 * (int(most * 10) + 1))

    def at(i):
        return LEFT + (i + 0.5) * (RIGHT - LEFT) / len(card)

    def up(v):
        return top + high - v * scale

    ticks = [n / 10 for n in range(int(most * 10) + 2)]
    for v in ticks[:: 1 if len(ticks) < 7 else 2]:
        s.add(f'<path d="M{LEFT},{up(v):.1f} H{RIGHT}" stroke="{c["line"]}"/>')
        s.text(LEFT - 10, up(v) + 5, f"{v:.1f}", SMALL, c["mute"], anchor="end")
    s.text(W - 16, y, "loss, the mean of 50 steps", SMALL, c["mute"], anchor="end")
    curve(s, v100, at, up, "grey", 7)
    curve(s, card, at, up, "orange", 2.2)
    mid = LEFT + 0.42 * (RIGHT - LEFT)
    ends = measured.HELD_OUT
    for i, (name, hue, end) in enumerate(
        (("card", "orange", ends[0]), ("V100", "grey", ends[1]))
    ):
        ly = top + 34 + i * 26
        s.rect(mid, ly - 8, 30, 3 if i == 0 else 7, c[hue][0], rx=1)
        s.text(mid + 40, ly, f"{name}: {end} on held-out images", 14.5, bold=True)
    for step in range(0, 3001, 500):
        x = LEFT + step / 3000 * (RIGHT - LEFT)
        anchor = "end" if step == 3000 else "middle"
        said = f"step {step:,}" if step in (0, 3000) else f"{step:,}"
        s.text(x, top + high + 22, said, SMALL, c["mute"], anchor=anchor)


def model(s, y):
    """The reference and what each side's bf16 is away from it."""
    c, side, gap = s.c, 266, 25
    s.text(16, y, "a whole model, from the same noise", 17, bold=True)
    card, v100 = measured.PIXELS_APART
    shown = (
        ("reference.jpg", "the reference", "V100, float32"),
        (
            "apart-card.jpg",
            f"card, bf16: {card} of 255 away",
            "twice as bright as it is",
        ),
        (
            "apart-v100.jpg",
            f"V100, bf16: {v100} of 255 away",
            "twice as bright as it is",
        ),
    )
    for i, (file, said, more) in enumerate(shown):
        x = 16 + i * (side + gap)
        s.image(x, y + 16, side, side, picture(file))
        s.rect(x, y + 16, side, side, "none", c["line"], rx=0)
        s.text(x, y + side + 38, said, 14.5, bold=True)
        s.text(x, y + side + 57, more, SMALL, c["mute"])


def draw(theme):
    """The figure in one theme."""
    s = Svg(
        theme, W, 760, "Three checks: every operator, a long training, a whole model"
    )
    samples(s, 34)
    training(s, 136)
    model(s, 420)
    return s


if __name__ == "__main__":
    write("right", draw)
