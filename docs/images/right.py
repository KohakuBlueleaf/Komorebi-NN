"""Draws docs/images/right-{light,dark}.svg: how the numbers are checked: torch's own
samples, single calls against float64, a training beside a V100's, and a picture beside
its reference in float32.

    python docs/images/right.py
    python docs/images/right.py --pictures FLOAT32 CARD V100_BF16 V100_FP16

The second form first makes right-pictures.jpg from four pictures of
docs/measure/picture.py."""

import argparse
import math

import measured
from card import (
    BOX_X,
    REPO,
    RIGHT,
    code_rows,
    lines,
    panel_frame,
    write_panels,
)
from draw import picture
from results import number, table

LEFT, END = BOX_X + 14, RIGHT - 14
CARD, SECOND, TTNN, V100 = "a", "p", "b", "g"
SHEET = "right-pictures.jpg"
SIDE, STRIP = 186, 100  # of a whole picture and of a detail, as drawn
DETAILS = ((375, 190, 248), (250, 750, 285))  # x, y, width in the picture's pixels
SCALE = 1.5  # pixels of the sheet for one of the drawing
TIMES = 8  # what a difference is multiplied by, to be seen


def panel_samples(s, y):
    """Torch's samples as one bar, and the line that compares."""
    c, height = s.c, 158
    runs, refused, rounded = measured.SAMPLES
    panel_frame(
        s,
        y,
        height,
        "every operator, on torch's own samples: none is wrong",
        "tests/face/operators_on_cards.py",
        CARD,
    )
    wide = END - LEFT
    cut = wide * runs / (runs + refused)
    s.rect(LEFT, y + 40, cut - 2, 30, c[CARD][1], c[CARD][0], rx=2)
    s.rect(LEFT + cut, y + 40, wide - cut, 30, "none", c["mute"], rx=2, dash="4 3")
    s.text(LEFT + 10, y + 60, f"{runs:,} run on the cards", 12, None, True)
    s.text(LEFT + cut + 10, y + 60, f"{refused:,} refused by name", 12)
    code_rows(
        s,
        LEFT + 10,
        y + 82,
        CARD,
        lines(
            "tests/face/test_operators.py",
            ("torch.testing.assert_close(", False),
            (
                "    got, expected, rtol=rtol, atol=atol, equal_nan=True,…",
                True,
                "against the CPU",
            ),
        ),
        limit=END,
    )
    s.text(
        LEFT,
        y + height - 12,
        f"In {rounded} of them a sum cancels almost to zero, and bf16's rounding is"
        " what is left.",
        12,
        c["mute"],
    )
    return height


def panel_errors(s, y):
    """The error of single calls against float64, on a logarithmic axis."""
    c = s.c
    rows = [
        row
        for row in table("Operators", 1)
        if row["Operator"].startswith(measured.ERRORS_SHOWN)
    ]
    each, top = 23, y + 62
    height = 62 + each * len(rows) + 62
    panel_frame(
        s,
        y,
        height,
        "one call against float64: as near as TT-NN's or nearer",
        "docs/measure/operators.py",
        CARD,
    )
    x0, x1 = LEFT + 250, END - 10
    least, most = math.log10(1.5e-4), math.log10(1.5e-2)

    def at(error):
        return x0 + (math.log10(error) - least) / (most - least) * (x1 - x0)

    base = top + each * len(rows)
    for tick, name in ((2e-4, "0.0002"), (1e-3, "0.001"), (5e-3, "0.005")):
        s.line(at(tick), top - 6, at(tick), base, c["line"], 1, head=False)
        s.text(at(tick), base + 17, name, 12, c["mute"], anchor="middle")
    bf16 = at(measured.BF16_ROUNDING)
    s.line(bf16, top - 8, bf16, base, c[CARD][0], 1.4, "4 3", head=False)
    for error, hue, name in (
        (2.1e-4, V100, "V100, fp16"),
        (measured.BF16_ROUNDING, CARD, "the card; dashed, bf16's rounding"),
        (5.8e-3, TTNN, "TT-NN"),
    ):
        s.text(at(error), top - 14, name, 12, c[hue][0], True, anchor="middle")
    for k, row in enumerate(rows):
        ry = top + each * k + 10
        s.text(LEFT, ry + 4, row["Operator"], 12)
        s.line(x0, ry, x1, ry, c["line"], 1, head=False)
        shown = (
            ("V100, fp16", V100, 5.5),
            ("TT-NN", TTNN, 8),  # wider: under ours where the two are equal
            ("Error: Komorebi-NN", CARD, 5),
        )
        for name, hue, size in shown:
            error = number(row[name])
            s.add(
                f'<circle cx="{at(error):.1f}" cy="{ry}" r="{size}" '
                f'fill="{c[hue][0]}"/>',
                2,
            )
    s.text(
        LEFT,
        y + height - 12,
        "The rms of the difference over the rms of the answer. TT-NN at its fastest"
        " setting for the shape.",
        12,
        c["mute"],
    )
    return height


def panel_training(s, y):
    """Right answers after each epoch, drawn and written."""
    c, height = s.c, 234
    panel_frame(
        s,
        y,
        height,
        "a whole training: as many right answers as on a V100",
        "examples/classifier.py",
        CARD,
    )
    x0, x1, y0, y1 = LEFT + 40, LEFT + 330, y + 176, y + 50
    least, most = 38, 65

    def at(epoch, share):
        return (
            x0 + 12 + epoch / 4 * (x1 - x0 - 24),
            y0 - (share - least) / (most - least) * (y0 - y1),
        )

    for share in (40, 50, 60):
        gy = at(0, share)[1]
        s.line(x0, gy, x1, gy, c["line"], 1, head=False)
        s.text(x0 - 8, gy + 4, f"{share} %", 12, c["mute"], anchor="end")
    for epoch in range(5):
        s.text(at(epoch, 0)[0], y0 + 18, str(epoch + 1), 12, c["mute"], anchor="middle")
    text = LEFT + 372
    for k in range(5):
        s.text(text + 172 + 44 * k, y + 60, str(k + 1), 12, c["mute"], anchor="end")
    s.text(text + 22, y + 60, "right after epoch, %", 12, c["mute"])
    s.text(END, y + 60, "loss", 12, c["mute"], anchor="end")
    for k, (name, hue, dash, shares, loss) in enumerate(measured.CLASSIFIER):
        points = " L".join(
            "{:.1f},{:.1f}".format(*at(epoch, share))
            for epoch, share in enumerate(shares)
        )
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        s.add(
            f'<path d="M{points}" fill="none" stroke="{c[hue][0]}"'
            f' stroke-width="2.2"{dashed}/>',
            2,
        )
        ry = y + 84 + 25 * k
        s.line(text, ry - 4, text + 16, ry - 4, c[hue][0], 2.4, dash, head=False)
        s.text(text + 22, ry, name, 12, None, True)
        for epoch, share in enumerate(shares):
            s.text(text + 172 + 44 * epoch, ry, f"{share:.1f}", 12, anchor="end")
        s.text(END, ry, f"{loss:.4f}", 12, None, True, anchor="end")
    s.text(
        LEFT,
        y + height - 12,
        "Images the training has not seen; one run each. The loss is the one after the"
        " fifth epoch.",
        12,
        c["mute"],
    )
    return height


def panel_picture(s, y):
    """The four pictures, two details, and how far each is from the reference."""
    c = s.c
    tall = 2 * SIDE + 2 * STRIP
    height = 74 + tall + 42
    panel_frame(
        s,
        y,
        height,
        "a picture of 28 steps from the same noise: bf16 shows, on either device",
        "docs/measure/picture.py",
        CARD,
    )
    x, top = LEFT, y + 66
    wide = 4 * SIDE
    gap = (END - LEFT - wide) / 3
    names = ("V100, fp32: the reference", "card, bf16", "V100, bf16", "V100, fp16")
    away = (None, *measured.PIXELS_APART)
    s.add(
        f'<defs><image id="sheet" x="0" y="0" width="{wide}" height="{tall}" '
        f'preserveAspectRatio="none" href="{picture(SHEET)}"/></defs>',
        0,
    )
    for k, (name, far) in enumerate(zip(names, away, strict=True)):
        cx = x + k * (SIDE + gap)
        hue = CARD if name.startswith("card") else V100
        s.text(cx, y + 54, name, 12, c[hue][0], True)
        down = tall if far is not None else tall - SIDE
        s.add(
            f'<svg x="{cx:.1f}" y="{top}" width="{SIDE}" height="{down}" '
            f'viewBox="{k * SIDE} 0 {SIDE} {down}"><use href="#sheet"/></svg>'
        )
        for ry in (SIDE, SIDE + STRIP, SIDE + 2 * STRIP):
            s.rect(cx, top + ry - 2, SIDE, 4, c["box"], rx=0)
        if far is not None:
            s.text(cx, top + tall + 18, f"{far} of 255 away", 12, None, True)
    ry = top + SIDE + 2 * STRIP
    said = (
        ("To the right, the difference", None),
        (f"from the reference, {TIMES} times", None),
        ("as bright as it is.", None),
        ("In bf16 both devices lose some", c["mute"]),
        ("bars of the gate. The card's", c["mute"]),
        ("stone came out taller, the", c["mute"]),
        ("V100's did not.", c["mute"]),
    )
    for i, (line, colour) in enumerate(said):
        s.text(x, ry + 20 + 18 * i + (8 if colour else 0), line, 12, colour)
    return height


FIGURES = {
    "right-samples": (
        panel_samples,
        "Torch's samples of every operator on the cards",
        (),
    ),
    "right-errors": (panel_errors, "The error of single calls against float64", ()),
    "right-training": (
        panel_training,
        "A training on one card, on two and on a V100",
        (),
    ),
    "right-picture": (panel_picture, "One SDXL picture drawn four times", ()),
}


def make_sheet(files):
    """The four pictures, their details and their differences in one file."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    pictures = [Image.open(file).convert("RGB") for file in files]
    side, strip = round(SIDE * SCALE), round(STRIP * SCALE)
    sheet = Image.new("RGB", (4 * side, 2 * side + 2 * strip))
    first = np.asarray(pictures[0]).astype(int)
    for k, whole in enumerate(pictures):
        sheet.paste(whole.resize((side, side), Image.Resampling.LANCZOS), (k * side, 0))
        for i, (x, y, w) in enumerate(DETAILS):
            part = whole.crop((x, y, x + w, y + round(w * STRIP / SIDE)))
            part = part.resize((side, strip), Image.Resampling.LANCZOS)
            sheet.paste(part, (k * side, side + i * strip))
        apart = abs(np.asarray(whole).astype(int) - first)
        print(files[k], f"{apart.mean():.2f} of 255")
        bright = Image.fromarray((apart * TIMES).clip(0, 255).astype("uint8"))
        bright = bright.resize((side, side), Image.Resampling.BOX)
        sheet.paste(bright, (k * side, side + 2 * strip))
    sheet.save(REPO / "docs" / "images" / SHEET, quality=82)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pictures", nargs=4)
    given = parser.parse_args().pictures
    if given:
        make_sheet(given)
    write_panels(FIGURES)
