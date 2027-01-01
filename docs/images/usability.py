"""The figures of the first screen: a program whose device is changed and what comes of
it (use), a formula as a kernel (own), and a call from its line to the cores (closer).
The first two have a tall form for phones."""

import call
from card import (
    BOX_W,
    BOX_X,
    DRAM_BANK,
    OTHER,
    X280_ROW,
    Svg,
    W,
    core_index,
    key_row,
    write,
)
from draw import picture, width
from measured import RIGHT_CARD

TALL = 400
LIBRARIES = (
    "diffusers",
    "transformers",
    "Trainer",
    "accelerate",
    "PEFT",
    "timm",
    "torchvision",
)


def frame(s, x, y, w, h, hue, title=None):
    """A box in a gem's line, its title inside."""
    s.rect(x, y, w, h, s.c["box"], s.c[hue][0], rx=14, sw=1.75, layer=0)
    if title:
        s.text(x + 14, y + 25, title, 16, s.c[hue][0], True)


def pills(s, x, y, right, names):
    """Names in pills that wrap at `right`; returns the y under them."""
    at = x
    for name in names:
        w = width(name, 13) + 18
        if at + w > right:
            at, y = x, y + 31
        s.rect(at, y, w, 24, s.c["bg"], s.c["rule"], rx=12, sw=1.5)
        s.text(at + 9, y + 16.5, name, 13)
        at += w + 7
    return y + 24


def program(s, x, y, w):
    """The one word that changes, and the libraries it changes for; the box's height."""
    c = s.c
    frame(s, x, y, w, 238, "a", "your program")
    before, after = 'pipe.to("cuda")', 'pipe.to("tt")'
    s.text(x + 14, y + 62, before, 15, c["mute"], mono=True)
    start = x + 14 + width("pipe.to(", 15, mono=True)
    s.line(
        start,
        y + 57,
        start + width('"cuda"', 15, mono=True),
        y + 57,
        c["a"][0],
        2,
        head=False,
    )
    wide = width('"tt"', 19, True, True)
    lead = width("pipe.to(", 19, mono=True)
    s.rect(x + 11 + lead, y + 75, wide + 6, 28, c["a"][2], c["a"][0], rx=6, sw=1.5)
    s.text(x + 14, y + 95, "pipe.to(", 19, mono=True)
    s.text(x + 14 + lead, y + 95, '"tt"', 19, c["a"][0], True, True)
    s.text(x + 14 + lead + wide + 3, y + 95, after[-1], 19, mono=True)
    s.text(x + 14, y + 130, "and the libraries you use", 13, c["mute"])
    pills(s, x + 14, y + 141, x + w - 8, LIBRARIES)
    return 238


def small_card(s, x, y, pitch):
    """Every tile of the card, without its name; its size."""
    c, tile = s.c, pitch - 2.5
    for row in range(12):
        for col in range(17):
            fill, edge = "none", c["line"]
            if col in DRAM_BANK:
                fill, edge = c["dram"], "none"
            elif core_index(col, row) is not None:
                fill, edge = c["a"][1], c["a"][0]
            elif col == 8 and row in X280_ROW:
                fill, edge = c["w"][1], c["w"][0]
            elif (col, row) in OTHER or row == 1:
                fill = c["bg"]
            s.rect(x + col * pitch, y + row * pitch, tile, tile, fill, edge, rx=2)
    return 17 * pitch - 2.5, 12 * pitch - 2.5


def thumb(s, x, y, w, h):
    """The picture MOSS-Image made, cut to its note."""
    s.add(
        f'<clipPath id="note"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>'
        f'</clipPath><image x="{x}" y="{y}" width="{w}" height="{h}" '
        f'preserveAspectRatio="xMidYMid slice" clip-path="url(#note)" '
        f'href="{picture("moss-note.jpg")}"/>'
    )


def learned(s, x, y, w, h):
    """The classifier's right answers after each epoch, as a line."""
    c = s.c
    low, high = 35, 65
    points = [
        (x + k * w / 4, y + h - (v - low) / (high - low) * h)
        for k, v in enumerate(RIGHT_CARD)
    ]
    s.add(f'<path d="M{x},{y} V{y + h} H{x + w}" fill="none" stroke="{c["rule"]}"/>')
    path = " L".join(f"{a:.1f},{b:.1f}" for a, b in points)
    s.add(f'<path d="M{path}" fill="none" stroke="{c["r"][0]}" stroke-width="2.25"/>')
    for a, b in points:
        s.add(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{c["r"][0]}"/>')


def results(s, x, y, w, gap=10):
    """What comes out: three boxes; the middle of each one's left side."""
    boxes = [(x, y + k * (72 + gap), w, 72) for k in range(3)]
    for box, hue, title in zip(
        boxes, "myr", ("a picture", "your own kernel", "a trained model"), strict=True
    ):
        frame(s, *box, hue)
        s.text(x + 14, box[1] + 27, title, 15, s.c[hue][0], True)
    s.text(x + 14, boxes[0][1] + 50, "MOSS-Image", 13, s.c["mute"])
    thumb(s, x + w - 90, boxes[0][1] + 8, 80, 56)
    s.text(x + 14, boxes[1][1] + 52, "km.silu(h) * g", 14, mono=True)
    s.text(x + 14, boxes[2][1] + 50, f"{RIGHT_CARD[-1]} % right", 13, s.c["mute"])
    learned(s, x + w - 88, boxes[2][1] + 14, 74, 44)
    return boxes


def use(theme):
    """A program, the card, what comes out, side by side."""
    s = Svg(theme, "Change the device, keep the code")
    program(s, 2, 2, 250)
    x, y, pitch = 300, 38, 12.5
    s.text(x, 24, "the card", 16, None, True)
    wide, high = small_card(s, x, y, pitch)
    s.text(x, y + high + 22, "P150A: 120 cores", 13, s.c["mute"])
    s.line(254, 90, x - 5, 90, "a", 2.25)
    for box, hue in zip(results(s, 566, 2, W - 568), "myr", strict=True):
        middle = box[1] + 36
        s.line(x + wide + 5, middle, 562, middle, hue, 2.25)
    return s.finish(242)


def use_tall(theme):
    """The same, one under another."""
    s = Svg(theme, "Change the device, keep the code", width=TALL)
    end = 2 + program(s, 2, 2, TALL - 4)
    s.line(TALL / 2, end + 2, TALL / 2, end + 30, "a", 2.25)
    wide, high = small_card(s, 60, end + 36, 16.5)
    below = end + 36 + high
    s.text(TALL / 2, below + 20, "P150A: 120 cores, 8 banks", 14, None, anchor="middle")
    s.line(TALL / 2, below + 28, TALL / 2, below + 54, "a", 2.25)
    last = results(s, 2, below + 60, TALL - 4)[-1]
    return s.finish(last[1] + 74)


FORMULA = (
    "@km.tile_function",
    "def centred(h, g):",
    "    d = h - km.row_mean(h)",
    "    return km.silu(d) * g",
)
# the piece of a line of FORMULA, and the step it becomes
PIECES = (
    (2, "km.row_mean(h)", "b"),
    (2, "h -", "w"),
    (3, "km.silu(d)", "w"),
    (3, "* g", "w"),
)
STEPS = ("h − mean", "silu", "× g")


def formula(s, x, y, size, rows):
    """The formula; each piece's place as (left, right, top, bottom)."""
    c = s.c
    for text, row in zip(FORMULA, rows, strict=True):
        ink = c["mute"] if text[0] == "@" else None
        s.text(x, y + row, text, size, ink, mono=True)
    places = []
    for line, piece, hue in PIECES:
        text = FORMULA[line]
        left = x + width(text[: text.index(piece)], size, mono=True)
        right = left + width(piece, size, mono=True)
        base = y + rows[line]
        s.rect(left - 2, base + 5, right - left + 4, 3, c[hue][0], rx=1.5)
        places.append((left, right, base - size, base + 8))
    return places


def ribbon(s, a, b, hue):
    """A band from the line (x, top, bottom) to another, bent in the middle."""
    (x1, t1, b1), (x2, t2, b2) = a, b
    m = (x1 + x2) / 2
    s.add(
        f'<path d="M{x1:.1f},{t1:.1f} C{m:.1f},{t1:.1f} {m:.1f},{t2:.1f} '
        f"{x2:.1f},{t2:.1f} V{b2:.1f} C{m:.1f},{b2:.1f} {m:.1f},{b1:.1f} "
        f'{x1:.1f},{b1:.1f} z" fill="{s.c[hue][0]}" fill-opacity=".2"/>',
        0,
    )


def mean_command(s, x, y, w):
    """The first command: a row of tiles becomes one number a row."""
    c = s.c
    frame(s, x, y, w, 84, "b", "1  a reduction")
    for k in range(6):
        s.rect(x + 16 + 22 * k, y + 42, 19, 19, c["b"][1], c["b"][0], rx=3)
    s.line(x + 152, y + 51.5, x + 186, y + 51.5, "b", 2)
    s.rect(x + 192, y + 42, 19, 19, c["b"][0], c["b"][0], rx=3)
    s.text(x + 222, y + 56, "a mean a row", 13)


def map_command(s, x, y, w):
    """The second: what each core does with its tiles; the steps' boxes."""
    c = s.c
    frame(s, x, y, w, 200, "w", "2  a map, on each core")
    boxes = []
    left, wide = x + 112, w - 224
    s.rect(left, y + 42, wide, 144, c["bg"], c["w"][0], rx=9, sw=1.5)
    s.text(left + wide / 2, y + 60, "vector unit", 13, c["mute"], anchor="middle")
    for k, step in enumerate(STEPS):
        box = (left + 12, y + 70 + 37 * k, wide - 24, 28)
        s.rect(*box, c["w"][2], c["w"][0], rx=6, sw=1.5)
        s.text(left + wide / 2, box[1] + 19, step, 14, None, True, anchor="middle")
        boxes.append(box)
    for side, title, names, hue in (
        (x + 12, "reads", ("h", "mean", "g"), "y"),
        (x + w - 76, "writes", ("result",), "y"),
    ):
        s.text(side, y + 60, title, 13, c["mute"])
        for k, name in enumerate(names):
            top = y + 70 + 37 * k if len(names) > 1 else y + 107
            s.rect(side, top, 64, 28, c[hue][2], c[hue][0], rx=6, sw=1.5)
            s.text(side + 32, top + 19, name, 13, anchor="middle")
            if len(names) > 1:
                s.line(side + 65, top + 14, left - 2, top + 14, hue, 1.75)
    s.line(left + wide + 2, y + 121, x + w - 79, y + 121, "y", 1.75)
    return boxes


def own(theme):
    """A formula's pieces tied to the commands and steps they become."""
    s = Svg(theme, "A formula of your own becomes two commands")
    frame(s, 2, 2, 300, 298, "a", "your formula")
    places = formula(s, 16, 2, 14, (66, 96, 160, 224))
    x, w = 400, W - 402
    mean_command(s, x, 2, w)
    boxes = map_command(s, x, 100, w)
    ends = [(x, 44, 64)] + [(x, b[1], b[1] + b[3]) for b in boxes]
    last = (True, False, False, True)  # nothing of the line behind it
    for (_, right, top, bottom), end, (_, _, hue), free in zip(
        places, ends, PIECES, last, strict=True
    ):
        start = (top + 2, bottom) if free else (bottom + 1, bottom + 5)
        ribbon(s, (right + 3 if free else right - 8, *start), end, hue)
    return s.finish(302)


def own_tall(theme):
    """The same, the formula above its commands."""
    s = Svg(theme, "A formula of your own becomes two commands", width=TALL)
    frame(s, 2, 2, TALL - 4, 150, "a", "your formula")
    formula(s, 16, 2, 15, (54, 78, 104, 130))
    s.line(TALL / 2, 154, TALL / 2, 180, "a", 2.25)
    mean_command(s, 2, 186, TALL - 4)
    s.line(TALL / 2, 272, TALL / 2, 298, "b", 2.25)
    map_command(s, 2, 304, TALL - 4)
    return s.finish(506)


def drawn(theme):
    """What the example's network draws after training, on the card and on a V100."""
    s = Svg(theme, "Pictures learned on the card and on a V100")
    for k, (name, label) in enumerate((("card", "one card"), ("v100", "V100"))):
        x = 2 + 404 * k
        frame(s, x, 2, 394, 128, "r" if k == 0 else "g", label)
        s.add(
            f'<image x="{x + 14}" y="38" width="320" height="80" '
            f'style="image-rendering:pixelated" '
            f'href="{picture(f"learned-{name}.png")}"/>'
        )
    return s.finish(132)


def closer(theme):
    """The way of a call on the host, and from its last box the card that takes it."""
    s = Svg(theme, "A call, from its line to the cores")
    way = call.panel_way(s, 2)
    top = way + 40
    s.geom = []
    for x1, x2 in ((474, BOX_X + 14), (794, BOX_X + BOX_W - 14)):
        s.add(  # from the time the host writes, past the words under it
            f'<path d="M{x1},191 V212 L{x2},{top}" fill="none" '
            f'stroke="{s.c["w"][0]}" stroke-width="1.5" stroke-dasharray="4 4"/>',
            2,
        )
    high = call.panel_card(s, top)
    return s.finish(key_row(s, top + high + 14, call.FIGURES["call-card"][2]) - 6)


if __name__ == "__main__":
    write("use", use)
    write("use-tall", use_tall)
    write("own", own)
    write("own-tall", own_tall)
    write("call-closer", closer)
    write("learned", drawn)
