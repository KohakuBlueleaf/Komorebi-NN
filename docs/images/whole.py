"""docs/images/whole-{light,dark}.svg and whole-tall-*: what you write, what the cores
of a card then do with one another, what comes out. python docs/images/whole.py"""

import measured
from card import BOX_X, FAMILY, Frag, Svg, W, card_tiles, core_at, write
from draw import LETTER, picture, width

TALL = 400
LINES, CAST, KEYS, PARTS, LINK = "w", "a", "m", "b", "p"  # the five motions
# What is written (README.md has the lines), and the motion it causes.
WRITTEN = (
    (KEYS, "a model", ('pipe.to("tt")',), None),
    (CAST, "its training", ("loss.backward()", "optimizer.step()"), None),
    (
        PARTS,
        "a kernel of your own",
        ("d = h - km.row_mean(h)", "return km.silu(d) * g"),
        "km.row_mean(h)",
    ),
    (LINES, "a graph", ("torch.compile(model)",), None),
    (LINK, "a second card", ("komorebi_nn.mesh([0, 1])",), None),
)
MOTIONS = (
    (KEYS, "attention: keys"),
    (CAST, "product: cast"),
    (PARTS, "mean: parts"),
    (LINES, "commands"),
    (LINK, "links"),
)
OURS, MODELS = measured.OPERATORS_US, measured.MODELS_MS
TRAINED = MODELS["Diffusion transformer, 7.4 M"]
# A model's time beside another of ours, in ms; a call's beside TT-NN's fastest, in us.
TIMES = (
    (
        "SDXL U-Net, a step",
        MODELS["SDXL U-Net, a step with guidance"][0],
        "compiled",
        MODELS["SDXL U-Net, its blocks compiled"][0],
    ),
    ("training, 7.4 M", *TRAINED[:1], "two cards", TRAINED[1]),
    ("product, 4,096 cubed", *OURS["matmul 4096 x 4096 x 4096"][:2]),
    ("attention, 8 x 1,024", *OURS["attention 1 x 8 x 1024 x 64"][:2]),
    ("3 x 3 convolution, 320", *OURS["conv2d 3x3, 320 ch, 64 x 64"][:2]),
)


def written(s, x, y, w, high):
    """The pieces of code, each in the hue of its motion; the y under them."""
    c = s.c
    lines = sum(len(piece[2]) for piece in WRITTEN)
    spare = (high - 10 * (len(WRITTEN) - 1) - 19 * lines) / len(WRITTEN)
    for hue, title, code, hot in WRITTEN:
        box = spare + 19 * len(code)
        s.rect(x, y, w, box, c["box"], c[hue][0], rx=12, sw=1.75, layer=0)
        top = y + (spare - 24) / 2
        s.text(x + 14, top + 13, title, 13, c[hue][0], True)
        s.line(x + w - 44, top + 9, x + w - 14, top + 9, hue, 2.2)
        for i, line in enumerate(code):
            base = top + 35 + 19 * i
            if hot and hot in line:
                at = x + 14 + width(line[: line.index(hot)], 12, mono=True)
                wide = width(hot, 12, mono=True)
                s.rect(at - 3, base - 13, wide + 6, 18, c[hue][2], rx=4)
            s.text(x + 14, base, line, 12, mono=True)
        y += box + 10
    return y - 10


def motions(s, x, y, pitch):
    """The card's tiles and the five things its cores do with one another."""
    c, tile = s.c, pitch - 2.5
    frag = Frag(s, x, y, list(range(17)), list(range(12)), pitch, tile, False)
    hot = {(8, 3): "w"}
    hot |= {(col, row): CAST for col in range(1, 7) for row in range(4, 7)}
    hot |= {(col, row): PARTS for col in range(1, 7) for row in range(8, 12)}
    hot |= {(col, row): KEYS for col in range(11, 17) for row in range(5, 11)}
    hot |= {core_at(118): LINK, core_at(119): LINK}
    strong = {(3, 9), core_at(118), core_at(119)}
    card_tiles(s, frag, hot, strong=strong, compact=True)
    for row, name in ((3, "X0"), (9, "X1")):  # wide enough for its name
        bx, by, w, h = frag.box(8, row)
        s.rect(bx - 3, by - 2, w + 6, h + 4, c["w"][2], c["w"][0], rx=3, sw=1.5)
        s.text(bx + w / 2, by + h / 2 + 4, name, 12, c["w"][0], True, anchor="middle")
    left, right = frag.box(8, 3)[0] - 4, frag.box(8, 3)[0] + tile + 4
    # the commands: from the host to X1, to X0, to the cores
    lane, mid, low, up = frag.cx(10), frag.cx(7) - 1, frag.cy(9), frag.cy(3)
    s.poly([(lane, y - 16), (lane, low), (right, low)], LINES, 2.2)
    s.text(lane + 9, y - 12, "host", 12, c["w"][0], True)
    s.poly([(left, low), (mid, low), (mid, up + 4), (left, up + 4)], LINES, 2.2)
    s.line(left, up - 3, frag.box(6, 3)[0] + tile + 1, up - 3, LINES, 2.2)
    s.line(right, up - 3, frag.box(11, 3)[0] - 1, up - 3, LINES, 2.2)
    # a product: tiles from a bank, along a row and down a column
    s.line(frag.cx(0), frag.cy(5), frag.box(6, 5)[0] + tile, frag.cy(5), CAST, 2.2)
    s.line(frag.cx(4), frag.cy(4), frag.cx(4), frag.box(4, 6)[1] + tile, CAST, 2.2)
    # a mean over rows: parts up to one core
    to = frag.cx(3), frag.cy(9)
    for col, row in ((1, 11), (3, 11), (5, 11), (6, 9)):
        a = frag.cx(col), frag.cy(row)
        far = max(abs(a[0] - to[0]), abs(a[1] - to[1]))
        part = (tile / 2 + 1) / far
        end = [q + (p - q) * part for p, q in zip(a, to, strict=True)]
        s.line(*a, *end, PARTS, 2)
    # an attention: a step of keys, handed on to the line above and the one below
    for col in (12, 15):
        for row in (6, 9):
            for other in (-1, 1):
                edge = frag.cy(row + other) + other * tile / 2
                s.line(frag.cx(col), frag.cy(row), frag.cx(col), edge, KEYS, 2)
            s.dot(frag.cx(col), frag.cy(row), KEYS)
    return frag


def other_card(s, frag, x, w):
    """The second card, dashed, at the end of the link cores' lines."""
    c, top = s.c, frag.ypos[2]
    s.rect(x, top, w, frag.bottom - top, "none", c[LINK][0], rx=9, sw=1.6, dash="5 4")
    s.text(x + w / 2, top + 22, "card 1", 12, c[LINK][0], True, anchor="middle")
    edge = frag.box(16, 11)[0] + frag.tile
    for down in (-3, 4):
        y = frag.cy(11) + down
        s.line(edge + 2, y, x + 8, y, LINK, 1.8, tail=True)


def motion_key(s, x, y, right):
    """The five motions by name."""
    at = x
    for hue, name in MOTIONS:
        wide = 30 + width(name)
        if at + wide > right:
            at, y = x, y + 20
        s.line(at, y, at + 23, y, hue, 2.2)
        s.text(at + 30, y + 4, name, 12)
        at += wide + 14
    return y + 4


def step(s, x, y, right):
    """A training step on two lanes: what Python gives, what the cores run."""
    c, ms = s.c, measured.STEP_MS
    left = x + 50
    scale = (right - left) / ms
    s.text(x, y + 12, "one training step", 12, None, True)
    s.text(right, y + 12, f"{ms:.0f} ms", 12, None, True, anchor="end")
    lanes = (y + 42, y + 72)
    for name, lane in zip(("Python", "cores"), lanes, strict=True):
        s.text(x, lane + 16, name, 12)
        s.rect(left, lane, right - left, 22, c["cell"], rx=0)
    for i, (_, given, gone, _, _) in enumerate(measured.STAGES):
        wide = (gone - given) * scale
        s.rect(left + given * scale, lanes[0], wide - 1, 22, c["k"][i % 2], rx=0)
    _, _, given, _, ran = measured.STAGES[0]
    s.text(left, lanes[0] - 6, f"forward, given in {given:.1f} ms", 12, c["mute"])
    one = (right - left) / len(measured.STEP)
    for i, letter in enumerate(measured.STEP):
        if letter != ".":
            hue = c[FAMILY[LETTER[letter]]][0]
            s.rect(left + i * one, lanes[1], one + 0.4, 22, hue, rx=0)
    at, under = left + ran * scale, lanes[1] + 22
    s.line(at, lanes[1] - 3, at, under + 5, "k", 1.6, head=False)
    s.text(
        at, under + 18, f"forward, run in {ran:.0f} ms", 12, c["mute"], anchor="middle"
    )
    return under + 20


def image(s, x, y, w, h, name, pixels=False):
    """A picture with round corners, cut to its place."""
    style = ' style="image-rendering:pixelated"' if pixels else ""
    key = name.split(".")[0]
    s.add(
        f'<clipPath id="{key}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>'
        f'</clipPath><image x="{x}" y="{y}" width="{w}" height="{h}" '
        f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{key})"{style} '
        f'href="{picture(name)}"/>'
    )


def times(s, x, y, w, each):
    """Five times, each beside another; the faster one is bold."""
    c = s.c
    for i, (name, ours, *rest) in enumerate(TIMES):
        top = y + each * i
        unit = "ms" if len(rest) == 2 else "µs"
        whose, theirs = rest if len(rest) == 2 else ("TT-NN", *rest)
        s.line(x, top, x + w, top, c["line"], 1, head=False)
        s.text(x, top + 16, name, 12)
        said = f"{ours:.0f} {unit}"
        s.text(x, top + 33, said, 13, c["a"][0], ours < theirs)
        s.text(
            x + w,
            top + 33,
            f"{whose} {theirs:.0f}",
            12,
            None,
            theirs < ours,
            anchor="end",
        )
    return y + each * len(TIMES)


def draw(theme):
    """The wide form: three columns."""
    s = Svg(theme, "You write, the card runs it by itself, what comes out")
    c, high = s.c, 436
    mid, last = 232, 618
    for x, name, hue in (
        (BOX_X, "you write", None),
        (mid, "the card runs it by itself", c["a"][0]),
        (last, "what comes out", None),
    ):
        s.text(x, 20, name, 17, hue, True)
    written(s, BOX_X, 34, 208, high)
    s.rect(mid, 34, 366, high, c["box"], c["a"][0], rx=16, sw=2.25, layer=0)
    x, right = mid + 16, mid + 350
    s.text(x, 58, "card 0", 13, None, True)
    s.text(x + 50, 58, "120 cores", 12, c["mute"])
    frag = motions(s, x, 70, 16)
    other_card(s, frag, frag.right + 16, right - frag.right - 16)
    under = motion_key(s, x, frag.bottom + 20, right)
    step(s, x, under + 16, right)
    for x in (mid - 19, last - 17):
        s.line(x, 250, x + 14, 250, "g", 2)
    w = W - last - 2
    image(s, last, 34, w, 118, "moss-note.jpg")
    s.text(last, 168, "MOSS-Image", 12, c["mute"])
    image(s, last, 178, w, w / 4, "learned-card.png", True)
    s.text(last, 178 + w / 4 + 16, "trained on a card", 12, c["mute"])
    times(s, last, 252, w, 44)
    return s.finish(34 + high + 3)


def draw_tall(theme):
    """For narrow screens: one column under another."""
    s = Svg(theme, "You write, the card runs it by itself, what comes out", width=TALL)
    c, w = s.c, TALL - 4
    s.text(2, 20, "you write", 17, None, True)
    y = written(s, 2, 32, w, 396) + 34
    s.text(2, y, "the card runs it by itself", 17, c["a"][0], True)
    top, x, right = y + 12, 16, TALL - 16
    s.text(x, top + 24, "card 0", 13, None, True)
    s.text(x + 50, top + 24, "120 cores", 12, c["mute"])
    frag = motions(s, x, top + 38, 17)
    other_card(s, frag, frag.right + 18, right - frag.right - 18)
    under = motion_key(s, x, frag.bottom + 20, right)
    low = step(s, x, under + 16, right) + 14
    s.rect(2, top, w, low - top, c["box"], c["a"][0], rx=16, sw=2.25, layer=0)
    y = low + 34
    s.text(2, y, "what comes out", 17, None, True)
    image(s, 2, y + 12, 190, 142, "moss-note.jpg")
    s.text(2, y + 171, "MOSS-Image", 12, c["mute"])
    image(s, 208, y + 12, 190, 47.5, "learned-card.png", True)
    s.text(208, y + 76, "trained on a card", 12, c["mute"])
    return s.finish(times(s, 2, y + 186, w, 42) + 2)


if __name__ == "__main__":
    write("whole", draw)
    write("whole-tall", draw_tall)
