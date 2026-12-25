"""The README's top figure, docs/images/teaser-{light,dark}.svg: what a user writes, the
cards running it, what comes out. python docs/images/teaser.py"""

import base64

import measured
from draw import FAMILY, REPO, Svg, code, write

W, H = 1280, 812
SMALL = 18.6
TOP = 58
DIFFUSION = "examples/diffusion.py"

# (title, file, [(line, hue of what it causes or None, a word beside it)])
CARDS = [
    (
        "tt is a torch device",
        DIFFUSION,
        [
            ('parser.add_argument("--device", default="tt")', "grey", ""),
            ("loss = flow_loss(model, batch, labels)", None, ""),
            ("loss.backward()", None, ""),
            ("optimizer.step()", None, ""),
        ],
    ),
    (
        "a call runs a kernel",
        DIFFUSION,
        [
            ("q, k, v = self.qkv(x)…", FAMILY["product"], "product"),
            (
                "x = F.scaled_dot_product_attention(q, k, v)",
                FAMILY["attention"],
                "",
            ),
            (
                "x = x + g * self.attention(self.norm1(x)…",
                FAMILY["normalize"],
                "norm",
            ),
            ('nn.GELU(approximate="tanh"),', FAMILY["map"], "map"),
        ],
    ),
    (
        "a new shape: nothing to compile",
        DIFFUSION,
        [
            ("pictures = sample(ema, noise, classes)", "grey", ""),
            (None, None, "160 images at once, after steps of 128"),
        ],
    ),
    (
        "two cards, the same script",
        "README.md",
        [("komorebi_nn.mesh([0, 1])", FAMILY["exchange"], "")],
    ),
]

LETTER = {
    "m": "map",
    "r": "reduce",
    "v": "move",
    "p": "product",
    "a": "attention",
    "n": "normalize",
    "s": "scatter",
}


def picture(name):
    """A picture of docs/images as a data URI."""
    kind = "jpeg" if name.endswith("jpg") else "png"
    data = (REPO / "docs" / "images" / name).read_bytes()
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def written(s, x, w):
    """The left column."""
    c, y, step = s.c, TOP, 38
    for title, file, lines in CARDS:
        h = 42 + step * len(lines) + 10
        s.rect(x, y, w, h, c["box"], c["line"], rx=8)
        s.text(x + 16, y + 28, title, 21, bold=True)
        if len(title) < 28:
            s.text(x + w - 14, y + 28, file, SMALL, c["mute"], anchor="end")
        for i, (line, hue, word) in enumerate(lines):
            ly = y + 42 + step * i
            if hue:
                s.rect(x + 1, ly, w - 2, step, c[hue][2], rx=0)
                s.rect(x + 1, ly, 5, step, c[hue][0], rx=0)
            if line:
                s.text(x + 16, ly + 25, code(file, line), SMALL, mono=True)
                ink = c[hue][0] if hue else c["mute"]
                s.text(x + w - 14, ly + 25, word, SMALL, ink, True, anchor="end")
            else:
                s.text(x + 16, ly + 25, word, SMALL, c["mute"])
        y += h + 31


def chips(s, x, y, letters, w=20, h=20):
    """Calls as squares in their families' colours."""
    for i, letter in enumerate(letters):
        s.rect(x + i * (w + 5), y, w, h, s.c[FAMILY[LETTER[letter]]][0], rx=4)


def running(s, x, w):
    """The middle column: the calls, the queue, the cores; then the measured step."""
    c = s.c
    s.rect(x, TOP, w, H - TOP - 16, "none", c["orange"][0], rx=8, sw=2)
    left, right = x + 18, x + w - 18
    y = TOP + 16
    s.text(left, y + 18, "Python gives calls and goes on", SMALL)
    chips(s, left, y + 32, "mvpnmpamrvpmnp")
    s.path([(left + 46, y + 56), (left + 46, y + 80)], "grey", 3)
    s.text(left + 62, y + 76, "queued in the card", SMALL, c["mute"])
    # the cores, on a product
    gy, cw, ch = y + 92, (right - left) / 12, 23
    for row in range(10):
        for k in range(12):
            s.rect(
                left + k * cw + 1.5,
                gy + row * ch + 1.5,
                cw - 3,
                ch - 3,
                c["orange"][1],
                c["orange"][0],
                rx=3,
            )
    y = gy + 10 * ch
    s.text(
        left, y + 24, "120 cores, now all on one product", SMALL, c["orange"][0], True
    )
    y += 50
    s.add(f'<path d="M{left},{y} H{right}" stroke="{c["line"]}"/>')
    # the step, measured
    s.text(left, y + 32, "one training step", 21, bold=True)
    s.text(
        right,
        y + 32,
        f"{measured.STEP_MS:.0f} ms",
        21,
        c["orange"][0],
        True,
        anchor="end",
    )
    s.text(left, y + 56, f"{measured.STEP_NAME}, every kernel", SMALL, c["mute"])
    by, one = y + 68, (right - left) / len(measured.STEP)
    s.rect(left, by, right - left, 60, c["cell"], rx=0)
    for i, letter in enumerate(measured.STEP):
        if letter != ".":
            hue = c[FAMILY[LETTER[letter]]][0]
            s.rect(left + i * one, by, one + 0.4, 60, hue, rx=0)
    for i, (part, began) in enumerate(measured.STEP_PARTS.items()):
        px = left + began / measured.STEP_MS * (right - left)
        s.add(f'<path d="M{px:.1f},{by + 60} v10" stroke="{c["mute"]}"/>')
        where = ((left, "start"), ((left + right) / 2, "middle"), (right, "end"))[i]
        s.text(where[0], by + 84, part, SMALL, c["mute"], anchor=where[1])
    ky = by + 98
    for px, name in ((left, "reduce"), (left + 110, "move")):
        s.rect(px, ky + 2, 16, 16, c[FAMILY[name]][0], rx=3)
        s.text(px + 24, ky + 17, name, SMALL, c["mute"])
    # one card, two cards
    y = ky + 50
    s.text(left, y + 10, "a diffusion model's, 32.6 M", 21, bold=True)
    longest = max(seconds for _, seconds in measured.TRAINING)
    for i, (name, seconds) in enumerate(measured.TRAINING):
        ry = y + 24 + i * 32
        hue = c[("orange", "pink", "grey")[i]][0]
        s.text(left, ry + 19, name, SMALL)
        s.rect(
            left + 98, ry + 3, (right - left - 170) * seconds / longest, 21, hue, rx=3
        )
        s.text(right, ry + 19, f"{seconds:.2f} s", SMALL, hue, True, anchor="end")


def made(s, x, w):
    """The right column."""
    c = s.c
    s.image(x, TOP, w, w, picture("zeta.jpg"))
    y = TOP + w
    s.text(x, y + 24, f"SDXL, 1024 px: {measured.PICTURE_SECONDS} s", SMALL, bold=True)
    s.text(x, y + 47, "Kohaku-XL Zeta, 28 steps", SMALL, c["mute"])
    y += 64
    for name, label in (("card", "card"), ("v100", "V100")):
        s.image(x, y, w - 60, (w - 60) / 4, picture(f"learned-{name}.png"))
        s.text(x + w, y + 30, label, SMALL, bold=True, anchor="end")
        y += (w - 60) / 4 + 5
    s.text(x, y + 18, "learned from nothing on both", SMALL, c["mute"])
    y += 36
    each = (H - 16 - y) / len(measured.CARDS)
    for what, value, beside in measured.CARDS:
        s.rect(x, y, w, each - 7, c["box"], c["line"], rx=6)
        s.text(x + 10, y + 23, what, SMALL)
        s.text(x + 10, y + 46, value, SMALL, c["green"][0], True)
        s.text(x + w - 10, y + 46, beside, SMALL, c["mute"], anchor="end")
        y += each


def draw(theme):
    """The figure in one theme."""
    s = Svg(
        theme, W, H, "Komorebi-NN: what you write, the cards running it, what comes out"
    )
    s.text(16, 38, "you write", 26, bold=True)
    s.text(584, 38, "the card runs it by itself", 26, s.c["orange"][0], True)
    s.text(1004, 38, "what comes out", 26, bold=True)
    if measured.DRAFT:
        s.text(W - 16, 38, "draft", SMALL, s.c["pink"][0], True, anchor="end")
    written(s, 16, 552)
    running(s, 584, 404)
    made(s, 1004, 260)
    return s


if __name__ == "__main__":
    write("teaser", draw)
