"""The README's top figure, docs/images/teaser-{light,dark}.svg: what a user writes, the
card running it by itself, what comes out. python docs/images/teaser.py"""

import measured
from card import (
    FAMILY,
    Frag,
    Svg,
    card_tiles,
    core_at,
    dram_name,
    width,
    write,
)
from draw import LETTER, code, picture

W, H = 1280, 884
TOP = 56
DIFFUSION = "examples/diffusion.py"
STEP, HEADER = 18, 27

# (title, hue of its arrow, the file its lines are from, lines); a line is (text, hue it
# is marked with, a note, the file if another); None: lines left out.
BLOCKS = [
    (
        "tt is a torch device",
        "w",
        DIFFUSION,
        [
            (
                '    parser.add_argument("--device", default="tt")',
                "w",
                "all that differs",
            ),
            None,
            ("            loss = flow_loss(model, batch, labels)", None, ""),
            ("            loss.backward()", None, "torch's own autograd"),
            ("            optimizer.step()", None, "and optimizers"),
        ],
    ),
    (
        "a call runs a kernel of its family",
        "a",
        DIFFUSION,
        [
            ("def attention(self, x):", None, ""),
            ("    b, n, c = x.shape", None, ""),
            (
                "    q, k, v = self.qkv(x).view(b, n, 3, self.heads, -1)…",
                "a",
                "product",
            ),
            ("    x = F.scaled_dot_product_attention(q, k, v)", "m", "attention"),
            ("    return self.out(x.transpose(1, 2).reshape(b, n, c))", "a", "product"),
            None,
            ('        nn.GELU(approximate="tanh"),', "w", "map"),
            ("    self.norm1 = nn.LayerNorm(width, …", "r", "normalize"),
        ],
    ),
    (
        "convolutions are products too",
        "a",
        "examples/conv_block.py",
        [
            ("    x = self.down(self.stem(x).relu())", "a", "2-D, 2-D"),
            ("    x = (x + self.wide(x.relu())).relu()", "a", "dilated, in groups"),
            ("    x = self.line(x.flatten(2))  # [N, channels, pixels]", "a", "1-D"),
            ("    alike = x @ x.transpose(1, 2) / x.shape[2]", "a", "product"),
        ],
    ),
    (
        "another batch: nothing is compiled",
        "e",
        DIFFUSION,
        [
            (
                "pictures = sample(ema, noise, classes)",
                "e",
                "160 images, after steps of 128",
            ),
        ],
    ),
    (
        "two cards, one device",
        "p",
        "README.md",
        [
            ("import komorebi_nn", None, ""),
            ("komorebi_nn.mesh([0, 1])", "p", "before the first use of tt"),
        ],
    ),
    (
        "the kernel behind it, in Komorebi",
        "l",
        "kernels/kernels.py, contract/multiply.hpp",
        [
            ("@km.handler", None, "", "K"),
            ("def product(self):", "l", "one, for every shape", "K"),
            ('    """One nn::Product, the command\'s block."""', None, "", "K"),
            None,
            ("for (uint32_t i = 0; i < chunks; ++i, ++at) {", None, "", "M"),
            (
                "    if (!multiply(chunk, at, summed)) {",
                "a",
                "onto the sums in L1",
                "M",
            ),
        ],
    ),
]
KERNELS = "src/komorebi_nn/kernels/"
FILES = {"K": KERNELS + "kernels.py", "M": KERNELS + "contract/multiply.hpp"}


def block(s, x, y, w, title, hue, file, rows):
    """One piece of code; returns its lower edge."""
    c = s.c
    h = HEADER + STEP * len(rows) + 7
    s.rect(x, y, w, h, c["box"], c["line"])
    s.line(x + 12, y + 14, x + 37, y + 14, hue, 2)
    s.text(x + 46, y + 18.5, title, 14, None, True)
    s.text(x + w - 12, y + 18.5, file, 12, c["mute"], anchor="end")
    for i, row in enumerate(rows):
        ly = y + HEADER + STEP * i
        if row is None:
            s.text(x + 14, ly + 13, "    ...", 12.5, c["mute"], mono=True)
            continue
        text, tint, note, *other = row
        code(FILES[other[0]] if other else file, text.strip())
        if tint:
            s.rect(x + 1, ly, w - 2, STEP, c[tint][2], rx=0)
            s.rect(x + 1, ly, 3, STEP, c[tint][0], rx=0)
        s.text(x + 14, ly + 13.5, text, 12.5, mono=True)
        if note:
            ink = c[tint][0] if tint else c["mute"]
            s.text(x + w - 12, ly + 13, note, 12, ink, True, anchor="end")
    return y + h


def grid(s, x, y, w):
    """The card with one product's traffic, as the planner cuts it; returns its end."""
    c, plan = s.c, measured.PLANS[0]
    across, down = plan["cell"]
    pitch = (w + 3) / 17
    frag = Frag(
        s,
        x,
        y + 50,
        list(range(17)),
        list(range(12)),
        pitch=pitch,
        tile=pitch - 3,
        heads=False,
    )
    tile = frag.tile
    s.rect(x, y, w, 24, c["bg"], c["rule"], rx=4, sw=1.4)
    s.text(x + 10, y + 16.5, "Python", 13, None, True)
    s.text(
        x + 62,
        y + 16.5,
        "gives a call: its words, 0.7 KB, and goes on",
        12.5,
        c["mute"],
    )

    def middle(index):
        px, py, pw, ph = frag.box(*core_at(index))
        return px + pw / 2, py + ph / 2

    # the call into X280 1, from there to the dispatcher, from there to every core
    x0, x1, ring = frag.box(8, 3), frag.box(8, 9), frag.cx(7)
    lane = frag.cx(10)
    s.poly([(lane, y + 25), (lane, frag.cy(9)), (x1[0] + tile + 2, frag.cy(9))], "w", 2)
    s.poly(
        [
            (x1[0] - 1, frag.cy(9)),
            (ring, frag.cy(9)),
            (ring, frag.cy(3) + 5),
            (x0[0] - 2, frag.cy(3) + 5),
        ],
        "w",
        2,
    )
    cy = frag.cy(3) - 4
    s.line(x0[0] - 1, cy, frag.box(6, 3)[0] + tile + 1, cy, "a", 2.2)
    s.line(x0[0] + tile + 1, cy, frag.box(11, 3)[0] - 1, cy, "a", 2.2)
    # a chunk of a from its bank to a row, one of b down a column
    for cell, column in ((0, 0), (2, 9)):
        first = plan["banks"][cell][0]
        assert dram_name(column, 10) in (f"D{first}", f"D{first + 1}")
        index = 12 * 8 + cell * across
        bank, (px, py) = frag.box(column, 10), middle(index)
        s.line(bank[0] + tile / 2, py, px + 1, py, "y", 2)
        s.line(px + 5, py, middle(index + across - 1)[0] + tile / 2, py, "l", 2.4)
    for column in (4, 10):
        px, py = middle(column)
        s.line(
            px, py - 2, px, middle(column + 12 * (down - 1))[1] + tile / 2 - 1, "e", 2.4
        )
    px, py = middle(12 * 6 + 5)
    s.line(px + 2, py, frag.box(9, 8)[0] - 1, py, "k", 2)
    hot = {core_at(k): "a" for k in range(120)}
    hot[(8, 3)] = "a"
    soft = {core_at(k) for k in range(120) if k % 12 // across % 2}
    card_tiles(s, frag, hot, soft=soft, compact=True)
    for cell in range(plan["cells"]):
        a = frag.box(*core_at(cell * across))
        b = frag.box(*core_at(cell * across + across - 1 + 12 * (down - 1)))
        s.rect(
            a[0] - 1.5,
            a[1] - 1.5,
            b[0] + b[2] - a[0] + 3,
            b[1] + b[3] - a[1] + 3,
            "none",
            c["a"][0],
            rx=3,
            sw=1.6,
            layer=2,
        )
    # the second card, over the links of the last two cores
    end = frag.bottom
    for index in (118, 119):
        px, _ = middle(index)
        s.line(px, end + 3, px, end + 19, "p", 2, tail=True)
    s.rect(x, end + 22, w, 24, c["bg"], c["p"][0], rx=4, sw=1.4, dash="5 4")
    s.text(x + 10, end + 38.5, "card 1", 13, c["p"][0], True)
    s.text(
        x + 60,
        end + 38.5,
        "with two: half the batch each, gradients over 4 links",
        12.5,
        c["mute"],
    )
    return end + 46


def key(s, x, y, w):
    """The arrows' kinds in two rows."""
    rows = [
        [("w", "call"), ("a", "command"), ("y", "from DRAM"), ("k", "to DRAM")],
        [("l", "x, along a row"), ("e", "weight, down a column"), ("p", "links")],
    ]
    for i, items in enumerate(rows):
        wide = [30 + width(name, 12.5) for _, name in items]
        px, gap = x, (w - sum(wide)) / (len(items) - 1)
        for (hue, name), each in zip(items, wide, strict=True):
            s.line(px, y + 21 * i + 6, px + 23, y + 21 * i + 6, hue, 2)
            s.text(px + 29, y + 21 * i + 10.5, name, 12.5, s.c["mute"])
            px += each + gap


def step(s, x, y, w):
    """One training step in three lines of time."""
    c = s.c
    s.text(x, y, "one training step, 7.4 M parameters", 14.5, None, True)
    total = f"{measured.STEP_MS:.0f} ms"
    s.text(x + w, y, total, 14.5, c["a"][0], True, anchor="end")
    x0 = x + 76
    scale = (x + w - x0) / measured.STEP_MS
    python, thread, cores = y + 32, y + 82, y + 118
    for name, ly, high in (
        ("Python", python, 22),
        ("X280 1", thread, 14),
        ("cores", cores, 40),
    ):
        s.text(x, ly + high / 2 + 4.5, name, 13, None, True)
        s.rect(x0, ly, x + w - x0, high, c["cell"], rx=0)
    s.rect(x0, thread, x + w - x0, 14, c["w"][1], rx=0)
    said = f"starts {measured.STEP_CALLS:,} calls by itself"
    s.text(x0 + 100, thread + 11, said, 11.5)
    one = (x + w - x0) / len(measured.STEP)
    for i, letter in enumerate(measured.STEP):
        if letter != ".":
            hue = c[FAMILY[LETTER[letter]]][0]
            s.rect(x0 + i * one, cores, one + 0.4, 40, hue, rx=0)
    for i, (name, given, gone, start, ran) in enumerate(measured.STAGES):
        a, b, end = (x0 + t * scale for t in (given, gone, ran))
        s.rect(a, python, b - a - 1, 22, c["k"][i % 2], rx=0)
        s.line(b, python + 22, b, python + 28, "k", 1.2, head=False)
        s.line(end, cores - 5, end, cores + 45, "k", 1.6, head=False)
        s.line(b, python + 28, end, cores - 5, "k", 1.2, "3 3", head=False)
        if name in ("forward", "backward"):
            at = (x0 + (start + ran) / 2 * scale, cores + 55)
            s.text(*at, f"{name} {ran - start:.0f}", 12, c["mute"], anchor="middle")
    s.text(
        x0,
        python - 6,
        f"forward given in {measured.STAGES[0][2]:.0f} ms",
        12,
        c["mute"],
    )
    s.text(x + w, cores + 55, "clip, update", 12, c["mute"], anchor="end")
    px, ky = x, cores + 66
    for name in ("map", "product", "attention", "normalize", "reduce", "move"):
        s.rect(px, ky, 11, 11, c[FAMILY[name]][0], rx=2)
        s.text(px + 15, ky + 10, name, 12, c["mute"])
        px += 22.5 + width(name, 12)
    return ky + 12


def bars(s, x, y, w):
    """A larger model's step on one card, two and a V100."""
    c = s.c
    s.text(x, y, "one step, 32.6 M parameters", 14.5, None, True)
    longest = max(ms for _, ms in measured.TRAINING)
    for i, (name, ms) in enumerate(measured.TRAINING):
        ry, hue = y + 11 + 25 * i, "apg"[i]
        s.text(x, ry + 14, name, 13, None, True)
        wide = (w - 90 - 58) * ms / longest
        s.rect(x + 90, ry, wide, 19, c[hue][0], rx=2)
        s.text(x + 96 + wide, ry + 14, f"{ms:.0f} ms", 13, None, True)


def middle_column(s, x, w):
    """The card and its time."""
    c = s.c
    s.rect(x, TOP, w, H - TOP - 16, c["bg"], c["a"][0], rx=6, sw=1.8, layer=0)
    ix, iw = x + 16, w - 32
    s.text(ix, TOP + 24, "card 0", 14, None, True)
    s.text(
        ix + 52,
        TOP + 24,
        "q, k, v = self.qkv(x), as the planner cuts it",
        12.5,
        c["mute"],
    )
    y = grid(s, ix, TOP + 36, iw)
    key(s, ix, y + 12, iw)
    y += 62
    s.line(ix, y, ix + iw, y, c["line"], 1, head=False)
    y = step(s, ix, y + 24, iw)
    s.line(ix, y + 12, ix + iw, y + 12, c["line"], 1, head=False)
    bars(s, ix, y + 36, iw)


def answers(s, x, y, w):
    """The right answers of a classifier after each epoch, on both devices."""
    c = s.c
    high, low, top = 78, 38, 66
    s.text(x, y + 12, "right, %", 13, None, True)
    left, base = x + 30, y + 24 + high
    scale, step = high / (top - low), (w - 46) / 4
    for v in (40, 50, 60):
        gy = base - (v - low) * scale
        s.line(left, gy, x + w, gy, c["line"], 1, head=False)
        s.text(left - 5, gy + 4, str(v), 11, c["mute"], anchor="end")
    for hue, curve in (("g", measured.RIGHT_V100), ("a", measured.RIGHT_CARD)):
        points = [
            (left + 8 + i * step, base - (v - low) * scale) for i, v in enumerate(curve)
        ]
        d = " L".join(f"{px:.1f},{py:.1f}" for px, py in points)
        s.add(
            f'<path d="M{d}" fill="none" stroke="{c[hue][0]}" stroke-width="2.5"/>', 2
        )
        for px, py in points:
            s.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{c[hue][0]}"/>')
    s.text(x + w, base - 20, "classifier.py, 5 epochs", 11, c["mute"], anchor="end")
    # the two curves' names, clear of the grid's lines
    for k, (said, hue) in enumerate((("V100", "g"), ("card", "a"))):
        near = x + w - 60 * (1 - k) - width(said, 12, True)
        s.rect(near - 18, y + 5, 12, 5, c[hue][0], rx=2)
        s.text(near, y + 12, said, 12, c[hue][0], True)
    return base + 8


def image(s, x, y, w, h, name):
    """A picture of docs/images."""
    s.add(
        f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'preserveAspectRatio="none" href="{picture(name)}"/>'
    )


def right_column(s, x, w):
    """What comes out."""
    c = s.c
    image(s, x, TOP, w, w, "zeta.jpg")
    s.rect(x, TOP, w, w, "none", c["line"], rx=0)
    y = TOP + w
    s.text(x, y + 17, "Kohaku-XL Zeta, SDXL", 13, None, True)
    s.text(x + w, y + 17, "on one card", 12, c["mute"], anchor="end")
    y += 28
    for name, label in (("card", "card"), ("v100", "V100")):
        side = (w - 40) / 4
        image(s, x, y, w - 40, side, f"learned-{name}.png")
        s.text(x + w, y + side / 2 + 4, label, 12.5, None, True, anchor="end")
        y += side + 4
    s.text(x, y + 12, "examples/diffusion.py, on each in bf16", 12, c["mute"])
    y = answers(s, x, y + 22, w) + 6
    each = (H - 16 - y + 6) / len(measured.CARDS)
    for what, how, value, beside, ahead in measured.CARDS:
        s.rect(x, y, w, each - 6, c["box"], c["line"])
        near = y + (each - 6) / 2
        s.text(x + 10, near - 3, what, 13, None, True)
        ink = c["r"][0] if ahead else c["e"][0]
        s.text(x + w - 10, near - 3, value, 13, ink, True, anchor="end")
        s.text(x + 10, near + 13, how, 11, c["mute"])
        s.text(x + w - 10, near + 13, beside, 11, anchor="end")
        y += each


def draw(theme):
    """The figure in one theme."""
    title = "Komorebi-NN: what you write, the card running it by itself, what comes out"
    s = Svg(theme, title, width=W)
    c = s.c
    lx, lw, mx, mw, rx, rw = 16, 552, 588, 408, 1016, 248
    s.text(lx, 36, "you write", 22, None, True)
    s.text(mx, 36, "the card runs it by itself", 22, c["a"][0], True)
    s.text(rx, 36, "what comes out", 22, None, True)
    rows = sum(len(spec[3]) for spec in BLOCKS)
    room = H - 16 - TOP - rows * STEP - len(BLOCKS) * (HEADER + 7)
    y = TOP
    for spec in BLOCKS:
        y = block(s, lx, y, lw, *spec) + room / (len(BLOCKS) - 1)
    middle_column(s, mx, mw)
    right_column(s, rx, rw)
    s.line(lx + lw + 3, 300, mx - 4, 300, "g", 2)
    s.line(mx + mw + 3, 300, rx - 4, 300, "g", 2)
    return s.finish(H)


if __name__ == "__main__":
    write("teaser", draw)
