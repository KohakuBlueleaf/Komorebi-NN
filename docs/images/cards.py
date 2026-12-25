"""docs/images/cards-{light,dark}.svg: two cards as one device: what each holds, how the
gradients are summed, where a step's time goes, what the second card gives.
python docs/images/cards.py"""

import measured
from card import (
    BOX_X,
    RIGHT,
    Frag,
    Svg,
    card_tiles,
    code_rows,
    core_at,
    key_row,
    lines,
    panel_frame,
    stack,
    width,
    write,
)

LEFT = BOX_X + 14
END = RIGHT - 14
LINK, HALF, SAME, TERMS = "p", "w", "k", "b"


def panel_two(s, y):
    """The two cards, their links, and what lies on each."""
    c = s.c
    pitch, tile = 22, 19
    span = 17 * pitch - (pitch - tile)
    top = y + 122
    apart = END - LEFT - 2 * span
    frags = [
        Frag(
            s,
            LEFT + k * (span + apart),
            top,
            list(range(17)),
            list(range(12)),
            pitch,
            tile,
            False,
        )
        for k in range(2)
    ]
    bottom = frags[0].bottom
    height = bottom + 152 - y
    said = "the batch is split; every parameter is on both"
    panel_frame(s, y, height, said, "examples/diffusion.py", LINK)
    code_rows(
        s,
        LEFT + 10,
        y + 36,
        LINK,
        lines(
            "examples/diffusion.py",
            (
                "batch = batch.to(device, non_blocking=True)",
                True,
                "split",
                "64 of the 128 images to each card",
            ),
            (
                "loss = flow_loss(model, batch, labels)",
                False,
                "each its half",
                "with its own copy of the parameters",
            ),
            (
                "loss.backward()",
                True,
                "sum",
                "a gradient that is read is added up over the links",
            ),
        ),
        limit=END,
    )
    for k, frag in enumerate(frags):
        s.text(frag.x, y + 112, f"card {k}", 12, None, True)
        s.text(frag.x + 48, y + 112, "118 cores work, 2 carry", 12, c["mute"])
        hot = {core_at(i): "a" for i in range(118)}
        hot[(8, 3)] = "a"
        carry = frag.box(*core_at(117))
        link = frag.box(*core_at(118))
        s.line(carry[0] + 12, carry[1] + 6, link[0] + 4, link[1] + 6, LINK, 1.8)
        card_tiles(s, frag, hot, soft=set(hot) - {(8, 3)}, compact=True)
        s.rect(*carry, c[LINK][0], c[LINK][0], rx=3)
        for i, index in enumerate((118, 119)):
            px, py, w, h = frag.box(*core_at(index))
            s.rect(px, py, w, h, c["bg"], c["fg"], rx=3, sw=1.6)
            s.text(px + w / 2, py + 14, f"L{i}", 11, c["fg"], True, anchor="middle")
    for link in range(4):  # each link core holds two
        core, side = divmod(link, 2)
        ends = []
        for frag in frags:
            px, py, w, h = frag.box(*core_at(118 + core))
            ends.append((px + 5 + side * 9, py + h + 1))
        level = bottom + 9 + link * 5
        (x1, y1), (x2, y2) = ends
        s.poly([(x1, y1), (x1, level), (x2, level), (x2, y2)], LINK, 1.8, tail=True)
    s.text(LEFT, bottom + 20, "four links", 12, c[LINK][0], True)
    # what lies in each card's DRAM
    rows = [
        (HALF, "Sharded(dim=0)", "images 0 to 63", "images 64 to 127"),
        (SAME, "Replicated", "7.4 M parameters", "7.4 M parameters"),
        (TERMS, "Partial(sum)", "gradients of its images", "gradients of its images"),
    ]
    for k, (hue, placed, *held) in enumerate(rows):
        ry = bottom + 42 + 25 * k
        for frag, what in zip(frags, held, strict=True):
            s.rect(frag.x, ry, 216, 20, c[hue][1], c[hue][0], rx=3)
            s.text(frag.x + 8, ry + 14, what, 12)
            s.text(frag.x + 226, ry + 14, placed, 12, None, mono=True)
    s.text(
        LEFT,
        y + height - 12,
        "The words are those of placement(x). Core 117 names the pages of an exchange,"
        " the link cores L0 and L1 carry them.",
        12,
        c["mute"],
    )
    return height


def pages(s, x, y, hues, side=13):
    """A line of pages in their colours; "" is a page that is not there."""
    for k, hue in enumerate(hues):
        if hue:
            name, shade = hue
            s.rect(x + k * side, y, side - 2, 22, s.c[name][shade], s.c[name][0], rx=2)


def panel_sum(s, y):
    """The gradients' sum: half to the other card, added, and back."""
    c = s.c
    height = 268
    said = "each card adds up half of the gradients and gives it back"
    panel_frame(s, y, height, said, "bridge/card/memory.cpp", LINK)
    each = 250
    names = ("send the other's half", "add up its own half", "send the sums back")
    for k, name in enumerate(names):
        x = LEFT + 62 + k * each
        s.text(x, y + 50, str(k + 1), 12, c[LINK][0], True)
        s.text(x + 14, y + 50, name, 12, None, True)
    first, second = y + 66, y + 126
    mine, other, summed = (TERMS, 1), (HALF, 1), ("a", 1)
    states = [  # what is in color on card 0 and on card 1
        ([mine] * 12, [other] * 12),
        ([mine] * 6 + [other] * 6, [other] * 6 + [mine] * 6),
        ([summed] * 12, [summed] * 12),
    ]
    for row, label in ((first, "card 0"), (second, "card 1")):
        s.text(LEFT, row + 15, label, 12, None, True)
    for k, (a, b) in enumerate(states):
        x = LEFT + 62 + k * each
        pages(s, x, first, a)
        pages(s, x, second, b)
        if k == 1:
            s.text(x + 78, first + 40, "+  in fp32", 12, c["mute"], anchor="middle")
            continue
        left, right = x + 3 * 13, x + 9 * 13
        if k == 0:
            s.line(right, first + 24, right, second - 2, LINK)
            s.line(left, second - 2, left, first + 24, LINK)
        else:
            s.line(left, first + 24, left, second - 2, LINK)
            s.line(right, second - 2, right, first + 24, LINK)
    code_rows(
        s,
        LEFT + 10,
        y + 166,
        LINK,
        lines(
            "src/komorebi_nn/native/bridge/card/memory.cpp",
            ("listed(small, packed, true);", False, "small ones", "side by side first"),
            ("add_up(packed, sum);", True, "one sum", "for all of them, however many"),
            ("listed(results, sum, false);", False, "and back", "to where each lies"),
        ),
        limit=END,
    )
    s.text(
        LEFT,
        y + height - 12,
        "Adding two such gradients, or scaling one, needs no exchange: each card works"
        " on its terms.",
        12,
        c["mute"],
    )
    return height


def panel_crossing(s, y):
    """Which operators exchange, and how much."""
    c, rows = s.c, measured.EXCHANGED
    height = 76 + 21 * len(rows) + 20
    count, sent = (sum(row[k] for row in rows) for k in (3, 4))
    said = f"what crosses in a step: {sent:.0f} MB in {count} exchanges"
    panel_frame(s, y, height, said, "docs/measure/exchanges.py", LINK)
    most = max(row[4] for row in rows)
    left = LEFT + 528
    for x, name in ((LEFT, "operator"), (LEFT + 262, "what crosses")):
        s.text(x, y + 48, name, 12, c["mute"])
    s.text(left - 14, y + 48, "exchanges", 12, c["mute"], anchor="end")
    s.text(left, y + 48, "MB in all", 12, c["mute"])
    for k, (stage, name, what, times, size) in enumerate(rows):
        ry = y + 68 + 21 * k
        s.text(LEFT, ry, name, 12, mono=True)
        s.text(LEFT + 188, ry, stage, 12, c["mute"])
        s.text(LEFT + 262, ry, what, 12)
        s.text(left - 14, ry, str(times), 12, anchor="end")
        wide = (END - left - 40) * size / most
        s.rect(left, ry - 11, wide, 14, c[LINK][0], rx=2)
        s.text(left + 8 + wide, ry, f"{size:.1f}", 12)
    s.text(
        LEFT,
        y + height - 10,
        "Under autocast the cast of a weight's gradient back to fp32 is what reads it."
        " The step has 7.4 M parameters.",
        12,
        c["mute"],
    )
    return height


def panel_parts(s, y):
    """The parts of a step on one card and on two."""
    c = s.c
    height = 40 + 82 * len(measured.PARTS) + 22
    said = "the images are shared out, the parameters are not"
    panel_frame(s, y, height, said, "docs/measure/steps.py", LINK)
    hues = {"forward": "w", "backward": "m", "clip": "y", "update": "g"}
    for k, (model, parts) in enumerate(measured.PARTS):
        top = y + 40 + 82 * k
        whole = sum(one for _, one, _ in parts)
        scale = (END - LEFT - 150) / whole
        s.text(LEFT, top + 14, f"{model} parameters", 12, None, True)
        for row in range(2):
            x, ry = LEFT + 96, top + 22 + 25 * row
            s.text(LEFT, ry + 15, ("one card", "two cards")[row], 12)
            for name, *times in parts:
                wide = times[row] * scale
                s.rect(x, ry, wide - 1, 21, c[hues[name]][0], rx=0)
                said = f"{name} {times[row]:.0f}"
                if width(said) + 8 < wide:
                    s.text(x + 5, ry + 15, said, 12, c["ink"])
                elif wide > 18:
                    s.text(
                        x + wide / 2,
                        ry + 15,
                        f"{times[row]:.0f}",
                        11,
                        c["ink"],
                        anchor="middle",
                    )
                x += wide
            total = sum(times[row] for _, *times in parts)
            s.text(x + 8, ry + 15, f"{total:.0f} ms", 12, None, True)
    x = LEFT
    for name, hue in hues.items():
        s.rect(x, y + height - 21, 11, 11, c[hue][0], rx=2)
        s.text(x + 16, y + height - 11, name, 12, c["mute"])
        x += 34 + width(name)
    s.text(
        END, y + height - 11, "ms, each part waited for", 12, c["mute"], anchor="end"
    )
    return height


def panel_gain(s, y):
    """The step's time on one card over that on two, by batch and model."""
    c = s.c
    height = 330
    said = "what the second card gives grows with the work a card has"
    panel_frame(s, y, height, said, "docs/measure/steps.py", LINK)
    x0, x1, y0, y1 = LEFT + 40, LEFT + 392, y + 268, y + 46
    low, high = 0.8, 2.1
    sizes = [32, 64, 128, 256, 512]

    def at(k, gain):
        return (
            x0 + 24 + k * (x1 - x0 - 48) / (len(sizes) - 1),
            y0 - (gain - low) / (high - low) * (y0 - y1),
        )

    for gain in (1, 1.25, 1.5, 1.75, 2):
        gy = at(0, gain)[1]
        strong = gain in (1, 2)
        s.line(
            x0,
            gy,
            x1,
            gy,
            c["mute" if strong else "line"],
            1,
            "5 3" if strong else None,
            head=False,
        )
        s.text(x0 - 6, gy + 4, f"{gain:g} x", 12, c["mute"], anchor="end")
    s.text(x0 + 6, at(0, 2)[1] - 6, "two cards twice as fast", 12, c["mute"])
    for k, size in enumerate(sizes):
        s.text(at(k, 1)[0], y0 + 18, str(size), 12, c["mute"], anchor="middle")
    s.text((x0 + x1) / 2, y0 + 36, "images a step", 12, c["mute"], anchor="middle")
    table = LEFT + 424
    for x, name in (
        (0, "ms a step"),
        (136, "images"),
        (200, "one"),
        (262, "two"),
        (END - table, ""),
    ):
        s.text(
            table + x, y + 48, name, 12, c["mute"], anchor="start" if x == 0 else "end"
        )
    ry = y + 68
    if not measured.GAIN:
        s.text(table, ry, "not measured yet", 12, c["mute"])
    for (model, times), hue in zip(measured.GAIN, (LINK, "m", "a"), strict=False):
        points = []
        for size, one, two in times:
            px, py = at(sizes.index(size), one / two)
            points.append((px, py))
        for a, b in zip(points, points[1:], strict=False):
            s.line(*a, *b, hue, 2.2, head=False)
        for px, py in points:
            s.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{c[hue][0]}"/>', 2)
        s.rect(table, ry - 10, 11, 11, c[hue][0], rx=2)
        s.text(table + 16, ry, model, 12, c[hue][0], True)
        for size, one, two in times:
            s.text(table + 136, ry, str(size), 12, anchor="end")
            s.text(table + 200, ry, f"{one:.0f}", 12, anchor="end")
            s.text(table + 262, ry, f"{two:.0f}", 12, None, True, anchor="end")
            s.text(END, ry, f"{one / two:.2f} x", 12, c[hue][0], anchor="end")
            ry += 16
        ry += 6
    return height


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, "Two cards as one device: a batch split, gradients summed")
    bottom = stack(s, [panel_two, panel_sum, panel_crossing, panel_parts, panel_gain])
    end = key_row(
        s,
        bottom + 2,
        [(LINK, "over the links"), ("group", "a core"), ("dram", "DRAM bank")],
        [
            "Two P150A cards on one host, joined by four links. Times are of"
            " examples/diffusion.py's step.",
        ],
    )
    return s.finish(int(end + 8))


if __name__ == "__main__":
    write("cards", draw)
