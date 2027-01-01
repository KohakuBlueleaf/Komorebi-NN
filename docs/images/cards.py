"""docs/images/cards-{light,dark}.svg: two cards as one device: what each holds, how the
gradients are summed, where a step's time goes, what the second card gives.
python docs/images/cards.py"""

import measured
from card import (
    BOX_X,
    RIGHT,
    Frag,
    card_tiles,
    code_rows,
    core_at,
    lines,
    panel_frame,
    width,
    write_panels,
)

LEFT = BOX_X + 14
END = RIGHT - 14
LINK, HALF, SAME, TERMS = "p", "w", "k", "b"


def panel_two(s, y):
    """The two cards, their links, and what lies on each."""
    c = s.c
    pitch, tile = 22, 19
    span = 17 * pitch - (pitch - tile)
    top = y + 141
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
                False,
                "each its images'",
                "gradients, not added up yet",
            ),
            (
                "nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
                True,
                "one sum",
                "of the weights' gradients, over the links",
            ),
        ),
        limit=END,
    )
    for k, frag in enumerate(frags):
        s.text(frag.x, y + 131, f"card {k}", 12, None, True)
        s.text(frag.x + 48, y + 131, "118 cores work, 2 carry", 12, c["mute"])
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
            ("add_up(from, to);", True, "one sum", "for all of them, however many"),
            ("listed(results, sum, false);", False, "and back", "to where each lies"),
        ),
        limit=END,
    )
    s.text(
        LEFT,
        y + height - 12,
        "Adding two such gradients, scaling one or casting it to fp32 needs no"
        " exchange: each card works on its terms.",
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
        "The clip is the first to read the weights' gradients, so it sums them all."
        " 7.4 M parameters, 128 images.",
        12,
        c["mute"],
    )
    return height


KINDS = (
    ("work on the images", "w"),
    ("norm, AdamW, average", "y"),
    ("exchanges", LINK),
    ("waiting for Python", "e"),
    ("between calls", "g"),
)


def spent(s, y, name, times, scale):
    """A step as a bar of its kinds of time, and their sum."""
    c, x = s.c, LEFT + 96
    s.text(LEFT, y + 15, name, 12)
    for (_, hue), took in zip(KINDS, times, strict=True):
        wide = took * scale
        if took:
            s.rect(x, y, max(wide - 1, 1.2), 21, c[hue][0], rx=0)
        if wide > 26:
            said = f"{took:.0f}"
            s.text(x + wide / 2, y + 15, said, 12, c["ink"], True, anchor="middle")
        x += wide
    s.text(x + 8, y + 15, f"{sum(times):.0f} ms", 12, None, True)


def panel_parts(s, y):
    """Where a step's time goes on one card and on two, and with next to no images."""
    c = s.c
    each = 82
    height = 40 + each * len(measured.SHARED_OUT) + 57 + 52
    said = "the images are shared out, the parameters and Python are not"
    panel_frame(s, y, height, said, "docs/measure/steps.py --shares", LINK)
    room = END - LEFT - 150
    for k, (images, one, two) in enumerate(measured.SHARED_OUT):
        top = y + 40 + each * k
        s.text(LEFT, top + 14, f"{images} images", 12, None, True)
        spent(s, top + 22, "one card", one, room / sum(one))
        spent(s, top + 47, "two cards", two, room / sum(one))
    top = y + 40 + each * len(measured.SHARED_OUT)
    s.text(LEFT, top + 14, "4 images: Python's pace", 12, None, True)
    scale = room / sum(measured.SHARED_OUT[0][1])  # that of the 128 images
    spent(s, top + 22, "two cards", measured.FOUR_IMAGES, scale)
    x, ky = LEFT, y + height - 39
    for name, hue in KINDS:
        s.rect(x, ky, 11, 11, c[hue][0], rx=2)
        s.text(x + 16, ky + 10, name, 12)
        x += 36 + width(name)
    s.text(
        LEFT,
        y + height - 10,
        "Timed with the profile on. The bars of 128 and of 4 images have one scale,"
        " those of 512 their own.",
        12,
        c["mute"],
    )
    return height


def panel_gain(s, y):
    """The time of a step on one card and on two, and one over the other."""
    c, rows = s.c, measured.GAIN
    each, top = 25, y + 68
    height = 68 + each * len(rows) + 46
    most = max(one / two for *_, one, two in rows)
    said = f"large batches gain up to {most:.2f} times, small ones nothing"
    panel_frame(s, y, height, said, "examples/", LINK)
    x0, x1 = LEFT + 356, END - 60
    scale = (x1 - x0) / 2
    for x, name, anchor in (
        (LEFT + 262, "one, ms", "end"),
        (LEFT + 330, "two, ms", "end"),
        (LEFT, "a step of", "start"),
    ):
        s.text(x, y + 48, name, 12, c["mute"], anchor=anchor)
    base = top + each * len(rows) - 6
    for times in (1, 2):
        gx = x0 + times * scale
        s.line(gx, y + 54, gx, base, c["mute"], 1, "5 3", head=False)
        s.text(
            gx,
            y + 48,
            ("as fast as one", "twice as fast")[times - 1],
            12,
            c["mute"],
            anchor="middle",
        )
    for k, (program, size, one, two) in enumerate(rows):
        ry = top + each * k
        gain = one / two
        s.text(LEFT, ry + 9, program, 12, mono=True)
        s.text(LEFT + 112, ry + 9, size, 12, c["mute"])
        s.text(LEFT + 262, ry + 9, f"{one:.0f}", 12, anchor="end")
        s.text(LEFT + 330, ry + 9, f"{two:.0f}", 12, None, True, anchor="end")
        hue = LINK if gain > 1 else "g"
        s.rect(x0, ry - 4, gain * scale, 17, c[hue][0], rx=2)
        s.text(
            x0 + gain * scale - 8,
            ry + 9,
            f"{gain:.2f} x",
            12,
            c["ink"],
            True,
            anchor="end",
        )
    runs, least, most = measured.SMALL_SPREAD
    s.text(
        LEFT,
        y + height - 12,
        f"Medians without the profile. With 32 images the host decides: {runs} runs on"
        f" two cards took {least} to {most} ms.",
        12,
        c["mute"],
    )
    return height


FIGURES = {
    "cards-two": (
        panel_two,
        "Two cards as one device: a batch split, the parameters on both",
        [(LINK, "over the links"), ("group", "a core"), ("dram", "DRAM bank")],
    ),
    "cards-sum": (
        panel_sum,
        "Each card adds up half of the gradients and gives it back",
        (),
    ),
    "cards-crossing": (panel_crossing, "What crosses between the cards in a step", ()),
    "cards-parts": (
        panel_parts,
        "Where the time of a step goes on one card and on two",
        (),
    ),
    "cards-gain": (panel_gain, "How much faster two cards are than one", ()),
}


if __name__ == "__main__":
    write_panels(FIGURES)
