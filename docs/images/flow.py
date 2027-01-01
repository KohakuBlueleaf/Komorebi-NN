"""docs/images/flow-{light,dark}.svg and flow-tall-*: a line of PyTorch on its way to
the cores and back: the four parts on the host, the card, and what each of three kinds
of call passes. python docs/images/flow.py"""

import measured
from card import Frag, Svg, card_tiles, core_at, key_row, write
from draw import width

WIDE, TALL = 802, 400
NEW, SEEN, GRAPH = "e", "k", "l"  # the three ways
FULL, KEPT = measured.PLANNING_US[0], measured.HOST_US["linear"]
LISTED = measured.HOST_US["list"] / len(measured.BLOCK["compiled"])
SAID = {
    NEW: ("a new shape", f"{FULL / 1e3:.0f} ms, once"),
    SEEN: ("a call seen before", f"{KEPT:.1f} µs"),
    GRAPH: ("a compiled graph", f"{LISTED:.1f} µs a command"),
}
ENTRIES = (
    ("y = F.linear(x, w)", "eager"),
    ("loss.backward()", "autograd"),
    ("torch.compile(model)", "a graph"),
)


def way(s, points, hue):
    """A piece of a way: a thick line, without a head."""
    d = " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
    s.add(
        f'<path d="M{d}" fill="none" stroke="{s.c[hue][0]}" stroke-width="2.6" '
        'stroke-linejoin="round" stroke-linecap="round"/>',
        2,
    )


def stop(s, x, y, hue):
    """Where a way stops in a bar."""
    s.add(
        f'<circle cx="{x}" cy="{y}" r="6" fill="{s.c[hue][0]}" '
        f'stroke="{s.c["bg"]}" stroke-width="2"/>',
        2,
    )


def said(s, x, y, hue, anchor="start"):
    """A way's name and its time."""
    name, time = SAID[hue]
    wide = width(name) + 8 + width(time, bold=True)
    x -= wide if anchor == "end" else 0
    s.text(x, y, name, 12, s.c[hue][0])
    s.text(x + width(name) + 8, y, time, 12, s.c[hue][0], True)


def tensor(s, x, y, columns, rows, hue, turned=False):
    """A small tensor: its first row, or first column where it is turned, is full."""
    for i in range(rows):
        for j in range(columns):
            first = (j if turned else i) == 0
            fill = s.c[hue][0 if first else 2]
            s.rect(x + 9 * j, y + 9 * i, 8, 8, fill, rx=1)


def faced(s, x, y):
    """An operator becomes one of the families."""
    c, others = s.c, (("map", "w"), ("norm", "r"), ("move", "y"))
    s.text(x, y + 4, "linear", 12, mono=True)
    s.line(x + 50, y, x + 76, y, "g")
    w = width("product", 12, True) + 16
    s.rect(x + 82, y - 10, w, 20, c["a"][0], rx=10)
    s.text(x + 82 + w / 2, y + 4, "product", 12, c["ink"], True, anchor="middle")
    at = x + 90 + w
    for name, hue in others[: 2 if s.width == TALL else 3]:
        w = width(name) + 14
        s.rect(at, y - 10, w, 20, c[hue][1], c[hue][0], rx=10)
        s.text(at + w / 2, y + 4, name, 12, anchor="middle")
        at += w + 6


def bridged(s, x, y):
    """A view is read as it lies; the result gets its place on a card."""
    c = s.c
    tensor(s, x, y - 13, 5, 3, "a")
    s.text(x + 52, y + 4, "x.T", 12, mono=True)
    tensor(s, x + 82, y - 22, 3, 5, "a", True)
    s.line(x + 118, y, x + 144, y, "g")
    s.text(x + 152, y + 4, "y", 12, mono=True)
    tensor(s, x + 166, y - 13, 3, 3, "b")
    s.text(x + 202, y + 4, "on card 0", 12)
    s.rect(x + 196, y - 13, width("on card 0") + 12, 26, "none", c["rule"], rx=5)


def planned(s, x, y):
    """Shapes become words."""
    c, at = s.c, x
    for name, count, hue in (("cut", 3, "a"), ("blocks", 5, "a"), ("buffers", 14, "g")):
        for i in range(count):
            s.rect(at + 11 * i, y - 15, 9.5, 11, c[hue][2], c[hue][0], rx=2, sw=0.8)
        s.text(at, y + 13, name, 12)
        at += max(11 * count, width(name)) + 10


def queued(s, x, y):
    """A bit for each of the calls before it; the first and the third are set."""
    c = s.c
    for d in range(12, 0, -1):
        fill = c["w"][0] if d in (1, 3) else c["bg"]
        s.rect(x + (12 - d) * 12, y - 8, 10.5, 15, fill, c["w"][0], rx=2, sw=0.8)
    short = "1st, 3rd before it"
    words = short if s.width == TALL else "waits for the 1st and the 3rd before it"
    s.text(x + 154, y + 4, words, 12)


BARS = (
    ("face", "native/face", faced, (NEW, SEEN)),
    ("bridge", "native/bridge", bridged, (NEW,)),
    ("planner", "kernels/plan", planned, (NEW,)),
    ("queue", "native/queue", queued, (NEW, SEEN, GRAPH)),
)


def bars(s, left, right, y, high, pitch, tall=False):
    """The four parts; those a way does not pass end before it. Returns where the ways
    run and the y under the last."""
    c = s.c
    ways = {NEW: left + 20, SEEN: right - 48, GRAPH: right - 16}
    for i, (name, folder, things, stops) in enumerate(BARS):
        top = y + i * pitch
        end = right - (0 if GRAPH in stops else 32 if SEEN in stops else 64)
        s.rect(left, top, end - left, high, c["bg"], c["rule"], rx=7, sw=1.5)
        for hue in stops:
            stop(s, ways[hue], top + high / 2, hue)
        s.text(left + 38, top + (20 if tall else high / 2 - 3), name, 14, None, True)
        at = (left + 38 + width(name, 14, True) + 10) if tall else left + 38
        s.text(at, top + (20 if tall else high / 2 + 14), folder, 12, c["mute"])
        things(s, left + (38 if tall else 150), top + (52 if tall else high / 2))
    return ways, y + 3 * pitch + high


def grid(s, x, y):
    """The card's tiles, its X280s and the ways between them."""
    frag = Frag(s, x, y, list(range(17)), list(range(12)), 19, 16, False)
    hot = {core_at(k): "a" for k in range(120)} | {(8, 3): "a"}
    card_tiles(s, frag, hot, strong={core_at(71)}, compact=True)
    for row in (3, 9):  # wide enough for its name
        hue = "a" if row == 3 else "w"
        bx, by, w, h = frag.box(8, row)
        s.rect(bx - 3, by - 2, w + 6, h + 4, s.c[hue][2], s.c[hue][0], rx=3, sw=1.5)
        name = "X0" if row == 3 else "X1"
        s.text(bx + w / 2, by + 12.5, name, 12, s.c[hue][0], True, anchor="middle")
    mid = frag.cx(7)
    low, up = frag.cy(9), frag.cy(3)
    left = frag.box(8, 3)[0] - 4
    s.poly(
        [(left, low - 3), (mid + 3, low - 3), (mid + 3, up + 4), (left, up + 4)], "w", 2
    )
    s.line(left, up - 4, frag.box(6, 3)[0] + 18, up - 4, "a", 2)
    s.line(left + 24, up - 4, frag.box(11, 3)[0] - 2, up - 4, "a", 2)
    for col, near in ((0, 2), (9, 12)):  # tiles in and out of two banks
        row = 6 if col == 0 else 7
        a, b = frag.box(col, row), frag.box(near, row)
        s.line(a[0] + 17, a[1] + 4, b[0] + 2, a[1] + 4, "y", 1.6)
        s.line(b[0] + 2, a[1] + 12, a[0] + 17, a[1] + 12, "y", 1.6)
    return frag


def core(s, x, y, w):
    """One core opened: the next commands, the one program, the tiles; its height."""
    c = s.c
    s.text(x + 12, y + 22, "takes the next command by itself", 12, None, True)
    at = x + 12
    for number, hue in ((83, "a"), (82, "w"), (81, "w")):
        s.rect(at, y + 34, 36, 24, c[hue][2], c[hue][0], rx=5)
        s.text(at + 18, y + 50, str(number), 12, anchor="middle")
        at += 42
    s.line(at, y + 46, at + 26, y + 46, "g")
    s.rect(at + 32, y + 32, w - (at + 44 - x), 28, c["m"][0], rx=5)
    middle = (at + 32 + x + w - 12) / 2
    s.text(middle, y + 50, "80 runs", 12, c["ink"], True, anchor="middle")
    s.text(x + 12, y + 86, "one program: every kernel", 12, None, True)
    px, py = x + 12, y + 96
    names = ("map", "w"), ("move", "y"), ("reduce", "b"), ("norm", "r")
    names += ("product", "a"), ("attention", "m"), ("sort", "g"), ("scatter", "g")
    for name, hue in (*names, ("scan", "g"), ("pool", "b"), ("send", "p")):
        runs = name == "attention"
        wide = width(name, 12, runs) + 13
        if px + wide > x + w - 8:
            px, py = x + 12, py + 24
        s.rect(px, py, wide, 20, c[hue][0 if runs else 1], c[hue][0], rx=10)
        ink = c["ink"] if runs else c["fg"]
        s.text(px + wide / 2, py + 14, name, 12, ink, runs, anchor="middle")
        px += wide + 5
    row = py + 38
    high = row + 38 - y
    s.rect(x, y, w, high, c["bg"], c["a"][0], rx=10, sw=1.75, layer=0)
    s.rect(x + 12, row, 62, 26, c["dram"], rx=4)
    s.text(x + 43, row + 17, "DRAM", 12, anchor="middle")
    s.line(x + 78, row + 7, x + 118, row + 7, "y")
    s.line(x + 118, row + 19, x + 78, row + 19, "y")
    s.text(x + 126, row + 17, "tiles in, tiles out", 12)
    return high


def lines_down(s, x, y1, y2, x2):
    """The command's lines through the window into X280 1."""
    s.poly([(x, y1), (x, y2), (x2, y2)], "w", 2.4)


def whose(s, y1, y2, name, notes=()):
    """A bracket at the left edge."""
    c, middle = s.c, (y1 + y2) / 2 - 8 * len(notes)
    d = f"M94,{y1} H89 V{y2} H94"
    s.add(f'<path d="{d}" fill="none" stroke="{c["rule"]}" stroke-width="1.6"/>')
    s.text(84, middle + 4, name, 12, None, True, anchor="end")
    for i, note in enumerate(notes):
        s.text(84, middle + 21 + 16 * i, note, 12, c["mute"], anchor="end")


def ground(s, x, y, w, h, name, hue):
    """The host's or the card's ground."""
    s.rect(x, y, w, h, s.c["box"], s.c[hue][0], rx=16, sw=1.75, layer=0)
    s.text(x + w - 14, y + 23, name, 15, s.c[hue][0], True, anchor="end")


KEYS = [
    ("x280", "X1: X280 1, the list and its thread"),
    ("x280d", "X0: X280 0, the dispatcher"),
    ("y", "tiles, DRAM and back"),
]


def draw(theme):
    """The wide form."""
    s = Svg(theme, "From a line of PyTorch to 120 cores, and back")
    c, left, right = s.c, 116, 786
    ground(s, 100, 2, 700, 466, "host", "k")
    ground(s, 100, 502, 700, 276, "card", "a")
    s.text(left, 26, "from a line of PyTorch to 120 cores", 15, None, True)
    boxes = ((left, 206), (left + 216, 206), (left + 440, 230))
    for (x, w), (line, kind) in zip(boxes, ENTRIES, strict=True):
        s.rect(x, 40, w, 46, c["bg"], c["rule"], rx=7, sw=1.5)
        s.text(x + 12, 60, line, 12, None, True, mono=True)
        s.text(x + 12, 77, kind, 12, c["mute"])
    s.line(left + 2, 93, left + 420, 93, c["rule"], 1.6, head=False)
    ways, under = bars(s, left, right, 150, 56, 66)
    low = 150 + 3 * 66 + 28
    way(s, [(ways[NEW], 94), (ways[NEW], low)], NEW)
    turn = left + 400
    way(s, [(turn, 94), (turn, 136), (ways[SEEN], 136), (ways[SEEN], low)], SEEN)
    way(s, [(ways[GRAPH], 87), (ways[GRAPH], low)], GRAPH)
    said(s, ways[NEW] + 10, 116, NEW)
    said(s, turn + 10, 129, SEEN)
    said(s, ways[GRAPH] - 10, 107, GRAPH, "end")
    frag = grid(s, 150, 540)
    lane, back = frag.cx(9) + 19 / 2, frag.cx(7) - 5
    lines_down(s, lane, under + 2, frag.cy(9), frag.box(8, 9)[0] + 21)
    s.chip(lane + 64, 485, "lines of 64 B", "w")
    # back: a word a card in the host's memory
    word = under + 30
    s.poly(
        [
            (frag.box(8, 9)[0] - 4, frag.cy(9) + 5),
            (back, frag.cy(9) + 5),
            (back, word + 12),
        ],
        "k",
        1.2,
    )
    s.rect(back - 8, word - 8, 16, 16, c["k"][0], rx=3)
    s.line(back - 12, word, back - 46, word, "k", 1.2)
    s.text(left, word + 4, "loss.item()", 12, None, True, mono=True)
    s.text(left, word + 22, "only this waits", 12, c["mute"])
    s.text(lane + 14, word + 4, "one word a card: how far it is", 12, c["mute"])
    s.text(right, 489, "PCIe", 12, c["mute"], anchor="end")
    x = 514
    box = frag.box(*core_at(71))
    high = core(s, x, 554, right - x)
    for y1, y2 in ((box[1], 562), (box[1] + 16, 554 + high - 8)):
        s.line(box[0] + 17, y1, x - 3, y2, "a", 1.2, "3 3", head=False)
    whose(s, 40, 86, "PyTorch")
    whose(s, 150, under, "Komorebi-NN")
    whose(s, 548, 650, "Komorebi", ("dispatcher,", "the program", "on a core"))
    whose(s, 668, 768, "Komorebi-NN", ("the list, its", "thread, the", "kernels"))
    return s.finish(key_row(s, 792, KEYS) - 6)


def draw_tall(theme):
    """For narrow screens: the same, one under another."""
    s = Svg(theme, "From a line of PyTorch to 120 cores, and back", width=TALL)
    c, left, right = s.c, 14, TALL - 14
    ground(s, 2, 2, TALL - 4, 646, "host", "k")
    s.text(left, 26, "from PyTorch to 120 cores", 15, None, True)
    for i, (line, kind) in enumerate(ENTRIES):
        y = 40 + 38 * i
        w = right - left - (0 if i == 2 else 32)
        s.rect(left, y, w, 32, c["bg"], c["rule"], rx=7, sw=1.5)
        s.text(left + 38, y + 20, line, 12, None, True, mono=True)
        s.text(
            left + w - (72 if i == 2 else 52), y + 20, kind, 12, c["mute"], anchor="end"
        )
    first = 224
    ways, under = bars(s, left, right, first, 82, 92, True)
    low = first + 3 * 92 + 41
    way(s, [(ways[NEW], 56), (ways[NEW], low)], NEW)
    way(s, [(ways[SEEN], 94), (ways[SEEN], low)], SEEN)
    way(s, [(ways[GRAPH], 132), (ways[GRAPH], low)], GRAPH)
    for x, y, hue in (
        (ways[NEW], 56, NEW),
        (ways[SEEN], 94, SEEN),
        (ways[GRAPH], 132, GRAPH),
    ):
        stop(s, x, y, hue)
    said(s, ways[NEW] + 12, 170, NEW)
    said(s, ways[SEEN] - 12, 190, SEEN, "end")
    said(s, ways[SEEN] - 12, 210, GRAPH, "end")
    ground(s, 2, 682, TALL - 4, 498, "card", "a")
    frag = grid(s, 40, 720)
    lane, back = frag.cx(9) + 19 / 2, frag.cx(7) - 5
    lines_down(s, lane, under + 2, frag.cy(9), frag.box(8, 9)[0] + 21)
    s.chip(lane + 64, 665, "lines of 64 B", "w")
    word = under + 30
    s.poly(
        [
            (frag.box(8, 9)[0] - 4, frag.cy(9) + 5),
            (back, frag.cy(9) + 5),
            (back, word + 12),
        ],
        "k",
        1.2,
    )
    s.rect(back - 8, word - 8, 16, 16, c["k"][0], rx=3)
    s.line(back - 12, word, back - 46, word, "k", 1.2)
    s.text(left, word + 4, "loss.item()", 12, None, True, mono=True)
    s.text(left, word + 22, "only this waits", 12, c["mute"])
    s.text(lane + 14, word + 4, "one word a card", 12, c["mute"])
    core(s, left, 974, right - left)
    for i, item in enumerate(KEYS):
        under = key_row(s, 1194 + 24 * i, [item])
    return s.finish(under - 6)


if __name__ == "__main__":
    write("flow", draw)
    write("flow-tall", draw_tall)
