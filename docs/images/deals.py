"""How an attention deals its own work to the cores: one shape on the grid, with a
closer look at a chain of lines, and a causal head cut in pairs of pieces. The deals
are the planner's (docs/measure/deals.cpp)."""

from card import BOX_W, BOX_X, Svg, key_row, panel_frame, write
from draw import width
from measured import DEALS

FILES = "attention/schedule.h, flow.h"
PITCH, TILE = 31, 27


def core_box(x, y, core):
    """A core's tile, the two halves of the grid side by side."""
    row, col = divmod(core, 12)
    return x + col * PITCH + (8 if col > 5 else 0), y + row * PITCH, TILE, TILE


def grid(s, x, y, deal):
    """The 120 cores, each in the tone of its head; head 0 in full colour."""
    c = s.c
    edge, fill, pale = c["m"]
    firsts = {}
    for core in range(120):
        px, py, w, h = core_box(x, y, core)
        line = core // deal["across"]
        if line >= deal["lines"]:
            s.rect(px, py, w, h, c["cell"], rx=3)
            continue
        head = deal["runs"][line][0][0]
        firsts.setdefault(head, core)
        tone = edge if head == 0 else pale if head % 2 else fill
        s.rect(px, py, w, h, tone, edge, rx=3)
    for head, core in firsts.items():
        px, py, w, _ = core_box(x, y, core)
        ink = c["ink"] if head == 0 else c["fg"]
        s.text(px + w / 2, py + 18, f"h{head}", 12, ink, True, anchor="middle")


def closer(s, x, y, deal):
    """Head 0's last chain: its lines under one another, a step of keys handed on."""
    c = s.c
    edge, fill, pale = c["m"]
    low = next(run[0][3] for run in deal["runs"][:7] if run[0][4] - run[0][3] == 3)
    wide, high, gap = 112, 66, 22
    for at in range(2):
        first = deal["keys"] * at // 2
        s.text(
            x + 62 + at * (wide + 34) + wide / 2,
            y,
            f"keys {first} to {first + deal['keys'] // 2 - 1}",
            12,
            c["mute"],
            anchor="middle",
        )
    for i in range(3):
        line = low + i
        _, first, count, _, _ = deal["runs"][line][0]
        top = y + 12 + i * (high + gap)
        s.text(x, top + 28, "rows", 12, c["mute"])
        s.text(x, top + 44, f"{first} to {first + count - 1}", 12, c["fg"], True)
        for at in range(2):
            left = x + 62 + at * (wide + 34)
            s.rect(left, top, wide, high, fill, edge, rx=9, sw=1.5)
            s.text(left + 10, top + 19, f"core {2 * line + at}", 12, c["fg"], True)
            for slot in range(2):  # two places for blocks of keys
                s.rect(
                    left + 10 + slot * 47,
                    top + 30,
                    44,
                    25,
                    pale if slot else edge,
                    edge,
                    rx=5,
                )
                s.text(
                    left + 32 + slot * 47,
                    top + 47,
                    "next" if slot else "keys",
                    12,
                    c["fg"] if slot else c["ink"],
                    anchor="middle",
                )
        # half the rows end at each core of the line
        s.line(x + 62 + wide + 31, top + 24, x + 62 + wide + 3, top + 24, "b")
        s.line(x + 62 + wide + 3, top + 42, x + 62 + wide + 31, top + 42, "b")
    for at in range(2):  # the middle line reads this step, and hands it on
        mid = x + 62 + at * (wide + 34) + wide / 2
        for i, (a, b) in enumerate((((1, 0), (0, high)), ((1, high), (2, 0)))):
            y1, y2 = (y + 12 + n * (high + gap) + d for n, d in (a, b))
            s.line(mid, y1, mid, y2 + (3 if i == 0 else -3), "m")
    reads = y + 12 + high + gap + 20
    s.line(x + 62 + 2 * wide + 34 + 36, reads, x + 62 + 2 * wide + 34 + 4, reads, "y")
    s.line(x + 26, reads + 38, x + 58, reads + 38, "y")
    return y + 12 + 3 * high + 2 * gap


def plain(s, y):
    """1 x 8 x 1024 x 64 on the grid, and a chain of three lines."""
    c, deal = s.c, DEALS["plain"]
    panel_frame(s, y, 404, "every core works out the same deal by itself", FILES, "m")
    top = y + 76
    s.text(BOX_X + 16, y + 50, "8 heads, 32 x 32 tiles each", 12, c["fg"], True)
    grid(s, BOX_X + 16, top - 12, deal)
    x = BOX_X + 424
    s.text(x, y + 50, "three lines of h0, two cores each", 12, c["fg"], True)
    bottom = closer(s, x, top + 4, deal)
    for core in range(8, 14):  # the chain, as the closer look has it
        px, py, w, h = core_box(BOX_X + 16, top - 12, core)
        s.rect(px - 2, py - 2, w + 4, h + 4, "none", c["fg"], rx=5, sw=2)
    px, py, w, h = core_box(BOX_X + 16, top - 12, 11)
    for a, b in ((py, top + 16), (py + h, bottom)):
        s.add(
            f'<path d="M{px + w + 4:.0f},{a:.0f} L{x - 6:.0f},{b:.0f}" fill="none" '
            f'stroke="{c["rule"]}" stroke-width="1.2" stroke-dasharray="4 4"/>'
        )
    foot = [
        f"{deal['lines']} lines of {deal['across']} cores",
        f"a head in {deal['pieces']} pieces",
        f"{deal['words']} words a command, the same for all cores",
    ]
    at = BOX_X + 16
    for i, text in enumerate(foot):
        s.text(at, y + 388, text, 12, c["fg"], i == 2)
        at += width(text, 12, i == 2) + 26
    return 404


def causal(s, y):
    """A causal head: pieces of rows, a light and a heavy one for each line."""
    c, deal = s.c, DEALS["causal"]
    panel_frame(s, y, 322, "causal: a light piece goes with a heavy one", FILES, "m")
    tones = [c["m"], c["w"], c["y"]]
    unit, x0, y0 = 7.4, BOX_X + 78, y + 62
    n = deal["rows"]
    s.text(x0, y0 - 10, "keys, 32 tiles", 12, c["mute"])
    s.text(x0 - 62, y0 + 12, "rows of", 12, c["mute"])
    s.text(x0 - 62, y0 + 28, "queries", 12, c["mute"])
    s.rect(x0, y0, n * unit, n * unit, "none", c["line"], rx=0, dash="3 3")
    work = []
    for line, runs in enumerate(deal["runs"]):
        edge, _, pale = tones[line]
        parts = []
        for nth, (_, first, count, _, _) in enumerate(runs):
            for row in range(first, first + count):
                s.rect(
                    x0,
                    y0 + row * unit,
                    (row + 1) * unit,
                    unit,
                    edge if nth else pale,
                    c["box"],
                    rx=0,
                    sw=0.6,
                )
            parts.append(sum(range(first + 1, first + count + 1)))
        work.append(parts)
    x1, scale = BOX_X + 420, 1.22
    s.text(x1, y0 - 10, "tiles of scores of head 0", 12, c["mute"])
    bar = y0 + 8
    for line, (light, heavy) in enumerate(work):
        edge, _, pale = tones[line]
        s.text(x1, bar + 19, f"core {line}", 12, c["fg"], True)
        s.rect(x1 + 56, bar, light * scale, 28, pale, edge, rx=5)
        s.rect(x1 + 56 + light * scale + 2, bar, heavy * scale, 28, edge, edge, rx=5)
        end = x1 + 56 + (light + heavy) * scale + 10
        s.text(end, bar + 19, str(light + heavy), 12, c["fg"], True)
        bar += 40
    s.text(x1, bar + 22, "one piece a core, without pairs", 12, c["mute"])
    for i, piece in enumerate(sorted(v for parts in work for v in parts)):
        s.rect(
            x1 + 56 + i * 46,
            bar + 108 - piece * 0.4,
            36,
            piece * 0.4,
            c["g"][2],
            c["g"][0],
            rx=3,
        )
        s.text(x1 + 74 + i * 46, bar + 124, str(piece), 12, c["fg"], anchor="middle")
    return 322


KEYS = [
    ("y", "a step of keys, read by one line"),
    ("m", "handed on, core to core"),
    ("b", "sums, to the core that writes the row"),
]


def draw(panel, title, items):
    """A page of one panel and its key."""

    def page(theme):
        s = Svg(theme, title)
        bottom = 2 + panel(s, 2)
        if items:
            bottom = key_row(s, bottom + 14, items) - 8
        return s.finish(bottom + 2)

    return page


if __name__ == "__main__":
    assert BOX_W == 798
    write("deal-plain", draw(plain, "An attention deals its own work", KEYS))
    write("deal-causal", draw(causal, "A causal head in pairs of pieces", []))
