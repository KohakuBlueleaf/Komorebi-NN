"""docs/images/cores-go-on-{light,dark}.svg: ten commands of a recorded training step,
given long before they run, and one core that takes them one after another by itself.
python docs/images/goes_on.py"""

import measured
from card import BOX_X, RIGHT, Svg, key_row, panel_frame, write
from draw import FAMILY, LETTER, width

LEFT, END = BOX_X + 14, RIGHT - 14
X = LEFT + 76  # where time begins
FIRST = 62  # the number of CLOSER's first call in the step
CORE = 33  # the core whose lanes are drawn: the one-core call is this one's
SHORT = {
    "_scaled_dot_product_fused_attention_overrideable": "attention",
    "native_layer_norm": "norm",
    "linear": "product",
}


def by_one(s, x, y, right):
    """A command at a time: after each kernel the card asks and is told."""
    c, us = s.c, measured.QUEUE_US
    s.text(x, y, "a command at a time", 12, c["mute"], True)
    lane, top = x + 50, y + 16
    for i, name in enumerate(("X280", "cores")):
        s.text(x, top + 17 + 46 * i, name, 12, c["mute"])
        s.rect(lane, top + 46 * i, right - lane, 26, c["cell"], rx=3)
    wide, gap = 96, 50
    at = lane + 6
    for i in range(3):
        s.rect(at, top + 46, wide, 26, c["g"][2], c["g"][0], rx=3)
        s.text(at + wide / 2, top + 63, "kernel", 12, anchor="middle")
        if i < 2:
            s.line(at + wide + 3, top + 46, at + wide + 12, top + 24, "g")
            s.line(at + wide + gap - 12, top + 20, at + wide + gap - 3, top + 44, "g")
            s.rect(at + wide + 12, top + 8, gap - 24, 10, c["g"][0], rx=2)
        at += wide + gap
    gone = sum(us[k] for k in ("next", "submit", "launch", "end"))
    a, b = lane + 6 + wide, lane + 6 + wide + gap
    for edge in (a, b):
        s.line(edge, top + 74, edge, top + 84, "k", 1.4, head=False)
    s.line(a, top + 80, b, top + 80, "k", 1.4, head=False)
    said = f"{gone:.1f} µs"
    s.text((a + b) / 2, top + 97, said, 12, None, True, anchor="middle")


def asks(s, x, y, right, number):
    """A core asks the first of its row whether all have left a command."""
    c = s.c
    s.text(x, y, f"has every core left {number}?", 12, None, True)
    pitch, tile = (right - x + 7) / 6, 32
    top = y + 48
    for i in range(6):
        fill, edge = c["cell"], "none"
        if i == 0:
            fill, edge = c["w"][0], c["w"][0]
        elif i == 4:
            fill, edge = c["a"][2], c["a"][0]
        s.rect(x + i * pitch, top, tile, tile, fill, edge, rx=4, sw=1.5)
    first, mine = x + tile / 2, x + 4 * pitch + tile / 2
    s.text(first, top + 21, "all", 12, c["ink"], True, anchor="middle")
    s.curve(mine - 4, top - 3, (first + mine) / 2, top - 40, first + 6, top - 3, "w")
    low = top + tile + 3
    s.curve(first + 6, low, (first + mine) / 2, low + 36, mine - 4, low, "a")
    s.chip((first + mine) / 2, low + 17, "yes: go", "a")


def tag(s, x, y, w, call):
    """A command as the card holds it: its number, and a bit for each call before."""
    c = s.c
    number, waits, hue = call["number"], call["waits"], call["hue"]
    s.rect(x, y, w, 42, c["bg"], c[hue][0], rx=6, sw=1.5)
    s.rect(x, y, w, 21, c[hue][0], c[hue][0], rx=6, sw=1.5)
    s.text(x + w / 2, y + 15, str(number), 12, c["ink"], True, anchor="middle")
    for d in range(1, 9):  # the call before it at the right
        at = x + w - 1 - d * 7.4
        fill = c["k"][0] if d in waits else c["cell"]
        s.rect(at, y + 27, 6, 9, fill, c["rule"], rx=1, sw=0.7)


def calls():
    """The ten, with their times from the first's begin, us."""
    out, zero = [], measured.CLOSER[measured.WAITS[0][0] - FIRST][3]
    for number, _, first, cores, waits in measured.WAITS:
        name, letter, _, begun, ended, gave = measured.CLOSER[number - FIRST]
        out.append(
            {
                "number": number,
                "name": SHORT.get(name, "map" if LETTER[letter] == "map" else name),
                "hue": FAMILY[LETTER[letter]],
                "waits": waits,
                "mine": first <= CORE < first + cores,
                "begun": begun - zero,
                "ended": ended - zero,
                "gave": gave - zero,
            }
        )
    return out


def stretch(s, y):
    """The list above, one core under it."""
    c, ten = s.c, calls()
    scale = (END - X) / max(call["ended"] for call in ten)
    ahead = [(call["begun"] - call["gave"]) / 1e3 for call in ten]
    s.text(LEFT, y, "ten commands of a training step", 12, None, True)
    said = f"given {min(ahead):.1f} to {max(ahead):.1f} ms before they run"
    s.text(END, y, said, 12, c["mute"], anchor="end")
    tags, pitch = y + 58, (END - X + 6) / len(ten)
    s.text(LEFT, tags + 15, "X280 1", 12, c["w"][0], True)
    s.text(LEFT, tags + 35, "waits for", 12, c["mute"])
    wide = pitch - 6
    middle = {call["number"]: X + i * pitch + wide / 2 for i, call in enumerate(ten)}
    for i, call in enumerate(ten):
        tag(s, X + i * pitch, tags, wide, call)
        for d in call["waits"]:  # to the command meant
            if call["number"] - d in middle:
                a, b = middle[call["number"]] - 9, middle[call["number"] - d] + 9
                lift = 14 + 8 * min(d, 5)
                s.curve(a, tags - 2, (a + b) / 2, tags - lift, b, tags - 2, "k", 1.1)
    movers, compute = tags + 82, tags + 122
    for top, name in ((movers, "movers"), (compute, "compute")):
        s.text(LEFT, top + 15, name, 12, None, True)
        s.text(LEFT, top + 29, "schematic", 12, c["mute"])
        s.rect(X, top, END - X, 32, c["cell"], rx=0)
    s.text(LEFT, movers - 8, f"core {CORE}", 12, c["mute"])
    for call in ten:
        if not call["mine"]:
            continue
        hue, a = call["hue"], X + call["begun"] * scale
        b = X + call["ended"] * scale
        s.line(middle[call["number"]], tags + 43, max(a, X) + 1, movers - 2, hue, 1.1)
        long = b - a
        if long < 12:  # a few us
            for top in (movers, compute):
                s.rect(a - 1, top, max(long, 3), 32, c[hue][0], rx=0)
            continue
        lead = min(12, long / 5)
        s.rect(a, movers, long - lead - 2, 15, c[hue][2], c[hue][0], rx=2)
        s.rect(a + lead, movers + 17, long - lead - 1, 15, c[hue][1], c[hue][0], rx=2)
        s.rect(a + lead / 2, compute, long - lead - 1, 32, c[hue][0], rx=2)
        if long > 120:
            s.text(a + 8, movers + 12, "reads", 12)
            s.text(a + lead + 8, movers + 29, "writes", 12)
        name = call["name"]
        if width(name, 12, True) < long - lead - 6:
            at = a + long / 2
            s.text(at, compute + 21, name, 12, c["ink"], True, anchor="middle")
        if call["number"] == 79:  # its weight, which only 77 had written
            s.rect(a - 24, movers - 4, 30, 19, c["y"][0], c["y"][0], rx=2, layer=2)
    base = compute + 32
    for us in range(0, 1200, 200):
        at = X + us * scale
        if at < END:
            s.line(at, base, at, base + 5, c["mute"], 1, head=False)
            end = at if us else X
            s.text(end, base + 18, f"{us} µs", 12, c["mute"], anchor="middle")
    return base + 24


def draw(theme):
    """The page."""
    s = Svg(theme, "A core goes on to the next kernel by itself")
    top = 2
    bottom = stretch(s, top + 194)
    title = "a core goes on to the next kernel by itself"
    panel_frame(
        s, top, bottom - top + 6, title, "queue.c, docs/measure/timeline.py", "w"
    )
    by_one(s, LEFT, top + 50, LEFT + 458)
    asks(s, LEFT + 530, top + 50, END, 79)
    shown = ("map", "product", "attention", "normalize")
    items = [("f:" + name, name) for name in shown]
    items += [("full", "the weight, read early"), ("k", "waits for")]
    return s.finish(key_row(s, bottom + 20, items) - 6)


if __name__ == "__main__":
    write("cores-go-on", draw)
