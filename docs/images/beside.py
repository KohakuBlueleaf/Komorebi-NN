"""docs/images/beside-{light,dark}.svg: one script on two devices from the start of the
program: waiting, working, then a new shape. python docs/images/beside.py"""

import measured
from draw import Svg, write

W, H = 880, 372
SMALL = 13.5
LEFT, RIGHT = 136, W - 24


def band(s, y, high, spans, scale, hue):
    """The spans one after the other, waiting pale and working full; where they end."""
    x = LEFT
    for kind, seconds in spans:
        if seconds is None:
            break
        w, (edge, _, pale) = seconds * scale, s.c["grey" if kind == "wait" else hue]
        s.rect(x, y, max(w - 1, 1), high, pale if kind == "wait" else edge, edge, rx=2)
        x += w
    return x


def axis(s, y, scale, until, step):
    """Seconds since the program began."""
    s.add(f'<path d="M{LEFT},{y} H{RIGHT}" stroke="{s.c["line"]}"/>')
    for at in range(0, until + 1, step):
        x = LEFT + at * scale
        s.add(f'<path d="M{x:.1f},{y} v5" stroke="{s.c["mute"]}"/>')
        s.text(x, y + 21, f"{at} s", SMALL, s.c["mute"], anchor="middle")


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, W, H, "One script on two devices, from the start of the program")
    c = s.c
    s.text(16, 32, "the same script, from its start", 17, bold=True)
    said = "ten SDXL pictures decoded at 1024 px, then ten at 512 px"
    s.text(286, 32, said, SMALL, c["mute"])
    if measured.DRAFT:
        s.text(W - 16, 32, "draft", SMALL, c["pink"][0], True, anchor="end")
    (other, theirs), (name, ours) = measured.SCRIPT
    scale, near = (RIGHT - LEFT) / 180, (RIGHT - LEFT) / 12
    # the whole
    s.text(16, 87, other, 14.5, bold=True)
    band(s, 66, 32, theirs, scale, "grey")
    x = LEFT
    words = ("waiting for the first call", "1024 px", "a new shape", "512 px")
    for word, (kind, seconds) in zip(words, theirs, strict=True):
        w = seconds * scale
        ink = c["mute"] if kind == "work" else c["fg"]
        s.text(x + w / 2, 58, word, SMALL, ink, kind == "work", anchor="middle")
        x += w
    s.text(16, 137, name, 14.5, bold=True)
    end = band(s, 116, 32, ours, scale, "orange")
    s.text(end + 12, 137, "all ten at 1024 px are done; seen closer below", SMALL)
    axis(s, 160, scale, 180, 30)
    # the first seconds
    s.shape(
        [(LEFT, 184), (LEFT + 12 * scale, 184), (RIGHT, 222), (LEFT, 222)],
        c["orange"][2],
    )
    s.text(16, 271, name, 14.5, bold=True)
    s.text(16, 290, "first 12 s", SMALL, c["mute"])
    band(s, 250, 40, ours, near, "orange")
    wait, work = ours[0][1] * near, ours[1][1] * near
    s.text(LEFT + wait / 2, 275, "opening the card, first call", SMALL, anchor="middle")
    middle = LEFT + wait + work / 2
    s.text(middle, 243, "ten at 1024 px", SMALL, c["orange"][0], True, anchor="middle")
    if ours[2][1] is None:
        x = LEFT + wait + work
        s.rect(x + 2, 250, RIGHT - x - 2, 40, "none", c["grey"][0], dash="4 3")
        s.text((x + RIGHT) / 2, 275, "512 px: open", SMALL, c["mute"], anchor="middle")
    axis(s, 302, near, 12, 2)
    s.text(LEFT, 352, "waiting is pale, working is full", SMALL, c["mute"])
    return s


if __name__ == "__main__":
    write("beside", draw)
