"""docs/images/ahead-{light,dark}.svg: when Python gives the calls of one training
step and when the card runs them: the whole step, then 31 calls. python docs/images/ahead.py
"""

import measured
from draw import FAMILY, LETTER, Svg, write

W, H = 880, 528
SMALL = 13.5
LEFT, RIGHT = 84, W - 20


def lane(s, y, high, name):
    """A line's name and its ground."""
    s.text(16, y + high / 2 + 5, name, 14.5, bold=True)
    s.rect(LEFT, y, RIGHT - LEFT, high, s.c["cell"], rx=0)


def axis(s, y, scale, ticks, unit):
    """Time from the left edge."""
    for at in ticks:
        x = LEFT + at * scale
        s.add(f'<path d="M{x:.1f},{y} v5" stroke="{s.c["mute"]}"/>')
        s.text(x, y + 20, f"{at} {unit}", SMALL, s.c["mute"], anchor="middle")


def whole(s, y):
    """The step: Python's stages above, the card's below, joined."""
    c, scale = s.c, (RIGHT - LEFT) / measured.STEP_MS
    s.text(16, y, "one training step", 17, bold=True)
    said = f"{measured.STEP_CALLS:,} calls, {measured.STEP_MS:.0f} ms"
    s.text(RIGHT, y, said, 14.5, c["mute"], anchor="end")
    top, high, below = y + 40, 28, y + 128
    lane(s, top, high, "Python")
    lane(s, below, 44, "card")
    one = (RIGHT - LEFT) / len(measured.STEP)
    for i, letter in enumerate(measured.STEP):
        if letter != ".":
            hue = c[FAMILY[LETTER[letter]]][0]
            s.rect(LEFT + i * one, below, one + 0.4, 44, hue, rx=0)
    for i, (name, given, gone, _, ran) in enumerate(measured.STAGES):
        x, end = LEFT + given * scale, LEFT + gone * scale
        s.rect(x, top, end - x - 1, high, c["ink"][0 if i % 2 == 0 else 1], rx=0)
        to = LEFT + ran * scale
        s.path([(end, top + high), (to, below)], "ink", 1.5, head=False)
        s.add(
            f'<path d="M{to:.1f},{below} v52" stroke="{c["fg"]}" stroke-width="1.5"/>'
        )
        if name == "update":
            continue
        middle = x if name == "forward" else (x + end) / 2
        anchor = "start" if name == "forward" else "middle"
        s.text(middle, top - 8, name, SMALL, bold=True, anchor=anchor)
        s.text(
            (LEFT + measured.STAGES[i][3] * scale + to) / 2,
            below + 64,
            name,
            SMALL,
            bold=True,
            anchor="middle",
        )
    s.text(RIGHT, top - 8, "update", SMALL, bold=True, anchor="end")
    x = LEFT + (measured.STAGES[1][1] + 26) * scale
    said = f"the list is full: Python stays {measured.LIST_CALLS} calls ahead"
    s.text(x, top + high + 30, said, 14.5)
    axis(s, below + 74, scale, range(0, int(measured.STEP_MS) + 1, 20), "ms")


def closer(s, y):
    """Each call's way from Python's line to its kernel."""
    c, calls = s.c, measured.CLOSER
    long = max(end for *_, end in calls)
    scale = (RIGHT - LEFT) / long
    s.text(16, y, f"{len(calls)} calls of the forward pass, closer", 17, bold=True)
    gave = calls[-1][2] / 1e3
    s.text(
        RIGHT, y, "a line joins a call to its kernel", SMALL, c["mute"], anchor="end"
    )
    top, below, high = y + 34, y + 120, 24
    lane(s, top, 20, "Python")
    lane(s, below, 2 * high + 2, "card")
    free = [0.0, 0.0]
    for _, letter, given, begun, ended in calls:
        row = 0 if begun >= free[0] - 1 else 1
        free[row] = max(free[row], ended)
        hue = FAMILY[LETTER[letter]]
        x, b, e = (LEFT + t * scale for t in (given, begun, ended))
        s.add(
            f'<path d="M{x:.1f},{top + 20} L{b:.1f},{below}" '
            f'stroke="{c[hue][0]}" stroke-width="1" opacity="0.75"/>'
        )
        s.rect(x - 0.7, top, 1.4, 20, c["ink"][0], rx=0)
        ry = below + row * (high + 2)
        s.rect(b, ry, max(e - b - 0.6, 1), high, c[hue][0], rx=0)
    x = LEFT + gave * 1e3 * scale
    s.text(x + 14, top + 15, f"given in {gave:.1f} ms", 14.5, bold=True)
    for at in range(0, long // 1000 + 1):
        tx, ty = LEFT + at * 1e3 * scale, below + 2 * high + 6
        s.add(f'<path d="M{tx:.1f},{ty} v5" stroke="{c["mute"]}"/>')
        s.text(tx, ty + 20, f"{at} ms", SMALL, c["mute"], anchor="middle")


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, W, H, "Python gives the calls of a step ahead of the card")
    whole(s, 34)
    s.add(f'<path d="M16,286 H{W - 16}" stroke="{s.c["line"]}"/>')
    closer(s, 320)
    return s


if __name__ == "__main__":
    write("ahead", draw)
