"""docs/images/compiled-{light,dark}.svg: the commands of one block of a transformer in
eager and under torch.compile, and which went into which.
python docs/images/graphs.py"""

import measured
from card import BOX_X, RIGHT, Svg, key_row, panel_frame, write
from draw import FAMILY

LEFT, END = BOX_X + 14, RIGHT - 14
X = LEFT + 62
EAGER, LIST = measured.BLOCK["eager"], measured.BLOCK["compiled"]
SCALE = (END - X - 2) / max(row[3] for row in EAGER)
RULES = {  # of a command of the list that several went into, by its family
    "normalize": ("scale and shift", "behind the norm"),
    "map": ("maps", "joined"),
}


def box(s, y, row):
    """A command, as wide as it takes."""
    family, _, ran, ended = row[:4]
    x, w = X + ran * SCALE, max((ended - ran) * SCALE - 1, 1.6)
    s.rect(x, y, w, 36, s.c[FAMILY[family]][0], rx=2 if w > 6 else 0)
    return x, w


def rail(s, y):
    """DRAM, along the whole time."""
    s.rect(X, y, END - X, 20, s.c["dram"], rx=3)
    s.text(LEFT, y + 14, "DRAM", 12, s.c["mute"])


def trips(s, x, w, boxes, bank):
    """A command's reads and its writes: from `bank` to `boxes`, and back."""
    if w < 14:
        s.line(x + w / 2, bank, x + w / 2, boxes, "y", 1, head=False)
        return
    s.line(x + 5, bank, x + 5, boxes, "y", 1.4)
    s.line(x + w - 5, boxes, x + w - 5, bank, "y", 1.4)


def band(s, a, b, hue, strong):
    """From the line (x1, x2, y) down to another, bent in the middle."""
    (l1, r1, y1), (l2, r2, y2) = a, b
    m = (y1 + y2) / 2
    s.add(
        f'<path d="M{l1:.1f},{y1} C{l1:.1f},{m} {l2:.1f},{m} {l2:.1f},{y2} '
        f"H{r2:.1f} C{r2:.1f},{m} {r1:.1f},{m} {r1:.1f},{y1} z"
        f'" fill="{s.c[hue][0]}" fill-opacity="{0.34 if strong else 0.13}"/>',
        1,
    )


def draw(theme):
    """The page."""
    s = Svg(theme, "A block of a transformer: fewer commands when it is compiled")
    c, python = s.c, measured.HOST_US
    top, low = 92, 290
    title = f"a block of a transformer: {len(EAGER)} commands, then {len(LIST)}"
    panel_frame(s, 2, 402, title, "examples/diffusion.py, 128 images", "r")
    rail(s, top - 40)
    rail(s, low + 56)
    above, under = [], []
    for row in EAGER:
        above.append(box(s, top, row))
        trips(s, *above[-1], top - 1, top - 19)
    for row in LIST:
        under.append(box(s, low, row))
        trips(s, *under[-1], low + 37, low + 55)
    s.text(LEFT, top + 23, "eager", 12, None, True)
    s.text(LEFT, low + 23, "compiled", 12, None, True)
    for into, (family, *_) in enumerate(LIST):
        mine = [k for k, row in enumerate(EAGER) if row[4] == into]
        x, w = under[into]
        for k in mine:
            a = (above[k][0], sum(above[k]), top + 37)
            band(s, a, (x, x + w, low - 1), FAMILY[family], len(mine) > 1)
        wide = sum(above[mine[-1]]) - above[mine[0]][0] if mine else 0
        if len(mine) > 1 and wide > 40:
            at = (above[mine[0]][0] + sum(above[mine[-1]])) / 2
            at += (x + w / 2 - at) * 0.2
            for i, words in enumerate(RULES[family]):
                s.text(at, top + 66 + 16 * i, words, 12, None, True, anchor="middle")
    last = X + LIST[-1][3] * SCALE + 14
    rows = (
        ("the card", EAGER[-1][3] / 1e3, LIST[-1][3] / 1e3),
        ("Python", python["eager"] / 1e3, python["compiled"] / 1e3),
    )
    for i, head in enumerate(("ms", "eager", "compiled")):
        anchor = {"anchor": "end"} if i else {}
        s.text(last + (0, 130, 210)[i], low + 2, head, 12, c["mute"], **anchor)
    for k, (name, one, two) in enumerate(rows):
        y = low + 21 + 18 * k
        form = "{:.1f}" if k == 0 else "{:.2f}"
        s.text(last, y, name, 12)
        s.text(last + 130, y, form.format(one), 12, anchor="end")
        s.text(last + 210, y, form.format(two), 12, None, True, anchor="end")
    for ms in range(4):
        at = X + ms * 1e3 * SCALE
        s.line(at, low + 77, at, low + 82, c["mute"], 1, head=False)
        s.text(at, low + 96, f"{ms} ms", 12, c["mute"], anchor="middle")
    shown = ("map", "product", "attention", "normalize", "move")
    items = [("f:" + name, name) for name in shown] + [("y", "read, written")]
    return s.finish(key_row(s, 418, items) - 6)


if __name__ == "__main__":
    write("compiled", draw)
