"""docs/images/lies-{light,dark}.svg: two storages and the lines of Python that look at
them, with the commands each makes, counted by docs/measure/lies.py.
python docs/images/lies.py"""

from card import BOX_X, RIGHT, Svg, panel_frame, write
from measured import LIES

LEFT, END = BOX_X + 14, RIGHT - 14
CODE, SEEN = LEFT + 300, END - 112
TILE = 14


def rows(s, y, lines, hue, notes):
    """The lines of Python, what each sees and its commands."""
    c = s.c
    for i, (line, shape, count) in enumerate(lines):
        top = y + 32 * i
        if count == 0:
            s.rect(CODE - 10, top - 1, END - CODE + 10, 28, c[hue][1], rx=7)
        s.text(CODE, top + 18, line, 12, None, count == 0, mono=line != "attention")
        seen = " x ".join(f"{n:,}" for n in shape)
        s.text(SEEN + 34, top + 18, notes.get(i, seen), 12, c["mute"], anchor="end")
        x = END - 24
        s.rect(
            x - 13,
            top + 3,
            26,
            20,
            c[hue][0] if count else c["bg"],
            c[hue][0],
            rx=10,
            sw=1.5,
        )
        ink = c["ink"] if count else c[hue][0]
        s.text(x, top + 17.5, str(count), 12, ink, True, anchor="middle")


def heads(s, y):
    """A projection's output: 32 x 16 tiles, two columns of them a head."""
    c, lines = s.c, LIES["heads"]
    _, _, count, _ = lines[1][1]
    wide = lines[0][1][2] // 32
    pitch = 15.5
    s.text(LEFT, y + 12, "a projection's output: one storage", 12, None, True)
    left, top = LEFT, y + 42
    for head in range(count):
        tone = c["m"][0] if head == 0 else c["m"][2 if head % 2 else 1]
        for col in range(head * wide // count, (head + 1) * wide // count):
            for row in range(8):
                s.rect(
                    left + col * pitch,
                    top + row * pitch,
                    TILE,
                    TILE,
                    tone,
                    c["m"][0],
                    rx=2,
                )
        middle = left + (head + 0.5) * wide / count * pitch
        s.text(middle, top - 7, f"h{head}", 12, None, head == 0, anchor="middle")
    s.text(left, top + 8 * pitch + 15, "8 of its 32 rows of tiles", 12, c["mute"])
    rows(s, y + 20, lines, "m", {})


def image(s, y):
    """An image as a convolution leaves it: a row of the matrix is a pixel."""
    c, lines = s.c, LIES["image"]
    channels, side = lines[0][1][1], lines[0][1][2]
    s.text(LEFT, y + 12, "a convolution's image: one storage", 12, None, True)
    top, cell, lit = y + 44, 14, 2
    s.text(LEFT, top - 9, f"of {side} x {side} pixels", 12, c["mute"])
    for row in range(6):
        for col in range(6):
            full = row == 0 and col == lit
            s.rect(
                LEFT + col * cell,
                top + row * cell,
                cell - 1.5,
                cell - 1.5,
                c["r"][0] if full else c["r"][1],
                c["r"][0],
                rx=2,
            )
    left, high = LEFT + 128, 12
    s.text(left, top - 9, f"{channels} channels", 12, c["mute"])
    for row in range(7):
        full = row == lit
        fill = c["r"][0] if full else c["r"][2 if row % 2 else 1]
        s.rect(left, top + row * high, 120, high - 1.5, fill, c["r"][0], rx=2)
    s.poly(
        [
            (LEFT + (lit + 0.5) * cell, top + cell / 2),
            (LEFT + (lit + 0.5) * cell, top - 4),
            (left - 18, top - 4),
            (left - 18, top + (lit + 0.5) * high),
            (left - 3, top + (lit + 0.5) * high),
        ],
        "r",
    )
    s.text(left, top + 7 * high + 15, "a row is a pixel", 12, None, True)
    rows(s, y + 20, lines, "r", {})


def draw(theme):
    """The page."""
    s = Svg(theme, "A result lies as the next call reads it")
    height = 432
    title = "a result lies as the next call reads it"
    panel_frame(s, 2, height, title, "docs/measure/lies.py", "k")
    s.text(END, 57, "commands", 12, None, True, anchor="end")
    s.text(SEEN + 34, 57, "seen as", 12, s.c["mute"], anchor="end")
    heads(s, 44)
    s.line(LEFT, 272, END, 272, s.c["line"], 1.2, head=False)
    image(s, 284)
    return s.finish(height + 4)


if __name__ == "__main__":
    write("lies", draw)
