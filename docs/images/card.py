"""The card as Komorebi's own figures draw it, and the panels, code rows and keys around
it. Taken from docs/images/patterns.py and islands.py of
https://github.com/KohakuBlueleaf/Komorebi (the same author and licence); besides, three
hues for what is no kernel family, code found by its text, a page of any width and the
writing of the files. Needs Pillow; Noto Sans, if installed, measures the labels."""

from pathlib import Path
from xml.sax.saxutils import escape

from draw import REPO, code
from PIL import ImageFont

W = 830
BOX_X, BOX_W = 16, 798
LIMIT = BOX_X + BOX_W - 6
RIGHT = BOX_X + BOX_W
ROW = 19  # a line of code

THEMES = {
    "light": {
        "bg": "#ffffff",
        "fg": "#1f2328",
        "mute": "#59636e",
        "box": "#f6f8fa",
        "line": "#d1d9e0",
        "cell": "#eaeef2",
        "dram": "#d5dde6",
        "rule": "#818b98",
        "ink": "#ffffff",
        "a": ("#bc4c00", "#ffc999", "#fff1e5"),
        "b": ("#1b7c83", "#a6e0e3", "#dff5f5"),
        "m": ("#8250df", "#d8c5fb", "#f1e8ff"),
        "w": ("#0969da", "#a5d4ff", "#ddf4ff"),
        "r": ("#1a7f37", "#a6e3b5", "#dafbe1"),
        "p": ("#bf3989", "#f7c0de", "#ffeff7"),
        "y": ("#9a6700", "#ffe27a", "#fff8c5"),
        "ys": ("#9a6700", "#fff8c5", "#fff8c5"),
        "g": ("#818b98", "#eaeef2", "#f6f8fa"),
        "k": ("#32383f", "#afb8c1", "#eaeef2"),
        "l": ("#6b7f00", "#dbe88f", "#f4f8d9"),
        "e": ("#c4173a", "#ffc1cc", "#ffebee"),
    },
    "dark": {
        "bg": "#0d1117",
        "fg": "#e6edf3",
        "mute": "#9198a1",
        "box": "#161b22",
        "line": "#3d444d",
        "cell": "#21262d",
        "dram": "#2d3540",
        "rule": "#6e7681",
        "ink": "#0d1117",
        "a": ("#f0883e", "#6b3a14", "#2d1a0c"),
        "b": ("#39c5cf", "#14555a", "#0b2f33"),
        "m": ("#a371f7", "#4a2f85", "#2a1a4d"),
        "w": ("#4493f8", "#1d4b99", "#0c2d6b"),
        "r": ("#3fb950", "#1b5e2e", "#0f2d1a"),
        "p": ("#db61a2", "#7a2a57", "#3a1229"),
        "y": ("#d29922", "#6b4e0a", "#3a2d0a"),
        "ys": ("#d29922", "#3a2d0a", "#3a2d0a"),
        "g": ("#6e7681", "#21262d", "#161b22"),
        "k": ("#cdd5dd", "#5f6973", "#21262d"),
        "l": ("#b3cc3c", "#525f12", "#272d0b"),
        "e": ("#ff6b81", "#7d1f32", "#3a0f19"),
    },
}

SANS = "-apple-system, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"

MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'DejaVu Sans Mono', monospace"

MONO_WIDTH = 0.602  # of the font size: DejaVu Sans Mono and Menlo

_FONTS = {}

# A kernel family's hue, the same in every figure.
FAMILY = {
    "product": "a",
    "attention": "m",
    "map": "w",
    "normalize": "r",
    "reduce": "b",
    "move": "y",
    "exchange": "p",
    "scatter": "g",
}


def font(bold):
    """Noto Sans, found by name in the system's font folders; None when it is not
    installed."""
    if bold not in _FONTS:
        name = "NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"
        try:
            _FONTS[bold] = ImageFont.truetype(name, 100)
        except OSError:
            _FONTS[bold] = None
    return _FONTS[bold]


def width(text, size=12, bold=False, mono=False):
    """Width of a text in pixels, a few per cent generous for other fonts. The
    positions of the labels after a text follow from it."""
    if mono:
        return MONO_WIDTH * size * len(text)
    face = font(bold)
    if face is None:
        return (0.6 if bold else 0.56) * size * len(text)
    return face.getlength(text) * size / 100 * 1.03


# The tile grid of the P150A in NoC0 coordinates.
DRAM_BANK = {
    0: "D0 D0 D1 D1 D2 D3 D3 D3 D2 D2 D1 D0",
    9: "D4 D4 D5 D5 D6 D7 D7 D7 D6 D6 D5 D4",
}

X280_ROW = {3: "0", 5: "2", 7: "3", 9: "1"}

OTHER = {(2, 0): "PCIe", (11, 0): "PCIe", (8, 0): "ARC", (8, 2): "SEC"}


def core_index(col, row):
    """Komorebi's core index of the Tensix core at (col, row), or None."""
    if 1 <= col <= 6:
        offset = col - 1
    elif 11 <= col <= 16:
        offset = 6 + col - 11
    else:
        return None
    return (row - 2) * 12 + offset if 2 <= row <= 11 else None


def core_at(index):
    """(col, row) of a core index."""
    row, offset = divmod(index, 12)
    return (1 + offset if offset < 6 else 5 + offset), row + 2


def dram_name(col, row):
    """The DRAM bank of a tile in columns 0 and 9."""
    return DRAM_BANK[col].split()[row]


class Svg:
    """A page in three layers: boxes, then tiles and text, then arrows and chips."""

    def __init__(self, theme, title, markers="abmwrpygkle", width=W):
        self.c, self.width = THEMES[theme], width
        self.title = title
        self.markers = markers  # the arrowheads this figure uses
        self.layers = [[], [], []]  # panel boxes, tiles and text, arrows and chips
        self.geom = []  # what the upper layer draws, to keep tile numbers clear of it

    def add(self, text, layer=1):
        """Adds a line of SVG to a layer."""
        self.layers[layer].append(text)

    def finish(self, height):
        """The whole page as text."""
        c = self.c
        defs = "".join(
            f'<marker id="h{name}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{c[name][0]}"/></marker>'
            for name in self.markers
        )
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{height}" '
            f'viewBox="0 0 {self.width} {height}" role="img">\n'
            f"<title>{escape(self.title)}</title>\n<defs>{defs}</defs>\n"
            f'<rect width="{self.width}" height="{height}" fill="{c["bg"]}"/>'
        )
        body = [line for layer in self.layers for line in layer]
        return "\n".join([head, *body, "</svg>"])

    def rect(self, x, y, w, h, fill, stroke="none", rx=4, sw=1, dash=None, layer=1):
        """A rectangle."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>',
            layer,
        )

    def text(self, x, y, s, size=12, fill=None, bold=False, mono=False, anchor="start"):
        """A line of text."""
        family = MONO if mono else SANS
        weight = ' font-weight="600"' if bold else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" '
            f'font-size="{size}"{weight} fill="{fill or self.c["fg"]}" '
            f'text-anchor="{anchor}" xml:space="preserve">{escape(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, colour, sw=2.2, dash=None, head=True, tail=False):
        """A straight arrow, or a line without its head."""
        stroke = self.c[colour][0] if colour in self.c else colour
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += (
            f' marker-end="url(#h{colour})"' if head and colour in self.markers else ""
        )
        extra += f' marker-start="url(#h{colour})"' if tail else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{extra}/>',
            2,
        )
        self.geom.append(
            [(x1 + (x2 - x1) * k / 40, y1 + (y2 - y1) * k / 40) for k in range(41)]
        )

    def curve(self, x1, y1, qx, qy, x2, y2, colour, sw=2.2, dash=None):
        """A bent arrow through one control point."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="M{x1:.1f},{y1:.1f} Q{qx:.1f},{qy:.1f} {x2:.1f},{y2:.1f}" '
            f'fill="none" stroke="{self.c[colour][0]}" stroke-width="{sw}" '
            f'marker-end="url(#h{colour})"{extra}/>',
            2,
        )
        points = []
        for k in range(41):
            t = k / 40
            points.append(
                (
                    (1 - t) ** 2 * x1 + 2 * t * (1 - t) * qx + t * t * x2,
                    (1 - t) ** 2 * y1 + 2 * t * (1 - t) * qy + t * t * y2,
                )
            )
        self.geom.append(points)

    def poly(self, points, colour, sw=2.2, dash=None, tail=False):
        """Straight pieces through the points, an arrowhead at the end (and start)."""
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += f' marker-start="url(#h{colour})"' if tail else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{self.c[colour][0]}" '
            f'stroke-width="{sw}" marker-end="url(#h{colour})"{extra}/>',
            2,
        )
        for (x1, y1), (x2, y2) in zip(points, points[1:], strict=False):
            self.geom.append(
                [(x1 + (x2 - x1) * k / 40, y1 + (y2 - y1) * k / 40) for k in range(41)]
            )

    def chip(self, cx, cy, s, colour):
        """A pill: white text on the colour, over an arrow."""
        w = width(s, 12, True) + 12
        self.rect(cx - w / 2, cy - 9, w, 18, self.c[colour][0], rx=9, layer=2)
        self.add(
            f'<text x="{cx:.1f}" y="{cy + 4:.1f}" font-family="{SANS}" font-size="12" '
            f'font-weight="600" fill="{self.c["ink"]}" text-anchor="middle" '
            f'xml:space="preserve">{escape(s)}</text>',
            2,
        )
        self.geom.append(
            [
                (cx - w / 2 + dx * w / 10, cy + dy)
                for dx in range(11)
                for dy in (-9, 0, 9)
            ]
        )

    def clear_of_marks(self, box, margin=1.5):
        """True when nothing in the upper layer touches box (x, y, w, h)."""
        x, y, w, h = box
        for points in self.geom:
            for px, py in points:
                if (
                    x - margin <= px <= x + w + margin
                    and y - margin <= py <= y + h + margin
                ):
                    return False
        return True


class Frag:
    """A piece of the tile grid: columns and rows of NoC0 coordinates, numbered."""

    def __init__(self, s, x, y, cols, rows, pitch=38, tile=34, heads=True):
        self.s, self.cols, self.pitch, self.tile = s, cols, pitch, tile
        self.x, self.y = x, y
        self.ypos = {}
        cursor = y
        for row in rows:
            if isinstance(row, tuple):  # ("gap", height, label)
                _, height, label = row
                if label:
                    s.text(x, cursor + height / 2 + 4, label, 12, s.c["mute"])
                cursor += height
                continue
            self.ypos[row] = cursor
            cursor += pitch
        self.bottom = cursor - (pitch - tile)
        self.right = x + len(cols) * pitch - (pitch - tile)
        if heads is True:
            for col in cols:
                s.text(self.cx(col), y - 6, str(col), 12, s.c["mute"], anchor="middle")
        if heads:
            for row in self.ypos:
                s.text(x - 8, self.cy(row) + 4, str(row), 12, s.c["mute"], anchor="end")

    def box(self, col, row):
        """A tile's rectangle."""
        return (
            self.x + self.cols.index(col) * self.pitch,
            self.ypos[row],
            self.tile,
            self.tile,
        )

    def cx(self, col):
        """The middle of a column."""
        return self.x + self.cols.index(col) * self.pitch + self.tile / 2

    def cy(self, row):
        """The middle of a row."""
        return self.ypos[row] + self.tile / 2


def edge_point(rect, other, gap=2.0):
    """Where the line from the centre of rect towards the point other leaves it."""
    x, y, w, h = rect
    cx, cy = x + w / 2, y + h / 2
    dx, dy = other[0] - cx, other[1] - cy
    scale = min(
        (w / 2 + gap) / abs(dx) if dx else 1e9, (h / 2 + gap) / abs(dy) if dy else 1e9
    )
    return cx + dx * scale, cy + dy * scale


def centre(rect):
    """The middle of a rectangle."""
    return rect[0] + rect[2] / 2, rect[1] + rect[3] / 2


def arrow(s, a, b, colour, dash=None, sw=2.2):
    """An arrow between two tiles, from edge to edge; returns its two ends."""
    ca, cb = centre(a), centre(b)
    start, end = edge_point(a, cb), edge_point(b, ca)
    s.line(*start, *end, colour, sw, dash=dash)
    return start, end


def check(right, limit, what):
    """Warns where a text runs out of its box."""
    if right > limit:
        print(f"warning: {what!r} ends at {right:.0f}, past {limit:.0f}")


def head_row(s, x, y, limit, colour, tag=None, label=None, gloss=None):
    """A muted tag (file and lines), a bold label in the panel's colour, a gloss."""
    cursor = x
    if tag:
        s.text(cursor, y, tag, 12, s.c["mute"])
        cursor += width(tag) + 12
    if label:
        s.text(cursor, y, label, 12, s.c[colour][0], True)
        cursor += width(label, bold=True) + 8
    if gloss:
        s.text(cursor, y, gloss, 12, s.c["mute"])
        cursor += width(gloss)
    check(cursor, limit, tag or label)


def plan_rows(rows, x, limit):
    """Rows of code as they are drawn. A row is ("head", tag, label, gloss), ("ell",),
    or ("code", text, hot[, label, gloss[, tag]]): a code row with a tag puts the tag
    at its end when it fits, else on a head row above it."""
    out = []
    for row in rows:
        if row[0] != "code":
            out.append(row)
            continue
        _, text, hot, *rest = row
        label, gloss, tag = (rest + [None, None, None])[:3]
        need = x + width(text, mono=True)
        if label:
            need += 14 + width(label, bold=True)
            need += 8 + width(gloss) if gloss else 0
        if tag and need + 24 + width(tag) > limit:
            out.append(("head", tag, label, gloss))
            out.append(("code", text, hot, None, None, None))
        else:
            out.append(("code", text, hot, label, gloss, tag))
    return out


def code_rows(s, x, y, colour, rows, limit=LIMIT, box_right=RIGHT):
    """Draws the rows of plan_rows at (x, y); returns the y after the last."""
    c = s.c
    for row in plan_rows(rows, x, limit):
        if row[0] == "head":
            head_row(s, x, y + 13, limit, colour, *row[1:])
        elif row[0] == "ell":
            s.text(x, y + 14, "...", 12, c["mute"], mono=True)
        else:
            _, text, hot, label, gloss, tag = row
            if hot:
                s.rect(x - 10, y, box_right - (x - 10) - 1, ROW, c[colour][2], rx=0)
                s.rect(x - 10, y, 3, ROW, c[colour][0], rx=0)
            s.text(x, y + 14, text, 12, c["fg"], mono=True)
            cursor = x + width(text, mono=True)
            check(cursor, limit, text)
            if label:
                cursor += 14
                s.text(cursor, y + 14, label, 12, c[colour][0], True)
                cursor += width(label, bold=True) + 8
                if gloss:
                    s.text(cursor, y + 14, gloss, 12, c["mute"])
                    cursor += width(gloss)
            if tag:
                s.text(limit - 4, y + 14, tag, 12, c["mute"], anchor="end")
        y += ROW
    return y


def panel_frame(s, y, height, title, examples, colour):
    """A panel's box, its title and, at its right, where its lines are from."""
    c = s.c
    s.rect(BOX_X, y, BOX_W, height, c["box"], c["line"], layer=0)
    s.text(BOX_X + 14, y + 22, title, 14, c[colour][0], True)
    s.text(BOX_X + BOX_W - 14, y + 22, examples, 12, c["mute"], anchor="end")


def stack(s, panels, top=10, gap=10):
    """Draws the panels under one another; returns the y after them."""
    y = top
    for panel in panels:
        s.geom = []
        y += panel(s, y) + gap
    return y


def card_tiles(s, frag, hot=None, strong=(), soft=(), compact=False):
    """Every tile of the card in frag: DRAM banks, Tensix cores with their index (hot:
    {(col, row): colour}; strong: cores drawn in the full colour), the X280 tiles,
    Ethernet, PCIe, ARC and the security tile, and dashed tiles for the rest. A label
    is left out where an arrow or a chip lies over it."""
    c = s.c
    hot = hot or {}
    for row in frag.ypos:
        for col in frag.cols:
            px, py, w, h = frag.box(col, row)
            cx, cy = px + w / 2, py + h / 2

            def label(text, ink, bold=False, cx=cx, cy=cy):
                half = width(text, 12, bold) / 2
                if compact and (
                    text.isdigit() or text in ("Eth", "PCIe", "ARC", "SEC")
                ):
                    return
                if s.clear_of_marks((cx - half, cy - 7, 2 * half, 13)):
                    s.text(cx, cy + 4, text, 12, ink, bold, anchor="middle")

            name = OTHER.get((col, row))
            if name is None and row == 1 and col not in (0, 8, 9):
                name = "Eth"
            index = core_index(col, row)
            if col in DRAM_BANK:
                s.rect(px, py, w, h, c["dram"], rx=3)
                label(dram_name(col, row), c["mute"])
            elif name:
                s.rect(px, py, w, h, c["bg"], c["line"], rx=3)
                label(name, c["mute"])
            elif col == 8 and row in X280_ROW:
                edge = c[hot.get((col, row), "w")][0]
                s.rect(px, py, w, h, c[hot.get((col, row), "w")][2], edge, rx=3, sw=1.5)
                if compact or w < 34:
                    s.text(
                        cx, cy + 4, "X" + X280_ROW[row], 12, edge, True, anchor="middle"
                    )
                else:
                    s.text(cx, cy - 2, "X280", 12, edge, True, anchor="middle")
                    s.text(cx, cy + 12, X280_ROW[row], 12, edge, True, anchor="middle")
            elif index is not None and (col, row) in soft:
                edge, _, pale = c[hot[(col, row)]]
                s.rect(px, py, w, h, pale, edge, rx=3)
                label(str(index), c["fg"])
            elif index is not None and (col, row) in strong:
                edge = c[hot[(col, row)]][0]
                s.rect(px, py, w, h, edge, edge, rx=3)
                label(str(index), c["ink"], True)
            elif index is not None and (col, row) in hot:
                edge, fill, _ = c[hot[(col, row)]]
                s.rect(px, py, w, h, fill, edge, rx=3)
                label(str(index), c["fg"])
            elif index is not None:
                s.rect(px, py, w, h, c["cell"], rx=3)
                label(str(index), c["mute"])
            else:
                s.rect(px, py, w, h, "none", c["line"], rx=3, dash="3 3")


def link_core(s, x, y, h=16):
    """A link core, drawn as a box with an L; returns its box."""
    c = s.c
    s.rect(x, y, 14, h, c["bg"], c["fg"], rx=3, sw=1.4)
    s.text(x + 7, y + h / 2 + 4, "L", 12, c["fg"], True, anchor="middle")
    return (x, y, 14, h)


def key_row(s, y, items, note=()):
    """A key that wraps: (kind, text) pairs, then lines of note; returns its end."""
    c = s.c
    x = BOX_X + 4
    for kind, text in items:
        need = 30 + width(text) + 22
        if x + need - 22 > RIGHT - 4:
            x, y = BOX_X + 4, y + 24
        fills = {
            "tile": (c["cell"], "none", None, 1),
            "dram": (c["dram"], "none", None, 1),
            "x280": (c["w"][2], c["w"][0], None, 1.5),
            "x280d": (c["a"][2], c["a"][0], None, 1.5),
            "group": (c["a"][1], c["a"][0], None, 1),
            "strong": (c["a"][0], c["a"][0], None, 1),
            "other": (c["bg"], c["line"], None, 1),
            "off": ("none", c["line"], "3 3", 1),
            "panel": ("none", c["a"][0], "5 3", 1.6),
            "region": (c["dram"], c["w"][0], "4 3", 1.6),
            "wait": (c["bg"], c["rule"], None, 1),
            "part": (c["y"][1], c["y"][0], None, 1),
            "loading": (c["y"][2], c["y"][0], "4 3", 1.5),
            "pale": (c["y"][2], c["y"][0], None, 1),
            "full": (c["y"][0], c["y"][0], None, 1),
            "decide": (c["w"][1], c["w"][0], None, 1),
        }
        if kind in fills:
            fill, stroke, dash, sw = fills[kind]
            s.rect(x, y, 22, 16, fill, stroke, rx=3, sw=sw, dash=dash)
        elif kind == "lands":
            s.add(
                f'<line x1="{x:.1f}" y1="{y + 8:.1f}" x2="{x + 22:.1f}" '
                f'y2="{y + 8:.1f}" stroke="{c["rule"]}" stroke-width="1.2" '
                f'stroke-dasharray="3 3"/>'
            )
        else:  # an arrow in the colour kind names, "ring" with two heads
            colour = "w" if kind == "ring" else kind
            s.line(x, y + 8, x + 22, y + 8, colour, tail=kind == "ring")
        s.text(x + 30, y + 13, text, 12)
        x += need
    for i, line in enumerate(note):
        s.text(BOX_X + 4, y + 38 + 18 * i, line, 12, c["mute"])
    return y + 38 + 18 * len(note) - 8


def lines(path, *rows):
    """Code rows: each (text, hot[, label, gloss]) a line of the file `path`, checked to
    be there (a text may end early in "…"), or None for lines left out."""
    out = []
    for row in rows:
        if row is None:
            out.append(("ell",))
            continue
        text, *rest = row
        code(path, text.strip())
        out.append(("code", text, *rest))
    return out


def write(name, draw, folder=REPO / "docs" / "images"):
    """docs/images/<name>-{light,dark}.svg from draw(theme), the page's text."""
    for theme in THEMES:
        (Path(folder) / f"{name}-{theme}.svg").write_text(draw(theme) + "\n")
