"""The card as Komorebi's own figures draw it, and the panels, code rows and keys around
it. The grid is taken from docs/images/patterns.py and islands.py of
https://github.com/KohakuBlueleaf/Komorebi (the same author and licence); colours and
letters are draw.py's."""

import math
from pathlib import Path
from xml.sax.saxutils import escape

from draw import FAMILY, REPO, THEMES, code, face, outline, width

W = 802
BOX_X, BOX_W = 2, 798
LIMIT = BOX_X + BOX_W - 6
RIGHT = BOX_X + BOX_W
ROW = 19  # a line of code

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


HEAD = 9  # an arrowhead's side


def bent(points, most=8):
    """A path through the points with its corners rounded."""
    out = [f"M{points[0][0]:.1f},{points[0][1]:.1f}"]
    for a, b, c in zip(points, points[1:], points[2:], strict=False):
        ends = []
        for other in (a, c):
            long = math.dist(b, other)
            part = min(most, long / 2) / long if long else 0
            ends.append([p + (q - p) * part for p, q in zip(b, other, strict=True)])
        (x1, y1), (x2, y2) = ends
        out.append(f"L{x1:.1f},{y1:.1f} Q{b[0]:.1f},{b[1]:.1f} {x2:.1f},{y2:.1f}")
    out.append(f"L{points[-1][0]:.1f},{points[-1][1]:.1f}")
    return " ".join(out)


class Svg:
    """A page in three layers: boxes, then tiles and text, then arrows and chips."""

    def __init__(self, theme, title, markers="abmwrpygkle", width=W):
        self.c, self.width = THEMES[theme], width
        self.title = title
        self.markers = markers  # the arrowheads this figure uses
        self.layers = [[], [], []]  # panel boxes, tiles and text, arrows and chips
        self.glyphs = {}  # the outlines of the letters used
        self.geom = []  # what the upper layer draws, to keep tile numbers clear of it

    def add(self, text, layer=1):
        """Adds a line of SVG to a layer."""
        self.layers[layer].append(text)

    def finish(self, height):
        """The whole page as text."""
        c = self.c
        heads = "".join(
            f'<marker id="h{name}" viewBox="0 0 10 10" refX="8" refY="5" '
            f'markerWidth="{HEAD}" markerHeight="{HEAD}" '
            f'markerUnits="userSpaceOnUse" orient="auto-start-reverse">'
            f'<path d="M1,1 L9,5 L1,9 z" fill="{c[name][0]}" stroke="{c[name][0]}" '
            f'stroke-width="1.5" stroke-linejoin="round"/></marker>'
            for name in self.markers
        )
        glyphs = "".join(
            f'<path id="{k}" d="{d}"/>' for k, d in self.glyphs.items() if d
        )
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{height:.0f}" '
            f'viewBox="0 0 {self.width} {height:.0f}" role="img">\n'
            f"<title>{escape(self.title)}</title>\n<defs>{heads}{glyphs}</defs>"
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
        self.write(x, y, s, size, fill, bold, mono, anchor, 1)

    def write(self, x, y, s, size, fill, bold, mono, anchor, layer):
        """A line of text as outlines, in a layer; a hue's line colour means its ink."""
        fill = self.c["words"].get(fill, fill or self.c["fg"])
        x -= {"start": 0, "middle": 0.5, "end": 1}[anchor] * width(s, size, bold, mono)
        scale = size / face(bold, mono)[2]
        self.add(
            f'<g transform="translate({x:.1f} {y:.1f}) '
            f'scale({scale:.5f} {-scale:.5f})" fill="{fill}">'
            f"{outline(s, bold, mono, self.glyphs)}</g>",
            layer,
        )

    def dot(self, x, y, colour):
        """Where a line begins."""
        fill = self.c[colour][0] if colour in self.c else colour
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{fill}"/>', 2)

    def line(self, x1, y1, x2, y2, colour, sw=1.75, dash=None, head=True, tail=False):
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
        if head and not tail and abs(x2 - x1) + abs(y2 - y1) > 30:
            self.dot(x1, y1, colour)
        self.geom.append(
            [(x1 + (x2 - x1) * k / 40, y1 + (y2 - y1) * k / 40) for k in range(41)]
        )

    def curve(self, x1, y1, qx, qy, x2, y2, colour, sw=1.75, dash=None):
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

    def poly(self, points, colour, sw=1.75, dash=None, tail=False):
        """Straight pieces through the points, an arrowhead at the end (and start)."""
        d = bent(points)
        if not tail:
            self.dot(*points[0], colour)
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
        self.write(cx, cy + 4, s, 12, self.c["ink"], True, False, "middle", 2)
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


def arrow(s, a, b, colour, dash=None, sw=1.75):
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


def panel_frame(s, y, height, title, examples, colour, wide=BOX_W):
    """A panel's box, its title and, at its right, where its lines are from."""
    c = s.c
    s.rect(BOX_X, y, wide, height, c["box"], c[colour][0], rx=16, sw=1.75, layer=0)
    s.text(BOX_X + 14, y + 23, title, 15, c[colour][0], True)
    s.text(BOX_X + wide - 14, y + 22, examples, 12, c["mute"], anchor="end")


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

            def label(text, ink, bold=False, cx=cx, cy=cy, w=w):
                half = width(text, 12, bold) / 2
                if compact and (
                    text.isdigit() or text in ("Eth", "PCIe", "ARC", "SEC")
                ):
                    return
                if 2 * half > w or (compact and w < 18):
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
        if kind.startswith("f:"):  # a kernel family
            s.rect(x, y, 22, 16, c[FAMILY[kind[2:]]][0], rx=5)
        elif kind in fills:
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


def write_panels(figures):
    """Each panel as a figure of its own: {name: (panel, title, key's items)}."""
    for name, (panel, title, items) in figures.items():

        def draw(theme, panel=panel, title=title, items=items):
            s = Svg(theme, title)
            bottom = 2 + panel(s, 2)
            if items:
                bottom = key_row(s, bottom + 14, items) - 8
            return s.finish(bottom + 2)

        write(name, draw)


def write(name, draw, folder=REPO / "docs" / "images"):
    """docs/images/<name>-{light,dark}.svg from draw(theme), the page's text."""
    for theme in THEMES:
        (Path(folder) / f"{name}-{theme}.svg").write_text(draw(theme) + "\n")
