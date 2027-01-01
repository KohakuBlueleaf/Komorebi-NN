"""What the figures share: the gems' colours in both themes, the colour of each family,
letters as outlines, lines of code taken from the repository's files and pictures
as data. Needs fontTools and two fonts, Inter and JetBrains Mono (README.md here)."""

import base64
import os
from functools import cache
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

REPO = Path(__file__).resolve().parents[2]


def mix(gem, ground, part):
    """`part` of the colour `gem` over `ground`."""
    pairs = zip(bytes.fromhex(gem[1:]), bytes.fromhex(ground[1:]), strict=True)
    return "#" + "".join(f"{round(a * part + b * (1 - part)):02x}" for a, b in pairs)


def hues(ground, pale, fill, gems):
    """Each gem's (line, fill, pale) and, under "ink", its words' colour."""
    out = {k: (v, mix(v, ground, fill), mix(v, ground, pale)) for k, (v, _) in gems}
    return out, {v: ink for _, (v, ink) in gems}


# A hue is (line, fill, pale). The seven of the families were moved from the gems' own
# shades until every two differ in OKLab by 15, and for colour-blind readers by 8 (the
# light carnelian and sage by 7): a figure also names what it colours. Each has about
# 3 : 1 against the page. Words in a hue take its ink instead.
LIGHT, LIGHT_INK = hues(
    "#fbfaf8",
    0.10,
    0.38,
    [
        ("a", ("#c8340e", "#9c2a10")),  # carnelian
        ("m", ("#7457d1", "#5a4fcf")),  # iolite
        ("w", ("#0548ab", "#0f52ba")),  # sapphire
        ("b", ("#42a388", "#1b6b5a")),  # aquamarine
        ("r", ("#27733b", "#27673a")),  # sage
        ("y", ("#c7860a", "#7c5300")),  # amber
        ("p", ("#b57cc4", "#7a4585")),  # taaffeite
        ("g", ("#a09a92", "#655e57")),
        ("k", ("#4a4540", "#24211d")),
        ("l", ("#6b7f00", "#566600")),  # peridot
        ("e", ("#d4537a", "#a8325a")),  # rhodonite
    ],
)
DARK, DARK_INK = hues(
    "#211e1b",
    0.16,
    0.42,
    [
        ("a", ("#de4736", "#f7a48d")),
        ("m", ("#795dd8", "#c4bcf7")),
        ("w", ("#639dea", "#b5cdf5")),
        ("b", ("#08866f", "#8fd3c4")),
        ("r", ("#49b471", "#a8d5b5")),
        ("y", ("#ca8f12", "#f0cf8c")),
        ("p", ("#b577a7", "#e8c5e2")),
        ("g", ("#857d75", "#a8a29a")),
        ("k", ("#d6d0c8", "#f3efe9")),
        ("l", ("#a9bd3f", "#d3e08a")),
        ("e", ("#f07f9f", "#f9b6c8")),
    ],
)
THEMES = {
    "light": {
        "bg": "#fbfaf8",
        "fg": "#24211d",
        "mute": "#655e57",
        "box": "#f4f1ec",
        "line": "#cdc5ba",
        "cell": "#e9e4dc",
        "dram": "#ddd6cb",
        "rule": "#a09a92",
        "ink": "#ffffff",
        "words": LIGHT_INK,
        **LIGHT,
        "ys": (LIGHT["y"][0], LIGHT["y"][2], LIGHT["y"][2]),
    },
    "dark": {
        "bg": "#2a2724",
        "fg": "#f3efe9",
        "mute": "#a8a29a",
        "box": "#211e1b",
        "line": "#4a4540",
        "cell": "#35312d",
        "dram": "#4a4540",
        "rule": "#857d75",
        "ink": "#1a1816",
        "words": DARK_INK,
        **DARK,
        "ys": (DARK["y"][0], DARK["y"][2], DARK["y"][2]),
    },
}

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

# A family as one letter of measured.py's STEP and CLOSER.
LETTER = {
    "m": "map",
    "r": "reduce",
    "v": "move",
    "p": "product",
    "a": "attention",
    "n": "normalize",
    "s": "scatter",
}

FILES = {
    (False, False): "Inter-Medium.otf",
    (True, False): "Inter-Bold.otf",
    (False, True): "JetBrainsMono-Regular.ttf",
    (True, True): "JetBrainsMono-Bold.ttf",
}
FONTS = (os.environ.get("FIGURE_FONTS", ""), "/usr/share/fonts", "~/.local/share/fonts")


@cache
def face(bold, mono):
    """A font's characters, glyphs, advances and units an em."""
    for folder in filter(None, ":".join(FONTS).split(":")):
        for path in Path(folder).expanduser().rglob(FILES[bold, mono]):
            font = TTFont(path)
            glyphs = font.getGlyphSet()
            return font.getBestCmap(), glyphs, font["head"].unitsPerEm
    raise SystemExit(f"no {FILES[bold, mono]}: see docs/images/README.md")


def glyphs_of(text, bold, mono):
    """The glyph names of a text; an error for a character the font lacks."""
    names, _, _ = face(bold, mono)
    names = {**names, ord("ᵀ"): names[ord("T")]}  # drawn small and raised below
    missing = [ch for ch in text if ord(ch) not in names]
    if missing:
        raise ValueError(f"{text!r}: the font has no {missing}")
    return [names[ord(ch)] for ch in text]


def width(text, size=12, bold=False, mono=False):
    """Width of a text in pixels, as it is drawn."""
    _, glyphs, em = face(bold, mono)
    return sum(glyphs[name].width for name in glyphs_of(text, bold, mono)) * size / em


def outline(text, bold, mono, defs):
    """A text as uses of its glyphs, in the font's units; new glyphs go into `defs`."""
    _, glyphs, _ = face(bold, mono)
    out, x = [], 0
    for ch, name in zip(text, glyphs_of(text, bold, mono), strict=True):
        key = f"{'m' if mono else 's'}{'b' if bold else 'r'}-{name}"
        if key not in defs:
            pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.0f}")
            glyphs[name].draw(pen)
            defs[key] = pen.getCommands()
        if ch == "ᵀ":
            out.append(
                f'<use href="#{key}" transform="translate({x} 900) scale(.55)"/>'
            )
        elif defs[key]:
            out.append(f'<use href="#{key}" x="{x:.0f}"/>')
        x += glyphs[name].width
    return "".join(out)


def code(path, line):
    """`line` as the file has it, or up to a "…"; an error when it is gone."""
    start = line.removesuffix("…")
    for text in (REPO / path).read_text().splitlines():
        text = text.strip()
        if text.startswith(start) if line != start else text == start:
            return line
    raise SystemExit(
        f"{path} has no line {start!r}: the figure shows code that is gone"
    )


def picture(name):
    """A picture of docs/images as a data URI."""
    kind = "jpeg" if name.endswith("jpg") else "png"
    data = (REPO / "docs" / "images" / name).read_bytes()
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()
