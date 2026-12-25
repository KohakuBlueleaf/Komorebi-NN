"""What the figures share: the two themes' colours, the colour of each kernel family,
the SVG page with its shapes, lines of code taken from the repository's files, and the
writing of a figure's two files. Standard library only."""

import base64
from pathlib import Path
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parents[2]

# A hue is (line, fill, pale); "on" is the ink on a hue's line colour. No kernel family
# has ink, lime or red: they are for what a figure tells apart besides.
THEMES = {
    "light": {
        "bg": "#ffffff",
        "fg": "#1f2328",
        "mute": "#59636e",
        "box": "#f6f8fa",
        "line": "#d1d9e0",
        "cell": "#e4e9ee",
        "on": "#ffffff",
        "orange": ("#bc4c00", "#ffc999", "#fff1e5"),
        "teal": ("#1b7c83", "#a6e0e3", "#dff5f5"),
        "purple": ("#8250df", "#d8c5fb", "#f1e8ff"),
        "blue": ("#0969da", "#a5d4ff", "#ddf4ff"),
        "green": ("#1a7f37", "#a6e3b5", "#dafbe1"),
        "pink": ("#bf3989", "#f7c0de", "#ffeff7"),
        "gold": ("#9a6700", "#ffe27a", "#fff8c5"),
        "grey": ("#818b98", "#d5dde6", "#eef1f4"),
        "ink": ("#32383f", "#afb8c1", "#eaeef2"),
        "lime": ("#6b7f00", "#dbe88f", "#f4f8d9"),
        "red": ("#c4173a", "#ffc1cc", "#ffebee"),
    },
    "dark": {
        "bg": "#0d1117",
        "fg": "#e6edf3",
        "mute": "#9198a1",
        "box": "#161b22",
        "line": "#3d444d",
        "cell": "#262c34",
        "on": "#0d1117",
        "orange": ("#f0883e", "#7a4319", "#2d1a0c"),
        "teal": ("#39c5cf", "#14555a", "#0b2f33"),
        "purple": ("#a371f7", "#4a2f85", "#2a1a4d"),
        "blue": ("#4493f8", "#1d4b99", "#0c2d6b"),
        "green": ("#3fb950", "#1b5e2e", "#0f2d1a"),
        "pink": ("#db61a2", "#7a2a57", "#3a1229"),
        "gold": ("#d29922", "#6b4e0a", "#3a2d0a"),
        "grey": ("#8b949e", "#3a424c", "#1c2128"),
        "ink": ("#cdd5dd", "#5f6973", "#21262d"),
        "lime": ("#b3cc3c", "#525f12", "#272d0b"),
        "red": ("#ff6b81", "#7d1f32", "#3a0f19"),
    },
}

# A kernel family's colour, the same in every figure.
FAMILY = {
    "product": "orange",
    "attention": "purple",
    "map": "blue",
    "normalize": "green",
    "reduce": "teal",
    "move": "gold",
    "exchange": "pink",
    "scatter": "grey",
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

SANS = "-apple-system, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'DejaVu Sans Mono', monospace"
SHOWN = 830  # pixels a figure is wide on GitHub
LEAST = 12  # pixels of its smallest text there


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


class Svg:
    """A figure `width` units wide; `c` are its theme's colours."""

    def __init__(self, theme, width, height, title):
        self.c, self.width, self.height = THEMES[theme], width, height
        hues = [name for name, hue in self.c.items() if isinstance(hue, tuple)]
        heads = "".join(
            f'<marker id="h-{name}" viewBox="0 0 10 10" refX="8" refY="5" '
            f'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{self.c[name][0]}"/></marker>'
            for name in hues
        )
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img">',
            f"<title>{escape(title)}</title><defs>{heads}</defs>",
            f'<rect width="{width}" height="{height}" fill="{self.c["bg"]}"/>',
        ]

    def add(self, text):
        """Adds a line of SVG."""
        self.out.append(text)

    def rect(self, x, y, w, h, fill="none", stroke="none", rx=4, sw=1, dash=None):
        """A rectangle."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'
        )

    def text(self, x, y, s, size, fill=None, bold=False, mono=False, anchor="start"):
        """A line of text; an error when it is too small to read on GitHub."""
        if size * SHOWN / self.width < LEAST - 0.05:
            raise ValueError(f"{s!r}: size {size} is under {LEAST} px at {SHOWN}")
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO if mono else SANS}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}" '
            f'fill="{fill or self.c["fg"]}" text-anchor="{anchor}" '
            f'xml:space="preserve">{escape(s)}</text>'
        )

    def path(self, points, hue, sw=2, head=True, dash=None):
        """Straight pieces through the points, with an arrowhead at the end."""
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += f' marker-end="url(#h-{hue})"' if head else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{self.c[hue][0]}" stroke-width="{sw}" '
            f'stroke-linejoin="round"{extra}/>'
        )

    def shape(self, points, fill, stroke="none", sw=1):
        """A filled polygon."""
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.add(
            f'<polygon points="{d}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round"/>'
        )

    def image(self, x, y, w, h, uri):
        """A picture."""
        self.add(
            f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'preserveAspectRatio="none" href="{uri}"/>'
        )


def picture(name):
    """A picture of docs/images as a data URI."""
    kind = "jpeg" if name.endswith("jpg") else "png"
    data = (REPO / "docs" / "images" / name).read_bytes()
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def write(name, draw):
    """docs/images/<name>-{light,dark}.svg from draw(theme), an Svg."""
    for theme in THEMES:
        page = "\n".join([*draw(theme).out, "</svg>"]) + "\n"
        (REPO / "docs" / "images" / f"{name}-{theme}.svg").write_text(page)
