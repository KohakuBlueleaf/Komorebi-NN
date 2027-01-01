"""The mark: an aquamarine in an emerald cut, each facet shaded by where it faces."""

import math
from pathlib import Path

SHADES = ("#1b4d42", "#25695b", "#35806f", "#4c9989", "#73b5a7", "#a3d3c8", "#d3eee8")
LIGHT = math.radians(235)  # where the light comes from, up and to the left


def ring(wide, high, cut):
    """A rectangle about the middle with its corners cut, clockwise."""
    w, h = wide / 2, high / 2
    points = [(-w + cut, -h), (w - cut, -h), (w, -h + cut), (w, h - cut)]
    points += [(w - cut, h), (-w + cut, h), (-w, h - cut), (-w, -h + cut)]
    return [(32 + x, 32 + y) for x, y in points]


def facet(points, shade):
    """A facet, its edge in its own colour so that no gap shows."""
    at = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    ink = SHADES[shade]
    return f'<polygon points="{at}" fill="{ink}" stroke="{ink}" stroke-width=".4"/>'


def mark():
    """Two rows of facets round the table, and the light across the table."""
    rings = [ring(50, 60, 14), ring(38, 48, 10.5), ring(25, 35, 7)]
    out = []
    for step, (outer, inner) in enumerate(zip(rings, rings[1:], strict=False)):
        for k in range(8):
            a, b = outer[k], outer[(k + 1) % 8]
            c, d = inner[(k + 1) % 8], inner[k]
            facing = math.atan2((a[1] + b[1]) / 2 - 32, (a[0] + b[0]) / 2 - 32)
            lit = (math.cos(facing - LIGHT) + 1) / 2
            shade = round(lit * 5) if step else round(lit * 4.4)
            out.append(facet([a, b, c, d], min(shade + step, 6)))
    table = rings[-1]
    out.append(facet(table, 4))
    out.append(facet([table[0], table[1], table[7]], 6))
    out.append(facet([table[1], table[6], table[7]], 5))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" '
        'height="64" role="img"><title>Komorebi-NN</title>\n' + "\n".join(out)
    ) + "</svg>\n"


if __name__ == "__main__":
    Path(__file__).with_name("mark.svg").write_text(mark())
