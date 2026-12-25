"""docs/images/families-{light,dark}.svg: torch's own table of operators as areas, one
for each kernel family that runs them. python docs/images/families.py"""

import measured
from draw import FAMILY, Svg, write

W, H = 880, 452
SMALL = 13.5
X, Y, WIDE, HIGH = 16, 56, W - 32, 380
# family -> (its name in the figure, operators of it)
SAID = {
    "map": ("maps", ["add, exp, gelu", "where, casts", "comparisons"]),
    "reduce": ("reductions", ["sum, mean", "amax, var"]),
    "view": ("views, no kernel", ["view, permute", "expand, chunk"]),
    "product": ("products", ["matmul, conv2d", "fft"]),
    "move": ("moves", ["cat, flip", "gather"]),
    "scatter": ("scatters", ["index_add"]),
    "random": ("random", ["randn"]),
    "normalize": ("norms", ["softmax"]),
    "sort": ("sorts", ["topk"]),
    "scan": ("scans", ["cumsum"]),
    "attention": ("attention", []),
    "missing": ("missing", ["svd, inv, det", "special.bessel_j0"]),
}


def columns(sizes, x, y, w, h):
    """[(name, x, y, w, h)]: the areas in columns or rows, each as square as it gets."""
    left, total, out = list(sizes), sum(size for _, size in sizes), []
    while left:
        tall = w >= h  # the next strip stands at the left, else it lies on top
        side = h if tall else w
        best, worst = 1, float("inf")
        for n in range(1, len(left) + 1):
            part = sum(size for _, size in left[:n]) / total * w * h / side
            ratios = [part / (size / total * w * h / part) for _, size in left[:n]]
            ratio = max(max(r, 1 / r) for r in ratios)
            if ratio > worst:
                break
            best, worst = n, ratio
        strip, left = left[:best], left[best:]
        here = sum(size for _, size in strip)
        thick, at = here / total * (w if tall else h), 0
        for name, size in strip:
            long = size / here * side
            out.append(
                (name, x, y + at, thick, long)
                if tall
                else (name, x + at, y, long, thick)
            )
            at += long
        if tall:
            x, w = x + thick, w - thick
        else:
            y, h = y + thick, h - thick
        total -= here
    return out


def cell(s, name, x, y, w, h):
    """A family's area, its name, count and some operators where they fit."""
    c, count = s.c, measured.FAMILIES[name]
    title, some = SAID[name]
    x, y, w, h = x + 1.5, y + 1.5, w - 3, h - 3
    missing, ink = name == "missing", c["on"]
    if missing or name == "view":
        s.rect(x, y, w, h, c["bg"] if missing else c["cell"], c["grey"][0], rx=5)
        ink = c["fg"]
        if missing:
            for k in range(1, int((w + h) / 14)):
                a, b = k * 14, max(0, k * 14 - h)
                top, end = min(a, h), min(a, w)
                points = (
                    f"M{x + b:.1f},{y + top:.1f} L{x + end:.1f},{y + max(0, a - w):.1f}"
                )
                s.add(f'<path d="{points}" stroke="{c["line"]}"/>')
    else:
        s.rect(
            x,
            y,
            w,
            h,
            c[FAMILY.get(name, "blue" if name == "random" else "grey")][0],
            rx=5,
        )
    if missing:
        s.rect(x + 8, y + 8, w - 16, 74, c["bg"], rx=4)
    big = w > 110 and h > 90
    size = 17 if big else SMALL
    if h < 44:  # one line
        s.text(x + 9, y + h / 2 + 5, f"{title} {count}", size, ink, True)
        return
    left, step = (14, 20) if big else (9, 18)
    s.text(x + left, y + step + 6, title, size, ink, True)
    s.text(x + left, y + 2 * step + 6, str(count), size, ink)
    for i, line in enumerate(some):
        ly = y + 2 * step + 28 + 18 * i
        if ly < y + h - 6 and 0.58 * SMALL * len(line) < w - left - 4:
            s.text(x + left, ly, line, SMALL, ink)


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, W, H, "Torch's operators by the kernel family that runs them")
    counts = measured.FAMILIES
    runs = sum(counts.values()) - counts["missing"]
    s.text(
        16, 34, f"{runs} of torch's {sum(counts.values())} operators run", 17, bold=True
    )
    s.text(
        W - 16, 34, "an area is a count of operators", SMALL, s.c["mute"], anchor="end"
    )
    there = {k: v for k, v in counts.items() if k != "missing"}
    sizes = sorted(there.items(), key=lambda pair: -pair[1])
    wide = WIDE * runs / sum(counts.values())
    for place in columns(sizes, X, Y, wide - 8, HIGH):
        cell(s, *place)
    cell(s, "missing", X + wide, Y, WIDE - wide, HIGH)
    return s


if __name__ == "__main__":
    write("families", draw)
