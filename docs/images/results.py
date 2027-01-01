"""Draws the figures of the README's results, docs/images/results-*-{light,dark}.svg:
models, operators (single calls) and where (a step's time by kernel family).
python docs/images/results.py

The numbers are read from the tables of docs/measured.md when a figure is drawn, those
that Tenstorrent publishes of whole models from measured.py."""

import measured
from card import BOX_W, BOX_X, FAMILY, REPO, RIGHT, Svg, panel_frame, width, write

INSIDE, EDGE = BOX_X + 14, RIGHT - 14
PHONE = 400  # the width of a tall figure
CARD, SECOND, TTNN, IN_DRAM = "a", "p", "b", "g"


def table(heading, nth=0):
    """The rows of the nth table under a heading of docs/measured.md, as dicts."""
    text = (REPO / "docs" / "measured.md").read_text()
    part = text.split(f"\n## {heading}\n")[1].split("\n## ")[0]
    blocks = [b for b in part.split("\n\n") if b.lstrip().startswith("|")]
    rows = [
        [cell.strip().strip("*") for cell in line.strip().strip("|").split("|")]
        for line in blocks[nth].strip().splitlines()
    ]
    return [dict(zip(rows[0], row, strict=True)) for row in rows[2:]]


def number(cell):
    """A cell's number, or None where it has none."""
    try:
        return float(cell.replace(",", "").split()[0])
    except (ValueError, IndexError):
        return None


def said(value):
    """A value as a bar's label: three figures or more."""
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}"


def legend(s, x, y, items):
    """Named swatches in a row; "bound" is the mark of the least time."""
    for name, hue in items:
        if hue == "bound":
            s.rect(x + 5, y - 11, 2.5, 14, s.c["fg"], rx=1)
        else:
            edge, fill = colours(s, hue)
            s.rect(x, y - 10, 12, 12, fill, edge, rx=2)
        s.text(x + 18, y, name, 12)
        x += 18 + width(name, 12) + 18


def rule(s, x1, y1, x2, y2, first):
    """A line of a grid, under everything else: the first full, the others dashed."""
    extra = "" if first else ' stroke-dasharray="2 3"'
    s.add(
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{s.c["rule"]}" stroke-width="{1 if first else 0.5}"{extra}/>',
        0,
    )


def colours(s, hue):
    """(line, fill) of a series; the grey one's fill is dark enough to be seen."""
    return s.c[hue][0], s.c["dram"] if hue == IN_DRAM else s.c[hue][1]


def ratio(value):
    """A ratio's text."""
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def grid(s, x0, x1, top, bottom, most, step, unit):
    """Dashed lines at every step up to most, their numbers under them; the scale."""
    scale = (x1 - x0) / most
    for i in range(int(most / step + 1e-6) + 1):
        x = x0 + i * step * scale
        rule(s, x, top, x, bottom, i == 0)
        s.text(x, bottom + 14, f"{i * step:,g}", 12, s.c["mute"], anchor="middle")
    s.text(x1 + 34, bottom + 14, unit, 12, s.c["mute"], anchor="middle")
    return scale


def bars(s, y, title, note, rows, series, scale_to, foot, over, x0=250):
    """A panel of bars. rows: (name, under it, each series' value or None, the least
    time or None). scale_to: (longest, a grid step, unit); a longer bar is cut.
    over: (a column's title, the series the first one is divided by). Returns its end.
    """
    c, high, (most, step, unit) = s.c, 12, scale_to
    tall = [
        max(13 * sum(v is not None for v in row[2]) + 7, 33 if row[1] else 0)
        for row in rows
    ]
    height = 62 + sum(tall) + 24 + (26 if foot else 8)
    edge = s.width - 802 + EDGE
    if s.width == PHONE:
        x0, step, note, over = 158, 2 * step, "", over[:1]
    panel_frame(s, y, height, title, note, CARD, s.width - 4)
    marks = [("the least it could take", "bound")] if any(r[3] for r in rows) else []
    legend(s, INSIDE, y + 45, [*series, *marks])
    columns = [edge - 64 * (len(over) - 1 - i) for i in range(len(over))]
    for at, (head, _) in zip(columns, over, strict=True):
        s.text(at, y + 45, head, 12, c["mute"], anchor="end")
    top, x1 = y + 58, columns[0] - (88 if s.width > PHONE else 76)
    scale = grid(s, x0, x1, top, top + sum(tall) + 2, most, step, unit)
    ry = top + 5
    for (name, under, values, least), room in zip(rows, tall, strict=True):
        middle = ry + (room - 7) / 2 + 3
        s.text(x0 - 9, middle - (6 if under else 0), name, 12, anchor="end")
        if under:
            s.text(x0 - 9, middle + 8, under, 12, c["mute"], anchor="end")
        by = ry
        for (_, hue), value in zip(series, values, strict=True):
            if value is None:
                continue
            (edge, fill), cut = colours(s, hue), value > most * 1.03
            long = (most * 1.03 if cut else value) * scale
            s.rect(x0, by, long, high, fill, edge, rx=1)
            for k in (10, 15) if cut else ():
                at = x0 + long - k
                s.line(at - 2, by + 13, at + 2, by - 2, c["box"], 2.5, head=False)
            ink = c["mute"] if hue == IN_DRAM else edge
            s.text(x0 + long + 5, by + 9.5, said(value), 12, ink)
            by += high + 2
        if least:
            s.rect(x0 + least * scale - 1.2, ry - 2, 2.4, high + 4, c["fg"], rx=1)
        for at, (_, other) in zip(columns, over, strict=True):
            if values[other]:
                share = values[0] / values[other]
                s.text(at, middle, ratio(share), 12, None, share < 0.97, anchor="end")
        ry += room
    s.text(INSIDE, y + height - 10, foot, 12, c["mute"])
    return y + height


def models(theme, wide=802):
    """Whole models: inference, training, and one picture from its parts."""
    s = Svg(theme, "Whole models on one card and on two", width=wide)
    rows = table("Models")
    one, two = ("one card, bf16", CARD), ("two cards", SECOND)

    def taken(names, keys):
        found = {row["Program"]: row for row in rows}
        return [
            (
                short,
                found[name]["Batch"],
                [
                    measured.PUBLISHED_MS.get(name)
                    if k is None
                    else number(found[name][k])
                    for k in keys
                ],
                None,
            )
            for name, short in names
        ]

    y = bars(
        s,
        12,
        "One step forward",
        "1024 x 1024 px for SDXL, 224 x 224 for ViT; ms",
        taken(
            [
                ("SDXL U-Net, a step with guidance", "SDXL U-Net, a step"),
                ("SDXL U-Net, its blocks compiled", "its blocks compiled"),
                ("SDXL VAE, decoding", "SDXL VAE, decoding"),
                ("ViT-B/16, 32 images", "ViT-B/16"),
                ("ViT-B/16, one image", "ViT-B/16"),
            ],
            ["One card", None],
        ),
        (one, ("TT-NN, as published", TTNN)),
        (300, 50, "ms"),
        "",
        [("/ TT-NN", 1)],
        220,
    )
    y = bars(
        s,
        y + 12,
        "One training step",
        "forward, backward, clipping, AdamW; ms",
        taken(
            [
                ("Diffusion transformer, 7.4 M", "diffusion, 7.4 M"),
                ("Diffusion transformer, 32.6 M", "diffusion, 32.6 M"),
                ("Vision transformer, 4.8 M", "vision transf., 4.8 M"),
                ("Language model, 4.8 M", "language, 4.8 M"),
                ("ResNet-18, 11.2 M", "ResNet-18, 11.2 M"),
            ],
            ["One card", "Two cards"],
        ),
        (one, two),
        (300, 50, "ms"),
        "",
        [("one / two", 1)],
        220,
    )
    if wide > PHONE:
        y = picture(s, y + 12)
    return s.finish(y + 12)


def picture(s, y):
    """One SDXL picture as its denoising and its decoding."""
    c, height, x0, x1 = s.c, 146, 220, RIGHT - 128
    title = "One SDXL picture, from the prompt to the host"
    panel_frame(s, y, height, title, "1024 x 1024, 28 steps, guidance 5; s", CARD)
    parts = (("text and 28 steps", 1), ("decoding and its way to the host", 2))
    legend(s, INSIDE, y + 45, [(parts[0][0], CARD), (parts[1][0], "w")])
    s.text(EDGE, y + 45, "pixels apart", 12, c["mute"], anchor="end")
    top = y + 58
    scale = grid(s, x0, x1, top, top + 48, 10, 2, "s")
    for i, row in enumerate(table("Models", 1)[::2]):
        by, hue = top + 6 + 22 * i, CARD
        whole, last = number(row["Picture, s"]), number(row["Decoding, ms"]) / 1e3
        cut = (whole - last) * scale
        s.text(x0 - 9, by + 11, row["Device"], 12, anchor="end")
        edge, fill = colours(s, hue)
        s.rect(x0, by, cut, 15, fill, edge, rx=1)
        s.rect(x0 + cut, by, last * scale, 15, c["w"][1], c["w"][0], rx=1)
        s.text(x0 + whole * scale + 5, by + 11.5, f"{whole:.2f}", 12)
        s.text(EDGE, by + 11, row["Pixels apart"], 12, None, True, anchor="end")
    line = (
        "Pixels apart: the mean distance to PyTorch's float32 picture on CUDA, of 255."
    )
    s.text(INSIDE, y + height - 10, line, 12, c["mute"])
    return y + height


def operators(theme):
    """Single operators, four panels of one scale each."""
    s = Svg(theme, "Single operators on one card, ours and TT-NN's")
    rows = {row["Operator"]: row for row in table("Operators")}
    series = (
        ("Komorebi-NN", CARD),
        ("TT-NN, in DRAM", IN_DRAM),
        ("TT-NN, fastest", TTNN),
    )
    keys = ("Komorebi-NN", "TT-NN, in DRAM", "TT-NN, fastest")

    def taken(*starts):
        out = []
        for name, row in rows.items():
            if name.startswith(starts):
                values = [number(row[k]) for k in keys]
                out.append((name, None, values, number(row["The least"])))
        return out

    over = [("/ DRAM", 1), ("/ fastest", 2)]
    panels = (
        (
            "Matrix products and convolutions",
            ("matmul 128", "matmul 32", "matmul 1024", "conv2d"),
            (600, 100, "µs"),
            "The mark: the matrix units at HiFi2, or DRAM at 495.6 GB/s if longer.",
        ),
        (
            "Large products and attention",
            ("matmul 2048", "matmul 4096", "attention"),
            (2000, 400, "µs"),
            "A causal attention computes only the key tiles that a query may see.",
        ),
        (
            "Norms, functions, sums",
            ("layer norm", "group norm", "softmax", "gelu", "add", "sum"),
            (250, 50, "µs"),
            "TT-NN's fastest keeps its tensors in the cores' L1 here.",
        ),
        (
            "Moves, look-ups, order",
            ("concat", "permute", "transpose", "embedding", "gather", "topk", "sort"),
            (1000, 200, "µs"),
            "A bar with a cut is longer than the scale; its number is the time.",
        ),
    )
    y = 0
    for title, starts, scale_to, foot in panels:
        rows_of = taken(*starts)
        y = bars(s, y + 12, title, "µs a call", rows_of, series, scale_to, foot, over)
    return s.finish(y + 12)


NAMES = {
    "unet": "SDXL U-Net",
    "vae": "SDXL VAE",
    "vit32": "ViT-B/16, 32 images",
    "dit": "diffusion, a training step",
}


def where(theme):
    """A step's time by kernel family, and the calls that take most of it."""
    s = Svg(theme, "Where one card's time goes in four models")
    c, rows = s.c, table("Where a step's time goes")
    families = [k for k in rows[0] if k not in ("Program", "Step", "Commands")]
    hue = {**FAMILY, "nothing runs": None}
    height = 62 + 40 * len(rows) + 40
    panel_frame(
        s, 12, height, "A step by kernel family", "one card, share of the time", CARD
    )
    shown = [f for f in families if any(number(r[f]) for r in rows)]
    legend(s, INSIDE, 57, [(f, hue[f]) for f in shown if hue[f]])
    x0, x1 = 196, RIGHT - 84
    top = 70
    scale = grid(s, x0, x1, top, top + 40 * len(rows) + 2, 100, 20, "%")
    for i, row in enumerate(rows):
        by, whole = top + 8 + 40 * i, number(row["Step"])
        s.text(x0 - 9, by + 12, row["Program"], 12, anchor="end")
        under = f"{number(row['Commands']):,.0f} commands"
        s.text(x0 - 9, by + 26, under, 12, c["mute"], anchor="end")
        x = x0
        for f in sorted(families, key=lambda f: -(number(row[f]) or 0)):
            part = number(row[f]) or 0
            if not part or not hue[f]:
                continue
            wide = part / whole * 100 * scale
            s.rect(x, by, max(wide - 1, 0.6), 26, c[hue[f]][1], c[hue[f]][0], rx=1)
            label = f"{part:.0f}" if part >= 10 else f"{part:.1f}"
            if wide > width(label, 11) + 8:
                s.text(x + wide / 2, by + 17, label, 12, None, True, anchor="middle")
            x += wide
        s.text(EDGE, by + 17, f"{whole:.1f} ms", 12, None, True, anchor="end")
    foot = "In a bar: ms. The gap at its end: no command runs."
    s.text(INSIDE, 12 + height - 10, foot, 12, c["mute"])
    y = calls(s, 12 + height + 12)
    return s.finish(y + 12)


def calls(s, y):
    """The five calls that take most of each step, in four small panels."""
    c, wide, high = s.c, (BOX_W - 12) / 2, 172
    for i, name in enumerate(NAMES.values()):
        x, py = BOX_X + (wide + 12) * (i % 2), y + (high + 12) * (i // 2)
        s.rect(x, py, wide, high, c["box"], c["line"], layer=0)
        s.text(x + 14, py + 22, f"{name}: the longest", 13, c["k"][0], True)
        s.text(x + wide - 14, py + 22, "ms", 12, c["mute"], anchor="end")
        rows = table("Where a step's time goes", i + 1)[:5]
        most = max(number(r["ms"]) for r in rows)
        for j, row in enumerate(rows):
            by, value = py + 34 + 27 * j, number(row["ms"])
            edge, fill, _ = c[FAMILY[row["Family"]]]
            shapes, end = row["Call"].split(", "), f" ({row['Commands']})"
            call = ", ".join(shapes) + end
            while width(call, 11) > wide - 74 and len(shapes) > 1:
                shapes.pop()
                call = ", ".join(shapes) + ", …" + end
            s.text(x + 14, by + 9, call, 11)
            s.rect(x + 14, by + 13, value / most * (wide - 74), 7, fill, edge, rx=1)
            s.text(x + wide - 14, by + 20, f"{value:.1f}", 12, None, True, anchor="end")
    return y + 2 * high + 12


if __name__ == "__main__":
    write("results-models", models)
    write("results-models-tall", lambda theme: models(theme, PHONE))
    write("results-operators", operators)
    write("results-where", where)
