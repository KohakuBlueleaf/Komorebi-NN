"""docs/images/call-{light,dark}.svg: what happens to a line of Python: its way to the
queue, its command word by word, the card that runs it, and what each part takes.
python docs/images/call.py"""

import math

import measured
from card import (
    BOX_W,
    BOX_X,
    FAMILY,
    RIGHT,
    Frag,
    Svg,
    card_tiles,
    code_rows,
    core_at,
    key_row,
    lines,
    panel_frame,
    stack,
    width,
    write,
)

LEFT = BOX_X + 14
END = RIGHT - 14
EXAMPLE = "examples/diffusion.py"
NATIVE = "src/komorebi_nn/native/"
THREAD = NATIVE + "queue/thread/queue.c"
FIRST, AGAIN = measured.PLANNING_US
GIVEN, KERNEL = measured.CALL_US
*NEW, OTHER = measured.NEW_SHAPE_US
WHOLE = measured.NEW_SHAPE_MODEL_MS
LINES = 11  # of the list, for a command of 106 words


def panel_way(s, y):
    """The line, and the four hands it passes on the host."""
    c = s.c
    height = 232
    panel_frame(
        s,
        y,
        height,
        "a line of Python becomes one command",
        EXAMPLE + ", 128 images",
        "a",
    )
    rows = lines(
        EXAMPLE,
        (
            "q, k, v = self.qkv(x).view(b, n, 3, self.heads, -1)…",
            True,
            "a linear layer",
        ),
    )
    code_rows(s, LEFT + 10, y + 34, "a", rows, limit=END)
    stops = [
        ("torch", "finds the device of x", "linear(x, weight, bias)", "g"),
        ("the planner", "cuts the work for the cores", "plan_matmul(...)", "a"),
        ("the queue", "which calls must end first", "reads, writes", "w"),
        ("the list", "in the card, the call is given", f"{LINES} lines of 64 B", "w"),
    ]
    wide, gap = 172, 27.3
    for k, (name, does, code, hue) in enumerate(stops):
        x = LEFT + k * (wide + gap)
        s.rect(x, y + 68, wide, 62, c["bg"], c[hue][0], rx=5, sw=1.5)
        s.text(x + 10, y + 85, name, 12, c[hue][0] if hue != "g" else c["fg"], True)
        s.text(x + 10, y + 102, does, 11.5)
        s.text(x + 10, y + 119, code, 11.5, c["mute"], mono=True)
        if k:
            s.line(x - gap + 2, y + 99, x - 3, y + 99, "g")
    # one call's time on the host, to scale
    top, scale = y + 158, (END - LEFT) / GIVEN
    write_us = LINES * measured.QUEUE_US["line"]
    parts = [
        ("k", GIVEN - AGAIN - write_us, "Python, torch and the queue's order"),
        ("a", AGAIN, "plan"),
        ("w", write_us, "write"),
    ]
    s.text(LEFT, top - 8, "one call on the host", 12, None, True)
    s.text(END, top - 8, f"{GIVEN:.0f} µs", 12, None, True, anchor="end")
    x = LEFT
    for hue, us, name in parts:
        s.rect(x, top, us * scale - 1.5, 24, c[hue][1], c[hue][0], rx=2)
        if us > 5:
            s.text(x + 10, top + 16.5, f"{name}: {us:.1f}", 12)
        else:
            middle = x + us * scale / 2
            s.text(
                middle,
                top + 40,
                f"{name} {us:.1f}",
                12,
                c[hue][0],
                True,
                anchor="middle",
            )
        x += us * scale
    s.text(
        LEFT,
        y + height - 14,
        f"A shape seen for the first time is planned in {FIRST / 1000:.1f} ms; "
        "from then on its plan is looked up.",
        12,
        c["mute"],
    )
    return height


def words(s, x, y, first, count):
    """Words `first` on as squares; those that differ are full."""
    for i in range(count):
        differs = first + i in measured.WORDS_THAT_DIFFER
        fill, edge = ("a", "a") if differs else ("g", "g")
        fill = s.c["a"][0] if differs else s.c["g"][1]
        s.rect(x + i * 14, y, 11.5, 12, fill, s.c[edge][0], rx=2, sw=0.7)


def panel_words(s, y):
    """The command, a row for each part of it, what differs written out."""
    c, (small, large) = s.c, measured.PLANS

    def both(key, unit=""):
        one, two = (
            " x ".join(map(str, p[key])) if isinstance(p[key], tuple) else f"{p[key]:,}"
            for p in (small, large)
        )
        return one + unit, two + unit

    kept = [dict(p["memory"]) for p in (small, large)]
    rows = [
        ("x", "where its tiles lie in DRAM", 0, 18, "images", ("128", "160")),
        (
            "weight",
            "the same, read transposed",
            18,
            18,
            "images it serves",
            ("128", "160"),
        ),
        ("result", "the same", 36, 18, "address, step", ("2,156,544", "2,680,832")),
        ("bias", "the same", 54, 18, None, None),
        (
            "the whole",
            "rows, columns, channels in tiles",
            72,
            9,
            "tile rows",
            both("rows"),
        ),
        (
            "the cut",
            "who works with whom",
            81,
            3,
            "cells of cores",
            tuple(
                f"{p['cells']} of {p['cell'][0]} x {p['cell'][1]}"
                for p in (small, large)
            ),
        ),
        (
            "a core's block",
            "tiles at a time, how many",
            84,
            4,
            "tiles, down",
            tuple(
                f"{p['block'][0]} x {p['block'][1]}, {p['down']}"
                for p in (small, large)
            ),
        ),
        ("copies", "a table, for convolutions", 88, 2, None, None),
        ("buffers", "chunks held, who reads", 90, 2, "chunks held of x", ("3", "4")),
        (
            "L1 addresses",
            "where each buffer begins",
            92,
            14,
            "the result's",
            tuple(f"{k['out']:,}" for k in kept),
        ),
    ]
    height = 74 + 20 * len(rows) + 30
    count = len(measured.WORDS_THAT_DIFFER)
    panel_frame(
        s,
        y,
        height,
        f"the command: {measured.WORDS} words, of which {count} differ for another"
        " batch",
        "kernels/contract/product.h",
        "a",
    )
    at, name, one, two = LEFT + 280, LEFT + 548, END - 74, END
    s.text(at, y + 48, "each square a word of 4 bytes", 12, c["mute"])
    s.text(one, y + 48, "128 images", 12, None, True, anchor="end")
    s.text(two, y + 48, "160", 12, c["a"][0], True, anchor="end")
    for k, (part, what, first, many, field, values) in enumerate(rows):
        ry = y + 58 + 20 * k
        if k % 2 == 0:
            s.rect(BOX_X + 1, ry, BOX_W - 2, 20, c["bg"], rx=0)
        s.text(LEFT, ry + 14, part, 12, None, True)
        s.text(LEFT + 96, ry + 14, what, 11.5, c["mute"])
        words(s, at, ry + 4, first, many)
        if field:
            s.text(name, ry + 14, field, 11.5, c["mute"])
            s.text(one, ry + 14, values[0], 12, anchor="end")
            s.text(two, ry + 14, values[1], 12, c["a"][0], True, anchor="end")
    s.text(
        LEFT,
        y + height - 12,
        "The kernel reads its sizes from these words. None is a constant of its code,"
        " so no shape needs a build.",
        12,
        c["mute"],
    )
    return height


FAMILIES = [
    ("map", "map"),
    ("move", "move"),
    ("reduce", "reduce"),
    ("normalize", "normalize"),
    ("product", "product"),
    ("attention", "attention"),
    ("its gradient", "attention"),
    ("sort", "scatter"),
    ("scatter", "scatter"),
    ("scan", "scatter"),
    ("nonzero", "scatter"),
    ("pool", "reduce"),
    ("send", "exchange"),
]


def memory(s, x, y, w):
    """A core's L1 to scale, and the kernels its first piece holds."""
    c = s.c
    whole, room, buffers, arena = measured.CORE_MEMORY
    used = dict(measured.PLANS[0]["memory"])["end"]
    parts = [
        (whole - room, "g", "code"),
        (buffers - arena, "w", ""),
        (used, "a", f"this product's buffers, {used / 1000:.0f} KB"),
        (whole - (whole - room) - (buffers - arena) - used, None, "free"),
    ]
    scale, at = w / whole, x
    for size, hue, name in parts:
        wide = size * scale
        fill, edge = (c[hue][1], c[hue][0]) if hue else ("none", c["line"])
        s.rect(at, y, wide - 1, 26, fill, edge, rx=2, dash=None if hue else "3 3")
        if name:
            s.text(at + wide / 2, y + 17.5, name, 11.5, anchor="middle")
        at += wide
    code = (whole - room) * scale
    s.line(x, y + 27, x, y + 44, c["line"], 1, head=False)
    s.line(x + code, y + 27, x + w, y + 44, c["line"], 1, head=False)
    s.text(x, y + 60, "every kernel is there since the start", 12, None, True)
    px, py = x, y + 68
    for name, family in FAMILIES:
        hue, runs = FAMILY[family], name == "product"
        wide = width(name, 11.5, runs) + 11
        if px + wide > x + w:
            px, py = x, py + 23
        s.rect(px, py, wide, 19, c[hue][0 if runs else 2], c[hue][0], rx=9)
        ink = c["ink"] if runs else c["fg"]
        s.text(px + wide / 2, py + 13.5, name, 11.5, ink, runs, anchor="middle")
        px += wide + 4
    return py + 19


def panel_card(s, y):
    """The list, the thread, the dispatcher, the cores; one core's memory."""
    c, us = s.c, measured.QUEUE_US
    pitch, tile = 23, 20
    frag = Frag(
        s,
        LEFT,
        y + 104,
        list(range(17)),
        list(range(12)),
        pitch=pitch,
        tile=tile,
        heads=False,
    )
    height = frag.bottom + 54 - y
    panel_frame(
        s, y, height, "the card takes it from there", "queue/thread/queue.c", "a"
    )
    # the host's one part: the lines into X280 1's memory
    ring, x0, x1 = frag.cx(7), frag.box(8, 3), frag.box(8, 9)
    s.rect(LEFT, y + 36, frag.right - LEFT, 24, c["bg"], c["rule"], rx=4, sw=1.5)
    s.text(LEFT + 12, y + 52, "host", 12, None, True)
    s.text(
        LEFT + 48,
        y + 52,
        f"writes {LINES} lines, and gives the next call",
        12,
        c["mute"],
    )
    lane = frag.box(9, 0)[0] + tile + pitch / 2 + 1
    s.poly(
        [(lane, y + 61), (lane, frag.cy(9)), (x1[0] + tile + 3, frag.cy(9))], "w", 2.4
    )
    s.chip(lane, y + 82, "1", "w")
    s.poly(
        [
            (x1[0] - 1, frag.cy(9)),
            (ring, frag.cy(9)),
            (ring, frag.cy(3) + 6),
            (x0[0] - 2, frag.cy(3) + 6),
        ],
        "w",
        2.2,
    )
    s.chip(ring, frag.cy(6), "2", "w")
    cy = frag.cy(3) - 3
    s.line(x0[0] - 2, cy, frag.box(6, 3)[0] + tile + 2, cy, "a", 2.6)
    s.line(x0[0] + tile + 2, cy, frag.box(11, 3)[0] - 2, cy, "a", 2.6)
    s.chip(frag.cx(10), frag.cy(3) - 18, "3", "a")
    hot = {core_at(k): "a" for k in range(120)}
    hot[(8, 3)] = "a"
    chosen = core_at(71)
    card_tiles(s, frag, hot, strong={chosen}, compact=True)
    for first, last in ((1, 6), (11, 16)):  # one multicast each
        a, b = frag.box(first, 2), frag.box(last, 11)
        s.rect(
            a[0] - 2,
            a[1] - 2,
            b[0] + b[2] - a[0] + 4,
            b[1] + b[3] - a[1] + 4,
            "none",
            c["a"][0],
            rx=4,
            sw=1.4,
            dash="5 3",
            layer=2,
        )
    # the numbered steps
    x = frag.right + 26
    steps = [
        ("w", "1", "the host's lines land in X280 1's memory", ""),
        ("w", "2", "its thread sees the calls before it end", f"{us['next']} µs"),
        ("a", "3", "X280 0 sends one command to 120 cores", f"{us['launch']} µs"),
        ("a", "", "the product runs", f"{KERNEL} µs"),
        ("w", "", "its end lets the next calls go", f"{us['end']} µs"),
    ]
    for k, (hue, number, text, takes) in enumerate(steps):
        ry = y + 46 + 21 * k
        if number:
            s.chip(x + 8, ry, number, hue)
        else:
            s.rect(x + 2, ry - 6, 12, 12, c[hue][1], c[hue][0], rx=2)
        s.text(x + 26, ry + 4, text, 12)
        s.text(END, ry + 4, takes, 12, c[hue][0], True, anchor="end")
    rows = lines(
        THREAD,
        ("const int ready = (entry->after & held) == 0u…", False),
        None,
        ("const int status = kmx_submit(&entry->command…", True),
    )
    code_rows(s, x + 10, y + 148, "w", rows, limit=END + 8)
    # one core opened
    top = y + 252
    box = frag.box(*chosen)
    s.line(box[0] + tile + 1, box[1] + 2, x - 6, top - 14, "a", 1.2, "3 3", head=False)
    s.line(
        box[0] + tile + 1, box[1] + tile, x - 6, top + 118, "a", 1.2, "3 3", head=False
    )
    s.text(x, top - 6, "core 71's memory, 1.5 MB", 12, c["a"][0], True)
    memory(s, x, top + 4, END - x)
    for k, line in enumerate(
        (
            (
                "The thread needs nothing from Python: up to 2,048 lines of calls stand"
                " in the list already. A product's 120 cores"
            ),
            (
                "start together. Calls that need fewer cores run beside each other,"
                " eight at most, when none waits for another."
            ),
        )
    ):
        s.text(LEFT, frag.bottom + 24 + 18 * k, line, 12, c["mute"])
    return height


def panel_scale(s, y):
    """Every time of the chapter on one logarithmic axis."""
    c = s.c
    height = 208
    panel_frame(
        s,
        y,
        height,
        "what each part takes, on one scale",
        "shapes.py, timeline.py",
        "a",
    )
    left, right, axis = LEFT + 8, END - 8, y + 128
    least, most = math.log10(0.2), math.log10(1e5)

    def at(us):
        return left + (math.log10(us) - least) / (most - least) * (right - left)

    # one shape again and again, and a shape's first time
    s.line(left, axis, right, axis, c["rule"], 1.2, head=False)
    for power, name in (
        (0, "1 µs"),
        (1, "10"),
        (2, "100"),
        (3, "1 ms"),
        (4, "10"),
        (5, "100"),
    ):
        x = at(10**power)
        s.line(x, axis - 4, x, axis + 4, c["rule"], 1.2, head=False)
        s.text(x, axis + 19, name, 11.5, c["mute"], anchor="middle")
    empty = sum(us for name, us in measured.QUEUE_US.items() if name != "line")
    marks = [
        (AGAIN, "a", "its plan, looked up", f"{AGAIN} µs", 0),
        (empty, "w", "an empty call", f"{empty:.1f} µs", 1),
        (GIVEN, "k", "one call on the host", f"{GIVEN:.0f} µs", 0),
        (KERNEL, "a", "the product, 128 images", f"{KERNEL} µs; 160: {OTHER} µs", 1),
        (
            sum(NEW) / 2,
            "e",
            "the first call with 160, once",
            f"{sum(NEW) / 2000:.1f} ms",
            0,
        ),
    ]
    for us, hue, name, value, low in marks:
        x, ty = at(us), y + (92 if low else 52)
        s.line(x, ty + 6, x, axis - 6, c[hue][0], 1.4, head=False)
        s.add(f'<circle cx="{x:.1f}" cy="{axis}" r="5.5" fill="{c[hue][0]}"/>', 2)
        last = us > 5000  # no room behind it
        side = {"anchor": "end"} if last else {}
        s.text(x - 5 if last else x + 5, ty - 2, name, 12, **side)
        s.text(x - 5 if last else x + 5, ty + 14, value, 12, c[hue][0], True, **side)
    s.text(
        LEFT,
        y + 176,
        f"The cards compile nothing for a new shape; the host searches for its cut,"
        f" {FIRST / 1000:.1f} ms of that first call.",
        12,
        c["mute"],
    )
    s.text(
        LEFT,
        y + 194,
        f"The whole model forward with 160 images: {WHOLE[0]:.0f} ms the first time,"
        f" {WHOLE[1]:.0f} ms the second.",
        12,
        c["mute"],
    )
    return height


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, "What happens to a line of Python: its command, the card, the times")
    bottom = stack(s, [panel_way, panel_words, panel_card, panel_scale])
    end = key_row(
        s,
        bottom + 2,
        [
            ("group", "the command's cores"),
            ("dram", "DRAM bank"),
            ("x280", "X280 1: the queue's thread"),
            ("x280d", "X280 0: Komorebi's dispatcher"),
            ("other", "Ethernet, PCIe, ARC, security"),
            ("off", "fused off, or a router only"),
            ("panel", "one multicast"),
        ],
        [
            (
                "One P150A at 1,350 MHz. Times of the call are medians in a recorded"
                " training step; those of the queue are a"
            ),
            "call of one core that does nothing.",
        ],
    )
    return s.finish(int(end + 8))


if __name__ == "__main__":
    write("call", draw)
