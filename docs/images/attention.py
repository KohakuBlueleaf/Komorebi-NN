"""docs/images/attention-{light,dark}.svg: one kernel for an attention and one for its
gradients: where a head's rows go, what stays in the registers, a core's memory in the
backward pass, the times. python docs/images/attention.py"""

import measured
from card import (
    BOX_X,
    RIGHT,
    Frag,
    Svg,
    card_tiles,
    code_rows,
    core_at,
    dram_name,
    key_row,
    lines,
    panel_frame,
    stack,
    write,
)

LEFT = BOX_X + 14
END = RIGHT - 14
KERNEL = "src/komorebi_nn/kernels/attention/"
Q, KV, S = "l", "e", "m"  # queries, keys and values, scores and what they give
PLAN = measured.ATTENTION
STRIP = 14  # the strip shown
HEAD = 121  # a head it makes


def strip_cores(number):
    """The cores of a strip, one under the other."""
    down, across = divmod(number, 12)
    return [12 * (down * PLAN["strip"] + k) + across for k in range(PLAN["strip"])]


def owners():
    """The core of each query row of HEAD: STRIP's rows are dealt out in turn."""
    rows = PLAN["heads"] * PLAN["rows"]
    first = rows * STRIP // PLAN["strips"]
    last = rows * (STRIP + 1) // PLAN["strips"]
    mine = range(HEAD * PLAN["rows"], (HEAD + 1) * PLAN["rows"])
    assert first <= mine[0] and mine[-1] < last
    return [strip_cores(STRIP)[(row - first) % PLAN["strip"]] for row in mine]


def frame(s, frag, cores, hue, sw=1.6):
    """A frame round cores that lie one under the other."""
    a, b = frag.box(*core_at(cores[0])), frag.box(*core_at(cores[-1]))
    high = b[1] + b[3] - a[1] + 3
    s.rect(a[0] - 1.5, a[1] - 1.5, a[2] + 3, high, "none", s.c[hue][0], 4, sw, layer=2)


def panel_rows(s, y):
    """The strips on the card, and one head on its two cores."""
    c = s.c
    top = y + 122
    frag = Frag(s, LEFT + 20, top, list(range(17)), list(range(12)), pitch=24, tile=21)
    height = frag.bottom + 64 - y
    said = "a query row stays on one core, and its head's keys come to it"
    panel_frame(s, y, height, said, "examples/diffusion.py", S)
    split = "q, k, v = self.qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)"
    call = "x = F.scaled_dot_product_attention(q, k, v)"
    code_rows(
        s,
        LEFT + 10,
        y + 36,
        S,
        lines(
            "examples/diffusion.py",
            (split, False),
            (call, True, "one kernel", "128 images x 4 heads, 256 tokens each"),
        ),
        limit=END,
    )
    s.text(LEFT, y + 98, "60 strips of 2 cores", 12, None, True)
    s.text(
        LEFT + 136, y + 98, "each has 68 or 69 of the 4,096 tile rows", 12, c["mute"]
    )

    cores = strip_cores(STRIP)
    reader, other = (frag.box(*core_at(k)) for k in cores)
    banks = {f"D{HEAD % 4 * 2 + k}" for k in range(2)}
    for tile in ((0, 4), (0, 5)):
        assert dram_name(*tile) in banks
    for row, box in ((4, reader), (5, other)):  # each core's own queries
        bank = frag.box(0, row)
        s.line(bank[0] + 21, bank[1] + 6, box[0] - 2, box[1] + 6, Q, 2)
    bank = frag.box(0, 4)
    s.line(bank[0] + 21, bank[1] + 15, reader[0] - 2, reader[1] + 15, KV, 2.2)
    x = reader[0] + 15
    s.line(x, reader[1] + 14, x, other[1] + 15, KV, 2.4)
    hot = {core_at(k): S for k in range(120)}
    hot[(8, 3)] = S
    soft = {
        core_at(k) for n in range(0, 60) if (n + n // 12) % 2 for k in strip_cores(n)
    }
    strong = {core_at(k) for k in cores}
    card_tiles(s, frag, hot, strong=strong - soft, soft=soft - strong, compact=True)
    for n in range(PLAN["strips"]):
        frame(s, frag, strip_cores(n), S, 2.6 if n == STRIP else 0.9)
    s.text(
        LEFT,
        frag.bottom + 24,
        "Page p lies in bank p % 8, so q, k and v of a head",
        12,
        c["mute"],
    )
    s.text(
        LEFT,
        frag.bottom + 42,
        "are in two banks: of head 121, D2 and D3.",
        12,
        c["mute"],
    )

    # the head, larger
    x0, side = frag.right + 26, 23
    s.text(x0, y + 98, f"head {HEAD} of {PLAN['heads']}", 12, None, True)
    s.text(x0 + 98, y + 98, f"on cores {cores[0]} and {cores[1]}", 12, c["mute"])
    gx, gy = x0 + 76, top + 62
    wide = PLAN["keys"] * side
    for k in range(PLAN["keys"]):
        s.rect(gx + k * side, top + 18, side - 2, 24, c[KV][1], c[KV][0], rx=2)
        s.text(
            gx + k * side + side / 2 - 1, top + 34, str(k), 11, None, anchor="middle"
        )
    s.text(gx, top + 11, "k and v, a block of 8 key tiles, 64 KB", 12, c[KV][0], True)
    for at, some in ((0, 3), (3, 3), (6, 2)):  # the steps through Dst
        a, b = gx + at * side + 2, gx + (at + some) * side - 4
        s.line(a, top + 50, b, top + 50, KV, 1.6, head=False)
        s.line((a + b) / 2, top + 50, (a + b) / 2, gy - 2, KV, 1.8)
    for row, core in enumerate(owners()):
        ry = gy + row * side
        mine = core == cores[0]
        s.rect(x0 + 44, ry, side, side - 2, c[Q][1], c[Q][0], rx=2)
        s.text(x0 + 40, ry + 16, f"q {row}", 11.5, c[Q][0], True, anchor="end")
        for k in range(PLAN["keys"]):
            fill = c[S][1] if mine else c[S][2]
            s.rect(gx + k * side, ry, side - 2, side - 2, fill, c[S][0], rx=2, sw=0.7)
        s.line(gx + wide, ry + 11.5, gx + wide + 13, ry + 11.5, S, 1.6)
        s.rect(gx + wide + 16, ry, side, side - 2, c[S][0], rx=2)
        s.text(gx + wide + 47, ry + 16, str(core), 12, None, mine)
    s.text(gx + wide + 47, gy - 8, "core", 12, c["mute"])
    s.text(gx + wide + 16, gy - 8, "out", 12, c[S][0], True)
    s.text(
        x0,
        gy + 8 * side + 18,
        "Three key tiles at a time meet a row. The sum under",
        12,
        c["mute"],
    )
    s.text(
        x0,
        gy + 8 * side + 36,
        "its softmax is the row's, so no core waits for it.",
        12,
        c["mute"],
    )
    return height


def tiles(s, x, y, names, hue, shade=1, side=44):
    """A line of tiles with names; returns its end."""
    c = s.c
    for k, name in enumerate(names):
        s.rect(x + k * (side + 3), y, side, side, c[hue][shade], c[hue][0], rx=3)
        ink = c["ink"] if shade == 0 else None
        s.text(
            x + k * (side + 3) + side / 2,
            y + side / 2 + 4,
            name,
            12,
            ink,
            True,
            anchor="middle",
        )
    return x + len(names) * (side + 3) - 3


def panel_registers(s, y):
    """Three key tiles and one row on their way through the registers."""
    c = s.c
    height = 352
    said = "softmax without the matrix: a score lives in the registers only"
    panel_frame(s, y, height, said, "attention/compute.hpp", S)
    # the registers
    top = y + 40
    s.rect(LEFT, top, 420, 104, "none", c[S][0], rx=6, sw=1.6, dash="5 3")
    s.text(LEFT + 10, top + 17, "registers, four fp32 tiles", 12, c[S][0], True)
    row = top + 32
    end = tiles(s, LEFT + 12, row, ["s", "s", "s"], S)
    s.text(LEFT + 12, row + 60, "s = scale · q kᵀ", 12)
    s.line(end + 4, row + 22, end + 66, row + 22, S)
    s.text(end + 35, row + 14, "in place", 11.5, c["mute"], anchor="middle")
    second = end + 70
    end = tiles(s, second, row, ["p", "p", "p"], S, 0)
    s.text(second, row + 60, "p = 2^(s − t)", 12)
    v = tiles(s, end + 14, row, ["t"], "k")
    s.text(v, row + 60, "t: largest s so far", 12, c["mute"], anchor="end")
    # the sums in L1
    x = LEFT + 484
    s.line(LEFT + 422, row + 22, x - 6, row + 22, S)
    s.text(LEFT + 453, row + 14, "× v, 1", 11.5, c["mute"], anchor="middle")
    s.text(LEFT + 453, row + 39, "by L1", 11.5, c["mute"], anchor="middle")
    s.text(x, top + 17, "L1, fp32: the row's sums", 12, c["b"][0], True)
    end = tiles(s, x, row, ["Σ p v", "Σ p v", "Σ p"], "b")
    s.text(x, row + 60, "+= at every step", 12, c["mute"])
    s.line(end + 4, row + 22, end + 58, row + 22, "b")
    s.text(end + 30, row + 14, "÷", 14, None, True, anchor="middle")
    end = tiles(s, end + 62, row, ["out", "out"], S, 0)
    s.text(end, row + 60, "after the last key", 12, c["mute"], anchor="end")
    code_rows(
        s,
        LEFT + 10,
        y + 160,
        S,
        lines(
            KERNEL + "compute.hpp",
            ("for (uint32_t at = 0; at < keys.count; at += kStep) {", False),
            None,
            (
                "    for (uint32_t row = 0; row < rows; row += 2) {",
                True,
                "two rows in turn",
                "math scores one, pack does the other",
            ),
            None,
            (
                "            end = seen(i) < end ? seen(i) : end;",
                True,
                "causal",
                "a row's keys end at its diagonal tile",
            ),
            None,
            (
                "const bool rescaled = keys.step != 0 && moved(keys);",
                True,
                "t moved",
                "the sums are scaled by 2^(old t − new t)",
            ),
        ),
        limit=END,
    )
    ay = y + 314
    stored = PLAN["heads"] * 256 * 256 * 2
    s.text(LEFT, ay, "all scores of this call, had they been stored", 12, c["mute"])
    s.text(END, ay, f"{stored / 1e6:.0f} MB in DRAM", 12, None, True, anchor="end")
    s.rect(LEFT + 290, ay - 10, 380, 11, c["g"][0], rx=2)
    s.text(LEFT, ay + 22, "what a core keeps of a row instead", 12, c["mute"])
    s.text(END, ay + 22, "20 KB in L1", 12, c[S][0], True, anchor="end")
    s.rect(LEFT + 290, ay + 12, 1.5, 11, c[S][0], rx=0)
    s.text(
        LEFT + 298, ay + 22, "three tiles of sums, t before and after", 12, c["mute"]
    )
    return height


def panel_backward(s, y):
    """The gradients: a block of pairs in L1, and where its sums go."""
    c = s.c
    height = 420
    said = "the backward pass: three gradients from one pass over the pairs"
    panel_frame(s, y, height, said, "attention/backward.hpp", S)
    rows, keys = measured.BACKWARD["block"]
    side = 21
    gx, gy = LEFT + 96, y + 92
    wide, high = keys * side, rows * side
    # q and g come from the left, k and v from above
    for k in range(rows):
        s.rect(gx - 44, gy + k * side, 34, side - 2, c[Q][1], c[Q][0], rx=2)
    s.text(gx - 50, gy + high / 2 - 4, "q, g", 12, c[Q][0], True, anchor="end")
    s.text(gx - 50, gy + high / 2 + 12, "6 rows", 11.5, c["mute"], anchor="end")
    for k in range(keys):
        s.rect(gx + k * side, gy - 32, side - 2, 24, c[KV][1], c[KV][0], rx=2)
    s.text(gx, gy - 40, "k, v: 8 key tiles", 12, c[KV][0], True)
    for r in range(rows):
        for k in range(keys):
            s.rect(
                gx + k * side,
                gy + r * side,
                side - 2,
                side - 2,
                c[S][1],
                c[S][0],
                rx=2,
                sw=0.7,
            )
    s.text(
        gx + wide / 2 - 1, gy + high / 2 + 4, "P and D", 14, None, True, anchor="middle"
    )
    s.line(gx + wide + 2, gy + high / 2, gx + wide + 36, gy + high / 2, "b")
    s.rect(gx + wide + 40, gy, 40, high - 2, c["b"][1], c["b"][0], rx=3)
    s.text(gx + wide + 60, gy + high / 2 + 4, "dq", 12, None, True, anchor="middle")
    s.line(gx + wide / 2, gy + high + 1, gx + wide / 2, gy + high + 26, "b")
    s.rect(gx, gy + high + 30, wide - 2, 26, c["b"][1], c["b"][0], rx=3)
    s.text(gx + wide / 2, gy + high + 47, "dk, dv", 12, None, True, anchor="middle")
    # what they are
    x = LEFT + 368
    said = [
        ("P = exp(scale · q kᵀ − l)", "l: the row's log-sum, kept by the forward"),
        ("D = scale · P (g vᵀ − m)", "m = g · out of the row"),
        ("dq += D k", "a row's, whole after its keys"),
        ("dk += Dᵀ q,  dv += Pᵀ g", "a key's, whole after the head's rows"),
    ]
    for k, (form, gloss) in enumerate(said):
        ry = y + 58 + 40 * k
        hue = S if k < 2 else "b"
        s.rect(x, ry - 13, 3, 32, c[hue][0], rx=0)
        s.text(x + 12, ry, form, 13, None, True)
        s.text(x + 12, ry + 17, gloss, 12, c["mute"])
    code_rows(
        s,
        x + 10,
        y + 214,
        S,
        lines(
            KERNEL + "backward.hpp",
            ("ok = weigh() && settled();", True, "P and D", "a block of pairs"),
            None,
            ("    add_rows(i != 0);", False, "dq"),
            ("    add_keys(!turns.begins || w_.causal);", False, "dk, dv"),
        ),
        limit=END,
    )
    # a core's memory, to scale
    top = y + 318
    spots = measured.SPOTS
    whole = spots[-1][1] + 16 * 2048
    scale = (END - LEFT) / whole
    names = {
        "p": (S, "P, bf16", "6 x 8 tiles"),
        "d": (S, "D, bf16", "6 x 8 tiles"),
        "dq": ("b", "dq", "fp32"),
        "sums": ("b", "dk, dv, fp32", "8 keys x 4"),
        "keys": (KV, "k and v", "two blocks"),
        "out": ("g", "", ""),
    }
    s.rect(LEFT, top, spots[0][1] * scale - 1.5, 40, c[Q][1], c[Q][0], rx=3)
    middle = LEFT + spots[0][1] * scale / 2
    s.text(
        middle, top + 17, "q, g, out, l of the rows", 12, None, True, anchor="middle"
    )
    s.text(
        middle,
        top + 33,
        "two turns of 6 rows, and q, g turned",
        11.5,
        c["mute"],
        anchor="middle",
    )
    ends = [at for _, at in spots[1:]] + [whole]
    for (name, at), after in zip(spots, ends, strict=True):
        hue, title, size = names[name]
        px, w = LEFT + at * scale, (after - at) * scale
        s.rect(px, top, w - 1.5, 40, c[hue][1], c[hue][0], rx=3)
        s.text(px + w / 2, top + 17, title, 12, None, True, anchor="middle")
        s.text(px + w / 2, top + 33, size, 11.5, c["mute"], anchor="middle")
    s.text(
        LEFT,
        top + 58,
        f"a core's memory in the backward pass, {whole / 1000:.0f} KB, to scale. "
        "A head's sums stay on one core; 512 heads lie on 120 cores.",
        12,
        c["mute"],
    )
    s.text(
        LEFT,
        top + 76,
        "With fewer heads than cores a head's rows are shared out, and a reduction adds"
        " what each core has for dk and dv.",
        12,
        c["mute"],
    )
    return height


def panel_times(s, y):
    """One kernel beside matmul, softmax and matmul, forward and backward."""
    c = s.c
    each = 58
    height = 76 + each * len(measured.ATTENTION_US) + 24
    said = "one kernel beside matmul, softmax, matmul"
    panel_frame(s, y, height, said, "docs/measure/attention.py", S)
    columns = ((LEFT + 214, "forward"), (LEFT + 506, "the three gradients"))
    room = 180
    s.text(LEFT, y + 50, "batch x heads x queries x", 12, c["mute"])
    s.text(LEFT, y + 65, "keys x width of a head", 12, c["mute"])
    for x, name in columns:
        s.text(x, y + 56, name, 12, None, True)
    for k, (shape, *times) in enumerate(measured.ATTENTION_US):
        ry = y + 78 + k * each
        s.line(LEFT, ry - 4, END, ry - 4, c["line"], 1, head=False)
        s.text(LEFT, ry + 18, shape, 12, None, True)
        if k == 0:
            s.text(LEFT, ry + 35, "examples/diffusion.py", 12, c["mute"])
        for (x, _), one, more in zip(columns, times[::2], times[1::2], strict=True):
            if one is None:
                s.text(x, ry + 17, "in ranges of keys: not measured yet", 12, c["mute"])
                s.rect(x, ry + 25, room, 17, c["g"][1], rx=2)
                s.text(x + room + 8, ry + 38, micro(more), 12, c["mute"])
                continue
            part = max(room * one / more, 1.5)
            s.rect(x, ry + 4, part, 17, c[S][0], rx=2)
            s.text(x + part + 8, ry + 17, micro(one), 12, c[S][0], True)
            s.rect(x, ry + 25, room, 17, c["g"][1], rx=2)
            s.text(x + room + 8, ry + 38, micro(more), 12, c["mute"])
            s.text(x + room - 6, ry + 38, f"{more / one:.0f} x", 12, None, anchor="end")
    s.text(
        LEFT,
        y + height - 10,
        "One P150A, bf16. Purple: one kernel. Grey: composed of three calls and more,"
        " its bar always as long.",
        12,
        c["mute"],
    )
    return height


def micro(us):
    """A time in us or ms."""
    return f"{us:.0f} µs" if us < 1000 else f"{us / 1000:.3g} ms"


def draw(theme):
    """The figure in one theme."""
    s = Svg(theme, "One kernel for an attention and one for its gradients")
    bottom = stack(s, [panel_rows, panel_registers, panel_backward, panel_times])
    end = key_row(
        s,
        bottom + 2,
        [
            (Q, "queries, read by their core"),
            (KV, "a block of keys and values, read by one, cast to both"),
            (S, "scores and what they give"),
            ("b", "added up in fp32"),
        ],
        [
            "The strips, the rows and the memory are the planner's for this call"
            " (docs/measure/plans.cpp).",
        ],
    )
    return s.finish(int(end + 8))


if __name__ == "__main__":
    write("attention", draw)
