"""docs/images/attention-{light,dark}.svg: one kernel for an attention and one for its
gradients: where a head's rows go, what stays in the registers, a core's memory in the
backward pass, the times. python docs/images/attention.py"""

import measured
from card import (
    BOX_X,
    RIGHT,
    code_rows,
    lines,
    panel_frame,
    write_panels,
)

LEFT = BOX_X + 14
END = RIGHT - 14
KERNEL = "src/komorebi_nn/kernels/attention/"
Q, KV, S = "l", "e", "m"  # queries, keys and values, scores and what they give
PLAN = measured.ATTENTION
STRIP = 14  # the strip shown
HEAD = 121  # a head it makes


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
    height = 316
    said = "softmax without the matrix: a score lives in the registers only"
    panel_frame(s, y, height, said, "attention/attend.hpp", S)
    # the registers
    top = y + 40
    s.rect(LEFT, top, 420, 104, "none", c[S][0], rx=6, sw=1.6, dash="5 3")
    s.text(LEFT + 10, top + 17, "registers, four fp32 tiles", 12, c[S][0], True)
    row = top + 32
    end = tiles(s, LEFT + 12, row, ["s", "s", "s"], S)
    s.text(LEFT + 12, row + 60, "s = scale · q kᵀ", 12)
    s.line(end + 4, row + 22, end + 66, row + 22, S)
    s.text(end + 35, row + 14, "in place", 12, c["mute"], anchor="middle")
    second = end + 70
    end = tiles(s, second, row, ["p", "p", "p"], S, 0)
    s.text(second, row + 60, "p = 2^(s − t)", 12)
    v = tiles(s, end + 14, row, ["t"], "k")
    s.text(v, row + 60, "t: largest s so far", 12, c["mute"], anchor="end")
    # the sums in L1
    x = LEFT + 484
    s.line(LEFT + 422, row + 22, x - 6, row + 22, S)
    s.text(LEFT + 453, row + 14, "× v, 1", 12, c["mute"], anchor="middle")
    s.text(LEFT + 453, row + 39, "by L1", 12, c["mute"], anchor="middle")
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
            KERNEL + "attend.hpp",
            (
                "const uint32_t seen = keys.seen(run_.first + run_.count);",
                True,
                "causal",
                "keys end at the diagonal",
            ),
            None,
            ("for (uint32_t at = low_; at < part.end; at = next_step(at), …", False),
            (
                "    const bool moves = !short_ && step != 0 && moved(part.row, …",
                True,
                "t moved",
                "the sums are scaled",
            ),
        ),
        limit=END,
    )
    ay = y + 278
    stored = PLAN["heads"] * 256 * 256 * 2
    s.text(LEFT, ay, "all scores of this call, had they been stored", 12, c["mute"])
    s.text(END, ay, f"{stored / 1e6:.0f} MB in DRAM", 12, None, True, anchor="end")
    s.rect(LEFT + 290, ay - 10, 380, 12, c["g"][0], rx=2)
    s.text(LEFT, ay + 22, "what a core keeps of a row instead", 12, c["mute"])
    s.text(END, ay + 22, "20 KB in L1", 12, c[S][0], True, anchor="end")
    s.rect(LEFT + 290, ay + 12, 1.5, 12, c[S][0], rx=0)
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
    s.text(gx - 50, gy + high / 2 + 12, f"{rows} rows", 12, c["mute"], anchor="end")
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
            (
                "ok = ok && weigh() && settled() && center();",
                True,
                "P and D",
            ),
            None,
            ("    add_rows();", False, "dq"),
            ("    add_keys(!turns.begins || clears, p_.keys);", False, "dk, dv"),
        ),
        limit=END,
    )
    # a core's memory, to scale
    top = y + 318
    spots = measured.SPOTS
    whole = spots[-1][1] + 16 * 2048
    scale = (END - LEFT) / whole
    names = {
        "rows": (Q, "q and g", "two turns"),
        "p": (S, "P, bf16", "5 x 8 tiles"),
        "d": (S, "D, bf16", "5 x 8 tiles"),
        "turned": (Q, "", ""),
        "dq": ("b", "dq", "fp32"),
        "sums": ("b", "dk, dv, fp32", "8 keys x 4"),
        "keys": (KV, "k and v", "two blocks"),
        "out": ("g", "", ""),
    }
    s.rect(LEFT, top, spots[0][1] * scale - 1.5, 40, c[Q][1], c[Q][0], rx=3)
    middle = LEFT + spots[0][1] * scale / 2
    s.text(middle, top + 17, "l, m", 12, None, True, anchor="middle")
    ends = [at for _, at in spots[1:]] + [whole]
    for (name, at), after in zip(spots, ends, strict=True):
        hue, title, size = names[name]
        px, w = LEFT + at * scale, (after - at) * scale
        s.rect(px, top, w - 1.5, 40, c[hue][1], c[hue][0], rx=3)
        s.text(px + w / 2, top + 17, title, 12, None, True, anchor="middle")
        s.text(px + w / 2, top + 33, size, 12, c["mute"], anchor="middle")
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
        "With fewer heads than cores a head's rows are shared out, and those cores "
        "add up"
        " dk and dv. Long keys take two commands.",
        12,
        c["mute"],
    )
    return height


def panel_times(s, y):
    """One kernel beside matmul, softmax and matmul, forward and backward."""
    c = s.c
    each = 58
    height = 76 + each * len(measured.ATTENTION_US) + 24 - 20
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
            part = max(room * one / more, 1.5)
            s.rect(x, ry + 4, part, 17, c[S][0], rx=2)
            s.text(x + part + 8, ry + 17, micro(one), 12, c[S][0], True)
            s.rect(x, ry + 25, room, 17, c["g"][1], rx=2)
            s.text(x + room + 8, ry + 38, micro(more), 12, c["mute"])
            s.text(x + room - 6, ry + 38, f"{more / one:.0f} x", 12, None, anchor="end")
    return height


def micro(us):
    """A time in us or ms."""
    return f"{us:.0f} µs" if us < 1000 else f"{us / 1000:.3g} ms"


FIGURES = {
    "attention-registers": (
        panel_registers,
        "Scores made, used and forgotten in the registers",
        [
            (Q, "queries"),
            (KV, "keys and values"),
            (S, "scores"),
            ("b", "added up in fp32"),
        ],
    ),
    "attention-backward": (
        panel_backward,
        "The gradients of an attention in one kernel",
        [
            (Q, "queries"),
            (KV, "keys and values"),
            (S, "scores and what they give"),
            ("b", "added up in fp32"),
        ],
    ),
    "attention-times": (
        panel_times,
        "The time of an attention as one kernel and as three calls",
        (),
    ),
}


if __name__ == "__main__":
    write_panels(FIGURES)
