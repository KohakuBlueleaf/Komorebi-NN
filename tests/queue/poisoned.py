"""Every family of kernels at drawn shapes, with the cards' working memory as it is,
filled with NaN and filled with 1e30: a result whose bits depend on that was made of
memory nothing had written. Prints each such case, and those far from the CPU's.

    python tests/queue/poisoned.py [--only map] [--cases 40] [--seed 1] [--seconds 90]
    python tests/queue/poisoned.py --run nan SCRIPT [ARGUMENTS]   # any script, filled
"""

import argparse
import collections
import itertools
import math
import random
import runpy
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn

F32, BF16, I32 = torch.float32, torch.bfloat16, torch.int32
FILLS = {"nan": math.nan, "1e30": 1e30}
SIZES = (1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 40, 63, 64, 65, 77, 128, 200, 256, 300)
NUMBERS = itertools.count()
TAILS = ("silu", "gelu", "relu")  # nn::Tail's, from 1 on


def joined(call):
    """`call` compiled, by its own code object: dynamo makes at most eight of one."""
    code = call.__code__.replace(co_name=f"{call.__name__}_{next(NUMBERS)}")
    own = types.FunctionType(code, call.__globals__, None, None, call.__closure__)
    return torch.compile(own, backend="tt")


def shape(draw, rank, most=1 << 18, sizes=SIZES):
    """Sizes of `rank` dims, at most `most` elements."""
    while True:
        some = [draw.choice(sizes) for _ in range(rank)]
        if math.prod(some) <= most:
            return some


def floats(draw):
    return draw.choice((F32, BF16))


def values(sizes, dtype):
    if dtype == I32:
        return torch.randint(-1000, 1000, sizes, dtype=I32)
    return (torch.randn(sizes) * 1.5 + 0.25).to(dtype)


def with_gradients(call, *tensors):
    """The results of `call` and its gradients for the tensors, the cotangent drawn from
    the results' shape alone."""
    tensors = [t.detach().requires_grad_() for t in tensors]
    out = call(*tensors)
    drawn = torch.Generator().manual_seed(out.numel())
    given = torch.randn(out.shape, generator=drawn).to(out.dtype).to(out.device)
    return [out.detach(), *torch.autograd.grad(out, tensors, given)]


# ---- families: each gives (what it is, the inputs, a function of them) ----


def moves(draw):
    sizes = shape(draw, draw.choice((2, 3, 4)))
    dtype = draw.choice((F32, BF16, I32))
    x, rank = values(sizes, dtype), len(sizes)
    order = draw.sample(range(rank), rank)
    d, cut = draw.randrange(rank), draw.random()
    kind = draw.choice(("permute", "slice", "concat", "pad", "flip", "repeat", "cast"))
    first = int(cut * (sizes[d] - 1))
    call = {
        "permute": lambda x: x.permute(order).contiguous(),
        "slice": lambda x: x.narrow(d, first, sizes[d] - first).contiguous(),
        "concat": lambda x: torch.cat([x, x.narrow(d, 0, first + 1), x], d),
        "pad": lambda x: F.pad(x, (1, 2, 3, 0)),
        "flip": lambda x: x.flip(d),
        "repeat": lambda x: x.repeat([2] + [1] * (rank - 1)),
        "cast": lambda x: x.to(BF16 if dtype != BF16 else F32),
    }[kind]
    return f"{kind} {sizes} dim {d} {order}", [x], lambda x: [call(x)]


def maps(draw):
    sizes = shape(draw, draw.choice((1, 2, 3, 4)))
    dtype = draw.choice((F32, BF16, I32))
    other = [1 if draw.random() < 0.4 else n for n in sizes][draw.choice((0, 0, 1)) :]
    x, y = values(sizes, dtype), values(other, dtype)
    names = ("add", "mul", "maximum", "where") + (
        ("exp", "gelu", "atan2", "addcmul") if dtype != I32 else ()
    )
    kind = draw.choice(names)
    call = {
        "add": lambda x, y: x + y,
        "mul": lambda x, y: x * y,
        "maximum": torch.maximum,
        "where": lambda x, y: torch.where(x > y, x, y),
        "exp": lambda x, y: (x * 0.1).exp() - y,
        "gelu": lambda x, y: F.gelu(x) * y,
        "atan2": torch.atan2,
        "addcmul": lambda x, y: torch.addcmul(x, x, y),
    }[kind]
    return f"{kind} {sizes} with {other}", [x, y], lambda x, y: [call(x, y)]


def reductions(draw):
    most = draw.choice((1 << 18, 1 << 21))
    sizes = shape(draw, draw.choice((1, 2, 3, 4)), most, (*SIZES, 2000, 6435))
    dtype = floats(draw)
    dims = sorted(draw.sample(range(len(sizes)), draw.randint(1, len(sizes))))
    other = [1 if draw.random() < 0.4 else n for n in sizes]
    kinds = ("sum", "mean", "amax", "var", "norm", "norms", "argmax", *2 * ["composed"])
    kind = draw.choice(kinds)
    call = {
        "sum": lambda x, y: x.sum(dims),
        "mean": lambda x, y: x.mean(dims),
        "amax": lambda x, y: x.amax(dims),
        "var": lambda x, y: x.var(dims, correction=0),
        "norm": lambda x, y: torch.linalg.vector_norm(x, dim=dims),
        "norms": lambda x, y: torch.stack(
            torch._foreach_norm([x, y, x.transpose(0, -1), y[:1]])
        ),
        "composed": lambda x, y: ((x - y) * y * x).sum(dims),
        "argmax": lambda x, y: x.argmax(dims[0]),
    }[kind]
    what = f"{kind} {sizes} over {dims}, with {other}"
    return what, [values(sizes, dtype), values(other, dtype)], lambda x, y: [call(x, y)]


def products(draw):
    dtype, high, deep, wide = floats(draw), *shape(draw, 3, 1 << 20)
    batch = draw.choice(([], [2], [3]))
    a, b = values([*batch, high, deep], dtype), values([deep, wide], dtype)
    if draw.random() < 0.3:  # a sum with another tensor, by one call
        more = values([*batch, high, wide], draw.choice((F32, BF16)))

        def plus(a, b, more):
            if a.device.type != "cpu":
                return [komorebi_nn._C.matmul_plus(a, b, None, more, None)]
            return [a @ b + more]

        rows = draw.choice(([wide], [*batch, 1, wide]))
        gates = draw.choice(([], [values(rows, torch.bfloat16)]))
        if not gates:
            return f"matmul plus {list(a.shape)} {list(b.shape)}", [a, b, more], plus

        def gated(a, b, more, gate):
            if a.device.type != "cpu":
                return [komorebi_nn._C.product(a, b, None, more, scale=gate)]
            return [(a.float() @ b.float() * gate + more).to(a.dtype)]

        what = f"matmul gated {list(a.shape)} {list(b.shape)} {rows}"
        return what, [a, b, more, *gates], gated
    if draw.random() < 0.3:  # one that ends its result, with a second weight or not
        tail = draw.choice(("silu", "gelu", "relu"))
        both = [a, b, *draw.choice(([], [values([deep, wide], dtype)]))]

        def plain(a, b, *gate):
            end = getattr(torch.nn.functional, tail)
            return [(a @ b) * end(a @ gate[0]) if gate else end(a @ b)]

        on_card = joined(plain)

        def ended(a, *weights):
            return (plain if a.device.type == "cpu" else on_card)(a, *weights)

        what = f"matmul {list(a.shape)} {list(b.shape)}, {tail} of {len(both) - 1}"
        return what, both, ended
    return (
        f"matmul {list(a.shape)} {list(b.shape)}",
        [a, b],
        lambda a, b: with_gradients(torch.matmul, a, b),
    )


def linear_gradients(draw):
    """Of a linear with a bias or without, some under autocast."""
    dtype, rows, c, o = floats(draw), *shape(draw, 3, 1 << 20)
    x = values([*draw.choice(([], [2], [40])), rows, c], dtype)
    leaves = [x, values([o, c], dtype), *draw.choice(([], [values([o], dtype)]))]
    low = dtype == F32 and draw.random() < 0.5

    def call(*leaves):
        with torch.autocast("tt", BF16, enabled=low):
            return F.linear(*leaves)

    said = f"linear {list(x.shape)} to {o}, {len(leaves) - 1} weights"
    return (
        f"{said}{', autocast to bfloat16' * low}",
        leaves,
        lambda *leaves: with_gradients(call, *leaves),
    )


def convolutions(draw):
    dtype, channels, out = floats(draw), *shape(draw, 2, sizes=(1, 3, 16, 32, 40, 64))
    high, wide = shape(draw, 2, sizes=(7, 8, 15, 16, 32, 33))
    k, stride = draw.choice((1, 3)), draw.choice((1, 2))
    groups = draw.choice((1, 1, 7, 40, 64))
    if groups > 1:  # of few channels, so that tiles hold several
        channels, out = draw.choice((1, 2, 4)), draw.choice((1, 2, 4)) * groups
    x = values([2, channels * groups, high, wide], dtype)
    w = values([out, channels, k, k], dtype)
    if draw.random() < 0.3:
        size = [(n + k // 2 * 2 - k) // stride + 1 for n in (high, wide)]
        more = values([2, out, *size], draw.choice((F32, BF16)))

        def plus(x, w, more):
            if x.device.type != "cpu":
                how = [stride] * 2, [k // 2] * 2, [1, 1], groups
                return [komorebi_nn._C.conv_plus(x, w, None, more, *how, None)]
            return [F.conv2d(x, w, None, stride, k // 2, 1, groups) + more]

        said = f"conv2d plus {list(x.shape)} {list(w.shape)} groups {groups}"
        return said, [x, w, more], plus
    return (
        f"conv2d {list(x.shape)} {list(w.shape)} stride {stride} groups {groups}",
        [x, w],
        lambda x, w: with_gradients(
            lambda x, w: F.conv2d(x, w, None, stride, k // 2, 1, groups), x, w
        ),
    )


def convolution_gradients(draw):
    """Of 1 to 3 dimensions, the images channels last or first, some under autocast."""
    n, dtype = draw.choice((1, 2, 2, 3)), floats(draw)
    size = [
        draw.choice({1: SIZES, 2: (7, 8, 16, 32, 33), 3: (4, 8, 9)}[n])
        for _ in range(n)
    ]
    kernel = [draw.randint(1, min(3, s)) for s in size]
    stride = [draw.choice((1, 1, 2, 3)) for _ in size]
    pad = [draw.randint(0, k // 2) for k in kernel]
    dilation = [
        2 if k * 2 - 1 <= s and draw.random() < 0.3 else 1
        for k, s in zip(kernel, size, strict=True)
    ]
    groups = draw.choice((1, 1, 2, 32, 40))
    each = (1, 2, 4) if groups > 2 else (3, 32, 40, 64)
    channels, out = draw.choice(each), draw.choice(each) * groups
    x = values([draw.choice((1, 2, 5)), channels * groups, *size], dtype)
    w = values([out, channels, *kernel], dtype)
    if n > 1 and draw.random() < 0.7:
        x = x.to(memory_format={2: torch.channels_last, 3: torch.channels_last_3d}[n])
    conv = (F.conv1d, F.conv2d, F.conv3d)[n - 1]
    low = dtype == F32 and draw.random() < 0.5

    def call(x, w):
        with torch.autocast("tt", BF16, enabled=low):
            return conv(x, w, None, stride, pad, dilation, groups)

    said = f"{list(x.shape)} {list(w.shape)} stride {stride} dilation {dilation}"
    return (
        f"conv{n}d {said} groups {groups}{', autocast to bfloat16' * low}",
        [x, w],
        lambda x, w: with_gradients(call, x, w),
    )


def attentions(draw):
    kind = draw.choice(
        ("", "causal", "added mask", "bool mask", "dropout", "causal dropout")
        + ("shared heads", "long keys", "left padding", "right padding")
    )
    heads, rows, keys = draw.choice((1, 2, 5)), *shape(draw, 2, sizes=SIZES[3:])
    deep, shared = draw.choice((32, 40, 64)), heads
    if kind == "shared heads":
        heads, shared = 4, draw.choice((1, 2))
    if kind == "long keys":  # their gradients are taken a range of keys a command
        heads, shared, rows, keys, deep = 1, 1, draw.choice((33, 1500)), 1500, 64
    q = values([2, heads, rows, deep], BF16)
    k, v = (values([2, shared, keys, deep], BF16) for _ in "kv")
    given, seed = [q, k, v], draw.randrange(1 << 30)
    if kind.endswith("mask"):
        mask = values([rows, keys], BF16)
        if kind == "bool mask":
            mask = mask > 0
            mask[:, 0] = True  # a row that sees nothing is nan on the CPU
        given.append(mask)
    if kind.endswith("padding"):  # alike for all queries: a mask the movers read
        seen = torch.arange(keys) < torch.tensor(
            [[draw.randrange(1, keys + 1)] for _ in range(2)]
        )
        seen = seen.flip(-1) if kind == "left padding" else seen
        hidden = torch.zeros(seen.shape, dtype=BF16).masked_fill(~seen, -torch.inf)
        given.append(draw.choice((seen, hidden))[:, None, None])

    def attend(q, k, v, mask=None):
        dropout = 0.2 if "dropout" in kind else 0.0
        torch.manual_seed(seed)  # the same weights dropped with every filling
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            mask,
            dropout,
            is_causal="causal" in kind,
            enable_gqa=shared != heads,
        )

    def call(q, k, v, *mask):
        return with_gradients(lambda *three: attend(*three, *mask), q, k, v)

    what = f"attention {list(q.shape)} {keys} keys of {shared} heads {kind}"
    return what, given, call


def ended(x, groups, weight, tail):
    """A group norm and the activation behind it; on the cards one call."""
    if x.device.type != "cpu":
        number = 1 + TAILS.index(tail)
        return komorebi_nn._C.group_norm(x, groups, weight, weight, 1e-5, number)
    return getattr(F, tail)(F.group_norm(x, groups, weight, weight))


def norms(draw):
    dtype = floats(draw)
    kinds = ("layer", "layer", "layer", "rms", "group", "batch", "softmax", "tail")
    kind = draw.choice(kinds)
    if kind in ("group", "batch", "tail"):
        channels = draw.choice((8, 32, 64, 320))
        x = values([draw.choice((1, 2, 3)), channels, *shape(draw, 2, 1 << 12)], dtype)
        last = draw.random() < 0.5
        if last:
            x = x.permute(0, 2, 3, 1).contiguous()
        groups, tail = draw.choice((1, 4, 8)), draw.choice(TAILS)

        def call(x, w):
            x = x.permute(0, 3, 1, 2) if last else x
            if kind == "group":
                return F.group_norm(x, groups, w, w)
            return F.batch_norm(x, None, None, w, w, training=True)

        weight = values([channels], dtype)
        what = f"{kind}_norm {list(x.shape)} {'channels last ' * last}{groups} groups"
        if kind == "tail":

            def with_tail(x, w):
                x = x.permute(0, 3, 1, 2) if last else x
                return [ended(x, groups, w, tail)]

            return f"{what}, then {tail}", [x, weight], with_tail
        return what, [x, weight], lambda x, w: with_gradients(call, x, w)
    sizes = shape(draw, draw.choice((2, 3)), sizes=SIZES[1:])
    if draw.random() < 0.25:
        sizes[-2] = 1
    x, weight = values(sizes, dtype), values(sizes[-1:], dtype)
    call = {
        "layer": lambda x, w: F.layer_norm(x, sizes[-1:], w, w),
        "rms": lambda x, w: F.rms_norm(x, sizes[-1:], w, 1e-5),
        "softmax": lambda x, w: F.softmax(x, -1) * w,
    }[kind]
    what = f"{kind} {sizes}"
    return what, [x, weight], lambda x, w: with_gradients(call, x, w)


def scatters(draw):
    sizes = shape(draw, draw.choice((1, 2, 3)), 1 << 16)
    d, dtype = draw.randrange(len(sizes)), draw.choice((F32, BF16, I32))
    index = torch.randint(0, sizes[d], sizes)
    rows = torch.randint(0, sizes[d], [draw.choice(SIZES)])
    kind = draw.choice(("gather", "scatter_add", "index_select", "index_add"))
    call = {
        "gather": lambda x, i, r: x.gather(d, i),
        "scatter_add": lambda x, i, r: x.scatter_add(d, i, x),
        "index_select": lambda x, i, r: x.index_select(d, r),
        "index_add": lambda x, i, r: x.index_add(d, r, x.index_select(d, r)),
    }[kind]
    given = [values(sizes, dtype), index, rows]
    what = f"{kind} {sizes} dim {d}, {len(rows)} rows"
    return what, given, lambda *given: [call(*given)]


def sorts(draw):
    sizes = shape(draw, draw.choice((1, 2, 3)), 1 << 16)
    d, dtype = draw.randrange(len(sizes)), draw.choice((F32, BF16, I32))
    few, largest = draw.randint(1, sizes[d]), draw.random() < 0.5
    if draw.random() < 0.5:  # places of equal values may differ: values alone
        return (
            f"sort {sizes} dim {d}",
            [values(sizes, dtype)],
            lambda x: [x.sort(dim=d, stable=True).values],
        )
    what = f"topk {sizes} dim {d}, {few} {'largest' if largest else 'least'}"
    return what, [values(sizes, dtype)], lambda x: [x.topk(few, d, largest).values]


def long_topks(draw):
    """Lines of several runs, most of whose elements a core leaves unsorted."""
    sizes = [draw.randint(1, 9), draw.randint(1500, 60000)]
    few = draw.choice((1, 50, 200, 1000))
    x = values(sizes, draw.choice((F32, BF16)))

    def call(x):  # places of equal values may differ: what lies there
        most, places = x.topk(few)
        return [most, x.gather(-1, places)]

    return f"topk {sizes}, {few}", [x], call


def tile_topks(draw):
    """The few best of short bf16 rows in tiles, some of whose last tiles are partly
    padding."""
    lead = draw.choice(([], [2], [3]))
    sizes = [*lead, 32 * draw.randint(1, 40), draw.choice((40, 320, 333, 1280, 2000))]
    few, largest = draw.choice((1, 10, 32, 33, 50, 64)), draw.random() < 0.5
    few = min(few, sizes[-1] - 1)
    x = values(sizes, BF16)

    def call(x):  # places of equal values may differ: what lies there
        most, places = x.topk(few, -1, largest)
        return [most, x.gather(-1, places)]

    return f"topk {sizes}, {few} {'largest' if largest else 'least'}", [x], call


def scans(draw):
    sizes, dtype = shape(draw, draw.choice((1, 2, 3)), 1 << 16), floats(draw)
    d, kind = draw.randrange(len(sizes)), draw.choice(("cumsum", "cummax", "logcumsum"))
    call = {
        "cumsum": lambda x: [x.cumsum(d)],
        "cummax": lambda x: list(x.cummax(d)),
        "logcumsum": lambda x: [x.logcumsumexp(d)],
    }[kind]
    return f"{kind} {sizes} dim {d}", [values(sizes, dtype)], call


def tile_scans(draw):
    """Along either side of matrices of several tiles, in and out of either type."""
    lead = draw.choice(([], [3], [2, 5]))
    sizes = [*lead, draw.choice((40, 64, 200)), draw.choice((33, 96, 300))]
    dtype, made = floats(draw), floats(draw)
    d, kind = draw.choice((-1, -2)), draw.choice(("cumsum", "cumprod"))
    x = values(sizes, dtype)
    x = x if kind == "cumsum" else 1 + x / 64  # products that neither end nor overflow

    def call(x):  # the CPU's check stays in float64
        return [getattr(x, kind)(d, dtype=made if x.dtype == dtype else x.dtype)]

    return f"{kind} {sizes} dim {d} into {str(made)[6:]}", [x], call


def places(draw):
    sizes, dtype = shape(draw, draw.choice((1, 2, 3)), 1 << 16), draw.choice((F32, I32))
    x = values(sizes, dtype)
    return f"nonzero {sizes}", [x], lambda x: [(x > 0).nonzero()]


def solves(draw):
    """Triangular systems, in tiles of their own or not, lying as they are or turned."""
    lead = draw.choice(([], [3], [2, 5]))
    n, width = draw.choice((1, 30, 32, 50, 64, 100)), draw.choice((1, 33, 128, 200))
    dtype, upper, unit = floats(draw), draw.random() < 0.5, draw.random() < 0.5
    a = values([*lead, n, n], dtype) / 64 + torch.eye(n, dtype=dtype)
    turned = draw.random() < 0.5

    def call(a, b):
        a = a.mT if turned else a
        how = {"upper": upper, "unitriangular": unit}
        if a.device.type == "cpu":  # which has it for wider floats only
            wide = torch.promote_types(a.dtype, F32)
            x = torch.linalg.solve_triangular(a.to(wide), b.to(wide), **how)
            return [x.to(a.dtype)]
        return [torch.linalg.solve_triangular(a, b, **how)]

    what = f"solve_triangular {[*lead, n, width]}{' upper' * upper}{' unit' * unit}"
    return what + " turned" * turned, [a, values([*lead, n, width], dtype)], call


def pools(draw):
    sizes = [2, draw.choice((1, 3, 32, 40)), *shape(draw, 2, sizes=(8, 15, 16, 33, 64))]
    k, last = draw.choice((2, 3)), draw.random() < 0.5
    kind = draw.choice(("max_pool2d", "avg_pool2d"))
    x = values(sizes, floats(draw))
    x = x.permute(0, 2, 3, 1).contiguous() if last else x

    def call(x):
        x = x.permute(0, 3, 1, 2) if last else x
        return getattr(F, kind)(x, k, 2, k // 2)

    what = f"{kind} {sizes} window {k}{' channels last' * last}"
    if draw.random() < 0.5:  # the largest without their places
        return what, [x], lambda x: [call(x)]
    return what + " and its gradient", [x], lambda x: with_gradients(call, x)


def resizings(draw):
    sizes = [2, draw.choice((1, 3, 32, 40)), *shape(draw, 2, sizes=(8, 15, 16, 33, 64))]
    how = {"mode": draw.choice(("nearest", "nearest-exact", "bilinear", "bicubic"))}
    if how["mode"][:2] == "bi":
        how["align_corners"] = draw.random() < 0.5
    if draw.random() < 0.5:
        how["scale_factor"] = draw.choice((2, 3, 1.5, 0.7))
    else:
        how["size"] = shape(draw, 2, sizes=(1, 7, 32, 50))
    x = values(sizes, floats(draw))

    def call(x):
        return F.interpolate(x, **how)

    return f"interpolate {sizes} {how}", [x], lambda x: with_gradients(call, x)


def shuffles(draw):
    """An image made of several: a transposed convolution, pixel_shuffle and back."""
    side = draw.choice((2, 2, 3, 4))
    size = shape(draw, 2, sizes=(1, 7, 16, 32, 50))
    if draw.random() < 0.3:
        x = values([2, 32 * draw.choice((1, 2)) * side**2, *size], BF16)

        def there_and_back(x):
            y = F.pixel_shuffle(x, side)
            return [y, F.pixel_unshuffle(y * 1, side)]

        return f"pixel_shuffle {list(x.shape)} by {side}", [x], there_and_back
    groups, k = draw.choice((1, 1, 2, 32)), draw.randint(1, 5)
    inner, outer = (1, 1) if groups == 32 else (draw.choice((32, 40)), 32)
    x = values([2, inner * groups, *size], BF16)
    w = values([inner * groups, outer, k, k], BF16)
    bias = [values([outer * groups], BF16)] * draw.choice((0, 1))
    more = draw.randint(max(0, side - k), side - 1) if k < side else 0

    def call(x, w, *bias):
        return F.conv_transpose2d(x, w, *(bias or [None]), side, 0, more, groups)

    what = f"conv_transpose2d {list(x.shape)} {list(w.shape)} stride {side} + {more}"
    given = [x, w, *bias]
    return what + f" groups {groups}", given, lambda *all: with_gradients(call, *all)


def updates(draw):
    """An optimizer's step: maps written in place, many at once."""
    model = nn.Linear(*shape(draw, 2, sizes=SIZES[3:]))
    given = [p.detach() for p in model.parameters()]

    def call(*weights):
        weights = [w.clone().requires_grad_() for w in weights]
        optimizer = torch.optim.AdamW(weights, lr=1e-2)
        for _ in range(2):
            for w in weights:
                w.grad = w.detach() * 0.5 + 0.1
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
        return [w.detach() for w in weights]

    return f"AdamW {[list(w.shape) for w in given]}", given, call


FAMILIES = {
    "move": moves,
    "map": maps,
    "reduce": reductions,
    "product": products,
    "linear gradients": linear_gradients,
    "convolution": convolutions,
    "conv gradients": convolution_gradients,
    "attention": attentions,
    "norm": norms,
    "scatter": scatters,
    "sort": sorts,
    "long topk": long_topks,
    "tile topk": tile_topks,
    "scan": scans,
    "tile scan": tile_scans,
    "nonzero": places,
    "solve": solves,
    "pool": pools,
    "resize": resizings,
    "shuffle": shuffles,
    "optimizer": updates,
}


def bits(tensor):
    """The bits of a result, brought to the CPU."""
    kind = {4: torch.int32, 2: torch.int16}.get(tensor.element_size())
    return tensor if kind is None else tensor.view(kind)


def away(got, right):
    """The largest error against the largest value."""
    if got.shape != right.shape:
        return math.inf
    if not got.numel():
        return 0.0
    got, right = got.double(), right.double()
    if not torch.equal(got.isfinite(), right.isfinite()):
        return math.inf
    got, right = got.nan_to_num(0, 0, 0), right.nan_to_num(0, 0, 0)
    return float((got - right).abs().max() / right.abs().max().clamp_min(1e-30))


def look(family, number, seed):
    """One case: (its name, the results that depend on the filling and by how much,
    the largest error against the CPU, 0 if a CPU's in the same dtype is like it)."""
    draw = random.Random(f"{family} {number} {seed}")
    torch.manual_seed(draw.randrange(1 << 30))
    what, given, call = FAMILIES[family](draw)
    what = f"{what} {str(given[0].dtype)[6:]}"
    there = [t.to("tt") for t in given]
    seen = {}
    for name, value in {"as it is": None, **FILLS}.items():
        komorebi_nn.poison(value)
        try:
            seen[name] = [t.cpu() for t in call(*there)]
        finally:
            komorebi_nn.poison(None)
    differ = []
    for i, results in enumerate(zip(*seen.values(), strict=True)):
        first = results[0]
        for name, other in zip(FILLS, results[1:], strict=True):
            if first.shape != other.shape or not torch.equal(bits(first), bits(other)):
                differ.append(f"result {i} with {name} {away(other, first):.0e} off")
    if "dropout" in what:  # the CPU draws other numbers
        return what, differ, 0.0
    right = call(*(t.double() if t.is_floating_point() else t for t in given))
    error = max(away(a, b) for a, b in zip(seen["as it is"], right, strict=True))
    # terms that cancel leave a small sum with the error of large ones, on a CPU as well
    alike = max(away(a, b) for a, b in zip(call(*given), right, strict=True))
    return what, differ, error if error > 2 * alike else 0.0


def main():
    """Draws the cases of each family; exits 1 where a result depends on the filling."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default="", help="families whose names have this")
    parser.add_argument("--cases", type=int, default=40, help="of each family")
    parser.add_argument("--first", type=int, default=0, help="the first case's number")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--run", nargs=argparse.REMAINDER, metavar=("FILL", "SCRIPT"))
    asked = parser.parse_args()
    if asked.run:
        fill, script, *arguments = asked.run
        komorebi_nn.poison(float(fill))
        sys.argv = [script, *arguments]
        sys.path.insert(0, str(Path(script).resolve().parent))  # as python does
        runpy.run_path(script, run_name="__main__")
        return 0
    began, count = time.monotonic(), collections.Counter()
    found, far, failed = collections.Counter(), collections.Counter(), []
    names = [name for name in FAMILIES if asked.only in name]
    if not names:
        parser.error(f"no family has {asked.only!r} in its name: {', '.join(FAMILIES)}")
    for number in range(asked.first, asked.first + asked.cases):  # of all in turn
        for family in names:
            if time.monotonic() - began > asked.seconds:
                break
            count[family] += 1
            try:
                what, differ, error = look(family, number, asked.seed)
            except Exception as problem:
                failed.append(f"{family} {number}: {type(problem).__name__}: {problem}")
                continue
            if differ:
                found[family] += 1
                print(f"READ UNWRITTEN {family} {number}: {what}: {'; '.join(differ)}")
            bound = 2**-4 if "bfloat16" in what else 2**-10
            if error > bound:
                far[family] += 1
                print(f"far from the CPU {family} {number}: {what}: {error:.0e}")
            sys.stdout.flush()
    for line in failed:
        print("FAILED", line.splitlines()[0][:300])
    for family in names:
        print(
            f"{family}: {count[family]} cases, {found[family]} depend on the filling, "
            f"{far[family]} far from the CPU"
        )
    komorebi_nn.close()
    return 1 if found or failed else 0


if __name__ == "__main__":
    sys.exit(main())
