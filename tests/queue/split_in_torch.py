"""Every kind of call with its input split over the cards along each of its dimensions
in turn, results and gradients against float64 on the CPU: ordinary shapes, a single
row, and a dimension of 1, whose split leaves all but one card nothing. Ends with 1 when
something is off. Without a card: KOMOREBI_NN_DEVICE=host. The check of a new kernel
over several cards belongs here: a line in ROWS or IMAGES."""

import argparse
import itertools
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

OF_ROWS = (6, 40, 70), (4, 1, 320), (1, 33, 64)
OF_IMAGES = (4, 32, 18, 20), (1, 32, 16, 16), (2, 8, 1, 40)
OF_HEADS = (4, 2, 70, 64), (2, 4, 1, 32), (1, 2, 64, 64)
MOST = {torch.bfloat16: 4e-2, torch.float32: 3e-5}  # of a result's norm


# ---- what a call takes besides x, by x's sizes: floats, and places as integers


def weights(*sizes):
    """Tensors whose sizes are numbers or, as strings, those of x's dims."""

    def drawn(x):
        return [
            torch.randn([x[int(n)] if isinstance(n, str) else n for n in size])
            for size in sizes
        ]

    return drawn


def nothing(_):
    return []


def alike(x):
    return [torch.randn(x)]


def keys(x):
    """k and v for the queries x: of one key alone q and k would have no gradient."""
    batch, heads, queries, deep = x
    return [torch.randn(batch, heads, max(queries, 37), deep) for _ in "kv"]


def places(dim, count=None):
    """Distinct places along a dim of x, a value for each."""

    def drawn(x):
        at = torch.rand(x).argsort(dim)
        at = at.narrow(dim, 0, min(count or x[dim], x[dim]))
        return [at, torch.randn(at.shape)]

    return drawn


def lines(dim, count):
    """Lines of x along a dim, some of them twice, and as many new ones."""

    def drawn(x):
        size = [*x[:dim], count, *x[dim + 1 :]]
        return [torch.randint(x[dim], (count,)), torch.randn(size)]

    return drawn


# ---- calls that need more than an expression


def largest(x, count):
    """topk, whose equal values lie on the cards as a stable sort leaves them."""
    if x.device.type != "cpu":
        return x.topk(min(count, x.shape[-1])).values
    return x.sort(stable=True, dim=-1, descending=True).values[..., :count]


def kept(x):
    """What a mask keeps, and where it lies."""
    at = x > 0.5
    return torch.cat([x[at], at.nonzero().flatten().to(x.dtype)])


def total_norm(x, y):
    """The norm of each tensor of a list, and of all."""
    each = [x, y, x[..., :5]]
    return torch.stack(
        [*torch._foreach_norm(each), torch.nn.utils.get_total_norm(each)]
    )


def attention(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=q.shape[2] > 1)


def solved(x, a, left):
    """Against a triangle of a's: at least 1 on the diagonal, the rest small."""
    a = a.tril(-1) / 64 + (1 + a.abs()).tril().triu()
    return torch.linalg.solve_triangular(a, x, upper=False, left=left)


def resized(x, mode):
    corners = {} if mode == "nearest" else {"align_corners": False}
    return F.interpolate(x, scale_factor=2, mode=mode, **corners)


# What it is, what it takes besides x, and the call.
ROWS = {
    "add, multiply": (alike, lambda x, y: x * y + x),
    "sin": (nothing, lambda x: x.sin()),
    "erfinv": (nothing, lambda x: (x / 8).erfinv()),
    "gelu": (nothing, F.gelu),
    "sum, first": (nothing, lambda x: x.sum(0)),
    "mean, second": (nothing, lambda x: x.mean(1)),
    "sum, last": (nothing, lambda x: x.sum(-1)),
    "amax, all but the first": (nothing, lambda x: x.amax((1, 2))),
    "var": (nothing, lambda x: x.var()),
    "norms of many": (alike, total_norm),
    "softmax, last": (nothing, lambda x: x.softmax(-1)),
    "softmax, first": (nothing, lambda x: x.softmax(0)),
    "log_softmax, second": (nothing, lambda x: x.log_softmax(1)),
    "layer norm": (
        weights("2", "2"),
        lambda x, w, b: F.layer_norm(x, w.shape, w, b),
    ),
    "rms norm": (weights("2"), lambda x, w: F.rms_norm(x, w.shape, w)),
    "linear": (weights((48, "2"), (48,)), F.linear),
    "matmul": (weights(("0", "2", 40)), lambda x, y: x @ y),
    "cumsum, first": (nothing, lambda x: x.cumsum(0)),
    "cumsum, last": (nothing, lambda x: x.cumsum(-1)),
    "cumprod": (nothing, lambda x: (1 + x / 64).cumprod(-1)),
    "cummax": (nothing, lambda x: x.cummax(1).values),
    "solve_triangular": (weights(("0", "1", "1")), lambda x, a: solved(x, a, True)),
    "solve_triangular, right": (
        weights(("0", "2", "2")),
        lambda x, a: solved(x, a, False),
    ),
    "sort, last": (nothing, lambda x: x.sort(stable=True, dim=-1).values),
    "sort, first": (nothing, lambda x: x.sort(stable=True, dim=0).values),
    "topk 5": (nothing, lambda x: largest(x, 5)),
    "nonzero": (nothing, kept),
    "gather, last": (places(2, 9), lambda x, at, v: x.gather(2, at) * v),
    "gather, first": (places(0), lambda x, at, v: x.gather(0, at) * v),
    "index_select": (lines(1, 50), lambda x, at, v: x.index_select(1, at) * v),
    "embedding": (
        lines(2, 90),
        lambda x, at, v: F.embedding(at, x.flatten(0, 1).mT),
    ),
    "scatter": (places(2, 9), lambda x, at, v: x.scatter(2, at, v)),
    "scatter_add": (places(1, 30), lambda x, at, v: x.scatter_add(1, at, v)),
    "index_add": (lines(0, 7), lambda x, at, v: x.index_add(0, at, v)),
    "index_add, last": (lines(2, 90), lambda x, at, v: x.index_add(2, at, v)),
    "cat, slice": (alike, lambda x, y: torch.cat([x[..., 1::2], y], -1)),
    "transpose, flip": (nothing, lambda x: x.mT.flip(0).contiguous()),
}
HEADS = {"attention": (keys, attention)}
IMAGES = {
    "conv": (
        weights((24, "1", 3, 3), (24,)),
        lambda x, w, b: F.conv2d(x, w, b, padding=1),
    ),
    "conv, stride 2": (
        weights((40, "1", 1, 3), (40,)),
        lambda x, w, b: F.conv2d(x, w, b, stride=(1, 2)),
    ),
    "conv, a group a channel": (
        weights(("1", 1, 3, 3)),
        lambda x, w: F.conv2d(x, w, padding=1, groups=len(w)),
    ),
    "conv, transposed": (
        weights(("1", 24, 2, 2), (24,)),
        lambda x, w, b: F.conv_transpose2d(x, w, b, stride=2),
    ),
    "average pool": (nothing, lambda x: F.avg_pool2d(x, 3, 2, 1)),
    "average of all": (nothing, lambda x: F.adaptive_avg_pool2d(x, 1)),
    "max pool": (nothing, lambda x: F.max_pool2d(x, 3, 2, 1)),
    "resize, nearest": (nothing, lambda x: resized(x, "nearest")),
    "resize, bilinear": (nothing, lambda x: resized(x, "bilinear")),
    "group norm": (
        weights("1", "1"),
        lambda x, w, b: F.group_norm(x, 4, w, b),
    ),
    "batch norm": (
        weights("1", "1"),
        lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True),
    ),
}
KINDS = (ROWS, OF_ROWS), (HEADS, OF_HEADS), (IMAGES, OF_IMAGES)


def results(call, given):
    """The call's result and the gradients of all its floats, for a cotangent that its
    shape alone decides."""
    given = [t.detach().requires_grad_(t.is_floating_point()) for t in given]
    y = call(*given)
    drawn = torch.Generator().manual_seed(y.numel())
    grad = torch.randn(y.shape, generator=drawn).to(y.device, y.dtype)
    floats = [t for t in given if t.requires_grad]
    grads = torch.autograd.grad(y, floats, grad, allow_unused=True)
    return [y.detach(), *(g for g in grads if g is not None)]


def placed(tensors, dim):
    """The tensors on tt, x split along `dim` and with it those of its sizes there."""
    x, out = tensors[0], []
    for t in tensors:
        there = t.to("tt")
        along = t.dim() == x.dim() and t.shape[dim] == x.shape[dim]
        out.append(komorebi_nn.shard(there, dim) if along else there)
    return out


def away(got, right):
    if got.shape != right.shape or not got.isfinite().all():
        return float("inf")
    return float((got.cpu().double() - right).norm() / right.norm().clamp_min(1e-9))


def cases():
    """(what, x's sizes, what else it takes, the call, dtype) of all."""
    for calls, shapes in KINDS:
        for (what, (others, call)), shape, dtype in itertools.product(
            calls.items(), shapes, MOST
        ):
            yield what, shape, others, call, dtype


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=2)
    parser.add_argument(
        "--part", default="1/1", help="I/N: every Nth case from the Ith"
    )
    parser.add_argument("--only", default="", help="the calls whose names have this")
    options = parser.parse_args()
    first, step = (int(n) for n in options.part.split("/"))
    komorebi_nn.mesh(range(options.cards), split_from=16)
    count = off = 0
    mine = itertools.islice(enumerate(cases()), first - 1, None, step)
    for seed, (what, shape, others, call, dtype) in mine:
        if options.only not in what:
            continue
        torch.manual_seed(seed)
        host = [
            t.to(dtype) if t.is_floating_point() else t
            for t in (torch.randn(shape), *others(shape))
        ]
        exact = [t.double() if t.is_floating_point() else t for t in host]
        right = results(call, exact)
        for dim in range(len(shape)):
            count += 1
            try:
                got = results(call, placed(host, dim))
                errors = [away(g, r) for g, r in zip(got, right, strict=True)]
                said = " ".join(f"{e:.1e}" for e in errors)
            except RuntimeError as error:
                errors, said = [float("inf")], str(error).splitlines()[0][:200]
            if not max(errors) < MOST[dtype]:
                off += 1
                print(f"{what} {shape} {dtype} split over {dim}: {said}", flush=True)
    print(f"{count} cases, {off} off; on the CPU {komorebi_nn.fallback_counts()}")
    komorebi_nn.close()
    return off > 0


if __name__ == "__main__":
    sys.exit(main())
