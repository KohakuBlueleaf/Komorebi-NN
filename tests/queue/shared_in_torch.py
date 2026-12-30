"""What several cards add up, against float64 on the CPU: the gradients of weights
whose terms are one a card, once and added to a gradient already there, and reductions
over the dimension that the cards split. Ends with 1 when something is off. Without a
card: KOMOREBI_NN_DEVICE=host."""

import argparse
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

LINEAR = ((64, 512), 256), ((8, 64, 512), 1000), ((48, 1, 320), 32), ((33, 7, 96), 64)
CONVOLUTIONS = (  # x, the weight, how
    ((16, 32, 16, 16), (64, 32, 3, 3), {"padding": 1}),
    ((16, 64, 32, 32), (64, 64, 1, 1), {}),
    ((17, 32, 28, 28), (48, 32, 3, 3), {"stride": 2, "padding": 1}),
    ((16, 64, 16, 16), (64, 1, 3, 3), {"padding": 1, "groups": 64}),
    ((16, 8, 32, 32), (128, 8, 4, 4), {"stride": 4}),
    ((16, 32, 40), (64, 32, 3), {"padding": 1}),
)
ROWS = (  # x, how many of its last dims a layer norm is over
    ((32, 64, 512), 1),
    ((64, 512), 1),
    ((40, 4, 768), 1),
    ((16, 64, 512), 2),
    ((2, 64, 1024), 1),
    ((64, 32), 1),
    ((64, 40), 1),
)
IMAGE, TOKENS = (16, 64, 16, 16), (32, 64, 512)
SUMMED = (
    (64, 512),
    TOKENS,
    (33, 100, 70),
    IMAGE,
    (4096, 32),
    (17, 1, 1024),
)
REDUCTIONS = {
    "sum": lambda x, dims: x.sum(dims),
    "mean, kept": lambda x, dims: x.mean(dims, True),
    "amax": lambda x, dims: x.amax(dims),
    "var": lambda x, dims: x.var(dims),
    "sum of squares": lambda x, dims: (x * x).sum(dims),
}


def convolution(x, w, b, how):
    return (F.conv1d if x.dim() == 3 else F.conv2d)(x, w, b, **how)


def tied(x, w, m):
    """One vector as the weight and the bias of two norms: four terms of one sum."""
    y = F.linear(F.layer_norm(x, w.shape, w, w), m)
    return F.layer_norm(y, w.shape, w, w)


def several(x, matrix, bias, scale, w, b):
    """Five small sums of three shapes, added together: packed side by side, one that
    took another number of pages than its terms would move all behind it."""
    return F.layer_norm(F.linear(x, matrix, bias), w.shape, w, b) * scale


def calls():
    """What it is, x's shape, the weights' shapes and call(x, *weights)."""
    for x, out in LINEAR:
        yield f"linear {x} to {out}", x, ((out, x[-1]), (out,)), F.linear
    yield "linear to one", (64, 512), ((1, 512), (1,)), F.linear
    for x, w, how in CONVOLUTIONS:
        yield (
            f"conv {x} by {w} {how}",
            x,
            (w, w[:1]),
            lambda x, w, b, how=how: convolution(x, w, b, how),
        )
    yield (
        "conv, transposed",
        (16, 32, 16, 16),
        ((32, 24, 2, 2), (24,)),
        lambda x, w, b: F.conv_transpose2d(x, w, b, stride=2),
    )
    channels = (64,), (64,)
    for groups in (1, 8, 64):
        yield (
            f"group norm of {groups}",
            IMAGE,
            channels,
            lambda x, w, b, groups=groups: F.group_norm(x, groups, w, b),
        )
    yield (
        "instance norm",
        IMAGE,
        channels,
        lambda x, w, b: F.instance_norm(x, weight=w, bias=b),
    )
    for x in (IMAGE, (256, 512)):
        yield (
            f"batch norm {x}",
            x,
            (x[1:2], x[1:2]),
            lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True),
        )
    for x, dims in ROWS:
        yield (
            f"layer norm {x} over {dims}",
            x,
            (x[-dims:], x[-dims:]),
            lambda x, w, b: F.layer_norm(x, w.shape, w, b),
        )
    row = (512,), (512,)
    yield "rms norm", TOKENS, row, lambda x, w, b: F.rms_norm(x, w.shape, w) + b
    yield "two norms, tied", (32, 64, 256), ((256,), (256, 256)), tied
    small = ((64, 48), (64,), (64, 1), (64,), (64,))
    yield "several small sums", (32, 64, 48), small, several
    for w, b in (row, ((1, 1, 512), (1, 64, 1)), ((1,), ())):
        yield f"x * {w} + {b}", TOKENS, (w, b), lambda x, w, b: x * w + b
    prelu = (64,), (64, 1, 1)
    yield "prelu", IMAGE, prelu, lambda x, w, b: F.prelu(x, w) + b


def away(got, right):
    if got.shape != right.shape or not got.isfinite().all():
        return float("inf")
    return float((got.cpu().double() - right).norm() / right.norm().clamp_min(1e-12))


def gradients(call, x, weights, grad, times):
    """The weights' gradients after `times` backward passes, none read in between."""
    weights = [w.detach().requires_grad_() for w in weights]
    for _ in range(times):
        call(x, *weights).backward(grad)
    return [w.grad for w in weights]


def of_weights(dtype):
    """(what, its error) of every gradient."""
    for what, shape, sizes, call in calls():
        x = torch.randn(shape, dtype=dtype)
        weights = [torch.randn(size, dtype=dtype) for size in sizes]
        exact = [w.double() for w in weights]
        grad = torch.randn(call(x.double(), *exact).shape, dtype=dtype)
        there = [w.to("tt") for w in weights]
        for times in (1, 2):
            got = gradients(call, x.to("tt"), there, grad.to("tt"), times)
            right = gradients(call, x.double(), exact, grad.double(), times)
            for i, (g, r) in enumerate(zip(got, right, strict=True), 1):
                yield f"{what}, weight {i}, {times} times", away(g, r)


def of_reductions(dtype):
    """(what, its error) of every reduction."""
    for shape in SUMMED:
        x = torch.randn(shape, dtype=dtype) + 0.5
        there = x.to("tt")
        for dims in ((0,), (0, 1), (1,), tuple(range(len(shape)))):
            for what, call in REDUCTIONS.items():
                right = call(x.double(), dims)
                if right.isfinite().all():  # not the variance of one value
                    yield (
                        f"{what} of {shape} over {dims}",
                        away(call(there, dims), right),
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=2)
    options = parser.parse_args()
    komorebi_nn.mesh(range(options.cards), split_from=16)
    torch.manual_seed(3)
    cases = off = 0
    for dtype, most in ((torch.bfloat16, 4e-2), (torch.float32, 2e-5)):
        for found in (of_weights(dtype), of_reductions(dtype)):
            for what, error in found:
                cases += 1
                if not error < most:
                    off += 1
                    print(f"{what} {dtype}: {error:.1e}")
    print(f"{cases} results, {off} off")
    komorebi_nn.close()
    return off > 0


if __name__ == "__main__":
    sys.exit(main())
