"""Normalisations and pools by how their input lies in memory, with their gradients,
against float64 on the CPU: images from a convolution, from the host, turned, cut, of
3 and of 5 dims; rows in order, with two dims exchanged, cut, of matrices a few rows
high, heads. The gradient lies as the input, or in order. Ends with 1 when something
is off. Without a card: KOMOREBI_NN_DEVICE=host."""

import argparse
import itertools
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

IMAGES = (
    (2, 64, 32, 32),
    (4, 80, 64, 64),
    (8, 3, 32, 32),
    (3, 8, 17, 23),
    (2, 16, 28, 28),
    (5, 32, 7, 7),
)
# larger and odd ones, for the pools
POOLED = ((2, 3, 225, 224), (1, 64, 95, 224), (1, 4, 511, 96))

# whether x's gradient is asked for, and whether y's lies as x does
ASKED = (True, True), (True, False), (False, False)
ROWS = (
    (32, 64, 512),
    (3, 100, 96),
    (40, 4, 768),
    (1, 1, 1024),
    (2, 1, 96),
    (2, 17, 100),
    (1, 1, 256),
    (2, 2, 4096),
)


def rows(shape, dtype):
    """What it is, and rows of the shape that lie so."""
    n, s, w = shape

    def host(*sizes):
        return torch.randn(sizes, dtype=dtype).to("tt")

    yield "in order", host(n, s, w)
    yield "exchanged", host(s, n, w).transpose(0, 1)
    yield "a sum of exchanged", host(s, n, w).transpose(0, 1) + 1
    yield "a product's", host(n * s, w).view(n, s, w)
    yield "half the columns", host(n, s, 2 * w)[..., w:]
    yield "rows cut", host(n, s + 32, w)[:, 16:-16]
    yield "the last matrices", host(2 * n, s, w)[n:]
    yield "turned", host(n, w, s).transpose(1, 2)
    yield "4 dims", host(s, 2, n, w).permute(2, 1, 0, 3)
    if w > 1024:
        return
    # heads side by side in a projection's lines: q of a q, k, v; of a projection of
    # its own, before the heads are turned; each head's k; a part of the tokens
    yield "q's heads", host(2, s, 9 * w).view(2, s, 3, 3, w).permute(2, 0, 3, 1, 4)[1]
    yield "tokens' heads", host(2, s, 3 * w).view(2, s, 3, w)
    yield "one of each head", host(2, s, 9 * w).view(2, s, 3, 3, w)[..., 1, :]
    yield "heads of a slice", host(s + 32, 3 * w)[32:].view(s, 3, w).transpose(0, 1)
    yield "heads of rows cut", host(s + 9, 3 * w)[9:].view(s, 3, w).transpose(0, 1)


def layouts(shape, dtype):
    """What it is, and an image of the shape that lies so."""
    n, c, h, w = shape

    def host(*sizes):
        return torch.randn(sizes, dtype=dtype).to("tt")

    def made(*sizes):  # as a convolution leaves it
        planes = sizes[2:]
        return host(sizes[0], *planes, sizes[1]).movedim(-1, 1) * 1.5

    yield "from a convolution", made(n, c, h, w)
    yield "from the host", host(n, c, h, w)
    yield "sum of the host's", host(n, c, h, w) + 1
    yield "tokens", host(n, h * w, c).transpose(1, 2).reshape(shape)
    yield "host's, turned", host(n, c, w, h).transpose(2, 3)
    yield "convolution's, turned", made(n, c, w, h).transpose(2, 3)
    yield "convolution's, half its channels", made(n, 2 * c, h, w)[:, c:]
    yield "convolution's, rows cut", made(n, c, h + 32, w)[:, :, 16:-16]
    yield "convolution's, columns cut", made(n, c, h, w + 32)[..., 16:-16]
    yield "host's, half its channels", host(n, 2 * c, h, w)[:, :c]
    yield "host's, columns cut", host(n, c, h, w + 32)[..., 16:-16]
    yield "host's, the last images", host(2 * n, c, h, w)[n:]
    yield "3 dims, the host's", host(n, c, h * w)
    yield "3 dims, tokens", host(n, h * w, c).transpose(1, 2)
    yield "5 dims, the host's", host(n, c, 3, h, w)
    yield "5 dims, a convolution's", made(n, c, 3, h, w)
    frames = made(3 * n, c, h, w).view(n, 3, c, h, w)
    yield "5 dims, images as frames", frames.transpose(1, 2)


def groups_of(channels):
    return channels // 4 if channels % 4 == 0 else channels


def spread(x, w, b, dims):
    """A layer norm over the last dims, with a weight an element."""
    sizes = x.shape[-dims:]
    count = sizes.numel()
    w, b = (t.repeat(count // len(t) + 1)[:count].view(sizes) for t in (w, b))
    return F.layer_norm(x, sizes, w * 1.5, b)


def square(w, b):
    """A matrix with w on its diagonal, whose gradient is then no sum of many terms
    that cancel; what is beside it is small, for a row's sum of it cancels too."""
    apart = w.detach().outer(b.detach()) / len(w) ** 0.5
    return apart + 4 * torch.diag(torch.ones_like(w)) + torch.diag(w)


def pooled(kind, x, w, b):
    """A pool that keeps the sizes, scaled by channels."""
    dims = x.dim() - 2
    y = getattr(F, f"{kind}_pool{dims}d")(x, 3, 1, 1)
    return y * w.view(-1, *[1] * dims) + b.view(-1, *[1] * dims)


OF_ROWS = {
    "layer": lambda x, w, b, kept: F.layer_norm(x, x.shape[-1:], w, b),
    "layer, bare": lambda x, w, b, kept: F.layer_norm(x, x.shape[-1:]) + 0 * w * b,
    "rms": lambda x, w, b, kept: F.rms_norm(x, x.shape[-1:], w, 1e-6) + 0 * b,
    "gelu": lambda x, w, b, kept: F.gelu(x) * w + b,
    "linear": lambda x, w, b, kept: F.linear(x, square(w, b), b),
}
OF_IMAGES = {
    "group": lambda x, w, b, kept: F.group_norm(x, groups_of(len(w)), w, b),
    "batch": lambda x, w, b, kept: F.batch_norm(x, *kept, w, b, training=True),
    "batch, not training": lambda x, w, b, kept: F.batch_norm(x, *kept, w, b),
    "instance": lambda x, w, b, kept: F.instance_norm(x, weight=w, bias=b),
    "instance, kept": lambda x, w, b, kept: F.instance_norm(x, *kept, w, b),
    "layer, all but the first": lambda x, w, b, kept: spread(x, w, b, x.dim() - 1),
    "layer, the last two": lambda x, w, b, kept: spread(x, w, b, 2),
}
POOLS = {
    "largest of 3": lambda x, w, b, kept: pooled("max", x, w, b),
    "average of 3": lambda x, w, b, kept: pooled("avg", x, w, b),
}


def results(call, x, weights, grad, of_x):
    """y, the gradients of x (if asked) and the weights, the kept statistics."""
    x = x.detach().requires_grad_(of_x)
    weights = [w.detach().requires_grad_() for w in weights]
    kind = x.dtype if x.dtype == torch.float64 else torch.float32
    kept = [torch.full((x.shape[1],), v, dtype=kind, device=x.device) for v in (0.5, 2)]
    y = call(x, *weights, kept)
    return [y, *torch.autograd.grad(y, [x] * of_x + weights, grad), *kept]


def away(got, right):
    """The largest error against the largest value."""
    got, right = got.detach(), right.detach()
    if got.shape != right.shape or not got.isfinite().all():
        return float("inf")
    return float(
        (got.cpu().double() - right).abs().max() / right.abs().max().clamp(1e-9)
    )


def look(call, x, channels, of_x, beside):
    """The errors of the results, and what they may be."""
    weights = [torch.randn(channels, dtype=x.dtype) for _ in range(2)]
    grad = torch.randn(x.shape, dtype=x.dtype)
    there = grad.to("tt")
    if beside:  # as x lies
        there = torch.zeros_like(x) + there
    got = results(call, x, [w.to("tt") for w in weights], there, of_x)
    exact = [w.double() for w in weights]
    right = results(call, x.cpu().double(), exact, grad.double(), of_x)
    return [away(g, r) for g, r in zip(got, right, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--only", choices=("images", "rows", "pools"))
    parser.add_argument(
        "--part",
        default="1/1",
        help="I/N: every Nth shape and type of each kind from the Ith on",
    )
    options = parser.parse_args()
    first, step = (int(n) for n in options.part.split("/"))
    if not 1 <= first <= step:
        parser.error("--part takes I/N with I from 1 to N")
    komorebi_nn.mesh(range(options.cards), split_from=16)
    torch.manual_seed(5)
    parts = {
        "images": (IMAGES, layouts, OF_IMAGES, 1),
        "pools": (IMAGES + POOLED, layouts, POOLS, 1),
        "rows": (ROWS, rows, OF_ROWS, -1),
    }
    cases = off = 0
    for part, (shapes, lies, calls, channels) in parts.items():
        if options.only not in (None, part):
            continue
        inputs = itertools.product(shapes, (torch.bfloat16, torch.float32))
        for shape, dtype in itertools.islice(inputs, first - 1, None, step):
            most = 3e-2 if dtype == torch.bfloat16 else 2e-5
            for name, x in lies(shape, dtype):
                for what, (of_x, beside) in itertools.product(calls, ASKED):
                    errors = look(calls[what], x, x.shape[channels], of_x, beside)
                    cases += 1
                    if max(errors) > most:
                        off += 1
                        said = " ".join(f"{e:.1e}" for e in errors)
                        print(f"{what}, {name}, {list(x.shape)} {dtype}: {said}")
    print(f"{cases} cases, {off} off")
    komorebi_nn.close()
    return off > 0


if __name__ == "__main__":
    sys.exit(main())
