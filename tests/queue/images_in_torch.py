"""Group, batch and instance norms of an image by how it lies in memory, with their
gradients, against float64 on the CPU: from a convolution, from the host, turned, cut, of 3
and of 5 dims. Ends with 1 when something is off. Without a card: KOMOREBI_NN_DEVICE=host."""

import argparse
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

SHAPES = (2, 64, 32, 32), (8, 3, 32, 32), (3, 8, 17, 23), (2, 16, 28, 28), (5, 32, 7, 7)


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


def groups_of(channels):
    return channels // 4 if channels % 4 == 0 else channels


CALLS = {
    "group": lambda x, w, b, kept: F.group_norm(x, groups_of(len(w)), w, b),
    "batch": lambda x, w, b, kept: F.batch_norm(x, *kept, w, b, training=True),
    "instance": lambda x, w, b, kept: F.instance_norm(x, weight=w, bias=b),
    "instance, kept": lambda x, w, b, kept: F.instance_norm(x, *kept, w, b),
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
    return float((got.cpu().double() - right).abs().max() / right.abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    options = parser.parse_args()
    komorebi_nn.mesh(range(options.cards), split_from=16)
    torch.manual_seed(5)
    cases = off = 0
    for dtype, most in ((torch.bfloat16, 3e-2), (torch.float32, 2e-5)):
        for name, x in (pair for shape in SHAPES for pair in layouts(shape, dtype)):
            on_cpu = x.cpu()
            weights = [torch.randn(x.shape[1], dtype=dtype) for _ in range(2)]
            grad = torch.randn(x.shape, dtype=dtype)
            for (what, call), of_x in ((c, a) for c in CALLS.items() for a in (True, False)):
                there = [w.to("tt") for w in weights]
                got = results(call, x, there, grad.to("tt"), of_x)
                exact = [w.double() for w in weights]
                right = results(call, on_cpu.double(), exact, grad.double(), of_x)
                errors = [away(g, r) for g, r in zip(got, right)]
                cases += 1
                if max(errors) > most:
                    off += 1
                    said = " ".join(f"{e:.1e}" for e in errors)
                    print(f"{what} norm, {name}, {list(x.shape)} {dtype}: {said}")
    print(f"{cases} cases, {off} off")
    komorebi_nn.close()
    return off > 0


if __name__ == "__main__":
    sys.exit(main())
