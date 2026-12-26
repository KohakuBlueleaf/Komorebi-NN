"""Views that fold a product's result otherwise, 1024 x w seen as [n, 64, w] and the like,
against float64 on the CPU: read by calls of each family, and written in part. Their tiles
are the storage's own only where both heights are whole tiles and the view begins at one.
Ends with 1 when something is off. Without a card: KOMOREBI_NN_DEVICE=host."""

import argparse
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

ROWS = 1024


def views(made, width):
    """What it is, and the view of [1024, width]."""
    yield "whole planes", made.view(-1, 64, width)
    yield "planes of 32", made.view(-1, 32, width)
    yield "inside", made[32:288].view(4, 64, width)
    yield "inside, off a tile", made[16:272].view(4, 64, width)
    yield "the end", made[ROWS - 96 :].view(1, 96, width)
    yield "height 48", made[:384].view(8, 48, width)
    yield "height 100", made[:400].view(4, 100, width)
    yield "four dims", made[64:576].view(2, 4, 64, width)


def norm_gradient(x):
    x = x.detach().requires_grad_()
    weights = torch.arange(1, x.shape[-1] + 1, device=x.device)
    y = F.layer_norm(x, x.shape[-1:])
    return torch.autograd.grad((y.pow(2) * 0.5 * weights).sum(), x)[0]


CALLS = {
    "layer_norm": lambda x: F.layer_norm(x, x.shape[-1:]),
    "its gradient": norm_gradient,
    "softmax": lambda x: x.softmax(-1),
    "log_softmax": lambda x: x.log_softmax(-1),
    "gelu": F.gelu,
    "add": lambda x: x + x,
    "a sum of planes": lambda x: x.sum(0),
    "a sum of rows": lambda x: x.sum(-1),
    "a sum of columns": lambda x: x.sum(-2),
    "transpose": lambda x: x.transpose(-1, -2).contiguous(),
}


def away(got, right):
    right = right.double()
    return float((got.cpu().double() - right).norm() / right.norm())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    options = parser.parse_args()
    komorebi_nn.mesh(range(options.cards))
    torch.manual_seed(5)
    worst, cases, off = {}, 0, 0
    for width in (256, 100, 1024):
        for dtype, most in ((torch.bfloat16, 2e-2), (torch.float32, 3e-3)):
            left = torch.randn(ROWS, 64, dtype=dtype).to("tt")
            made = left @ torch.randn(64, width, dtype=dtype).to("tt")
            host = made.cpu()
            pairs = list(zip(views(made, width), views(host, width)))
            found = [
                (what, name, away(call(x), call(right.double())))
                for (what, x), (_, right) in pairs
                for name, call in CALLS.items()
            ]
            for k, ((what, x), (_, right)) in enumerate(pairs):
                x.mul_(1.5 + k)
                right.copy_(right * (1.5 + k))
                found.append((what, "written", away(made, host)))
                made.copy_(host.to("tt"))
            for what, name, error in found:
                cases += 1
                worst[name] = max(worst.get(name, 0.0), error)
                if not error < most:
                    off += 1
                    print(f"{width} {dtype} {what}, {name}: {error:.1e}")
    print(f"{cases} cases, {off} off;", {k: f"{v:.0e}" for k, v in worst.items()})
    komorebi_nn.close()
    sys.exit(off > 0)


if __name__ == "__main__":
    main()
