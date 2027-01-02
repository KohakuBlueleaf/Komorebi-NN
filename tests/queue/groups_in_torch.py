"""Convolutions of groups, average pools and their gradients on the cards against the
CPU, one image and more, by how the images lie. Every tensor is split over the cards:
one image goes by its channels, and a card then has some of the groups."""

import argparse
import sys
import time

import torch
import torch.nn.functional as F

import komorebi_nn

IMAGES = (
    (1, 64, 52, 25),
    (2, 64, 24, 24),
    (1, 96, 16, 16),
    (1, 128, 20, 12),
    (1, 320, 20, 28),
    (3, 48, 12, 12),
    (1, 40, 9, 14),
)
WINDOWS = ((3, 1, 1), (2, 2, 0), (3, 2, 1), (1, 1, 0))  # taps, stride, padding
ERROR = {torch.float32: 1e-3, torch.bfloat16: 5e-2}


def cases(channels):
    """(what it is, the weight's shape or None, the call)."""
    for k, stride, pad in WINDOWS:
        yield (
            f"average {k}/{stride}",
            None,
            lambda x, w, k=k, s=stride, p=pad: F.avg_pool2d(x, k, s, p),
        )
        for groups in sorted({2, 4, channels // 8, channels // 4, channels}):
            for outputs in (channels, 2 * channels):
                yield (
                    f"conv {k}/{stride} of {groups} groups to {outputs}",
                    (outputs, channels // groups, k, k),
                    lambda x, w, s=stride, p=pad, g=groups: F.conv2d(
                        x, w, None, s, p, 1, g
                    ),
                )


def run(call, x, w, device):
    """The result and the gradients of its product with a fixed tensor."""
    x = x.to(device).requires_grad_()
    w = w if w is None else w.to(device).requires_grad_()
    out = call(x, w)
    weights = torch.linspace(-1, 1, out.numel()).view(out.shape).to(out)
    (out * weights).sum().backward()
    return [
        t.detach().float().cpu()
        for t in (out, x.grad, *([] if w is None else [w.grad]))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=80)
    parser.add_argument("--part", default="1/1", help="K/N: every N-th case")
    args = parser.parse_args()
    part, parts = (int(n) for n in args.part.split("/"))
    if args.cards > 1:
        komorebi_nn.mesh(range(args.cards), split_from=16)
    dice = torch.Generator().manual_seed(0)
    until, tried, seen, wrong = time.time() + args.seconds, 0, 0, 0
    for shape in IMAGES:
        for last in (True, False):
            for dtype, most in ERROR.items():
                for name, taps, call in cases(shape[1]):
                    seen += 1
                    if seen % parts != part % parts or time.time() > until:
                        continue
                    x = torch.randn(shape, generator=dice).to(dtype)
                    x = x.to(memory_format=torch.channels_last) if last else x
                    w = taps and torch.randn(taps, generator=dice) / taps[1] ** 0.5
                    w = None if taps is None else w.to(dtype)
                    tried += 1
                    made = run(call, x, w, "tt")
                    want = run(call, x.float(), w if w is None else w.float(), "cpu")
                    for what, a, b in zip(
                        ("result", "x's", "w's"), made, want, strict=False
                    ):
                        away = ((a - b).abs().max() / b.abs().max()).item()
                        if not away < most:
                            wrong += 1
                            print(
                                f"{list(shape)} {dtype} {name}, {what}: {away:.1e} away"
                            )
    print(f"{tried} of {seen} cases, {wrong} results wrong")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
