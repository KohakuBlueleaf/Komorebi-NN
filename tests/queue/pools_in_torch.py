"""Max pooling from torch on the cards against the CPU: values, places and gradients, a
small network trained on both, and what a pooling costs."""

import argparse
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn

HALF = torch.bfloat16
FULL = torch.float32

# what is pooled, its dtype, and the pooling
CASES = {
    "ResNet's": ((8, 64, 112, 112), HALF, lambda x, **a: F.max_pool2d(x, 3, 2, 1, **a)),
    "VGG's": ((8, 64, 56, 56), HALF, lambda x, **a: F.max_pool2d(x, 2, **a)),
    "a digit's": ((64, 6, 24, 24), FULL, lambda x, **a: F.max_pool2d(x, 2, **a)),
    "in place": ((4, 192, 28, 28), HALF, lambda x, **a: F.max_pool2d(x, 3, 1, 1, **a)),
    "ceil": (
        (3, 5, 30, 31),
        FULL,
        lambda x, **a: F.max_pool2d(x, 3, 2, ceil_mode=True, **a),
    ),
    "dilated": (
        (2, 33, 40, 29),
        FULL,
        lambda x, **a: F.max_pool2d(x, (3, 2), (1, 2), (1, 0), (2, 3), **a),
    ),
    "one image": ((7, 50, 50), FULL, lambda x, **a: F.max_pool2d(x, 5, 3, 2, **a)),
    "wide, 2000 channels": (
        (2, 2000, 7, 7),
        HALF,
        lambda x, **a: F.max_pool2d(x, 3, 2, 1, **a),
    ),
    "whole image": ((2, 64, 224, 224), FULL, lambda x, **a: F.max_pool2d(x, 224, **a)),
    "1d": ((16, 128, 3000), FULL, lambda x, **a: F.max_pool1d(x, 4, **a)),
    "1d over all": ((2, 300, 5000), FULL, lambda x, **a: F.max_pool1d(x, 5000, **a)),
    "3d": ((2, 16, 16, 28, 28), FULL, lambda x, **a: F.max_pool3d(x, 3, 2, 1, **a)),
    "adaptive 1d": (
        (4, 40, 100),
        FULL,
        lambda x, **a: F.adaptive_max_pool1d(x, 7, **a),
    ),
    "adaptive 2d, even": (
        (4, 256, 14, 14),
        HALF,
        lambda x, **a: F.adaptive_max_pool2d(x, 7, **a),
    ),
    "adaptive 2d": (
        (4, 100, 13, 17),
        FULL,
        lambda x, **a: F.adaptive_max_pool2d(x, (5, 6), **a),
    ),
    "adaptive 3d": (
        (2, 10, 9, 8, 7),
        FULL,
        lambda x, **a: F.adaptive_max_pool3d(x, (3, 3, 2), **a),
    ),
}


def wrong(name):
    """What differs from the CPU in a case, with ties, infinities and NaN in it."""
    shape, dtype, pool = CASES[name]
    x = torch.randn(shape).mul(8).round().div(2).to(dtype)
    x.view(-1)[torch.randint(x.numel(), (9,))] = float("inf")
    x.view(-1)[torch.randint(x.numel(), (9,))] = float("-inf")
    if name != "whole image":
        x.view(-1)[torch.randint(x.numel(), (9,))] = float("nan")
    on = x.to("tt").requires_grad_()
    x.requires_grad_()
    values, places = pool(x, return_indices=True)
    got, at = pool(on, return_indices=True)
    grad = torch.randn(values.shape).to(dtype)
    values.backward(grad)
    got.backward(grad.to("tt"))
    said = []
    if not torch.equal(at.cpu(), places):
        said.append(f"{(at.cpu() != places).sum()} of {places.numel()} places")
    if not torch.equal(got.detach().cpu().nan_to_num(7e3), values.nan_to_num(7e3)):
        said.append("values")
    # the CPU rounds every addition to bf16, so its gradient is asked for in float64
    wide = x.detach().double().requires_grad_()
    pool(wide).backward(grad.double())
    off = lambda g: ((g.cpu().double() - wide.grad).abs()).max()
    if off(on.grad) > (2.0**-7 if dtype == HALF else 1e-6) * wide.grad.abs().max():
        said.append(f"gradient by {off(on.grad):.1e}, the CPU's {off(x.grad):.1e}")
    return ", ".join(said)


def network():
    """The losses of 10 steps of a small network on both."""
    torch.manual_seed(1)
    model = nn.Sequential(
        nn.Conv2d(1, 8, 5),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 32, 3),
        nn.ReLU(),
        nn.MaxPool2d(3, 2, 1),
        nn.Flatten(),
        nn.Linear(32 * 5 * 5, 10),
    )
    x, y = torch.randn(64, 1, 28, 28), torch.randint(10, (64,))
    start = {name: value.clone() for name, value in model.state_dict().items()}
    losses = {}
    for device in ("cpu", "tt"):
        model.to(device).load_state_dict(start)
        step = torch.optim.SGD(model.parameters(), lr=0.1)
        of = losses[device] = []
        for _ in range(10):
            step.zero_grad()
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            step.step()
            of.append(loss.item())
    off = max(abs(a - b) for a, b in zip(*losses.values(), strict=True))
    print(f"network: loss {losses['tt'][0]:.4f} to {losses['tt'][-1]:.4f}", end=", ")
    print(f"at most {off:.1e} from the CPU's", flush=True)
    return off > 1e-3


def times():
    for name in ("ResNet's", "VGG's", "a digit's", "whole image", "1d", "3d"):
        shape, dtype, pool = CASES[name]
        x = torch.randn(shape, dtype=dtype).to("tt")
        best = float("inf")
        for _ in range(4):
            y = pool(x)
            komorebi_nn.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                y = pool(x)
            komorebi_nn.synchronize()
            best = min(best, (time.perf_counter() - start) / 5)
        del y
        said = " x ".join(map(str, shape))
        print(f"{name}, {said} {str(dtype)[6:]}: {best * 1e6:.0f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--no-times", action="store_true")
    args = parser.parse_args()
    komorebi_nn.mesh(range(args.cards), split_from=4096)
    torch.manual_seed(0)
    bad = 0
    for name in CASES:
        said = wrong(name)
        bad += bool(said)
        print(f"{name}: {'wrong: ' + said if said else 'right'}", flush=True)
    bad += network()
    print(f"wrong {bad}, on the CPU {dict(komorebi_nn.fallback_counts())}", flush=True)
    if not args.no_times:
        times()
    komorebi_nn.close()
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
