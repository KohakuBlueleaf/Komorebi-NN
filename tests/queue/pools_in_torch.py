"""Pools and resizings from torch on the cards against the CPU: values, places and
gradients, a small network trained on both, and what a pooling costs."""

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
    # images of few channels, one dim at a time
    "few channels": (
        (2, 3, 225, 311),
        HALF,
        lambda x, **a: F.max_pool2d(x, 3, 2, 1, **a),
    ),
    "few channels, fp32": (
        (2, 3, 225, 311),
        FULL,
        lambda x, **a: F.max_pool2d(x, 3, 2, 1, **a),
    ),
    "large": ((1, 4, 1408, 1535), HALF, lambda x, **a: F.max_pool2d(x, 2, **a)),
    "large, 64 channels": (
        (1, 64, 1023, 896),
        HALF,
        lambda x, **a: F.max_pool2d(x, 3, 1, 1, **a),
    ),
    # windows of many taps, by levels
    "many taps": (
        (1, 2, 200, 333),
        HALF,
        lambda x, **a: F.max_pool2d(x, 31, 1, 15, **a),
    ),
    "many taps, dilated": (
        (1, 33, 150, 97),
        HALF,
        lambda x, **a: F.max_pool2d(x, 11, 2, 5, 3, ceil_mode=True, **a),
    ),
    "many taps, fp32": (
        (1, 2, 200, 333),
        FULL,
        lambda x, **a: F.max_pool2d(x, (100, 7), (3, 1), (50, 0), **a),
    ),
    "to 1 x 1": (
        (2, 5, 1000, 777),
        HALF,
        lambda x, **a: F.adaptive_max_pool2d(x, 1, **a),
    ),
    "one side to 1": (
        (2, 40, 301, 77),
        FULL,
        lambda x, **a: F.adaptive_max_pool2d(x, (1, 9), **a),
    ),
    "adaptive, large, fp32": (
        (2, 3, 1536, 1100),
        FULL,
        lambda x, **a: F.adaptive_max_pool2d(x, (5, 7), **a),
    ),
    "side by side": ((2, 64, 224, 448), HALF, lambda x, **a: F.max_pool2d(x, 32, **a)),
    "to 2 x 3": (
        (1, 4, 1408, 1535),
        HALF,
        lambda x, **a: F.adaptive_max_pool2d(x, (2, 3), **a),
    ),
    "adaptive, large": (
        (2, 3, 1536, 1100),
        HALF,
        lambda x, **a: F.adaptive_max_pool2d(x, (5, 7), **a),
    ),
    "3d, few channels": (
        (2, 2, 9, 64, 75),
        HALF,
        lambda x, **a: F.max_pool3d(x, (3, 3, 3), 2, 1, **a),
    ),
}


def resized(mode, **how):
    """A resizing by `how`."""
    corners = None if mode.startswith("nearest") or mode == "area" else False
    return lambda x: F.interpolate(x, mode=mode, align_corners=corners, **how)


# of these every place is a weighted sum
SUMS = {
    "average": lambda x: F.avg_pool2d(x, 3, 2, 1),
    "average, ceil": lambda x: F.avg_pool2d(
        x, (4, 3), (3, 2), 1, ceil_mode=True, count_include_pad=False
    ),
    "average, gaps": lambda x: F.avg_pool2d(x, 2, 5, divisor_override=3),
    "average, many taps": lambda x: F.avg_pool2d(x, 15, 1, 7),
    "adaptive to 7": lambda x: F.adaptive_avg_pool2d(x, 7),
    "adaptive to 5 x 31": lambda x: F.adaptive_avg_pool2d(x, (5, 31)),
    "adaptive, larger": lambda x: F.adaptive_avg_pool2d(x[..., :40, :40], (57, 130)),
    "lp": lambda x: F.lp_pool2d(x.abs() + 1, 2, 3, 2),
    "nearest": resized("nearest", scale_factor=0.6),
    "nearest, larger": resized("nearest-exact", size=(333, 400)),
    "nearest, twice": resized("nearest", scale_factor=2),
    "bilinear": resized("bilinear", scale_factor=0.6),
    "bilinear, larger": resized("bilinear", size=(331, 400)),
    "bicubic": resized("bicubic", size=(97, 340)),
    "antialiased": resized("bilinear", size=(64, 50), antialias=True),
}
IMAGES = {
    "small": (2, 64, 56, 56),
    "odd": (1, 33, 57, 91),
    "few channels": (2, 3, 224, 225),
    "large": (1, 3, 1408, 1023),
    "largest": (1, 1, 2048, 2048),
}


def sums_wrong():
    """What differs from the CPU, which is asked in float64, in sums and gradients."""
    bad = 0
    for image, shape in IMAGES.items():
        for dtype in (HALF, FULL):
            for name, call in SUMS.items():
                x = torch.randn(shape, dtype=dtype)
                on, wide = x.to("tt").requires_grad_(), x.double().requires_grad_()
                got, right = call(on), call(wide)
                grad = torch.randn(right.shape, dtype=dtype)
                got.backward(grad.to("tt"))
                right.backward(grad.double())
                said = []
                for what, a, b in (
                    ("values", got.detach(), right.detach()),
                    ("gradient", on.grad, wide.grad),
                ):
                    off = (a.cpu().double() - b).abs().max() / b.abs().max()
                    if not off <= (2.0**-6 if dtype == HALF else 3e-6):
                        said.append(f"{what} by {off:.1e}")
                if said:
                    bad += 1
                    print(f"{name} of {image}, {str(dtype)[6:]}: {', '.join(said)}")
    print(f"sums: {bad} wrong of {2 * len(IMAGES) * len(SUMS)}", flush=True)
    for name, shape, call in (
        ("3d", (2, 3, 9, 96, 70), lambda x: F.avg_pool3d(x, 3, 2, 1)),
        (
            "3d to 5 x 7 x 4",
            (2, 3, 9, 96, 70),
            lambda x: F.adaptive_avg_pool3d(x, (5, 7, 4)),
        ),
        ("trilinear", (1, 2, 4, 160, 130), resized("trilinear", scale_factor=0.6)),
        ("a long line to 5", (8, 100000), lambda x: F.adaptive_avg_pool1d(x, 5)),
    ):
        for dtype in (HALF, FULL):
            x = torch.randn(shape, dtype=dtype)
            got, right = call(x.to("tt")).cpu().double(), call(x.double())
            off = (got - right).abs().max() / right.abs().max()
            if not off <= (2.0**-6 if dtype == HALF else 3e-6):
                bad += 1
                print(f"{name}, {str(dtype)[6:]}: by {off:.1e}", flush=True)
    return bad


def wrong(name):
    """What differs from the CPU in a case, with ties, infinities and NaN in it."""
    shape, dtype, pool = CASES[name]
    x = torch.randn(shape).mul(8).round().div(2).to(dtype)
    x.view(-1)[torch.randint(x.numel(), (9,))] = float("inf")
    x.view(-1)[torch.randint(x.numel(), (9,))] = float("-inf")
    if name not in ("whole image", "1d over all", "to 1 x 1", "one side to 1"):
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
    bad += sums_wrong()
    bad += network()
    print(f"wrong {bad}, on the CPU {dict(komorebi_nn.fallback_counts())}", flush=True)
    if not args.no_times:
        times()
    komorebi_nn.close()
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
