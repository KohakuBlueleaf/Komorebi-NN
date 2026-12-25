"""The time of single operators, called from Python as anyone calls them:

    python docs/measure/operators.py --device tt --out times
    python docs/measure/operators.py --device cuda --dtype float16 --out times
    python docs/measure/operators.py --check --out times      (no card)

A time is 32 calls and one synchronize, over 32: the median of ten such loops after a
warm-up, by the host's clock. Writes OUT/<device>-<dtype>.txt, a line an operator, and
the answers beside it; --check holds them against float64 on the CPU."""

import argparse
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

CALLS, LOOPS = 32, 10
# What a P150A could do at most: a tile product takes the matrix unit 16 cycles for each
# phase of its fidelity, three at HiFi3; DRAM gives what Komorebi measured.
TILE_PRODUCTS = 120 * 1.35e9 / 48  # a second
DRAM = 495.6e9  # bytes a second


def normal(*shape, scale=1.0):
    """A tensor of normal numbers."""
    return torch.randn(shape) * scale


def matmul(m, k, n):
    """(inputs, call, tile products) of a product."""
    count = math.ceil(m / 32) * math.ceil(k / 32) * math.ceil(n / 32)
    return lambda: [normal(m, k), normal(k, n)], torch.matmul, count


def conv(channels, size):
    """(inputs, call, tile products) of a 3 x 3 convolution."""

    def inputs():
        weight = normal(channels, channels, 3, 3, scale=1 / math.sqrt(9 * channels))
        return [normal(1, channels, size, size), weight, normal(channels)]

    count = size * size / 32 * (9 * channels / 32) * (channels / 32)
    return inputs, lambda x, w, b: F.conv2d(x, w, b, padding=1), count


def attention(tokens, causal=False):
    """(inputs, call, tile products) of 8 heads of 64."""

    def call(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    count = 2 * 8 * (tokens / 32) ** 2 * (1 if causal else 2)
    return lambda: [normal(1, 8, tokens, 64) for _ in range(3)], call, count


def of(call, *shapes):
    """The same of a call without products."""
    return lambda: [normal(*shape) for shape in shapes], call, 0


CASES = {
    "matmul 128 x 896 x 128": matmul(128, 896, 128),
    "matmul 1024 x 1024 x 1024": matmul(1024, 1024, 1024),
    "matmul 2048 x 2048 x 2048": matmul(2048, 2048, 2048),
    "matmul 4096 x 4096 x 4096": matmul(4096, 4096, 4096),
    "conv2d 3x3, 320 ch, 64 x 64": conv(320, 64),
    "conv2d 3x3, 640 ch, 64 x 64": conv(640, 64),
    "conv2d 3x3, 1280 ch, 32 x 32": conv(1280, 32),
    "conv2d 3x3, 320 ch, 128 x 128": conv(320, 128),
    "attention 1 x 8 x 1024 x 64": attention(1024),
    "attention 1 x 8 x 4096 x 64": attention(4096),
    "attention 1 x 8 x 1024 x 64, causal": attention(1024, causal=True),
    "layer norm 4 x 1024 x 1280": of(
        lambda x, w, b: F.layer_norm(x, (1280,), w, b),
        (4, 1024, 1280),
        (1280,),
        (1280,),
    ),
    "group norm 1 x 320 x 128 x 128": of(
        lambda x, w, b: F.group_norm(x, 32, w, b), (1, 320, 128, 128), (320,), (320,)
    ),
    "softmax 8 x 1024 x 1024": of(lambda x: x.softmax(-1), (8, 1024, 1024)),
    "gelu 2 x 1024 x 5120": of(F.gelu, (2, 1024, 5120)),
    "add 2 x 1024 x 5120": of(torch.add, (2, 1024, 5120), (2, 1024, 5120)),
    "sum 8 x 1024 x 1024 over dim 1": of(lambda x: x.sum(1), (8, 1024, 1024)),
    "concat two 1 x 320 x 128 x 128, dim 1": of(
        lambda a, b: torch.cat([a, b], 1), (1, 320, 128, 128), (1, 320, 128, 128)
    ),
    # into a tensor that is there: a view alone moves nothing
    "permute 2 x 320 x 128 x 128 to 0231": of(
        lambda x, to: to.copy_(x.permute(0, 2, 3, 1)),
        (2, 320, 128, 128),
        (2, 128, 128, 320),
    ),
    "embedding 8 x 1024 of 32000 x 1024": (
        lambda: [normal(32000, 1024), torch.randint(0, 32000, (8, 1024))],
        lambda table, at: F.embedding(at, table),
        0,
    ),
    "gather 1024 of 8 x 32000, dim 1": (
        lambda: [normal(8, 32000), torch.randint(0, 32000, (8, 1024))],
        lambda x, at: x.gather(1, at),
        0,
    ),
    "sort 8 x 32000": of(lambda x: x.sort(-1)[0], (8, 32000)),
    "topk 50 of 8 x 32000": of(lambda x: x.topk(50)[0], (8, 32000)),
}


def given(name, dtype):
    """A case's inputs, the same on every device."""
    torch.manual_seed(0)
    return [x.to(dtype) if x.is_floating_point() else x for x in CASES[name][0]()]


def bound(name, inputs, answer):
    """The least microseconds a P150A could take: its products, or its DRAM."""
    moved = sum(x.numel() * x.element_size() for x in [*inputs, answer])
    if name.startswith(("embedding", "gather")):  # only what is asked for is read
        moved = 2 * answer.numel() * answer.element_size()
    elif name.startswith("permute"):
        moved = 2 * answer.numel() * answer.element_size()
    return max(CASES[name][2] / TILE_PRODUCTS, moved / DRAM) * 1e6


def measure(args):
    """Times every case and keeps the answers."""
    device, dtype = args.device, getattr(torch, args.dtype)
    if device == "tt":
        import komorebi_nn  # noqa: F401, PLC0415
    wait = getattr(torch, device).synchronize
    ready = {name: given(name, dtype) for name in CASES if args.only in name}
    args.out.mkdir(parents=True, exist_ok=True)
    lines, answers = [], {}
    for name, inputs in ready.items():
        there = [x.to(device) for x in inputs]
        call = CASES[name][1]
        wait()
        with torch.no_grad():
            began = time.perf_counter()
            answer = call(*there)
            wait()
            first = time.perf_counter() - began
            for _ in range(3):
                call(*there)
            times = []
            for _ in range(LOOPS):
                wait()
                began = time.perf_counter()
                for _ in range(CALLS):
                    answer = call(*there)
                wait()
                times.append((time.perf_counter() - began) / CALLS * 1e6)
        answers[name] = answer.cpu()
        least = bound(name, inputs, answers[name])
        line = f"{name}\t{statistics.median(times):.1f}\t{first * 1e6:.0f}\t{least:.1f}"
        lines.append(line)
        print(line, flush=True)
    stem = f"{device}-{args.dtype}{args.tag}"
    (args.out / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    torch.save(answers, args.out / f"{stem}.pt")


def check(folder):
    """Prints each kept answer's rms error over the right answer's rms."""
    kept = {file.stem: torch.load(file) for file in sorted(folder.glob("*.pt"))}
    print("operator", *kept, sep="\t")
    for name in CASES:
        errors = []
        for stem, answers in kept.items():
            if name not in answers:
                errors.append("none")
                continue
            dtype = torch.bfloat16 if "bfloat16" in stem else torch.float16
            exact = [
                x.double() if x.is_floating_point() else x for x in given(name, dtype)
            ]
            right = CASES[name][1](*exact)
            miss = (answers[name].double() - right).square().mean().sqrt()
            errors.append(f"{(miss / right.square().mean().sqrt()).item():.1e}")
        print(name, *errors, sep="\t", flush=True)


def main():
    """Times the operators, or checks what was kept."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--only", default="", help="cases whose name contains it")
    parser.add_argument("--tag", default="", help="added to the files' names")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.out)
    else:
        measure(args)


if __name__ == "__main__":
    main()
