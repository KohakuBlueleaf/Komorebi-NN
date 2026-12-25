"""An attention and its gradients in bf16, as torch's scaled_dot_product_attention (one
kernel each way) and composed of matmul and softmax:

    python docs/measure/attention.py [--device cuda]

Each time is the median of 9 runs of several calls in a row, waited for at their end,
over the number of calls. The first shape is that of examples/diffusion.py."""

import argparse
import math
import statistics
import time

import torch
import torch.nn.functional as F

# batch, heads, queries, keys, width; calls in a row
SHAPES = [
    ((128, 4, 256, 256, 64), 8),
    ((2, 20, 1024, 1024, 64), 4),
    ((2, 10, 4096, 77, 64), 8),
    ((2, 10, 4096, 4096, 64), 1),
]


def composed(q, k, v):
    """The same by its definition."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    return scores.softmax(-1) @ v


def main():
    """Prints a line for each shape and way."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    device = parser.parse_args().device
    if device == "tt":
        import komorebi_nn  # noqa: F401, PLC0415
    wait = getattr(torch, device).synchronize
    ways = [("one kernel", F.scaled_dot_product_attention), ("composed", composed)]
    for (batch, heads, queries, keys, width), calls in SHAPES:
        torch.manual_seed(0)
        sizes = [(batch, heads, n, width) for n in (queries, keys, keys)]
        inputs = [
            torch.randn(size).to(device, torch.bfloat16).requires_grad_()
            for size in sizes
        ]
        for name, attend in ways:
            times = []
            for _ in range(11):
                wait()
                began = time.perf_counter()
                made = [attend(*inputs) for _ in range(calls)]
                wait()
                forward = time.perf_counter() - began
                grads = [torch.ones_like(out) for out in made]
                wait()
                began = time.perf_counter()
                for out, grad in zip(made, grads, strict=True):
                    torch.autograd.grad(out, inputs, grad)
                wait()
                times.append((forward, time.perf_counter() - began))
                del made, grads
            both = (
                statistics.median(some) / calls * 1e6
                for some in zip(*times[2:], strict=True)
            )
            shape = " x ".join(map(str, (batch, heads, queries, keys, width)))
            print(shape, name, *(f"{us:.0f} us" for us in both), flush=True)


if __name__ == "__main__":
    main()
