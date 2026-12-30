"""An attention and its gradients in bf16, as torch's scaled_dot_product_attention (one
kernel each way) and composed of matmul and softmax:

    python docs/measure/attention.py [--device cuda]

Each time is the median of 9 runs of several calls in a row, waited for at their end,
over the number of calls. The first shape is that of examples/diffusion.py. Then the
kernel's output alone at more shapes: a call that is waited for, one among 24, and one
of 24 that each take the output before as their queries."""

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
# heads, queries, keys, 64 wide; then the same with is_causal
FORWARD = [
    (10, 1, 128),
    (10, 1, 1024),
    (10, 1, 4096),
    (10, 128, 128),
    (10, 256, 256),
    (20, 256, 256),
    (10, 512, 512),
    (10, 1024, 77),
    (10, 4096, 77),
    (20, 4096, 77),
    (10, 1024, 1024),
    (10, 4096, 4096),
]
CAUSAL = [(8, 512, 512), (12, 1024, 1024), (96, 1024, 1024), (16, 2048, 2048)]


def composed(q, k, v):
    """The same by its definition."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    return scores.softmax(-1) @ v


def outputs(device, wait):
    """Prints a line for each of FORWARD and CAUSAL."""

    def median(causal, calls, chained=False):
        times = []
        for _ in range(9):
            wait()
            began = time.perf_counter()
            made = [inputs[0]]
            for _ in range(calls):
                q = made[-1 if chained else 0]
                made.append(
                    F.scaled_dot_product_attention(q, *inputs[1:], is_causal=causal)
                )
            wait()
            times.append((time.perf_counter() - began) / calls * 1e6)
            del made
        return statistics.median(times)

    shapes = [(*shape, False) for shape in FORWARD]
    shapes += [(*shape, True) for shape in CAUSAL]
    for heads, queries, keys, causal in shapes:
        inputs = [
            torch.randn(1, n, heads * 64)
            .to(device, torch.bfloat16)
            .view(1, n, heads, 64)
            .transpose(1, 2)
            for n in (queries, keys, keys)
        ]
        median(causal, 3)
        print(
            f"{heads} x {queries} x {keys}{' causal' * causal}: "
            f"waited for {median(causal, 1):.1f} us, "
            f"in a row {median(causal, 24):.1f} us, "
            f"each after the one before {median(causal, 24, True):.1f} us",
            flush=True,
        )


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
    with torch.no_grad():
        outputs(device, wait)


if __name__ == "__main__":
    main()
