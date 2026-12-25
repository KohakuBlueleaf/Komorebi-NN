"""What a new shape costs: the layer `self.qkv` of examples/diffusion.py and that
example's whole model, forward, in bf16, on 128 images and then on other numbers of
them:

    python docs/measure/shapes.py

First: the first call with so many images, waited for; second: the next one; then, for
the layer, the least of 30 runs of 32 calls in a row, over 32."""

import sys
import time
from functools import partial
from pathlib import Path

import torch
from torch import nn

import komorebi_nn  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from diffusion import DiT


def once(call):
    """Milliseconds of one call, from an empty queue to its end."""
    torch.tt.synchronize()
    began = time.perf_counter()
    call()
    torch.tt.synchronize()
    return (time.perf_counter() - began) * 1e3


def many(call):
    """Microseconds of a call among 32 in a row, the least of 30 runs."""
    times = []
    for _ in range(30):
        torch.tt.synchronize()
        began = time.perf_counter()
        kept = [call() for _ in range(32)]
        torch.tt.synchronize()
        times.append((time.perf_counter() - began) / 32)
        del kept
    return min(times) * 1e6


@torch.no_grad()
def main():
    """Prints a line for each number of images."""
    torch.manual_seed(0)
    layer = nn.Linear(256, 768).to("tt", torch.bfloat16)
    model = DiT().to("tt")
    counts = [128, 160, 96, 144, 112, 176]
    tokens = {n: torch.randn(n, 256, 256).to("tt", torch.bfloat16) for n in counts}
    given = {
        n: (
            torch.randn(n, 3, 32, 32).to("tt"),
            torch.rand(n).to("tt"),
            torch.zeros(n, dtype=torch.int64, device="tt"),
        )
        for n in counts
    }

    def whole(x):
        with torch.autocast("tt", torch.bfloat16):
            return model(*x)

    for name, inputs, call in (("linear", tokens, layer), ("model", given, whole)):
        for n in counts:
            again = partial(call, inputs[n])
            first, second = once(again), once(again)
            line = f"{name}, {n} images: first {first:.2f} ms, second {second:.2f} ms"
            if name == "linear":
                line += f", in a row {many(again):.0f} us"
            print(line, flush=True)


if __name__ == "__main__":
    main()
