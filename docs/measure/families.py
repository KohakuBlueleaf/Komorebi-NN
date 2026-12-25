"""One call of each kernel family, on the same 128 x 256 x 256 numbers in bf16 where it
can be (the sort: 1,048,576 in fp32):

    python docs/measure/families.py [--device cuda]

A time is the least of 30 runs of 32 calls in a row (the sort: 4), waited for at their
end, over their number: a busy host wakes late, and never early."""

import argparse
import time

import torch
import torch.nn.functional as F


def main():
    """Prints a line for each call."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    device = parser.parse_args().device
    if device == "tt":
        import komorebi_nn  # noqa: F401, PLC0415
    wait = getattr(torch, device).synchronize
    torch.manual_seed(0)
    x = torch.randn(128, 256, 256).to(device, torch.bfloat16)
    y = torch.randn(128, 256, 256).to(device, torch.bfloat16)
    rows = torch.zeros(1024, 256, device=device, dtype=torch.bfloat16)
    places = torch.randint(0, 1024, (128 * 256,)).to(device)
    line = torch.randn(1 << 20).to(device)
    calls = {
        "map: x + y": lambda: x + y,
        "map: gelu": lambda: F.gelu(x, approximate="tanh"),
        "reduce: x.sum((0, 1))": lambda: x.sum((0, 1)),
        "normalize: layer_norm(x, (256,))": lambda: F.layer_norm(x, (256,)),
        "move: y.copy_(x.mT)": lambda: y.copy_(x.mT),
        "scatter: rows.index_add_(0, places, x)": lambda: rows.index_add_(
            0, places, x.view(-1, 256)
        ),
        "sort: line.sort()": line.sort,
    }
    for name, call in calls.items():
        times, count = [], 4 if name.startswith("sort") else 32
        for _ in range(30):
            wait()
            began = time.perf_counter()
            kept = [call() for _ in range(count)]
            wait()
            times.append((time.perf_counter() - began) / count)
            del kept
        print(f"{name}: {min(times) * 1e6:.0f} us", flush=True)


if __name__ == "__main__":
    main()
