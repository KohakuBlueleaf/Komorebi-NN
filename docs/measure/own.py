"""The ways of examples/own_kernel_cut.py and what a class costs beside its work, us a
call on one card:

    kmr prebuild --cards 0 docs/measure/own.py
    python docs/measure/own.py

x is [rows, 1024], both weights are [1024, 2048], all in bf16. A time is the median of
15 runs, each some 20 ms of calls in a row and the wait for the last, the ways in
turns."""

import statistics
import sys
import time
from pathlib import Path

import torch

import komorebi_nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import own_kernel_cut as own  # noqa: E402
from operators import clock  # noqa: E402

ROWS = (64, 320, 1024, 4096, 16384)
RUNS = 15
ALONE = "torch's calls, one by one"  # eager is kept from giving them together
LONG, REST = 0.02, 0.1  # seconds: a run, and before it, which keeps the clock up


def timed(calls):
    """({name: us a call}, the card's lowest clock in MHz), each call's tensors made
    before. Results are kept to a run's end: eager leaves out what nobody can read."""
    wait, slowest = torch.tt.synchronize, clock()

    def run(call, count):
        nonlocal slowest
        time.sleep(REST)
        wait()
        komorebi_nn.hold_calls(call is not calls.get(ALONE))
        began = time.perf_counter()
        kept = [call() for _ in range(count)]
        wait()
        us = (time.perf_counter() - began) / count * 1e6
        slowest = min(slowest, clock())
        del kept
        return us

    counts = {}
    for name, call in calls.items():
        run(call, 4)
        counts[name] = max(3, int(LONG * 1e6 / run(call, 4)))
    times = {name: [] for name in calls}
    for _ in range(RUNS):
        for name, call in calls.items():
            times[name].append(run(call, counts[name]))
    return {name: statistics.median(t) for name, t in times.items()}, slowest


def main():
    """Prints a line for each way and size, then what a change of the class costs."""
    torch.manual_seed(0)
    sizes = {rows: own.inputs(rows) for rows in ROWS}
    for given in sizes.values():
        for kernel in (own.product, own.by_column, own.by_block):
            kernel.build(*given)
    for rows, given in sizes.items():
        on = [t.to("tt") for t in given]
        calls = {n: lambda way=way, on=on: way(*on) for n, way in own.WAYS.items()}
        calls[ALONE] = lambda on=on: own.WAYS["torch's calls"](*on)
        times, slowest = timed(calls)
        for name, us in times.items():
            print(f"{rows} rows, {name}: {us:.0f} us", flush=True)
        print(f"{rows} rows: the clock was {slowest} MHz or more", flush=True)
    x, w1, w2 = (t.to("tt") for t in sizes[1024])
    for name in ("one tile", "one core, by blocks"):
        way = own.WAYS[name]

        def both(way=way):
            return way(x, w1, w2), x + 1

        us, _ = timed(
            {
                "class": lambda way=way: way(x, w1, w2),
                "map": lambda: x + 1,
                "both": both,
            }
        )
        more = us["both"] - us["class"] - us["map"]
        print(f"{name}, between calls of torch's: {more:.1f} us more", flush=True)


if __name__ == "__main__":
    main()
