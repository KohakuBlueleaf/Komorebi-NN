"""The part of attention_times.py that holds a card: sends an image of its memory and
times each case's strip heights in turns, three rounds, by the card's clock, a command
at a time: a call that waits for the one before it."""

import json
import statistics
import sys
from pathlib import Path

import komorebi as km
import numpy as np

from komorebi_nn.kernels.kernels import Kernels
from komorebi_nn.session import families

HANDLERS = {5: Kernels.attention, 8: Kernels.attention_backward}  # plan.hpp's Kernel
HANDLERS |= {23: Kernels.attention_long_backward}
HANDLERS |= {0: Kernels.copy, 1: Kernels.blocks, 2: Kernels.map, 3: Kernels.reduce}


def main():
    folder, base = Path(sys.argv[1]), int(sys.argv[2], 0)
    image = np.load(folder / "before.npy")
    listed = np.load(folder / "commands.npz")
    sizes, blocks = listed["sizes"], listed["blocks"]
    cases = json.loads((folder / "cases.json").read_text())
    said = {}
    with km.Session(log=lambda line: print(line, flush=True)) as session:
        arena = session.empty(image.shape, "uint32")
        if arena.address != base:
            sys.exit(f"the arena is at {arena.address:#x}, not {base:#x}")
        arena.write(image)
        run = session.load(families(session), recover=False)  # as the device does
        try:
            run.wait(run.submit(Kernels.clear))

            def timed(span):
                """A call's commands, each alone: the sum of the card's microseconds."""
                first, count = span
                spent = 0.0
                for i in range(first, first + count):
                    kernel, cores, size, _ = (int(v) for v in sizes[i])
                    handle = run.submit(
                        HANDLERS[kernel],
                        (0, cores),
                        block=blocks[i][:size].tobytes(),
                        exclusive=True,
                    )
                    event = run.wait(handle, timeout=10.0)
                    if event.kind != "done":
                        raise SystemExit(f"command {i}: {event}")
                    spent += event.microseconds
                return spent

            for case in cases:
                timed(case["setup"])
                variants = case["variants"]
                times = {strip: [] for strip in variants}
                for turn in range(3):
                    for strip, one in variants.items():
                        if turn == 0:
                            timed(one["commands"])
                        calls = [timed(one["commands"]) for _ in range(one["calls"])]
                        times[strip].append(statistics.median(calls))
                said[case["name"]] = {s: statistics.median(t) for s, t in times.items()}
                print(case["name"], said[case["name"]], flush=True)
        finally:
            run.stop()
    (folder / "said.json").write_text(json.dumps(said))


if __name__ == "__main__":
    main()
