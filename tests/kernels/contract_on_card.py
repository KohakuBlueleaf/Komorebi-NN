"""The part of a product's test that holds a card: sends an image of its memory, runs
the commands of commands.npz in order and saves the image after them (contract_card.py).
"""

import itertools
import json
import sys
import time
from pathlib import Path

import komorebi as km
import numpy as np

from komorebi_nn.kernels.kernels import Kernels
from komorebi_nn.session import KERNELS, families

PAGES = 26  # nn::plan::Kernel::move_pages, which the device tells `map` of by args[1]


def submit(run, sizes, block, call, repeat, failed):
    """Runs one command `repeat` times; its best microseconds, None once a call failed."""
    kernel, cores, size, alone, room = (int(value) for value in sizes)
    best = None
    for _ in range(repeat):
        if len(failed) > 3 or call in failed:
            return None
        handle = run.submit(
            KERNELS[kernel],  # by its name: it is given words
            (0, cores),
            (room, int(kernel == PAGES)),
            block=block[:size].tobytes(),
            exclusive=bool(alone),
        )
        event = run.wait(handle, timeout=5.0)
        if event.kind != "done":
            failed[call] = f"{KERNELS[kernel]}: {event}"
        elif best is None or event.microseconds < best:
            best = event.microseconds
    return best


def main():
    folder, base, repeat = Path(sys.argv[1]), int(sys.argv[2], 0), int(sys.argv[3])
    image = np.load(folder / "before.npy")
    listed = np.load(folder / "commands.npz")
    calls, sizes, blocks = (listed[name] for name in ("call", "sizes", "blocks"))
    marks = [("open", time.time())]
    failed = {}
    with km.Session(log=lambda line: print(line, flush=True)) as session:
        arena = session.empty(image.shape, "uint32")
        if arena.address != base:
            sys.exit(
                f"the arena is at {arena.address:#x}, the image was made for {base:#x}"
            )
        marks.append(("send", time.time()))
        arena.write(image)
        us = [None] * len(calls)
        marks.append(("load", time.time()))
        run = session.load(families(session), recover=False)  # as the device does
        marks.append(("run", time.time()))
        try:
            run.wait(run.submit(Kernels.clear))
            for i, call in enumerate(calls):
                us[i] = submit(run, sizes[i], blocks[i], int(call), repeat, failed)
        finally:
            run.stop()
        marks.append(("fetch", time.time()))
        after = session.read(arena)[0]
        marks.append(("close", time.time()))
    marks.append(("", time.time()))
    np.save(folder / "after.npy", after.view(np.uint32).reshape(image.shape))
    times = ", ".join(
        f"{name} {then - at:.1f}" for (name, at), (_, then) in itertools.pairwise(marks)
    )
    said = {"us": us, "failed": failed, "times": f"card job, seconds: {times}"}
    (folder / "said.json").write_text(json.dumps(said))


if __name__ == "__main__":
    main()
