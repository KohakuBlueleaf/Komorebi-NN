"""How long moves take on a card, small and large: microseconds and GB/s of output."""

import argparse
import sys

import numpy as np
from card import WORDS, Memory, Tensor, card_base


def strides_of(shape):
    return [int(np.prod(shape[i + 1 :])) for i in range(len(shape))]


def turned(shape, order):
    strides = strides_of(shape)
    return [shape[d] for d in order], [strides[d] for d in order]


def cases(memory):
    """(what, commands, bytes written) of every case."""

    def move(what, dtype, shape, tiles, sizes, strides, out_tiles, offset=0):
        source = Tensor(memory, dtype, shape, tiles)
        out = Tensor(memory, dtype, sizes, out_tiles)
        words = source.words(sizes, strides, offset) + out.words()
        size = int(np.prod(sizes)) * WORDS[dtype]().itemsize
        return what, memory.plan("nn_plan_move", words), size

    def pick(what, dtype, shape, tiles, count):
        source = Tensor(memory, dtype, shape, tiles)
        index = np.random.default_rng(1).integers(0, shape[0], (count, 1))
        index = Tensor(memory, "i32", (count, 1), False).store(index)
        out = Tensor(memory, dtype, (count, shape[1]), tiles)
        words = source.words() + index.words() + out.words()
        size = count * shape[1] * WORDS[dtype]().itemsize
        return what, memory.plan("nn_plan_gather", words, 0), size

    big, wide = (8, 1024, 1024), strides_of((8, 1024, 1024))
    half, table = (8, 1024, 512), (32768, 1024)
    for dtype in ("bf16", "fp32"):
        for tiles in (True, False):
            lay = f"{dtype} {'tile' if tiles else 'row'}"
            yield move(f"copy {big} {lay}", dtype, big, tiles, big, wide, tiles)
            other = f"to the other layout {lay}"
            yield move(other, dtype, big, tiles, big, wide, not tiles)
            view = turned(big, (0, 2, 1))
            yield move(f"last two turned {lay}", dtype, big, tiles, *view, tiles)
            view = turned((8, 1024, 16, 64), (0, 2, 1, 3))
            yield move(f"heads split {lay}", dtype, big, tiles, *view, tiles)
            yield move(f"slice at 5 {lay}", dtype, big, tiles, half, wide, tiles, 5)
            what = f"8192 rows of {table} by index {lay}"
            yield pick(what, dtype, table, tiles, 8192)
    for shape in ((1,), (32,), (32, 32), (128, 128), (512, 512)):
        for tiles in (True, False):
            lay, strides = f"bf16 {'tile' if tiles else 'row'}", strides_of(shape)
            for name, out in (("copy", tiles), ("to the other layout", not tiles)):
                what = f"{name} {shape} {lay}"
                yield move(what, "bf16", shape, tiles, shape, strides, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megabytes", type=int, default=2048)
    args = parser.parse_args()
    memory = Memory(args.megabytes, card_base())
    listed = list(cases(memory))
    times, failed = memory.run_on_card([c[1] for c in listed], "bench_move", repeat=5)
    for i, (what, commands, size) in enumerate(listed):
        if i in failed or None in times[i]:
            print(f"{what:48} {failed.get(i, 'not run')}")
            continue
        us, cores = sum(times[i]), commands[0][1]
        print(f"{what:48} {us:9.1f} us {size / us / 1000:7.1f} GB/s  {cores} cores")


if __name__ == "__main__":
    sys.exit(main())
