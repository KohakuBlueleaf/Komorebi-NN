"""How long reductions take on a card, small and large: microseconds, and GB/s of the
input."""

import argparse
import ctypes
import sys

import numpy as np
from card import WORDS, Memory, Tensor, card_base
from map_cases import Program
from test_reduce import OPS


def cases(memory):
    """(what, commands, bytes read) of every case."""
    kept = {}

    def tensor(place, *kind):
        if (place, kind) not in kept:
            kept[place, kind] = Tensor(memory, *kind)
        return kept[place, kind]

    def of(op, dtype, shape, dims, tiles=True):
        source = tensor("in", dtype, shape, tiles)
        sizes = tuple(1 if d in dims else n for d, n in enumerate(shape))
        out = tensor("out", "i32" if op.startswith("arg") else dtype, sizes, tiles)
        program = Program()
        program.step("input", False, 0, 0)
        program.output(0, False)
        words, (counts, scalars) = program.words([source.words()], [out.words()], shape)
        counts = (ctypes.c_int * 5)(*counts, len(shape))
        mask = sum(1 << d for d in dims)
        more = (counts, scalars, OPS.index(op), mask, ctypes.c_double(0))
        size = int(np.prod(shape)) * WORDS[dtype]().itemsize
        lay = "tile" if tiles else "row"
        what = f"{op} {shape} over {dims} {dtype} {lay}"
        return what, memory.plan("nn_plan_reduce", words, *more), size

    big, all_dims = (16, 1024, 1024), (0, 1, 2)
    for dtype in ("bf16", "fp32"):
        for dims in (all_dims, (2,), (1,), (0,)):
            yield of("sum", dtype, big, dims)
        yield of("sum", dtype, big, all_dims, False)
        yield of("sum", dtype, big, (2,), False)
        yield of("max", dtype, big, (2,))
        yield of("argmax", dtype, big, (2,))
        yield of("var", dtype, big, (2,))
        yield of("argmax", dtype, (1, 131072), (1,))
        yield of("sum", dtype, (32, 256, 1024), (2,))
        for shape in ((32, 32), (128, 128), (512, 512)):
            for dims in ((0, 1), (1,), (0,)):
                yield of("sum", dtype, shape, dims)
        yield of("sum", dtype, (128, 128), (1,), False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megabytes", type=int, default=1024)
    args = parser.parse_args()
    memory = Memory(args.megabytes, card_base())
    drawn = list(cases(memory))
    times, failed = memory.run_on_card([c[1] for c in drawn], "bench_reduce", repeat=5)
    for i, (what, commands, size) in enumerate(drawn):
        if i in failed or None in times[i]:
            print(f"{what:52} {failed.get(i, 'not run')}")
            continue
        us = sum(times[i])
        kinds = "+".join(f"{t:.1f}" for t in times[i])
        cores = [command[1] for command in commands]
        print(f"{what:52} {us:8.1f} us {size / us / 1000:6.1f} GB/s  {kinds} {cores}")


if __name__ == "__main__":
    sys.exit(main())
