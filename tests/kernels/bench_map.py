"""How long maps take on a card, small and large: microseconds, and ns for each element
of a core's share."""

import argparse
import sys

import numpy as np
from card import CORES, Memory, Tensor, card_base
from map_cases import Program

SHAPES = ((1,), (32, 32), (256, 256), (1024, 1024), (16, 1024, 1024))


def steps_of(*steps):
    program = Program()
    for op, integer, dst, *operands in steps:
        given = [program.scalar(x) if isinstance(x, float) else x for x in operands]
        program.step(op, integer, dst, *given)
    program.output(steps[-1][2], steps[-1][1])
    return program


def cases(memory):
    """(what, commands, elements) of every case."""

    kept = {}

    def tensor(place, *kind):
        if (place, kind) not in kept:
            kept[place, kind] = Tensor(memory, *kind)
        return kept[place, kind]

    def of(what, program, dtype, shape, views, tiles=True):
        inputs = [tensor(k, dtype, x, tiles) for k, x in enumerate(views)]
        out = tensor("out", dtype, shape, tiles)
        given = [x.words(shape, broadcast(x.shape, shape)) for x in inputs]
        words, more = program.words(given, [out.words()], [0] * len(shape))
        elements = int(np.prod(shape))
        return what, memory.plan("nn_plan_map", words, *more), elements

    def broadcast(sizes, shape):
        """Strides of a view of `sizes`, 0 where it is broadcast."""
        strides, step = [], 1
        for size, whole in zip(sizes[::-1], shape[::-1], strict=True):
            strides.append(0 if size == 1 and whole != 1 else step)
            step *= size
        return strides[::-1]

    leaf, leaves = ("input", False, 0, 0), ("input", False, 1, 1)
    add = steps_of(leaf, leaves, ("add", False, 0, 0, 1))
    by = steps_of(leaf, ("mul", False, 0, 0, 0.5))
    fill = steps_of(("add", False, 0, 1.0, 2.0))
    adam = steps_of(
        leaf,
        leaves,
        ("input", False, 2, 2),
        ("mul", False, 0, 0, 0.9),
        ("mul", False, 3, 1, 0.1),
        ("add", False, 0, 0, 3),
        ("sqrt", False, 2, 2),
        ("add", False, 2, 2, 1e-8),
        ("div", False, 0, 0, 2),
    )
    for dtype in ("bf16", "fp32"):
        for shape in SHAPES:
            told = f"{shape} {dtype}"
            yield of(f"fill {told}", fill, dtype, shape, [])
            yield of(f"times a scalar {told}", by, dtype, shape, [shape])
            yield of(f"add {told}", add, dtype, shape, [shape, shape])
            for op in ("exp", "tanh", "erf", "pow"):
                operands = (0, 1.7) if op == "pow" else (0,)
                one = steps_of(leaf, (op, False, 0, *operands))
                yield of(f"{op} {told}", one, dtype, shape, [shape])
            yield of(f"nine steps on three {told}", adam, dtype, shape, [shape] * 3)
            if len(shape) > 1:
                row = (1,) * (len(shape) - 1) + shape[-1:]
                yield of(f"add a row {told}", add, dtype, shape, [shape, row])
                column = shape[:-1] + (1,)
                yield of(f"add a column {told}", add, dtype, shape, [shape, column])
                what = f"add, row layout {told}"
                yield of(what, add, dtype, shape, [shape, shape], False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megabytes", type=int, default=2048)
    args = parser.parse_args()
    memory = Memory(args.megabytes, card_base())
    drawn = list(cases(memory))
    times, failed = memory.run_on_card([c[1] for c in drawn], "bench_map", repeat=5)
    for i, (what, commands, elements) in enumerate(drawn):
        if i in failed or None in times[i]:
            print(f"{what:42} {failed.get(i, 'not run')}")
            continue
        us, cores = sum(times[i]), commands[0][1]
        share = np.ceil(elements / 1024 / CORES) * 1024
        each = f"{us * 1000 / share:7.2f} ns an element of a core"
        print(f"{what:42} {us:9.1f} us {each}  {cores} cores")


if __name__ == "__main__":
    sys.exit(main())
