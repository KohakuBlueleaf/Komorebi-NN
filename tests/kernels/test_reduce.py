"""Random reductions over any dimensions, of any layout, dtype and view: planned on the
host, or with --card run too: sums, means, products and variances against float64, the
others exact."""

import argparse
import ctypes
import sys

import numpy as np
from card import CORES, Memory, card_base, from_bf16, to_bf16
from map_cases import Operand, Program, full_shape, target, wrap

OPS = ["sum", "mean", "prod", "max", "min", "argmax", "argmin", "var"]
U = 2.0**-24
# groups that begin and end inside a page, so that neighbours share them
TURNS = [
    [7, 1, 300],
    [7, 33, 300],
    [3, 300, 7],
    [300, 7, 33],
    [5, 2000, 3],
    [2, 77, 1, 320],
]


class Case:
    def __init__(self, plan, outputs, told):
        (self.words, self.more), self.outputs, self.told = plan, outputs, told


def values_of(rng, op, dtype, count):
    """How an operand of `dtype` is drawn for `op` over `count` elements."""

    def draw(shape):
        if dtype == "i32":
            wide = rng.integers(-(2**31), 2**31, shape)
            return (wide >> int(rng.integers(0, 30))).astype(np.int32)
        if dtype == "u8":
            return rng.integers(0, 2, shape).astype(np.uint8)
        if op == "prod":
            most = min(1, 60 / count)  # no part of the product overflows
            x = 2.0 ** rng.uniform(-most, most, shape) * rng.choice([-1, 1], shape)
        else:
            x = rng.normal(
                rng.choice([0, 0, 3, -100]), rng.choice([1, 1e-3, 50]), shape
            )
        if op in OPS[3:7]:
            x = np.where(rng.random(shape) < 0.3, np.round(x), x)  # equal ones
            if rng.random() < 0.2:
                odd = rng.choice([np.nan, np.inf, -np.inf, 0.0, -0.0], shape)
                x = np.where(rng.random(shape) < 0.01, odd, x)
        x = x.astype(np.float32)
        return to_bf16(x).reshape(shape) if dtype == "bf16" else x

    return draw


def one(rng, memory, most, sizes=None):
    sizes = sizes or full_shape(rng, most)
    if not sizes:
        sizes = [1]
    rank, op = len(sizes), str(rng.choice(OPS))
    dims = int(rng.integers(1, 2**rank)) if rng.random() < 0.9 else 2**rank - 1
    kinds = ["bf16", "fp32", "fp32", "i32", "u8"][: 3 if op in ("mean", "var") else 5]
    dtype = str(rng.choice(kinds))
    whole = dtype in ("i32", "u8")
    operand = Operand(
        rng, memory, dtype, sizes, values_of(rng, op, dtype, np.prod(sizes))
    )
    x = np.broadcast_to(operand.seen, sizes)
    x = from_bf16(x).reshape(sizes) if dtype == "bf16" else x
    x = x.astype(np.int64 if whole else np.float64)
    program = Program()
    program.step("input", whole, 0, 0)
    if rng.random() < 0.3 and op != "prod":  # a program of more than its input
        program.step("add", whole, 1, 0, 0)
        program.output(1, whole)
        x = wrap(x + x) if whole else x + x
    else:
        program.output(0, whole)
    axes = tuple(d for d in range(rank) if dims >> d & 1)
    kept = [1 if d in axes else n for d, n in enumerate(sizes)]
    correction = float(rng.integers(0, 2)) if op == "var" else 0.0
    second = op in ("max", "min", "var") and rng.random() < 0.4
    tiles, outputs, views = bool(rng.integers(2)), [], []
    drop = rng.random() < 0.5
    for value, kind, loose in results(op, x, axes, correction, second, dtype):
        if kind == "float":
            kind = str(rng.choice(["fp32", "fp32", "bf16"]))
        shape = [n for d, n in enumerate(kept) if d not in axes] if drop else kept
        out, words, holds = target(rng, memory, kind, shape, tiles)
        outputs.append((out, holds, value.reshape(shape), loose))
        views.append(words)
    words, (counts, scalars) = program.words([operand.words], views, sizes)
    counts = (ctypes.c_int * 5)(*counts, rank)
    more = (counts, scalars, OPS.index(op), dims, ctypes.c_double(correction))
    told = f"{op} of {sizes} {dtype} over {axes}"
    return Case((words, more), outputs, told)


def results(op, x, axes, correction, second, dtype):
    """Of each output the values, their dtype, the error allowed (None: exact)."""
    n = int(np.prod([x.shape[d] for d in axes]))
    kind = "i32" if dtype in ("i32", "u8") else "float"
    size = (np.log2(n) + 8) * U
    with np.errstate(all="ignore"):
        if op in ("sum", "mean"):
            by = n if op == "mean" else 1
            loose = size * np.abs(x).sum(axes, keepdims=True) / by
            value = x.sum(axes, keepdims=True) / by if op == "mean" else None
            value = x.sum(axes, keepdims=True) if value is None else value
            yield value if kind == "float" else wrap(value), kind, loose
        elif op == "prod":
            if kind == "i32":
                value = np.ones([1 if d in axes else m for d, m in enumerate(x.shape)])
                value = value.astype(np.uint64)
                flat = np.moveaxis(x, axes, range(-len(axes), 0))
                flat = flat.reshape(*flat.shape[: x.ndim - len(axes)], -1)
                value = np.multiply.reduce(flat.astype(np.uint64), -1).reshape(
                    value.shape
                )
                yield wrap((value & 0xFFFFFFFF).astype(np.int64)), kind, None
            else:
                value = x.prod(axes, keepdims=True)
                yield value, kind, max(size, n * U) * np.abs(value)
        elif op == "var":
            value = x.var(axes, keepdims=True) * n
            value = value / (n - correction) if n > correction else value * np.inf
            # one pass in fp32: it loses as many digits as the mean has more than the
            # deviation
            far = np.abs(x.mean(axes, keepdims=True)) * np.abs(value) ** 0.5
            yield value, "float", 2.0**-18 * np.abs(value) + 4 * U * far
            if second:
                mean = x.mean(axes, keepdims=True)
                yield mean, "float", size * np.abs(x).mean(axes, keepdims=True)
        else:
            most = op.endswith("max")
            flat = np.moveaxis(x, axes, range(-len(axes), 0))
            flat = flat.reshape(*flat.shape[: x.ndim - len(axes)], -1)
            place = flat.argmax(-1) if most else flat.argmin(-1)
            shape = [1 if d in axes else m for d, m in enumerate(x.shape)]
            if not op.startswith("arg"):
                yield (
                    (flat.max(-1) if most else flat.min(-1)).reshape(shape),
                    kind,
                    None,
                )
            if op.startswith("arg") or second:
                yield place.reshape(shape), "i32", None


def judge(case):
    """(the largest part of the error allowed, elements beyond it or written beside)."""
    worst, wrong = 0.0, 0
    for out, holds, want, loose in case.outputs:
        got = out.load()
        beside = np.ones(got.size, bool)
        beside[out.places.reshape(-1)] = False
        wrong += (
            int((got.reshape(-1) != holds.reshape(-1))[beside].sum())
            if out.dtype not in ("fp32", "bf16")
            else int(
                got.reshape(-1)[beside].tobytes() != holds.reshape(-1)[beside].tobytes()
            )
        )
        got = got.reshape(-1)[out.places]
        if out.dtype in ("i32", "u8"):
            wrong += int((got != want).sum())
            continue
        if out.dtype == "bf16":
            got = from_bf16(got).reshape(want.shape)
        got = got.astype(np.float64)
        with np.errstate(all="ignore"):
            single = want.astype(np.float32).astype(np.float64)
            same = (got == single) | (np.isnan(got) & np.isnan(want))
            if out.dtype == "bf16":
                near = from_bf16(to_bf16(want.astype(np.float32))).reshape(want.shape)
                same |= got == near
            error = np.abs(got - want)
            if loose is None:
                wrong += int((~same).sum())
                continue
            room = loose.reshape(want.shape)
            room = room + np.abs(want) * (2.0**-8 if out.dtype == "bf16" else 0)
            part = np.where(same, 0, error / np.maximum(room, 2.0**-126))
        part = np.where(np.isfinite(part), part, np.inf)
        worst = max(worst, float(part.max(initial=0)))
        wrong += int((part > 1).sum())
    return worst, wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cores", type=int, default=CORES)
    parser.add_argument("--most", type=int, default=3000, help="elements of a tensor")
    parser.add_argument("--turns", type=int, default=60, help="cases of TURNS, first")
    parser.add_argument("--megabytes", type=int, default=1024)
    parser.add_argument("--card", action="store_true")
    args = parser.parse_args()
    base = card_base() if args.card else 4096
    memory = Memory(args.megabytes, base, args.cores, 8)
    cases, calls = [], []
    for i in range(args.cases):
        rng, start = np.random.default_rng((args.seed, i)), memory.next
        try:
            named = TURNS[i % len(TURNS)] if i < args.turns else None
            case = one(rng, memory, args.most, named)
            calls.append(memory.plan("nn_plan_reduce", case.words, *case.more))
            cases.append(case)
        except MemoryError:
            memory.next = start
    commands = sum(map(len, calls))
    if not args.card:  # a reduction needs a card's math
        print(f"planned {len(cases)} cases, {commands} commands")
        return False
    _, failed = memory.run_on_card(calls, "reduce")
    wrong, worst = 0, {}
    for i, case in enumerate(cases):
        part, bad = judge(case)
        op = case.told.split()[0]
        worst[op] = max(worst.get(op, 0), part)
        if i in failed or bad:
            wrong += 1
            if wrong <= 12:
                kernels = [command[:2] for command in calls[i]]
                print(
                    f"case {i}: {case.told}: {failed.get(i, bad)} {part:.3g} {kernels}"
                )
    print("the largest part of the error allowed:", end=" ")
    print({op: round(x, 3) for op, x in sorted(worst.items())})
    print(f"ran {len(cases)} cases, {commands} commands, wrong {wrong}")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
