"""Times and errors of products of named shapes on a card, beside the planner's
estimate: python contract_times.py [--shapes NAME ..] [--phases 1 2 3 4]."""

import argparse

import card
import numpy as np
from contract_card import (
    BASE,
    PRODUCT,
    Memory,
    as_floats,
    as_words,
    correlate,
    fidelity,
)

# name: (a's sizes, b's sizes), or (batch, channels, outputs, size, kernel, stride, pad)
SHAPES = {
    "1024 cubed": ([1024, 1024], [1024, 1024]),
    "4096 cubed": ([4096, 4096], [4096, 4096]),
    "32 x 4096 x 4096": ([32, 4096], [4096, 4096]),
    "1024 x 4096 x 4096": ([1024, 4096], [4096, 4096]),
    "128 x 896 x 128": ([128, 896], [896, 128]),
    "64 of 256 cubed": ([64, 256, 256], [64, 256, 256]),
    "3x3, 512 to 512, 64 x 64": (1, 512, 512, [64, 64], [3, 3], 1, 1),
    "3x3, 320 to 320, 64 x 64": (1, 320, 320, [64, 64], [3, 3], 1, 1),
    "1x1, 512 to 512, 64 x 64": (1, 512, 512, [64, 64], [1, 1], 1, 0),
    "3x3, 3 to 64, 224 x 224": (1, 3, 64, [224, 224], [3, 3], 1, 1),
    "7x7 / 2, 3 to 64, 224 x 224": (1, 3, 64, [224, 224], [7, 7], 2, 3),
    "3x3x3, 256 to 256, 8 x 60 x 90": (1, 256, 256, [8, 60, 90], [3, 3, 3], 1, 1),
    "3, 512 to 512, 4096": (1, 512, 512, [4096], [3], 1, 1),
}


def tensor(memory, rng, dtype, shape):
    words = as_words(rng.standard_normal(shape).astype(np.float32), dtype)
    return card.Tensor(memory, dtype, shape, True).store(words), as_floats(words, dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="*", default=list(SHAPES))
    parser.add_argument("--phases", nargs="*", type=int, default=[4])
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--no-errors", action="store_true")
    parser.add_argument("--positive", action="store_true", help="operands of one sign")
    args = parser.parse_args()
    rng, memory = np.random.default_rng(0), Memory(1024, BASE)
    calls, rows = [], []
    for name in args.shapes:
        shape = SHAPES[name]
        if len(shape) == 2:
            (a, left), (b, right) = (tensor(memory, rng, args.dtype, s) for s in shape)
            out_shape = [*shape[0][:-1], shape[1][-1]]
        else:
            batch, channels, outputs, size, kernel, stride, pad = shape
            pixels = batch * int(np.prod(size))
            a, left = tensor(memory, rng, args.dtype, [pixels, channels])
            taps = int(np.prod(kernel))  # the weights as a product reads them
            b, right = tensor(memory, rng, args.dtype, [taps, channels, outputs])
            out_size = [
                (n + 2 * pad - k) // stride + 1
                for n, k in zip(size, kernel, strict=True)
            ]
            out_shape = [batch * int(np.prod(out_size)), outputs]
        for phases in args.phases:
            out = card.Tensor(memory, args.dtype, out_shape, True)
            if len(shape) == 2:
                words = [*a.words(), *b.words(), *out.words()]
                plan = memory.plan(
                    "nn_plan_matmul", words, 0, 0, 0, 0, 0, fidelity(phases)
                )
            else:
                inner = [int(np.prod(size[i + 1 :])) for i in range(len(size))]
                x_view = [batch, channels, *size], [
                    pixels // batch * channels, 1, *(channels * i for i in inner)
                ]  # fmt: skip
                each = [int(np.prod(kernel[i + 1 :])) for i in range(len(kernel))]
                w_view = [outputs, channels, *kernel], [
                    1, outputs, *(channels * outputs * i for i in each)
                ]  # fmt: skip
                window = [batch, outputs, *out_size]
                window += [v for v in (stride, pad, 1) for _ in size]
                words = [*a.words(*x_view), *b.words(*w_view), *out.words()]
                plan = memory.plan(
                    "nn_plan_conv", words, memory.words(window), 0, 0, fidelity(phases)
                )
            calls.append(plan)
            rows.append((name, shape, phases, left, right, out, memory.estimate()))
    times, failed, said = memory.run_on_card(calls, "times", args.repeat)
    print(said["times"])
    print(
        "| shape | HiFi | us | estimate (compute, DRAM, movers) | rms | largest "
        "| bias |"
    )
    for call, plan, us, row in zip(range(len(rows)), calls, times, rows, strict=True):
        name, shape, phases, left, right, out, e = row
        errors = ""
        if call not in failed and not args.no_errors:
            got = as_floats(out.load(), args.dtype)
            if len(shape) == 2:
                want, scale = left @ right, np.abs(left) @ np.abs(right)
            else:
                batch, channels, outputs, size, kernel, stride, pad = shape
                x = np.moveaxis(left.reshape(batch, *size, channels), -1, 1)
                w = right.reshape(*kernel, channels, outputs)
                w = np.moveaxis(w, (-1, -2), (0, 1))
                how = [stride] * len(size), [pad] * len(size), [1] * len(size)
                sizes = [
                    (n + 2 * pad - k) // stride + 1
                    for n, k in zip(size, kernel, strict=True)
                ]
                want, scale = (
                    np.moveaxis(correlate(f(x), f(w), *how, sizes), 1, -1)
                    for f in (np.float64, np.abs)
                )
            miss = (got.reshape(want.shape) - want) / scale
            toward = np.mean(miss * np.sign(want))
            errors = (
                f"2^{np.log2(np.sqrt(np.mean(miss**2))):.2f} | "
                f"2^{np.log2(np.abs(miss).max()):.2f} | {toward:+.1e}"
            )
        product = [t for t, c in zip(us, plan, strict=True) if c[0] == PRODUCT][0]
        copies = sum(t or 0 for t, c in zip(us, plan, strict=True) if c[0] != PRODUCT)
        print(
            f"| {name} | {phases} | {product} | {e[0]:.1f} ({e[1]:.1f}, {e[2]:.1f}, "
            f"{e[3]:.1f}) | {errors} |"
            + (f" copies {copies:.1f}" if copies else "")
            + (f" {failed[call]}" if call in failed else "")
        )


if __name__ == "__main__":
    main()
