"""How long the commands of a norm and of a softmax take on a card, at a model's shapes:
microseconds, and GB/s of what is read and written once."""

import ctypes
import sys

import numpy as np
from card import WORDS, Memory, Tensor, card_base

KERNELS = ("copy", "blocks", "map", "reduce", "product", "attention", "normalize")
SHAPES = {  # the norms' views: sizes, dims, the weight's, tiles
    "LayerNorm of tokens": ((4, 1024, 1280), (2,), (1, 1, 1280), True),
    "LayerNorm of an image's": ((2, 4096, 1536), (2,), (1, 1, 1536), True),
    "LayerNorm of a prompt": ((2, 77, 768), (2,), (1, 1, 768), True),
    "RMSNorm of heads": ((2, 24, 4096, 64), (3,), (1, 1, 1, 64), True),
    "GroupNorm of a latent": ((2, 4096, 32, 10), (1, 3), (1, 1, 32, 10), False),
    "GroupNorm, 128 x 128": ((2, 16384, 32, 10), (1, 3), (1, 1, 32, 10), False),
    "GroupNorm, small": ((2, 256, 32, 40), (1, 3), (1, 1, 32, 40), False),
    "GroupNorm of an image": ((1, 262144, 32, 4), (1, 3), (1, 1, 32, 4), False),
}
SCORES = {
    "softmax of scores": (2, 8, 1024, 1024),
    "softmax of logits": (2, 512, 32000),
    "softmax of a row": (1, 32000),
}


def cases(memory):
    """(what, commands, bytes read and written) of every case."""
    for what, (sizes, dims, affine, tiles) in SHAPES.items():
        x, y = (Tensor(memory, "bf16", sizes, tiles) for _ in range(2))
        stats = [1 if d in dims else n for d, n in enumerate(sizes)]
        mean, rstd = (
            Tensor(memory, "fp32", stats, tiles and dims != (len(sizes) - 1,))
            for _ in range(2)
        )
        scale = [Tensor(memory, "bf16", (affine[-1],), False) for _ in range(2)]
        if not tiles:
            scale = [Tensor(memory, "bf16", affine[-2:], False) for _ in range(2)]
        steps = [int(np.prod(affine[i + 1 :])) for i in range(len(affine))]
        by = [t.words(affine, steps) for t in scale]
        views = [t.words() for t in (y, mean, rstd, x)] + by
        mask = sum(1 << d for d in dims)
        more = (1, mask, ctypes.c_double(1e-5))
        size = 2 * int(np.prod(sizes)) * WORDS["bf16"]().itemsize
        yield what, memory.plan("nn_plan_normalize", sum(views, []), *more), size
        views = [y.words(), *by, *(t.words() for t in (x, x, mean, rstd)), by[0]]
        name = "nn_plan_normalize_backward"
        yield "  its gradient", memory.plan(name, sum(views, []), mask), size * 3 // 2
    for what, sizes in SCORES.items():
        x, y = (Tensor(memory, "bf16", sizes, True) for _ in range(2))
        size = 2 * int(np.prod(sizes)) * WORDS["bf16"]().itemsize
        words = y.words() + x.words()
        yield what, memory.plan("nn_plan_softmax", words, len(sizes) - 1, 0), size


def main():
    memory = Memory(1024, card_base())
    drawn = list(cases(memory))
    times, failed = memory.run_on_card([c[1] for c in drawn], "bench_norm", repeat=5)
    for i, (what, commands, size) in enumerate(drawn):
        if i in failed or None in times[i]:
            print(f"{what:26} {failed.get(i, 'not run')}")
            continue
        us = sum(times[i])
        kinds = " + ".join(f"{t:.1f}" for t in times[i])
        run = [f"{KERNELS[c[0]]} {c[1]}" for c in commands]
        print(f"{what:26} {us:7.1f} us {size / us / 1000:6.1f} GB/s  {kinds} {run}")


if __name__ == "__main__":
    sys.exit(main())
