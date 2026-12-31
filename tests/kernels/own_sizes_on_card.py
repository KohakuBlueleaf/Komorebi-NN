"""Classes of a user's own on tensors of any size, on a card: a product, a gated
product, a residual and a handler's gate on drawn shapes, some with batch dims. The
inputs are logarithms, so that past their edges they hold what the logarithm of the
zeros there gave, -inf. Each result against float64 and torch's own calls.

    KOMOREBI_NN_CARDS=1 kmr prebuild --cards 0 tests/kernels/own_sizes_on_card.py
    KOMOREBI_NN_CARDS=1 python tests/kernels/own_sizes_on_card.py  # --seed another draw
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import komorebi_nn

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2] / "examples")]
from own_kernel_thread import product, residual  # noqa: E402
from own_on_card import Gate, MatMul  # noqa: E402

BATCHES = ((), (1,), (2,), (3,), (2, 2), (5,))
matmul = komorebi_nn.kernel(
    MatMul,
    y=lambda x, w: (*x.shape[:-1], w.shape[-1]),
    K=lambda x, w: -(-x.shape[-1] // 32),
)
gate = komorebi_nn.kernel(Gate, y=lambda h, g: h.shape)
CASES = {  # the kernel, the same in torch, its inputs' shapes
    "product": (
        matmul,
        lambda x, w: x @ w,
        lambda b, n, k, m: [(*b, n, k), (k, m)],
    ),
    "gated": (
        product,
        lambda x, a, b: (x @ a) * F.silu(x @ b),
        lambda b, n, k, m: [(*b, n, k), (k, m), (k, m)],
    ),
    "residual": (
        residual,
        lambda x, w, r, g: r + (x @ w) * g,
        lambda b, n, k, m: [(*b, n, k), (k, m), (*b, n, m), (1, m)],
    ),
    "gate": (
        gate,
        lambda h, g: F.silu(h) * g,
        lambda b, n, k, m: [(*b, n, m), (*b, n, m)],
    ),
}


def draw(count, seed):
    """(case, dtype, sizes): sides of every length, small ones as often as large."""
    rng = np.random.default_rng(seed)
    out = [("product", torch.bfloat16, ((), 1, 1, 1))]
    while len(out) < count:
        name = list(CASES)[len(out) % len(CASES)]
        kind = (torch.bfloat16, torch.float32)[name == "gate" and rng.integers(2)]
        sides = (int(np.exp(rng.uniform(0, np.log(most)))) for most in (400, 700, 900))
        out.append((name, kind, (BATCHES[rng.integers(len(BATCHES))], *sides)))
    return out


def inputs(name, kind, sizes, seed):
    """The case's inputs on the card, -inf past their edges."""
    rng = torch.Generator().manual_seed(seed)
    values = (2 * torch.rand(s, generator=rng) - 1 for s in CASES[name][2](*sizes))
    return [torch.log(torch.exp(each).to(kind).to("tt")) for each in values]


def off(got, want):
    """The root mean square error, of the values'."""
    return float((got.double() - want).norm() / want.norm().clamp(min=1e-30))


def main():
    """Builds every case, then runs them; says how many are wrong."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=5)
    given = parser.parse_args()
    cases = draw(given.shapes, given.seed)
    for name, kind, sizes in cases:
        kernel, _, shapes = CASES[name]
        kernel.build(*((shape, kind) for shape in shapes(*sizes)))
    wrong = 0
    for number, (name, kind, sizes) in enumerate(cases):
        kernel, plain, _ = CASES[name]
        on = inputs(name, kind, sizes, number)
        want = plain(*(each.cpu().double() for each in on))
        got, beside = kernel(*on).cpu(), off(plain(*on).cpu(), want)
        error = off(got, want) if got.shape == want.shape else float("inf")
        bad = not error < max(2 * beside, 6e-3 if kind == torch.bfloat16 else 1e-3)
        wrong += bad
        said = "WRONG " if bad else ""
        print(f"{said}{name} {sizes} {kind}: {error:.1e}, torch's calls {beside:.1e}")
    print(f"{len(cases) - wrong} of {len(cases)} right")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
