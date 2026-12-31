"""Classes of a user's own on tensors of any size, on a card: a product, a gated
product, a residual and a handler's gate on drawn shapes, some with batch dims, and
threads and a handler of two results each. The inputs are logarithms, so that past their
edges they hold what the logarithm of the zeros there gave, -inf. Each result against
float64 and torch's own calls, then all again in reverse, from the calls that are kept:
bit for bit the same, though some shapes differ only in what they hold of one tile.

On two cards each input is split along a drawn dim or whole, and both cards' copies of
a result are looked at.

    KOMOREBI_NN_CARDS=1 kmr prebuild --cards 0 tests/kernels/own_sizes_on_card.py
    KOMOREBI_NN_CARDS=1 python tests/kernels/own_sizes_on_card.py  # --seed another draw
"""

import argparse
import sys
from pathlib import Path

import komorebi as km
import numpy as np
import torch
import torch.nn.functional as F

import komorebi_nn

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2] / "examples")]
from own_kernel_thread import product, residual  # noqa: E402
from own_on_card import Gate, MatMul  # noqa: E402


class Both(km.Program):
    """y = r + (x w) silu(x v) g and z = x w - r, of two sums, own tiles and one row."""

    K = km.constant()
    x: km.Tensor
    w: km.Tensor
    v: km.Tensor
    r: km.Tensor
    g: km.Tensor
    y: km.Tensor
    z: km.Tensor

    @km.thread
    def tile(self, i, j):
        """A tile of each."""
        up = km.Held[km.fp32, 32, 32]()
        gate = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            up += self.x.tiles[i, k] @ self.w.tiles[k, j]
            gate += self.x.tiles[i, k] @ self.v.tiles[k, j]
        r = self.r.tiles[i, j]
        self.y.tiles[i, j] = r + up * km.silu(gate) * self.g.tiles[0, j].row()
        self.z.tiles[i, j] = up - r


class Sums(km.Program):
    """y = x w and z = x v, each a sum as it is."""

    K = km.constant()
    x: km.Tensor
    w: km.Tensor
    v: km.Tensor
    y: km.Tensor
    z: km.Tensor

    @km.thread
    def tile(self, i, j):
        """A tile of each."""
        one = km.Held[km.fp32, 32, 32]()
        other = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            one += self.x.tiles[i, k] @ self.w.tiles[k, j]
            other += self.x.tiles[i, k] @ self.v.tiles[k, j]
        self.z.tiles[i, j] = other
        self.y.tiles[i, j] = one


class Parts(km.Program):
    """y = silu(h) g and z = h + g."""

    @km.handler
    def parts(self, h: km.Tensor, g: km.Tensor, y: km.Tensor, z: km.Tensor):
        """A core's part of both."""
        mine = self.partition(y.pages)
        first = km.Stream(y[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            first.push(km.silu(a) * b)
        second = km.Stream(z[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            second.push(a + b)


HANDLERS = ("gate", "a handler's two")
BATCHES = ((), (1,), (2,), (3,), (2, 2), (5,))
matmul = komorebi_nn.kernel(
    MatMul,
    y=lambda x, w: (*x.shape[:-1], w.shape[-1]),
    K=lambda x, w: -(-x.shape[-1] // 32),
)
gate = komorebi_nn.kernel(Gate, y=lambda h, g: h.shape)


def as_product(x, w, *_):
    return (*x.shape[:-1], w.shape[-1])


def begun(x, *_):
    return -(-x.shape[-1] // 32)


both = komorebi_nn.kernel(Both, y=as_product, z=as_product, K=begun)
sums = komorebi_nn.kernel(Sums, y=as_product, z=as_product, K=begun)
parts = komorebi_nn.kernel(Parts, y=lambda h, g: h.shape, z=lambda h, g: h.shape)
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
    "two results": (
        both,
        lambda x, w, v, r, g: (r + (x @ w) * F.silu(x @ v) * g, x @ w - r),
        lambda b, n, k, m: [(*b, n, k), (k, m), (k, m), (*b, n, m), (1, m)],
    ),
    "two sums": (
        sums,
        lambda x, w, v: (x @ w, x @ v),
        lambda b, n, k, m: [(*b, n, k), (k, m), (k, m)],
    ),
    "a handler's two": (
        parts,
        lambda h, g: (F.silu(h) * g, h + g),
        lambda b, n, k, m: [(*b, n, m), (*b, n, m)],
    ),
}


ALIKE = (  # rows, inner, columns that take the same tiles
    ((), 77, 100, 50),
    ((1,), 77, 100, 50),
    ((), 96, 128, 64),
    ((3,), 32, 128, 64),
    ((3,), 9, 101, 33),
)


def draw(count, seed):
    """(case, dtype, sizes): sides of every length, small ones as often as large."""
    rng = np.random.default_rng(seed)
    out = [("product", torch.bfloat16, ((), 1, 1, 1))]
    pairs = [(name, sizes) for name in ("two results", "gate") for sizes in ALIKE]
    out += [(name, torch.bfloat16, sizes) for name, sizes in pairs]
    while len(out) < count:
        name = list(CASES)[len(out) % len(CASES)]
        kind = (torch.bfloat16, torch.float32)[name in HANDLERS and rng.integers(2)]
        sides = (int(np.exp(rng.uniform(0, np.log(most)))) for most in (400, 700, 900))
        out.append((name, kind, (BATCHES[rng.integers(len(BATCHES))], *sides)))
    return out


def inputs(name, kind, sizes, seed):
    """The case's inputs on the card, -inf past their edges."""
    rng = torch.Generator().manual_seed(seed)
    values = (2 * torch.rand(s, generator=rng) - 1 for s in CASES[name][2](*sizes))
    made = [torch.log(torch.exp(each).to(kind).to("tt")) for each in values]
    dims = (int(torch.randint(-1, each.dim(), (), generator=rng)) for each in made)
    return [
        each if dim < 0 or each.shape[dim] < 2 else komorebi_nn.shard(each, dim)
        for each, dim in zip(made, dims, strict=True)
    ]


def tupled(made):
    return made if isinstance(made, tuple) else (made,)


def alike(made):
    """Whether every card holds the same results: a split one is a part of each's."""
    return all(
        torch.equal(komorebi_nn.shard(each, dim).cpu(), each.cpu())
        for each in tupled(made)
        for dim in range(each.dim())
        if each.shape[dim] > 1
    )


def off(got, want):
    """The largest root mean square error of a result, of its values'."""
    got, want = tupled(got), tupled(want)
    if [each.shape for each in got] != [each.shape for each in want]:
        return float("inf")
    return max(
        float((one.cpu().double() - w).norm() / w.norm().clamp(min=1e-30))
        for one, w in zip(got, want, strict=True)
    )


def main():
    """Builds every case, then runs them; says how many are wrong."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=5)
    given = parser.parse_args()
    cases = draw(given.shapes, given.seed)
    for name, kind, sizes in cases:
        kernel, _, shapes = CASES[name]
        kernel.build(*((shape, kind) for shape in shapes(*sizes)))
    wrong = split = 0
    kept = []
    for number, (name, kind, sizes) in enumerate(cases):
        kernel, plain, _ = CASES[name]
        on = inputs(name, kind, sizes, number)
        want = plain(*(each.cpu().double() for each in on))
        split += sum("Sharded" in komorebi_nn.placement(each) for each in on)
        made = kernel(*on)
        kept.append((name, sizes, on, made))
        error, beside = off(made, want), off(plain(*on), want)
        bad = not alike(made) or not error < max(
            2 * beside, 6e-3 if kind == torch.bfloat16 else 1e-3
        )
        wrong += bad
        said = "WRONG " if bad else ""
        print(f"{said}{name} {sizes} {kind}: {error:.1e}, torch's calls {beside:.1e}")
    for name, sizes, on, made in reversed(kept):
        pairs = zip(tupled(CASES[name][0](*on)), tupled(made), strict=True)
        if not all(torch.equal(again.cpu(), first.cpu()) for again, first in pairs):
            wrong += 1
            print(f"WRONG {name} {sizes}: another result when called again")
    print(f"{len(cases) - wrong} of {len(cases)} right; {split} inputs were split")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
