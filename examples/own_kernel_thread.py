"""Products as a class with a thread: what one tile of the result is. The division
among the cores, what is read once and handed on, and the rounds where the sums do not
fit a core, follow from the indices and the shapes.

    kmr prebuild --cards 0 examples/own_kernel_thread.py   # builds it off the card
    python examples/own_kernel_thread.py
"""

import komorebi as km
import torch
import torch.nn.functional as F

import komorebi_nn


@km.tile_function
def gated(up, gate):
    """The end of the first class, on each tile once its two sums are whole."""
    return up * km.silu(gate)


class GatedProduct(km.Program):
    """y = (x @ a) * silu(x @ b); x is read once for both."""

    K = km.constant()  # tiles
    x: km.Tensor
    a: km.Tensor
    b: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        """The tile (i, j) of y."""
        up = km.Held[km.fp32, 32, 32]()
        gate = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            up += self.x.tiles[i, k] @ self.a.tiles[k, j]
            gate += self.x.tiles[i, k] @ self.b.tiles[k, j]
        self.y.tiles[i, j] = gated(up, gate)


class Residual(km.Program):
    """y = r + (x @ w) * g, g one row for all."""

    K = km.constant()
    x: km.Tensor
    w: km.Tensor
    r: km.Tensor
    g: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        """The tile (i, j) of y; of g, its first row for every row."""
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = self.r.tiles[i, j] + total * self.g.tiles[0, j].row()


product = komorebi_nn.kernel(
    GatedProduct,
    y=lambda x, a, b: (*x.shape[:-1], a.shape[-1]),
    K=lambda x, a, b: -(-x.shape[-1] // 32),
)
residual = komorebi_nn.kernel(
    Residual,
    y=lambda x, w, r, g: r.shape,
    K=lambda x, w, r, g: -(-x.shape[-1] // 32),
)


def main():
    """Both beside torch in float64, and how the first was divided."""
    n, inner, m = 256, 512, 1024
    torch.manual_seed(0)
    kinds = [((n, inner), 1), ((inner, m), 1 / 16), ((inner, m), 1 / 16)]
    x, a, b = ((torch.randn(s) * c).to(torch.bfloat16) for s, c in kinds)
    r, g = (torch.randn(rows, m).to(torch.bfloat16) for rows in (n, 32))
    cases = (
        ("gated product", product, (x, a, b), lambda x, a, b: (x @ a) * F.silu(x @ b)),
        ("residual", residual, (x, a, r, g), lambda x, w, r, g: r + (x @ w) * g[:1]),
    )
    for _, kernel, given, _ in cases:
        kernel.build(*given)
    print(product.planned(x, a, b).made[0].report())
    for name, kernel, given, formula in cases:
        mine = kernel(*(t.to("tt") for t in given)).cpu().double()
        right = formula(*(t.double() for t in given))
        error = (mine - right).pow(2).mean().sqrt() / right.pow(2).mean().sqrt()
        print(f"{name}: error {error:.1e} of the result")


if __name__ == "__main__":
    main()
