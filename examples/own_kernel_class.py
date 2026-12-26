"""The gate of own_kernel.py as a class of Komorebi: what a kernel is when it is more
than a formula. Each core takes its part of the tiles, reads them four at a time and
writes them; which tiles a core takes, and in what order, is yours to say.

    kmr prebuild --cards 0 examples/own_kernel_class.py   # builds it off the card
    python examples/own_kernel_class.py
"""

import komorebi as km
import torch
import torch.nn.functional as F
from own_kernel import gated, gated_slope

import komorebi_nn


class Gate(km.Program):
    """y = silu(h) * g, tile by tile."""

    @km.handler
    def gate(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        """A core's part, four tiles at a time."""
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            out.push(gated(a, b))


@km.tile_function
def slope_of_h(d, h, g):
    """The first of the two gradients: a class gives one result."""
    return gated_slope(d, h, g)[0]


class GateSlope(km.Program):
    """The gradient of h: d is the gradient of y."""

    @km.handler
    def slope(self, d: km.Tensor, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        """A core's part, four tiles at a time."""
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b, c in zip(
            km.Stream(d[mine], block=4),
            km.Stream(h[mine], block=4),
            km.Stream(g[mine], block=4),
        ):
            out.push(slope_of_h(a, b, c))


slope = komorebi_nn.kernel(GateSlope, y=lambda d, h, g: h.shape)
gate = komorebi_nn.kernel(
    Gate,
    y=lambda h, g: h.shape,
    # the gradient of g is silu(h) * d: the gate again
    grad=lambda d, h, g: (slope(d, h, g), gate(h, d)),
)


def main():
    """The kernel beside torch's operators: the result and both gradients."""
    kinds = ((64, 512), torch.bfloat16)
    gate.build(kinds, kinds)
    slope.build(kinds, kinds, kinds)
    torch.manual_seed(0)
    h, g, d = (torch.randn(64, 512, dtype=torch.bfloat16) for _ in range(3))
    results = []
    for place, call in (("tt", gate), ("cpu", lambda h, g: F.silu(h) * g)):
        dtype = torch.bfloat16 if place == "tt" else torch.float64
        a, b = (t.to(place, dtype).requires_grad_() for t in (h, g))
        y = call(a, b)
        y.backward(d.to(place, dtype))
        results.append([t.detach().cpu().double() for t in (y, a.grad, b.grad)])
    for name, mine, right in zip(
        ("y", "gradient of h", "gradient of g"), *results, strict=True
    ):
        error = (mine - right).abs().max() / right.abs().max()
        print(f"{name}: largest error {error:.1e}")


if __name__ == "__main__":
    main()
