"""A kernel of your own in a model: the gate of a SwiGLU layer, silu(h) * g, written as
one command of the cores, with its gradient, trained on batches of three sizes.

    kmr prebuild --cards 0 examples/own_kernel.py   # builds it off the card
    python examples/own_kernel.py
"""

import time

import komorebi as km
import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn


@km.tile_function
def gated(h, g):
    """The gate of two tiles."""
    return km.silu(h) * g


@km.tile_function
def gated_slope(h, g, d):
    """d times the derivative of gated by h."""
    s = km.sigmoid(h)
    return d * g * s * (1 + h * (1 - s))


class Gate(km.Program):
    """y = silu(h) * g, tile by tile: each core its part of them."""

    @km.handler
    def gate(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        """A core's part, four tiles at a time."""
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            out.push(gated(a, b))


class GateSlope(km.Program):
    """The gradient of h: d is the gradient of y."""

    @km.handler
    def slope(self, h: km.Tensor, g: km.Tensor, d: km.Tensor, y: km.Tensor):
        """A core's part, four tiles at a time."""
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b, c in zip(
            km.Stream(h[mine], block=4),
            km.Stream(g[mine], block=4),
            km.Stream(d[mine], block=4),
        ):
            out.push(gated_slope(a, b, c))


slope = komorebi_nn.kernel(GateSlope, y=lambda h, g, d: h.shape)
gate = komorebi_nn.kernel(
    Gate,
    y=lambda h, g: h.shape,
    # the gradient of g is silu(h) * d: the gate again
    grad=lambda d, h, g: (slope(h, g, d), gate(h, d)),
)


class SwiGLU(nn.Module):
    """A SwiGLU layer, its gate the kernel or torch's own operators."""

    def __init__(self, wide, hidden):
        super().__init__()
        self.up = nn.Linear(wide, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, wide, bias=False)

    def forward(self, x, own=True):
        """The layer of `x`, a row a point."""
        h, g = self.up(x).chunk(2, dim=-1)
        return self.down(gate(h, g) if own else F.silu(h) * g)


def main():
    """The kernel beside torch's operators, then 300 steps with it."""
    kinds = torch.bfloat16
    gate.build(((64, 512), kinds), ((64, 512), kinds))
    slope.build(*[((64, 512), kinds)] * 3)
    torch.manual_seed(0)
    model = SwiGLU(256, 512).to("tt", torch.bfloat16)
    teacher = SwiGLU(256, 512).to("tt", torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # the kernel beside torch's own operators: the result and both gradients
    h, g, d = (torch.randn(64, 512, dtype=torch.bfloat16) for _ in range(3))
    results = []
    for place, call in (("tt", gate), ("cpu", lambda h, g: F.silu(h) * g)):
        dtype = kinds if place == "tt" else torch.float64
        a, b = (t.to(place, dtype).requires_grad_() for t in (h, g))
        y = call(a, b)
        y.backward(d.to(place, dtype))
        results.append([t.detach().cpu().double() for t in (y, a.grad, b.grad)])
    for name, mine, right in zip(
        ("y", "gradient of h", "gradient of g"), *results, strict=True
    ):
        error = (mine - right).abs().max() / right.abs().max()
        print(f"{name}: largest error {error:.1e}")

    for step in range(300):
        rows = (64, 256, 1024)[step % 3]
        x = torch.randn(rows, 256, device="tt", dtype=torch.bfloat16)
        with torch.no_grad():
            y = teacher(x, own=False)
        started = time.perf_counter()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step < 6 or step >= 297:
            komorebi_nn.synchronize()
            ms = (time.perf_counter() - started) * 1e3
            print(f"step {step}, {rows} rows: loss {loss.item():.4f}, {ms:.1f} ms")


if __name__ == "__main__":
    main()
