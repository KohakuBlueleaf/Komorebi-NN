"""A formula of your own in a model: the gate of a SwiGLU layer, silu(h) * g, and its
gradient, each a function of two or three numbers, trained on batches of three sizes.

    python examples/own_kernel.py
"""

import komorebi as km
import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn


@km.tile_function
def gated(h, g):
    """The gate."""
    return km.silu(h) * g


@km.tile_function
def gated_slope(d, h, g):
    """The gradients of h and of g; d is the gradient of the gate's result."""
    s = km.sigmoid(h)
    return d * g * s * (1 + h * (1 - s)), d * km.silu(h)


gate = komorebi_nn.kernel(gated, grad=gated_slope)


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
    """300 steps towards a layer that computes its gate with torch's operators."""
    torch.manual_seed(0)
    model, teacher = (SwiGLU(256, 512).to("tt", torch.bfloat16) for _ in range(2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(300):
        rows = (64, 250, 1024)[step % 3]
        x = torch.randn(rows, 256, device="tt", dtype=torch.bfloat16)
        with torch.no_grad():
            y = teacher(x, own=False)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step % 50 < 3 or step >= 297:
            print(f"step {step}, {rows} rows: loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
