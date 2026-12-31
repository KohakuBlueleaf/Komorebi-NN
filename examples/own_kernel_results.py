"""One class of Komorebi with two results in a small model: a gated product that also
gives its gate's values, which the loss keeps small. The model runs as it is and under
torch.compile, forward and backward, beside torch in float64.

    kmr prebuild --cards 0 examples/own_kernel_results.py
    python examples/own_kernel_results.py
"""

import komorebi as km
import torch
import torch.nn.functional as F

import komorebi_nn


@km.tile_function
def gated(up, gate):
    """The first result, on each tile once its two sums are whole."""
    return up * km.sigmoid(gate)


class GatedAndGate(km.Program):
    """y = (x @ a) * sigmoid(x @ b), and z = x @ b."""

    K = km.constant()  # tiles
    x: km.Tensor
    a: km.Tensor
    b: km.Tensor
    y: km.Tensor
    z: km.Tensor

    @km.thread
    def tile(self, i, j):
        """The tile (i, j) of both."""
        up = km.Held[km.fp32, 32, 32]()
        gate = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            up += self.x.tiles[i, k] @ self.a.tiles[k, j]
            gate += self.x.tiles[i, k] @ self.b.tiles[k, j]
        self.y.tiles[i, j] = gated(up, gate)
        self.z.tiles[i, j] = gate


def slopes(dy, dz, x, a, b):
    """The gradients of x, a and b from those of y and z: torch's own operators."""
    up, gate = x @ a, torch.sigmoid(x @ b)
    d_up, d_gate = dy * gate, dy * up * gate * (1 - gate) + dz
    turned = x.flatten(0, -2).mT
    return (
        d_up @ a.mT + d_gate @ b.mT,
        turned @ d_up.flatten(0, -2),
        turned @ d_gate.flatten(0, -2),
    )


def shape(x, a, b):
    """Of either result."""
    return (*x.shape[:-1], a.shape[-1])


both = komorebi_nn.kernel(
    GatedAndGate,
    y=shape,
    z=shape,
    K=lambda x, a, b: -(-x.shape[-1] // 32),
    grad=slopes,
)


class Layer(torch.nn.Module):
    """A gated layer and a projection back; `op` gives the product and its gate."""

    def __init__(self, op, wide, inner):
        super().__init__()
        self.op = op
        self.a = torch.nn.Parameter(torch.randn(wide, inner) / wide**0.5)
        self.b = torch.nn.Parameter(torch.randn(wide, inner) / wide**0.5)
        self.back = torch.nn.Parameter(torch.randn(inner, wide) / inner**0.5)

    def forward(self, x):
        """What the layer adds to x, and how open its gate is."""
        y, z = self.op(x * 0.5, self.a, self.b)
        return x + y @ self.back, (z * z).mean()


def in_torch(x, a, b):
    """The class with torch's calls."""
    gate = x @ b
    return (x @ a) * torch.sigmoid(gate), gate


def step(model, x):
    """The loss of one step and the gradients it leaves."""
    model.zero_grad()
    out, opened = model(x)
    loss = F.mse_loss(out.float(), torch.ones_like(out).float()) + opened.float()
    loss.backward()
    return [loss.detach(), *(p.grad for p in model.parameters())]


def main():
    """The model on the card, eager and compiled, against float64."""
    batch, rows, wide, inner = 2, 77, 100, 150
    torch.manual_seed(0)
    x = torch.randn(batch, rows, wide)
    plain = Layer(in_torch, wide, inner)
    kinds = [(x.shape, torch.bfloat16), *[((wide, inner), torch.bfloat16)] * 2]
    both.build(*kinds)
    layer = Layer(both, wide, inner)
    layer.load_state_dict(plain.state_dict())
    layer, on = layer.to("tt", torch.bfloat16), x.to("tt", torch.bfloat16)
    want = step(plain.double(), x.double())
    names = ["loss", *(name for name, _ in plain.named_parameters())]
    for how, model in (("eager", layer), ("compiled", torch.compile(layer))):
        for _ in range(2):  # the second is a compiled model's own
            made = step(model, on)
        errors = [
            float((got.cpu().double() - w).norm() / w.norm())
            for got, w in zip(made, want, strict=True)
        ]
        said = ", ".join(f"{n} {e:.1e}" for n, e in zip(names, errors, strict=True))
        print(f"{how}: relative errors {said}")
        assert max(errors) < 3e-2


if __name__ == "__main__":
    main()
