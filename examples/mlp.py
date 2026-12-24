"""A small network that learns a function on `tt`, and the same one on the CPU from the
same start: python examples/mlp.py [--cards 2] [--dtype bfloat16]"""

import argparse
import copy
import time

import torch
from torch import nn

import komorebi_nn


class Mlp(nn.Module):
    """Linear, GELU, a residual block, Linear."""

    def __init__(self, inputs, width, outputs):
        super().__init__()
        self.first = nn.Linear(inputs, width)
        self.inner = nn.Linear(width, width)
        self.last = nn.Linear(width, outputs)
        self.act = nn.GELU()

    def forward(self, x):
        """The function of `x`, a point a row."""
        x = self.act(self.first(x))
        x = x + self.act(self.inner(x))
        return self.last(x)


def batches(count, size, dtype):
    """`count` batches of points in 8 dimensions and four functions of them."""
    dice = torch.Generator().manual_seed(1)
    for _ in range(count):
        x = torch.rand(size, 8, generator=dice) * 2 - 1
        y = torch.sin(3 * x[:, :4]) + x[:, 4:].square()
        yield x.to(dtype), y.to(dtype)


def train(model, data):
    """Trains `model` on `data`; its loss at each step, and the seconds a step took."""
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses, began = [], 0.0
    for step, (x, target) in enumerate(data):
        if step == 10:  # the first steps make the optimizer's state
            komorebi_nn.synchronize()
            began = time.perf_counter()
        out = model(x)
        error = out.detach() - target
        out.backward(error * (2 / error.numel()))  # of the mean square
        optimizer.step()
        optimizer.zero_grad()
        losses.append(error)
    komorebi_nn.synchronize()
    seconds = (time.perf_counter() - began) / (len(data) - 10)
    return [error.cpu().float().square().mean().item() for error in losses], seconds


def main():
    """Trains both and prints their losses side by side."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--dtype", default="float32", help="or bfloat16")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--width", type=int, default=256)
    options = parser.parse_args()
    if options.cards > 1:  # one card opens by itself
        komorebi_nn.mesh(range(options.cards))
    dtype = getattr(torch, options.dtype)
    torch.manual_seed(0)
    on_cpu = Mlp(8, options.width, 4).to(dtype)
    on_tt = copy.deepcopy(on_cpu).to("tt")

    data = list(batches(options.steps, options.batch, dtype))
    # each card has its part of the batch and all of the parameters
    there = [[komorebi_nn.shard(t.to("tt"), 0) for t in batch] for batch in data]
    tt_losses, tt_seconds = train(on_tt, there)
    cpu_losses, cpu_seconds = train(on_cpu, data)

    print(f"{options.cards} card(s), {options.dtype}\n step   loss on tt  on the CPU")
    for step in [*range(0, options.steps, options.steps // 10), options.steps - 1]:
        print(f"{step:5} {tt_losses[step]:12.5f} {cpu_losses[step]:11.5f}")
    print(
        f"a step: {tt_seconds * 1e3:.2f} ms on tt, {cpu_seconds * 1e3:.2f} on the CPU"
    )


if __name__ == "__main__":
    main()
