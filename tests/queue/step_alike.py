"""A training step of a small U-Net, again and again from one state, its calls given at
once: every result must be, bit for bit, the one it is when each call is waited for,
and a result fetched twice the same. Some 300 calls of all kinds follow one another as
in a model, larger than poisoned.py draws them. Ends with 1 when a step differs.

    python tests/queue/step_alike.py [--seconds 30] [--free]    (through the card queue)
"""

import argparse
import collections
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import komorebi_nn


class Block(nn.Module):
    def __init__(self, width, attends):
        super().__init__()
        self.first, self.second = nn.GroupNorm(8, width), nn.GroupNorm(8, width)
        self.one = nn.Conv2d(width, width, 3, padding=1)
        self.two = nn.Conv2d(width, width, 3, padding=1)
        self.qkv = nn.Linear(width, 3 * width) if attends else None
        self.out = nn.Linear(width, width) if attends else None

    def forward(self, x):
        inner = self.one(F.silu(self.first(x)))
        x = x + self.two(F.silu(self.second(inner)))
        if self.qkv is None:
            return x
        images, width, high, wide = x.shape
        rows = x.flatten(2).transpose(1, 2)
        q, k, v = (
            part.unflatten(2, (4, width // 4)).transpose(1, 2)
            for part in self.qkv(rows).chunk(3, -1)
        )
        seen = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        seen = self.out(seen.reshape(images, high * wide, width))
        return x + seen.transpose(1, 2).unflatten(2, (high, wide))


class UNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.enter = nn.Conv2d(3, width, 3, padding=1)
        self.high, self.low = Block(width, False), Block(2 * width, True)
        self.down = nn.Conv2d(width, 2 * width, 3, 2, 1)
        self.up = nn.Conv2d(2 * width, width, 3, padding=1)
        self.joined = Block(2 * width, False)
        self.leave = nn.Conv2d(2 * width, 3, 3, padding=1)

    def forward(self, x):
        high = self.high(self.enter(x))
        low = self.low(self.down(high))
        low = self.up(F.interpolate(low, scale_factor=2))
        return self.leave(self.joined(torch.cat([high, low], 1)))


class Results(TorchDispatchMode):
    """Every result on the card: its operator and shape, and itself where kept."""

    def __init__(self, waits, keeps):
        super().__init__()
        self.waits, self.keeps, self.names, self.held = waits, keeps, [], []

    def __torch_dispatch__(self, call, types, args=(), kwargs=None):
        out = call(*args, **(kwargs or {}))
        for made in tree_leaves(out):
            if isinstance(made, torch.Tensor) and made.device.type == "tt":
                self.names.append(f"{call} {tuple(made.shape)}")
                if self.keeps:
                    self.held.append(made.detach())
        if self.waits:
            komorebi_nn.synchronize()
        return out


def fetched(tensors):
    return [
        t.cpu().contiguous().flatten().view(torch.uint8).numpy().copy() for t in tensors
    ]


def differing(some, others):
    pairs = enumerate(zip(some, others, strict=True))
    return [i for i, (one, other) in pairs if not np.array_equal(one, other)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument(
        "--free",
        action="store_true",
        help="hold the gradients alone, so that memory is used again within a step",
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    model = UNet().to("tt")
    images = torch.randn(32, 3, 32, 32).to("tt")
    noise = torch.randn(32, 3, 32, 32).to("tt")
    weights = list(model.parameters())

    def step(waits):
        """(the results' names, the tensors that are compared)."""
        with Results(waits, not args.free) as results:
            with torch.autocast("tt", dtype=torch.bfloat16):
                loss = F.mse_loss(model(images), noise)
            grads = torch.autograd.grad(loss, weights)
        last = [*grads, loss.detach()]
        names = [f"gradient or loss {i}" for i in range(len(last))]
        return (names, last) if args.free else (results.names, results.held)

    for _ in range(3):  # its plans are kept from now on
        step(False)
    names, held = step(True)
    right = fetched(held)
    wrong = collections.Counter()
    for i in differing(right, fetched(held)):
        wrong[f"fetched twice, not alike: {names[i]}"] += 1
    for i in differing(right, fetched(step(True)[1])):
        wrong[f"waited for, not alike: {names[i]}"] += 1
    steps = bad = 0
    from_ = time.perf_counter()
    while time.perf_counter() - from_ < args.seconds:
        steps += 1
        odd = differing(right, fetched(step(False)[1]))
        if odd:
            bad += 1
            wrong[f"given at once, the first wrong: {odd[0]} {names[odd[0]]}"] += 1
    for what, count in wrong.most_common(20):
        print(f"  {count} x {what}")
    print(f"{len(names)} results a step, {steps} steps, {bad} wrong", flush=True)
    komorebi_nn.close()
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
