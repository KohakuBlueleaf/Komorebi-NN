"""Two threads take the first step of one model at once, held against the CPU.

A new model each round: its weights, constants and inputs have no place yet, or lie in
another way than its first reader wants them (a convolution's weight by patches, an
image in channels_last), and both threads are that reader. Every second round holds no
call (face/line.hpp).

    KOMOREBI_NN_DEVICE=cards python tests/queue/first_steps.py --cards 2 --rounds 500
"""

import argparse
import os
import sys
import threading
import time

import torch
import torch.nn.functional as F

import komorebi_nn
from komorebi_nn import _C

FAR = 0.06  # of the largest value: a gradient through bf16 sums of 64 images


class Model(torch.nn.Module):
    def __init__(self, width, patch):
        super().__init__()
        self.cut = torch.nn.Conv2d(3, width, patch, stride=patch)
        self.turn = torch.nn.Conv2d(width, width, 3, padding=1)
        self.norm = torch.nn.GroupNorm(4, width)
        self.up = torch.nn.Linear(width, 2 * width)
        self.down = torch.nn.Linear(2 * width, width)
        self.scale = torch.nn.Parameter(torch.ones(width))
        self.place = torch.nn.Parameter(torch.zeros(1, width, 1, 1))

    def forward(self, x, mask):
        x = self.cut(x) + self.place
        x = x + F.silu(self.norm(self.turn(x)))
        x = x.permute(0, 2, 3, 1)  # an image of channels last, and read as rows
        x = x + self.down(F.gelu(self.up(x))) * self.scale * mask
        return F.conv2d(x.permute(0, 3, 1, 2), self.turn.weight, padding=1)


def step(model, x, mask):
    out = model(x, mask)
    return [out.detach(), *torch.autograd.grad((out * out).mean(), model.parameters())]


def both(work):
    """What two threads that begin at once make of `work`."""
    go, made = threading.Barrier(2), [None, None]

    def one(k):
        go.wait()
        try:
            made[k] = work()
        except Exception as problem:  # noqa: BLE001
            made[k] = problem

    threads = [threading.Thread(target=one, args=(k,)) for k in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return made


def round_of(seed):
    """The farthest result of either thread, and what went wrong."""
    torch.manual_seed(seed)
    batch, width, patch = (64, 16)[seed % 2], (16, 32)[seed // 2 % 2], (2, 4)[seed // 4 % 2]
    model, size = Model(width, patch), 8 * patch
    x, mask = torch.randn(batch, 3, size, size), torch.full((8, 1), 0.5)
    if seed % 3 == 0:
        model = model.to(memory_format=torch.channels_last)
    right = step(model, x, mask)
    model = model.to("tt")
    there = x.to("tt")
    if seed % 3 == 1:  # kept as a view of another order
        there = x.permute(0, 2, 3, 1).contiguous().to("tt").permute(0, 3, 1, 2)
    with torch.no_grad():  # no value is stored yet
        model.scale.fill_(1.0), model.place.zero_()
    mask = torch.full((8, 1), 0.5, device="tt")
    far = 0.0
    for made in both(lambda: step(model, there, mask)):
        if isinstance(made, Exception):
            return float("inf"), f"{type(made).__name__}: {made}"
        for k, (got, want) in enumerate(zip(made, right)):
            off = ((got.cpu() - want).abs().max() / want.abs().max()).item()
            if not off <= FAR:
                return off, f"result {k}"
            far = max(far, off)
    return far, ""


def main():
    ask = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ask.add_argument("--cards", type=int, default=1)
    ask.add_argument("--rounds", type=int, default=500)
    ask.add_argument("--seed", type=int, default=0)
    ask.add_argument("--seconds", type=float, default=90)
    asked = ask.parse_args()
    given = os.environ.get("TT_VISIBLE_DEVICES", "0,1").split(",")
    komorebi_nn.mesh([int(card) for card in given][: asked.cards], split_from=16)
    until, worst, wrong, ran = time.monotonic() + asked.seconds, 0.0, 0, 0
    for seed in range(asked.seed, asked.seed + asked.rounds):
        if time.monotonic() > until:
            break
        komorebi_nn.hold_calls(seed % 2 == 0)
        far, where = round_of(seed)
        ran += 1
        if where:
            wrong += 1
            print(f"round {seed}: {far:.2g} off, {where[:300]}")
        else:
            worst = max(worst, far)
    print(f"{ran} rounds, {wrong} wrong; farthest {worst:.1e}; {dict(_C.kept_calls())}")
    komorebi_nn.close()
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
