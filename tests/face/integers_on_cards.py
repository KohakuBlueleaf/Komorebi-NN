"""Products of integer matrices on the cards against the CPU's, bit for bit: random and
extreme values of every type, batches, vectors, rows that lie otherwise, and addmm and
its kin. First what they rest on: that the matrix unit sums products of digits of six
bits without an error (native/face/digits.cpp)."""

import argparse
import random
import sys
import time

import torch

import komorebi_nn
from komorebi_nn import _C

TYPES = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
SIDES = (1, 2, 7, 31, 32, 33, 64, 96, 100, 128, 200, 256, 320, 500, 512, 700)
LONG = (2720, 2721, 3000, 6000, 9000, 17000)  # channels: more than one sum holds


def digits(kind, shape):
    """Whole numbers from -32 to 31 in bf16."""
    low, high = torch.full(shape, -32), torch.full(shape, 31)
    some = torch.randint(-32, 32, shape)
    made = {
        "random": some,
        "least": low,
        "most": high,
        "ends": torch.where(torch.rand(shape) < 0.5, low, high),
        "sizes": some >> torch.randint(0, 6, shape),
        "rare": torch.where(torch.rand(shape) < 0.05, low, some.sign()),
    }[kind]
    return made.to(torch.bfloat16)


def sums():
    """How many of the matrix unit's sums of digits' products are not exact."""
    wrong = 0
    for fidelity in ("LoFi", "HiFi2", "HiFi4"):
        for channels in (32, 64, 256, 1024, 4096, 16384):
            for kind in ("random", "least", "most", "ends", "sizes", "rare"):
                a, b = digits(kind, (128, channels)), digits(kind, (channels, 96))
                with komorebi_nn.numerics(fidelity=fidelity):
                    made = _C.product(a.to("tt"), b.to("tt"), dtype=torch.float32)
                off = int((made.cpu().double() != a.double() @ b.double()).sum())
                if off:
                    print(f"WRONG {fidelity} {channels} channels, {kind}: {off}")
                wrong += off
    return wrong


def as_held(t):
    """An int64 as a card has it: 32 bits."""
    return t.to(torch.int32).to(t.dtype)


def values(shape, dtype):
    info = torch.iinfo(torch.int32 if dtype == torch.int64 else dtype)
    some = torch.randint(info.min, info.max + 1, shape)
    kind = random.choice(("random", "min", "max", "ends", "small", "sizes"))
    if kind == "min":
        some = torch.full(shape, info.min)
    elif kind == "max":
        some = torch.full(shape, info.max)
    elif kind == "ends":
        some = torch.where(torch.rand(shape) < 0.5, info.min, info.max)
    elif kind == "small":
        some = torch.randint(-3 if info.min else 0, 4, shape)
    elif kind == "sizes":
        some = some >> torch.randint(0, info.bits, shape)
    return some.to(dtype)


def case(dtype):
    """(what it is, the call, its operands), drawn."""
    m, k, n, many = *(random.choice(SIDES) for _ in range(3)), random.choice((1, 2, 8))
    if random.random() < 0.08:
        m, k, n = min(m, 128), random.choice(LONG), min(n, 128)
    alpha, beta = random.choice((1, 1, 2, 3, 0)), random.choice((1, 1, 0, 5))
    alpha = -alpha if dtype != torch.uint8 and random.random() < 0.3 else alpha

    def of(*shape):
        return values(shape, dtype)

    def added(f):
        return lambda s, a, b: f(s, a, b, beta=beta, alpha=alpha)

    def in_place(s, a, b):
        return s.clone().addmm_(a, b, beta=beta, alpha=alpha)

    a, b = (many, m, k), (many, k, n)
    row = random.choice(((m, n), (n,), (1, n), (m, 1)))
    small, other = (2, many, min(m, 128), k), (2, many, k, min(n, 128))
    return random.choice(
        (
            lambda: ("mm", torch.mm, (of(m, k), of(k, n))),
            lambda: ("bmm", torch.bmm, (of(*a), of(*b))),
            lambda: ("rows by one matrix", torch.matmul, (of(*a), of(k, n))),
            lambda: ("batches of batches", torch.matmul, (of(*small), of(*other))),
            lambda: ("addmm", added(torch.addmm), (of(*row), of(m, k), of(k, n))),
            lambda: ("addmm_", in_place, (of(m, n), of(m, k), of(k, n))),
            lambda: ("baddbmm", added(torch.baddbmm), (of(many, m, n), of(*a), of(*b))),
            lambda: ("addbmm", added(torch.addbmm), (of(m, n), of(*a), of(*b))),
            lambda: ("mv", torch.mv, (of(m, k), of(k))),
            lambda: ("dot", torch.dot, (of(k), of(k))),
        )
    )()


def placed(t):
    """`t` on the cards: as it is, as a turned view, or as a part of another."""
    if t.dim() > 1 and random.random() < 0.3:
        return t.mT.contiguous().to("tt").mT
    if random.random() < 0.2:
        return torch.cat([t, t]).to("tt")[len(t) :]
    return t.to("tt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wrong, count, began = sums(), 0, time.time()
    print(f"{wrong} sums of digits wrong", flush=True)
    while time.time() - began < args.seconds:
        dtype = random.choice(TYPES)
        name, call, operands = case(dtype)
        want = as_held(call(*operands)) if dtype == torch.int64 else call(*operands)
        made = call(*(placed(t) for t in operands)).cpu()
        count += 1
        if made.dtype != want.dtype or not torch.equal(made, want):
            wrong += 1
            shapes = [tuple(t.shape) for t in operands]
            print(f"WRONG {name} {dtype} {shapes}", flush=True)
    print(f"{count} products, {wrong} wrong")
    sys.exit(wrong != 0)


if __name__ == "__main__":
    main()
