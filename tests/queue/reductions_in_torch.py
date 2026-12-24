"""Torch's reductions on tt at a model's shapes against float64 on the CPU, and what
they cost. On cards: KOMOREBI_NN_DEVICE=cards, through the machine's card queue."""

import argparse
import time

import torch

import komorebi_nn

SHAPES = {
    "a loss": (4, 4, 128, 128),
    "logits": (2, 1024, 32000),
    "hidden states": (4, 512, 1280),
    "an image": (2, 320, 64, 64),
}


def reductions(x):
    """(name, result) of what a training or a sampling script reduces."""
    last = x.dim() - 1
    yield "mean", x.mean()
    yield "sum of squares", x.square().sum()
    yield "mean, last", x.mean(-1)
    yield "sum, first, kept", x.sum(0, keepdim=True)
    yield "mean, all but the second", x.mean([d for d in range(last + 1) if d != 1])
    yield "var, last, kept", x.var(-1, keepdim=True)
    yield "std", x.std()
    yield "max", x.max()
    yield "amax, last", x.amax(-1)
    yield "min, first: values", x.min(0).values
    yield "max, last: indices", x.max(-1).indices
    yield "argmax, second", x.argmax(1)
    yield "norm", x.norm()
    yield "any", (x > 4).any()
    yield "all, last", (x > -4).all(-1)
    yield "count", (x > 0).sum()
    yield "count, last", (x > 0).sum(-1)
    yield "prod, last", x[..., :6].prod(-1)


def error(got, right):
    """The largest error against the largest value; of integers, how many differ."""
    if got.shape != right.shape:
        return float("inf")
    if not got.dtype.is_floating_point:
        return float((got != right).sum())
    away = (got.double() - right).abs().max() / right.abs().max()
    return float(away)


def look(name, shape, dtype, split):
    """Prints the errors at one shape; the names of what is wrong."""
    host = torch.randn(shape).to(dtype)
    there = host.to("tt")
    there = komorebi_nn.shard(there, 0) if split else there
    bound = 2**-7 if dtype == torch.bfloat16 else 2**-18
    line, wrong = [], []
    for (what, got), (_, right) in zip(
        reductions(there), reductions(host.double()), strict=True
    ):
        away = error(got.cpu(), right)
        line.append(f"{what} {away:.1e}")
        if not away <= bound:
            wrong.append(f"{name} {dtype}: {what} {away:.1e}")
    print(f"{name} {list(shape)} {dtype}: " + ", ".join(line), flush=True)
    return wrong


def cost(count):
    """Microseconds of a call waited for, at each shape."""
    for name, shape in SHAPES.items():
        x = torch.ones(shape, dtype=torch.bfloat16, device="tt")
        line = []
        for what, call in (
            ("mean", lambda x=x: x.mean()),
            ("mean, last", lambda x=x: x.mean(-1)),
            ("argmax, last", lambda x=x: x.argmax(-1)),
        ):
            call()
            komorebi_nn.synchronize()
            began = time.perf_counter()
            for _ in range(count):
                call()
                komorebi_nn.synchronize()
            took = (time.perf_counter() - began) / count * 1e6
            line.append(f"{what} {took:.0f} us")
        print(f"{name} {list(shape)} bf16: " + ", ".join(line), flush=True)


def main():
    """The comparisons and the costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--count", type=int, default=200, help="calls of a cost")
    options = parser.parse_args()
    komorebi_nn.mesh(range(options.cards))
    torch.manual_seed(3)
    wrong = []
    for name, shape in SHAPES.items():
        for dtype in (torch.float32, torch.bfloat16):
            wrong += look(name, shape, dtype, split=options.cards > 1)
    cost(options.count)
    print(komorebi_nn.counters())
    komorebi_nn.close()
    if wrong:
        raise SystemExit("wrong: " + "; ".join(wrong))


if __name__ == "__main__":
    main()
