"""sort, argsort and topk from torch on the cards against the CPU, and what they cost."""

import argparse
import sys
import time

import torch

import komorebi_nn

TYPES = (torch.float32, torch.bfloat16, torch.int32, torch.uint8)
SIZES = (1, 2, 5, 24, 31, 33, 100, 1000, 1024, 1025, 3000, 24576, 30000, 200000)


def drawn(rng, shape, dtype):
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, generator=rng, dtype=dtype)
    if dtype == torch.int32:
        spread = 2 ** int(torch.randint(2, 31, (), generator=rng))
        return torch.randint(-spread, spread, shape, generator=rng, dtype=dtype)
    x = torch.randn(shape, generator=rng)
    few = torch.randint(0, 3, (), generator=rng) == 0
    x = (x * 4).round() if few else x  # many equal ones
    x[torch.rand(shape, generator=rng) < 0.01] = float("inf")
    x[torch.rand(shape, generator=rng) < 0.01] = float("-inf")
    x[torch.rand(shape, generator=rng) < 0.01] = float("nan")
    return x.to(dtype)


def same(x, y):
    return torch.equal(
        torch.nan_to_num(x.float(), 7e33), torch.nan_to_num(y.float(), 7e33)
    )


def case(rng):
    """What is wrong with a random sort and a topk of the same values, or nothing."""

    def number(low, high):
        return int(torch.randint(low, high, (), generator=rng))

    shape = [SIZES[number(0, len(SIZES))]]
    for _ in range(number(0, 3)):
        shape.append((1, 2, 3, 7, 40, 130)[number(0, 6)])
    while torch.tensor(shape).prod() > 2000000:
        shape[shape.index(max(shape))] //= 3
    dim = number(0, len(shape))
    shape[0], shape[dim] = shape[dim], shape[0]
    dtype, down = TYPES[number(0, 4)], bool(number(0, 2))
    x = drawn(rng, shape, dtype)
    k = min(shape[dim], (1, 3, 50, 1000, 5000)[number(0, 5)])
    told = f"{shape} dim {dim} {str(dtype)[6:]} {'down' if down else 'up'}"
    values, places = x.sort(dim=dim, descending=down, stable=True)
    on = x.to("tt")
    got = on.sort(dim=dim, descending=down, stable=True)
    if not same(got[0].cpu(), values) or not torch.equal(got[1].cpu(), places):
        return f"sort {told}"
    got = on.topk(k, dim, largest=down)
    if not same(got[0].cpu(), values.narrow(dim, 0, k)) or not torch.equal(
        got[1].cpu(), places.narrow(dim, 0, k)
    ):
        return f"topk {k} {told}"
    return ""


def times():
    d = torch.bfloat16
    logits = torch.randn(8, 32000).to("tt", d)
    many = torch.randn(4096, 1000).to("tt", d)
    long = torch.randn(1 << 20).to("tt")
    square = torch.randn(1024, 1024).to("tt")
    listed = {
        "topk 50 of 8 x 32000": lambda: logits.topk(50),
        "sort of 8 x 32000": lambda: logits.sort(-1, descending=True),
        "topk 5 of 4096 x 1000": lambda: many.topk(5),
        "sort of 2^20 numbers": lambda: long.sort(),
        "sort of 1024 x 1024 fp32": lambda: square.sort(-1),
        "the same, dim 0": lambda: square.sort(0),
        "randperm of 2^20": lambda: torch.randperm(1 << 20, device="tt"),
        "argmax of 8 x 32000": lambda: logits.argmax(-1),
    }
    for name, run in listed.items():
        best = float("inf")
        for _ in range(4):
            y = run()
            komorebi_nn.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                y = run()
            komorebi_nn.synchronize()
            best = min(best, (time.perf_counter() - start) / 5)
        del y
        print(f"{name}: {best * 1e6:.0f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--cases", type=int, default=150)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-times", action="store_true", help="as for a prebuild")
    args = parser.parse_args()
    komorebi_nn.mesh(range(args.cards), split_from=4096)
    wrong = 0
    for i in range(args.cases):
        said = case(torch.Generator().manual_seed(args.seed * 100000 + i))
        if said:
            wrong += 1
            print(f"case {i}: {said}", flush=True)
    fallen = dict(komorebi_nn.fallback_counts())
    print(f"ran {args.cases} cases, wrong {wrong}, on the CPU {fallen}", flush=True)
    if not args.no_times:
        times()
    komorebi_nn.close()
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
