"""searchsorted, bucketize and isin from torch on the cards against the CPU, and their
cost."""

import argparse
import sys
import time

import torch

import komorebi_nn

TYPES = (torch.float32, torch.bfloat16, torch.int32, torch.int64, torch.uint8)
# of a line: beside the top's, a page's, a group's, the most that is held, and longer
LINES = (1, 2, 15, 16, 17, 511, 512, 513, 1023, 1025, 8191, 16384, 16385, 131071)
LONG = (131072, 131073, 262144, 700001, 2097152, 2097153, 5000001)
SOUGHT = (1, 3, 63, 64, 65, 1000, 7681, 40000, 300001)


def drawn(rng, shape, dtype, few, odd):
    """Values, `few` different ones or many; `odd`: infinities, -0 and NaN too."""
    if dtype == torch.uint8:
        return torch.randint(0, 7 if few else 256, shape, generator=rng, dtype=dtype)
    if not dtype.is_floating_point:
        most = 2**31 - 1
        x = torch.randint(-9 if few else -most, 9 if few else most, shape, generator=rng)
        if odd:
            x[torch.rand(shape, generator=rng) < 0.05] = most
            x[torch.rand(shape, generator=rng) < 0.05] = -most - 1
        return x.to(dtype)
    x = torch.randn(shape, generator=rng)
    x = (x * 2).round() if few else x
    if odd:
        for value in (float("inf"), float("-inf"), -0.0, 0.0, float("nan")):
            x[torch.rand(shape, generator=rng) < 0.02] = value
    return x.to(dtype)


def expected(line, x, right):
    """torch's, where no NaN is in a line: its halving takes one for less than all. Ours
    has it last, as a sort puts it: the others' places are those without it."""
    if line.dtype.is_floating_point:
        nan = line.isnan()
        last = torch.where(nan, torch.inf, line)
        found = torch.searchsorted(last.contiguous(), x.contiguous(), right=right)
        real = (~nan).sum(-1, keepdim=line.dim() > 1)
        found = torch.minimum(found, real.expand_as(found))
        return torch.where(x.isnan(), line.shape[-1], found)
    return torch.searchsorted(line.contiguous(), x.contiguous(), right=right)


def case(rng, n, m, lines=0, dtype=None):
    """What is wrong with a search and a test for membership, or nothing."""

    def number(high):
        return int(torch.randint(0, high, (), generator=rng))

    dtype = dtype or TYPES[number(len(TYPES))]
    few, odd, right, short = (number(2) == 1 for _ in range(4))
    of = (lines,) if lines else ()
    line = drawn(rng, (*of, n), dtype, few, odd)
    x = drawn(rng, (*of, m), dtype, few, odd)
    told = f"{dtype} {(*of, n)} {m} few {few} odd {odd} right {right}"
    ours, sought = line.to("tt"), x.to("tt")
    wrong = []
    if number(3) == 0:
        order = line.argsort(-1)
        found = torch.searchsorted(
            ours, sought, right=right, out_int32=short, sorter=order.to("tt")
        )
        line = line.sort(-1)[0]
    else:
        line = line.sort(-1)[0]
        call = torch.searchsorted if number(2) or lines else None
        found = (
            call(line.to("tt"), sought, right=right, out_int32=short)
            if call
            else torch.bucketize(sought, line.to("tt"), right=right, out_int32=short)
        )
    if found.dtype != (torch.int32 if short else torch.int64):
        wrong.append("dtype")
    found = found.cpu().long()
    want = expected(line, x, right)
    if not torch.equal(found, want):
        at = (found != want).flatten().nonzero().flatten()
        i = at[:4].tolist()
        wrong.append(
            f"{len(at)} places, first {i}: {found.flatten()[i].tolist()} "
            f"for {want.flatten()[i].tolist()}"
        )
    if not lines:
        invert = number(2) == 1
        there = torch.isin(sought, ours, invert=invert).cpu()
        want = torch.isin(x, line, invert=invert)
        if not torch.equal(there, want):
            wrong.append(f"isin {(there != want).sum()}")
    return [f"{told}: {w}" for w in wrong]


def cases(rng, seconds):
    began, n = time.time(), 0
    wrong = []
    for dtype in TYPES:  # every size of a line by every type
        for size in LINES + LONG:
            m = SOUGHT[n % len(SOUGHT)]
            wrong += case(rng, size, m, dtype=dtype)
            n += 1
        for lines, size, m in (
            (3, 200000, 5000),
            (1024, 2048, 256),
            (130, 700, 77),
            (5000, 7, 3),
            (7, 131073, 1),  # few elements: a wide step between samples
            (2, 600000, 2),
            (1, 2097152, 9),
            (1, 262144, 1500),
            (2, 16385, 70000),
        ):
            wrong += case(rng, size, m, lines, dtype)
            n += 1
    while time.time() - began < seconds:
        size = int(2 ** (torch.rand((), generator=rng) * 19))
        m = int(2 ** (torch.rand((), generator=rng) * 17))
        lines = int(torch.randint(0, 2, (), generator=rng)) * max(
            1, int(2 ** (torch.rand((), generator=rng) * 10)) % (2**22 // max(size, m))
        )
        wrong += case(rng, size, m, lines)
        n += 1
    for shape in ((0,), (3, 0)):
        x = torch.zeros(shape, device="tt")
        line = torch.zeros((*shape[:-1], 5), device="tt")
        wrong += [] if torch.searchsorted(line, x).shape == shape else ["empty"]
        found = torch.searchsorted(x, line).cpu()
        wrong += [] if found.shape == line.shape and not found.any() else ["none"]
    print(f"{n} cases, {len(wrong)} wrong {dict(komorebi_nn.fallback_counts())}")
    print("\n".join(wrong[:12]), flush=True)
    return wrong


def cost(call):
    call()
    komorebi_nn.synchronize()
    best = 1.0
    for _ in range(3):
        began = time.perf_counter()
        for _ in range(4):
            call()
        komorebi_nn.synchronize()
        best = min(best, (time.perf_counter() - began) / 4)
    return round(best * 1e6)


def costs():
    m = 1 << 21
    x = torch.randn(m, device="tt")
    print("us of a call in a row, 2 M fp32: line, searchsorted, bucketize, isin")
    for n in (128, 1024, 4096, 65536, 1 << 19, m, 1 << 24):
        line = torch.randn(n, device="tt").sort()[0]
        said = [
            cost(call)
            for call in (
                lambda line=line: torch.searchsorted(line, x),
                lambda line=line: torch.bucketize(x, line, out_int32=True),
                lambda line=line: torch.isin(x, line),
            )
        ]
        print(n, *said, flush=True)
    few = x[:1024]
    for n in (1024, 65536, m):
        line = x[:n].sort()[0]
        print(f"1,024 in {n}:", cost(lambda line=line: torch.searchsorted(line, few)))
    for lines, n in ((1024, 2048), (8, 262144), (65536, 32)):
        line = x.view(lines, n).sort(-1)[0]
        took = cost(lambda line=line: torch.searchsorted(line, x.view(line.shape)))
        print(f"{lines} lines of {n}:", took, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--costs", action="store_true", help="the costs alone")
    args = parser.parse_args()
    if args.cards > 1:
        komorebi_nn.mesh(range(args.cards), split_from=4096)
    wrong = (
        []
        if args.costs
        else cases(torch.Generator().manual_seed(args.seed), args.seconds)
    )
    if args.cards == 1:
        costs()
    komorebi_nn.close()
    sys.exit(1 if wrong else 0)
