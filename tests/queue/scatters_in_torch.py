"""Scatters, index writes and the cross entropy's gradient from torch on the cards,
against float64 on the CPU, and what they cost."""

import argparse
import sys
import time

import torch
from torch.nn import functional as F

import komorebi_nn

REDUCE = ("sum", "prod", "amax", "amin", "mean")
TYPES = (torch.float32, torch.bfloat16, torch.int32)


def off(got, right, scale=None):
    """The largest error over the largest magnitude; infinity where not finite."""
    got, right = got.cpu().double(), right.double()
    if not torch.equal(got.isfinite(), right.isfinite()):
        return float("inf")
    both = right.isfinite()
    largest = (right if scale is None else scale)[both].abs().max().clamp_min(1e-30)
    return float((got - right)[both].abs().max() / largest) if both.any() else 0.0


def drawn(rng, shape, dtype):
    if dtype == torch.int32:
        return torch.randint(-50, 50, shape, generator=rng, dtype=dtype)
    return torch.randn(shape, generator=rng).to(dtype)


def case(rng):
    """(what, the operator, its tensors) of a random write by an index."""

    def number(low, high):
        return int(torch.randint(low, high, (), generator=rng))

    sizes = (1, 2, 5, 31, 32, 33, 64, 70, 200, 1100)
    rank = number(1, 5)
    shape = [sizes[number(0, len(sizes))] for _ in range(rank)]
    while torch.tensor(shape).prod() > 200000:
        shape[shape.index(max(shape))] = 3
    dtype = TYPES[number(0, 3)]
    dim, kind = number(0, rank), number(0, 7)
    x, many = drawn(rng, shape, dtype), sizes[number(0, len(sizes))]
    whole = [*shape[:dim], many, *shape[dim + 1 :]]
    told = f"{shape} dim {dim} of {many} {str(dtype)[6:]}"
    if kind < 2:  # an index an element, over a corner of the other dims
        part = [
            n if i == dim else max(n - number(0, 3), 1) for i, n in enumerate(whole)
        ]
        at = torch.randint(0, shape[dim], part, generator=rng)
        src = drawn(rng, part, dtype)
        if kind == 0:
            return f"scatter {told}", lambda x, a, s: x.scatter(dim, a, s), (x, at, src)
        how, own = REDUCE[number(0, 5)], bool(number(0, 2))
        if dtype == torch.int32 and how == "mean":
            how = "sum"

        def reduce(x, a, s):
            return x.scatter_reduce(dim, a, s, how, include_self=own)

        return f"scatter_reduce {how} {own} {told}", reduce, (x, at, src)
    if kind == 6:  # a gather or a scatter by an index that is expanded over some dims
        held = [1 if i != dim and number(0, 2) else n for i, n in enumerate(whole)]
        at = torch.randint(0, shape[dim], held, generator=rng)
        told = f"{told}, one index over {[n for n, h in zip(whole, held) if n != h]}"
        if number(0, 2):
            return (
                f"gather {told}",
                lambda x, a: x.gather(dim, a.expand(whole)),
                (x, at),
            )
        src = drawn(rng, whole, dtype)
        return (
            f"scatter_add {told}",
            lambda x, a, s: x.scatter_add(dim, a.expand(whole), s),
            (x, at, src),
        )
    if kind == 5:  # many rows, most of them into a few
        high, wide = sizes[number(3, 10)], (96, 256, 300, 1024, 2100)[number(0, 5)]
        many, few = (70, 1000, 6000)[number(0, 3)], min(high, number(1, 30))
        at = torch.randint(0, high, (many,), generator=rng)
        at[: many // 2 * number(0, 2)] %= few
        x, src = drawn(rng, [high, wide], dtype), drawn(rng, [many, wide], dtype)
        told = f"{[high, wide]} of {many}, {few} {str(dtype)[6:]}"
        return f"rows added {told}", lambda x, a, s: x.index_add(0, a, s), (x, at, src)
    at, src = (
        torch.randint(0, shape[dim], (many,), generator=rng),
        drawn(rng, whole, dtype),
    )
    if kind == 2:
        return f"index_add {told}", lambda x, a, s: x.index_add(dim, a, s), (x, at, src)
    if kind == 3:
        return (
            f"index_copy {told}",
            lambda x, a, s: x.index_copy(dim, a, s),
            (x, at, src),
        )
    places = tuple(torch.randint(0, n, (many,), generator=rng) for n in shape)
    add = bool(number(0, 2))

    def put(x, s, *a):
        return x.index_put(a, s, accumulate=add)

    return f"index_put {add} {told}", put, (x, drawn(rng, [many], dtype), *places)


def once(tensors):
    """Which of an index's writes to a place is the last is fixed for one thread."""
    torch.set_num_threads(1)
    return [t.double() if t.is_floating_point() else t for t in tensors]


def placed(tensors, number):
    """The tensors on tt. On several cards the one written to is split along one of its
    dims, another one from case to case, or left whole; so is what is written, where it
    has that dim."""
    there = [t.to("tt") for t in tensors]
    dim = number % (tensors[0].dim() + 1) - 1
    if komorebi_nn.cards() == 1 or dim < 0:
        return there
    return [
        komorebi_nn.shard(t, dim) if t.is_floating_point() and t.dim() > dim else t
        for t in there
    ]


def cross_entropy(shape, dtype, **how):
    x, t = torch.randn(shape) * 3, torch.randint(0, shape[1], (shape[0], *shape[2:]))
    if "ignore_index" in how:
        t.view(-1)[::3] = how["ignore_index"]
    got = []
    for device, kind in (("cpu", torch.float64), ("tt", dtype)):
        given = {k: v.to(device, kind) if k == "weight" else v for k, v in how.items()}
        a = x.to(dtype).to(kind).to(device).requires_grad_()
        loss = F.cross_entropy(a, t.to(device), **given)
        loss.backward()
        got.append((loss.detach(), a.grad))
    return off(got[1][0], got[0][0]), off(got[1][1], got[0][1])


def times():
    d = torch.bfloat16
    words = torch.randint(0, 50000, (32768,)).to("tt")
    rows, table = (
        torch.randn(32768, 1024).to("tt", d),
        torch.zeros(50000, 1024).to("tt", d),
    )
    x = torch.randn(4096, 32000).to("tt", d)
    t = torch.randint(0, 32000, (4096,)).to("tt")
    n = torch.randn(1 << 20).to("tt")
    p = torch.randint(0, 1 << 20, (1 << 20,)).to("tt")
    one = torch.randn(4096, 1).to("tt", d)
    loss = F.cross_entropy(x.requires_grad_(), t)
    vocabulary = torch.zeros(32000, 1024).to("tt", d)
    some = torch.randint(0, 32000, (4096,)).to("tt")
    few = torch.randint(0, 65, (4096,)).to("tt")
    wide = torch.zeros(1 << 24).to("tt")
    small = torch.zeros(1024, 256).to("tt", d)
    spread = torch.randint(0, 1 << 24, (1 << 20,)).to("tt")
    crowded = spread % 1024
    listed = {
        "an embedding's gradient, 4096 rows into 32000 x 1024": lambda: (
            vocabulary.index_add_(0, some, rows[:4096])
        ),
        "the same, into 65 of its rows": lambda: vocabulary.index_add_(
            0, few, rows[:4096]
        ),
        "32768 rows into 1024 x 256": lambda: small.index_add_(
            0, words % 1024, rows[:, :256]
        ),
        "2^20 numbers added to 2^24 places": lambda: wide.scatter_add_(0, spread, n),
        "2^20 numbers added to one page of them": lambda: wide.scatter_add_(
            0, crowded, n
        ),
        "index_add of 32768 rows into 50000 x 1024": lambda: table.index_add(
            0, words, rows
        ),
        "scatter one place a row, 4096 x 32000": lambda: x.detach().scatter_(
            1, t[:, None], one
        ),
        "2^20 numbers added to 2^20 places": lambda: n.scatter_add(0, p, n),
        "cross_entropy, 4096 x 32000": lambda: F.cross_entropy(x, t),
        "its gradient": lambda: torch.autograd.grad(loss, x, retain_graph=True)[0],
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
        print(f"{name} {list(y.shape)}: {best * 1e6:.0f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--cases", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-times", action="store_true", help="as for a prebuild")
    args = parser.parse_args()
    komorebi_nn.mesh(range(args.cards), split_from=16)
    wrong = 0
    for i in range(args.cases):
        rng = torch.Generator().manual_seed(args.seed * 100000 + i)
        told, run, given = case(rng)
        right = run(*once(given))
        try:
            got = run(*placed(given, i)).cpu()
            part = off(
                got, right.to(torch.float32) if got.is_floating_point() else right
            )
        except Exception as error:
            told, part = f"{told}: {str(error)[:200]}", float("inf")
        bound = {torch.float32: 2e-6, torch.bfloat16: 4e-3}.get(given[0].dtype, 0)
        if bound == 4e-3 and " mean " in told:
            bound = 6e-3  # the sum, the quotient and the CPU's answer, 2^-9 each
        if part > bound:
            wrong += 1
            if wrong <= 12:
                print(f"case {i}: {told}: {part:.1e}", flush=True)
    fallen = komorebi_nn.fallback_counts()
    print(f"ran {args.cases} cases, wrong {wrong}, on the CPU {fallen}", flush=True)
    torch.manual_seed(args.seed)
    for shape in ((4096, 1000), (8, 21, 40, 40)):
        weight = torch.rand(shape[1])
        for how in (
            {},
            {"ignore_index": -100},
            {"weight": weight},
            {"label_smoothing": 0.1},
        ):
            for dtype in TYPES[:2]:
                loss, grad = cross_entropy(shape, dtype, **how)
                bad = max(loss, grad) > (1e-5 if dtype == torch.float32 else 1e-2)
                wrong += bad
                told = f"cross_entropy {shape} {list(how)} {str(dtype)[6:]}"
                print(f"{told}: loss {loss:.1e}, gradient {grad:.1e}", "WRONG" * bad)
    if not args.no_times:
        times()
    komorebi_nn.close()
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
