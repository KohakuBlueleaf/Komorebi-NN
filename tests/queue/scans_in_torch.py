"""cumsum, cumprod, cummax, cummin, nonzero and what is kept by a mask from torch on the
cards against the CPU, sampling from a distribution, and what they cost."""

import argparse
import sys
import time

import torch

import komorebi_nn

TYPES = (torch.float32, torch.bfloat16, torch.int32, torch.uint8)
SIZES = (1, 2, 5, 31, 33, 100, 1000, 1024, 1025, 3000, 30000, 200000, 1500000)
STEP = {torch.float32: 2.0**-24, torch.bfloat16: 2.0**-8}


def drawn(rng, shape, dtype, near_one=False):
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, generator=rng, dtype=dtype)
    if dtype == torch.int32:
        return torch.randint(-(2**30), 2**30, shape, generator=rng, dtype=dtype)
    x = torch.randn(shape, generator=rng)
    if near_one:  # products that neither end nor overflow
        sign = torch.where(torch.rand(shape, generator=rng) < 0.2, -1.0, 1.0)
        some = torch.rand(shape, generator=rng) < 3000 / max(shape)
        return (sign * torch.where(some, 1 + x * 2.0**-7, 1.0)).to(dtype)
    few = torch.randint(0, 3, (), generator=rng) == 0
    return ((x * 4).round() if few else x).to(dtype)


def off(got, right, size):
    """The largest error over `size`, the magnitudes that went into each result."""
    fine = right.isfinite()
    if not torch.equal(got.isnan(), right.isnan()):
        return float("inf")
    if not fine.any():
        return 0.0
    return float(((got.double() - right).abs() / size.clamp_min(1e-300))[fine].max())


def case(rng):
    """What is wrong with the running sum, product, most and least of random values."""

    def number(low, high):
        return int(torch.randint(low, high, (), generator=rng))

    shape = [SIZES[number(0, len(SIZES))]]
    for _ in range(number(0, 3)):
        shape.append((1, 2, 3, 7, 40, 130)[number(0, 6)])
    while torch.tensor(shape).prod() > 2000000:
        shape[shape.index(max(shape))] //= 3
    dim = number(0, len(shape))
    shape[0], shape[dim] = shape[dim], shape[0]
    dtype = TYPES[number(0, 4)]
    told = f"{shape} dim {dim} {str(dtype)[6:]}"
    x = drawn(rng, shape, dtype)
    real = dtype.is_floating_point
    on = x.to("tt")
    if real:
        # rounding of each sum on the way, and of the result
        most = STEP[torch.float32] * max(8.0, 4 * shape[dim] ** 0.5) + STEP[dtype]
        wide = x.double()
        got = on.cumsum(dim).cpu()
        error = off(got, wide.cumsum(dim), wide.abs().cumsum(dim))
        if error > most:
            return f"cumsum {told}: {error:.1e} of {most:.1e}"
        x = drawn(rng, shape, dtype, near_one=True)
        right = x.double().cumprod(dim)
        error = off(x.to("tt").cumprod(dim).cpu(), right, right.abs())
        if error > most:
            return f"cumprod {told}: {error:.1e} of {most:.1e}"
        x[torch.rand(shape, generator=rng) < 2 / shape[dim]] = float("inf")
        x[torch.rand(shape, generator=rng) < 0.5 / shape[dim]] = float("nan")
        on = x.to("tt")
    else:
        for name in ("cumsum", "cumprod"):
            right = getattr(x, name)(dim).to(torch.int32)
            if not torch.equal(getattr(on, name)(dim).cpu().to(torch.int32), right):
                return f"{name} {told}"
    for name in ("cummax", "cummin"):
        values, places = getattr(x, name)(dim)
        got = getattr(on, name)(dim)
        if not torch.equal(got[1].cpu(), places) or not torch.equal(
            got[0].cpu().float().nan_to_num(7e33), values.float().nan_to_num(7e33)
        ):
            return f"{name} {told}"
    return ""


def kept(rng):
    """What is wrong with the places of a random tensor's elements that are not 0."""

    def number(low, high):
        return int(torch.randint(low, high, (), generator=rng))

    shape = [SIZES[number(0, len(SIZES))]]
    for _ in range(number(0, 5)):
        shape.append((1, 2, 3, 7, 40, 130)[number(0, 6)])
    while torch.tensor(shape).prod() > 2000000:
        shape[shape.index(max(shape))] //= 3
    at = number(0, len(shape))
    shape[0], shape[at] = shape[at], shape[0]
    share = (0.0, 1e-5, 0.01, 0.3, 1.0)[number(0, 5)]
    mask = torch.rand(shape, generator=rng) < share
    dtype = (torch.bool, *TYPES)[number(0, 5)]
    x = mask if dtype == torch.bool else drawn(rng, shape, dtype).where(mask, 0)
    turned = number(0, 2) and len(shape) > 1
    x = x.transpose(0, 1) if turned else x
    told = f"{list(x.shape)} {str(dtype)[6:]} {share}{' turned' if turned else ''}"
    on = x.contiguous().to("tt")
    on = on.transpose(0, 1).contiguous().transpose(0, 1) if turned else on
    if not torch.equal(on.nonzero().cpu(), x.nonzero()):
        return f"nonzero {told}"
    if not torch.equal(on.masked_select(on != 0).cpu(), x.masked_select(x != 0)):
        return f"masked_select {told}"
    return ""


def sampling():
    """Whether drawn tokens follow their distribution, with and without topk."""
    torch.manual_seed(3)
    logits = torch.randn(4, 5000).mul(2)
    p = logits.softmax(-1)
    drawn = torch.multinomial(p.to("tt"), 20000, replacement=True).cpu()
    found = torch.stack([d.bincount(minlength=5000) for d in drawn]) / 20000
    far = float((found - p).abs().max())
    top, places = logits.to("tt").topk(50)
    at = torch.multinomial(top.softmax(-1), 1)
    token = places.gather(-1, at).cpu()
    kept = (logits.topk(50).indices == token).any(-1).all()
    print(f"sampling: farthest {far:.1e}, of the 50 largest: {bool(kept)}", flush=True)
    return int(far > 1.5e-2) + int(not kept)


def times():
    long = torch.randn(1 << 20).to("tt")
    square = torch.randn(1024, 1024).to("tt")
    p = torch.randn(8, 32000).softmax(-1).to("tt")
    mask, whole = (
        torch.rand(4096, 2048).to("tt") < 0.1,
        torch.randn(4096, 2048).to("tt"),
    )
    listed = {
        "cumsum of 2^20 fp32": lambda: long.cumsum(0),
        "cumsum of 1024 x 1024 fp32": lambda: square.cumsum(-1),
        "the same, dim 0": lambda: square.cumsum(0),
        "cummax of 1024 x 1024": lambda: square.cummax(-1),
        "cumsum of 8 x 32000": lambda: p.cumsum(-1),
        "nonzero of 4096 x 2048, a tenth kept": lambda: mask.nonzero(),
        "x[mask] of the same": lambda: whole[mask],
        "one token each of 8 x 32000": lambda: torch.multinomial(p, 1),
        "a token of the 50 likeliest": lambda: torch.multinomial(p.topk(50)[0], 1),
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
        rng = torch.Generator().manual_seed(args.seed * 100000 + i)
        said = kept(rng) if i % 3 == 0 else case(rng)
        if said:
            wrong += 1
            print(f"case {i}: {said}", flush=True)
    wrong += sampling()
    fallen = dict(komorebi_nn.fallback_counts())
    print(f"ran {args.cases} cases, wrong {wrong}, on the CPU {fallen}", flush=True)
    if not args.no_times:
        times()
    komorebi_nn.close()
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
