"""Random numbers made on the cards against their definition (bridge/expr.hpp) in numpy,
dropout, and what they cost."""

import argparse
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import komorebi_nn

TURNS = (13, 15, 26, 6, 17, 29, 16, 24)


def words(seed, counters):
    """The two words of Threefry-2x32 of each counter, 13 rounds."""
    low, high = seed & 0xFFFFFFFF, seed >> 32
    key = [np.uint32(k) for k in (low, high, 0x1BD11BDA ^ low ^ high)]
    a = (counters & 0xFFFFFFFF).astype(np.uint32) + key[0]
    b = (counters >> np.uint64(32)).astype(np.uint32) + key[1]
    for i in range(13):
        a += b
        turn = TURNS[i % 8]
        b = (b << np.uint32(turn) | b >> np.uint32(32 - turn)) ^ a
        if i % 4 == 3:
            s = i // 4 + 1
            a += key[s % 3]
            b += key[(s + 1) % 3] + np.uint32(s)
    return a, b


def defined(kind, seed, offset, shape, dtype):
    """The numbers of a draw of `shape`; the uniform ones of a bf16 rounded down."""
    even = (*shape[:-1], (shape[-1] + 1) // 2 * 2)
    e = np.arange(np.prod(even), dtype=np.uint64).reshape(even)[..., : shape[-1]]
    e = e + np.uint64(offset)
    a, b = words(seed, e >> np.uint64(1))
    odd = (e & np.uint64(1)).astype(bool)
    word = np.where(odd, b, a)
    if kind == "bits":
        return torch.from_numpy((word & 0x7FFFFFFF).astype(np.int32))
    if kind == "uniform":
        u = ((word >> 8) * 2.0**-24).astype(np.float32)
        if dtype == torch.bfloat16:
            u = (u.view(np.uint32) & 0xFFFF0000).view(np.float32)
        return torch.from_numpy(u).to(dtype)
    r = np.sqrt(-2 * np.log(((a >> 8) + 1.0) * 2.0**-24))
    t = 2 * np.pi * (b >> 8) * 2.0**-24
    return torch.from_numpy(r * np.where(odd, np.sin(t), np.cos(t)))


def drawn(kind, x, rng):
    if kind == "bits":
        return x.random_(generator=rng)
    return x.uniform_(generator=rng) if kind == "uniform" else x.normal_(generator=rng)


# (the shape drawn, how the tensor that takes it lies in one of another shape)
def views():
    def whole(shape):
        return lambda **how: torch.empty(shape, device="tt", **how)

    yield from (("whole", shape, whole(shape)) for shape in SHAPES)
    yield "turned", (70, 129), lambda **k: torch.empty(129, 70, device="tt", **k).t()
    yield (
        "last dim first",
        (3, 65, 40),
        lambda **k: torch.empty(40, 3, 65, device="tt", **k).permute(1, 2, 0),
    )
    yield (
        "a part",
        (33, 31),
        lambda **k: torch.zeros(64, 64, device="tt", **k)[7:40, 3:34],
    )
    yield (
        "rows",
        (6, 64),
        lambda **k: torch.zeros(6 * 64, device="tt", **k).view(6, 64),
    )
    for shape in ((6, 33, 40), (5, 1, 77)) if komorebi_nn.cards() > 1 else ():
        for dim in range(3):
            yield (
                f"split over {dim}",
                shape,
                lambda dim=dim, shape=shape, **k: komorebi_nn.shard(
                    torch.empty(shape, device="tt", **k), dim
                ),
            )


SHAPES = (
    (1,),
    (7,),
    (5000,),
    (4097,),
    (64, 64),
    (3, 33, 31),
    (2, 3, 5, 77),
    (16, 257, 192),
    (6, 5, 4, 40, 33),
    (1100, 1024),
)


def numbers():
    wrong = 0
    rng = torch.Generator("tt")
    for i, (told, shape, make) in enumerate(views()):
        seed = (0x9E3779B97F4A7C15 * (i + 1)) % 2**63
        rng.manual_seed(seed)
        offset = 0
        for kind, dtype in (
            ("bits", torch.int32),
            ("uniform", torch.float32),
            ("uniform", torch.bfloat16),
            ("normal", torch.float32),
            ("normal", torch.bfloat16),
        ):
            got = drawn(kind, make(dtype=dtype), rng).cpu()
            right = defined(kind, seed, offset, shape, dtype)
            offset += int(np.prod(shape[:-1], dtype=np.int64)) * (
                (shape[-1] + 1) // 2 * 2
            )
            if kind == "normal":
                error = float((got.double() - right).abs().max())
                fine = error < (3e-6 if dtype == torch.float32 else 1.6e-2)
            else:
                error = int((got != right).sum())
                fine = error == 0
            wrong += not fine
            if not fine:
                print(f"{told} {shape} {kind} {str(dtype)[6:]}: {error}", flush=True)
    print(f"numbers of {i + 1} shapes, wrong {wrong}", flush=True)
    return wrong


def others():
    """Moments and what the other distributions and dropout keep to."""
    torch.manual_seed(5)
    n = torch.randn(1 << 22, device="tt").cpu().double()
    x = torch.rand(1024, 4096).add_(1).to("tt").requires_grad_()
    y = F.dropout(x, 0.1)
    y.backward(torch.ones_like(y))
    y, grad = y.detach().cpu(), x.grad.cpu()
    kept = y != 0
    cut = torch.nn.init.trunc_normal_(torch.empty(1 << 20, device="tt"), std=0.02).cpu()
    picked = torch.randint(3, 11, (1 << 20,), device="tt").cpu()
    coin = torch.bernoulli(torch.full((1 << 20,), 0.3, device="tt")).cpu()
    half = torch.rand(1 << 22, device="tt", dtype=torch.bfloat16).cpu()
    fine = {
        "normal": abs(n.mean()) < 2e-3 and abs(n.var() - 1) < 3e-3,
        "normal, fourth": abs((n**4).mean() - 3) < 0.03,
        "dropout keeps": abs(kept.double().mean() - 0.9) < 1e-3,
        "dropout's values": torch.allclose(y[kept], x.detach().cpu()[kept] / 0.9),
        "its gradient": torch.allclose(grad, kept / 0.9),
        "trunc_normal_": cut.abs().max() < 2 and abs(cut.std() - 0.02) < 1e-4,
        "randint": bool((picked.bincount()[3:] > 129000).all()) and picked.max() == 10,
        "bernoulli": abs(coin.mean() - 0.3) < 3e-3,
        "bf16 below 1": half.max() < 1 and abs(half.double().mean() - 0.5) < 5e-3,
    }
    bad = [name for name, good in fine.items() if not good]
    print(f"distributions, wrong {bad}", flush=True)
    return len(bad)


def times():
    million = 10 * (1 << 20)
    kinds = {}
    for dtype in (torch.float32, torch.bfloat16):
        shape = (10, 1024, 1024)
        x = torch.ones(shape, device="tt", dtype=dtype)
        name = str(dtype)[6:]
        kinds[f"rand {name}"] = lambda s=shape, d=dtype: torch.rand(
            s, device="tt", dtype=d
        )
        kinds[f"randn {name}"] = lambda s=shape, d=dtype: torch.randn(
            s, device="tt", dtype=d
        )
        kinds[f"dropout {name}"] = lambda x=x: F.dropout(x, 0.1)
    kinds["randint"] = lambda: torch.randint(0, 10, (million,), device="tt")
    for name, run in kinds.items():
        best = float("inf")
        for _ in range(4):
            run()
            komorebi_nn.synchronize()
            start = time.perf_counter()
            for _ in range(5):
                run()
            komorebi_nn.synchronize()
            best = min(best, (time.perf_counter() - start) / 5)
        print(f"{name}, {million} elements: {best * 1e6:.0f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    args = parser.parse_args()
    komorebi_nn.mesh(range(args.cards), split_from=4096)
    wrong = numbers() + others()
    print("on the CPU:", dict(komorebi_nn.fallback_counts()))
    times()
    komorebi_nn.close()
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
