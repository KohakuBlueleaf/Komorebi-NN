"""Weights as block floats from torch on the cards: every element of the conversion and
of the way back against the format's definition, the products that read such a weight
against float64, every other use of it, and what the conversion costs."""

import argparse
import itertools
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

import komorebi_nn as knn
from komorebi_nn.device import counters

BITS = {"bfp8": 7, "bfp4": 3}
TYPES = (torch.bfloat16, torch.float32, torch.float16, torch.float64)
# The error of a product over its norm, against the exact one by the weight as its
# format holds it. For normal values float64 has 0.0041 with x cut to 7 bits, of every
# format, and with the weight cut to 5 as well, as LoFi does, 0.0264 of bf16, 0.0210 of
# bfp8 and still 0.0041 of bfp4. A bf16 result's rounding is 0.0017.
MOST = {"LoFi": 0.04, "HiFi2": 0.008, "HiFi3": 0.004, "HiFi4": 0.004}


def rounded(x, bits):
    """`x` as the format holds it: 16 neighbours in a row share the largest exponent."""
    flat = x.double().reshape(-1, x.shape[-1] if x.dim() else 1)
    pad = -flat.shape[1] % 16
    rows = F.pad(flat, (0, pad)).reshape(-1, 16)
    rows = torch.where(rows.abs() < 2.0**-126, 0.0, rows)
    top = torch.frexp(rows.abs().amax(1, keepdim=True)).exponent - 1
    unit = torch.ldexp(torch.ones_like(rows[:, :1]), top - (bits - 1))
    most = 2**bits - 1
    held = (rows / unit).round().clamp(-most, most) * unit  # ties to even
    return held.reshape(flat.shape[0], -1)[:, : flat.shape[1]].reshape(x.shape)


def values(rng, shape, dtype):
    x = torch.randn(shape, generator=rng, dtype=torch.float64)
    kind = int(torch.randint(0, 4, (), generator=rng))
    if kind == 1:  # exponents far apart
        x *= torch.exp2(torch.randint(-12, 12, shape, generator=rng).double())
    if kind == 2:  # ties, and what rounds up to the largest code
        x = torch.randint(-600, 600, shape, generator=rng).double() / 4
    if kind == 3:
        x[torch.rand(shape, generator=rng) < 0.7] = 0
        x *= 2.0**-120 if dtype in (torch.bfloat16, torch.float32) else 1
    return x.to(dtype)


def conversions(rng, count):
    """What is wrong with `count` tensors made block floats and read again."""

    def one(*of):
        return of[int(torch.randint(0, len(of), (), generator=rng))]

    for turn in range(count):
        shape = [one(1, 2, 31, 32, 33, 100, 500), one(1, 5, 16, 17, 32, 64, 90, 700)]
        shape = shape[one(0, 1, 1, 0) :] if turn % 5 == 0 else shape
        if turn % 7 == 0:
            shape = [one(1, 2, 3), *shape]
        dtype, name = TYPES[turn % 4], one("bfp8", "bfp4")
        x = values(rng, shape, dtype)
        on = x.to("tt")
        knn.block_float_(on, name)
        told = f"{name} of {shape} {str(dtype)[6:]}"
        if knn.storage_format(on) != name:
            return f"{told}: is stored as {knn.storage_format(on)}"
        # as the cards hold it: float64 as fp32, float16 as bf16
        wide = dtype in (torch.float32, torch.float64)
        held = x.to(torch.float32 if wide else torch.bfloat16)
        right = rounded(held, BITS[name]).to(dtype)
        for got, how in ((on.cpu(), "read"), ((on + 0).cpu(), "added to 0")):
            if not torch.equal(got, right):
                off = int((got != right).sum())
                return f"{told}, {how}: {off} of {x.numel()} elements differ"
        if turn % 3 == 0:  # a write stores it in full
            on[..., 0] = 3
            right[..., 0] = 3
            if knn.storage_format(on) == name or not torch.equal(on.cpu(), right):
                return f"{told}, written into: differs"
    return None


def off(got, right):
    error = got.detach().cpu().double() - right
    return float(error.norm() / right.norm().clamp_min(1e-300))


def products(rng, sizes, split):
    """(what, its error or a failure, the most it may be) of every form of product."""

    asked = knn.current_numerics().fidelity

    def copied():
        return counters().get("recode", 0)

    for (m, k, n), dtype, name in itertools.product(
        sizes, (torch.bfloat16, torch.float32), ("bf16", "bfp8", "bfp4")
    ):
        if name == "bf16" and dtype != torch.bfloat16:
            continue

        def drawn(*shape, dtype=dtype):
            return torch.randn(shape, generator=rng).to(dtype)

        def weight(x, name=name):
            on = x.to("tt")
            return on if name == "bf16" else knn.block_float_(on, name)

        x, w, b = drawn(m, k), drawn(n, k), drawn(n)
        g, plus, right = drawn(m, n), drawn(m, n), drawn(k, n)
        at, wt = x.to("tt"), weight(w)
        xd, bd = x.double(), b.double()
        wd, rd = (
            v.double() if name == "bf16" else rounded(v, BITS[name]) for v in (w, right)
        )
        told = f"{m}x{k} by {n} {str(dtype)[6:]} {name}"
        y = xd @ wd.T
        most = MOST["HiFi2" if name == "bfp4" and asked == "LoFi" else asked]
        F.linear(at, wt)  # one that lies over the cards may be joined, once
        before = copied()
        got = F.linear(at, wt)
        if copied() != before:
            yield f"linear {told}: read by a copy", float("inf"), most
        yield f"linear {told}", off(got, y), most
        yield f"bias {told}", off(F.linear(at, wt, b.to("tt")), y + bd), most
        yield f"gelu {told}", off(F.gelu(F.linear(at, wt)), F.gelu(y)), most * 1.5
        sum_ = torch.addmm(plus.to("tt"), at, wt.T)
        yield f"plus {told}", off(sum_, y + plus.double()), most
        plain = weight(right)
        yield f"matmul {told}", off(at @ plain, xd @ rd), most
        batches = torch.stack([x, x + 1])
        got = F.linear(batches.to("tt"), wt)
        yield f"batches {told}", off(got, batches.double() @ wd.T), most
        # the gradient towards the input reads the weight unturned
        leaf = x.to("tt").requires_grad_()
        F.linear(leaf, wt).backward(g.to("tt"))
        yield f"gradient {told}", off(leaf.grad, g.double() @ wd), most
        if n % 2 == 0:
            gated = F.linear(at, wt[: n // 2]) * F.silu(F.linear(at, wt[n // 2 :]))
            exact = y[:, : n // 2] * F.silu(y[:, n // 2 :])
            yield f"gate {told}", off(gated, exact), most * 2
        if split:
            layer = nn.Linear(k, n, dtype=dtype)
            layer.load_state_dict({"weight": w, "bias": b})
            layer.to("tt")
            weight(layer.weight.detach()) if name != "bf16" else None
            knn.place(layer, weight=0)
            if knn.placement(layer.weight) != "Sharded(dim=0)":
                yield f"split {told}: lies otherwise", float("inf"), most
            layer(at)
            before = copied()
            got = layer(at)
            if copied() != before:
                yield f"split {told}: read by a copy", float("inf"), most
            yield f"split {told}", off(got, y + bd), most
            got = g.to("tt") @ layer.weight.detach()
            yield f"unsplit {told}", off(got, g.double() @ wd), most
        if n > 40:  # not whole tiles: by a copy
            part = F.linear(at, wt[3:40, :])
            yield f"part {told}", off(part, y[:, 3:40]), most


def others(rng):
    """Uses of a block float that read a copy of it in full: what is wrong."""
    x = torch.randn(70, 96, generator=rng, dtype=torch.float32)
    held = rounded(x, 7).float()
    on = knn.block_float_(x.to("tt"))
    conv = nn.Conv2d(4, 8, 3)
    right = nn.Conv2d(4, 8, 3)
    w = conv.weight.detach()
    right.load_state_dict({"weight": rounded(w, 7), "bias": conv.bias.detach()})
    pixels = torch.randn(1, 4, 20, 20, generator=rng)
    expected = right(pixels)
    conv.to("tt")
    knn.block_float_(conv.weight)
    index = torch.tensor([3, 0, 69])
    tried = {
        "sum": (on.sum(1), held.sum(1)),
        "sum of all": (on.sum(), held.sum()),
        "turned": (on.T.contiguous(), held.T),
        "part": (on[3:9, 5:50] * 2, held[3:9, 5:50] * 2),
        "rows": (F.embedding(index.to("tt"), on), held[index]),
        "clone": (on.clone(), held),
        "bf16": (on.to(torch.bfloat16), held.bfloat16()),
        "as the first factor": (on @ on.T, held @ held.T),
        "convolution": (conv(pixels.to("tt")), expected),
        "softmax": (on.softmax(1), held.softmax(1)),
    }
    most = max(0.012, MOST[knn.current_numerics().fidelity])
    for name, (got, exact) in tried.items():
        error = off(got, exact.double())
        if not error < most:
            return f"{name}: {error:.4f}"
    if knn.storage_format(on) != "bfp8" or knn.storage_format(conv.weight) != "bfp8":
        return "a use that only reads stored it in full"
    knn.block_float_(on, "bfp4")
    if not torch.equal(on.cpu(), rounded(held, 3).float()):
        return "bfp8 to bfp4 differs"
    return None


def timed(call):
    call()
    knn.synchronize()
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        call()
        knn.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def costs():
    x = torch.randn(4096, 4096)
    for dtype in (torch.bfloat16, torch.float32):
        on = x.to(dtype).to("tt")
        for name in BITS:
            ms = timed(lambda on=on, name=name: knn.block_float_(on.clone(), name))
            copy = timed(on.clone)
            print(f"4096 x 4096 {str(dtype)[6:]} to {name}: {ms - copy:.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--part", choices=["convert", "use", "products", "costs"])
    parser.add_argument("--large", action="store_true")
    chosen = parser.parse_args()
    if chosen.cards > 1:
        knn.mesh(range(chosen.cards), split_from=16)
    rng = torch.Generator().manual_seed(chosen.seed)
    parts = [chosen.part] if chosen.part else ["convert", "use", "products"]
    wrong = []
    if "convert" in parts:
        wrong += filter(None, [conversions(rng, chosen.count)])
    if "use" in parts and not wrong:
        wrong += filter(None, [others(rng)])
    if "products" in parts and not wrong:
        sizes = [(33, 70, 50), (64, 32, 32), (1, 100, 1000), (300, 513, 200)]
        if chosen.large:
            sizes = [(1500, 1024, 1024), (2048, 1152, 4304), (4096, 2048, 640)]
        worst = {}
        for what, error, most in products(rng, sizes, chosen.cards > 1):
            form = f"{what.split()[0]} {what.split()[-1]}"
            worst[form] = max(worst.get(form, 0), error)
            if not error <= most:
                wrong.append(f"{what}: {error:.4f}, not {most}")
        for form, error in worst.items():
            print(f"{form:16} {error:.4f}")
    if "costs" in parts:
        costs()
    for each in wrong:
        print("off:", each)
    print(f"{len(wrong)} off")
    return 1 if wrong else 0


if __name__ == "__main__":
    code = main()
    knn.close()
    sys.exit(code)
