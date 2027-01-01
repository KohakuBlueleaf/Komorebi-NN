"""Torch's elementwise operators on tt against float64 on the CPU, inside the bounds of
docs/internals/kernels.md, integers exactly; then what an addition costs. Without a
card: KOMOREBI_NN_DEVICE=host."""

import argparse
import itertools
import time

import komorebi as km
import torch

import komorebi_nn

UNIT = 2.0**-24
FLOATS, INTEGERS = (torch.float32, torch.bfloat16), (torch.int32, torch.uint8)
T = torch


def arithmetic(x, y, row, column):
    """(name, bound in units, result) of what both floats and integers have."""
    yield "x + y", 2, x + y
    yield "x - y", 2, x - y
    yield "x * y", 2, x * y
    yield "x + row", 2, x + row
    yield "column * row", 2, column * row
    yield "x[1:] - x[:1]", 2, x[1:] - x[:1]
    yield "x.mT + y.mT", 2, x.mT + y.mT
    yield "every other + its mirror", 2, x[..., ::2] + x[..., ::2].flip(-1)
    yield "x * 3 + 2", 4, x * 3 + 2
    yield "7 - x", 2, 7 - x
    yield "x + alpha y", 4, T.add(x, y, alpha=2)
    yield "clamp", 0, x.clamp(1, 5)
    yield "clamp by tensors", 0, x.clamp(T.minimum(row, column), T.maximum(row, column))
    yield "maximum", 0, T.maximum(x, y)
    yield "where", 0, T.where(x > y, x, y)
    yield "where, a scalar", 0, T.where(x > 2, x, 1)
    yield "masked_fill", 0, x.masked_fill(y == 2, 9)
    for name in ("eq", "ne", "lt", "le", "gt", "ge"):
        yield name, 0, getattr(x, name)(y)
        yield f"{name} 2", 0, getattr(x, name)(2)
    yield "logical", 0, (x > 1) & ~(y > 2) | (x == y)
    yield "remainder", 2, x.remainder(3)
    yield "square", 2, x.square()
    z = x.clone()
    z += y
    z[:, 3:9] *= 2
    z[1, :, ::3] = 5
    z.mT[:, 4:6] -= column.mT
    z[0].fill_(3)
    yield "in place on views", 4, z
    yield "zeros, ones, full", 0, T.zeros_like(x) + T.ones_like(x) * T.full_like(x, 6)


def floating(x, y, row):
    """(name, bound, result) of the functions; `p` is positive, `u` inside -1 .. 1."""
    p, u = x.abs() + 0.125, x / 16
    yield "x / p", 6, y / p
    yield "x / 4", 4, x / 4
    yield "1 / p", 4, 1 / p
    yield "p ** 1.5", 32, p**1.5
    yield "p ** row", 32, p ** (row / 4)
    yield "atan2", 32, T.atan2(y, p)
    yield "fmod", 2, x.fmod(1.5)
    for name in ("sqrt", "rsqrt", "log", "log2", "log10", "log1p"):
        yield name, 16, getattr(p, name)()
    for name in ("exp", "exp2", "expm1"):
        yield name, 16, getattr(x, name)()
    for name in ("sin", "cos", "tan", "atan", "sinh", "cosh", "tanh", "asinh", "erf"):
        yield name, 32, getattr(x, name)()
    for name in ("asin", "acos", "atanh", "erfinv"):
        yield name, 32, getattr(u, name)()
    yield "acosh", 32, (p + 1).acosh()
    for name in ("floor", "ceil", "trunc", "round", "neg", "abs", "sign"):
        yield name, 0, getattr(x * 0.75, name)()
    yield "relu", 0, x.relu()
    yield "sigmoid", 64, x.sigmoid()
    yield "lerp", 4, T.lerp(x, y, 0.5)
    yield "isnan of 0 / 0", 0, ((x - x) / (x - x)).isnan()


def whole(x, y):
    """(name, 0, result) of what integers alone have."""
    d = y.clamp(min=1)
    yield "x // d", 0, x // d
    yield "bits", 0, (x & y) | (x ^ 5)
    yield "shifts", 0, (x << 2) + (x >> 1)
    yield "gcd", 0, T.gcd(x, y)


def off(got, right, bound):
    """The elements of `got`, off the cards, that are not `right` within `bound`."""
    if got.shape != right.shape:
        return got.numel() or 1
    if not got.dtype.is_floating_point:
        return int((got.long() != right.to(got.dtype).long()).sum())
    if got.dtype != torch.float32:  # rounded once more, to 8 bits
        bound = bound + 2**16
    error = (got.double() - right).abs()
    near = error <= bound * UNIT * right.abs() + 1e-37
    return int(
        (~(near | (got.double() == right) | (got.isnan() & right.isnan()))).sum()
    )


def placed(tensors, how):
    """The tensors on tt: split over the cards, whole on each, or some of both."""
    out = []
    for i, tensor in enumerate(tensors):
        kept = how == "kept" or (how == "mixed" and i % 2 == 1)
        there = tensor.to("tt")
        dim = max(range(tensor.dim()), key=lambda d: tensor.shape[d])
        out.append(
            komorebi_nn.replicate(there) if kept else komorebi_nn.shard(there, dim)
        )
    return out


def compare(dtype, how):
    """The operators that are wrong on `dtype` with the tensors placed `how`."""
    whole_numbers = not dtype.is_floating_point
    low = 0 if dtype == torch.uint8 else -40
    sizes = ((3, 40, 77), (3, 40, 77), (1, 1, 77), (3, 40, 1))
    host = [torch.randint(low, 41, size) for size in sizes]
    host = [t.to(dtype) if whole_numbers else t.double() / 8 for t in host]
    here = placed([t.to(dtype) for t in host], how)
    kinds = [(arithmetic, 4), (whole, 2) if whole_numbers else (floating, 3)]
    names, wrong = 0, []
    for kind, count in kinds:
        for (name, bound, got), (_, _, right) in zip(
            kind(*here[:count]), kind(*host[:count]), strict=True
        ):
            names += 1
            if bad := off(got.cpu(), right, bound):
                wrong.append(f"{name} ({bad})")
    print(f"{dtype}, {how}: {names} operators, wrong {wrong}", flush=True)
    return wrong


def casts(how):
    """The casts between dtypes that differ from the CPU's; arange, eye and linspace."""
    dtypes = [*FLOATS, *INTEGERS, torch.bool, torch.int64, torch.int8, torch.float64]
    host = torch.randint(0, 100, (5, 33, 64))
    wrong = []
    for start in dtypes:
        given = host.to(start)
        (there,) = placed([given], how)
        for end in dtypes:
            if not torch.equal(there.to(end).cpu(), given.to(end)):
                wrong.append(f"{start} to {end}")
    half = torch.randn(3, 700)
    (there,) = placed([half], how)
    for end in (torch.bfloat16, torch.int32):
        if not torch.equal((there * 100).to(end).cpu(), (half * 100).to(end)):
            wrong.append(f"fractions to {end}")
    for name, make in (
        ("arange", lambda device: torch.arange(5, 5000, 3, device=device)),
        ("arange of floats", lambda device: torch.arange(0, 90, 0.5, device=device)),
        ("eye", lambda device: torch.eye(70, 40, device=device)),
        ("full", lambda device: torch.full((70, 40), 2.5, device=device)),
    ):
        if not torch.equal(make("tt").cpu(), make("cpu")):
            wrong.append(name)
    print(f"casts and fills, {how}: wrong {wrong}", flush=True)
    return wrong


def by_one(x, one):
    """Maps of x and of one element for all of x's; in place too."""
    y, z = x.clone(), torch.zeros_like(x)
    y *= one
    z.copy_(one)
    yield from (one + x, x * one, x < one, one * one, x.float() + one, y, z)
    yield torch.where(x > x[0, 0, 0], x, one)
    yield one.expand(5, 70) + 0


def elements(how):
    """The elements of a tensor, its others not 0, that a map does not take for all of
    its own as the CPU does, to the bit but for a 0's sign."""
    wrong = []
    for dtype in (*FLOATS, *INTEGERS, torch.bool):
        x, base = torch.randint(0, 200, (2, 3, 40, 77))
        if dtype == torch.bool:
            x, base = x > 99, base > 99
        elif dtype != torch.uint8:
            x, base = (x - 99) / 7, (base - 99) / 7
        x, base = x.to(dtype), base.to(dtype)
        if dtype.is_floating_point:
            base[0, 0, 1], base[1, 33, 18] = -float("inf"), float("nan")
        there, at = placed([x, base], how)
        for place in ((0, 0, 0), (0, 0, 1), (0, 2, 3), (1, 33, 18), (2, 39, 76)):
            pairs = zip(by_one(there, at[place]), by_one(x, base[place]), strict=True)
            for i, (got, right) in enumerate(pairs):
                got = got.cpu()
                nan = (got != got) & (right != right)
                if got.dtype != right.dtype or not ((got == right) | nan).all():
                    wrong.append(f"element {place} of {dtype}, map {i}")
    print(f"one element for all, {how}: wrong {wrong}", flush=True)
    return wrong


@komorebi_nn.kernel
@km.tile_function
def less(x, a, b):
    return x * a - x * b


HEADS = ((2, 300, 24, 128), (8, 33, 4, 32), (64, 20, 3, 64), (1, 2000, 12, 96))


def heads(how):
    """Maps of heads side by side and what is equal over some of their dims, whose pages
    a core makes once and keeps, that are off."""
    wrong = []
    for (b, s, h, d), dtype in itertools.product(HEADS, FLOATS):
        sizes = ((b, s, h * d), (s, 1, d), (b, s, 1, d), (b, 1, h, d), (s, h, 1))
        host = [torch.randint(-40, 41, size).double() / 8 for size in sizes]
        here = placed([t.to(dtype) for t in host], how)
        (x, *rest), (right, *others) = here, host
        x, right = x.view(b, s, h, d), right.view(b, s, h, d)
        for size, y, z in zip(sizes[1:], rest, others, strict=True):
            if bad := off((x * y).cpu(), right * z, 2):
                wrong.append(f"{[b, s, h, d]} * {list(size)} of {dtype} ({bad})")
        both, exact = less(x, *rest[:2]), right * others[0] - right * others[1]
        if bad := off(both.cpu(), exact, 2):
            wrong.append(f"{[b, s, h, d]}, two products, of {dtype} ({bad})")
    print(f"heads side by side, {how}: wrong {wrong}", flush=True)
    return wrong


@komorebi_nn.kernel
@km.tile_function
def halves(x, c, s):
    return x * c + komorebi_nn.turn_halves(x) * s


@komorebi_nn.kernel
@km.tile_function
def pairs(x, c, s):
    return x * c + komorebi_nn.turn_pairs(x) * s


def turned(x, by_halves):
    """(-b, a) of the halves of the last dim, or of each two columns."""
    if by_halves:
        a, b = x.chunk(2, -1)
        return T.cat((-b, a), -1)
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return T.stack((-b, a), -1).flatten(-2)


def turns():
    """Rotary embeddings that are off: heads side by side and apart, each of the inputs
    split over the cards by each dim or whole."""
    wrong = []
    sizes = ((2, 300, 5, 128), (2, 2000, 3, 64), (1, 40, 2, 512), (2, 70, 4, 96))
    for (b, s, h, d), dtype, dim in itertools.product(
        sizes, FLOATS, (None, 0, 1, 2, 3)
    ):
        host = [
            torch.randint(-40, 41, n).double() / 8
            for n in ((b, s, h, d), *[(s, 1, d)] * 2)
        ]
        for apart in (False, True):
            x, c, z = (t.to(dtype).to("tt") for t in host)
            right = list(host)
            if apart:
                x, c, z = x.transpose(1, 2), c.transpose(0, 1), z.transpose(0, 1)
                right = [
                    host[0].transpose(1, 2),
                    *(t.transpose(0, 1) for t in host[1:]),
                ]
                x = x.contiguous() + 0
            x = komorebi_nn.replicate(x) if dim is None else komorebi_nn.shard(x, dim)
            for by, call in ((True, halves), (False, pairs)):
                exact = right[0] * right[1] + turned(right[0], by) * right[2]
                if bad := off(call(x, c, z).cpu(), exact, 2):
                    wrong.append(
                        f"{[b, s, h, d]} by {dim}, {dtype}, {by, apart} ({bad})"
                    )
    print(f"turned: wrong {wrong}", flush=True)
    return wrong


def cost(count):
    """Microseconds of x + y: waited for, in a chain, and to give it."""
    for shape in ((32, 32), (1024, 1024)):
        for dtype in FLOATS:
            x, y = (torch.ones(shape, dtype=dtype, device="tt") for _ in range(2))
            for _ in range(20):
                x = x + y
            komorebi_nn.synchronize()
            began = time.perf_counter()
            for _ in range(count):
                x + y
                komorebi_nn.synchronize()
            alone = (time.perf_counter() - began) / count * 1e6
            given = 0
            for _ in range(20):  # so few that the list has room for them
                began = time.perf_counter()
                for _ in range(40):
                    x = x + y
                given += (time.perf_counter() - began) / 800 * 1e6
                komorebi_nn.synchronize()
            began = time.perf_counter()
            for _ in range(count):
                x = x + y
            komorebi_nn.synchronize()
            chain = (time.perf_counter() - began) / count * 1e6
            print(
                f"x + y of {list(shape)} {dtype}: alone {alone:.1f} us, in a chain "
                f"{chain:.1f} us; Python and the host give one in {given:.1f} us"
            )


def main():
    """The comparisons and the costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--count", type=int, default=2000, help="calls of a cost")
    options = parser.parse_args()
    began = time.perf_counter()
    komorebi_nn.mesh(range(options.cards))
    print(f"{options.cards} card(s), open after {time.perf_counter() - began:.1f} s")
    torch.manual_seed(3)
    wrong = []
    for how in ("split", "kept", "mixed") if options.cards > 1 else ("kept",):
        for dtype in (*FLOATS, *INTEGERS):
            wrong += compare(dtype, how)
        wrong += casts(how)
        wrong += elements(how)
        wrong += heads(how)
    wrong += turns()
    print(f"compared after {time.perf_counter() - began:.1f} s", flush=True)
    cost(options.count)
    print(komorebi_nn.counters())
    komorebi_nn.close()
    if wrong:
        raise SystemExit(f"wrong: {wrong}")


if __name__ == "__main__":
    main()
