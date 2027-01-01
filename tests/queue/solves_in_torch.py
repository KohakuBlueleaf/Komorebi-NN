"""Triangular systems from torch on the cards: how far A X is from B against float64,
the gradients, what is refused, and what they cost."""

import argparse
import sys
import time

import torch

import komorebi_nn

ROWS = (1, 2, 5, 16, 31, 32, 33, 63, 64, 65, 100, 128, 150)
WIDTHS = (1, 3, 32, 40, 128, 130, 192, 300)
BATCHES = ((), (1,), (3,), (2, 3), (2, 1), (1, 3), (5, 2, 3), (130,))
STEP = {torch.float32: 2.0**-24, torch.bfloat16: 2.0**-8}


def triangle(rng, batch, n, upper, unit, hard):
    """A matrix whose unread part is NaN, and what is read of it in float64."""
    a = torch.randn(*batch, n, n, generator=rng) * (0.5 if hard else 0.5 / n**0.5)
    each = torch.arange(n)
    size = torch.rand(*batch, n, generator=rng)
    # a diagonal of one size, or of sizes 2^-6 to 2^6
    size = 2 ** (12 * size - 6) if hard else 1 + size
    a[..., each, each] = size * torch.where(a[..., each, each] < 0, -1, 1)
    full = torch.ones(n, n, dtype=torch.bool)
    read = full.triu(int(unit)) if upper else full.tril(-int(unit))
    return a.where(read, float("nan")), read


def plain(a, read, unit):
    wide = a.double().where(read, 0.0)
    return wide + torch.eye(a.shape[-1], dtype=torch.float64) if unit else wide


def far(a, x, b, left):
    """The residual over |A| |X|, element by element: what the rounding of the steps
    bounds however the system is conditioned."""
    if not left:
        a, x, b = a.mT, x.mT, b.mT
    size = (a.abs() @ x.abs()).clamp_min(1e-30)
    return float(((a @ x - b).abs() / size).max())


def case(rng):
    """What is wrong with one random system and its gradients."""

    def number(low, high):
        return int(torch.randint(low, high, (), generator=rng))

    def one_of(what):
        return what[number(0, len(what))]

    n, width = one_of(ROWS), one_of(WIDTHS)
    batch = one_of(BATCHES)
    others = [batch[i:] for i in range(len(batch) + 1)]
    others += [tuple(1 if number(0, 2) else k for k in batch)]
    batches = [batch, one_of(others)]
    if number(0, 2):
        batches.reverse()
    upper, left, unit, turned, hard = (bool(number(0, 2)) for _ in range(5))
    hard = hard and n <= 33  # beyond it X soon overflows
    dtype = one_of((torch.float32, torch.float32, torch.bfloat16))
    told = f"{batches} {n} x {width} {str(dtype)[6:]}" + "".join(
        f" {name}"
        for name, on in zip(
            ("upper", "right", "unit", "turned", "hard"),
            (upper, not left, unit, turned, hard),
            strict=True,
        )
        if on
    )
    a, read = triangle(rng, batches[0], n, upper, unit, hard)
    a = a.to(dtype)
    b = torch.randn(*batches[1], *((n, width) if left else (width, n)), generator=rng)
    b = b.to(dtype)
    on = a.mT.contiguous().to("tt").mT if turned else a.to("tt")
    how = {"upper": upper, "left": left, "unitriangular": unit}
    x = torch.linalg.solve_triangular(on, b.to("tt"), **how).cpu()
    wide = plain(a, read, unit)
    right = torch.linalg.solve_triangular(wide, b.double(), **how)
    if x.shape != right.shape or x.dtype != dtype:
        return f"{told}: {list(x.shape)} {x.dtype}"
    most = (n + 4) * STEP[torch.float32] + (dtype == torch.bfloat16) * STEP[dtype]
    error = far(wide, x.double(), b.double(), left)
    if not error <= most:
        return f"{told}: residual {error:.1e} of {most:.1e}"
    if hard or dtype != torch.float32 or number(0, 3):
        return ""
    # the gradients; a's is 0 in what is not read
    on, more = on.detach().requires_grad_(), b.to("tt").requires_grad_()
    weight = torch.randn(right.shape, generator=rng)
    made = torch.linalg.solve_triangular(on, more, **how)
    got = torch.autograd.grad(made, (on, more), weight.to("tt"))
    wide.requires_grad_()
    b = b.double().requires_grad_()
    made = torch.linalg.solve_triangular(wide, b, **how)
    want = torch.autograd.grad(made, (wide, b), weight.double())
    for name, g, r in zip("AB", got, want, strict=True):
        error = float((g.cpu().double() - r).norm() / r.norm().clamp_min(1e-30))
        if not error < 1e-5:
            return f"{told}: the gradient of {name} is {error:.1e} off"
    return ""


def edges():
    """What is wrong with empty systems, out=, the older calls and what is refused."""
    wrong = []
    solve = torch.linalg.solve_triangular
    for a, b in (((0, 0), (0, 3)), ((3, 3), (3, 0)), ((0, 3, 3), (3, 2))):
        for left in (True, False):
            b = b if left else (*b[:-2], b[-1], b[-2])
            x = solve(
                torch.ones(a).to("tt"), torch.ones(b).to("tt"), upper=True, left=left
            )
            want = solve(torch.ones(a), torch.ones(b), upper=True, left=left)
            if x.shape != want.shape:
                wrong.append(f"empty {a} {b}: {list(x.shape)}")
    a = torch.eye(40) * 2 + torch.randn(40, 40).tril(-1) / 40
    b = torch.randn(40, 7)
    want = solve(a, b, upper=False)
    to = torch.zeros(40, 7).to("tt")
    solve(a.to("tt"), b.to("tt"), upper=False, out=to)
    spread = a @ a.mT
    found = {
        "out=": (to, want),
        "over b itself": (b.to("tt"), want),
        "triangular_solve": (
            torch.triangular_solve(b.to("tt"), a.to("tt"), upper=False)[0],
            want,
        ),
        "the same transposed": (
            torch.triangular_solve(b.to("tt"), a.mT.to("tt"), transpose=True)[0],
            want,
        ),
        "cholesky_solve": (
            torch.cholesky_solve(b.to("tt"), a.to("tt")),
            torch.linalg.solve(spread, b),
        ),
        "cholesky_solve upper": (
            torch.cholesky_solve(b.to("tt"), a.mT.to("tt"), upper=True),
            torch.linalg.solve(spread, b),
        ),
    }
    over = found["over b itself"][0]
    solve(a.to("tt"), over, upper=False, out=over)
    for name, (got, right) in found.items():
        if not torch.allclose(got.cpu(), right, rtol=1e-5, atol=1e-6):
            wrong.append(name)
    # a diagonal of 0, and numbers whose reciprocals are at the ends of fp32
    d = torch.tensor([0.0, -0.0, float("inf"), float("nan"), 2.0**-126, 2.0**126, -3.0])
    got = solve(d.view(-1, 1, 1).to("tt"), torch.ones(7, 1, 1).to("tt"), upper=True)
    if not torch.equal(got.cpu().flatten().nan_to_num(7), (1 / d).nan_to_num(7)):
        wrong.append(f"reciprocals: {got.cpu().flatten().tolist()}")
    eye = torch.eye(3).to("tt")
    for told, a, b in (
        ("3 x 3 with 4 rows", eye, torch.ones(4, 2).to("tt")),
        ("no square", torch.ones(3, 2).to("tt"), torch.ones(3, 2).to("tt")),
        ("two dtypes", eye, torch.ones(3, 2, dtype=torch.bfloat16).to("tt")),
        ("integers", eye.int(), torch.ones(3, 2).int().to("tt")),
        ("complex64", eye.to(torch.complex64), eye.to(torch.complex64)),
    ):
        try:
            solve(a, b, upper=True)
            wrong.append(f"{told}: no error")
        except RuntimeError as error:
            if "solve_triangular" not in str(error):
                wrong.append(f"{told}: {error}")
    return wrong


def times():
    for batch, width in (((2, 32, 16), 128), ((2, 16, 16), 192), ((1,), 128)):
        a = torch.randn(*batch, 64, 64).div(64).to("tt")
        b = torch.randn(*batch, 64, width).to("tt")
        for told, one, upper, unit in (
            ("lower, unit diagonal", a, False, True),
            ("its transpose", a.mT, True, True),
            ("lower", a + torch.eye(64).to("tt"), False, False),
        ):
            how = {"upper": upper, "unitriangular": unit}
            for _ in range(2):
                komorebi_nn.synchronize()
                start = time.perf_counter()
                for _ in range(20):
                    torch.linalg.solve_triangular(one, b, **how)
                komorebi_nn.synchronize()
                took = (time.perf_counter() - start) / 20
            print(
                f"{list(batch)} 64 x {width}, {told}: {took * 1e6:.0f} us", flush=True
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--cases", type=int, default=150)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-times", action="store_true", help="as for a prebuild")
    args = parser.parse_args()
    komorebi_nn.mesh(range(args.cards), split_from=4096)
    wrong = edges()
    for i in range(args.cases):
        rng = torch.Generator().manual_seed(args.seed * 100000 + i)
        if said := case(rng):
            wrong.append(f"case {i}: {said}")
    print("\n".join(wrong), flush=True)
    fallen = dict(komorebi_nn.fallback_counts())
    print(
        f"ran {args.cases} cases, wrong {len(wrong)}, on the CPU {fallen}", flush=True
    )
    if not args.no_times:
        times()
    komorebi_nn.close()
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
