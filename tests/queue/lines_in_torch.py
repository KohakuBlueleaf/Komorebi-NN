"""Scans, look-ups, searches, bags and turned operands along every dim and over long
lines, against torch on the CPU: python tests/queue/lines_in_torch.py"""

# ruff: noqa: B023 - each function is called in the turn that makes it
import argparse
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

parser = argparse.ArgumentParser()
parser.add_argument("--cards", type=int, default=1)
cards = parser.parse_args().cards
if cards > 1:
    komorebi_nn.mesh(range(cards), split_from=4096)

torch.manual_seed(1)
bad = 0
H, S, L, B = torch.bfloat16, torch.float32, torch.int64, torch.bool


def same(name, got, want, tol=0.0):
    global bad
    got = got.cpu()
    ok = got.shape == want.shape and got.dtype == want.dtype
    if ok:
        if tol:
            e = (
                (got.double() - want.double()).abs().max()
                / want.double().abs().max().clamp_min(1e-30)
            ).item()
            ok = e <= tol
            name += f" {e:.1e}"
        else:
            ok = torch.equal(got, want)
    bad += not ok
    print("ok   " if ok else "WRONG", name, flush=True)


def both(name, f, *xs, tol=0.0):
    w = f(*xs)
    g = f(*[x.to("tt") for x in xs])
    for k, (a, b) in enumerate(
        zip(
            g if isinstance(g, (tuple, list)) else [g],
            w if isinstance(w, (tuple, list)) else [w],
        )
    ):
        same(f"{name} {k}", a, b, tol)


def turned(f):
    return lambda x, y: f(x, y.mT)


i = lambda hi, *s: torch.randint(0, hi, s)
for d in (L, torch.uint8):
    both(
        f"xor one turned {d}",
        turned(torch.bitwise_xor),
        i(99, 3, 700, 410).to(d),
        i(99, 410, 700).to(d),
    )
both(
    "xor turned and repeated",
    lambda x, y: x ^ y.mT[:, None],
    i(99, 3, 5, 700, 410),
    i(99, 3, 410, 700),
)
both(
    "where turned",
    lambda x, y: torch.where(y.mT > 50, x, -x),
    torch.randn(700, 410).to(H),
    i(99, 410, 700),
)
both("cast turned", lambda x: x.mT.to(S), i(99, 2, 900, 777))
both("mul fp32 turned", turned(torch.mul), torch.randn(700, 410), torch.randn(410, 700))
for d in (H, S, L, B, torch.uint8, torch.int8):
    x = (
        i(2 if d == B else 200, 611, 513).to(d)
        if not d.is_floating_point
        else torch.randn(611, 513).to(d)
    )
    for k in (0, 1):
        both(
            f"gather {d} {k}",
            lambda x, j, k=k: x.gather(k, j),
            x,
            i(x.shape[k], 611, 513),
        )
        both(
            f"index_select {d} {k}",
            lambda x, j, k=k: x.index_select(k, j),
            x,
            i(x.shape[k], 777),
        )
    both(
        f"few rows {d}",
        lambda x, j: x.index_select(1, j),
        x.reshape(-1)[: 8 * 39000].reshape(8, 39000),
        i(39000, 50000),
    )
    both(
        f"gather deep {d}",
        lambda x, j: x.gather(0, j),
        x[:600, :512].reshape(12, 50, 512),
        i(12, 12, 50, 512),
    )
for shape in ((205, 8, 320), (9, 64, 96), (3, 40, 5, 64), (33, 1000)):
    for d in (H, S, L):
        x = i(9, *shape) if d == L else torch.randn(shape).to(d)
        for k in range(len(shape) - 1):
            if d == L:
                both(f"cumsum {shape} {k} {d}", lambda x: x.cumsum(k), x)
            else:
                same(
                    f"cumsum {shape} {k} {d}",
                    x.to("tt").cumsum(k),
                    x.double().cumsum(k).to(d),
                    6e-3 if d == H else 1e-5,
                )
            both(f"cummax {shape} {k} {d}", lambda x: x.cummax(k), x)
x = torch.randn(4, 90, 30, 64)
same(
    "cumsum of a view", x.to("tt")[1:, :, ::2].cumsum(1), x[1:, :, ::2].cumsum(1), 1e-5
)
y = torch.zeros(90, 64, device="tt")
torch.cumsum(x[0, :, 0].to("tt"), 0, out=y)
same("cumsum out", y, x[0, :, 0].cumsum(0), 1e-5)
for d in (H, S, L):
    mk = (lambda n: i(5000, n)) if d == L else (lambda n: torch.randn(n).to(d))
    for n in (100, 70000):
        for right in (False, True):
            both(
                f"searchsorted {d} {n} {right}",
                lambda s, v: torch.searchsorted(s, v, right=right),
                mk(n).sort()[0],
                mk(200000).reshape(400, 500),
            )
        both(f"isin {d} {n}", torch.isin, mk(200000), mk(n))
w = torch.randn(300, 96).to(H)
j = i(300, 50, 400)
p = torch.rand(50, 400).to(H)
for m in ("sum", "mean"):
    for pad in (None, 7):
        for per in (None, p) if m == "sum" else (None,):

            def bag(w, j, p=None):
                w = w.detach().requires_grad_()
                o = F.embedding_bag(j, w, mode=m, padding_idx=pad, per_sample_weights=p)
                o.backward(torch.ones_like(o))
                return o.detach(), w.grad

            want = bag(w.double(), j, None if per is None else per.double())
            got = bag(w.to("tt"), j.to("tt"), None if per is None else per.to("tt"))
            for k in (0, 1):
                same(
                    f"bag {m} {pad} {per is not None} {k}", got[k], want[k].to(H), 1e-2
                )
for a in ((0, 1, 50001), (-8, 8, 30000), (3, -5, 9999)):
    for base in (10.0, 2.0):
        w = torch.logspace(*a, base=base, dtype=torch.float64)
        g = torch.logspace(*a, base=base, device="tt").cpu().double()
        e = ((g - w) / w).abs().max().item()
        bad += e > 3e-7
        print("ok   " if e <= 3e-7 else "WRONG", "logspace", a, base, f"{e:.1e}")
for a in ((500, 700, 0), (700, 500, -3), (600, 600, 5)):
    same(f"tril {a}", torch.tril_indices(*a, device="tt"), torch.tril_indices(*a))
    same(f"triu {a}", torch.triu_indices(*a, device="tt"), torch.triu_indices(*a))
# What is not finite in a row reaches the bags that hold the row, and no other.
w, j = torch.randn(300, 96).to(H), torch.randint(4, 300, (8, 2048))
w[0], w[1, 5], w[2, 5], w[3, 7] = float("inf"), float("inf"), -float("inf"), float("nan")
j[1, 9], j[2, 3], j[3, 1], j[3, 2], j[4, 4] = 0, 1, 1, 2, 3
want = F.embedding_bag(j, w.float(), mode="sum")
got = F.embedding_bag(j.to("tt"), w.to("tt"), mode="sum").cpu().float()
alike = all(
    torch.equal(f(want), f(got)) for f in (torch.isnan, torch.isposinf, torch.isneginf)
)
bad += not alike
print("ok   " if alike else "WRONG", "bags with rows that are not finite")
for outside in (300, -1):  # of 300 rows, in a bag that is not the last
    at = j.clone()
    at[3, 5] = outside
    try:
        F.embedding_bag(at.to("tt"), torch.ones(300, 96, device="tt").to(H)).cpu()
        told = False
    except (RuntimeError, IndexError):
        told = True
    bad += not told
    print("ok   " if told else "WRONG", "bag, an index outside:", outside)
print("wrong", bad)
sys.exit(bad > 0)
