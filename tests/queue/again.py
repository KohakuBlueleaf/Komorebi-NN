"""Calls that come again run by the plan kept of the first ones: every family at the
shapes poisoned.py draws, each case on its values, on others, and on its values twice
more, always in other memory; and calls that differ from one another in one thing alone,
in turn, which must not take each other's plans. The results on the same values have the
same bits, and every kept plan is compared with a new one. Exits 1 where one is not.

    python tests/queue/again.py [--only map] [--cases 40] [--seed 1] [--seconds 60]
"""

import argparse
import collections
import os
import random
import time

os.environ["KOMOREBI_NN_CHECK_PLANS"] = "1"

import poisoned
import torch
import torch.nn.functional as F

import komorebi_nn


def look(family, number, seed):
    """One case: what it is, and which of its later results are not the first's."""
    draw = random.Random(f"{family} {number} {seed}")
    torch.manual_seed(draw.randrange(1 << 30))
    what, given, call = poisoned.FAMILIES[family](draw)
    others = [t.roll(1, -1) if t.dim() else t for t in given]
    held, seen = [], []  # held: so that no memory is given twice
    for tensors in (given, others, given, given):
        there = [t.to("tt") for t in tensors]
        out = call(*there)
        held += [*there, *out]
        seen.append([t.cpu() for t in out])
    differ = [
        f"result {i} the {when} time"
        for when, later in (("third", seen[2]), ("fourth", seen[3]))
        for i, (a, b) in enumerate(zip(seen[0], later, strict=True))
        if a.shape != b.shape or not torch.equal(poisoned.bits(a), poisoned.bits(b))
    ]
    return f"{what} {str(given[0].dtype)[6:]}", differ


def neighbours():
    """{what differs: calls of (x, y, i, w, q) that differ in it}. The sizes let them:
    x and y [4, 64, 64], i such positions, w [64], q [2, 4, 64, 32] in bf16."""
    pool, norm = F.max_pool2d, F.layer_norm

    def attend(**how):
        return lambda x, y, i, w, q: F.scaled_dot_product_attention(q, q, q, **how)

    def drop(seed):
        def call(x, y, i, w, q):
            torch.manual_seed(seed)
            return F.dropout(x, 0.5)

        return call

    keep = torch.ones(64, 64, dtype=torch.bool).tril(3)
    return {
        "a view's start": [lambda x, *_, n=n: x[:, n : n + 32] + 1 for n in (0, 1, 32)],
        "a view's strides": [
            lambda x, y, *_: x + y,
            lambda x, y, *_: x + y.transpose(1, 2),
            lambda x, y, *_: x + y.flip(2),
        ],
        "a move's strides": [
            lambda x, *_: x.transpose(1, 2).contiguous(),
            lambda x, *_: x[:, :, ::2].clone(),
            lambda x, *_: x[:, :, :32].clone(),
        ],
        "a move's start": [lambda x, *_, n=n: x[:, n : n + 32].clone() for n in (0, 5)],
        "a scalar": [lambda x, *_, n=n: x * n for n in (2.0, 3.0, 0.1)],
        "a map's steps": [
            lambda x, y, *_: x + y,
            lambda x, y, *_: x - y,
            lambda x, y, *_: y - x,
            lambda x, y, *_: x * y,
        ],
        "the same memory": [
            lambda x, *_: torch.cat([x, x], 1),
            lambda x, y, *_: torch.cat([x, y], 1),
            lambda x, y, *_: torch.cat([y, x], 1),
        ],
        "a type": [lambda x, *_: x + 1, lambda x, *_: x.bfloat16() + 1],
        "a draw": [drop(1), drop(2)],
        "a concat's dim": [lambda x, y, *_, d=d: torch.cat([x, y], d) for d in (1, 2)],
        "a gather's dim": [lambda x, y, i, *_, d=d: x.gather(d, i) for d in (1, 2)],
        "a scatter's dim": [
            lambda x, y, i, *_, d=d: x.scatter_add(d, i, y) for d in (1, 2)
        ],
        "a scatter's op": [
            lambda x, y, i, *_, o=o: x.scatter_reduce(1, i, y, o)
            for o in ("sum", "amax", "amin")
        ],
        "a reduction's op": [
            lambda x, *_: x.sum(1),
            lambda x, *_: x.amax(1),
            lambda x, *_: x.amin(1),
            lambda x, *_: x.mean(1),
        ],
        "a reduction's dims": [lambda x, *_, d=d: x.sum(d) for d in (1, 2)],
        "a variance's correction": [
            lambda x, *_, c=c: x.var(1, correction=c) for c in (0, 1, 2)
        ],
        "a softmax": [
            lambda x, *_: x.softmax(1),
            lambda x, *_: x.softmax(2),
            lambda x, *_: x.log_softmax(2),
        ],
        "a norm's eps": [
            lambda x, y, i, w, q, e=e: norm(x, [64], w, w, e) for e in (1e-5, 1e-1)
        ],
        "a norm's weight": [
            lambda x, y, i, w, q: norm(x, [64], w, None),
            lambda x, y, i, w, q: norm(x, [64], w, w),
        ],
        "a scan's op": [lambda x, *_: x.cumsum(1), lambda x, *_: x.cummax(1)[0]],
        "a scan's dim": [lambda x, *_, d=d: x.cumsum(d) for d in (1, 2)],
        "a sort's order": [
            lambda x, *_, d=d: x.sort(2, descending=d)[0] for d in (True, False)
        ],
        "a sort's dim": [lambda x, *_, d=d: x.sort(d)[0] for d in (1, 2)],
        "a window": [
            lambda x, *_: pool(x, 3, 2, 1),
            lambda x, *_: pool(x, 4, 2, 1),
            lambda x, *_: pool(x, 3, 2, 1, 1, True),
            lambda x, *_: pool(x, 2, 2, 0),
            lambda x, *_: pool(x, 2, 2, 1, 2),
        ],
        "attention's scale": [attend(scale=s) for s in (0.1, 0.2)],
        "attention's keys": [attend(), attend(is_causal=True)],
        "attention's mask": [
            lambda x, y, i, w, q, k=k: F.scaled_dot_product_attention(
                q, q, q, k.to(q.device)
            )
            for k in (keep, keep.float() - 1)
        ],
    }


def alone(what, calls, seed):
    """Which of `calls`, given in turn four times, each time in other memory, do not
    give what each gives at first."""
    torch.manual_seed(seed)
    x, y = torch.randn(4, 64, 64), torch.randn(4, 64, 64)
    i, w = torch.randint(0, 64, (4, 64, 64)), torch.randn(64)
    given = x, y, i, w, torch.randn(2, 4, 64, 32).bfloat16()
    held, first, wrong = [], None, []
    for time_ in range(4):
        there = [t.to("tt") for t in given]
        out = [call(*there) for call in calls]
        held += [*there, *out]
        seen = [t.cpu() for t in out]
        first = first or seen
        for n, (a, b) in enumerate(zip(first, seen, strict=True)):
            if a.shape != b.shape or not torch.equal(
                poisoned.bits(a), poisoned.bits(b)
            ):
                wrong.append(f"call {n} the {time_ + 1}. time")
    return wrong


def main():
    """Draws the cases, of all families in turn."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default="", help="families whose names have this")
    parser.add_argument("--cases", type=int, default=40, help="of each family")
    parser.add_argument("--first", type=int, default=0, help="the first case's number")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=60)
    asked = parser.parse_args()
    began, wrong = time.monotonic(), 0
    cases, kept = collections.Counter(), collections.Counter()
    for what, calls in neighbours().items():
        try:
            differ = alone(what, calls, asked.seed)
        except Exception as problem:
            differ = [f"{type(problem).__name__}: {problem}"]
        if differ:
            wrong += 1
            print(f"WRONG {what}: {'; '.join(differ)[:300]}")
    print(f"{len(neighbours())} things that differ alone, {wrong} wrong")
    for number in range(asked.first, asked.first + asked.cases):
        for family in (name for name in poisoned.FAMILIES if asked.only in name):
            if time.monotonic() - began > asked.seconds:
                break
            before = komorebi_nn.counters().get("kept_plans", 0)
            try:
                what, differ = look(family, number, asked.seed)
            except Exception as problem:
                what, differ = "", [f"{type(problem).__name__}: {problem}"]
            cases[family] += 1
            kept[family] += komorebi_nn.counters().get("kept_plans", 0) - before
            if differ:
                wrong += 1
                print(f"WRONG {family} {number}: {what}: {'; '.join(differ)[:300]}")
    counts = komorebi_nn.counters()
    print({k[6:]: n for k, n in counts.items() if k.startswith("plans.")})
    for family, n in cases.items():
        print(f"{family}: {n} cases, {kept[family]} calls by a kept plan")
    print(f"{sum(cases.values())} cases, {wrong} wrong")
    komorebi_nn.close()
    return wrong != 0


if __name__ == "__main__":
    raise SystemExit(main())
