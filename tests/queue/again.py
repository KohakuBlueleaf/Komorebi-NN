"""Calls that come again run by the plan kept of the first ones: every family at the
shapes poisoned.py draws, each case on its values, on others, and on its values twice
more, always in other memory. The results on the same values have the same bits, and
every kept plan is compared with a new one. Exits 1 where one is not.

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
    for family, n in cases.items():
        print(f"{family}: {n} cases, {kept[family]} calls by a kept plan")
    print(f"{sum(cases.values())} cases, {wrong} wrong")
    komorebi_nn.close()
    return wrong != 0


if __name__ == "__main__":
    raise SystemExit(main())
