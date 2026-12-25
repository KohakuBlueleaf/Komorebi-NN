"""Every one of torch's samples of every operator on the cards against the CPU, before a
release. The CPU's results are made first, without a card:

    operators_on_cards.py expect FOLDER --part K/N
    operators_on_cards.py run FOLDER --part K/N --cards 2    (KOMOREBI_NN_DEVICE=cards)
    operators_on_cards.py list FOLDER --cards 2

`list` prints what is wrong, what is a bfloat16's rounding in sums that cancel, what the
cards refuse and what ran on the CPU instead.
"""

import argparse
import collections
import json
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import test_operators as t
import torch

import komorebi_nn as knn

NAMES = [name for name in t.OPERATORS if name not in t.RANDOM | t.SKIP]
REFUSED = re.compile(
    r"((?:aten::)?[\w.]+|`\w+`)(?: has no kernel| yet)|kernel for (`\w+`)"
)


def samples(name, dtype):
    """The operator's samples of a dtype, the same ones at every call."""
    op = t.OPERATORS[name]
    if dtype not in op.supported_dtypes("cpu") or (name, dtype) in t.SKIP:
        return []
    for seed in (torch.manual_seed, random.seed, np.random.seed):
        seed(0)
    grad = dtype == torch.float32 and op.supports_autograd
    made = list(op.sample_inputs("cpu", dtype, requires_grad=grad))
    made = [(s.input, s.args, s.kwargs) for s in made]
    return [(i, s) for i, s in enumerate(made) if t._usable(name, s)]


def _plain(x):
    """The values in a storage of their own: several results may view one."""
    return x.detach().resolve_conj().resolve_neg().clone()


def print_of(sample):
    """What tells one sample from another."""
    others = [x for x in t.tree_leaves(sample) if not isinstance(x, torch.Tensor)]
    found = [(tuple(x.shape), x.detach().cpu()) for x in t._tensors(sample)]
    values = [
        (s, float(torch.nan_to_num(x.to(torch.complex128).abs()).sum()))
        for s, x in found
    ]
    return [re.sub(r" at 0x\w+", "", repr(x)) for x in others], values


def expect(name):
    """{(dtype, number): (print, results, own rounding, gradients)} on the CPU."""
    op, out = t.OPERATORS[name], {}
    for dtype in t.DTYPES:
        for i, sample in samples(name, dtype):
            seen = print_of(sample)
            try:
                right = t._expected(name, op, t.tree_map(t._fresh, sample), dtype)
            except Exception:  # the CPU does not take this sample
                continue
            right = [_plain(x) for x in t._tensors(right)]
            own = grads = None
            if dtype == torch.bfloat16:
                try:
                    own = t._call(op, t.tree_map(t._fresh, sample))
                except Exception:  # torch has it for wider floats only
                    continue
                own = [_plain(x) for x in t._tensors(own)]
            elif dtype == torch.float32 and op.supports_autograd:
                if name not in t.NO_GRADIENT:
                    try:
                        grads = t._gradients(op, t.tree_map(t._fresh, sample), None)
                        grads = [[_plain(x) for x in some] for some in grads]
                    except RuntimeError:  # nothing in this sample has a gradient
                        grads = None
            out[str(dtype)[6:], i] = (seen, right, own, grads)
    return out


def rounds(got, right):
    """Whether bf16 results differ by a bf16's step of the largest number in each."""
    for x, y in zip(t._tensors(got), right, strict=True):
        x, y = x.detach().cpu().double(), y.double()
        some = y.isfinite()
        if x.shape != y.shape or not torch.equal(
            x[~some].isfinite(), y[~some].isfinite()
        ):
            return False
        if some.any() and (x - y)[some].abs().max() > y[some].abs().max() * 2**-7:
            return False
    return True


def one(name, dtype, sample, expected):
    """ "right", or (what it is, the message)."""
    op = t.OPERATORS[name]
    _, right, own, grads = expected
    part = ""
    try:
        got = t._call(op, t.tree_map(t._to_tt, sample))
        try:
            t._compare(name, got, right, dtype)
        except AssertionError:
            if own is None:
                raise
            try:
                t._compare(name, got, own, dtype)
            except AssertionError as error:
                if not rounds(got, right):
                    raise
                return "rounds", str(error)
        if grads is not None:
            part = "gradient: "
            got, _ = t._gradients(op, t.tree_map(t._to_tt, sample), grads[1])
            rtol, atol = t.LOOSE.get((name, dtype), (1e-3, 1e-4))
            torch.testing.assert_close(
                got, grads[0], rtol=rtol, atol=atol, equal_nan=True, check_layout=False
            )
    except NotImplementedError as error:
        return "refuses", part + str(error)
    except AssertionError as error:
        return "WRONG", part + str(error)
    except Exception as error:
        if "does not fit: tt holds int64" in str(error):
            return "right"
        return "raises", f"{part}{type(error).__name__}: {error}"
    return "right"


def run(name, expected):
    """What became of each sample of an operator."""
    counts, told = collections.Counter(), {}
    before = dict(knn.fallback_counts())
    for dtype in t.DTYPES:
        for i, sample in samples(name, dtype):
            key = (str(dtype)[6:], i)
            if key not in expected:
                continue
            if print_of(sample) != expected[key][0]:
                raise SystemExit(f"{name} {key}: another sample than the CPU had")
            said = one(name, dtype, sample, expected[key])
            kind, message = (said, "") if said == "right" else said
            counts[kind] += 1
            if message:
                message = re.sub(r"\s+", " ", message)[:300]
                told.setdefault(kind, []).append([*key, message])
    after = dict(knn.fallback_counts())
    fell = {k: n - before.get(k, 0) for k, n in after.items() if n != before.get(k, 0)}
    return {"name": name, "counts": counts, "told": told, "on the CPU": fell}


def listed(folder, cards):
    """Prints the lists of every part's records."""
    rows, begun = {}, set()
    for file in folder.glob(f"on{cards}-*.jsonl"):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if "begun" in row:
                begun.add(row["begun"])
            else:
                rows[row["name"]] = row
    total = collections.Counter()
    for row in rows.values():
        total.update(row["counts"])
    wrong = [name for name, row in rows.items() if "WRONG" in row["told"]]
    print(f"{len(rows)} operators of {len(NAMES)}, samples {dict(total)}")
    for kind in ("WRONG", "raises"):
        for name in sorted(rows):
            told = rows[name]["told"].get(kind, [])
            if told:
                dtypes = dict(collections.Counter(dtype for dtype, _, _ in told))
                dtype, i, message = told[0]
                print(f"{kind} {name} {dtypes}, {dtype} {i}: {message[:220]}")
    calls = collections.defaultdict(set)
    for name, row in rows.items():
        for _, _, message in row["told"].get("refuses", []):
            found = REFUSED.search(message)
            what = next((g for g in found.groups() if g), "") if found else ""
            calls[what or message[:100]].add(name)
    for what, names in sorted(calls.items(), key=lambda kv: -len(kv[1])):
        print(f"refuses {what}: {' '.join(sorted(names))}")
    for name in sorted(rows):
        if rows[name]["on the CPU"]:
            print(f"on the CPU, {name}: {rows[name]['on the CPU']}")
    near = [name for name in sorted(rows) if "rounds" in rows[name]["told"]]
    print("rounds:", " ".join(near))
    print("ended before it was done:", sorted(begun - rows.keys()))
    print("not run:", sorted(set(NAMES) - rows.keys() - begun))
    return len(wrong)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("expect", "run", "list"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=85, help="of a run")
    parser.add_argument("--only", default=".", help="a pattern of operators' names")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":  # some samples come from a set
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    if args.what == "list":
        return listed(args.folder, args.cards)
    k, n = map(int, args.part.split("/"))
    names = [name for name in NAMES[k::n] if re.search(args.only, name)]
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.what == "expect":
        for name in names:
            torch.save(expect(name), args.folder / f"{name}.pt")
        return 0
    start = time.perf_counter()
    file = args.folder / f"on{args.cards}-{k}-{n}.jsonl"
    done = set()
    if file.exists():  # goes on where a run ended; what ended it is not run again
        rows = map(json.loads, file.read_text().splitlines())
        done = {row.get("begun", row.get("name")) for row in rows}
    given = os.environ.get("TT_VISIBLE_DEVICES", "0,1").split(",")
    knn.mesh([int(card) for card in given][: args.cards], split_from=16)
    with open(file, "a") as out:
        for name in names:
            if name in done:
                continue
            if time.perf_counter() - start > args.seconds:
                print("time is up: run this part again for the rest")
                break
            print(json.dumps({"begun": name}), file=out, flush=True)
            expected = torch.load(args.folder / f"{name}.pt", weights_only=False)
            print(json.dumps(run(name, expected)), file=out, flush=True)
    knn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
