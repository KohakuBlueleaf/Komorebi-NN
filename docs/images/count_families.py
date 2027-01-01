"""Counts torch's own table of operators by the kernel family each one needs, and
writes FAMILIES in measured.py: python docs/images/count_families.py. It runs torch's
samples on the host device, which counts the calls no card has a kernel for.

An operator runs if at least half of its samples do, in the first of DTYPES it has. By
the same rule the samples' records of operators_on_cards.py on two cards give the same
count; the random ones and argsort, which that leaves out, are counted here alone."""

import collections
import os
import re
import sys
import warnings
from pathlib import Path

os.environ["KOMOREBI_NN_DEVICE"] = "host"
os.environ["KNN_ALL_SAMPLES"] = "1"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tests" / "face"))

import torch  # noqa: E402
from operator_tables import RANDOM, SKIP  # noqa: E402
from test_operators import OPERATORS, _call, _some, _to_tt  # noqa: E402
from torch.utils._pytree import tree_map  # noqa: E402

import komorebi_nn as knn  # noqa: E402

# The family -> what a device counts for it. An operator is of the first family here
# that at least half of its samples need, else of the one that most of them need. An
# average over windows ("weigh") and an attention are products of the matrix unit.
ORDER = {
    "product": ("matmul", "conv", "conv_input_grad", "weigh", "attention"),
    "normalize": ("normalize", "softmax"),
    "sort": ("sort",),
    "scan": ("scan", "max_pool", "solve"),
    "scatter": ("scatter",),
    "reduce": ("reduce",),
    "map": ("map",),
    "move": ("concat", "gather", "write", "move", "relabel", "nonzero"),
}
DTYPES = (torch.bfloat16, torch.float32, torch.int64, torch.complex64)


def reached(op, dtype):
    """For each of the operator's samples what it made the device do; "missing" in it
    where a card has no kernel."""
    found = []
    for s in _some(op.sample_inputs("cpu", dtype, requires_grad=False), 12):
        before = knn.counters()
        knn.reset_fallback_counts()
        try:
            _call(op, tree_map(_to_tt, (s.input, s.args, s.kwargs)))
        except NotImplementedError:
            found.append({"missing"})
            continue
        except Exception:  # a sample made to fail, an integer past 32 bits
            continue
        after = knn.counters().items()
        done = {what for what, count in after if count > before.get(what, 0)}
        found.append(done | ({"missing"} if knn.fallback_counts() else set()))
    return found


def family(name):
    """The operator's family; "view" for one that runs nothing, "missing" for one that
    raises on a card, None for one that torch does not run on the CPU either."""
    op = OPERATORS[name]
    dtype = next((d for d in DTYPES if d in op.supported_dtypes("cpu")), None)
    samples = reached(op, dtype) if dtype else []
    if not samples:
        return None
    for of, calls in {"missing": ("missing",), **ORDER}.items():
        if 2 * sum(any(c in done for c in calls) for done in samples) >= len(samples):
            if of != "missing" and name in RANDOM:
                return "random"
            return of
    needs = collections.Counter(
        of for done in samples for of, calls in ORDER.items() if done & set(calls)
    )
    return needs.most_common(1)[0][0] if needs else "view"


def main():
    """Counts and writes."""
    warnings.simplefilter("ignore")
    names = [n for n in OPERATORS if n[0] != "_" and n[:5] != "torch"]
    names = [n for n in names if n not in SKIP - {"argsort"}]
    found = collections.defaultdict(list)
    for name in names:
        found[family(name)].append(name)
    left_out = found.pop(None, [])
    lines = [f'    "{of}": {len(ops)},\n' for of, ops in found.items()]
    page = REPO / "docs" / "images" / "measured.py"
    block = "FAMILIES = {\n" + "".join(sorted(lines)) + "}\n"
    page.write_text(
        re.sub(r"FAMILIES = \{.*?\}\n", block, page.read_text(), flags=re.S)
    )
    for of, ops in found.items():
        print(of, len(ops), " ".join(sorted(ops)))
    print("not counted", len(left_out), " ".join(sorted(left_out)))


if __name__ == "__main__":
    main()
