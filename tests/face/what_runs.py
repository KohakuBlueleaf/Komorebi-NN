"""Writes docs/internals/operators.md: what raises on a card, by running torch's own
samples of its operators on the host device, which counts the calls no card has a
kernel for. python tests/face/what_runs.py"""

import os
import warnings
from pathlib import Path

os.environ["KOMOREBI_NN_DEVICE"] = "host"

import torch  # noqa: E402
from operator_tables import SKIP  # noqa: E402
from test_operators import OPERATORS, _call, _some, _tensors, _to_tt  # noqa: E402
from torch.utils._pytree import tree_map  # noqa: E402

import komorebi_nn as knn  # noqa: E402

PAGE = Path(__file__).parents[2] / "docs/internals/operators.md"
HEAD = """# What does not run on a card

Written by `python tests/face/what_runs.py`, which runs torch's own samples of {count}
operators (its table `op_db`) and their gradients; those not listed run. A call that is
listed raises `NotImplementedError`. Sparse, quantized and nested tensors and the float8
dtypes are not held at all.
"""


def attempt(run):
    """What a card lacks for run(): "" for a kernel no device has, else operators."""
    knn.reset_fallback_counts()
    try:
        run()
    except NotImplementedError:
        return {""}
    except Exception:  # a sample made to fail
        return None
    return set(knn.fallback_counts())


def backward(op, sample):
    """The gradient of what `op` gives for `sample`; its forward is not looked at."""
    out = [t for t in _tensors(_call(op, sample)) if t.requires_grad]
    knn.reset_fallback_counts()
    if out:
        sum(t.abs().sum() for t in out).backward()


def lacking(op, dtype):
    """({forward: what is lacking}, the same of the gradient), a set for each sample."""
    if dtype not in op.supported_dtypes("cpu"):
        return [], []
    grad = dtype.is_floating_point and op.supports_autograd
    calls, gradients = [], []
    for s in _some(op.sample_inputs("cpu", dtype, requires_grad=grad), 12):
        sample = (s.input, s.args, s.kwargs)
        calls.append(attempt(lambda s=sample: _call(op, tree_map(_to_tt, s))))
        if grad and calls[-1] is not None and "" not in calls[-1]:
            gradients.append(
                attempt(lambda s=sample: backward(op, tree_map(_to_tt, s)))
            )
    return [c for c in calls if c is not None], [g for g in gradients if g is not None]


def packed():
    """The one function of komorebi_nn's own that no card runs."""
    x = torch.randn(5, 2, 32, device="tt", requires_grad=True)
    knn.sdpa_varlen(x, x, x, [0, 2, 5]).sum().backward()


def main():
    """Runs every operator and writes the page."""
    left_out = SKIP - {"argsort"}
    names = [n for n in OPERATORS if n[0] != "_" and n[:5] != "torch"]
    names = [n for n in names if n not in left_out]
    whole, some, needs, gradient, narrow, integer = [], [], {}, [], [], []
    warnings.simplefilter("ignore")
    for name in names:
        op = OPERATORS[name]
        calls, gradients = lacking(op, torch.float32)
        calls = calls or lacking(op, torch.int64)[0]
        kernels = set().union(*calls) - {""}
        if calls and all("" in c for c in calls):
            whole.append(name)
        elif any("" in c for c in calls):
            some.append(name)
        elif kernels:
            for kernel in kernels:
                needs.setdefault(kernel.split("::")[1].split(".")[0], []).append(name)
        elif any(gradients):
            gradient.append(name)
        elif any("" in c for c in lacking(op, torch.int64)[0]):
            integer.append(name)
        elif any("" in c for c in lacking(op, torch.complex64)[0]):
            narrow.append(name)

    for kernel in attempt(packed):
        needs[kernel] = ["komorebi_nn.sdpa_varlen"]

    def line(operators):
        return ", ".join(f"`{n}`" for n in sorted(operators))

    text = [HEAD.format(count=len(names))]
    text += ["## On a card only\n\nThe host device runs these, and warns.\n"]
    text += ["| Without a kernel | Raises in |\n|---|---|"]
    text += [f"| `{k}` | {line(v)} |" for k, v in sorted(needs.items())]
    for title, operators in (
        ("On no device", whole),
        ("With some arguments", some),
        ("Their gradient", gradient),
        ("With integers", integer),
        ("With complex64", narrow),
    ):
        text += [f"\n## {title}\n\n{line(operators) or 'None.'}"]
    PAGE.write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
