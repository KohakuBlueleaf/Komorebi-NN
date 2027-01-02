"""Every kernel of an out= form with inputs of each dtype, results of each and dtype= of
each, against the CPU, whose answers are made first, without a card:

    dtypes_on_cards.py expect FILE
    dtypes_on_cards.py run FILE      (KOMOREBI_NN_DEVICE=cards)

Ends with 1 when a value, a dtype or a shape is wrong. test_out.py runs it on the host.
"""

import collections
import functools
import sys

import test_out as t
import torch

F32, BF16, I32, I64, U8, BOOL = INPUTS = [
    torch.float32,
    torch.bfloat16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
]
RESULTS = [*INPUTS, torch.complex64]
CALLS = 2  # of one kernel
#: torch writes past the end of a result, which ends the process sooner or later.
BREAKS = {"_logcumsumexp.out"}
WRAPS = (
    "torch wraps small integers, the number they meet too, before the result's dtype"
)
ROUNDS = "torch resizes uint8 images in whole numbers"
UNSIZED = "torch leaves the result as it was given"
#: What differs from torch on purpose or is torch's own fault: the inputs, and why.
KNOWN = {
    "_upsample_bicubic2d_aa.out": ([U8], ROUNDS),
    "_upsample_bilinear2d_aa.out": ([U8], ROUNDS),
    "upsample_bicubic2d.out": ([U8], ROUNDS),
    "upsample_bilinear2d.out": ([U8], ROUNDS),
    "addcmul.out": ([I32, I64, U8], WRAPS),
    "gt.Scalar_out": ([U8], WRAPS),
    "mse_loss_backward.grad_input": ([U8], WRAPS),
    "pow.Tensor_Scalar_out": ([U8], WRAPS),
    "smooth_l1_loss_backward.grad_input": ([U8], WRAPS),
    "sub.out": ([U8], WRAPS),
    "binary_cross_entropy.out": ([F32, BF16], UNSIZED),
    "binary_cross_entropy_backward.grad_input": ([F32, BF16], UNSIZED),
    "log_sigmoid_forward.output": ([F32, BF16], "a scratch of the CPU's kernel"),
    "div.out": ([I32, I64, U8], "a complex number over 0"),
    "histc.out": ([BF16], "values on the border of two bins"),
    "polygamma.out": ([I32, I64], "at a pole"),
    "bucketize.Tensor_out": ([U8], "values that are not sorted"),
    "searchsorted.Tensor_out": ([U8], "values that are not sorted"),
}
#: Their second results are places, which equal values have in any order.
PLACES = {"kthvalue.values", "topk.values"}


kernels = functools.cache(t._kernels)


def ask(name, call, how, dtype, like, device):
    """The results of one call: of the plain form, with dtype=, or given one."""
    kernel = kernels()[name]
    plain, form, given = call
    given = t._on(device, given)
    if how == "out=":
        dtypes = [dtype, *like[1:]]
        made = [torch.empty(0, dtype=d, device=device) for d in dtypes]
        names = [a.name for a in kernel._schema.arguments if a.is_out]
        inputs = {n: v for n, v in given.items() if n in form}
        kernel(**inputs, **dict(zip(names, made, strict=True)))
    else:
        made = plain(**given, **({"dtype": dtype} if how == "dtype=" else {}))
    return [x.detach().resolve_conj().cpu() for x in t._tensors(made)]


def calls():
    """(kernel, call, how, input dtype, result dtype, the plain results' dtypes)."""
    for name, kernel in kernels().items():
        if name in t.RANDOM | BREAKS:
            continue
        results = sum(a.is_out for a in kernel._schema.arguments)
        for plain, _, _, form, given in t._calls()[name][:CALLS]:
            tensors = t._tensors(given)
            for dtype in INPUTS if tensors else [None]:
                turned = _turned(given, tensors[0].dtype, dtype) if tensors else given
                call = plain, list(form), turned
                try:
                    like = [
                        x.dtype for x in ask(name, call, "plain", None, None, "cpu")
                    ]
                except t.ERRORS:
                    continue
                if len(like) != results:
                    continue
                yield name, call, "plain", dtype, None, like
                for how in ("out=", "dtype=") if "dtype" in form else ("out=",):
                    for result in RESULTS:
                        yield name, call, how, dtype, result, like


def _turned(given, old, new):
    def turn(x):
        return x.to(new) if isinstance(x, torch.Tensor) and x.dtype == old else x

    return t.tree_map(turn, given)


def expected():
    """The calls that torch takes, with its results."""
    found = []
    for name, call, how, dtype, result, like in calls():
        call = call[0], call[1], {k: v for k, v in call[2].items() if k != "dtype"}
        try:
            want = ask(name, call, how, result, like, "cpu")
        except t.ERRORS:
            continue
        found.append((name, call, how, dtype, result, like, want))
    return found


def _off(name, ours, want, rounded):
    """What is wrong of one result, or None. rounded: a bf16 is in it."""
    if ours.dtype != want.dtype or ours.shape != want.shape:
        return f"{ours.dtype} {tuple(ours.shape)}, not {want.dtype} {tuple(want.shape)}"
    exact = not (want.is_floating_point() or want.is_complex())
    if want.is_complex():
        ours, want = torch.view_as_real(ours), torch.view_as_real(want)
    a, b = ours.double(), want.double()
    within = 0 * b
    if not exact:
        within = 1e-2 * b.abs() + 1e-2
        if rounded and b.numel():
            largest = b.nan_to_num(0, 0, 0).abs().max()
            within = 4e-2 * b.abs() + 1e-2 * largest + 1e-2
    right = (a == b) | (a.isnan() & b.isnan()) | ((a - b).abs() <= within)
    if right.all():
        return None
    k = int((~right).flatten().nonzero()[0])
    return (
        f"{int((~right).sum())} of {right.numel()} values: {a.flatten()[k]:.5g}, "
        f"not {b.flatten()[k]:.5g}"
    )


def faults(rows):
    """({kernel: what is wrong of its calls}, how many calls the device refuses)."""
    found, refused = collections.defaultdict(list), collections.Counter()
    for name, call, how, dtype, result, like, want in rows:
        if dtype in KNOWN.get(name, ((), ""))[0]:
            continue
        try:
            ours = ask(name, call, how, result, like, "tt")
        except t.ERRORS:
            refused[name] += 1
            continue
        for k, (a, b) in enumerate(zip(ours, want, strict=True)):
            if k and name in PLACES:
                continue
            if off := _off(name, a, b, BF16 in (dtype, result)):
                found[name].append(f"{dtype} {how} {result}: {off}")
    return dict(found), refused


def main():
    """The two commands."""
    what, file = sys.argv[1:]
    if what == "expect":
        rows = [
            (name, (f"{c[0]._schema.name}/{c[0]._schema.overload_name}", *c[1:]), *rest)
            for name, c, *rest in expected()
        ]
        torch.save(rows, file)
        print(len(rows), "calls that torch takes")
        return 0
    rows = []
    for name, (plain, *call), *rest in torch.load(file, weights_only=False):
        base, overload = plain.removeprefix("aten::").split("/")
        op = getattr(getattr(torch.ops.aten, base), overload or "default")
        rows.append((name, (op, *call), *rest))
    found, refused = faults(rows)
    for name, lines in found.items():
        print(f"WRONG {name}: {len(lines)}:", *lines[:3], sep="\n    ")
    print("refused, by kernel:", dict(refused))
    print(f"{len(rows)} calls, {len(found)} kernels with something wrong")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
