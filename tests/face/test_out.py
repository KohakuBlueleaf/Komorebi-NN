"""Every kernel of an out= form, given a result of each kind, against its plain form and
torch's own answer. The kernels are those registered; their calls are the ones that
torch's samples of all operators make, backward too.
"""

import functools
import re
import warnings
from pathlib import Path
from unittest import mock

import pytest
import torch
from torch.testing._internal.common_methods_invocations import op_db
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

PARTS = 8
CALLS = 3  # of one kernel
RANDOM = {
    "bernoulli.out",
    "multinomial.out",
    "normal.Tensor_Tensor_out",
    "normal.Tensor_float_out",
    "normal.float_Tensor_out",
    "randperm.generator_out",
}
#: Their second result is a scratch of torch's CPU kernel, empty elsewhere.
SCRATCH = {"log_sigmoid_forward.output"}
#: Its plain form has another name.
NOT_CALLED = {"adaptive_avg_pool3d_backward.grad_input"}


def _kernels():
    """The names of the registered kernels that are given their results."""
    names = torch._C._dispatch_get_registrations_for_dispatch_key("PrivateUse1")
    found = {}
    for name in sorted(n.removeprefix("aten::") for n in names if "aten::" in n):
        base, _, overload = name.partition(".")
        packet = getattr(torch.ops.aten, base, None)
        if overload and packet is not None and overload in packet.overloads():
            op = getattr(packet, overload)
            if op._schema.arguments[-1].is_out:
                found[name] = op
    return found


def _form(schema):
    """The arguments but the results, with their types."""
    return {a.name: str(a.type) for a in schema.arguments if not a.is_out}


class _Calls(TorchDispatchMode):
    """Keeps the first calls of each operator, on tensors of their own."""

    def __init__(self):
        super().__init__()
        self.seen = {}

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        kept = self.seen.setdefault(op, [])
        if len(kept) < CALLS and all(
            t.numel() < 5000 and not t.is_sparse for t in _tensors((args, kwargs))
        ):
            kept.append(tree_map(_copy, (args, kwargs)))
        return op(*args, **kwargs)


def _tensors(x):
    return [t for t in tree_leaves(x) if isinstance(t, torch.Tensor)]


def _copy(x):
    return x.detach().clone() if isinstance(x, torch.Tensor) else x


def _more():
    """Calls that no sample makes: of an operator's plain form."""
    ops = torch.ops.aten
    x, image, w = torch.randn(3, 4), torch.randn(2, 3, 5, 5), torch.randn(4, 4)
    at = torch.randint(0, 3, (2, 4))
    smaller, line = torch.randn(2, 3, 3, 3), torch.arange(5.0)
    return [
        (ops._addmm_activation.default, (x, x, w)),
        (ops._logcumsumexp.default, (x, 1)),
        (ops._upsample_bicubic2d_aa.default, (image, [3, 3], False)),
        (
            ops._upsample_bicubic2d_aa_backward.default,
            (smaller, [3, 3], [2, 3, 5, 5], False),
        ),
        (ops.adaptive_avg_pool2d.default, (image, [2, 2])),
        (ops.adaptive_avg_pool3d.default, (image, [2, 2, 2])),
        (ops.all.dims, (x, [0])),
        (ops.any.dims, (x, [0])),
        (ops.clamp_max.default, (x, 0.5)),
        (ops.conj_physical.default, (torch.complex(x, x + 1),)),
        (ops.isin.Scalar_Tensor, (1, at)),
        (ops.isin.Tensor_Scalar, (at, 1)),
        (ops.norm.ScalarOpt_dim_dtype, (x, 2, [0], False), {"dtype": torch.float32}),
        (ops.normal.float_Tensor, (1.0, x.abs())),
        (ops.randperm.generator, (5,), {"generator": None}),
        (ops.range.step, (0, 5, 1)),
        (ops.scatter.reduce, (x, 0, at, x), {"reduce": "add"}),
        (ops.scatter.value_reduce, (x, 0, at, 2.0), {"reduce": "add"}),
        (ops.searchsorted.Scalar, (line, 2.5)),
    ]


@functools.cache
def _calls():
    """The calls of each kernel: its plain form, the arguments, and those of out=."""
    torch.manual_seed(0)
    calls = _Calls()
    # the samples seed torch, which writes down the stack for each device not there
    quick = mock.patch("traceback.format_stack", return_value=[])
    with quick, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for op in op_db:
            for dtype in (torch.float32, torch.int64):
                if dtype not in op.supported_dtypes("cpu"):
                    continue
                grad = dtype == torch.float32 and op.supports_autograd
                try:
                    samples = list(op.sample_inputs("cpu", dtype, requires_grad=grad))
                except Exception:  # noqa: S112 - it needs what is not installed
                    continue
                for s in samples[:: max(1, len(samples) // 4)]:
                    try:
                        with calls:
                            y = op(s.input, *s.args, **s.kwargs)
                            if grad:
                                sum(t.sum() for t in _tensors(y)).backward()
                    except Exception:  # noqa: S112 - a sample of an error, or no grad
                        continue
    for plain, args, *kwargs in _more():
        calls.seen.setdefault(plain, []).append((args, *(kwargs or [{}])))
    found = {}
    for name, kernel in _kernels().items():
        form = _form(kernel._schema)
        found[name] = []
        packet = getattr(torch.ops.aten, name.partition(".")[0])
        for overload in packet.overloads():
            plain = getattr(packet, overload)
            names = _form(plain._schema)
            extra = names.keys() - form.keys()
            if plain._schema.is_mutable or not form.items() <= names.items():
                continue
            if extra <= {"dtype", "layout", "device", "pin_memory", "memory_format"}:
                for args, kwargs in calls.seen.get(plain, []):
                    given = dict(zip(names, args, strict=False)) | kwargs
                    found[name].append((plain, args, kwargs, form, given))
    return found


def _on(device, x):
    def move(v):
        if isinstance(v, torch.Tensor):
            return v.clone().to(device)
        return torch.device(device) if isinstance(v, torch.device) else v

    return tree_map(move, x)


#: torch is not asked: it writes past the end of some.
ALONE = {"an input", "one element shown often"}
KINDS = [
    "nothing",
    "another shape",
    "gaps",
    "a part to grow",
    "an input",
    "another type",
    "one element shown often",
]
OTHER = {
    torch.float32: torch.int32,
    torch.int64: torch.float32,
    torch.bool: torch.int32,
}
ERRORS = (RuntimeError, IndexError, ValueError, TypeError)


def _result(kind, like, device):
    """A result to be given, of the type and for the sizes of `like`."""

    def full(*sizes):
        return torch.ones(sizes, dtype=like.dtype, device=device)

    if kind == "nothing":
        return full(0)
    if kind == "another shape":
        return full(*like.shape, 2)
    if kind == "gaps":
        return full(*like.shape, 2)[..., 0]
    if kind == "another type":
        return full(*like.shape).to(OTHER.get(like.dtype, torch.complex64))
    if kind == "one element shown often":
        return full(*(1 for _ in like.shape)).expand(like.shape)
    return full(like.numel() + 8)[2:4]


def _give(kernel, call, kind, device, like):
    """The results after the call; None: it has no input to give as one."""
    _, _, _, form, given = call
    given = _on(device, {n: v for n, v in given.items() if n in form})
    made = [_result("nothing" if kind == "an input" else kind, t, device) for t in like]
    if kind == "an input":
        inputs = [t for t in _tensors(given) if t.dtype == like[0].dtype]
        if not inputs:
            return None
        made[0] = inputs[0]
    outs = [a.name for a in kernel._schema.arguments if a.is_out]
    kernel(**given, **dict(zip(outs, made, strict=True)))
    return [t.resolve_conj().cpu() for t in made]


def _same(a, b):
    return a.shape == b.shape and torch.allclose(
        a, b, rtol=1e-4, atol=1e-4, equal_nan=True
    )


def _faults(name, kernel, call):
    """What is wrong of one call given a result of each kind."""
    plain, args, kwargs, _, _ = call
    try:
        want = _tensors(plain(*_on("cpu", args), **_on("cpu", kwargs)))
    except ERRORS:  # torch does not take it from outside
        return
    if len(want) != sum(a.is_out for a in kernel._schema.arguments):
        return
    try:
        mine = _tensors(plain(*_on("tt", args), **_on("tt", kwargs)))
        mine = [t.resolve_conj().cpu() for t in mine]
    except ERRORS as error:
        if "tt holds int64" not in str(error):
            yield f"the plain form is refused: {error}"
        return
    for kind in KINDS:
        torchs, refused = None, False
        try:
            if kind not in ALONE:
                torchs = _give(kernel, call, kind, "cpu", want)
        except ERRORS:
            refused = True
        try:
            made = _give(kernel, call, kind, "tt", want)
        except ERRORS as error:
            # the operators that call the private ones check it
            private = name.startswith("_") and kind == "another type"
            if not refused and not private and kind not in ALONE:
                yield f"{kind}: refused: {error}"
            continue
        if kind == "one element shown often" and any(t.numel() > 1 for t in want):
            yield f"{kind}: accepted"
            continue
        for k, t in enumerate(made or []):
            if torchs is None and not torch.can_cast(mine[k].dtype, t.dtype):
                yield f"{kind}: {mine[k].dtype} written into {t.dtype}"
                continue
            right = _same(t, mine[k].to(t.dtype)) or (torchs and _same(t, torchs[k]))
            if name in RANDOM:
                right = t.shape == mine[k].shape
            if not right and name not in SCRATCH:
                yield f"{kind}: {tuple(t.shape)}, not {tuple(mine[k].shape)}, or values"


@pytest.mark.parametrize("part", range(PARTS))
def test_a_given_result(part):
    kernels = _kernels()
    faults = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in list(kernels)[part::PARTS]:
            calls = _calls()[name]
            assert bool(calls) == (name not in NOT_CALLED), f"{name}: no call"
            found = {
                f for call in calls[:CALLS] for f in _faults(name, kernels[name], call)
            }
            if found:
                faults[name] = sorted(found)
    assert not faults, "\n".join(f"{n}: {f}" for n, f in faults.items())


def test_torch_is_asked_for_every_structured_operator():
    """torch checks a call of these in what a kernel of ours replaces (outs.cpp)."""
    yaml = pytest.importorskip("yaml")
    packaged = Path(pytest.importorskip("torchgen").__file__).parent / "packaged"
    listed = packaged / "ATen/native/native_functions.yaml"
    functions = yaml.safe_load(listed.read_text())
    structured = {f["func"].partition("(")[0] for f in functions if f.get("structured")}
    source = Path(__file__).parents[2] / "src/komorebi_nn/native/face/outs.cpp"
    asked = set(re.findall(r"add<at::_ops::(\w+)>", source.read_text()))
    ours = {n.replace(".", "_") for n in _kernels() if n in structured}
    assert ours == asked


def test_arguments_are_checked():
    x, whole = (
        torch.randn(3, 4, device="tt"),
        torch.ones(3, 4, dtype=torch.int32, device="tt"),
    )
    column = x[:, :1].clone()
    for call in (
        lambda: torch.logcumsumexp(x[:0], 5),
        lambda: torch.kthvalue(x[0, 0], 3),
        lambda: torch.nn.functional.gelu(x, approximate="other"),
        lambda: x[:1].expand(3, 4).copy_(x),
        lambda: torch.mul(whole, 2.5, out=whole),
        lambda: torch.add(column, x[:, 0], out=column),
    ):
        with pytest.raises((RuntimeError, IndexError)):
            call()
    assert torch.nn.functional.hardtanh(whole * 9, -1.5, 6.5).eq(6).all()


def test_nothing_is_added(close):
    """torch's own check of index_add takes no empty source on every device."""
    at, x = torch.empty(0, dtype=torch.int64), torch.ones(5)
    out = torch.empty(0, device="tt")
    torch.index_add(x.to("tt"), 0, at.to("tt"), torch.empty(0, device="tt"), out=out)
    close(out, x)


def test_nothing_is_written_into_a_constant():
    for kept in (torch.zeros(6), torch.zeros(4, 5), torch.zeros(0)):
        for shape in ((0, 0), (0, 2, 2), (3, 0)):
            out = kept.to("tt").zero_()[:0].view(-1)[:0].view(shape)
            assert torch.tril(torch.zeros(shape, device="tt"), out=out) is out


def test_a_joined_result_is_sized(close):
    a, b = torch.randn(2, 3), torch.randn(4, 3)
    right = torch.cat([a, b])
    for sizes in ((0,), (6, 3), (3,), (6, 3, 2)):
        for _ in range(3):  # a call that is kept, too
            out = torch.empty(sizes, device="tt")
            assert torch.cat([a.to("tt"), b.to("tt")], out=out) is out
            close(out, right)


def test_what_cannot_be_joined():
    """With a result given, no check of torch's stands before the kernel."""
    a, scalar = torch.randn(2, 3, device="tt"), torch.ones((), device="tt")
    for parts, dim in (
        ([scalar], 0),
        ([a, scalar], 0),
        ([a, a], 2),
        ([a, a[:, :2]], 0),
    ):
        with pytest.raises((RuntimeError, IndexError)):
            torch.cat(parts, dim, out=torch.empty(0, device="tt"))
    out = torch.ones(3, device="tt")
    assert torch.cat([a[:0, 0], a[:0, 0]], out=out).shape == (0,)


@pytest.mark.parametrize("op, args", [("mean", (1,)), ("max", ())])
def test_an_input_that_takes_the_result(op, args, close):
    """torch reads it after it has resized it."""
    x = torch.randn(5, 1)
    ours, call = x.to("tt"), getattr(torch, op)
    assert call(ours, *_on("tt", args), out=ours) is ours
    close(ours, call(x, *args))


@pytest.mark.parametrize("name", ["sum", "prod", "nansum"])
@pytest.mark.parametrize("whole", [torch.int32, torch.int64, torch.uint8, torch.bool])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32])
def test_whole_numbers_of_a_sum_are_of_its_elements(name, whole, dtype):
    x = (torch.rand(6, 5) * 4).to(dtype)
    op = getattr(torch, name)
    want = op(x, dim=1, dtype=whole)
    assert torch.equal(op(x.to("tt"), dim=1, dtype=whole).cpu(), want)
    if name != "nansum" or not dtype.is_floating_point:
        out = torch.empty(0, dtype=whole, device="tt")
        assert torch.equal(op(x.to("tt"), dim=1, out=out).cpu(), want)


@pytest.mark.parametrize(
    "name, dtype",
    [
        (n, d)
        for n in ("sum", "prod", "nansum")
        for d in (torch.float32, torch.int32, torch.uint8, torch.bool)
    ],
)
def test_a_sum_asked_for_as_bool_is_of_truths(name, dtype):
    """Whether any element is not 0, whatever they add up to; of a product, all."""
    op = getattr(torch, name)
    wraps = torch.tensor([[2, 128], [1, 255], [0, 4], [0, 0]])
    for x in (torch.ones(3, 256), wraps, torch.tensor([[1, -1, 0], [2, 3, -5]])):
        x = x.abs().to(dtype) if dtype == torch.uint8 else x.to(dtype)
        for dim in (0, 1):
            want, y = op(x, dim, dtype=torch.bool), x.to("tt")
            assert torch.equal(op(y, dim, dtype=torch.bool).cpu(), want)
            out = torch.empty(0, dtype=torch.bool, device="tt")
            assert torch.equal(op(y, dim, dtype=torch.bool, out=out).cpu(), want)
        assert op(y, dtype=torch.bool).item() == op(x, dtype=torch.bool).item()


def test_a_result_is_of_the_inputs_type_first():
    """A sum of bytes goes round at 256, whatever it is then stored in."""
    x = torch.tensor([200, 7], dtype=torch.uint8)
    for op in (torch.add, torch.mul, torch.sub):
        out = torch.zeros(2, dtype=torch.int32)
        ours = out.to("tt")
        op(x, x + 1, out=out)
        op(x.to("tt"), x.to("tt") + 1, out=ours)
        assert ours.tolist() == out.tolist()


def test_a_number_that_a_small_integer_type_lacks_is_refused():
    x, mask = (
        torch.ones(3, dtype=torch.uint8, device="tt"),
        torch.ones(3, device="tt") > 0,
    )
    for write in (
        lambda: torch.where(mask, x, 300),
        lambda: x.fill_(256),
        lambda: x.masked_fill_(mask, 300),
    ):
        with pytest.raises(RuntimeError, match="without overflow"):
            write()
    assert x.cpu().tolist() == [1, 1, 1]


@pytest.mark.parametrize("right", [False, True])
def test_a_fraction_is_searched_among_integers(right):
    x = torch.tensor([-3, 0, 2, 2, 1 << 25, (1 << 25) + 1])
    for v in (-3.5, -0.5, 2, 2.5, 1e12, -1e12, float("inf")):
        want = torch.searchsorted(x, v, right=right)
        assert torch.searchsorted(x.to("tt"), v, right=right).cpu() == want, v
        assert torch.bucketize(v, x.to("tt"), right=right).cpu() == want, v
    # torch rounds this one to float32
    among = torch.searchsorted(x.to("tt"), (1 << 25) + 0.5, right=right)
    assert among.item() == 5


def test_inputs_and_results_of_every_dtype():
    """What differs from torch, and why, is listed in dtypes_on_cards.py."""
    import dtypes_on_cards as every  # noqa: PLC0415 (it imports this file)

    found, _ = every.faults(every.expected())
    assert not found, "\n".join(f"{k}: {v[:3]}" for k, v in found.items())
