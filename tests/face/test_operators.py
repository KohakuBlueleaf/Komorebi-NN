"""torch's own samples of every operator, on tt against the CPU: dtype, shape and value,
and the gradients of float32.

KNN_ALL_SAMPLES=1 runs every sample, not an even choice of them.
"""

import os
import warnings

import pytest
import torch
from operator_tables import BY_VALUE, LOOSE, MISSING, NO_GRADIENT, RANDOM, SKIP
from torch.testing._internal.common_methods_invocations import op_db
from torch.utils._pytree import tree_leaves, tree_map

DTYPES = (
    torch.float32,
    torch.bfloat16,
    torch.int64,
    torch.uint8,
    torch.bool,
    torch.complex64,
)
OPERATORS = {
    op.name + (f".{op.variant_test_name}" if op.variant_test_name else ""): op
    for op in op_db
}
ALL = os.environ.get("KNN_ALL_SAMPLES", "0") != "0"


def _some(samples, count):
    samples = list(samples)
    step = 1 if ALL else max(1, len(samples) // count)
    return samples[::step]


def _to_tt(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("tt").requires_grad_(x.requires_grad)
    if isinstance(x, torch.device) or (isinstance(x, str) and x == "cpu"):
        return "tt"
    return x


def _tensors(x):
    return [t for t in tree_leaves(x) if isinstance(t, torch.Tensor)]


def _call(op, sample):
    torch.manual_seed(0)
    return op(sample[0], *sample[1], **sample[2])


def _is_image(name, dtype):
    return dtype == torch.uint8 and ("interpolate" in name or "upsample" in name)


def _expected(name, op, sample, dtype):
    """The CPU's result. bfloat16 is computed in float32 and rounded once, as tt does;
    images of bytes are, too: torch's own way for them is off by up to 20."""
    result = _call(op, sample)
    image = _is_image(name, dtype)
    if not image and (dtype != torch.bfloat16 or name in BY_VALUE):
        return result

    def wide(x):
        same = isinstance(x, torch.Tensor) and x.dtype == dtype
        return x.float() if same else x

    precise = _call(op, tree_map(wide, sample))
    if len(_tensors(precise)) != len(_tensors(result)):
        return result
    return [
        (p.round().clamp(0, 255) if image else p).to(r.dtype)
        for p, r in zip(_tensors(precise), _tensors(result), strict=True)
    ]


def _usable(name, sample):
    """False for samples with random dropout, or with numbers tt does not hold."""
    if name == "nn.functional.multi_head_attention_forward" and sample[1][9] > 0:
        return False
    if sample[2].get("dropout_p") or sample[2].get("sorted") is False:
        return False
    for t in _tensors(sample):
        if t.is_floating_point() and ((t != 0) & (t.abs() < 1.2e-38)).any():
            return False
    return True


def _compare(name, got, expected, dtype):
    got = [t.detach().cpu() for t in _tensors(got)]
    expected = _tensors(expected)
    if name in BY_VALUE:
        got, expected = got[:1], expected[:1]
    usual = (2e-2, 2e-2) if dtype == torch.bfloat16 else (2e-4, 2e-5)
    usual = (0, 1) if _is_image(name, dtype) else usual
    rtol, atol = LOOSE.get((name, dtype), usual)
    torch.testing.assert_close(
        got, expected, rtol=rtol, atol=atol, equal_nan=True, check_layout=False
    )


def _gradients(op, sample, weights):
    leaves = [t for t in _tensors(sample) if t.requires_grad]
    out = [t for t in _tensors(_call(op, sample)) if t.requires_grad]
    if weights is None:
        weights = [torch.randn(t.shape, dtype=t.dtype) for t in out]
    device = [w.to(t.device) for w, t in zip(weights, out, strict=True)]
    grads = torch.autograd.grad(out, leaves, device, allow_unused=True)
    zeros = [
        torch.zeros_like(t) if g is None else g
        for g, t in zip(grads, leaves, strict=True)
    ]
    return [g.cpu() for g in zeros], weights


def _fresh(x):
    if isinstance(x, torch.Tensor):
        return x.detach().clone().requires_grad_(x.requires_grad)
    return x


@pytest.mark.parametrize("name", [n for n in OPERATORS if n not in RANDOM | SKIP])
def test_operator(name):
    op = OPERATORS[name]
    missing = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dtype in DTYPES:
            if dtype not in op.supported_dtypes("cpu") or (name, dtype) in SKIP:
                continue
            grad = dtype == torch.float32 and op.supports_autograd
            count = 12 if dtype == torch.float32 else 4
            for s in _some(op.sample_inputs("cpu", dtype, requires_grad=grad), count):
                sample = (s.input, s.args, s.kwargs)
                if not _usable(name, sample):
                    continue
                try:
                    expected = _expected(name, op, tree_map(_fresh, sample), dtype)
                except Exception:  # the CPU does not take this sample
                    continue
                try:
                    got = _call(op, tree_map(_to_tt, sample))
                except NotImplementedError:
                    missing.add(dtype)
                    continue
                except RuntimeError as error:
                    if "does not fit: tt holds int64" in str(error):
                        continue
                    raise
                try:
                    _compare(name, got, expected, dtype)
                except AssertionError:
                    if dtype != torch.bfloat16:
                        raise
                    # Made of several operators: rounded after each, as torch does.
                    own = _call(op, tree_map(_fresh, sample))
                    _compare(name, got, own, dtype)
                if not grad or name in NO_GRADIENT:
                    continue
                try:
                    e, w = _gradients(op, tree_map(_fresh, sample), None)
                except RuntimeError:  # nothing in this sample has a gradient
                    continue
                g, _ = _gradients(op, tree_map(_to_tt, sample), w)
                rtol, atol = LOOSE.get((name, dtype), (1e-3, 1e-4))
                torch.testing.assert_close(
                    g, e, rtol=rtol, atol=atol, equal_nan=True, check_layout=False
                )
    missing.discard(torch.complex64)
    assert bool(missing) == (name in MISSING), f"{name}: no kernel for {missing}"


@pytest.mark.parametrize("dim, descending", [(0, False), (1, True)])
def test_order_is_of_the_values(dim, descending):
    x = torch.randint(0, 9, (40, 30)).float()
    values, order = x.to("tt").sort(dim, descending)
    assert torch.equal(x.gather(dim, order.cpu()), values.cpu())
    assert torch.equal(values.cpu(), x.sort(dim, descending).values)
    values, order = x.to("tt").topk(5, dim, largest=descending)
    assert torch.equal(x.gather(dim, order.cpu()), values.cpu())
    order = x.to("tt").argsort(dim=dim, descending=descending, stable=True)
    expected = x.argsort(dim=dim, descending=descending, stable=True)
    assert torch.equal(order.cpu(), expected)


def test_gradients_of_nothing():
    """Of a selection that picks nothing, and of distances that count, it is 0."""
    x = torch.randn(3, 2, device="tt", requires_grad=True)
    x.masked_select(torch.zeros(3, 2, dtype=torch.bool, device="tt")).sum().backward()
    assert x.grad.cpu().eq(0).all()
    for y in (torch.cdist(x, x + 1, p=0.0), torch.pdist(x, p=0.0)):
        x.grad = None
        y.sum().backward()
        assert x.grad.cpu().eq(0).all()
