"""Is a call's error rounding, or a fault? The call is made again on the CPU, exactly
(in float64, or float32 where every input is a bf16), and twice more with every input
moved by a step of its own type. How far the exact result moves then is what rounding
can explain, element by element: a sum that cancels moves much, a product little. No
operation has a tolerance of its own."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten, tree_map

from komorebi_nn import _C

#: What rounding to a type moves a number by, over the number: the root mean square,
#: which is about half of the most, 2^-8 for a bf16. The device holds a float16 as a
#: bfloat16 and a float64 as a float32.
STEP = dict.fromkeys((torch.bfloat16, torch.float16), 2.0**-9)
STEP |= dict.fromkeys((torch.float32, torch.float64), 2.0**-25)
#: How many times what rounding explains an error may be: over all elements (root mean
#: square), and at the worst one. Right calls of a real model's step stay
#: below 1.3 and 12.
WHOLE, WORST = 5.0, 30.0
#: So many times more where no input is shorter than fp32: a bf16's call computes far
#: finer than its inputs are, an fp32's rounds at each of its steps as they were.
FINE = 4.0
MOVES = 2  # runs with moved inputs


class NotJudged(RuntimeError):
    """The CPU could not make the call."""


def is_real(x):
    """Whether it is a tensor of numbers that are rounded."""
    return isinstance(x, torch.Tensor) and (x.is_floating_point() or x.is_complex())


# ---- what the card's operators are on the CPU ----


def _attention(
    q, k, v, bias=None, dropout_p=0.0, is_causal=False, debug=False, *, scale=None
):
    grouped = q.dim() > 3 and q.size(-3) != k.size(-3)
    how = {"attn_mask": bias, "is_causal": is_causal, "scale": scale}
    return F.scaled_dot_product_attention(q, k, v, **how, enable_gqa=grouped)


def _attention_backward(
    d,
    q,
    k,
    v,
    bias,
    mask,
    y,
    lse,
    at_q,
    at_k,
    most_q,
    most_k,
    dropout_p,
    is_causal,
    *_,
    scale=None,
):
    """The gradients that `mask` asks for, by autograd."""
    given = [q, k, v, bias]
    learn = [i for i, asked in enumerate(mask) if asked and given[i] is not None]
    for i in learn:
        given[i] = given[i].detach().requires_grad_()
    with torch.enable_grad():
        y = _attention(*given, is_causal=is_causal, scale=scale)
    grads = torch.autograd.grad(y, [given[i] for i in learn], d)
    out = [None] * 4
    for i, one in zip(learn, grads, strict=True):
        out[i] = one
    return out


def _linear_backward(x, d, w, mask):
    x, d = x.reshape(-1, x.size(-1)), d
    rows = d.reshape(-1, d.size(-1))
    return (
        d @ w if mask[0] else None,
        rows.mT @ x if mask[1] else None,
        rows.sum(0) if mask[2] else None,
    )


def _rms_norm_backward(d, x, shape, rstd, w, mask):
    """By the written derivative, from the 1 / rms that the forward kept."""
    over = list(range(-len(shape), 0))
    z = x * rstd
    g = d if w is None else d * w
    dx = rstd * (g - z * (g * z).mean(over, keepdim=True)) if mask[0] else None
    asked = mask[1] and w is not None
    return dx, (d * z).reshape(-1, *shape).sum(0) if asked else None


FORMULAS = {
    "neg": torch.neg,
    "recip": torch.reciprocal,
    "silu": F.silu,
    "silu_short": F.silu,
    **{f"{n}_short": getattr(torch, n) for n in ("tanh", "sigmoid", "exp")},
    "relu": F.relu,
    "max": torch.maximum,
    "min": torch.minimum,
    **{n: getattr(torch, n) for n in ("abs", "exp", "exp2", "sigmoid", "tanh", "erf")},
    **{n: getattr(torch, n) for n in ("log", "sqrt", "rsqrt", "square", "add", "sub")},
    **{n: getattr(torch, n) for n in ("mul", "div", "gt", "lt", "ge", "le", "eq")},
    **{n: getattr(torch, n) for n in ("ne", "where")},
}


def _row(name):
    """A row's value as a formula reads it, of a row `columns` long."""
    of = {"sum": torch.sum, "mean": torch.mean, "max": torch.amax, "min": torch.amin}

    def made(x, columns):
        whole = x.expand(*x.shape[:-1], columns) if x.dim() else x.expand(columns)
        return of[name](whole, -1, keepdim=True)

    return made


ROWS = {f"row_{name}": _row(name) for name in ("sum", "mean", "max", "min")}


def _formula(tensors, numbers, which):
    """A user's formula, step by step as it was traced (formula.py)."""
    lines, results = _C.formula_steps(which)
    shape = torch.broadcast_shapes(*(t.shape for t in tensors))
    dtype = next(t.dtype for t in tensors if t.is_floating_point())
    values = []
    for name, operands, number in lines:
        if name == "tensor":
            value = tensors[operands[0]].to(dtype)
        elif name in ("given", "number"):
            value = numbers[operands[0]] if name == "given" else number
            value = torch.tensor(value, dtype=dtype)
        elif name in ROWS:
            value = ROWS[name](values[operands[0]], shape[-1])
        else:
            value = FORMULAS[name](*(values[i] for i in operands))
        values.append(value)
    return [values[i].expand(shape) for i in results]


def _formula_gradients(tensors, numbers, which, results, wanted, places):
    made = _formula(tensors, numbers, which)
    return [made[i] for i in places]


FORMS = {
    "aten::_scaled_dot_product_fused_attention_overrideable": _attention,
    "aten::_scaled_dot_product_fused_attention_overrideable_backward": (
        _attention_backward
    ),
    "aten::linear_backward": _linear_backward,
    "aten::_fused_rms_norm_backward": _rms_norm_backward,
    **{
        f"komorebi_nn::{name}{form}": made
        for name in ("formula", "formula_rows")
        for form, made in (
            ("", lambda *given: _formula(*given)[0]),
            (".several", _formula),
            ("_gradients", _formula_gradients),
        )
    },
}


# ---- a call on the CPU ----


def written(func, args, kwargs):
    """The tensors among a call's arguments that it writes, in their order."""
    found = []
    for i, a in enumerate(func._schema.arguments):
        if a.alias_info is not None and a.alias_info.is_write:
            given = kwargs.get(a.name) if a.kwarg_only or i >= len(args) else args[i]
            found += [t for t in tree_flatten(given)[0] if isinstance(t, torch.Tensor)]
    return found


def results_of(func, out, args, kwargs):
    """What a call gave: what it returned, and what it wrote and did not return."""
    found = [t if isinstance(t, torch.Tensor) else None for t in tree_flatten(out)[0]]
    known = {id(t) for t in found}
    return found + [t for t in written(func, args, kwargs) if id(t) not in known]


#: Where the CPU computes, all of it: autograd is off in the thread that runs an
#: operator, and a second thread with torch's own workers would wait for the first's.
_POOL = ThreadPoolExecutor(1, thread_name_prefix="komorebi_nn-judge")
#: Normal numbers, taken from any place on: new ones for every input cost as much as
#: the call.
_DICE = torch.randn((1 << 20) + 7, generator=torch.Generator().manual_seed(0))


def _dice(shape, dice):
    count = math.prod(shape)
    start = int(torch.randint(len(_DICE), (), generator=dice))
    times = (start + count) // len(_DICE) + 1
    return _DICE.repeat(times)[start : start + count].view(shape)


def _run(func, args, kwargs, dtype, dice=None, up=False):
    """The results of a call on the CPU with every real number in `dtype`; `dice`: a
    generator, and each input times 1 + a step of its type times a normal number;
    `up`: each a step larger."""

    def wide(x):
        if isinstance(x, torch.dtype) and x.is_floating_point:
            return dtype
        if isinstance(x, torch.device):
            return torch.device("cpu")
        if not is_real(x):
            return x.clone() if isinstance(x, torch.Tensor) else x
        y = x.to(dtype.to_complex() if x.is_complex() else dtype, copy=True)
        if dice is not None and x.dim() and x.dtype in STEP:
            y *= 1 + _dice(x.shape, dice) * STEP[x.dtype]
        if up and x.dim() and x.dtype in STEP:
            y += y.abs() * STEP[x.dtype]
        return y

    with torch.no_grad():
        a, k = tree_map(wide, args), tree_map(wide, kwargs)
        out = FORMS.get(func.name(), func)(*a, **k)
        return [
            t.detach() if isinstance(t, torch.Tensor) else None
            for t in results_of(func, out, a, k)
        ]


# ---- a part of a call ----
# A sample of a result's rows is computed exactly from a part of the inputs, at a
# fraction of the work. A step is odd and below 32, so that every tile is looked at.

#: Multiplications of a part: a few milliseconds of a CPU.
WORK = 1 << 28
WIDE = 1 << 20  # numbers of a factor, each moved twice


def _step(count, times):
    """The step through `count` of something that does 1 / times of the work."""
    step = max(1, min(math.ceil(times), 31, count // 32))
    while math.gcd(step, 2 * count) > 1 and step > 1:
        step = step + 1 if step < 31 else 1
    return step


def _rows(x):
    return x.reshape(-1, x.size(-1))


def _linear_part(args, got):
    x, w = args[0], args[1]
    if w.dim() != 2:
        return None
    x, y = _rows(x), _rows(got[0])
    o = _step(len(w), w.numel() / WIDE)
    k = _step(len(x), x.numel() * w.size(0) / o / WORK)
    b = args[2][::o] if len(args) > 2 and args[2] is not None else None
    return [((x[::k], w[::o], b), [y[::k, ::o]])]


def _product_part(args, got):
    a, b = args[:2]
    if a.dim() < 2 or b.dim() < 2 or a.shape[:-2] != b.shape[:-2]:
        return None
    o = _step(b.size(-1), b.numel() / WIDE)
    k = _step(a.size(-2), a.numel() * b.size(-1) / o / WORK)
    return [((a[..., ::k, :], b[..., ::o]), [got[0][..., ::k, ::o]])]


def _linear_backward_part(args, got):
    x, d, w, mask = args
    x, d = _rows(x), _rows(d)
    k, o = (_step(n, d.numel() * x.size(1) / WORK) for n in d.shape)
    parts = []
    if mask[0]:
        given = (x[:0], d[::k], w, [True, False, False])
        parts.append((given, [_rows(got[0])[::k], None, None]))
    if mask[1]:
        parts.append(
            ((x, d[:, ::o], w, [False, True, False]), [None, got[1][::o], None])
        )
    if mask[2]:
        parts.append(((x[:0], d, w, [False, False, True]), [None, None, got[2]]))
    return parts


def _plain(transposed, groups):
    return not transposed and groups == 1


def _convolution_part(args, got):
    x, w, b, stride, padding, dilation, transposed, more, groups = args[:9]
    if not _plain(transposed, groups):
        return None
    y = got[0]
    k = _step(len(w), y.numel() * w[0].numel() / WORK)
    b = b if b is None else b[::k]
    channels = y[:, ::k] if y.dim() == w.dim() else y[::k]
    return [((x, w[::k], b, *args[3:]), [channels])]


def _convolution_backward_part(args, got):
    d, x, w, sizes, stride, padding, dilation, transposed, more, groups, mask = args
    if not _plain(transposed, groups) or x.dim() != w.dim():
        return None
    work = d.numel() * w[0].numel() / WORK
    i, o = _step(w.size(1), work), _step(w.size(0), work)
    how = (stride, padding, dilation, transposed, more, groups)
    parts = []
    if mask[0]:
        given = (d, x[:, ::i], w[:, ::i], sizes, *how, [True, False, False])
        parts.append((given, [got[0][:, ::i], None, None]))
    if mask[1]:
        given = (d[:, ::o], x, w[::o], None, *how, [False, True, False])
        parts.append((given, [None, got[1][::o], None]))
    if mask[2]:
        total = d.transpose(0, 1).flatten(1)
        parts.append(((total, [1]), [got[2]], torch.ops.aten.sum.dim_IntList))
    return parts


def _attention_part(args, got):
    q, k, v, bias, dropout, causal = (*args, None, 0.0, False)[:6]
    if len(args) == 4:
        dropout, causal = 0.0, False
    if len(args) == 5:
        causal = False
    n = q.size(-2)
    s = _step(n, q.numel() * k.size(-2) / WORK)
    if causal:
        bias = torch.ones(n, k.size(-2), dtype=torch.bool).tril()
    if bias is not None and bias.size(-2) == n:
        bias = bias[..., ::s, :]
    given = (q[..., ::s, :], k, v, bias, dropout, False)
    return [(given, [got[0][..., ::s, :]])]


def _attention_backward_part(args, got):
    d, q, k, v, bias, mask = args[:6]
    if q.dim() != 4 or q.shape[:2] != k.shape[:2] or bias is not None or mask[3]:
        return None
    work = 3 * q.numel() * k.size(-2) / WORK
    heads = q.size(0) * q.size(1)
    s = max(1, min(math.ceil(work), 31, heads // 4))
    while math.gcd(s, heads) > 1:
        s += 1

    def some(x):
        return x.flatten(0, 1)[::s].unsqueeze(0)

    given = (some(d), some(q), some(k), some(v), None, mask, *args[6:])
    return [(given, [g if g is None else some(g) for g in got[:3]])]


PARTS = {
    "aten::linear": _linear_part,
    "aten::linear_backward": _linear_backward_part,
    "aten::mm": _product_part,
    "aten::bmm": _product_part,
    "aten::matmul": _product_part,
    "aten::convolution": _convolution_part,
    "aten::convolution_backward": _convolution_backward_part,
    "aten::_scaled_dot_product_fused_attention_overrideable": _attention_part,
    "aten::_scaled_dot_product_fused_attention_overrideable_backward": (
        _attention_backward_part
    ),
}


def _pointwise_part(args, got, elements):
    """A function of each element by itself, of tensors of one shape and of numbers."""
    y = got[0]
    if len(got) != 1 or y is None or y.numel() <= elements:
        return None
    given = [a for a in args if isinstance(a, torch.Tensor) and a.dim()]
    if not given or any(a.shape != y.shape for a in given):
        return None
    k = _coprime(math.ceil(y.numel() / elements), y.numel())
    few = [a.reshape(-1)[::k] if any(a is g for g in given) else a for a in args]
    return [(few, [y.reshape(-1)[::k]])]


#: Operators on lists of tensors that make every element by itself: a tensor's own, its
#: gradient's and its state's of one place.
LISTS = {
    "aten::_fused_adamw_",
    "aten::_fused_adam_",
    "aten::_fused_sgd_",
    *(
        f"aten::_foreach_{n}_"
        for n in ("add", "mul", "div", "lerp", "addcmul", "addcdiv")
    ),
}


def _list_part(args, got, elements):
    """Of each large tensor the same places in every list."""
    many = sum(isinstance(t, torch.Tensor) for t in tree_flatten(args)[0])
    most = max(1 << 12, 8 * elements // max(many, 1))

    def some(x):
        if not isinstance(x, torch.Tensor) or x.numel() <= most:
            return x
        return x.reshape(-1)[:: _coprime(math.ceil(x.numel() / most), x.numel())]

    return [(tree_map(some, args), [some(y) for y in got])]


def _coprime(step, count):
    while math.gcd(step, count) > 1:  # else a sample would miss whole columns
        step += 1
    return step


def _parts(func, args, kwargs, got, elements):
    """[(args, results, operator)], what a sample of the call is made of."""
    whole = [(args, got, func)]
    if elements is None:
        return whole
    parts = None
    if func.name() in PARTS:
        parts = PARTS[func.name()](args, got)
    elif func.name().partition(".")[0] in LISTS:
        parts = _list_part(args, got, elements)
    elif torch.Tag.pointwise in func.tags and not tree_flatten(kwargs)[0]:
        parts = _pointwise_part(args, got, elements)
    return [(*p, func)[:3] for p in parts] if parts else whole


# ---- the verdict ----


@dataclass
class Verdict:
    """How far a result is off: `whole` and `worst`, times what rounding explains;
    `relative`, the error over the result, root mean squares; `why` where numbers do
    not say it."""

    whole: float = 0.0
    worst: float = 0.0
    relative: float = 0.0
    why: str = ""
    elements: int = 0  # compared
    of: int = 0
    slack: float = 1.0
    short: bool = False  # an fp32 whose every number is a bf16

    @property
    def far(self):
        """1 at the edge of what rounding explains."""
        if self.why:
            return math.inf
        return max(self.whole / WHOLE, self.worst / WORST) / self.slack

    @property
    def right(self):
        """Whether rounding explains it."""
        return self.far <= 1


def _rms(x):
    return float(x.square().mean().sqrt()) if x.numel() else 0.0


def _equal(got, exact):
    """Whether it is the exact result rounded, to the bit: a copy, a view."""
    if got is None or exact is None:
        return True
    return got.shape == exact.shape and torch.equal(got, exact.to(got.dtype))


def _flat(x, every):
    x = torch.view_as_real(x.resolve_conj()) if x.is_complex() else x
    return x.detach().reshape(-1)[::every].cpu()


def compared(got, exact, moved, elements=None):
    """The verdict on one result of the card, `exact` and `moved` those of the CPU."""
    of = got.numel() * (2 if got.is_complex() else 1)
    every = 1 if elements is None else _coprime(math.ceil(of / elements), of)
    if got.shape != exact.shape:
        return Verdict(why=f"shape {list(got.shape)}, not {list(exact.shape)}")
    got, exact = _flat(got, every), _flat(exact, every)
    moved = [_flat(m, every) for m in moved]
    count = got.numel()
    if not got.is_floating_point():
        settled = torch.ones_like(got, dtype=torch.bool)
        for m in moved:
            settled &= m == exact
        wrong = int((settled & (got != exact)).sum())
        why = f"{wrong} of {count} whole numbers differ" if wrong else ""
        return Verdict(why=why, elements=count, of=of)
    step, least = STEP.get(got.dtype, 2.0**-53), torch.finfo(got.dtype).tiny
    rounded = exact.to(got.dtype)  # a type's largest number may be passed
    same = (got == rounded) | (got.isnan() & rounded.isnan())
    odd = ~same & (~got.isfinite() | ~rounded.isfinite())
    for m in moved:  # at the edge of the range either is right
        odd &= m.to(got.dtype).isfinite() == rounded.isfinite()
    if odd.any():
        at = int(odd.nonzero()[0])
        return Verdict(
            why=f"{int(odd.sum())} of {count} elements are not finite as the CPU's "
            f"are: {float(got[at])} for {float(exact[at]):.4g}",
            elements=count,
            of=of,
        )
    some = got.isfinite() & rounded.isfinite()
    got, exact = got[some].double(), exact[some].double()
    if not got.numel():
        return Verdict(elements=count, of=of)
    error = (got - exact).abs()
    if not moved:
        return Verdict(elements=count, of=of)
    spread = torch.stack([m[some].double() - exact for m in moved])
    alike = spread[MOVES:].abs()
    spread = spread[:MOVES].square().mean(0).sqrt()
    spread = torch.cat([spread[None], alike]).amax(0)
    size = _rms(exact)
    short = step == STEP[torch.float32] and bool((got == got.bfloat16()).all())
    floor = _rms(spread) + size * step + least
    here = spread + exact.abs() * step + floor
    return Verdict(
        whole=_rms(error) / floor,
        worst=float((error / here).max()),
        relative=_rms(error) / max(size, least),
        short=short,
        elements=count,
        of=of,
    )


def _judged(func, args, kwargs, got, elements, seed):
    real = {t.dtype for t in tree_flatten((args, kwargs))[0] if is_real(t)}
    short = real & {torch.bfloat16, torch.float16}
    # a bf16's step is 2^15 times what float32 leaves out
    kind = torch.float32 if real and real == short else torch.float64
    nudged = torch.float32 if short else torch.float64
    dice = torch.Generator().manual_seed(seed)
    got = [t if t is None else t.detach().cpu() for t in got]
    of = [t if t is None else t.numel() for t in got]
    verdicts = [None] * len(got)
    for given, results, one in _parts(func, args, kwargs, got, elements):
        named = kwargs if one is func else {}
        exact = _run(one, given, named, kind)
        moved = []
        if not all(map(_equal, results, exact)):
            moved = [_run(one, given, named, nudged, dice) for _ in range(MOVES)]
            # In fp32 a long sum rounds at each of its steps, by as much as its terms
            # moved alike would move it, where independent moves cancel.
            moved += [] if short else [_run(one, given, named, nudged, up=True)]
        for i, y in enumerate(results):
            if y is None or i >= len(exact) or exact[i] is None or not y.numel():
                continue
            at = i if one is func else next(j for j, g in enumerate(got) if g is y)
            verdict = compared(y, exact[i], [m[i] for m in moved], elements)
            verdict.slack, verdict.of = 1.0 if short else FINE, of[at]
            verdicts[at] = verdict
    return verdicts, exact


def judged(func, args, kwargs, got, elements=1 << 18, seed=0):
    """The verdicts on a call's results `got` (None: not one), and the exact results:
    `args` and `kwargs` as they were before the call, on the CPU. `elements`: of a
    larger result a sample of so many, and rows of a costly one; None: all of it, only
    then the exact results are whole."""
    made = _POOL.submit(_judged, func, args, kwargs, got, elements, seed)
    failed = made.exception()  # an interruption of this thread is not one, and passes
    if failed is not None:
        raise NotJudged(f"{type(failed).__name__} on the CPU: {failed}") from failed
    return made.result()
