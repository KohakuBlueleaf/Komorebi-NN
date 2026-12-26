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

#: What rounding to a type moves a number by at most, over the number.
STEP = {torch.bfloat16: 2.0**-9, torch.float16: 2.0**-12, torch.float32: 2.0**-24}
#: How many times what rounding explains an error may be: over all elements (root mean
#: square), and at the worst one. Right calls of a real model's step stay
#: below 1.3 and 12.
WHOLE, WORST = 5.0, 30.0
#: So many times more where no input is shorter than fp32: a bf16's call computes far
#: finer than its inputs are, an fp32's rounds at each of its steps as they were.
FINE = 4.0
MOVES = 2  # runs with moved inputs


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


FORMULAS = {
    "neg": torch.neg,
    "recip": torch.reciprocal,
    "silu": F.silu,
    "silu_short": F.silu,
    "relu": F.relu,
    "max": torch.maximum,
    "min": torch.minimum,
    **{n: getattr(torch, n) for n in ("abs", "exp", "exp2", "sigmoid", "tanh", "erf")},
    **{n: getattr(torch, n) for n in ("log", "sqrt", "rsqrt", "square", "add", "sub")},
    **{n: getattr(torch, n) for n in ("mul", "div", "gt", "lt", "ge", "le", "eq")},
    **{n: getattr(torch, n) for n in ("ne", "where")},
}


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
    "komorebi_nn::formula": lambda *given: _formula(*given)[0],
    "komorebi_nn::formula.several": _formula,
    "komorebi_nn::formula_gradients": _formula_gradients,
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


def _run(func, args, kwargs, dtype, dice=None):
    """The results of a call on the CPU with every real number in `dtype`; `dice`: a
    generator, and each input times 1 + a step of its type times a normal number."""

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
        return y

    with torch.no_grad():
        a, k = tree_map(wide, args), tree_map(wide, kwargs)
        out = FORMS.get(func.name(), func)(*a, **k)
        return [
            t.detach() if isinstance(t, torch.Tensor) else None
            for t in results_of(func, out, a, k)
        ]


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


def _flat(x, every):
    x = torch.view_as_real(x.resolve_conj()) if x.is_complex() else x
    return x.detach().reshape(-1)[::every].cpu()


def compared(got, exact, moved, elements=1 << 22):
    """The verdict on one result of the card, `exact` and `moved` those of the CPU."""
    of = got.numel() * (2 if got.is_complex() else 1)
    every = max(1, math.ceil(of / elements))
    while math.gcd(every, of) > 1:  # else a sample would miss whole columns
        every += 1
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
    spread = torch.stack([m[some].double() - exact for m in moved])
    spread = spread.square().mean(0).sqrt()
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
    exact = _run(func, args, kwargs, kind)
    dice = torch.Generator().manual_seed(seed)
    nudged = torch.float32 if short else torch.float64
    moved = [_run(func, args, kwargs, nudged, dice) for _ in range(MOVES)]
    verdicts = []
    for i, one in enumerate(got):
        if one is None or i >= len(exact) or exact[i] is None or not one.numel():
            verdicts.append(None)
            continue
        verdict = compared(one, exact[i], [m[i] for m in moved], elements)
        verdict.slack = 1.0 if short else FINE
        verdicts.append(verdict)
    return verdicts, exact


def judged(func, args, kwargs, got, elements=1 << 22, seed=0):
    """The verdicts on a call's results `got` (None: not one), and the exact results:
    `args` and `kwargs` as they were before the call, on the CPU."""
    return _POOL.submit(_judged, func, args, kwargs, got, elements, seed).result()
