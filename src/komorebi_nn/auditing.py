"""Which call is it? Every call of a script or a model is held against the CPU's in
float64 with the same inputs, or watched for the first number that is not finite.

    with komorebi_nn.audit() as a:
        loss = model(x).square().mean()
        loss.backward()
    print(a)
"""

import collections
import math
import os
import sys
import time
from dataclasses import dataclass, field

import torch
from torch.nn.modules import module as modules
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

from komorebi_nn import _C, judging
from komorebi_nn.plain import current_numerics, numerics

#: Audits that are on: a user's formula is then an operator, which they see.
ACTIVE = []

#: Operators whose results hold nothing yet, or that only change what a tensor is.
UNWRITTEN = ("empty", "resize", "set_", "record_stream", "_copy_from")
SKIPPED_FILES = tuple(
    os.path.dirname(os.path.abspath(f)) + os.sep for f in (torch.__file__, __file__)
)


class NotFinite(ArithmeticError):
    """The first call that made a NaN or an inf out of finite numbers."""


@dataclass
class Call:
    """A call that was looked at. `verdict`: "rounding", or "fidelity" (right at HiFi4),
    "changes" (right when it is made again), "fault"; "not checked" with a `note`."""

    number: int
    operator: str
    line: str
    module: str
    backward: bool
    inputs: list
    verdict: str = "rounding"
    note: str = ""
    results: list = field(default_factory=list)  # a judging.Verdict each
    full: float = None  # its error at HiFi4, where it was made there

    @property
    def worst(self):
        """The result that is furthest from what rounding explains."""
        return max(self.results, key=lambda v: v.far, default=judging.Verdict())

    @property
    def place(self):
        """Its module and its script's line, of a backward's call the forward's."""
        of = "backward of " if self.backward else ""
        return of + (", ".join(p for p in (self.module, self.line) if p) or "?")


def _on_tt(x):
    return isinstance(x, torch.Tensor) and x.device.type == "tt"


def _tensors(values):
    return [t for t in tree_flatten(values)[0] if isinstance(t, torch.Tensor)]


def _script():
    """The line outside torch and this package that the call comes from."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if not name.startswith((*SKIPPED_FILES, "<")):
            return f"{os.path.basename(name)}:{frame.f_lineno}"
        frame = frame.f_back
    return ""


def _shown(x):
    return f"{str(x.dtype)[6:]} {'x'.join(map(str, x.shape)) or 'one'}"


def _type(inputs):
    """The type of the first of a call's inputs, as _shown() wrote it."""
    return inputs[0].split()[0] if inputs else ""


def _range(x):
    """A tensor's numbers in words, for a message."""
    if not judging.is_real(x) or x.is_complex() or not x.numel():
        return _shown(x)
    some = x.detach().cpu().double()
    some = some[some.isfinite()]
    odd = x.numel() - some.numel()
    ends = (
        f"from {some.min():.4g} to {some.max():.4g}" if some.numel() else "none finite"
    )
    return f"{_shown(x)}, {ends}" + (f", {odd} not finite" if odd else "")


class audit(TorchDispatchMode):
    """Looks at every call that a card makes inside it, backward's too.

    audit(): each call is made on the CPU as well, exactly and with the same inputs, and
    its error is held against what rounding explains. audit("nan"): only that no call
    makes a NaN, or an inf out of finite numbers; the first that does raises NotFinite,
    or with `stop=False` all are listed.

    `where`: only the calls of a module ("blocks.3"; the model's own calls bear its
    class's name), of a line ("model.py:120") or of
    an operator ("linear"), or a list of such. `feed`: what the next call reads, the
    "card"'s result or the "cpu"'s, rounded to its type. `elements`: of a larger result
    a sample of so many is compared, and of a costly one a sample of its rows; None
    compares all, as "cpu" does."""

    def __init__(
        self, look="calls", *, where=None, feed="card", stop=True, elements=1 << 18
    ):
        super().__init__()
        if look not in ("calls", "nan"):
            raise ValueError(f'audit looks at "calls" or for "nan", not {look!r}')
        if feed not in ("card", "cpu"):
            raise ValueError(f'the next call is fed by "card" or "cpu", not {feed!r}')
        self.look, self.feed, self.stop = look, feed, stop
        self.where = [where] if isinstance(where, str) else list(where or [])
        self.elements = elements if feed == "card" else None
        self.calls = []  # those looked at, a Call each
        self.passed = 0  # calls outside `where`
        self.unseen = 0  # calls that torch's dispatcher did not bring here
        self.seconds = 0.0
        self._nodes = {}  # by a gradient's number: the forward's line and module
        self._names, self._within = {}, []
        self._undo = []

    # ---- on and off ----

    def __enter__(self):
        self._before, self._began = _C.counters()["calls"], time.perf_counter()
        self._undo = [
            modules.register_module_forward_pre_hook(self._into).remove,
            modules.register_module_forward_hook(self._out, always_call=True).remove,
        ]
        stance = torch.compiler.set_stance("force_eager")  # each call by itself
        stance.__enter__()
        self._undo.append(lambda: stance.__exit__(None, None, None))
        ACTIVE.append(self)
        return super().__enter__()

    def __exit__(self, *error):
        super().__exit__(*error)
        ACTIVE.remove(self)
        for undo in reversed(self._undo):
            undo()
        self._between()
        self.seconds += time.perf_counter() - self._began
        self._within.clear()

    def _into(self, module, given):
        if not self._within:
            self._names = {id(m): name for name, m in module.named_modules()}
        name = self._names.get(id(module))
        name = (name or "").replace("_orig_mod.", "").replace("_orig_mod", "")
        self._within.append(name or type(module).__name__)

    def _out(self, module, given, result):
        if self._within:
            self._within.pop()

    def _between(self):
        """Counts what the device ran since the last call that came here."""
        now = _C.counters()["calls"]
        self.unseen += now - self._before
        self._before = now

    # ---- a call ----

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self._between()
        try:
            return self._called(func, args, kwargs)
        finally:
            self._before = _C.counters()["calls"]

    def _place(self):
        """(line, module, whether it is a backward's call)."""
        node = torch._C._current_autograd_node()
        if node is not None:
            return *self._nodes.get(node._sequence_nr(), ("", "")), True
        place = _script(), self._within[-1] if self._within else ""
        if torch.is_grad_enabled():  # the call's own gradient was just numbered
            self._nodes.setdefault(torch.autograd._get_sequence_nr() - 1, place)
        return *place, False

    def _asked(self, operator, line, module):
        inside = f".{module}."
        return not self.where or any(
            f".{w}." in inside or w in (operator.partition(".")[0], line, operator)
            for w in self.where
        )

    def _called(self, func, args, kwargs):
        given = _tensors((args, kwargs))
        operator = func.name().partition("::")[2]
        line, module, backward = self._place()
        if func.is_view or operator.startswith(UNWRITTEN) or "empty" in operator:
            return func(*args, **kwargs)
        if not any(map(_on_tt, given)) and "device" not in kwargs:
            return func(*args, **kwargs)
        if not self._asked(operator, line, module):
            self.passed += 1
            return func(*args, **kwargs)
        shown = [_shown(t) for t in given]
        call = Call(len(self.calls), operator, line, module, backward, shown)
        look = self._watched if self.look == "nan" else self._checked
        return look(call, func, args, kwargs)

    # ---- not finite ----

    def _watched(self, call, func, args, kwargs):
        def finite(x):
            return bool(torch.isfinite(x).all())

        given = _tensors((args, kwargs))
        real = [t for t in given if judging.is_real(t) and t.numel()]
        over = {
            id(a)
            for spec in func._schema.arguments
            if spec.is_out
            for a in _tensors(kwargs.get(spec.name))
        }
        real = [t for t in real if id(t) not in over]
        writes = {id(t) for t in judging.written(func, args, kwargs)}
        was = {id(t): t.clone() for t in real if id(t) in writes}  # to say what it read
        out = func(*args, **kwargs)
        made = [
            t
            for t in judging.results_of(func, out, args, kwargs)
            if _on_tt(t) and judging.is_real(t) and t.numel()
        ]
        self.calls.append(call)
        bad = [t for t in made if not finite(t)]
        if not bad:
            return out
        real = [was.get(id(t), t) for t in real]
        numbers = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, float)]
        nan = any(bool(t.isnan().any()) for t in bad)
        if nan:  # an inf that came in excuses an inf, and no NaN
            told = any(bool(t.isnan().any()) for t in real) or any(
                map(math.isnan, numbers)
            )
        else:
            told = not all(map(finite, real)) or not all(map(math.isfinite, numbers))
        if told:
            return out
        call.verdict = "nan" if nan else "inf"
        call.note = "\n".join(
            [f"  made  {_range(t)}" for t in bad]
            + [f"  from  {_range(t)}" for t in real]
        )
        if self.stop:
            raise NotFinite(
                f"call {call.number}, {call.operator}, at {call.place}, made the first "
                f"{call.verdict}:\n{call.note}\n"
                '  (audit("nan", stop=False) goes on and lists every such call)'
            )
        return out

    # ---- against the CPU ----

    def _checked(self, call, func, args, kwargs):
        there = set()  # those of the CPU's copies whose own are on the card

        def host_of(x):
            if not _on_tt(x):
                return x
            copy = x.detach().cpu()
            there.add(id(copy))
            return copy

        host = tree_map(host_of, (args, kwargs))
        out = func(*args, **kwargs)
        made = judging.results_of(func, out, args, kwargs)
        if not any(_on_tt(t) and t.numel() for t in made):
            return out  # a number for the host, or nothing
        self.calls.append(call)
        random = torch.Tag.nondeterministic_seeded in func.tags
        if random and not self._sure(func, args, kwargs):
            call.verdict, call.note = "not checked", "random numbers"
            return out
        try:
            call.results, exact = self._judged(func, host, made)
        except judging.NotJudged as error:  # told, and the script goes on
            call.verdict = "not checked"
            call.note = str(error).strip().partition("\n")[0][:110]
            return out
        if not all(v.right for v in call.results):
            self._again(call, func, host, there)
        if self.feed == "cpu":
            for t, right in zip(made, exact, strict=False):
                if _on_tt(t) and right is not None and t.shape == right.shape:
                    t.copy_(right.to(t.dtype))
        return out

    @staticmethod
    def _sure(func, args, kwargs):
        """Whether an operator that may draw numbers draws none: attention, here."""
        if "scaled_dot_product" not in func.name():
            return False
        for i, a in enumerate(func._schema.arguments):
            if a.name == "dropout_p":
                return not (args[i] if i < len(args) else kwargs.get(a.name, 0.0))
        return False

    def _judged(self, func, host, made):
        """The verdicts on results of the card, and the exact ones."""
        got = [t.detach() if _on_tt(t) else None for t in made]
        if func.name() in FIRST_ALONE:  # the others are the kernel's own notes
            got[1:] = [None] * (len(got) - 1)
        verdicts, exact = judging.judged(func, *host, got, self.elements)
        return [v for v in verdicts if v is not None], exact

    def _again(self, call, func, host, there):
        """What kind of wrong it is: the call made again alone, then at HiFi4."""

        def repeated():
            args, kwargs = tree_map(lambda x: x.to("tt") if id(x) in there else x, host)
            out = func(*args, **kwargs)
            made = judging.results_of(func, out, args, kwargs)
            verdicts, _ = self._judged(func, host, made)
            return verdicts

        first = max(v.far for v in call.results)
        alone = repeated()
        if all(v.right for v in alone):
            call.verdict = "changes"
            call.note = (
                "right when it is made again by itself: it depends on what runs beside "
                "it, or on how its inputs lie"
            )
            return
        now = current_numerics().fidelity
        if now != "HiFi4":
            with numerics(fidelity="HiFi4"):
                full = repeated()
            call.full = max(v.whole for v in full)
            if all(v.right for v in full):
                call.verdict = "fidelity"
                call.note = f"right at HiFi4, made at {now}"
                return
            if max(v.far for v in full) < first / 2:
                call.note = f"at HiFi4 nearer, {max(v.whole for v in full):.1f} times"
        if any(v.short and not v.right for v in call.results):
            call.note = "a result is fp32 and every number in it a bf16: it was rounded"
        call.verdict = "fault"

    # ---- what it says ----

    def __str__(self):
        return self.table()

    def table(self, rows=20, by="operator", nearest=5):
        """The first call that is wrong; a row for each kind of call, the furthest from
        what rounding explains first; the `nearest` single calls to the bound or beyond
        it; what was not checked, and what this says. `by`: "operator" or "module"."""
        if self.look == "nan":
            return self._nan_table()
        counts = collections.Counter(c.verdict for c in self.calls)
        off = [c for c in self.calls if c.verdict in ("fault", "changes")]
        checked = len(self.calls) - counts["not checked"]
        lines = [
            f"{checked} calls held against the CPU's exact results in "
            f"{self.seconds:.1f} s: "
            f"{counts['rounding']} right to rounding, {counts['fidelity']} right but "
            f"for their fidelity, {len(off)} wrong"
        ]
        if off:
            c, v = off[0], off[0].worst
            lines += [
                "",
                f"The first that is wrong is call {c.number}, {c.operator}, at "
                f"{c.place}",
                f"  given {', '.join(c.inputs)}",
                "  " + (v.why or self._numbers(v)),
            ]
            lines += [f"  {c.note}"] if c.note else []
        lines += ["", *self._rows(rows, by), *self._nearest(nearest)]
        left = collections.Counter(
            (c.operator, c.note) for c in self.calls if c.verdict == "not checked"
        )
        if left or self.passed or self.unseen:
            lines += ["", "Not checked:"]
            lines += [f"  {n:5} {op}: {why}" for (op, why), n in left.most_common()]
        if self.unseen:
            lines.append(
                f"  {self.unseen:5} calls that torch's dispatcher does not see (a "
                "kernel of a class, a dropout, packed attention)"
            )
        if self.passed:
            lines.append(f"  {self.passed:5} calls outside where={self.where}")
        return "\n".join([*lines, "", self._meaning()])

    @staticmethod
    def _numbers(v):
        some = (
            f", {v.elements} of {v.of} elements compared" if v.elements < v.of else ""
        )
        return (
            f"its error is {v.whole:.1f} times what rounding explains, {v.worst:.0f} "
            f"times at the worst element, {v.relative:.1e} of the result{some}"
        )

    def _rows(self, rows, by):
        kinds = collections.defaultdict(list)
        key = {
            "operator": lambda c: f"{c.operator} {_type(c.inputs)}",
            "module": lambda c: c.module or "(no module)",
        }[by]
        for c in self.calls:
            if c.results:
                kinds[key(c)].append(c)
        kinds = sorted(kinds.items(), key=lambda k: -max(c.worst.far for c in k[1]))
        lines = [
            "The error over what rounding explains. Bounds: "
            f"{judging.WHOLE:.0f} over all elements, {judging.WORST:.0f} at the worst "
            f"one; {judging.FINE:.0f} times as much where all inputs are fp32. "
            "0.00: the exact result, rounded",
            f"{'':13}all elements    worst one   relative     at",
            "calls wrong  median  most  median  most      most  HiFi4  " + by,
        ]
        for name, calls in kinds[:rows]:
            found = [c.worst for c in calls if not c.worst.why]
            wrong = sum(c.verdict != "rounding" for c in calls)
            full = [c.full for c in calls if c.full is not None]
            numbers = " " * 36
            if found:
                whole = sorted(v.whole for v in found)
                worst = sorted(v.worst for v in found)
                numbers = (
                    f"{whole[len(whole) // 2]:6.2f} {whole[-1]:5.2f}  "
                    f"{worst[len(worst) // 2]:6.1f} {worst[-1]:5.1f}   "
                    f"{max(v.relative for v in found):7.1e}"
                )
            at = f"{max(full):5.2f}" if full else f"{'-':>5}"
            lines.append(f"{len(calls):5} {wrong or '-':>5}  {numbers}  {at}  {name}")
        if len(kinds) > rows:
            lines.append(f"  and {len(kinds) - rows} kinds nearer to exact")
        some = [v for c in self.calls for v in c.results if v.elements < v.of]
        if some:
            lines.append(
                f"Of {len(some)} results a sample was compared: rows, or elements, in "
                "every tile (elements=None compares all)"
            )
        return lines

    def _nearest(self, count):
        """Single calls, those furthest from exact, one for each shape and operator."""
        worst = {}
        for c in sorted(self.calls, key=lambda c: -c.worst.far if c.results else 1):
            if c.results and c.worst.far > 0:
                worst.setdefault((c.operator, *c.inputs), c)
        lines = ["", "Nearest to the bounds, or beyond them:"] if worst else []
        for c in list(worst.values())[:count]:
            v = c.worst
            part = f", {v.elements} of {v.of} compared" if v.elements < v.of else ""
            told = (
                v.why or f"{v.whole:.2f} and {v.worst:.1f}, relative {v.relative:.1e}"
            )
            lines.append(f"  {c.operator}, {c.verdict}: {told}{part}")
            lines.append(f"    of {', '.join(c.inputs[:4])}, at {c.place}")
        return lines

    def _meaning(self):
        if self.feed == "cpu":
            return (
                "Every result that was checked was replaced by the CPU's, rounded to "
                "its type. What the script gives now, beside what it gives without the "
                "audit, is what the card's errors add up to."
            )
        return (
            "Each call was judged alone, with the inputs that the card gave it. That "
            "none is wrong does not say that the model equals the CPU's or a GPU's: "
            'right errors add up too. audit(feed="cpu") shows what they add up to.'
        )

    def _nan_table(self):
        found = [c for c in self.calls if c.verdict in ("nan", "inf")]
        lines = [
            f"{len(self.calls)} calls watched in {self.seconds:.1f} s: {len(found)} "
            "made a NaN from numbers, or an inf from finite ones"
        ]
        for c in found:
            lines += [
                f"call {c.number}, {c.operator}, at {c.place}: {c.verdict}",
                c.note,
            ]
        if self.unseen:
            lines.append(f"{self.unseen} calls that torch's dispatcher does not see")
        if self.passed:
            lines.append(f"{self.passed} calls outside where={self.where}")
        return "\n".join(lines)


FIRST_ALONE = {"aten::_scaled_dot_product_fused_attention_overrideable"}
