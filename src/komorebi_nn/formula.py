"""A formula of your own as an operation on tensors: a km.tile_function, as it is
written, on tensors of any shape that torch would broadcast.

    @km.tile_function
    def gated(h, g):
        return km.silu(h) * g

    gate = komorebi_nn.kernel(gated)
    y = gate(h, g)

It is one of the device's own maps (docs/internals/kernels.md): nothing is compiled, the
cards share it as they share every map, and KOMOREBI_NN_DEVICE=host runs it too."""

import functools
import inspect
import itertools
import weakref

import torch
from komorebi.dsl.front.front import TileFunction
from komorebi.dsl.tile import trace
from komorebi.dsl.tile.ir import Block, Node

from komorebi_nn import _C, auditing

#: The steps a map has; every other line of a tile function is about whole tiles.
STEPS = {
    *("add", "sub", "mul", "div", "max", "min", "neg", "abs", "exp", "exp2"),
    *("sigmoid", "silu", "tanh", "erf", "log", "sqrt", "rsqrt", "recip", "relu"),
    *("square", "where", "const", "tensor", "given", "turn_halves", "turn_pairs"),
}
#: What a formula reads of the whole row that an element stands in.
ROWS = ("sum", "mean", "max", "min")
INSTEAD = {
    "reduce": "km.row_sum(x), row_mean, row_max and row_min are over its whole row",
    "row": "give the operand with one row: it is broadcast over the others",
    "col": "give the operand with one column: it is broadcast over the others",
    "cast": "the results' types are kernel(..., dtype=)",
    "matmul": "a product is torch's `a @ b`, or a class with a km.thread",
}
#: Kernels by name, for torch.compile: a trace takes a string for a constant, and an int
#: that differs from the last one for a symbol.
_KERNELS, _NUMBERS = weakref.WeakValueDictionary(), itertools.count()
SHORT = ("silu", "tanh", "sigmoid", "exp")  # what has a form for bf16
POSITIVE = ("sigmoid", "exp")  # of these, whose sum is no less exact than they are
KEEPS = (
    "mul",
    "div",
    "neg",
    "abs",
    "turn_halves",
    "turn_pairs",
)  # what keeps a relative error as it is


class Traced:
    """A tile function's steps for one mix of tensors and numbers, and which of them
    are its results."""

    def __init__(self, function, tensors):
        self.name = function.name
        self.lines, self.known = [], {}
        leaves, counts = [], {True: 0, False: 0}
        for is_tensor in tensors:
            attrs = {"at": counts[is_tensor]}
            leaves.append(Block(Node("tensor" if is_tensor else "given", (), attrs)))
            counts[is_tensor] += 1
        with trace.Tracer(None):
            made = function.function(*leaves)
            self.several = isinstance(made, tuple)
            values = [trace._node(one) for one in (made if self.several else (made,))]
        self.results = [self.line(value) for value in values]

    def line(self, node):
        """The number of the step that gives `node`; the same one for equal nodes."""
        kind, attrs = node.kind, node.attrs
        if kind == "row_stat":
            return self.put(f"row_{attrs['op']}", [self.line(node.args[0])])
        if kind == "col" and node.args[0].kind == "row_stat":
            return self.line(node.args[0])  # it is there for every element as it is
        if kind not in STEPS:
            raise TypeError(
                f"{self.name}, {node.line}: `{kind}` is not element by element, and a "
                "kernel of a formula is: "
                + INSTEAD.get(kind, "write a class with a km.handler (kernel()'s text)")
            )
        operands = [self.line(each) for each in node.args]
        number = 0.0
        if kind == "where":
            test = self.put(attrs["compare"], operands[:2])
            operands = [test, *operands[2:]]
        elif kind == "const":
            kind, number = "number", attrs["value"]
        elif kind in ("tensor", "given"):
            operands = [attrs["at"]]
        return self.put(kind, operands, number)

    def put(self, kind, operands, number=0.0):
        """The number of this step, a new one or the one that is there."""
        key = (kind, tuple(operands), number)
        if key not in self.known:
            self.known[key] = len(self.lines)
            self.lines.append((kind, list(operands), number))
        return self.known[key]

    def shortened(self):
        """The steps for bf16 in and out: the functions of SHORT to a bf16's accuracy
        where only factors follow, which keep their relative error."""
        exact = set()
        for at in reversed(range(len(self.lines))):
            kind, operands, _ = self.lines[at]
            sums = kind.startswith("row_") and self.lines[operands[0]][0] in POSITIVE
            if at in exact or not (kind in KEEPS or sums):
                exact |= {each for each in operands if kind not in ("tensor", "given")}
        out = list(self.lines)
        for at, (kind, operands, _) in enumerate(self.lines):
            if kind in SHORT and at not in exact:
                out[at] = (f"{kind}_short", operands, 0.0)
        return out


class Formula:
    """What kernel() returns for a km.tile_function: call it with tensors and numbers as
    the function is called."""

    def __init__(self, function, dtype=None, grad=None):
        if dtype is not None and not dtype.is_floating_point:
            raise TypeError(f"kernel({function.name}): dtype={dtype} is no real type")
        self.function = function
        self.signature = inspect.signature(function.function)
        names = list(self.signature.parameters)
        self._defaults = {
            name: p.default
            for name, p in self.signature.parameters.items()
            if p.default is not p.empty
        }
        self._names, self._key = tuple(names), f"kernel {next(_NUMBERS)}"
        _KERNELS[self._key] = self
        self.grad = Formula(grad) if isinstance(grad, TileFunction) else grad
        inner = self.grad._call if isinstance(self.grad, Formula) else None
        self._takes, self._text = len(names), repr(self)
        self._call = _C.Formula(
            function.name,
            self._text,
            names,
            dtype,
            inner,
            functools.partial(_steps, function),
            functools.partial(_outside, self._text, self.grad),
        )

    def __repr__(self):
        return f"kernel({self.function.name}{self.signature})"

    def __call__(self, *given, **named):
        """The formula on whole tensors; numbers may stand in for tensors."""
        if torch.compiler.is_dynamo_compiling() or auditing.ACTIVE:
            return self._in_graph(given, named)
        if named or len(given) != self._takes:
            bound = self.signature.bind(*given, **named)
            bound.apply_defaults()
            given = bound.args
        return self._call(given)

    def _in_graph(self, given, named):
        """The call as torch.compile traces it: an operator, one map of the graph."""
        values = list(given)
        for name in self._names[len(given) :]:
            values.append(named[name] if name in named else self._defaults[name])
        if len(values) != len(self._names) or len(given) + len(named) > len(values):
            raise TypeError(f"{self!r}: its arguments are {', '.join(self._names)}")
        kinds = tuple(isinstance(v, torch.Tensor) for v in values)
        tensors = [v for v in values if isinstance(v, torch.Tensor)]
        learns = torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
        if learns and self.grad is not None and not isinstance(self.grad, Formula):
            text, call = self._text, functools.partial(_given, self._key, kinds)
            return _Differentiable.apply(text, self.grad, call, *values)
        return _given(self._key, kinds, values)

    def entry(self, kinds):
        """The number that graphs have of this formula for these kinds of inputs."""
        return self._call.entry(kinds)

    def build(self, *inputs):
        """Nothing: a formula is not compiled. A kernel of a class has the same call."""
        return self


@torch.compiler.assume_constant_result
def _entry(key, kinds):
    """The number that graphs have of the kernel `key` for these kinds of inputs,
    whether it gives several results, and whether it reads whole rows."""
    kernel = _KERNELS[key]
    return kernel.entry(kinds), *kernel._call.shape(kinds)


def _given(key, kinds, values):
    """The operator of a graph that is this call."""
    tensors = [v for v in values if isinstance(v, torch.Tensor)]
    numbers = [float(v) for v in values if not isinstance(v, torch.Tensor)]
    which, several, rows = _entry(key, kinds)
    call = torch.ops.komorebi_nn.formula_rows if rows else torch.ops.komorebi_nn.formula
    if several:
        return tuple(call.several(tensors, numbers, which))
    return call.default(tensors, numbers, which)


def _steps(function, kinds):
    """The steps of a tile function, as the native formula takes them: those of any
    call, those of one in bf16 below HiFi4, and its results."""
    steps = Traced(function, kinds)
    full = function.fidelity == "HiFi4"
    short = steps.lines if full else steps.shortened()
    return steps.lines, short, steps.results, steps.several


def _outside(text, grad, call, values):
    """A call that needs a gradient which is no formula: a function in Python."""
    if grad is None:
        raise RuntimeError(
            f"{text} has no gradient: give kernel(..., grad=a tile function, or any "
            "function, of the results' gradients and then the inputs), or call it in "
            "torch.no_grad()"
        )
    return _Differentiable.apply(text, grad, call, *values)


class _Differentiable(torch.autograd.Function):
    """A call whose gradient is a function in Python."""

    @staticmethod
    def forward(ctx, text, grad, call, *values):
        """The formula's results."""
        ctx.text, ctx.grad = text, grad
        ctx.numbers = [None if isinstance(v, torch.Tensor) else v for v in values]
        ctx.save_for_backward(
            *(v if isinstance(v, torch.Tensor) else None for v in values)
        )
        return call(values)

    @staticmethod
    def backward(ctx, *gradients):
        """What the function gives, summed where an input was broadcast."""
        values = [
            number if tensor is None else tensor
            for tensor, number in zip(ctx.saved_tensors, ctx.numbers, strict=True)
        ]
        made = ctx.grad(*gradients, *values)
        made = made if isinstance(made, tuple) else (made,)
        places = [k for k, v in enumerate(values) if isinstance(v, torch.Tensor)]
        if len(made) == len(values):  # one for each input, the numbers too
            made = tuple(made[k] for k in places)
        if len(made) != len(places):
            raise RuntimeError(
                f"{ctx.text}: its grad gives {len(made)} gradients, and it was called "
                f"with {len(values)} inputs, {len(places)} of them tensors: one for "
                "each input, or for each tensor"
            )
        out = [None] * len(values)
        for k, one in zip(places, made, strict=True):
            if one is not None and ctx.needs_input_grad[3 + k]:
                out[k] = one.sum_to_size(values[k].shape).to(values[k].dtype)
        return None, None, None, *out
