"""Random maps for the tests, exact ones: operands of any shape, layout, dtype and view,
broadcast, outputs whole, through a view or in place of an input."""

import ctypes

import numpy as np
from card import Tensor, from_bf16, to_bf16
from move_cases import shape_of

OPS = [
    "input",
    "index",
    "draw_bits",
    "draw_uniform",
    "draw_normal",
    "add",
    "sub",
    "mul",
    "min",
    "max",
    "rem",
    "fmod",
    "neg",
    "abs",
    "sign",
    "eq",
    "ne",
    "lt",
    "le",
    "where",
    "div",
    "pow",
    "atan2",
    "silu_grad_short",
    "gelu_grad_short",
    "gelu_tanh_grad_short",
    "sqrt",
    "rsqrt",
    "recip",
    "exp",
    "exp2",
    "expm1",
    "log",
    "log2",
    "log10",
    "log1p",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "erf",
    "erfc",
    "erfinv",
    "lgamma",
    "digamma",
    "floor",
    "ceil",
    "trunc",
    "round",
    "silu_short",
    "gelu_short",
    "gelu_tanh_short",
    "tanh_short",
    "sigmoid_short",
    "exp_short",
    "idiv",
    "bit_and",
    "bit_or",
    "bit_xor",
    "shl",
    "shr",
    "gcd",
    "to_f",
    "to_i",
    "bits_f",
    "bits_i",
    "turn_pairs",
]
SCALAR = 0x80


class Program:
    """Steps on registers, the scalars and the outputs' operands."""

    def __init__(self):
        self.steps, self.scalars, self.outputs = [], [], []

    def step(self, op, integer, dst, *operands):
        given = [*operands, 0, 0, 0][:3]
        self.steps.append([OPS.index(op), int(integer), dst, *given])
        return dst

    def scalar(self, value):
        self.scalars.append(float(value))
        return SCALAR + len(self.scalars) - 1

    def output(self, operand, integer):
        self.outputs.append([operand, int(integer)])

    def words(self, inputs, outputs, first):
        """What nn_plan_map takes: words of views, then the counts and the scalars."""
        words = [word for view in (*outputs, *inputs) for word in view]
        words += first
        words += [word for step in self.steps for word in step]
        words += [word for output in self.outputs for word in output]
        counts = [len(inputs), len(outputs), len(self.steps), len(self.scalars)]
        scalars = (ctypes.c_double * max(len(self.scalars), 1))(*self.scalars)
        return words, ((ctypes.c_int * 4)(*counts), scalars)


class Operand:
    """A tensor of random values and a view of it: `words`, and the values seen."""

    def __init__(self, rng, memory, dtype, sizes, draw):
        base, view, strides, offset = narrowed(rng, sizes)
        self.tensor = Tensor(memory, dtype, base.shape, bool(rng.integers(2)))
        self.values = draw(base.shape)
        self.tensor.store(self.values)
        self.words = self.tensor.words(view.shape, strides, offset)
        self.view, self.dtype = view, dtype
        self.seen = self.values.reshape(-1)[view]


def narrowed(rng, sizes):
    """A base, and a view of it of these sizes, some of them given as 1 (broadcast)."""
    kept = [1 if rng.random() < 0.3 else n for n in sizes]
    if rng.random() < 0.1:
        kept = [1] * len(sizes)
    if rng.random() < 0.6:
        base = np.arange(int(np.prod(kept, dtype=np.int64))).reshape(kept)
        return base, base, [s // 8 for s in base.strides], 0
    order = rng.permutation(len(kept))
    lows = rng.integers(0, 3, len(kept)) * rng.choice([1, 1, 16, 32], len(kept))
    steps = rng.choice([1, 1, 1, 2], len(kept))
    whole = [int(a + n * s) for a, n, s in zip(lows, kept, steps, strict=True)]
    if np.prod(whole) > 20000 or np.prod([whole[i] for i in order[:-2]]) > 60:
        return narrowed(rng, sizes)
    base = np.arange(int(np.prod(whole, dtype=np.int64)))
    base = base.reshape([whole[i] for i in order])
    view = base.transpose(np.argsort(order))
    cuts = [
        slice(int(a), int(a + n * s), int(s))
        for a, n, s in zip(lows, kept, steps, strict=True)
    ]
    view = view[tuple(cuts)]
    offset = int(view.flat[0]) if view.size else 0
    return base, view, [s // 8 for s in view.strides], offset


class Case:
    """A call's words, and each output's tensor with what it should hold."""

    def __init__(self, words, more, outputs, told):
        self.plan, self.words, self.more = "nn_plan_map", words, more
        self.outputs, self.told = outputs, told


def raw(rng, dtype):
    kinds = {"bf16": np.uint16, "fp32": np.float32, "i32": np.int32, "u8": np.uint8}

    def draw(shape):
        info = np.dtype(kinds[dtype])
        count = int(np.prod(shape, dtype=np.int64)) * info.itemsize
        return rng.integers(0, 256, count, np.uint8).view(info).reshape(shape)

    return draw


def full_shape(rng, most):
    """Sizes of a tensor that has elements."""
    while True:
        sizes = shape_of(rng, int(rng.integers(0, 7)), most)
        if np.prod(sizes, dtype=np.int64):
            return sizes


def passed_through(rng, memory, most):
    """One to four inputs, each an output of its own bits: what the host card runs."""
    sizes = full_shape(rng, most)
    program, inputs, outputs, views = Program(), [], [], []
    count = int(rng.integers(1, 5))
    tiles = bool(rng.integers(2))
    for k in range(count):
        dtype = str(rng.choice(["bf16", "fp32", "i32", "u8"]))
        operand = Operand(rng, memory, dtype, sizes, raw(rng, dtype))
        inputs.append(operand)
        program.step("input", dtype in ("i32", "u8"), k, k)
        program.output(k, dtype in ("i32", "u8"))
        out, words, want = target(rng, memory, dtype, sizes, tiles)
        want.reshape(-1)[out.places] = np.broadcast_to(operand.seen, sizes)
        outputs.append((out, want))
        views.append(words)
    words, more = program.words([x.words for x in inputs], views, [0] * len(sizes))
    kinds = [(x.dtype, x.view.shape) for x in inputs]
    return Case(words, more, outputs, f"through {sizes} {kinds} tiles {tiles}")


def turned(rng, memory, most):
    """a + turn_pairs(b), with an even last dim, of small whole numbers, which every
    dtype holds, as do their sums; the output is written whole. Needs a card's
    math."""
    sizes = full_shape(rng, most) or [2]
    sizes[-1] += sizes[-1] % 2

    def small(dtype):
        def draw(shape):
            values = rng.integers(-100, 101, shape).astype(np.float32)
            return to_bf16(values) if dtype == "bf16" else values

        return draw

    program, inputs = Program(), []
    for k in range(2):
        dtype = str(rng.choice(["bf16", "fp32"]))
        inputs.append(Operand(rng, memory, dtype, sizes, small(dtype)))
        program.step("input", False, k, k)
    program.step("turn_pairs", False, 2, 1)
    program.step("add", False, 3, 0, 2)
    program.output(3, False)
    a, b = (
        np.broadcast_to(from_bf16(x.seen) if x.dtype == "bf16" else x.seen, sizes)
        for x in inputs
    )
    turn = np.empty(sizes, np.float32)
    turn[..., 0::2], turn[..., 1::2] = -b[..., 1::2], b[..., 0::2]
    dtype = str(rng.choice(["bf16", "fp32"]))
    out = Tensor(memory, dtype, sizes, bool(rng.integers(2)))
    out.places = np.arange(int(np.prod(sizes))).reshape(sizes)
    want = a + turn
    want = to_bf16(want) if dtype == "bf16" else want.astype(np.float32)
    words, more = program.words(
        [x.words for x in inputs], [out.words()], [0] * len(sizes)
    )
    told = f"turned {sizes} {[x.dtype for x in inputs]} to {dtype} tiles {out.tiles:d}"
    return Case(words, more, [(out, want)], told)


def target(rng, memory, dtype, sizes, tiles):
    """A tensor to write, whole or through a view: it, the view's words and what it
    holds now."""
    base = np.arange(int(np.prod(sizes, dtype=np.int64))).reshape(sizes)
    view, strides, offset = base, [s // 8 for s in base.strides], 0
    if rng.random() < 0.3 and len(sizes):
        padded = [int(n + rng.choice([0, 0, 1, 5, 32])) for n in sizes]
        if np.prod(padded) > 40000 or np.prod(padded[:-2]) > 60:
            padded = list(sizes)
        lows = [
            int(rng.integers(0, p - n + 1)) for p, n in zip(padded, sizes, strict=True)
        ]
        base = np.arange(int(np.prod(padded, dtype=np.int64))).reshape(padded)
        view = base[tuple(slice(a, a + n) for a, n in zip(lows, sizes, strict=True))]
        strides, offset = [s // 8 for s in view.strides], int(view.flat[0])
    layout = tiles if rng.random() < 0.8 else not tiles
    out = Tensor(memory, dtype, base.shape, layout)
    before = raw(rng, dtype)(base.shape)
    out.store(before)
    out.places = view
    return out, out.words(sizes, strides, offset), before.copy()


def wrap(x):
    """int64 values as i32 has them."""
    return np.asarray(x, np.int64).astype(np.uint32).view(np.int32).astype(np.int64)


BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "min": np.minimum,
    "max": np.maximum,
    "eq": np.equal,
    "ne": np.not_equal,
    "lt": np.less,
    "le": np.less_equal,
    "bit_and": np.bitwise_and,
    "bit_or": np.bitwise_or,
    "bit_xor": np.bitwise_xor,
    "gcd": np.gcd,
}
DIVIDED = {
    "rem": np.remainder,
    "fmod": np.fmod,
    "idiv": lambda a, b: np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b)),
}
REGISTERS = 7  # one stays free for a step that needs it


def of_steps(rng, memory, most):
    """A random program of integer steps on one to eight inputs of every dtype (a
    float's bits), places and scalars, with one to four outputs."""
    sizes = full_shape(rng, most)
    program, tiles = Program(), bool(rng.integers(2))
    first = [int(rng.integers(0, 1000)) for _ in sizes]
    inputs, held = [], {}

    def leaf(dst):
        if len(sizes) and (len(inputs) == 8 or rng.random() < 0.3):
            dim = int(rng.integers(len(sizes)))
            at = [-1 if i == dim else 1 for i in range(len(sizes))]
            held[dst] = first[dim] + np.arange(sizes[dim]).reshape(at)
            program.step("index", True, dst, dim)
            return
        k = int(rng.integers(len(inputs))) if len(inputs) == 8 else len(inputs)
        if k == len(inputs):
            dtype = str(rng.choice(["bf16", "fp32", "i32", "i32", "u8"]))
            inputs.append(Operand(rng, memory, dtype, sizes, raw(rng, dtype)))
        seen, dtype = inputs[k].seen, inputs[k].dtype
        whole = dtype in ("i32", "u8")
        program.step("input", whole, dst, k)
        if not whole:
            program.step("bits_i", False, dst, dst)
            bits = seen.astype(np.int64) << 16 if dtype == "bf16" else None
            seen = np.ascontiguousarray(seen).view(np.int32) if bits is None else bits
        held[dst] = wrap(seen.reshape(inputs[k].seen.shape))

    def operand():
        if rng.random() < 0.2 and len(program.scalars) < 40:
            value = int(rng.integers(-(2**31), 2**31) >> rng.integers(0, 31))
            return program.scalar(value), value
        r = int(rng.choice(list(held)))
        return r, held[r]

    leaf(0)
    for _ in range(int(rng.integers(1, 40))):
        dst = int(rng.integers(REGISTERS))
        kind = rng.random()
        if kind < 0.25:
            leaf(dst)
        elif kind < 0.35:
            (c, x), (a, y), (b, z) = operand(), operand(), operand()
            program.step("where", True, dst, c, a, b)
            held[dst] = np.where(np.not_equal(x, 0), y, z)
        elif kind < 0.5 and len(program.scalars) < 40:
            name, by = str(rng.choice(list(DIVIDED))), int(rng.integers(2, 5000))
            by *= int(rng.choice([-1, 1]))
            a, x = operand()
            program.step(name, True, dst, a, program.scalar(by))
            held[dst] = wrap(DIVIDED[name](np.asarray(x), by))
        else:
            name, (a, x), (b, y) = str(rng.choice(list(BINARY))), operand(), operand()
            program.step(name, True, dst, a, b)
            held[dst] = wrap(BINARY[name](np.asarray(x), np.asarray(y)))
    outputs, views = [], []
    for _ in range(int(rng.integers(1, 5))):
        value, want = operand()
        program.output(value, True)
        same = [
            x
            for x in inputs
            if x.dtype == "i32"
            and list(x.view.shape) == list(sizes)
            and all(x.tensor is not out for out, _ in outputs)
        ]
        if same and rng.random() < 0.3:  # in place
            out, words = same[0].tensor, same[0].words
            out.places, holds = same[0].view, same[0].values.copy()
        else:
            dtype = str(rng.choice(["i32", "i32", "u8"]))
            out, words, holds = target(rng, memory, dtype, sizes, tiles)
        want = np.broadcast_to(want, sizes).astype(np.int64)
        holds.reshape(-1)[out.places] = want.astype(holds.dtype)
        outputs.append((out, holds))
        views.append(words)
    words, more = program.words([x.words for x in inputs], views, first)
    told = f"{sizes} {len(inputs)} inputs {len(program.steps)} steps tiles {tiles}"
    return Case(words, more, outputs, told)
