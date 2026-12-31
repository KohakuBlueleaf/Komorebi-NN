"""Each operation of a map on values from its own domain and on special ones, against
float64: the largest error in units of 2^-24, and the bound the bridge gives."""

import math

import numpy as np
from card import Tensor, from_bf16, to_bf16
from map_cases import Program


def each(function):
    """A function of math on every element."""

    def one(x):
        try:
            return function(x)
        except (ValueError, OverflowError):  # a pole
            return math.inf

    return lambda x: np.vectorize(one, otypes=[np.float64])(x)


def erfinv(x):
    """Bisection on erfc's or erf's own side, then Newton's steps, in float64."""
    a = np.abs(x)
    low, high = np.zeros_like(a), np.full_like(a, 6.0)
    for _ in range(40):
        middle = (low + high) / 2
        above = np.where(
            a < 0.5, each(math.erf)(middle) > a, each(math.erfc)(middle) < 1 - a
        )
        low, high = np.where(above, low, middle), np.where(above, middle, high)
    y = np.where(a < 0.5, np.minimum(a, 0.5), (low + high) / 2)
    for _ in range(5):
        left = np.where(a < 0.5, each(math.erf)(y) - a, (1 - a) - each(math.erfc)(y))
        y = y - left / (2 / math.sqrt(math.pi) * np.exp(-y * y))
    y = np.where(a == 1, np.inf, np.where(a > 1, np.nan, y))
    return np.copysign(np.where(np.isnan(x), np.nan, y), x)


def digamma(x):
    """Up to 10 by the recurrence, then the asymptotic series; reflected below 0."""
    below = x < 0
    y = np.where(below, 1 - x, x)
    total = np.zeros_like(y)
    for _ in range(10):
        small = y < 10
        total -= np.where(small, 1 / y, 0)
        y = np.where(small, y + 1, y)
    s = 1 / (y * y)
    series = [1 / 12, -1 / 120, 1 / 252, -1 / 240, 1 / 132, -691 / 32760, 1 / 12]
    total += np.log(y) - 0.5 / y - s * np.polyval(series[::-1], s)
    part = x - np.rint(x)
    turned = total - np.pi / np.tan(np.pi * part)
    out = np.where(below, np.where(part == 0, np.nan, turned), total)
    return np.where(
        x == 0, np.copysign(np.inf, -x), np.where(x == -np.inf, np.nan, out)
    )


U = 2.0**-24
TINY = 2.0**-126  # smaller magnitudes may be taken as 0
SPECIAL = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    -2.0,
    3.0,
    -3.0,
    np.inf,
    -np.inf,
    np.nan,
]
SPECIAL += [TINY, -TINY, 3.4028234e38, -3.4028234e38, 1e30, -1e30, 1e-30, -1e-30, 126.0]
SPECIAL += [1.5, -1.5, 40001.0, -40002.0, 1e10, -1.0000001, 0.99999994]
ROWS = 64  # a case's elements: this many rows of 256


def line(low, high):
    return lambda rng, n: rng.uniform(low, high, n)


def log(low, high, sign=False):
    """Magnitudes even in their exponent, from 2^low to 2^high."""

    def draw(rng, n):
        x = 2.0 ** rng.uniform(low, high, n)
        return x * rng.choice([-1, 1], n) if sign else x

    return draw


def mix(*draws):
    def draw(rng, n):
        parts = [d(rng, n // len(draws) + 1) for d in draws]
        return rng.permutation(np.concatenate(parts))[:n]

    return draw


def integers(rng, n):
    small, wide = rng.integers(-100, 100, n), rng.integers(-(2**31), 2**31, n)
    return np.where(rng.random(n) < 0.5, small, wide)


def nonzero(rng, n):
    x = integers(rng, n)
    return np.where(np.abs(x) < 2, 7, x)


def halves(draw):
    """`draw`'s values as a bf16 holds them."""
    return lambda rng, n: from_bf16(to_bf16(draw(rng, n))).astype(np.float64)


WIDE, ANY = log(-60, 60, True), log(-120, 120, True)
NEAR = line(-10, 10)


# operation: (what float64 gives, the bound in u, how each operand is drawn)
def gated(gate, most):
    """x gate(x), x no less than -most."""

    def of(x):
        x = np.maximum(x, -most)
        return np.where(x == np.inf, x, x * gate(x))

    return of


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu_grad(g, x):
    x = np.where(x == -np.inf, x, np.maximum(x, -87.0))  # as silu_short
    s = sigmoid(x)
    return g * s * (1 + x * (1 - s))


def gelu_tanh_grad(g, x):
    z = (x + 0.044715 * x**3) * (8 / math.pi) ** 0.5
    s = sigmoid(z)
    slope = (1 + 0.134145 * x * x) * (8 / math.pi) ** 0.5
    return g * (s + x * s * sigmoid(-z) * slope)


def gelu_grad(g, x):
    cdf = each(math.erfc)(x * -(0.5**0.5)) / 2
    return g * (cdf + x * np.exp(-x * x / 2) / math.sqrt(2 * math.pi))


REAL = {
    "add": (np.add, 2, mix(NEAR, WIDE), mix(NEAR, WIDE)),
    "sub": (np.subtract, 2, mix(NEAR, WIDE), mix(NEAR, WIDE)),
    "mul": (np.multiply, 2, ANY, WIDE),
    "min": (np.minimum, 0, ANY, ANY),
    "max": (np.maximum, 0, ANY, ANY),
    "rem": (np.remainder, 2, line(-1000, 1000), NEAR),
    "fmod": (np.fmod, 2, line(-1000, 1000), NEAR),
    "neg": (np.negative, 0, ANY),
    "abs": (np.abs, 0, ANY),
    "sign": (np.sign, 0, ANY),
    "div": (np.divide, 4, ANY, ANY),
    "pow": (
        np.power,
        32,
        mix(log(-12, 12), line(0.6, 1.6)),
        mix(NEAR, line(-150, 150)),
    ),
    "atan2": (np.arctan2, 32, WIDE, WIDE),
    "sqrt": (np.sqrt, 4, log(-126, 127)),
    "rsqrt": (lambda x: 1 / np.sqrt(x), 4, log(-126, 127)),
    "recip": (lambda x: 1 / x, 4, log(-126, 127, True)),
    "exp": (np.exp, 16, mix(line(-87, 88.7), log(-30, 2, True))),
    "exp2": (np.exp2, 16, mix(line(-125, 127.9), log(-30, 2, True))),
    "expm1": (np.expm1, 16, mix(line(-87, 88.7), log(-100, 2, True))),
    "log": (np.log, 16, mix(log(-126, 127), line(0.5, 2))),
    "log2": (np.log2, 16, mix(log(-126, 127), line(0.5, 2))),
    "log10": (np.log10, 16, mix(log(-126, 127), line(0.5, 2))),
    "log1p": (np.log1p, 16, mix(log(-100, 127), line(-0.999, 1), log(-60, -1, True))),
    "sin": (np.sin, 32, mix(line(-100, 100), log(-100, 19, True))),
    "cos": (np.cos, 32, mix(line(-100, 100), log(-100, 19, True))),
    "tan": (np.tan, 32, mix(line(-100, 100), log(-100, 19, True))),
    "asin": (np.arcsin, 32, mix(line(-1, 1), log(-100, 0, True))),
    "acos": (np.arccos, 32, mix(line(-1, 1), log(-100, 0, True))),
    "atan": (np.arctan, 32, mix(NEAR, ANY)),
    "sinh": (np.sinh, 32, mix(line(-88, 88), log(-100, 3, True))),
    "cosh": (np.cosh, 32, mix(line(-88, 88), log(-100, 3, True))),
    "tanh": (np.tanh, 32, mix(NEAR, log(-100, 3, True))),
    "asinh": (np.arcsinh, 32, mix(NEAR, ANY)),
    "acosh": (np.arccosh, 32, mix(line(1, 3), log(0, 120))),
    "atanh": (np.arctanh, 32, mix(line(-1, 1), log(-100, -1, True))),
    "erf": (each(math.erf), 32, mix(line(-5, 5), log(-100, 1, True))),
    "erfc": (each(math.erfc), 32, mix(line(-5, 9.1), log(-100, 1, True))),
    "erfinv": (
        erfinv,
        32,
        mix(line(-1, 1), lambda rng, n: 1 - 2.0 ** -line(0, 24)(rng, n)),
    ),
    "lgamma": (each(math.lgamma), 64, mix(line(-20, 30), log(-60, 100))),
    "digamma": (digamma, 64, mix(line(-20, 30), log(-60, 100))),
    "floor": (np.floor, 0, mix(NEAR, WIDE)),
    "ceil": (np.ceil, 0, mix(NEAR, WIDE)),
    "trunc": (np.trunc, 0, mix(NEAR, WIDE)),
    "round": (np.rint, 0, mix(NEAR, WIDE)),
    "silu_short": (gated(sigmoid, 87), 2**13, mix(line(-80, 100), NEAR)),
    "gelu_short": (
        gated(lambda x: each(math.erfc)(x * -(0.5**0.5)) / 2, np.inf),
        2**13,
        mix(line(-14, 20), NEAR),
    ),
    "gelu_tanh_short": (
        gated(lambda x: sigmoid((x + 0.044715 * x**3) * (8 / math.pi) ** 0.5), np.inf),
        2**13,
        mix(line(-10, 20), NEAR),
    ),
    "tanh_short": (np.tanh, 2**12, mix(NEAR, log(-100, 100, True))),
    "sigmoid_short": (sigmoid, 2**12, mix(line(-87, 100), log(-30, 100))),
    "exp_short": (np.exp, 2**12, mix(line(-87, 88.7), log(-30, 2, True))),
    "silu_grad_short": (silu_grad, 2**13, NEAR, halves(mix(line(-80, 80), NEAR))),
    "gelu_grad_short": (gelu_grad, 2**13, NEAR, halves(mix(line(-13, 20), NEAR))),
    "gelu_tanh_grad_short": (
        gelu_tanh_grad,
        2**13,
        NEAR,
        halves(mix(line(-10, 20), NEAR)),
    ),
}
COMPARE = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal}


def left(function):
    """rem or fmod: 0 where the quotient is 2^34 or more."""

    def of(a, b):
        out = np.abs(a) / np.abs(b) >= 2.0**34
        return np.where(out & np.isfinite(a) & (b != 0), 0.0, function(a, b))

    return of


REAL["rem"] = (left(np.remainder), *REAL["rem"][1:])
REAL["fmod"] = (left(np.fmod), *REAL["fmod"][1:])


def turned(function):
    """sin, cos or tan: NaN from 2^22 on."""
    return lambda x: np.where(np.abs(x) < 2.0**22, function(x), np.nan)


for name in ("sin", "cos", "tan"):
    REAL[name] = (turned(REAL[name][0]), *REAL[name][1:])


def wrap(x):
    return np.asarray(x, np.int64).astype(np.uint32).view(np.int32)


def shifted(x, by, left):
    out = (by < 0) | (by > 31)
    amount = np.where(out, 0, by)
    if left:
        return np.where(out, 0, wrap(x << amount))
    return np.where(out, np.where(x < 0, -1, 0), x >> amount)


def divided(a, b):
    return np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b))


def few(rng, n):
    return rng.integers(-3, 36, n)


WHOLE = {
    "add": (np.add, integers, integers),
    "sub": (np.subtract, integers, integers),
    "mul": (np.multiply, integers, integers),
    "min": (np.minimum, integers, integers),
    "max": (np.maximum, integers, integers),
    "rem": (np.remainder, integers, nonzero),
    "fmod": (np.fmod, integers, nonzero),
    "neg": (np.negative, integers),
    "abs": (np.abs, integers),
    "sign": (np.sign, integers),
    "idiv": (divided, integers, nonzero),
    "bit_and": (np.bitwise_and, integers, integers),
    "bit_or": (np.bitwise_or, integers, integers),
    "bit_xor": (np.bitwise_xor, integers, integers),
    "shl": (lambda a, b: shifted(a, b, True), integers, few),
    "shr": (lambda a, b: shifted(a, b, False), integers, few),
    "gcd": (np.gcd, integers, integers),
}


class OpCase:
    """One operation on registers, or with its last operand a scalar."""

    def __init__(self, name, ran, outputs, inputs, plan):
        self.name, self.ran, self.outputs, self.inputs = name, ran, outputs, inputs
        self.plan, (self.words, self.more) = "nn_plan_map", plan


def operand(rng, memory, dtype, draw, tiles, special, by):
    """A tensor of drawn values, some special ones among them, and what it holds."""
    shape = (ROWS, 256)
    x = draw(rng, ROWS * 256).reshape(shape)
    if dtype == "i32":
        held = x.astype(np.int32)
        return Tensor(memory, dtype, shape, tiles).store(held), held.astype(np.int64)
    if special:
        n = len(SPECIAL)
        flat = np.repeat(SPECIAL, n) if by == 0 else np.tile(SPECIAL, n)
        x.reshape(-1)[: n * n] = flat
    with np.errstate(over="ignore"):
        held = x.astype(np.float32)
    held[np.abs(held) < TINY] *= 0
    if dtype == "bf16":
        held = to_bf16(held).reshape(shape)
        tensor = Tensor(memory, dtype, shape, tiles).store(held)
        return tensor, from_bf16(held).reshape(shape).astype(np.float64)
    return Tensor(memory, dtype, shape, tiles).store(held), held.astype(np.float64)


def op_case(rng, memory, name, integer, dtype, how, scalar):
    """`name` on operands of `dtype`: how = (function, draws..); the results as fp32
    and bf16 (or i32)."""
    program, tiles = Program(), bool(rng.integers(2))
    function, draws = how
    inputs, values, given = [], [], []
    for k, draw in enumerate(draws):
        if scalar and k == len(draws) - 1:
            value = draw(rng, 1)[0]
            value = int(value) if integer else float(np.float32(value))
            given.append(program.scalar(value))
            values.append(np.full((ROWS, 256), value))
            continue
        tensor, held = operand(rng, memory, dtype, draw, tiles, not integer, k)
        given.append(program.step("input", integer, k, len(inputs)))
        inputs.append(tensor)
        values.append(held)
    program.step(name, integer, len(draws), *given)
    whole = integer or name in COMPARE
    outputs = []
    for kind in ["i32"] if whole else ["fp32", "bf16"]:
        program.output(len(draws), whole)
        outputs.append(Tensor(memory, kind, (ROWS, 256), tiles))
    with np.errstate(all="ignore"):
        want = function(*values)
    want = wrap(want) if whole else np.asarray(want, np.float64)
    plan = program.words(
        [x.words() for x in inputs], [x.words() for x in outputs], [0, 0]
    )
    return OpCase(name, (function, want), outputs, values, plan)


def draw_ops(rng, memory):
    """Every operation, on fp32 and bf16 operands, on two registers and by a scalar."""
    cases = []
    for name, (function, _, *draws) in REAL.items():
        for dtype in ("fp32", "bf16"):
            # the short gradients take no number for an operand
            scalars = len(draws) == 2 and not name.endswith("_grad_short")
            for scalar in [False, True, True] if scalars else [False]:
                case = op_case(
                    rng, memory, name, False, dtype, (function, draws), scalar
                )
                cases.append((f"{name} {dtype}", case))
    for name, function in COMPARE.items():
        few_values = mix(line(-1, 1), lambda rng, n: rng.integers(-2, 3, n) * 1.0)
        draws = (function, [few_values, few_values])
        cases.append((name, op_case(rng, memory, name, False, "fp32", draws, False)))
        draws = (function, [few, few])
        cases.append(
            (f"{name} i", op_case(rng, memory, name, True, "i32", draws, False))
        )
    for name, (function, *draws) in WHOLE.items():
        for scalar in [False, True] if len(draws) == 2 else [False]:
            case = op_case(rng, memory, name, True, "i32", (function, draws), scalar)
            cases.append((f"{name} i", case))
    return cases


def judge(label, case):
    """(errors in u: largest and median, elements wrong outside any bound, examples)."""
    name = label.split()[0]
    _, want = case.ran
    got = case.outputs[0].load()
    if case.outputs[0].dtype == "i32":
        bad = got != want
        return 0.0, 0.0, int(bad.sum()), examples(case, got, want, bad)
    got = got.astype(np.float64)
    limit = REAL[name][1]
    with np.errstate(all="ignore"):
        single = want.astype(np.float32).astype(np.float64)
        tiny = np.abs(want) < TINY
        plain = np.isfinite(single) & ~tiny
        scale = np.abs(want)
        if name in ("lgamma", "digamma"):
            scale = np.maximum(scale, 1)
        error = np.abs(got - want) / scale / U
        same = (got == single) | (np.isnan(got) & np.isnan(want))
        same |= tiny & (np.abs(got) <= TINY * (1 + 4 * U))
        # its 1 / 1 is 1 - 2^-16, which takes the least results under TINY
        least = np.abs(want) < TINY * (1 + 2.0**-15)
        lost = (name == "tanh_short") & least & (got == 0)
        same |= lost
        # at the edge of the range the bound decides between the largest and infinity
        edge = np.abs(want) > 3.4028234e38 * (1 - 64 * U)
        same |= edge & np.isfinite(want) & (np.abs(got) > 3.4e38)
    bad = np.where(plain, error > max(limit, 0.5), ~same) & ~(plain & same)
    short = case.outputs[1].load()
    twice = to_bf16(case.outputs[0].load()).reshape(short.shape)
    both_nan = np.isnan(from_bf16(short)) & np.isnan(from_bf16(twice))
    rounding = (short != twice) & ~both_nan.reshape(short.shape)
    shown = examples(case, got, want, bad)
    if rounding.any():
        i = np.flatnonzero(rounding)[0]
        shown.append(
            f"bf16 {rounding.sum()} differ: {twice.flat[i]:#x} as {short.flat[i]:#x}"
        )
    seen = error[plain & ~lost & np.isfinite(error)]
    return seen.max(initial=0), float(np.median(seen)), int(bad.sum()), shown


def examples(case, got, want, bad):
    at = np.flatnonzero(bad)
    picks = at[np.linspace(0, len(at) - 1, min(len(at), 4)).astype(int)]
    return [
        f"{[float(x.flat[i]) for x in case.inputs]}: {got.flat[i]} for {want.flat[i]}"
        for i in picks
    ]
