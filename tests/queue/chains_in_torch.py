"""Random programs of a few operators on tensors with many sides of 1 (an image of one
pixel, one channel, one row), each result used by the next, against the same on the CPU.
What a storage's order is, a result's view hides: a fault of it shows in the next call.
On cards every program runs with kept calls off and on, three times each: a call is kept
at its second.

    python tests/queue/chains_in_torch.py [--cards 2] [--programs 400] [--seed 1]
        [--seconds 50]     (without a card: KOMOREBI_NN_DEVICE=host)

Exits 1 where a result is wrong, and says the program up to it."""

import argparse
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

import komorebi_nn
from komorebi_nn import _C

SIDES = (1, 1, 1, 1, 2, 2, 3, 4, 5, 8, 33)
LARGEST = 30000  # elements


class Program:
    """`steps`: (text, f, the place of its input, what else it takes), whose results on
    the CPU are `right`; the first is the program's input."""

    def __init__(self, seed, length=7):
        self.draw = random.Random(seed)
        self.make = torch.Generator().manual_seed(seed)
        self.steps, self.right = [], [self.fresh(self.shape())]
        self.input = self.right[0]
        while len(self.steps) < length:
            place = len(self.right) - 1
            if self.draw.random() < 0.25:
                place = self.draw.randrange(len(self.right))
            x = self.right[place]
            kind = self.draw.choice(COMPLEX if x.is_complex() else REAL)
            step = kind(self, x)
            if step is None:  # not for this shape
                continue
            text, f, *given = step
            y = f(x, *given)
            size = float(y.abs().max()) if y.numel() else 0
            if 0 < y.numel() <= LARGEST and y.dim() and 1e-3 < size < 1e4:
                self.steps.append((text, f, place, given))
                self.right.append(y)

    def shape(self):
        while True:
            sides = [self.draw.choice(SIDES) for _ in range(self.draw.randint(2, 5))]
            if torch.Size(sides).numel() <= LARGEST // 4:
                return sides

    def fresh(self, shape, dtype=torch.float32):
        return torch.randn(shape, generator=self.make, dtype=dtype)

    def dim(self, x):
        return self.draw.randrange(x.dim())

    def run(self):
        """The results on tt, off it."""
        held = [self.input.to("tt")]
        for _, f, place, given in self.steps:
            there = [t.to("tt") if torch.is_tensor(t) else t for t in given]
            held.append(f(held[place], *there))
        return [x.detach().cpu() for x in held]

    def wrong(self, results):
        """The first result that is wrong, as text; None: all are right."""
        for k, (got, right) in enumerate(zip(results, self.right, strict=True)):
            fits = got.shape == right.shape and got.dtype == right.dtype
            far = float((got - right).abs().max()) if fits else torch.inf
            if not far <= 2e-3 * float(right.abs().max()):
                lines = [f"x0 = {self.said(self.input)}"]
                for i, (text, _, place, _) in enumerate(self.steps[:k], 1):
                    of = self.said(self.right[i])
                    lines.append(f"x{i} = {text} of x{place}: {of}")
                return f"x{k} is off by {far:.2g}\n    " + "\n    ".join(lines)
        return None

    @staticmethod
    def said(x):
        return f"{str(x.dtype)[6:]} {list(x.shape)}"


# ---- the kinds of step: (text, f, what f takes beside its input), None: not for x ----


def viewed(p, x):
    """Another view of the same storage."""
    a, b = p.dim(x), p.dim(x)
    side = x.shape[a]
    lengths = [k for k in range(1, side + 1) if side % k == 0]
    k = p.draw.choice(lengths)
    begins = p.draw.randrange(side)
    order = p.draw.sample(range(x.dim()), x.dim())
    ways = [
        (f"transpose({a}, {b})", lambda x: x.transpose(a, b)),
        (f"permute({order})", lambda x: x.permute(order)),
        (f"narrow({a}, {begins}, ..)", lambda x: x.narrow(a, begins, side - begins)),
        (f"narrow({a}, {begins}, 1)", lambda x: x.narrow(a, begins, 1)),
        (f"every other of {a}", lambda x: x.movedim(a, 0)[::2].movedim(0, a)),
    ]
    if x.dim() < 5:
        ways.append((f"unsqueeze({a})", lambda x: x.unsqueeze(a)))
        ways.append((f"unsqueeze({a + 1})", lambda x: x.unsqueeze(a + 1)))
        ways.append((f"unflatten({a}, {k})", lambda x: x.unflatten(a, (k, side // k))))
    if x.dim() > 2:
        ways.append((f"select({a}, {begins})", lambda x: x.select(a, begins)))
    if a + 1 < x.dim() > 2:
        ways.append((f"flatten({a}, {a + 1})", lambda x: x.flatten(a, a + 1)))
    if side == 1:
        n = p.draw.choice((2, 3, 8))
        wide = [n if d == a else -1 for d in range(x.dim())]
        ways += 2 * [(f"expand {a} to {n}", lambda x: x.expand(wide))]
    return p.draw.choice(ways)


def laid(p, x):
    return "contiguous()", lambda x: x.contiguous()


def mapped(p, x):
    ways = [
        ("* 1.5", lambda x: x * 1.5),
        ("+ 1", lambda x: x + 1),
        ("- x * x", lambda x: x - 0.25 * x * x),
    ]
    if not x.is_complex():
        ways += [("silu", F.silu), ("abs", torch.abs), ("tanh", torch.tanh)]
        ways += [("softmax", lambda x: x.softmax(-1) + x)]
    return p.draw.choice(ways)


def joined(p, x):
    """With a tensor of its shape, or with sides of 1 in place of some."""
    sides = [1 if p.draw.random() < 0.4 else side for side in x.shape]
    other = p.fresh(sides[p.draw.randrange(len(sides)) :], x.dtype)
    said = list(other.shape)
    ways = [
        (f"+ {said}", lambda x, y: x + y),
        (f"* {said}", lambda x, y: x * y),
        (f"{said} -", lambda x, y: y - x),
    ]
    if not x.is_complex():
        ways.append((f"where {said} > 0", lambda x, y: torch.where(y > 0, x, y)))
    return *p.draw.choice(ways), other


def written(p, x):
    """In place, into a part of a copy of it."""
    a = p.dim(x)
    begins = p.draw.randrange(x.shape[a])
    other = p.fresh([1 if d == a else side for d, side in enumerate(x.shape)], x.dtype)

    def f(x, y):
        out = x.clone()
        out.add_(y)
        out.narrow(a, begins, 1).mul_(y)
        return out

    return f"written along {a} at {begins}", f, other


def reduced(p, x):
    dims = p.draw.sample(range(x.dim()), p.draw.randint(1, x.dim() - 1 or 1))
    keep = x.dim() - len(dims) < 2 or p.draw.random() < 0.5
    name = p.draw.choice(("sum", "mean", "amax"))
    return f"{name}({dims}, {keep})", lambda x: getattr(x, name)(dims, keepdim=keep)


def normalised(p, x):
    if p.draw.random() < 0.5 or x.dim() < 3:
        # beside x: the norm of a side of 1 is zero but for its rounding
        return "layer_norm +", lambda x: F.layer_norm(x, x.shape[-1:]) + x
    groups = [g for g in range(1, x.shape[1] + 1) if x.shape[1] % g == 0]
    g = p.draw.choice(groups)
    if x.numel() == g:  # torch refuses groups of one value
        return None
    return f"group_norm {g} +", lambda x: F.group_norm(x, g, eps=1e-3) + x


def convolved(p, x):
    """Often down to one pixel; complex too."""
    rank = x.dim() - 2
    if rank not in (1, 2, 3):
        return None
    whole = p.draw.random() < 0.4
    taps = [n if whole else p.draw.randint(1, min(n, 3)) for n in x.shape[2:]]
    g = p.draw.choice([g for g in (1, 2, 3, x.shape[1]) if x.shape[1] % g == 0])
    out = g * p.draw.randint(1, 4)
    weight = p.fresh([out, x.shape[1] // g, *taps], x.dtype)
    weight = weight / weight[0].numel() ** 0.5
    f = (F.conv1d, F.conv2d, F.conv3d)[rank - 1]
    bias = p.fresh([out], x.dtype)
    text = f"conv {list(weight.shape)} in {g}"
    return text, lambda x, w, b: f(x, w, b, groups=g), weight, bias


def pooled(p, x):
    if x.dim() != 4:
        return None
    sides = [p.draw.choice((1, n)) for n in x.shape[2:]]
    ways = [
        (f"adaptive_avg_pool2d({sides})", lambda x: F.adaptive_avg_pool2d(x, sides)),
        ("interpolate", lambda x: F.interpolate(x, scale_factor=2)),
        ("avg_pool2d", lambda x: F.avg_pool2d(x, 2, 1, 1)),
    ]
    return p.draw.choice(ways)


def multiplied(p, x):
    out = p.draw.choice(SIDES)
    weight = p.fresh([out, x.shape[-1]]) / x.shape[-1] ** 0.5
    return f"linear to {out}", F.linear, weight


def gathered(p, x):
    a = p.dim(x)
    ways = [(f"cat({a})", lambda x: torch.cat([x, x * 2], a))]
    if x.dim() < 5:
        ways.append((f"stack({a})", lambda x: torch.stack([x, x * 2], a)))
    return p.draw.choice(ways)


def learned(p, x):
    """The gradient of a mean over the last dims."""
    n = p.draw.randint(1, x.dim())
    other = p.fresh(x.shape[: x.dim() - n + 1])

    def f(x, y):
        x = x.detach().requires_grad_()
        mean = F.silu(x).mean(list(range(-n, 0)), keepdim=True)
        (mean.flatten(-n) * y).sum().backward()
        return x.grad + x.detach()

    return f"gradient of a mean over {n}", f, other


def paired(p, x):
    """A complex tensor of it."""
    if x.shape[-1] == 2 and x.dim() > 1 and p.draw.random() < 0.7:
        return "as complex", lambda x: torch.view_as_complex(x.contiguous())
    return "complex(x, 2 x)", lambda x: torch.complex(x, 2 * x)


def parted(p, x):
    ways = [
        ("real", lambda x: x.real),
        ("imag", lambda x: x.imag),
        ("abs", torch.abs),
    ]
    if x.dim() < 5:
        ways.append(("view_as_real", torch.view_as_real))
    return p.draw.choice(ways)


def turned(p, x):
    ways = [
        ("* 2j", lambda x: x * 2j),
        ("conj * x", lambda x: x.conj() * x),
        ("x + conj", lambda x: x + 2 * x.conj()),
    ]
    return p.draw.choice(ways)


REAL = [viewed] * 6 + [laid] + [mapped, joined, convolved] * 2
REAL += [written, reduced, normalised, pooled, multiplied, gathered, learned]
REAL += [paired] * 3
COMPLEX = [viewed, mapped, joined, turned, parted] * 2 + [convolved, written]


def check(first, count, seconds=torch.inf, modes=("on",), times=1):
    """How many programs ran, and what is wrong: (seed, mode, time, text) of each."""
    begun, wrong, ran = time.monotonic(), [], 0
    for seed in range(first, first + count):
        if time.monotonic() - begun > seconds:
            break
        program = Program(seed)
        ran += 1
        for mode in modes:
            before = _C.keep_calls(mode)
            try:
                for turn in range(times):
                    text = program.wrong(program.run())
                    if text:
                        wrong.append((seed, mode, turn, text))
                        break
            finally:
                _C.keep_calls(before)
    return ran, wrong


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--cards", type=int, default=1)
    ask.add_argument("--split-from", type=int, default=16)
    ask.add_argument("--programs", type=int, default=400)
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--seconds", type=float, default=50)
    asked = ask.parse_args()
    given = os.environ.get("TT_VISIBLE_DEVICES", "0,1").split(",")
    komorebi_nn.mesh(
        [int(card) for card in given][: asked.cards], split_from=asked.split_from
    )
    ran, wrong = check(
        asked.seed, asked.programs, asked.seconds, ("off", "on"), times=3
    )
    for seed, mode, turn, text in wrong[:8]:
        print(f"seed {seed}, kept calls {mode}, run {turn}: {text}")
    given = dict(_C.kept_calls())["given"]
    print(f"{ran} programs, {len(wrong)} wrong, {given} calls given from kept ones")
    komorebi_nn.close()
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
