"""Products, convolutions, attention, reductions, running sums, topks, norms, pools and
calls that write what they read on a card, each straight after others: every result must
be, bit for bit, the one the call gives on an idle card, and that one near the CPU's.
The plans' host checks miss such faults. Through the card queue; one again: --seed SEED
--cases 1. No call is held, for one that joins another rounds once less; with --held
calls are, and a result may be as far from the idle card's as that from the CPU's."""

import argparse
import collections
import itertools
import time
import types

import torch
import torch.nn.functional as F

import komorebi_nn

LAST = torch.channels_last
NUMBERS = itertools.count()
DTYPES = {torch.float32: 2e-3, torch.bfloat16: 5e-2}  # and the error allowed


def joined(call):
    """`call` compiled, by its own code object: dynamo makes at most eight of one."""
    code = call.__code__.replace(co_name=f"{call.__name__}_{next(NUMBERS)}")
    own = types.FunctionType(code, call.__globals__, None, None, call.__closure__)
    return torch.compile(own, backend="tt")


class Draw:
    def __init__(self, seed):
        self.dice = torch.Generator().manual_seed(seed)

    def of(self, *values):
        return values[int(torch.randint(len(values), (), generator=self.dice))]

    def upto(self, most):
        return int(torch.randint(1, most + 1, (), generator=self.dice))

    def normal(self, *shape):
        return torch.randn(shape, generator=self.dice)


def product(draw):
    """(what it is, the input's shape, its weights, the call)."""
    rows, c, o = draw.upto(100), draw.upto(100), draw.upto(100)
    lead = draw.of((), (2,), (3,))
    if draw.of(True, False):
        weights = [draw.normal(o, c) / c**0.5]
        if draw.of(True, False):
            weights.append(draw.normal(o))
        return f"linear to {o}", (*lead, rows, c), weights, F.linear
    y = draw.normal(*lead, c, o) / c**0.5
    if draw.of(True, False):  # a sum with another tensor, by one call

        def call(x, y, more, bias=None):
            if x.device.type != "cpu":
                return komorebi_nn._C.matmul_plus(x, y, bias, more, None)
            return x @ y + more + (0 if bias is None else bias)

        weights = [y, draw.normal(*lead, rows, o), *draw.of([], [draw.normal(o)])]
        return f"matmul plus to {o}", (*lead, rows, c), weights, call
    if draw.of(True, False):  # one that ends its result, with a second weight or not
        tail, gated = draw.of("silu", "gelu", "relu"), draw.of(True, False)

        def plain(x, y, *gate):
            end = getattr(F, tail)
            return (x @ y) * end(x @ gate[0]) if gate else end(x @ y)

        on_card = joined(plain)

        def ended(x, *weights):
            return (plain if x.device.type == "cpu" else on_card)(x, *weights)

        weights = [draw.normal(c, o) / c**0.5 for _ in range(1 + gated)]
        what = f"matmul to {o}, {tail}{' of a gate' * gated}"
        return what, (*lead, rows, c), weights, ended
    return f"matmul to {o}", (*lead, rows, c), [y], torch.matmul


def linear_gradients(draw):
    """The same of the gradients of a linear with a bias."""
    rows, c, o = draw.upto(300), draw.upto(200), draw.upto(200)
    lead = draw.of((), (2,), (40,))
    weights = [draw.normal(o, c) / c**0.5, draw.normal(o)]

    def call(x, w, b):
        leaves = [t.detach().requires_grad_() for t in (x, w, b)]
        out = F.linear(*leaves)
        given = out.detach() / out.numel() ** 0.5
        made = torch.autograd.grad(out, leaves, given)
        return torch.cat([t.flatten() / t.abs().max().clamp(min=1e-3) for t in made])

    return f"gradients of a linear to {o}", (*lead, rows, c), weights, call


def convolution(draw):
    """The same of a 2-D convolution."""
    groups = draw.of(1, 1, 1, 2, 8, 40)
    each = (4, 32, 40, 64, draw.upto(70)) if groups < 8 else (1, 2, 4, 8)
    c, o = (draw.of(*each) * groups for _ in "co")
    kernel, stride, pad = draw.upto(3), draw.upto(2), draw.of(0, 1)
    size = [max(draw.of(draw.upto(40), draw.upto(8), 1), kernel) for _ in "hw"]
    weights = [draw.normal(o, c // groups, kernel, kernel) / (c * kernel**2) ** 0.5]
    if draw.of(True, False):
        weights.append(draw.normal(o))

    shape, plus = (draw.upto(3), c, *size), draw.of(True, False)
    if plus:
        out = [(n + 2 * pad - kernel) // stride + 1 for n in size]
        weights.insert(1, draw.normal(shape[0], o, *out))

    def call(x, w, *rest):
        more, b = rest[0] if plus else None, (*rest, None)[plus]
        if plus and x.device.type != "cpu":
            how = [stride] * 2, [pad] * 2, [1, 1], groups
            return komorebi_nn._C.conv_plus(x, w, b, more, *how, None)
        y = F.conv2d(x, w, b, stride, pad, 1, groups)
        return y + more if plus else y

    said = f"conv {kernel}x{kernel}/{stride} pad {pad} groups {groups} to {o}"
    return said + (", plus" if plus else ""), shape, weights, call


def convolution_gradients(draw):
    """The same of a 2-D convolution's gradients."""
    groups = draw.of(1, 1, 1, 2, 40)
    each = (4, 32, 40, 64, draw.upto(70)) if groups < 8 else (1, 2, 4)
    c, o = (draw.of(*each) * groups for _ in "co")
    kernel, stride, pad = draw.upto(3), draw.upto(2), draw.of(0, 1)
    size = [max(draw.of(draw.upto(40), draw.upto(8)), kernel) for _ in "hw"]
    shape = (draw.upto(3), c, *size)
    w = draw.normal(o, c // groups, kernel, kernel) / (c * kernel**2) ** 0.5

    def convolve(x, w):
        return F.conv2d(x, w, None, stride, pad, 1, groups)

    def call(x, w):
        x, w = (t.detach().requires_grad_() for t in (x, w))
        out = convolve(x, w)
        given = out.detach() / out.numel() ** 0.5
        dx, dw = torch.autograd.grad(out, (x, w), given)
        # each by its largest; both are zeros where all windows lie in the padding
        some = [t.flatten() / t.abs().max().clamp(min=1e-3) for t in (dx, dw)]
        return torch.cat(some)

    said = f"gradients of conv {kernel}x{kernel}/{stride} pad {pad} groups {groups}"
    return f"{said} to {o}", shape, [w], call


def attention(draw):
    """The same of attention, with or without its gradients; the input its queries."""
    batch, heads, deep = draw.upto(2), draw.upto(5), draw.of(32, 40, 64, 80)
    keys = draw.upto(90)
    kv = [draw.normal(batch, heads, keys, deep) for _ in "kv"]
    shape = (batch, heads, draw.upto(90), deep)
    kind = draw.of("none", "none", "causal", "added", "seen", "padded")
    if kind in ("added", "seen"):
        kv.append(draw.normal(draw.of(1, batch), 1, shape[2], keys))
    if kind == "padded":  # alike for all queries: a mask the movers read
        lengths = torch.tensor([[draw.upto(keys)] for _ in range(batch)])
        seen = torch.arange(keys) < lengths
        kv.append((seen.flip(-1) if draw.of(True, False) else seen)[:, None, None])

    def attend(q, k, v, mask=None):
        mask = mask > 0 if kind == "seen" else mask
        causal = kind == "causal"
        return F.scaled_dot_product_attention(q, k, v, mask, is_causal=causal)

    said = f"attention of {keys} keys, mask {kind}"
    if draw.of(True, False):
        return said, shape, kv, attend
    return f"gradients of {said}", shape, kv, lambda *of: gradients(attend, *of)


def gradients(attend, q, k, v, *mask):
    """The gradients of attention's inputs for its output's own as one, in a row."""
    qkv = [x.detach().requires_grad_() for x in (q, k, v)]
    out = attend(*qkv, *mask)
    made = torch.autograd.grad(out, qkv, out.detach())
    return torch.cat([x.flatten() for x in made])


def reduction(draw):
    """The same of a reduction: few groups are shared by cores, many are not."""
    shape = tuple(draw.of(1, draw.upto(9), draw.upto(200)) for _ in "abc")
    dims = draw.of((0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2))
    name = draw.of("sum", "mean", "amax", "var", "norms")

    def call(x):
        if name == "norms":
            return torch.stack(torch._foreach_norm([x, x * 2, x[:1]]))
        if name == "var":
            return x.var(dims, correction=0)
        return getattr(x.abs(), name)(dims)  # signed terms cancel

    return f"{name} over {dims}", shape, [], call


def running(draw):
    """The same of a running sum or product along either side of matrices."""
    shape = (draw.upto(4), draw.upto(200) + 1, draw.upto(200) + 1)
    dim = draw.of(1, 2)
    if draw.of(False, True):
        return f"cumsum along {dim}", shape, [], lambda x: x.cumsum(dim)
    # x's signs on 2, 0.5, 2, ...: no dtype rounds them and no product leaves 1 and 2,
    # but a factor left out or taken twice shows
    sizes = torch.tensor([2.0, 0.5]).repeat(101)[: shape[dim]]
    sizes = sizes[None, :, None] if dim == 1 else sizes[None, None]

    def call(x, sizes):
        return (x.sign() * sizes).cumprod(dim)

    return f"cumprod along {dim}", shape, [sizes], call


def triangular(draw):
    """The same of triangular systems: few matrices, and more than there are cores."""
    shape = (draw.of(1, draw.upto(9), 300), draw.upto(64), draw.upto(200))
    upper, unit = draw.of(False, True), draw.of(False, True)
    a = torch.randn(shape[0], shape[1], shape[1]) / 64 + 2 * torch.eye(shape[1])

    def call(x, a):
        how = {"upper": upper, "unitriangular": unit}
        return torch.linalg.solve_triangular(a, x, **how)

    return f"solve_triangular{' upper' * upper}", shape, [a], call


def best(draw):
    """The same of a topk of a few long lines or of many short ones: its values, and
    what lies at its places."""
    shape = (draw.upto(9), draw.of(300, 3000) + draw.upto(1000))
    few = min(draw.of(1, 50, 200, 1100), shape[-1])
    if draw.of(True, False):
        shape, few = (draw.of(40, 600, 2000), 64 + draw.upto(600)), draw.of(1, 32, 50)

    def call(x):
        most, places = x.topk(few, -1)
        return torch.cat([most, x.gather(-1, places)])

    return f"topk {few}", shape, [], call


def normalisation(draw):
    """The same of a softmax, a layer norm, or a group norm of an image, alone or with
    the activation behind it in the same call."""
    name = draw.of("softmax", "layer", "group", "silu", "gelu")
    if name in ("softmax", "layer"):
        shape = (draw.upto(4), draw.upto(200), draw.upto(200) + 1)
        if name == "softmax":
            return name, shape, [], lambda x: x.softmax(-1)
        weights = [draw.normal(shape[-1]) for _ in "wb"]
        return name, shape, weights, lambda x, *wb: F.layer_norm(x, shape[-1:], *wb)
    channels = draw.of(32, 64, 128, 256, 320)
    shape = (draw.upto(2), channels, draw.upto(48) + 1, draw.upto(48))
    groups = draw.of(1, 8, 32)
    tail = {"group": 0, "silu": 1, "gelu": 2}[name]

    def call(x, w, b):
        if x.device.type != "cpu":
            return komorebi_nn._C.group_norm(x, groups, w, b, 1e-5, tail)
        y = F.group_norm(x, groups, w, b)
        return getattr(F, name)(y) if tail else y

    said = f"group norm of {groups}, {name}"
    return said, shape, [draw.normal(channels) for _ in "wb"], call


def pooling(draw):
    """The same of an image's averages or largest, with their places or without, and of
    the image made larger or smaller."""
    name = draw.of("average", "largest", "places", "nearest", "bilinear")
    shape = (
        draw.upto(3),
        draw.of(32, 40, 64, 320),
        draw.upto(60) + 4,
        draw.upto(60) + 4,
    )
    side, step = draw.upto(4), draw.upto(3)

    def call(x):
        x = x.contiguous(memory_format=LAST)
        if name in ("nearest", "bilinear"):
            return F.interpolate(x, scale_factor=(side / 2, step), mode=name)
        if name == "average":
            return F.avg_pool2d(x, side, step, side // 2)
        both = F.max_pool2d(x, side, step, side // 2, return_indices=name == "places")
        if name == "largest":
            return both
        # what lies at each place: of values as good as equal any may be the largest
        return x.flatten(2).gather(2, both[1].flatten(2).long())

    return f"{name} of {side} x {side}, step {step}", shape, [], call


def shuffling(draw):
    """The same of an image made of several, by a transposed convolution or not."""
    side, size = draw.of(2, 2, 3, 4), [draw.of(draw.upto(40), 32) for _ in "hw"]
    c, o, n = draw.of(32, 40, 64), draw.of(32, 64), draw.upto(3)
    if draw.of(True, False, False):
        shape = (n, o * side**2, *size)
        return f"pixel_shuffle by {side}", shape, [], lambda x: F.pixel_shuffle(x, side)
    kernel = draw.upto(5)
    weights = [draw.normal(c, o, kernel, kernel) / (c * kernel**2) ** 0.5]
    if draw.of(True, False):
        weights.append(draw.normal(o))

    def call(x, w, b=None):
        return F.conv_transpose2d(x, w, b, side, 0, side - 1)

    said = f"conv_transpose {kernel}x{kernel}/{side} to {o}"
    return said, (n, c, *size), weights, call


def into(draw):
    """The same of calls that write a tensor they read, or a part of it: moved over
    itself, turned, or a map's out=. Each result is as if all was read first."""
    name = draw.of("down", "up", "across", "turned", "own", "half")
    rows = 2 * draw.upto(100)
    shape = (rows, rows if name == "turned" else draw.upto(200) + 1)
    by, half = draw.upto(min(shape) - 1), rows // 2

    def call(x, y):
        x = x * 1  # its own: the input is looked at afterwards
        for _ in range(3):
            of = x.clone() if x.device.type == "cpu" else x
            if name == "down":
                x[by:] = of[:-by]
            elif name == "up":
                x[:-by] = of[by:]
            elif name == "across":
                x[:, by:] = of[:, :-by]
            elif name == "turned":
                x.copy_(of.t())
            elif name == "own":
                torch.mul(x, y, out=x)
            else:
                torch.add(x[:half], x[half:], out=x[:half])
        return x

    return f"{name} by {by} into itself", shape, [draw.normal(*shape)], call


KINDS = {
    "product": product,
    "linear gradients": linear_gradients,
    "conv": convolution,
    "conv gradients": convolution_gradients,
    "attention": attention,
    "reduction": reduction,
    "running sum": running,
    "triangular solve": triangular,
    "topk": best,
    "norm": normalisation,
    "pool": pooling,
    "shuffle": shuffling,
    "into": into,
}


def norm(x):
    if x.dim() < 4 or x[0].numel() == 1:  # torch refuses a group of one value
        return F.layer_norm(x, x.shape[-1:])
    return F.group_norm(x, 1)


BEFORE = {
    "norm": norm,
    "silu": F.silu,
    "add": lambda x: x + 1,
    "concat": lambda x: torch.cat([x[:1], x[1:] * 2]) if len(x) > 1 else x * 1,
    "copy": lambda x: x.flip(0),
    "product": lambda x: x @ (torch.ones(x.shape[-1], x.shape[-1]).to(x) / 8),
}


class Call:
    """A drawn call on two inputs, each made by another command first."""

    def __init__(self, kind, draw):
        self.dtype = draw.of(*DTYPES)
        self.before = draw.of(*BEFORE)
        said, shape, weights, self.call = KINDS[kind](draw)
        self.said = f"{said} of {list(shape)} {self.dtype} after {self.before}"
        self.inputs = [draw.normal(*shape).to(self.dtype) for _ in "ab"]
        if len(shape) == 4 and kind in ("conv", "conv gradients", "norm"):
            self.inputs = [x.to(memory_format=LAST) for x in self.inputs]
        self.weights = [w.to(self.dtype) for w in weights]
        self.there = [x.to("tt") for x in self.inputs]
        self.held = [w.to("tt") for w in self.weights]
        self.came = {}  # what each input was after `before`, as the card had it

    def on_cpu(self, which):
        """After idle(): of the card's own operand, or a value near 0 that another
        rounding of `before` gives the other sign counts against the call. Contiguous:
        torch 2.15's CPU gradient of a 1 x 1 weight at stride 2 is wrong of others."""
        x = self.came[which].contiguous()
        return self.call(x.float(), *(w.float() for w in self.weights))

    def idle(self, which):
        x = BEFORE[self.before](self.there[which])
        komorebi_nn.synchronize()
        y = self.call(x, *self.held)
        komorebi_nn.synchronize()
        self.came[which] = x.cpu()
        return y.cpu()

    def busy(self, which):
        return self.call(BEFORE[self.before](self.there[which]), *self.held)


def apart(y, want):
    """How far `y` is from `want`, of the largest value there."""
    y, want = y.float(), want.float()
    return (y - want).abs().max() / want.abs().max().clamp(min=1e-3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cases", type=int, default=150)
    p.add_argument("--rounds", type=int, default=10, help="runs of a call on an input")
    p.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    p.add_argument("--seconds", type=float, default=90)
    p.add_argument("--held", action="store_true", help="calls join where they can")
    args = p.parse_args()
    komorebi_nn.hold_calls(args.held)
    farthest = dict.fromkeys(DTYPES, 0.0)
    began, runs, wrong = time.time(), collections.Counter(), collections.Counter()
    for seed in range(args.seed, args.seed + args.cases):
        draw = Draw(seed)
        kinds = [draw.of(*args.kinds) for _ in range(2)]
        calls = [Call(kind, draw) for kind in kinds]
        # Twice: the first call leaves copies of its weights, and on several cards the
        # next ones may then share the work another way, with another rounding.
        for _ in range(2):
            right = [[call.idle(which) for which in (0, 1)] for call in calls]
            for kind, call, both in zip(kinds, calls, right, strict=True):
                for which, got in enumerate(both):
                    want = call.on_cpu(which)
                    most = want.abs().max().clamp(min=1e-3)
                    away = (got.float() - want).abs().max() / most
                    if not away < DTYPES[call.dtype]:
                        wrong[f"{kind}, alone"] += 1
                        print(f"seed {seed}, alone: {call.said}: {away:.1e} away")
        held = [[y.to("tt") for y in both] for both in right]
        made = [
            (n, which, calls[n].busy(which))
            for _ in range(args.rounds)
            for which in (0, 1)
            for n in (0, 1)
        ]
        # Compared where they are: a read of each would leave the card idle.
        for n, call in enumerate(calls):
            runs[kinds[n]] += 2 * args.rounds
            mine = [(y, held[n][which]) for m, which, y in made if m == n]
            if args.held:
                far = torch.stack([apart(y, want) for y, want in mine]).cpu()
                farthest[call.dtype] = max(farthest[call.dtype], float(far.max()))
                away = ~(far < DTYPES[call.dtype])
            else:
                away = torch.stack([(y != want).any() for y, want in mine]).cpu()
            if away.any():
                wrong[kinds[n]] += int(away.sum())
                print(
                    f"seed {seed}: {int(away.sum())} of {len(away)} differ: "
                    f"{call.said}; in turns with {calls[1 - n].said}",
                    flush=True,
                )
        if time.time() - began > args.seconds:
            break
    print(f"{seed + 1 - args.seed} cases, runs {dict(runs)}, wrong {dict(wrong)}")
    if args.held:
        print(", ".join(f"{d}: at most {x:.1e} away" for d, x in farthest.items()))
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
