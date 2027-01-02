"""Random programs for the calls that eager holds back and gives joined with the next
(docs/internals/queue.md, "Calls held"): maps behind maps, behind products and behind
convolutions, casts behind norms, products and their gradients, sums that end a line, and
between them all that a held call could take a wrong value from: a
write in place to what it reads, a view of its result, memory given back and taken
again, a gradient, another thread, another precision, a compiled graph, an error.

    python tests/queue/held_in_torch.py [--cards 2] [--programs 1000] [--seed 1]
        [--seconds 100] [--memory 256 [--filled]]

--memory: MB of each card, so that little is free. --filled: what is free holds NaN when
a program begins (komorebi_nn.poison() would keep no call, so nothing would be held).

Each program runs on the CPU in float64, then on the cards with holding off and three
times with it on (a call is kept at its second time). A few programs are far from the
CPU with holding off too: terms that cancel in bf16. They are counted. With holding on
a value may be twice as far as with it off, or as far as FAR. Over several cards no call is kept and none is held. A line begins as soon as one call
can be held, in every fourth program as it does for a user. Exits 1 where a value is
wrong, where nothing was held or joined, or where a result's address was asked for while
its call was held."""

import argparse
import contextlib
import math
import os
import queue
import random
import re
import sys
import threading
import time
from collections import Counter

import torch
import torch.nn.functional as F

import komorebi_nn
from komorebi_nn import _C

HALF, FULL = torch.bfloat16, torch.float32
BATCH, LENGTHS, WIDTHS, CHANNELS = 4, (32, 40), (64, 96), (32, 64)
# The largest error against the largest value: the cards' products are of a bf16.
FAR = 0.1


class Elsewhere:
    """One more thread, which runs what it is given."""

    def __init__(self):
        self.asked, self.made = queue.Queue(), queue.Queue()
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            f = self.asked.get()
            try:
                self.made.put((f(), None))
            except Exception as error:
                self.made.put((None, error))
            del f  # what it holds on to would be held until the next

    def begin(self, f):
        self.asked.put(f)

    def end(self):
        made, error = self.made.get()
        if error:
            raise error
        return made


THREAD = Elsewhere()


def swish(x, y):
    return F.silu(x + y) * y


GRAPH = torch.compile(swish, backend="tt", dynamic=False)


class Names(dict):
    """What a program's lines see: its tensors, and these."""

    def __init__(self, device, seed):
        super().__init__(F=F, torch=torch, FULL=FULL, HALF=HALF)
        self.device, self.seed, self.seen = device, seed, []
        self.cards = device != "cpu"
        for name in ("new", "look", "apart", "both", "gradient", "fine", "calm"):
            self[name] = getattr(self, name)
        self["fails"], self["swish"] = self.fails, GRAPH if self.cards else swish
        if not self.cards:
            self["HALF"] = self["FULL"] = torch.float64

    def new(self, sizes, number, dtype, scale=1.0):
        make = torch.Generator().manual_seed(self.seed * 1000 + number)
        values = torch.randn(sizes, generator=make) * scale
        made = values.to(HALF if dtype is HALF else FULL).to(
            self.device, dtype if self.cards else torch.float64
        )
        if self.cards and len(sizes) == 4 and number % 4:
            # as a convolution takes it and makes it: else it is two commands
            return made.to(memory_format=torch.channels_last)
        return made

    def look(self, x):
        self.seen.append(x.detach().cpu().double().clone())

    def apart(self, f):
        THREAD.begin(f)
        return THREAD.end()

    def both(self, f, g):
        """Two threads at once."""
        THREAD.begin(f)
        try:
            mine = g()
        finally:
            other = THREAD.end()
        return other, mine

    def gradient(self, f, *given):
        given = [x.detach().requires_grad_() for x in given]
        made = f(*given)
        made.backward(made.detach() * 0.1)
        return [x.grad for x in given]

    def fine(self, **how):
        return komorebi_nn.numerics(**how) if self.cards else contextlib.nullcontext()

    def calm(self, way):
        if self.cards:
            if way == 0:
                torch.tt.synchronize()
            elif way == 1:
                torch.tt.memory_allocated()
            else:
                event = torch.tt.Event()
                event.record()
                event.wait()

    def fails(self, x):
        try:
            torch.add(x, x.new_zeros(7, 1, 3, 5))
        except RuntimeError:
            return
        raise AssertionError("an addition of sizes that do not fit did not raise")


class Program:
    """Lines of Python over named tensors, and what the CPU makes of them."""

    def __init__(self, seed, length=16):
        self.draw, self.seed, self.count = random.Random(seed), seed, 0
        self.names = Names("cpu", seed)
        self.lines, self.about = [], {}  # name: (sizes, dtype's name)
        self.kinds = Counter()
        for _ in range(3):
            self.add(*self.fresh(self.sequence()))
        self.add(*self.fresh(self.image()))
        while self.count < length:
            self.step()
        self.last = {name: self.names[name].detach().clone() for name in self.about}
        self.code = [compile(line, line, "exec") for line in self.lines]

    # ---- drawing ----

    def pick(self, *some):
        return self.draw.choice(some)

    def sequence(self):
        return (BATCH, self.pick(*LENGTHS), self.pick(*WIDTHS))

    def image(self):
        return (BATCH, self.pick(*CHANNELS), 16, 16)

    def number(self):
        self.count += 1
        return self.count

    def fresh(self, sizes, dtype=None, scale=1.0):
        k, dtype = self.number(), dtype or self.pick("HALF", "HALF", "FULL")
        text = f"new({tuple(sizes)}, {k}, {dtype}, {scale:.4f})"
        return f"v{k}", text, (tuple(sizes), dtype)

    def weight(self, *sizes, dtype):
        """A weight that is there, or a new one."""
        there = [
            name
            for name, about in self.about.items()
            if name[0] == "w" and about == (sizes, dtype)
        ]
        if there and self.draw.random() < 0.8:
            return self.draw.choice(there)
        k = self.number()
        scale = 1 / math.sqrt(math.prod(sizes[1:])) if len(sizes) > 1 else 1
        text = f"new({sizes}, {k}, {dtype}, {scale:.4f})"
        self.add(f"w{k}", text, (sizes, dtype))
        return f"w{k}"

    def one(self, *like, dtype=None):
        """A name among the values, of these sizes and dtype; None: there is none."""
        fits = [
            name
            for name, about in self.about.items()
            if name[0] == "v"
            and (not like or about[0] in like)
            and dtype in (None, about[1])
        ]
        return self.draw.choice(fits) if fits else None

    def add(self, name, text, about):
        self.run(f"{name} = {text}")
        self.about[name] = about
        size = float(self.names[name].abs().max())
        if size > 8:  # so that none outgrows the others
            self.run(f"{name} = {name} * {4 / size:.3g}")
        elif size < 0.05:  # terms that cancel: what is left is their rounding
            self.run(f"{name} = {name} + 0.5")

    def run(self, line):
        exec(line, self.names)
        self.lines.append(line)

    def target(self):
        """A new name, or one whose tensor goes."""
        there = self.one()
        if self.draw.random() < 0.5 and there:
            return there
        return f"v{self.number()}"

    # ---- expressions: (text, its dtype) of a name's sizes ----

    def maps(self, text, count):
        for _ in range(count):
            text = self.pick(
                f"F.silu({text})",
                f"F.gelu({text})",
                f"F.relu({text})",
                f"torch.tanh({text})",
                f"torch.sigmoid({text})",
                f"({text} * 1.5)",
                f"({text} + 1)",
                f"(-{text})",
                f"{text}.abs()",
            )
        return text

    def beside(self, text, sizes):
        """Joined with another value of its sizes, or one that is broadcast to them."""
        other = self.one(sizes)
        if other is None or self.draw.random() < 0.3:
            few = self.pick(sizes[-1:], (sizes[0],) + (1,) * (len(sizes) - 1))
            name, made, about = self.fresh(few)
            self.add(name, made, about)
            other = name
        dtype = self.about[other][1]
        text = self.pick(
            f"{text} + {other}",
            f"{other} + {text}",
            f"{text} * {other}",
            f"{other} - {text}",
            f"{other} + 0.3 * {text}",
        )
        return f"({text})", dtype

    def product(self, name):
        """(text, sizes, dtype) of a product of it."""
        sizes, dtype = self.about[name]
        if len(sizes) == 4:
            out, taps = self.pick(*CHANNELS), self.pick(1, 3)
            w = self.weight(out, sizes[1], taps, taps, dtype=dtype)
            bias = self.pick("None", self.weight(out, dtype=dtype))
            text = f"F.conv2d({name}, {w}, {bias}, padding={taps // 2})"
            return text, (sizes[0], out, *sizes[2:]), dtype
        out = self.pick(*WIDTHS)
        made = (*sizes[:-1], out)
        w = self.weight(out, sizes[-1], dtype=dtype)
        bias = self.weight(out, dtype=dtype)
        text = self.pick(
            f"F.linear({name}, {w})",
            f"F.linear({name}, {w}, {bias})",
            f"({name} @ {w}.T)",
        )
        if self.draw.random() < 0.2:
            v = self.weight(out, sizes[-1], dtype=dtype)
            text = f"({self.maps(text, 1)} * F.linear({name}, {v}))"
        return text, made, dtype

    def chain(self, name):
        """(text, sizes, dtype) of calls of which each reads the one before."""
        sizes, dtype = self.about[name]
        text = name
        if self.draw.random() < 0.6:
            text, sizes, dtype = self.product(name)
        text = self.maps(text, self.draw.randrange(3))
        if self.draw.random() < 0.6:
            text, other = self.beside(text, sizes)
            dtype = "FULL" if "FULL" in (dtype, other) else "HALF"
        text = self.maps(text, self.draw.randrange(2))
        return (self.maps(text, 1) if text == name else text), sizes, dtype

    # ---- steps ----

    def step(self):
        kind = self.draw.choice(STEPS)
        x = self.one()
        if x is None:
            return self.add(*self.fresh(self.sequence()))
        before = len(self.lines)
        with contextlib.suppress(RuntimeError, IndexError, AssertionError):
            kind(self, x, *self.about[x])  # torch refuses it before it does anything
        self.kinds[kind.__name__] += len(self.lines) > before
        return None

    def chained(self, x, sizes, dtype):
        text, sizes, dtype = self.chain(x)
        self.add(self.target(), text, (sizes, dtype))

    def parted(self, x, sizes, dtype):
        """Two calls of a chain with a name between that stays, or goes at once."""
        k = self.number()
        text, sizes, dtype = self.chain(x)
        self.add(f"v{k}", text, (sizes, dtype))
        text, other = self.beside(self.maps(f"v{k}", 1), sizes)
        dtype = "FULL" if "FULL" in (dtype, other) else "HALF"
        self.add(self.target(), text, (sizes, dtype))
        if self.draw.random() < 0.5 and f"v{k}" in self.about:
            self.gone(f"v{k}")

    def gone(self, x, *_):
        self.run(f"del {x}")
        del self.about[x]

    def renewed(self, x, sizes, dtype):
        """Its memory is given back and taken again."""
        self.gone(x)
        self.add(*self.fresh(sizes, dtype))

    def written(self, x, sizes, dtype):
        """In place, perhaps to what a held call reads or makes."""
        if not (other := self.beyond(x, sizes)):
            return
        third = self.beyond(x, sizes)
        a = self.draw.randrange(len(sizes))
        part = f"{x}.narrow({a}, 1, {sizes[a] - 2})"
        self.run(
            self.pick(
                f"{x}.add_({other})",
                f"{x}.mul_(0.5)",
                f"{x}.copy_({other})",
                f"{x}.lerp_({other}.to({dtype}), 0.3)",
                f"{x}.addcmul_({other}, {third}, value=0.1)",
                f"{x}.neg_()",
                f"{part}.mul_(0.5)",
                f"{part}.copy_({other}.narrow({a}, 0, {sizes[a] - 2}))",
                f"{x}[:, 1] = 2.0",
                f"{x}[1:3] = {other}[:2]",
                f"torch.add({other}, {third}, out={x})"
                if self.about[other][1] == self.about[third][1] == dtype
                else f"{x}.zero_()",
                f"{x}.data = {other} * 0.5"
                if self.about[other][1] == dtype
                else f"{x}.fill_(0.5)",
            )
        )
        self.bounded(x)

    def beyond(self, x, sizes):
        """A value of these sizes in another storage than x's; None: there is none."""
        mine = self.names[x].untyped_storage().data_ptr()
        fits = [
            name
            for name, about in self.about.items()
            if name[0] == "v"
            and about[0] == sizes
            and self.names[name].untyped_storage().data_ptr() != mine
        ]
        return self.draw.choice(fits) if fits else None

    def bounded(self, x):
        """Scales it in place: its views see it too."""
        if (size := float(self.names[x].abs().max())) > 8:
            self.run(f"{x}.mul_({4 / size:.3g})")

    def learned(self, x, sizes, dtype):
        """A weight is written between two products of it."""
        w = self.pick(*(name for name in self.about if name[0] == "w"), None)
        if w is None:
            return
        self.chained(x, sizes, dtype)
        self.run(f"{w}.mul_(0.9)")
        x = self.one()
        self.chained(x, *self.about[x])

    def viewed(self, x, sizes, dtype):
        """A view, which its storage's writes and its own go through."""
        if len(sizes) == 3:
            text, like = self.pick(
                (f"{x}.transpose(0, 1)", (sizes[1], sizes[0], sizes[2])),
                (f"{x}[:, :32]", (sizes[0], 32, sizes[2])),
                (f"{x}[..., -64:]", (*sizes[:2], 64)),
                (f"{x}.flatten(0, 1)", (sizes[0] * sizes[1], sizes[2])),
                (f"{x}.detach()", sizes),
            )
        elif len(sizes) == 2:
            text, like = f"{x}.view({BATCH}, -1, {sizes[1]})", (
                (BATCH, sizes[0] // BATCH, sizes[1])
            )
        else:
            text, like = f"{x}[:, :32]", (sizes[0], 32, *sizes[2:])
        k = self.number()
        self.run(f"v{k} = {text}")
        self.about[f"v{k}"] = (like, dtype)
        other = self.beyond(x, like) or self.weight(like[-1], dtype=dtype)
        self.run(
            self.pick(
                f"v{k}.add_({other})", f"v{k}.mul_(0.5)", f"{x}.add_(1)", f"{x}.neg_()"
            )
        )
        self.bounded(x)

    def looked(self, x, *_):
        self.run(f"look({x})")

    def reduced(self, x, sizes, dtype):
        a = self.draw.randrange(len(sizes))
        y, end = self.maps(x, 1), self.pick("sum", "mean", "amax")
        text = f"{x} + 0.1 * {y}.{end}({a}, keepdim=True)"
        self.add(self.target(), text, (sizes, dtype))

    def normed(self, x, sizes, dtype):
        text = self.pick(
            f"F.layer_norm({x}, {sizes[-1:]})",
            f"F.group_norm({x}, {2 if sizes[1] % 2 == 0 else 1})",
            f"{x}.softmax(-1)",
        )
        self.add(self.target(), self.maps(text, 1), (sizes, dtype))

    def cast(self, x, sizes, dtype):
        other = "FULL" if dtype == "HALF" else "HALF"
        text, sizes, _ = self.chain(x)
        text = self.maps(f"({text}).to({other})", self.draw.randrange(2))
        self.add(self.target(), text, (sizes, other))

    def gathered(self, x, sizes, dtype):
        a = self.draw.randrange(len(sizes))
        half = sizes[a] // 2
        text = f"torch.cat([{x}.narrow({a}, {half}, {sizes[a] - half}), "
        text += f"{x}.narrow({a}, 0, {half})], {a})"
        self.add(self.target(), text, (sizes, dtype))

    def differentiated(self, x, sizes, dtype):
        """The gradients of a chain: its saved values are held calls' results."""
        text, *_ = self.chain(x)
        # smooth ones: at a kink a rounding turns a sign, and a product spreads it
        text = text.replace("F.relu(", "F.silu(").replace(".abs()", ".sin()")
        used = set(re.findall(r"\bw\d+", text))
        whose = [x, *sorted(used)]
        names = ", ".join(whose)
        k = self.number()
        new = [f"v{k}_{i}" for i in range(len(whose))]
        self.run(f"{', '.join(new)}, = gradient(lambda {names}: {text}, {names})")
        for name, of in zip(new, whose, strict=True):
            if self.names[name] is None:  # it is not in the chain
                self.run(f"del {name}")
                continue
            self.about[name] = self.about[of]
            self.bounded(name)

    def trained(self, x, sizes, dtype):
        """A linear as under autocast, its weights and norm in float32: casts behind the
        norm, behind the product and behind the gradients."""
        n, m = sizes[-1], self.pick(*WIDTHS)
        given = [x, self.weight(m, n, dtype="FULL")]
        if self.draw.random() < 0.7:
            given.append(self.weight(m, dtype="FULL"))
        y = self.pick("{}.to(FULL)", "F.layer_norm({}.to(FULL), {})", "{}")
        casts = [y.format(x, sizes[-1:]), *given[1:]]
        y = f"F.linear({', '.join(f'{one}.to(HALF)' for one in casts)})"
        y = self.maps(y, self.draw.randrange(2))
        y = y.replace("F.relu(", "F.silu(").replace(".abs()", ".sin()")
        if self.draw.random() < 0.7:
            y = f"({y}).to(FULL)"
        names = ", ".join(given)
        k = self.number()
        new = [f"v{k}_{i}" for i in range(len(given))]
        self.run(f"{', '.join(new)}, = gradient(lambda {names}: {y}, {names})")
        for name, of in zip(new, given, strict=True):
            self.about[name] = self.about[of]
            self.bounded(name)
        self.add(f"v{self.number()}", y, ((*sizes[:-1], m), "FULL" if y.endswith(".to(FULL)") else "HALF"))

    def gated(self, x, sizes, dtype):
        """x + gate * linear, a gate for each matrix or for all."""
        n = sizes[-1]
        w, lead = self.weight(n, n, dtype="HALF"), self.pick(sizes[0], 1)
        g = self.number()
        self.add(f"g{g}", f"new({(lead, n)}, {g}, HALF, 1.0)", ((lead, n), "HALF"))
        gate = f"g{g}" + "[:, None]" * (len(sizes) == 3) + "[:, None, None]" * (len(sizes) == 4)
        y = f"F.linear({x}.to(HALF), {w})"
        self.add(self.target(), f"{x} + {gate} * {y}", (sizes, dtype))

    def ended(self, *_):
        """An activation behind a group norm."""
        x = self.one(*((BATCH, c, 16, 16) for c in CHANNELS))
        if x is None:
            return self.add(*self.fresh(self.image()))
        end = self.pick("F.silu", "F.gelu", "F.relu", "torch.tanh")
        text = f"{end}(F.group_norm({x}, {self.pick(1, 8, 32)}))"
        return self.add(self.target(), text, self.about[x])

    def folded(self, x, sizes, dtype):
        """A sum or a mean, which ends a line."""
        text, sizes, dtype = self.chain(x)
        end = self.pick("sum(-1, keepdim=True) * 0.05", "mean(1, keepdim=True)", "mean()")
        self.add(self.target(), f"{x}.to({dtype}) + ({text}).{end}", (self.about[x][0], dtype))

    def elsewhere(self, x, sizes, dtype):
        text, sizes, dtype = self.chain(x)
        self.add(self.target(), f"apart(lambda: {text})", (sizes, dtype))

    def at_once(self, x, *_):
        """Two threads at once, which may read the same values."""
        y = self.one()
        one, other = self.chain(x), self.chain(y)
        k = self.number()
        self.run(f"v{k}_a, v{k}_b = both(lambda: {one[0]}, lambda: {other[0]})")
        for name, (_, *about) in ((f"v{k}_a", one), (f"v{k}_b", other)):
            self.about[name] = tuple(about)
            self.bounded(name)

    def exact(self, x, sizes, dtype):
        """Under another precision, in the middle of what is held."""
        text, sizes, dtype = self.chain(x)
        how = self.pick("fidelity='HiFi4'", "fidelity='LoFi'", "strict=True")
        if "LoFi" in how:  # of 5 bits a product: only that it changes is asked
            how = "fidelity='HiFi3'"
        k = self.number()
        self.run(f"with fine({how}): v{k} = {text}")
        self.about[f"v{k}"] = (sizes, dtype)
        self.bounded(f"v{k}")

    def compiled(self, x, sizes, dtype):
        y = self.one(sizes, dtype=dtype)
        if len(sizes) == 3 and sizes[0] == BATCH and sizes[1] in LENGTHS:
            self.add(self.target(), f"swish({x}, {y})", (sizes, dtype))

    def calmed(self, *_):
        self.run(f"calm({self.draw.randrange(3)})")

    def failed(self, x, *_):
        self.run(f"fails({x})")

    # ---- running ----

    def given(self, device, held):
        """(how far its values are from the CPU's, where), the farthest."""
        names = Names(device, self.seed)
        before = _C.hold_calls(held)
        try:
            for code in self.code:
                exec(code, names)
            seen = names.seen + [names[name].detach().cpu() for name in self.last]
        finally:
            _C.hold_calls(before)
        right = self.names.seen + list(self.last.values())
        where = [f"look {k}" for k in range(len(names.seen))] + list(self.last)
        return max(
            (far(a, b), name) for a, b, name in zip(seen, right, where, strict=True)
        )


P = Program
STEPS = [P.chained] * 8 + [P.parted] * 6 + [P.written] * 4 + [P.viewed] * 2
STEPS += [P.gone, P.renewed, P.learned, P.looked, P.reduced, P.normed, P.cast]
STEPS += [P.gathered, P.differentiated, P.differentiated, P.elsewhere, P.at_once]
STEPS += [P.trained] * 3 + [P.gated, P.ended, P.folded] * 2
STEPS += [P.exact, P.compiled, P.calmed, P.failed]


def far(got, right):
    """The third largest error of many against the largest value: one element may fall on the
    other side of a relu's kink, a wrong call is a tile at least. Infinite: a NaN."""
    if got.shape != right.shape:
        return math.inf
    errors = (got.double() - right).abs().flatten()
    if not errors.isfinite().all():
        return math.inf
    few = 3 if errors.numel() > 1000 else 1
    return float(errors.topk(few).values[-1]) / max(float(right.abs().max()), 0.05)


def fill(megabytes):
    """Gives back memory that holds NaN: so much of it, or all that is free."""
    held = []
    with contextlib.suppress(torch.OutOfMemoryError):
        for _ in range(megabytes):
            held.append(torch.full((1 << 18,), math.nan, device="tt"))
    torch.tt.synchronize()
    del held


def check(first, count, seconds=math.inf, filled=0):
    """(programs run, what is wrong, the farthest right value of each way, how many are
    far with holding off, kinds). filled: so many MB hold NaN before each run."""
    begun, wrong, ran, rough = time.monotonic(), [], 0, 0
    worst, kinds = {False: 0.0, True: 0.0}, Counter()
    for seed in range(first, first + count):
        if time.monotonic() - begun > seconds:
            break
        program = Program(seed)
        kinds += program.kinds
        ran += 1
        before = _C.hold_behind(*((8, 2) if seed % 4 == 0 else (0, 0)))
        bound = FAR
        try:
            for turn, held in enumerate((False, True, True, True)):
                try:
                    fill(filled)
                    error, where = program.given("tt", held)
                except Exception as problem:
                    error, where = math.inf, f"{type(problem).__name__}: {problem}"
                if not held and error < math.inf:
                    bound, rough = max(FAR, 2 * error), rough + (error > FAR)
                if not error <= bound:
                    wrong.append((seed, held, turn, error, where, program.lines))
                    break
                if bound == FAR:
                    worst[held] = max(worst[held], error)
        finally:
            _C.hold_behind(*before)
    return ran, wrong, worst, rough, kinds


def rounds():
    """Whether a cast there and back rounds, as a map after another and before one."""
    x = torch.randn(64, 96)
    there, before = x.to("tt"), _C.hold_behind(0, 0)
    try:
        for _ in range(4):
            got = [there.to(HALF).to(FULL), there - (there * 1.0).to(HALF).to(FULL)]
            right = [x.to(HALF).to(FULL), x - x.to(HALF).to(FULL)]
            if not all(torch.equal(a.cpu(), b) for a, b in zip(got, right)):
                return False
    finally:
        _C.hold_behind(*before)
    return True


def main():
    ask = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ask.add_argument("--cards", type=int, default=1)
    ask.add_argument("--split-from", type=int, default=16)
    ask.add_argument("--programs", type=int, default=1000)
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--seconds", type=float, default=100)
    ask.add_argument("--memory", type=int, help="MB of each card")
    ask.add_argument("--filled", action="store_true", help="free memory holds NaN")
    asked = ask.parse_args()
    if asked.filled and not asked.memory:
        ask.error("--filled needs --memory")
    given = os.environ.get("TT_VISIBLE_DEVICES", "0,1").split(",")
    komorebi_nn.mesh(
        [int(card) for card in given][: asked.cards],
        split_from=asked.split_from,
        memory=asked.memory and asked.memory << 20,
    )
    ran, wrong, worst, rough, kinds = check(
        asked.seed,
        asked.programs,
        asked.seconds,
        asked.filled and asked.memory * 3 // 4,
    )
    for seed, held, turn, error, where, lines in wrong[:4]:
        print(f"seed {seed}, holding {held}, run {turn}: {error:.2g} off at {where}")
        print("    " + "\n    ".join(lines))
    for seed, held, turn, error, where, _ in wrong[4:40]:
        print(f"seed {seed}, holding {held}, run {turn}: {error:.2g} off at {where[:99]}")
    if not (cast := rounds()):
        print("WRONG: a cast to bf16 and back does not round")
    counts = dict(_C.kept_calls())
    print(f"{ran} programs, {len(wrong)} wrong, {rough} far without holding; steps {dict(kinds)}")
    print(f"farthest from the CPU, off {worst[False]:.3f}, on {worst[True]:.3f}; {counts}")
    komorebi_nn.close()
    held = asked.cards > 1 or (counts["held"] and counts["joined"])
    return bool(wrong) or not cast or not held or counts["asked late"] != 0


if __name__ == "__main__":
    sys.exit(main())
