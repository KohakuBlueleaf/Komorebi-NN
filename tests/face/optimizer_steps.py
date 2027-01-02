"""Ten steps of every fused optimizer in which something changes between two steps, on
any device: test_optimizers.py holds them against torch's CPU and, on a card that
computes nothing, the kept calls' commands against the planned ones:

    python tests/face/optimizer_steps.py [--cards 2] [--first 0] [--seconds 45]

(on cards; two keep no calls, nor does the host device)."""

import argparse
import itertools
import os
import random
import sys
import time

import torch
from torch import nn

OPTIM = torch.optim
KINDS = {
    "adam": (OPTIM.Adam, {"lr": 0.05}),
    "adam_most": (OPTIM.Adam, {"lr": 0.05, "amsgrad": True, "weight_decay": 0.1}),
    "adamw": (OPTIM.AdamW, {"lr": 0.05, "weight_decay": 0.1}),
    "adamw_up": (OPTIM.AdamW, {"lr": 0.05, "maximize": True}),
    "sgd": (OPTIM.SGD, {"lr": 0.05}),
    "sgd_momentum": (OPTIM.SGD, {"lr": 0.05, "momentum": 0.9, "dampening": 0.1}),
    "sgd_nesterov": (
        OPTIM.SGD,
        {"lr": 0.05, "momentum": 0.9, "nesterov": True, "weight_decay": 0.1},
    ),
    "adagrad": (OPTIM.Adagrad, {"lr": 0.05, "lr_decay": 0.1, "weight_decay": 0.1}),
}
SIZES = [(48, 40), (33, 70), (70,), (1,), (8, 3, 3, 3), (48, 40), (40, 48)]
STEPS = 10


class Stays(torch.Tensor):
    """A tensor of the host that an optimizer does not bring to the weights' device."""

    def to(self, *_, **__):
        return self


class Run:
    """The weights, their optimizer, and what may happen to them before a step."""

    def __init__(self, kind, device, dtype, seed, scaled):
        self.scaled = scaled
        self.device, self.dtype, self.kind = device, dtype, kind
        self.numbers = torch.Generator().manual_seed(seed)
        self.weights = [self.weight(size) for size in SIZES]
        make, how = KINDS[kind]
        self.optimizer = make(self.weights, fused=True, **how)
        self.quiet, self.skips, self.kept, self.left = set(), False, [], []

    def random(self, size):
        made = torch.randn(size, generator=self.numbers).to(self.dtype)
        return made.to(self.device)

    def weight(self, size):
        return nn.Parameter(self.random(size))

    def states(self, k):
        """The tensors of weight `k`'s state that have its size."""
        state, size = self.optimizer.state[self.weights[k]], self.weights[k].shape
        return {n: s for n, s in state.items() if torch.is_tensor(s) and s.dim()}, size

    def set_state(self, k, name, value):
        self.optimizer.state[self.weights[k]][name] = value

    # ---- what happens ----

    def nothing(self):
        pass

    def tied(self):
        """A weight used twice: its gradient is a sum, made by autograd."""
        w, x = self.weights[0], self.random((16, 48))
        w.grad = None
        y = ((x @ w) @ w.mT).float()
        (y.square().mean() * 0.001).backward()

    def one_gradient(self):
        """Two weights, one gradient: divided by the scale once for each of them."""
        self.weights[5].grad = self.weights[0].grad

    def states_of_one_memory(self):
        """States that are views of one tensor, as a flattening wrapper has them."""
        for name in self.states(0)[0]:
            both = [self.states(k)[0][name] for k in (0, 5)]
            flat = torch.stack(both)
            self.set_state(0, name, flat[0])
            self.set_state(5, name, flat[1])

    def one_state(self):
        """Two weights whose states are the same tensors: a step writes them twice."""
        for name, state in self.states(0)[0].items():
            self.set_state(5, name, state)

    def second_holder(self):
        """A clone of a weight, of its gradient and of its state, which shares their
        memory until one is written, is kept and must not change."""
        some = [self.weights[1], self.weights[1].grad, *self.states(1)[0].values()]
        self.kept += [t.detach().clone() for t in some]

    def weight_laid_anew(self):
        w = self.weights[1]
        w.data = w.data.mT.clone().mT

    def state_laid_anew(self):
        for name, state in self.states(1)[0].items():
            self.set_state(1, name, state.mT.clone().mT)

    def loaded(self):
        """The states as a checkpoint gives them back: copies."""
        self.optimizer.load_state_dict(self.optimizer.state_dict())

    def infinite(self):
        """A gradient scaler has seen an infinite gradient: nothing may be written."""
        self.skips = True

    def rate(self):
        for group in self.optimizer.param_groups:
            group["lr"] *= 0.7

    def group(self):
        """One more weight, in a group of its own at a rate and a decay of its own."""
        self.weights.append(self.weight((20, 33)))
        more = {"params": [self.weights[-1]], "lr": 0.01, "weight_decay": 0.3}
        self.optimizer.add_param_group(more)

    def no_gradient(self):
        """Some weights have none in this step and have one again in the next."""
        self.quiet = {0, 2, 4}

    def written(self):
        """The script writes a weight itself."""
        with torch.no_grad():
            self.weights[6][3:9].mul_(0.5)

    # ---- a step ----

    def step(self, *happens):
        self.quiet, self.skips = set(), False
        for w in self.weights:
            w.grad = self.random(w.shape)
        for name in happens:
            getattr(self, name)()
        for k in self.quiet:
            self.weights[k].grad = None
        if self.scaled:
            numbers = torch.tensor([2.0, float(self.skips)])
            if self.scaled == "host":
                numbers = numbers.as_subclass(Stays)
            else:
                numbers = numbers.to(self.device)
            self.optimizer.grad_scale, self.optimizer.found_inf = numbers
        if self.scaled or not self.skips:
            self.optimizer.step()
        self.left += [w.grad.clone() for w in self.weights if w.grad is not None]

    def seen(self):
        """All weights, states and kept clones, and the gradients each step has left."""
        states = [s for w in self.weights for s in self.optimizer.state[w].values()]
        states = [s for s in states if torch.is_tensor(s)]
        return [t.detach() for t in (*self.weights, *states, *self.kept, *self.left)]


EVENTS = [
    name
    for name, what in vars(Run).items()
    if callable(what)
    and name not in ("random", "weight", "states", "set_state", "step", "seen")
    and not name.startswith("_")
]
# None of them says what a step does whose states two weights share: not among others.
MIXED = [name for name in EVENTS if name not in ("nothing", "one_state")]


def plan_of(case):
    """What happens before each step: an event's name, thrice, or a mix's number."""
    if isinstance(case, str):
        return [(case,) if step in (2, 5, 6) else () for step in range(STEPS)]
    draw = random.Random(case)
    return [()] + [
        tuple(draw.sample(MIXED, draw.choice((0, 0, 1, 1, 2, 3))))
        for _ in range(STEPS - 1)
    ]


def run(kind, case, device, dtype=torch.float32, scaled=True):
    """What is left after the steps. scaled: as by a gradient scaler, whose numbers the
    host reads; "host": from its own memory, for a card that gives nothing back."""
    ran = Run(kind, device, dtype, 1, scaled)
    for happens in plan_of(case):
        ran.step(*happens)
    return ran.seen()


def main():
    import komorebi_nn  # noqa: PLC0415
    from komorebi_nn import _C  # noqa: PLC0415

    ask = argparse.ArgumentParser()
    ask.add_argument("--cards", type=int, default=1)
    ask.add_argument("--mixes", type=int, default=12)
    ask.add_argument("--first", type=int, default=0, help="where a run left off")
    ask.add_argument("--seconds", type=float, default=45)
    asked = ask.parse_args()
    given = os.environ.get("TT_VISIBLE_DEVICES", "0,1").split(",")
    komorebi_nn.mesh([int(card) for card in given][: asked.cards], split_from=16)
    _C.hold_calls(False)  # joined calls may differ in the last bits
    keeps = asked.cards == 1 and os.environ.get("KOMOREBI_NN_DEVICE") != "host"
    dtypes = torch.float32, torch.bfloat16
    runs = [*itertools.product((*EVENTS, *range(asked.mixes)), KINDS, dtypes)]
    wrong, at, began = 0, asked.first, time.monotonic()
    while at < len(runs) and time.monotonic() - began < asked.seconds:
        case, kind, dtype = runs[at]
        seen, given = {}, {}
        for mode in ("off", "on"):
            before = _C.keep_calls(mode)
            given[mode] = -dict(_C.kept_calls())["given"]
            seen[mode] = [t.cpu() for t in run(kind, case, "tt", dtype)]
            given[mode] += dict(_C.kept_calls())["given"]
            _C.keep_calls(before)
        alike = all(map(torch.equal, seen["off"], seen["on"]))
        right = dtype != torch.float32 or all(
            torch.allclose(a, b, 1e-3, 1e-4)
            for a, b in zip(seen["on"], run(kind, case, "cpu"), strict=True)
        )
        if not (alike and right and (given["on"] > 0) == keeps):
            wrong += 1
            print("WRONG", case, kind, dtype, alike, right, given, plan_of(case))
        at += 1
    left = f"; go on with --first {at}" if at < len(runs) else ""
    print(f"runs {asked.first} to {at - 1} of {len(runs)}, {wrong} wrong{left}")
    komorebi_nn.close()
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
