"""Kernels of a user's own (komorebi_nn.kernel) on a card or on two: a thread's class in
more shapes than their room is given here, so that they take each other's place, a
handler's class, a formula, and their gradients, while a second Python thread computes
with the device's own operators and a third calls the same kernels. Every result must
be, bit for bit, the one the call gave with nothing beside it, and that one near the
CPU's; of the device's own operators near it, for calls given together round less often.

    KOMOREBI_NN_CARDS=2 kmr prebuild --cards 0,1 tests/kernels/own_on_card.py
    KOMOREBI_NN_CARDS=2 python tests/kernels/own_on_card.py   # one card: 1, --cards 0
"""

import argparse
import sys
import threading
import time

import komorebi as km
import torch
import torch.nn.functional as F

import komorebi_nn
from komorebi_nn import own

ROOM = 256 << 10  # of every bank; a load takes what holds some 14 of these programs
SHAPES = [
    (64, 64, 64),
    (320, 256, 192),
    (320, 320, 320),
    (1024, 512, 640),
    (32, 32, 288),
    (96, 160, 64),
    (64, 512, 96),
    (256, 128, 512),
]  # rows, inner, columns; each needs its two gradients' too


class MatMul(km.Program):
    """y = x w."""

    K = km.constant()
    x: km.Tensor
    w: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        """A tile of y."""
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = total


class Gate(km.Program):
    """y = silu(h) * g."""

    @km.handler
    def gate(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        """A core's part of it."""
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            out.push(km.silu(a) * b)


class RowNorm(km.Program):
    """y = x / sqrt(mean(x^2) + 1e-6) over the rows of x."""

    WIDE = km.constant()  # tiles of a row

    @km.tile_function
    def norm(row, columns, eps=1e-6):
        """A row of tiles; it takes the whole Dst register, the others here half."""
        mean = km.reduce_sum(row * row, exact=True) * (1 / columns)
        return row * km.rsqrt(mean + eps).col()

    @km.handler
    def rows(self, x: km.Tensor, y: km.Tensor, count: int):
        """A core's rows of tiles."""
        last = (self.rank + 1) * count // self.size
        for r in range(self.rank * count // self.size, last):
            results = y.tiles[r : r + 1, 0 : self.WIDE]
            out = km.Stream(results, write=True, block=self.WIDE)
            tiles = x.tiles[r : r + 1, 0 : self.WIDE]
            for row in km.Stream(tiles, block=self.WIDE, row=self.WIDE):
                out.push(self.norm(row, 32 * self.WIDE))


matmul = komorebi_nn.kernel(
    MatMul,
    y=lambda x, w: (x.shape[0], w.shape[1]),
    K=lambda x, w: x.shape[1] // 32,
    grad=lambda d, x, w: (matmul(d, w.T), matmul(x.T, d)),
)
gate = komorebi_nn.kernel(Gate, y=lambda h, g: h.shape)
norm = komorebi_nn.kernel(
    RowNorm,
    y=lambda x: x.shape,
    WIDE=lambda x: x.shape[1] // 32,
    count=lambda x: x.shape[0] // 32,
)


@km.tile_function
def formula(h, g):
    """The same gate as a formula."""
    return km.silu(h) * g


@km.tile_function
def formula_slope(d, h, g):
    """Its two gradients."""
    s = km.sigmoid(h)
    return d * g * s * (1 + h * (1 - s)), d * km.silu(h)


formula = komorebi_nn.kernel(formula, grad=formula_slope)


def product(x, w, call=matmul):
    """y and the two gradients of a loss that weighs y's elements by themselves."""
    x, w = (t.detach().clone().requires_grad_() for t in (x, w))
    y = call(x, w)
    y.backward(y.detach())
    return y.detach(), x.grad, w.grad


def gated(h, g):
    """The gate's result."""
    return (gate(h, g),)


def normed(x):
    """The row norm's result."""
    return (norm(x),)


def learned(h, g, call=formula):
    """A formula's result and its two gradients, of h's odd columns turned over."""
    h, g = (t.detach().clone().requires_grad_() for t in (h, g))
    y = call(h[:, 1::2].flip(0), g)
    y.backward(y.detach())
    return y.detach(), h.grad, g.grad


def theirs(x, w):
    """The device's own operators."""
    return torch.softmax(x @ w, -1), F.silu(x) + 1, (x * 2).sum(0)


def off(got, right):
    """The largest error, by the largest element."""
    return max(
        float((a.double() - b).abs().max() / b.abs().max())
        for a, b in zip(got, right, strict=True)
    )


class Beside(threading.Thread):
    """Calls `call` on `inputs` again and again until it is told to end, or the main
    thread does: a process that a limit stops must not go on using the cards."""

    def __init__(self, call, inputs, near=0.0):
        super().__init__(daemon=True)
        self.call, self.inputs, self.near = call, inputs, near
        self.right = [t.cpu() for t in call(*inputs)]
        self.calls = self.wrong = 0
        self.failure, self.end = None, threading.Event()

    def run(self):
        """The loop; what it raises is told by the main thread."""
        try:
            while not self.end.is_set():
                got = [t.cpu() for t in self.call(*self.inputs)]
                self.calls += 1
                self.wrong += not off(got, self.right) <= self.near
        except Exception as error:  # noqa: BLE001 (reported)
            self.failure = error


def main():
    """The checks; ends with 1 when one of them is wrong."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=6)
    seconds = parser.parse_args().seconds
    own.RESERVE = ROOM
    kind = torch.bfloat16
    for n, k, m in SHAPES:
        matmul.build(((n, k), kind), ((k, m), kind))
        matmul.build(((n, m), kind), ((m, k), kind))
        matmul.build(((k, n), kind), ((n, m), kind))
    for shape in ((64, 512), (256, 256)):
        gate.build((shape, kind), (shape, kind))
    norm.build(((32, 1024), kind))

    dice = torch.Generator().manual_seed(0)
    wrong, cases = 0, []
    for n, k, m in SHAPES:
        x, w = (torch.randn(s, generator=dice).to(kind) for s in ((n, k), (k, m)))
        there = x.to("tt"), w.to("tt")
        first = [t.cpu() for t in product(*there)]
        y = x.double() @ w.double()
        d = first[0].double()  # the gradients are of the y that was made
        error = off(first, (y, d @ w.double().T, x.double().T @ d))
        usual = off(
            [t.cpu() for t in product(*there, torch.matmul)],
            (y, d @ w.double().T, x.double().T @ d),
        )
        bad = error > 1.5 * usual + 1e-3
        wrong += bad
        print(
            f"{n} x {k} x {m}: largest error {error:.1e}, of the device's own "
            f"{usual:.1e}{', WRONG' if bad else ''}"
        )
        cases.append((product, there, first))
    for shape in ((32, 32), (64, 512), (2048, 1024)):
        h, g = (torch.randn(shape, generator=dice).to(kind) for _ in range(2))
        there = h.to("tt"), g.to("tt")
        first = [t.cpu() for t in gated(*there)]
        error = off(first, (F.silu(h.double()) * g.double(),))
        wrong += error > 5e-3
        print(f"gate of {list(shape)}: largest error {error:.1e}")
        cases.append((gated, there, first))
    for rows in (32, 1024, 8192):
        x = torch.randn(rows, 1024, generator=dice).to(kind)
        there = (x.to("tt"),)
        first = [t.cpu() for t in normed(*there)]
        error = off(first, (F.rms_norm(x.double(), (1024,), None, 1e-6),))
        wrong += error > 5e-3
        print(f"norm of {rows} rows: largest error {error:.1e}")
        cases.append((normed, there, first))
    for high, wide in ((7, 45), (64, 512), (300, 1000), (2048, 1024)):
        h = torch.randn(high, 2 * wide, generator=dice).to(kind)
        g = torch.randn(high if wide % 2 else 1, wide, generator=dice).to(kind)
        there = h.to("tt"), g.to("tt")
        first = [t.cpu() for t in learned(*there)]
        right = learned(h.double(), g.double(), lambda h, g: F.silu(h) * g)
        error = off(first, right)
        wrong += error > 1.5e-2
        print(f"formula of {high} x {wide} and {list(g.shape)}: error {error:.1e}")
        cases.append((learned, there, first))

    others = [torch.randn(256, 256, generator=dice).to(kind).to("tt") for _ in range(2)]
    beside = [Beside(theirs, others, 1e-2), Beside(gated, others)]
    for one in beside:
        one.start()
    rounds, different, until = 0, 0, time.monotonic() + seconds
    while time.monotonic() < until and not any(one.failure for one in beside):
        for call, there, first in cases:
            got = [t.cpu() for t in call(*there)]
            different += not all(map(torch.equal, got, first))
        rounds += 1
    for one in beside:
        one.end.set()
    for one in beside:
        one.join()
        if one.failure is not None:
            raise one.failure
    held = len(matmul.planned(*cases[0][1]).cards.kept.programs)
    print(
        f"{komorebi_nn.cards()} card(s), {rounds} rounds of {len(cases)} cases with "
        f"{held} programs held: {different} different; beside them "
        f"{beside[0].calls} times the device's own, {beside[0].wrong} different, and "
        f"{beside[1].calls} gates, {beside[1].wrong} different"
    )
    products = {p for n, k, m in SHAPES for p in ((n, k, m), (n, m, k), (k, n, m))}
    if len(products) + 1 <= held:  # and the gate
        print("no program was taken out: ROOM is too large")
        wrong += 1
    return int(bool(wrong or different or sum(one.wrong for one in beside)))


if __name__ == "__main__":
    sys.exit(main())
