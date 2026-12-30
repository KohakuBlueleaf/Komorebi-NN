"""Formulas of a user's own (komorebi_nn.kernel of a km.tile_function) against torch."""

import gc

import komorebi as km
import pytest
import torch
import torch.nn.functional as F

import komorebi_nn as knn

BF16, FP32 = torch.bfloat16, torch.float32


@km.tile_function
def gated(h, g):
    return km.silu(h) * g


@km.tile_function
def gated_slope(d, h, g):
    s = km.sigmoid(h)
    return d * g * s * (1 + h * (1 - s)), d * km.silu(h)


@km.tile_function
def three(a, b, k):
    return km.where(a > b, a * k, b - k), km.maximum(a, b) / (1 + abs(b)), km.floor(a)


@km.tile_function
def long(a, b, c, d, e):
    """More values than a map holds at once: its inputs are read again."""
    return (
        km.sqrt(abs(a))
        + km.rsqrt(1 + b * b) * km.erf(c)
        - km.log(1 + abs(d))
        + km.relu(e) * km.tanh(a * 3)
        + km.reciprocal(2 + abs(c))
        + km.exp2(-abs(e))
        + km.minimum(a, 0.3) * km.exp(-km.square(b))
    )


gate = knn.kernel(gated, grad=gated_slope)


def right(h, g):
    return F.silu(h) * g


SHAPES = [((64, 96), (64, 96)), ((30, 50), (30, 50)), ((7,), (7,)), ((), ())]
SHAPES += [((3, 5, 33), (5, 1)), ((64, 96), (1, 96)), ((4, 1, 96), (1, 64, 1))]


@pytest.mark.parametrize("of", SHAPES, ids=str)
@pytest.mark.parametrize("dtypes", [(BF16, BF16), (FP32, BF16), (FP32, FP32)], ids=str)
def test_as_torch(close, of, dtypes):
    h, g = (torch.randn(s).to(t) for s, t in zip(of, dtypes, strict=True))
    mine = [t.to("tt").requires_grad_() for t in (h, g)]
    torchs = [t.double().requires_grad_() for t in (h, g)]
    y, z = gate(*mine), right(*torchs)
    assert y.dtype == right(h, g).dtype
    d = torch.randn(z.shape).to(y.dtype)
    y.backward(d.to("tt"))
    z.backward(d.double())
    rtol = 2e-2 if BF16 in dtypes else 1e-5
    for a, b, t in zip(
        (y, *(m.grad for m in mine)),
        (z, *(m.grad for m in torchs)),
        (y, h, g),
        strict=True,
    ):
        assert a.dtype == t.dtype
        close(a, b.to(a.dtype), rtol, rtol)


@pytest.mark.parametrize(
    "view",
    [
        lambda x: x.mT,
        lambda x: x[3:40, ::2],
        lambda x: x.view(8, 8, 8, 8).permute(0, 2, 1, 3),
        lambda x: x.flip(-1),
        lambda x: x[:, 5:6].expand(64, 7),
    ],
)
def test_views(close, view):
    h, g = torch.randn(2, 64, 64)
    close(gate(view(h.to("tt")), view(g.to("tt"))), right(view(h), view(g)))


def test_results_and_numbers(close):
    a, b = torch.randn(2, 40, 70)
    k = 0.75
    made = knn.kernel(three)(a.to("tt"), b=b.to("tt"), k=k)
    want = torch.where(a > b, a * k, b - k), torch.maximum(a, b) / (1 + b.abs())
    for mine, torchs in zip(made, (*want, a.floor()), strict=True):
        close(mine, torchs)
    close(gate(a.to("tt"), 0.5), right(a, 0.5))
    assert knn.kernel(gated, dtype=BF16)(a.to("tt"), b.to("tt")).dtype == BF16


def test_inputs_read_again(close):
    a, b, c, d, e = torch.randn(5, 40, 70)
    want = a.abs().sqrt() + (1 + b * b).rsqrt() * c.erf() - (1 + d.abs()).log()
    want = want + e.relu() * (a * 3).tanh() + 1 / (2 + c.abs())
    want = want + torch.exp2(-e.abs()) + a.clamp(max=0.3) * (-b * b).exp()
    close(knn.kernel(long)(*(t.to("tt") for t in (a, b, c, d, e))), want)


def test_gradient_of_the_gradient(close):
    slope = knn.kernel(
        gated_slope, grad=lambda dh, dg, d, h, g: (dh * g, dh, dg)
    )  # not the true one: that it is called, with what
    h, g = (t.to("tt").requires_grad_() for t in torch.randn(2, 8, 8))
    twice = knn.kernel(gated, grad=slope)
    (one,) = torch.autograd.grad(twice(h, g).sum(), h, create_graph=True)
    close(torch.autograd.grad(one.sum(), h)[0], torch.ones(8, 8))
    (one,) = torch.autograd.grad(gate(h.detach(), g).sum(), g)
    close(one, F.silu(h).detach().cpu())
    with pytest.raises(RuntimeError, match="gated_slope.* has no gradient"):
        torch.autograd.grad(gate(h, g).sum(), h, create_graph=True)


def test_a_number_s_gradient_is_left_out(close):
    h = torch.randn(8, 8)
    mine, torchs = h.to("tt").requires_grad_(), h.clone().requires_grad_()
    for call in (gate, knn.kernel(gated, grad=lambda d, h, g: gated_grads(d, h, g))):
        mine.grad = torchs.grad = None
        call(mine, 0.5).sum().backward()
        right(torchs, 0.5).sum().backward()
        close(mine.grad, torchs.grad)


def gated_grads(d, h, g):
    return d * g * torch.sigmoid(h) * (1 + h * (1 - torch.sigmoid(h))), None


GRAPHS = {
    "between maps": lambda h, g: gate(h * 0.5, g) + 1,
    "a number, by name": lambda h, g: gate(g=0.5, h=h) * g,
    "broadcast": lambda h, g: gate(h, g[:1]),
    "several": lambda h, g: knn_three(h, g, 0.7)[0] * 2,
    "a sum in the gradient": lambda h, g: shift(h, g[:1]) * g,
    "gradient in Python": lambda h, g: in_python(h, g) * 2,
}


def shifted_grads(d, x, m):  # a sum of its own, where m was broadcast
    return d * 2, -d.sum(0, keepdim=True)


@km.tile_function
def shifted(x, m):
    return x * 2 - m


shift = knn.kernel(shifted, grad=shifted_grads)
knn_three = knn.kernel(
    three,
    grad=lambda x, y, z, a, b, k: (
        torch.where(a > b, x * k, 0),
        torch.where(a > b, 0, x),
    ),
)
in_python = knn.kernel(
    gated, grad=lambda d, h, g: (*gated_grads(d, h, g)[:1], d * F.silu(h))
)


@pytest.mark.parametrize("name", GRAPHS)
def test_whole_in_a_graph(close, name):
    given, got = torch.randn(2, 40, 64), []
    torch._dynamo.reset()
    for call in (GRAPHS[name], torch.compile(GRAPHS[name], fullgraph=True)):
        for _ in range(2):  # the graph records its first run
            h, g = (t.to("tt").requires_grad_() for t in given)
            y = call(h, g)
            y.square().sum().backward()
        got.append((y, h.grad, g.grad))
    for eager, compiled in zip(*got, strict=True):
        close(compiled, eager.detach().cpu())


def test_a_graph_outlives_its_kernel(close):
    h, g = torch.randn(2, 8, 8)

    def made():
        one = knn.kernel(gated)
        call = torch.compile(lambda h, g: one(h, g), fullgraph=True)
        call(h.to("tt"), g.to("tt"))
        return call

    for _ in range(3):  # the same line, compiled for another kernel
        call = made()
        gc.collect()
        close(call(h.to("tt"), g.to("tt")), right(h, g))


def test_what_is_refused():
    h, g = (t.to("tt").requires_grad_() for t in torch.randn(2, 8, 8))

    @km.tile_function
    def product(a, b):
        return a @ b

    for error, words, call in (
        (TypeError, "not element by element", lambda: knn.kernel(product)(h, g)),
        (TypeError, "a tensor or a number", lambda: gate(h, "x")),
        (TypeError, "at least one", lambda: gate(1.0, 2.0)),
        (
            ValueError,
            'g is a tensor of .* on cpu: move it with .to."tt"',
            lambda: gate(h, g.cpu()),
        ),
        (RuntimeError, "has no gradient", lambda: knn.kernel(gated)(h, g)),
        (
            TypeError,
            "the gradient of each result .1., then the inputs .2.",
            lambda: knn.kernel(gated, grad=gated)(h, g),
        ),
        (TypeError, "dtype= and grad= alone", lambda: knn.kernel(gated, y=3)),
    ):
        with pytest.raises(error, match=words):
            call()


class Gate(km.Program):
    """A class whose tile function works element by element."""

    @km.tile_function
    def gated(h, g, scale=0.5):
        return km.silu(h) * g * scale

    @km.handler
    def gate(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True)
        for a, b in zip(km.Stream(h[mine]), km.Stream(g[mine])):
            out.push(self.gated(a, b))


def test_a_class_without_a_card(close):
    """The refusal says what can be had there; its function alone gives its numbers."""
    h, g = torch.randn(2, 64, 64)
    of_the_class = knn.kernel(Gate, y=lambda h, g: h.shape)
    with pytest.raises(RuntimeError, match="kmr prebuild .* with its line"):
        of_the_class(h.to("tt"), g.to("tt"))
    close(knn.kernel(Gate.gated)(h.to("tt"), g.to("tt")), right(h, g) * 0.5)
