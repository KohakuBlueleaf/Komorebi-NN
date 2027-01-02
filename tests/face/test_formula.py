"""Formulas of a user's own (komorebi_nn.kernel of a km.tile_function) against torch."""

import gc

import komorebi as km
import pytest
import torch
import torch.nn.functional as F

import komorebi_nn as knn
from komorebi_nn import compiled, formula
from komorebi_nn.turned_halves import turned_halves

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


class Gated(torch.autograd.Function):
    """Two kernels, each without a gradient of its own, as torch's users write one."""

    @staticmethod
    def forward(ctx, h, g):
        ctx.save_for_backward(h, g)
        return knn.kernel(gated)(h, g)

    @staticmethod
    def backward(ctx, d):
        return knn.kernel(gated_slope)(d, *ctx.saved_tensors)


@pytest.mark.parametrize("way", ["eager", "compiled", "checkpoint"])
def test_in_a_function_of_torch(close, way):
    def call(h, g):
        return Gated.apply(h, g)

    def again(h, g):
        return torch.utils.checkpoint.checkpoint(call, h, g, use_reentrant=False)

    ways = {"eager": call, "compiled": torch.compile(call), "checkpoint": again}
    seen = []
    for each, device in ((ways[way], "tt"), (right, "cpu")):
        torch.manual_seed(5)
        h, g = (torch.randn(70, 90).to(device).requires_grad_() for _ in range(2))
        y = each(h, g)
        y.square().sum().backward()
        seen.append([y.detach().cpu(), h.grad.cpu(), g.grad.cpu()])
    for ours, want in zip(*seen, strict=True):
        assert torch.allclose(ours, want, rtol=1e-4, atol=1e-5)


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


def test_only_what_the_gradients_read_is_kept(close):
    add = knn.kernel(
        km.tile_function(lambda x, y, g: x + y * g),
        grad=km.tile_function(lambda d, x, y, g: (d, d * g, d * y)),
    )
    for learned in ("xy", "xyg", "g"):
        for dtype in (BF16, FP32):
            x, y, g, d = torch.randn(4, 1024, 1024).to(dtype)
            torchs = [
                t.clone().requires_grad_(n in learned) for n, t in zip("xyg", (x, y, g))
            ]
            mine = [
                t.to("tt").requires_grad_(n in learned)
                for n, t in zip("xyg", (x, y, g))
            ]
            before = torch.tt.memory_allocated()
            z = add(*(t.to("tt") if not t.requires_grad else t * 1 for t in mine))
            torch.tt.synchronize()
            kept = (torch.tt.memory_allocated() - before) / x.nbytes  # the result too
            # a product's result that no gradient reads is gone: y's where g is learned
            assert kept < {"xy": 1.1, "xyg": 3.1, "g": 1.1}[learned], (learned, kept)
            z.backward(d.to("tt"))
            (torchs[0] + torchs[1] * torchs[2]).backward(d)
            for a, b in zip(mine, torchs, strict=True):
                assert (a.grad is None) == (b.grad is None)
                if a.grad is not None:
                    close(a.grad, b.grad, 2e-2, 2e-2)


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
    for eager, whole in zip(*got, strict=True):
        close(whole, eager.detach().cpu())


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


def half_turned(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def pairs_turned(x):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-b, a), -1).flatten(-2)


TURNS = {knn.turn_halves: half_turned, knn.turn_pairs: pairs_turned}


def rotary(turn):
    """x cos + turned(x) sin as a kernel, its gradient too."""

    @km.tile_function
    def turned(x, c, s):
        return x * c + turn(x) * s

    @km.tile_function
    def slope(d, x, c, s):
        return d * c - turn(d * s), d * x, d * turn(x)

    return knn.kernel(turned, grad=slope)


# halves of whole tiles; of tiles in part; of more pages than a batch holds
WIDTHS = [64, 128, 512, 2, 40, 96, 1088]


@pytest.mark.parametrize("turn", TURNS, ids=lambda turn: turn.__name__)
@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("beside", [True, False])
def test_turned(close, turn, width, beside):
    """A formula over heads side by side and apart, cosines equal for all heads; and
    the turn of a whole tensor; on tt and on the CPU."""
    x, c, s = (torch.randn(*n, width) for n in ((2, 40, 3), (40, 1), (40, 1)))
    here = [t.to("tt") for t in (x, c, s)]
    if not beside:
        x, c, s = x.transpose(1, 2), c.transpose(0, 1), s.transpose(0, 1)
        here = [here[0].transpose(1, 2).contiguous() + 0]
        here += [t.to("tt") for t in (c, s)]
    right, given = TURNS[turn], [t.requires_grad_() for t in (x.clone(), c, s)]
    here = [t.detach().requires_grad_() for t in here]
    y, z = rotary(turn)(*here), given[0] * c + right(given[0]) * s
    d = torch.randn(z.shape)
    y.backward(d.to("tt"))
    z.backward(d)
    for a, b in ((y, z), *((m.grad, t.grad) for m, t in zip(here, given, strict=True))):
        close(a, b.detach(), 1e-5, 1e-5)
    e = here[0].detach().requires_grad_()
    turn(e).backward(d.to("tt"))
    close(turn(e), right(x).detach(), 0, 0)
    close(e.grad, -right(d), 0, 0)
    assert torch.equal(turn(x), right(x))


def by_slices(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def by_split(x):
    a, b = torch.split(x, x.shape[-1] // 2, dim=-1)
    return torch.cat([b.neg(), a], x.dim() - 1)


def of_rows(x):
    a, b = x.chunk(2, -2)
    return torch.cat((-b, a), -2)


def turned_back(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-a, b), -1)


def written_between(x):
    x = x * 1
    h = x.shape[-1] // 2
    minus = -x[..., h:]
    x.mul_(2)
    return torch.cat((minus, x[..., :h]), -1)


@pytest.mark.parametrize(
    ("turn", "found"),
    [
        *((turn, 1) for turn in (half_turned, by_slices, by_split)),
        *((turn, 0) for turn in (of_rows, turned_back, written_between)),
    ],
)
def test_a_graph_finds_turned_halves(close, monkeypatch, turn, found):
    """In a graph the halves are turned by one step of a map, however they are taken;
    what only looks like it stays."""
    seen = []

    def spied(module):
        module = turned_halves(module)
        seen.append(sum("formula" in str(node.target) for node in module.graph.nodes))
        return module

    monkeypatch.setattr(compiled, "turned_halves", spied)
    torch._dynamo.reset()
    x, c = torch.randn(2, 3, 40, 128), torch.randn(40, 128)

    def call(x, c):
        return x * c + turn(x * 1.5) * c.sin()

    mine, right = (x.to("tt").requires_grad_(), x.clone().requires_grad_())
    y, z = torch.compile(call)(mine, c.to("tt")), call(right, c)
    y.square().sum().backward()
    z.square().sum().backward()
    assert seen == [found]
    close(y, z.detach(), 1e-5, 1e-5)
    close(mine.grad, right.grad, 1e-5, 1e-5)


def test_which_functions_are_short():
    """A function takes its form for bf16 where only factors follow it, below HiFi4."""

    def several(h, g):
        gate = 4.0 * km.tanh(g * 0.25) / km.sigmoid(g + h)
        return gate * -km.silu(h), 1.0 + km.exp(h), km.exp(km.tanh(h))

    def names(fidelity):
        function = km.tile_function(several, fidelity=fidelity)
        steps = formula._steps(function, [True, True])[1]
        return sorted(
            name
            for name, *_ in steps
            if name.startswith(("silu", "tanh", "sigmoid", "exp"))
        )

    short = ["exp", "exp_short", "sigmoid_short", "silu_short", "tanh", "tanh_short"]
    assert names(None) == names("HiFi2") == short
    assert names("HiFi4") == ["exp", "exp", "sigmoid", "silu", "tanh", "tanh"]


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
        (RuntimeError, "even last dim", lambda: knn.turn_halves(h[:, :7])),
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
