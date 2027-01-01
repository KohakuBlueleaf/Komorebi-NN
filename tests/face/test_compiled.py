"""torch.compile against eager for sizes that change from call to call, which torch then
has as symbols, and what a graph makes once; the lists of calls: compiled_on_cards.py.
"""

import functools

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from komorebi_nn import _C, compiled, constants

SIZES = ((2, 16), (3, 16), (5, 24), (2, 16), (1, 8))  # of a batch and of its rows


def new(x, *shape):
    return torch.ones(shape, device=x.device)


def picks(x):
    return x[:, torch.tensor([0, 2], device=x.device)] + x[:, :2].cumsum(1)


def classes(x):
    return (x[..., 0] > 0).long()


CALLS = {
    # their code is two overlays, which no map has both of
    "a gamma and an arc": lambda x: (
        (x.abs() + 1).lgamma().atan() + (x.tanh() * 0.9).erfinv().sinh()
    ),
    "gates summed": lambda x: (x * x.sigmoid()).sum(-1) + x.tanh().exp().mean(-1),
    "dropout in eval": lambda x: F.dropout(x * 2, 0.1, False),
    "dropout of nothing": lambda x: F.dropout(x * 2, 0.0, True),
    "dropout": lambda x: F.dropout(x * 2, 0.5, True) * 0 + x,
    "attention": lambda x: F.scaled_dot_product_attention(
        x[:, None], x[:, None], x[:, None], is_causal=True
    ),
    "attention with dropout": lambda x: (
        F.scaled_dot_product_attention(x, x, x, dropout_p=0.5) * 0 + x
    ),
    "nearest": lambda x: F.interpolate(x[:, None], scale_factor=2),
    "bilinear": lambda x: F.interpolate(x[:, None], size=(32, 32), mode="bilinear"),
    "layer and group norm": lambda x: F.layer_norm(x, (64,)) + F.group_norm(x.mT, 8).mT,
    "batch norm": lambda x: F.batch_norm(x.mT, new(x, 64) * 0, new(x, 64)).mT,
    "instance norm": lambda x: F.instance_norm(x.mT).mT,
    "softmax": lambda x: x.softmax(-1).log_softmax(1),
    "cross entropy": lambda x: F.cross_entropy(
        x.flatten(0, 1), x.flatten(0, 1).argmax(-1)
    ),
    "linear": lambda x: F.linear(x, new(x, 64, 64), new(x, 64)) + x,
    "convolution": lambda x: F.conv1d(x.mT, new(x, 64, 64, 3), padding=1).mT + x,
    "pooling": lambda x: F.max_pool1d(x, 2) + F.avg_pool1d(x, 2),
    "adaptive pooling": lambda x: F.adaptive_avg_pool2d(x[:, None], 1),
    "rms norm": lambda x: F.rms_norm(x, (64,)),
    "a product added": lambda x: torch.baddbmm(x, x @ x.mT, x),
    "embedding": lambda x: F.embedding(classes(x), new(x, 2, 8)) * x[..., :8],
    "rows picked": picks,
    "sorted": lambda x: x.sort(-1)[0] + x.topk(64)[0],
    "a gate": lambda x: F.gelu(x[..., :32]) * x[..., 32:],
    "a norm and its end": lambda x: F.silu(F.group_norm(x.mT, 8)),
    "a mean of rows": lambda x: x.reshape(-1, x.shape[-1]).mean(0),
    "one_hot": lambda x: F.one_hot(classes(x), 2) * x[..., :2],
}


class Layers(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.line = nn.LayerNorm(64), nn.Linear(64, 64)
        self.dropout = nn.Dropout(0.1)
        self.block = nn.TransformerEncoderLayer(64, 2, 128, 0.1, batch_first=True)

    def forward(self, x):
        return self.dropout(self.line(self.norm(x))) + x + self.block(x)


def alike(call, trains):
    torch._dynamo.reset()
    ours = torch.compile(call)
    for batch, rows in SIZES:
        x = torch.randn(batch, rows, 64, device="tt", requires_grad=trains)
        for a, b in zip(
            *(
                (y, *(torch.autograd.grad(y.square().sum(), x) if trains else ()))
                for y in (call(x), ours(x))
            ),
            strict=True,
        ):
            assert a.shape == b.shape
            assert torch.allclose(a, b, atol=1e-2 if trains else 2e-3, rtol=1e-2)


@pytest.mark.parametrize("trains", [False, True], ids=["", "gradient"])
@pytest.mark.parametrize("name", CALLS)
def test_other_sizes(name, trains):
    alike(CALLS[name], trains)


@pytest.mark.parametrize("trains", [False, True], ids=["", "gradient"])
def test_a_model_in_eval_with_other_sizes(trains):
    alike(Layers().to("tt").eval(), trains)


def causal(x, but=None, floats=False):
    """Attention with a mask made of the positions; `but`: a pair that it turns over."""
    at = torch.arange(x.shape[-2], device=x.device)
    mask = at[None, :] <= at[:, None]
    if but is not None:
        row, key = but
        mask = mask ^ ((at[:, None] == row) & (at[None, :] == key))
    if floats:
        mask = torch.zeros((), device=x.device).where(mask, -torch.inf)
    return F.scaled_dot_product_attention(x, x, x, attn_mask=mask[None, None])


def graphs_of(call, *given, monkeypatch):
    """What `call` gives, compiled, and the graphs of it."""
    torch._dynamo.reset()
    kept, init = [], compiled.Graph.__init__

    def keep(self, *args):
        init(self, *args)
        kept.append(self)

    monkeypatch.setattr(compiled.Graph, "__init__", keep)
    return torch.compile(call)(*given), kept


@pytest.mark.parametrize("floats", [False, True], ids=["bool", "floats"])
@pytest.mark.parametrize("trains", [False, True], ids=["", "gradient"])
@pytest.mark.parametrize("but", [None, (3, 9), (9, 3), (0, 1)])
def test_a_mask_made_of_positions(but, trains, floats, monkeypatch):
    x = torch.randn(2, 4, 40, 64, device="tt", requires_grad=trains)
    call = functools.partial(causal, but=but, floats=floats)
    ours, graphs = graphs_of(call, x, monkeypatch=monkeypatch)
    eager = call(x)
    assert torch.allclose(ours, eager, atol=1e-5)
    if trains:
        a, b = (torch.autograd.grad(y.square().sum(), x)[0] for y in (ours, eager))
        assert torch.allclose(a, b, atol=1e-4)
    attends = [n for g in graphs for n in g.nodes if n.target in constants.MASKED]
    assert len(attends) == 1 + trains
    for node in attends:
        at, says = constants.MASKED[node.target]
        is_causal = node.args[at] is None and node.args[says]
        assert bool(is_causal) == (but is None)


LIKE = {
    "new_zeros": lambda x: x.new_zeros((8, 8)),
    "new_full": lambda x: x.new_full((8, 8), 2, dtype=torch.float32),
    "zeros_like": lambda x: torch.zeros_like(x[0]),
    "ones_like": lambda x: torch.ones_like(x[0], dtype=torch.bfloat16),
}


@pytest.mark.parametrize("name", LIKE)
def test_a_mask_of_shifted_windows_is_made_once(name, monkeypatch):
    """Of x it takes the type alone, so it is the same at every call."""

    def call(x):
        mask, count = LIKE[name](x), 0
        for rows in (slice(0, -4), slice(-4, -2), slice(-2, None)):
            for columns in (slice(0, -4), slice(-4, -2), slice(-2, None)):
                mask[rows, columns] = count
                count += 1
        mask = mask.view(2, 4, 2, 4).permute(0, 2, 1, 3).reshape(4, 16)
        apart = mask.unsqueeze(1) != mask.unsqueeze(2)
        return x.reshape(-1, 4, 4, 4).sum((-1, -2)) + apart.float().mean((1, 2))

    x = torch.randn(4, 8, 8, device="tt")
    ours, (graph,) = graphs_of(call, x, monkeypatch=monkeypatch)
    assert torch.allclose(ours, call(x), atol=1e-5)
    called = {getattr(n.target, "__name__", "").split(".")[0] for n in graph.nodes}
    assert not called & {"slice_scatter", "fill", "ne", "mean"}, called


def test_what_a_script_gets_is_its_own():
    def call(x):
        steps = torch.arange(64, device=x.device) * 2.0
        rows = steps.reshape(8, 8)
        rows = rows + rows.mT
        return x + steps, steps, rows, rows[1:], rows * x[0]

    x = torch.randn(4, 1, device="tt")
    torch._dynamo.reset()
    ours = torch.compile(call)
    for _ in range(3):
        given = ours(x)
        assert all(map(torch.equal, call(x), given))
        for tensor in given:
            tensor.zero_()


def test_a_constant_that_is_written():
    def call(x):
        steps = torch.arange(64, device=x.device) * 2.0
        before = steps * x
        steps[3:5] = x[0]
        steps.add_(1)
        return before, steps * x

    torch._dynamo.reset()
    ours = torch.compile(call)
    for _ in range(3):
        x = torch.randn(1, device="tt")
        for a, b in zip(call(x), ours(x), strict=True):
            assert torch.allclose(a, b)


def test_numbers_are_drawn_twice(monkeypatch):
    def call(x):
        a, b = (torch.rand(64, device=x.device) for _ in range(2))
        return a + x, b + x, (x.sin() * 2).cos() - (x.sin() * 2).tanh()

    x = torch.randn(64, device="tt")
    (a, b, _), (graph,) = graphs_of(call, x, monkeypatch=monkeypatch)
    assert not torch.equal(a, b)
    assert sum(n.target is torch.ops.aten.sin.default for n in graph.nodes) == 1


class Products(nn.Module):
    def __init__(self):
        super().__init__()
        self.images, self.rows = nn.Conv2d(4, 32, 3, padding=1), nn.Linear(32, 64)
        self.last = nn.Linear(64, 8, bias=False)

    def forward(self, x):
        return self.last(F.gelu(self.rows(self.images(x).flatten(2).mT)))


def test_gradients_of_weights_under_autocast(monkeypatch):
    """They are summed in float32 and stay so: no cast rounds them on the way."""
    torch.manual_seed(0)
    model, x = Products(), torch.randn(2, 4, 16, 16)
    exact = torch.autograd.grad(model(x).square().mean(), model.parameters())
    model.to("tt")
    with torch.autocast("tt", dtype=torch.bfloat16):
        y, graphs = graphs_of(model, x.to("tt"), monkeypatch=monkeypatch)
    given = torch.autograd.grad(y.float().square().mean(), model.parameters())
    for a, b in zip(given, exact, strict=True):
        assert a.dtype == torch.float32
        assert (a.cpu() - b).norm() < 1e-2 * b.norm()
    calls = [n.target for graph in graphs for n in graph.nodes]
    wide = (_C.linear_gradients, _C.convolution_gradients)
    assert [calls.count(call) for call in wide] == [2, 1]


def test_a_check_fails_what_reads_the_value():
    def call(x):
        return F.one_hot(x, 4) * 2, x + 1

    torch._dynamo.reset()
    ours, good = torch.compile(call), torch.tensor([1, 3], device="tt")
    for a, b in zip(call(good), ours(good), strict=True):
        assert torch.equal(a, b)
    try:
        ours(good.cpu() * 2)
    except RuntimeError:
        with pytest.raises(RuntimeError, match="outside a dim of size 1"):
            ours(good * 2)[0].cpu()
    else:  # torch 2.10 and 2.11 leave the check out of what they compile, on any device
        assert torch.equal(ours(good * 2)[0].cpu(), ours(good.cpu() * 2)[0])


def test_a_graph_that_makes_its_tensors_is_the_devices():
    """The default backend takes a graph no tensor on tt is given to."""

    def masked(n):
        mask = torch.ones(2, 64, dtype=torch.bool, device="tt")
        return torch.arange(64, device="tt") * n if mask.all() else mask

    assert torch.equal(torch.compile(masked)(3).cpu(), torch.arange(64) * 3)
