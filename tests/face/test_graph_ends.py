"""What a compiled graph makes of plain torch: products and norms that end with what
follows them, functions right for a bf16, turns beside the products they are added to.
Each has calls that it takes and calls like them that it leaves as they are."""

import komorebi as km
import pytest
import torch
import torch.nn.functional as F

from komorebi_nn import _C, compiled, kernel, turn_halves
from komorebi_nn.product_ends import ended_linear, gated_sum

HALF, WIDE = torch.bfloat16, torch.float32
FORMULA = torch.ops.komorebi_nn.formula.default


def on(*shape, dtype=HALF, seed=0):
    made = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return made.to("tt", dtype)


@pytest.fixture
def graph_of(monkeypatch):
    """The nodes of what a call becomes, whose results are held against eager's."""
    kept, init = [], compiled.Graph.__init__

    def keep(self, *args):
        init(self, *args)
        kept.append(self)

    monkeypatch.setattr(compiled.Graph, "__init__", keep)

    def nodes(call, *given, joins=True, far=0.02):
        torch._dynamo.reset()
        kept.clear()
        ours = torch.compile(call, backend="tt", options={"join": joins})(*given)
        eager = call(*given)
        tuples = isinstance(eager, tuple)
        for a, b in zip(*((y if tuples else (y,)) for y in (ours, eager)), strict=True):
            assert a.dtype == b.dtype
            most = far * b.float().abs().max().item()
            assert torch.allclose(a.float(), b.float(), atol=most, rtol=far)
        return [node for graph in kept for node in graph.nodes]

    return nodes


# ---- norms ----


def norms(nodes):
    """The arguments behind x of each norm that a graph makes by its own call."""
    return [n.args[1:] for n in nodes if n.target is _C.norm_of_rows]


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_a_norm_without_its_statistics(graph_of, kind):
    x, w = on(2, 3, 40, 64), on(64, seed=1)
    if kind == "rms":
        found = norms(graph_of(lambda x: F.rms_norm(x, (64,), w, 1e-6), x))
    else:
        found = norms(graph_of(lambda x: F.layer_norm(x, (64,), w, w), x))
    assert [given[-1] for given in found] == [False]


def test_a_norm_whose_gradient_follows_keeps_them(graph_of):
    x, w = on(2, 40, 64).requires_grad_(), on(64, seed=1).requires_grad_()
    nodes = graph_of(lambda x: F.layer_norm(x, (64,), w), x)
    assert not norms(nodes)
    scale = on(2, 1, 64, seed=2)
    found = norms(graph_of(lambda x: F.layer_norm(x, (64,)) * scale, x))
    assert [given[-1] for given in found] == [True]


@pytest.mark.parametrize("rows", [(64,), (1, 64), (2, 1, 64)], ids=str)
def test_a_shift_behind_a_norm_with_a_weight(graph_of, rows):
    x, w, shift = on(2, 40, 64), on(64, seed=1), on(*rows, seed=2)
    nodes = graph_of(lambda x, s: F.rms_norm(x, (64,), w, 1e-6) + s, x, shift)
    ((_, bias, *_),) = norms(nodes)
    assert bias is not None
    assert not any(n.target is torch.ops.aten.add.Tensor for n in nodes)


def twice(x, w, s):
    y = F.rms_norm(x, (64,), w, 1e-6)
    return y + s, y


LEFT_NORMS = {
    "y is read again": twice,
    "a bias is there": lambda x, w, s: F.layer_norm(x, (64,), w, w) + s,
    "a scale behind a weight": lambda x, w, s: F.rms_norm(x, (64,), w, 1e-6) * s,
    "a row for each row": lambda x, w, s: F.rms_norm(x, (64,), w, 1e-6) + x,
    "a number for each row": lambda x, w, s: (
        F.rms_norm(x, (64,), w, 1e-6) + x[..., :1]
    ),
}


@pytest.mark.parametrize("name", LEFT_NORMS)
def test_what_a_norm_with_a_weight_leaves(graph_of, name):
    nodes = graph_of(LEFT_NORMS[name], on(2, 40, 64), on(64, seed=1), on(1, 64, seed=2))
    ends = {torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor}
    assert sum(n.target in ends for n in nodes) == 1


# ---- products ----


def weights(n=64, m=128, bias=True):
    return on(m, n, seed=3) / 8, on(m, seed=4) if bias else None


def gated(order, function, cut="chunk", dim=-1):
    def call(x, w, b):
        h = F.linear(x, w, b)
        n = h.shape[-1] // 2
        one, two = h.chunk(2, dim) if cut == "chunk" else (h[..., :n], h[..., n:])
        return one * function(two) if order == "last" else function(one) * two

    return call


@pytest.mark.parametrize("bias", [True, False], ids=["bias", ""])
@pytest.mark.parametrize("cut", ["chunk", "slices"])
@pytest.mark.parametrize("order", ["first", "last"])
@pytest.mark.parametrize("function", [F.gelu, F.silu, F.relu])
def test_two_halves_of_a_product(graph_of, function, order, cut, bias):
    nodes = graph_of(gated(order, function, cut), on(2, 40, 64), *weights(bias=bias))
    (whole,) = [n for n in nodes if n.op == "call_function"]
    assert whole.target is ended_linear
    assert whole.args[3] == function.__name__
    assert whole.args[-1] == (order == "last")


@pytest.mark.parametrize("bias", ["both", "neither", "one"])
def test_two_products_of_one_x(graph_of, bias):
    (gate, b), up = weights(), on(128, 64, seed=5) / 8
    b, c = b if bias != "neither" else None, b * 2 if bias == "both" else None

    def call(x, gate, up, b, c):
        return F.silu(F.linear(x, gate, b)) * F.linear(x, up, c)

    nodes = graph_of(call, on(2, 40, 64), gate, up, b, c)
    (whole,) = [n for n in nodes if n.target is ended_linear]
    products = sum(n.target is torch.ops.aten.mul.Tensor for n in nodes)
    assert (len(whole.args), products) == ((4, 1) if bias == "one" else (7, 0))


@pytest.mark.parametrize("function", [F.gelu, F.silu, F.relu])
def test_a_function_of_a_product(graph_of, function):
    nodes = graph_of(
        lambda x, w, b: function(F.linear(x, w, b)), on(40, 64), *weights()
    )
    assert [n.target for n in nodes if n.op == "call_function"] == [ended_linear]


def kept_product(x, w, b):
    h = F.linear(x, w, b)
    return F.gelu(h), h


def kept_gate(x, w, b):
    one, two = F.linear(x, w, b).chunk(2, -1)
    return one * F.gelu(two), two


def uneven(x, w, b):
    one, two = F.linear(x, w, b).split((32, 96), -1)
    return one[..., :1] * F.gelu(two)


def two_inputs(x, w, b):
    return F.silu(F.linear(x, w, b)) * F.linear(x + 1, w)


LEFT_PRODUCTS = {
    "the product is read again": kept_product,
    "the gate is read again": kept_gate,
    "parts of two sizes": uneven,
    "rows, not columns": gated("last", F.gelu, dim=-2),
    "the other gelu": gated("last", lambda x: F.gelu(x, approximate="tanh")),
    "another function": gated("last", torch.tanh),
    "one half twice": lambda x, w, b: (h := F.linear(x, w, b)[..., :64]) * F.gelu(h),
}


@pytest.mark.parametrize("name", LEFT_PRODUCTS)
def test_what_a_product_leaves(graph_of, name):
    nodes = graph_of(LEFT_PRODUCTS[name], on(2, 40, 64), *weights())
    assert not any(n.target is ended_linear for n in nodes)


GATED = {
    "the gate last": lambda x, y, g: x + y * g,
    "the gate first": lambda x, y, g: x + g * y,
    "the sum turned": lambda x, y, g: y * g + x,
    "addcmul": torch.addcmul,
    "addcmul, the gate first": lambda x, y, g: torch.addcmul(x, g, y),
    "in place": lambda x, y, g: (x + 0).addcmul_(y, g),
}


@pytest.mark.parametrize("bias", [True, False], ids=["bias", ""])
@pytest.mark.parametrize("rows", [(), (1,), (1, 1), (2, 1)], ids=str)
@pytest.mark.parametrize("form", GATED)
def test_a_gate_and_a_sum_behind_a_product(graph_of, form, rows, bias):
    def call(x, h, g, w, b):
        return GATED[form](x, F.linear(h, w, b), g)

    x, h, gate = on(2, 40, 128, seed=6), on(2, 40, 64), on(*rows, 128, seed=7)
    nodes = graph_of(call, x, h, gate, *weights(bias=bias))
    made = [n.target for n in nodes if n.op == "call_function"]
    assert made.count(gated_sum) == 1
    assert not {torch.ops.aten.mul.Tensor, torch.ops.aten.addcmul.default} & {*made}


def test_a_gate_cut_from_one_layer_of_all(graph_of):
    def call(x, h, c, w, b):
        gates = F.linear(c, w.repeat(2, 1))[:, None].chunk(2, -1)
        for i, gate in enumerate(gates):
            x = x + gate * F.linear(h - i, w, b)
        return x

    given = on(2, 40, 128, seed=6), on(2, 40, 64), on(2, 64, seed=8)
    nodes = graph_of(call, *given, *weights())
    assert sum(n.target is gated_sum for n in nodes) == 2


def read_again(x, y, g):
    return x + y * g, y


LEFT_GATES = {
    # name: (the call, the gate's shape, the types of what is added and of the gate)
    "a value": (lambda x, y, g: torch.addcmul(x, y, g, value=2), (128,), HALF, HALF),
    "an alpha": (lambda x, y, g: x.add(y * g, alpha=2), (128,), HALF, HALF),
    "a gate for each token": (torch.addcmul, (2, 40, 128), HALF, HALF),
    "a gate for all columns": (torch.addcmul, (2, 1, 1), HALF, HALF),
    "a column": (torch.addcmul, (40, 1), HALF, HALF),
    "a number": (lambda x, y, g: x + y * 0.5, (128,), HALF, HALF),
    "a sum in fp32": (torch.addcmul, (128,), WIDE, HALF),
    "a gate in fp32": (lambda x, y, g: x + (y * g).to(HALF), (128,), HALF, WIDE),
    "the product is read again": (read_again, (128,), HALF, HALF),
    "a row is added": (lambda x, y, g: x[:, :1] + y * g, (128,), HALF, HALF),
    "a difference": (lambda x, y, g: x - y * g, (128,), HALF, HALF),
}


@pytest.mark.parametrize("name", LEFT_GATES)
def test_what_a_gate_leaves(graph_of, name):
    form, rows, added, by = LEFT_GATES[name]

    def call(x, h, g, w, b):
        return form(x, F.linear(h, w, b), g)

    x, gate = on(2, 40, 128, seed=6, dtype=added), on(*rows, seed=7, dtype=by)
    nodes = graph_of(call, x, on(2, 40, 64), gate, *weights())
    assert not any(n.target is gated_sum for n in nodes)


def test_a_gate_whose_gradient_follows_is_left(graph_of):
    w, b = weights()
    x, gate = on(2, 40, 128, seed=6), on(128, seed=7).requires_grad_()
    nodes = graph_of(lambda h: x + F.linear(h, w, b) * gate, on(2, 40, 64))
    assert not any(n.target is gated_sum for n in nodes)


@pytest.mark.parametrize("types", [(HALF, WIDE), (WIDE, HALF)], ids=["gate", "sum"])
def test_a_product_with_a_gate_in_fp32(types):
    x, h, (w, b) = on(2, 40, 128, seed=6), on(2, 40, 64), weights()
    gate, plus = on(2, 1, 128, seed=7).to(types[0]), x.to(types[1])
    ours = _C.product(h, w.t(), b, plus, None, scale=gate)
    far = (ours.float() - (plus + F.linear(h, w, b) * gate).float()).abs().max()
    assert ours.dtype == HALF and far < 0.07  # rounded once and twice


@pytest.mark.parametrize("sizes", [(1,), (40, 1), (2, 40, 128)], ids=str)
def test_a_product_with_what_is_no_row(sizes):
    x, h, (w, b) = on(2, 40, 128, seed=6), on(2, 40, 64), weights()
    gate = on(*sizes, seed=7)
    ours = _C.product(h, w.t(), b, x, None, scale=gate)
    assert (ours - (x + F.linear(h, w, b) * gate)).abs().max() < 0.07


def test_products_of_two_inputs_end_apart(graph_of):
    nodes = graph_of(two_inputs, on(2, 40, 64), *weights())
    (whole,) = [n for n in nodes if n.target is ended_linear]
    assert len(whole.args) == 4  # its function alone
    assert sum(n.target is torch.ops.aten.mul.Tensor for n in nodes) == 1


def test_a_product_of_fp32_is_left(graph_of):
    x, w = on(40, 64, dtype=WIDE), on(128, 64, dtype=WIDE)
    nodes = graph_of(gated("last", F.gelu), x, w, None)
    assert not any(n.target is ended_linear for n in nodes)


# ---- short forms ----


def situ(h, g):
    h, g = h.float(), g.float()
    return ((4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(h / 25))).to(
        HALF
    )


def also_returned(h, g):
    y = torch.tanh(h.float() / 4)
    return y.to(HALF), y


def also_compared(h, g):
    y = torch.tanh(h.float() / 4)
    return y.to(HALF), y > 0.5


def of_wide(h, g):
    return torch.tanh(h.float() * torch.ones_like(g, dtype=WIDE).cumsum(-1)).to(HALF)


def five(h, g):
    y = torch.sigmoid(h.float())
    return (y * y * y * y * y).to(HALF)


#: How many short functions each has, of those it makes.
SHORTS = {
    "a product of three": (situ, 3, 3),
    "one": (lambda h, g: torch.exp(-h.float().abs()).to(HALF), 1, 1),
    "an argument that is a sum": (
        lambda h, g: torch.tanh(h.float() + 1 - g.float()).to(HALF),
        1,
        1,
    ),
    "silu twice": (lambda h, g: (F.silu(h.float()) * F.silu(g.float())).to(HALF), 2, 2),
    "four factors": (
        lambda h, g: (-torch.sigmoid(h.float()) / torch.exp(g.float()) * 3).to(HALF),
        2,
        2,
    ),
    "views before and behind": (
        lambda h, g: (
            torch.tanh((p := h.float().chunk(2, -1))[0] / 25).mT * p[1].mT.sigmoid()
        ).to(HALF),
        2,
        2,
    ),
    "a view that is returned": (
        lambda h, g: ((y := torch.tanh(h.float())).to(HALF), y[:3]),
        0,
        1,
    ),
    "returned too": (also_returned, 0, 1),
    "compared too": (also_compared, 0, 1),
    "summed": (lambda h, g: (torch.tanh(h.float()) + 1).to(HALF), 0, 1),
    "in another function": (
        lambda h, g: torch.exp(40 * torch.tanh(h.float())).to(HALF),
        0,
        2,
    ),
    "of an fp32": (of_wide, 0, 1),
    "five factors": (five, 0, 1),
    "an fp32 result": (lambda h, g: torch.tanh(h.float() / 4), 0, 1),
}
FUNCTIONS = {
    getattr(torch.ops.aten, name).default for name in ("tanh", "sigmoid", "exp", "silu")
}


def shorts(nodes):
    found = [n for n in nodes if n.target in FUNCTIONS]
    return sum(n.meta.get("short", False) for n in found), len(found)


@pytest.mark.parametrize("name", SHORTS)
def test_functions_that_end_in_a_bf16(graph_of, name):
    call, taken, made = SHORTS[name]
    assert shorts(graph_of(call, on(40, 64), on(40, 64, seed=1))) == (taken, made)


#: The divisions and the products that each leaves.
DIVISIONS = {
    "in an argument and before a bf16": (situ, 0, 6),
    "of a bf16": (lambda h, g: h / 25, 0, 1),
    "before a sum that ends in a bf16": (
        lambda h, g: (h.float() / 25 + 1).to(HALF),
        0,
        1,
    ),
    "by a power of two": (lambda h, g: h.float() / -0.125, 0, 1),
    "an fp32 result": (lambda h, g: h.float() / 25, 1, 0),
    "an argument that is returned too": (
        lambda h, g: (torch.tanh(y := h.float() / 25).to(HALF), y),
        1,
        0,
    ),
    "in a full function": (lambda h, g: torch.tanh(h.float() / 25), 1, 0),
    "by a tensor": (lambda h, g: h / (g.abs() + 1), 1, 0),
    "by 0": (lambda h, g: h / 0, 1, 0),
    "of an integer": (lambda h, g: h.int() / 4, 1, 0),
}


@pytest.mark.parametrize("name", DIVISIONS)
def test_divisions_by_a_number(graph_of, name):
    call, divisions, products = DIVISIONS[name]
    nodes = graph_of(call, on(40, 64), on(40, 64, seed=1))
    aten = torch.ops.aten
    found = [sum(n.target is t.Tensor for n in nodes) for t in (aten.div, aten.mul)]
    assert found == [divisions, products]


def test_functions_are_full_where_maps_are_not_joined(graph_of):
    nodes = graph_of(situ, on(40, 64), on(40, 64, seed=1), joins=False, far=0)
    assert shorts(nodes) == (0, 3)


def test_functions_whose_gradient_follows_are_full(graph_of):
    h = on(40, 64).requires_grad_()
    assert shorts(graph_of(situ, h, on(40, 64, seed=1)))[0] == 0


def test_a_hint_lasts_for_its_call():
    assert _C.hint(True, False) == (False, False)
    assert _C.hint(False, False) == (True, False)


# ---- turns ----


def turned(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def both(x, c, s):
    y = turned(x)
    return x * c + y * s, y


@kernel
@km.tile_function
def rotated(x, c, s):
    return x * c + turn_halves(x) * s


#: Whether the turn lies heads first.
TURNS = {
    "a rotary embedding": (lambda x, c, s: x * c + turned(x) * s, True),
    "a formula of one's own": (lambda x, c, s: rotated(x, c, s) * c, False),
    "read by the script": (both, False),
    "read by a product": (lambda x, c, s: turned(x) @ x.mT, False),
    "a larger result": (lambda x, c, s: turned(x[:1]) * x, False),
}


@pytest.mark.parametrize("name", TURNS)
def test_a_turn_lies_as_the_maps_that_read_it(graph_of, name):
    call, first = TURNS[name]
    x = on(2, 40, 4 * 64).view(2, 40, 4, 64).transpose(1, 2)
    nodes = graph_of(call, x, on(1, 1, 40, 64, seed=1), on(1, 1, 40, 64, seed=2))
    (turn,) = [n for n in nodes if n.target is FORMULA]
    assert turn.meta.get("heads_first", False) == first
