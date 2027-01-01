"""Values of a whole row in a formula of one's own (km.row_sum and its like), against
torch in float64: one behind another, of broadcast operands, of a row that ends inside a
tile, with their gradients, in a graph, and where they cannot stand."""

import komorebi as km
import pytest
import torch
import torch.nn.functional as F

import komorebi_nn as knn

BF16, FP32 = torch.bfloat16, torch.float32
EPS = 1e-5


@km.tile_function
def centred(x, g):
    return (x - km.row_mean(x)) * g


@km.tile_function
def centred_slope(d, x, g):
    e = d * g
    return e - km.row_mean(e), d * (x - km.row_mean(x))


@km.tile_function
def layer(x):
    d = x - km.row_mean(x)
    return d * km.rsqrt(km.row_mean(d * d) + EPS)


@km.tile_function
def layer_slope(g, x):
    d = x - km.row_mean(x)
    r = km.rsqrt(km.row_mean(d * d) + EPS)
    y = d * r
    return r * (g - km.row_mean(g) - y * km.row_mean(g * y))


@km.tile_function
def rms(x, w):
    return x * km.rsqrt(km.row_mean(x * x) + EPS) * w


@km.tile_function
def rms_slope(g, x, w):
    r = km.rsqrt(km.row_mean(x * x) + EPS)
    y = x * r
    return r * (g * w - y * km.row_mean(g * w * y)), g * y


@km.tile_function
def softmax(x):
    e = km.exp(x - km.row_max(x))
    return e / km.row_sum(e)


@km.tile_function
def softmax_slope(g, x):
    e = km.exp(x - km.row_max(x))
    y = e / km.row_sum(e)
    return y * (g - km.row_sum(g * y))


def mean(x):
    return x.mean(-1, keepdim=True)


def centred_right(x, g):
    shape = torch.broadcast_shapes(x.shape, g.shape)
    return (x - mean(x.expand(shape))) * g


NORMS = {
    "centred": (knn.kernel(centred, grad=centred_slope), centred_right, 2),
    "layer": (
        knn.kernel(layer, grad=layer_slope),
        lambda x: F.layer_norm(x, x.shape[-1:], eps=EPS),
        1,
    ),
    "rms": (
        knn.kernel(rms, grad=rms_slope),
        lambda x, w: F.rms_norm(x, x.shape[-1:], eps=EPS) * w,
        2,
    ),
    "softmax": (
        knn.kernel(softmax, grad=softmax_slope),
        lambda x: F.softmax(x, -1),
        1,
    ),
}
SHAPES = [((64, 96), (64, 96)), ((40, 70), (70,)), ((2, 5, 33), (5, 1)), ((7,), (7,))]


@pytest.mark.parametrize("name", NORMS)
@pytest.mark.parametrize("of", SHAPES, ids=str)
@pytest.mark.parametrize("dtype", [BF16, FP32], ids=str)
def test_norms_with_their_gradients(close, name, of, dtype):
    call, right, count = NORMS[name]
    given = [torch.randn(s).to(dtype) for s in of[:count]]
    mine = [t.to("tt").requires_grad_() for t in given]
    torchs = [t.double().requires_grad_() for t in given]
    y, z = call(*mine), right(*torchs)
    assert y.dtype == dtype
    d = torch.randn(z.shape).to(dtype)
    y.backward(d.to("tt"))
    z.backward(d.double())
    rtol = 2e-2 if dtype == BF16 else 2e-5
    for a, b in zip([y, *(m.grad for m in mine)], [z, *(m.grad for m in torchs)]):
        close(a, b.to(dtype), rtol, rtol)


@km.tile_function
def extremes(x, w, k):
    low, high = km.row_min(x * k), km.row_max(x * k)
    return (x * k - low) / (high - low), high, km.row_sum(w), km.row_mean(k)


def test_of_numbers_and_of_broadcast_operands(close):
    x, w = torch.randn(3, 40, 70), torch.randn(40, 1)
    made = knn.kernel(extremes)(x.to("tt"), w.to("tt"), 0.5)
    low, high = (x / 2).amin(-1, keepdim=True), (x / 2).amax(-1, keepdim=True)
    want = ((x / 2 - low) / (high - low), high, 70 * w, torch.tensor(0.5))
    for mine, right in zip(made, want, strict=True):
        close(mine, right.expand(x.shape), 1e-5, 1e-5)


def test_integers_and_views(close):
    x, g = torch.randint(-9, 9, (64, 40)), torch.randn(40, 64)
    call, right, _ = NORMS["centred"]
    close(call(x.to("tt").mT, g.to("tt")), right(x.mT.float(), g))
    close(
        call(g.to("tt").flip(-1)[3:, ::2], 2.0),
        right(g.flip(-1)[3:, ::2], 2.0 + 0 * g[:1, ::2]),
    )


@pytest.mark.parametrize("join", [True, False])
def test_in_a_graph(close, join):
    call, right, _ = NORMS["centred"]

    def step(x, g, of):
        return of(x * 2, g) + 1

    given = torch.randn(2, 40, 70)
    made = torch.compile(step, backend="tt", options={"join": join})
    mine = [t.to("tt").requires_grad_() for t in given]
    torchs = [t.double().requires_grad_() for t in given]
    y, z = made(*mine, call), step(*torchs, right)
    y.sum().backward()
    z.sum().backward()
    for a, b in zip([y, *(m.grad for m in mine)], [z, *(m.grad for m in torchs)]):
        close(a, b.float(), 1e-5, 1e-5)


def test_where_it_cannot_stand():
    call = NORMS["centred"][0]
    with pytest.raises(RuntimeError, match="a row's value needs a tensor with a dim"):
        call(torch.tensor(1.0, device="tt"), 2.0)

    @km.tile_function
    def reduced(x):
        return x - km.reduce_sum(x)

    with pytest.raises(TypeError, match=r"write km\.row_sum|km\.row_sum\(x\)"):
        knn.kernel(reduced)(torch.ones(4, 4, device="tt"))
