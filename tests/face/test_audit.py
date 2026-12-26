"""komorebi_nn.audit: right calls are called right, planted faults are found."""

import komorebi as km
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import komorebi_nn as knn
from komorebi_nn import auditing, judging

BF16 = torch.bfloat16


@km.tile_function
def gated(h, g):
    return km.silu(h) * g


@km.tile_function
def slopes(d, h, g):
    s = km.sigmoid(h)
    return d * g * s * (1 + h * (1 - s)), d * km.silu(h)


class Block(nn.Module):
    """Attention and a gated layer that a user's formula gates."""

    def __init__(self):
        super().__init__()
        self.norm, self.qkv = nn.LayerNorm(64), nn.Linear(64, 192)
        self.up, self.down = nn.Linear(64, 128), nn.Linear(64, 64)
        self.gate = knn.kernel(gated, grad=slopes)

    def forward(self, x):
        parts = self.qkv(self.norm(x)).chunk(3, -1)
        q, k, v = (t.unflatten(-1, (4, 16)).transpose(1, 2) for t in parts)
        x = x + F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return x + self.down(self.gate(*self.up(x).chunk(2, -1)))


def trained(where=None, **how):
    torch.manual_seed(0)
    model = nn.Sequential(Block(), Block()).to("tt")
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3, fused=True)
    x = torch.randn(2, 32, 64, device="tt")
    with knn.audit(where=where, **how) as a:
        with torch.autocast("tt", dtype=BF16):
            loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
    return a


def test_a_training_step_is_right():
    a = trained()
    assert {c.verdict for c in a.calls} == {"rounding"}, str(a)
    assert not a.unseen
    seen = {c.operator for c in a.calls}
    for name in ("formula", "formula_gradients", "linear", "_fused_adamw_"):
        assert name in seen
    assert any("dot_product" in n and "backward" in n for n in seen)
    places = {(c.module, c.backward) for c in a.calls}
    assert ("1.qkv", False) in places
    assert ("1.qkv", True) in places
    assert all("test_audit.py:" in c.line for c in a.calls if not c.backward)
    assert "does not say that the model equals" in str(a)


def test_where():
    a = trained("1.qkv")
    assert a.passed
    assert {c.module for c in a.calls} == {"1.qkv"}
    b = trained("linear", feed="cpu")
    assert {c.operator for c in b.calls} == {"linear"}
    assert "replaced by the CPU's" in str(b)


def turned(y):
    y[:, :32, :32] = y[:, :32, :32].flip(1)


def one_off(y):
    y.view(-1)[1000] += y.std() * 3


def larger(y):
    y *= 1.03


@pytest.mark.parametrize("plant", [None, turned, one_off, larger])
def test_a_fault_is_told_from_rounding(plant):
    x, w = torch.randn(2, 64, 64).to(BF16), torch.randn(64, 64).to(BF16)
    y = (x.float() @ w.float()).to(BF16)
    if plant:
        plant(y)
    (verdict,), _ = judging.judged(torch.ops.aten.matmul.default, (x, w), {}, [y])
    assert verdict.right == (plant is None), verdict


def test_a_sample_misses_no_column():
    x = torch.randn(64, 64).to(BF16)
    y = (x.float() * 2).to(BF16)
    y[:, 33] = 0
    two = torch.ops.aten.mul.Scalar
    (verdict,), _ = judging.judged(two, (x, 2.0), {}, [y], elements=2048)
    assert verdict.elements < verdict.of
    assert not verdict.right


def test_a_sum_that_cancels_is_rounding():
    x = torch.randn(32, 64).to(BF16)
    x = torch.cat([x, -x * 1.0], 1)
    y = x.float().sum(1) + 0.004  # far off as a part of 0, near for its terms
    add = torch.ops.aten.sum.dim_IntList
    (verdict,), _ = judging.judged(add, (x, [1]), {}, [y])
    assert verdict.relative > 1
    assert verdict.right


@pytest.mark.parametrize("backward", [False, True])
def test_the_first_nan(backward):
    x = torch.ones(8, 8, device="tt", requires_grad=backward)
    with pytest.raises(knn.NotFinite, match=r"test_audit.py:\d+"), knn.audit("nan"):
        if backward:
            (x - x.detach()).square().sum(-1).sqrt().sum().backward()
        else:
            (x - 2).log()
    assert not auditing.ACTIVE


def test_masks_are_no_fault():
    ones = torch.ones(8, 8, device="tt")
    with knn.audit("nan", stop=False) as a:
        mask = torch.full((8, 8), -torch.inf, device="tt").triu(1)
        (ones + mask).softmax(-1)
        ones.masked_fill(ones > 0, -torch.inf)
    assert not [c for c in a.calls if c.verdict != "rounding"], str(a)
    with knn.audit("nan", stop=False) as a:
        torch.full((8, 8), -torch.inf, device="tt").softmax(-1)  # nothing to attend to
        ones.div(0)
    assert [c.verdict for c in a.calls if c.verdict != "rounding"] == ["nan", "inf"]


def test_a_compiled_model_is_seen():
    block = torch.compile(Block().to("tt"))
    x = torch.randn(2, 32, 64, device="tt")
    block(x)
    with knn.audit() as a:
        block(x)
    assert {"norm", "qkv", "up", "down"} <= {c.module for c in a.calls}
