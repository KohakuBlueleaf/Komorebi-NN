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


def test_a_norm_by_the_root_mean_square():
    norm = nn.RMSNorm(64, eps=1e-6, device="tt")
    x = torch.randn(4, 32, 64, device="tt", dtype=BF16, requires_grad=True)
    with knn.audit() as a, torch.autocast("tt", dtype=BF16):
        norm(x).square().sum().backward()
    assert any("rms_norm_backward" in c.operator for c in a.calls), str(a)
    assert {c.verdict for c in a.calls} == {"rounding"}, str(a)


def test_where():
    a = trained("1.qkv")
    assert a.passed
    assert {c.module for c in a.calls} == {"1.qkv"}
    b = trained("linear", feed="cpu")
    assert {c.operator for c in b.calls} == {"linear"}
    assert "replaced by the CPU's" in str(b)


def test_an_optimizer_is_judged_by_a_sample():
    old = [torch.randn(300, 400), torch.randn(7)]
    grads, first, second = ([torch.rand_like(p) for p in old] for _ in range(3))
    new = [[x.clone() for x in xs] for xs in (old, grads, first, second)]
    steps = [torch.tensor(3.0) for _ in old]
    how = {"lr": 1e-3, "beta1": 0.9, "beta2": 0.99, "weight_decay": 0.1, "eps": 1e-8}
    how |= {"amsgrad": False, "maximize": False}
    func = torch.ops.aten._fused_adamw_.default
    func(*new, [], steps, **how)
    given = (old, grads, first, second, [], [torch.tensor(3.0) for _ in old])
    out = judging.results_of(func, None, (*new, [], steps), how)
    verdicts, _ = judging.judged(func, given, how, out, elements=1 << 10)
    told = [v for v in verdicts if v is not None]
    assert told[0].elements < told[0].of
    assert all(v.right for v in told), told
    new[0][0][5] *= 1.01
    verdicts, _ = judging.judged(func, given, how, out, elements=1 << 10)
    assert any(not v.right for v in verdicts if v is not None)


@pytest.mark.parametrize(
    "held", [(torch.float16, BF16), (torch.float64, torch.float32)]
)
def test_a_type_is_judged_as_it_is_held(held):
    named, real = held
    x = torch.rand(64, 64).to(real).to(named)
    y = x.double().exp().to(real).to(named)
    exp = torch.ops.aten.exp.default
    (verdict,), _ = judging.judged(exp, (x,), {}, [y])
    assert verdict.right, verdict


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


def test_a_long_sum_in_fp32_is_rounding():
    """Added one after another, where the terms cancel."""
    x = torch.randn(4, 1 << 16)
    x -= x.mean(1, keepdim=True)
    add = torch.ops.aten.sum.dim_IntList
    steps = x.cumsum(1)[:, -1]
    (verdict,), _ = judging.judged(add, (x, [1]), {}, [steps])
    assert verdict.right, verdict
    (verdict,), _ = judging.judged(add, (x, [1]), {}, [steps + 1])
    assert not verdict.right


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


def test_a_sample_is_right_and_sees_a_wrong_tile():
    """Each operator that is checked by a part of its inputs, whole and with a fault."""
    aten = torch.ops.aten
    d = "tt"
    x, w = torch.randn(4, 512, 256, dtype=BF16), torch.randn(320, 256, dtype=BF16)
    b, dy = torch.randn(320, dtype=BF16), torch.randn(4, 512, 320, dtype=BF16)
    im, k = (
        torch.randn(2, 64, 32, 32, dtype=BF16),
        torch.randn(96, 64, 3, 3, dtype=BF16),
    )
    dim, bk = torch.randn(2, 96, 32, 32, dtype=BF16), torch.randn(96, dtype=BF16)
    q = torch.randn(2, 8, 512, 32, dtype=BF16)
    how = ([1, 1], [1, 1], [1, 1], False, [0, 0], 1)
    attention = aten._scaled_dot_product_fused_attention_overrideable
    # what else a gradient of attention is given: out, lse, two offsets, ...
    rest = (q, q[..., 0], q[:, 0, 0, 0], q[:, 0, 0, 0], 512, 512, 0.0)
    seeds = (torch.zeros(1), torch.zeros(1))
    every = [True, True, True]
    calls = [
        (aten.linear.default, (x, w, b)),
        (aten.bmm.default, (x, x.mT.contiguous())),
        (aten.linear_backward.default, (x, dy, w, every)),
        (aten.convolution.default, (im, k, bk, *how)),
        (aten.convolution_backward.default, (dim, im, k, [96], *how, every)),
        (attention.default, (q, q, q)),
        (attention.default, (q, q, q, None, 0.0, True)),
        (aten.gelu.default, (x,)),
    ]
    back = aten._scaled_dot_product_fused_attention_overrideable_backward.default
    for causal in (False, True):
        given = (q, q, q, q, None, [True, True, True, False], *rest, causal, *seeds)
        calls.append((back, given))
    work, judging.WORK = judging.WORK, 1 << 20
    try:
        for func, args in calls:
            there = torch.utils._pytree.tree_map(
                lambda t: t.to(d) if isinstance(t, torch.Tensor) else t, args
            )
            out = func(*there)
            out = list(out) if isinstance(out, (tuple, list)) else [out]
            if func is attention.default:
                out = out[:1]
            verdicts, _ = judging.judged(func, args, {}, out, 1 << 16)
            told = [v for v in verdicts if v is not None]
            assert told, func
            assert all(v.right for v in told), (func, told)
            assert any(v.elements < v.of for v in told), func
            for i, y in enumerate(out):
                if y is None or y.dim() < 2:
                    continue
                bad = [t if t is None else t.cpu().clone() for t in out]
                # a tile: 32 rows, or 32 channels, by 32 of what they hold
                image = "convolution" in func.name() and y.size(0) == 2
                rows = bad[i].transpose(0, 1) if image else bad[i]
                rows = rows.flatten(1) if y.dim() == 4 else rows.flatten(0, -2)
                rows[32:64, :32] = rows[32:64, :32].flip(0)
                if image:
                    rows = rows.view(y.size(1), y.size(0), *y.shape[2:]).transpose(0, 1)
                bad[i] = rows.reshape(y.shape)
                verdicts, _ = judging.judged(func, args, {}, bad, 1 << 16)
                if "attention" not in func.name():  # a head may lie outside the sample
                    assert not verdicts[i].right, (func, i, verdicts[i])
    finally:
        judging.WORK = work
