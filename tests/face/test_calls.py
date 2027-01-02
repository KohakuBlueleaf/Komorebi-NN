"""The package's own calls: packed attention, block floats, decoding, statistics."""

import copy
import importlib
import itertools
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import forward_ad
from torch.utils._python_dispatch import TorchDispatchMode

import komorebi_nn as knn
from komorebi_nn import patches


def test_attention_with_key_lengths(close):
    q, k = torch.randn(2, 4, 5, 8), torch.randn(2, 2, 7, 8)
    lengths = [3, 7]
    out = knn.sdpa(q.to("tt"), k.to("tt"), k.to("tt"), key_lengths=lengths)
    for b, n in enumerate(lengths):
        wide = k[b : b + 1, :, :n].repeat_interleave(2, 1)
        close(out[b : b + 1], F.scaled_dot_product_attention(q[b : b + 1], wide, wide))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "shape", [(1, 3, 49, 40), (49, 40), (2, 1, 1, 40), (2, 3, 49, 1), (2, 3, 49, 40)]
)
def test_attention_whose_mask_learns(shape, dtype, close, counted):
    """One call each way, and the gradients of fp32, the mask's in its own dtype."""
    sizes = [(49, 32), (40, 32), (40, 32), (49, 32)]
    *given, w = (torch.randn(2, 3, *s).bfloat16() for s in sizes)
    given.append(torch.randn(shape).to(dtype))
    tt = [x.to("tt").requires_grad_() for x in given]
    cpu = [x.float().requires_grad_() for x in given]

    def call():
        out = F.scaled_dot_product_attention(*tt)
        return [out, *torch.autograd.grad(out, tt, w.to("tt"))]

    made, counts = counted(call)
    assert counts["attention"] == counts["attention_backward"] == 1
    assert made[-1].dtype == dtype
    out = F.scaled_dot_product_attention(*cpu)
    wanted = [out, *torch.autograd.grad(out, cpu, w.float())]
    for a, b in zip(made, wanted, strict=True):
        close(a.float(), b, 1e-2, 2e-2)


def test_packed_attention(close):
    at = [0, 3, 3, 9, 10]
    q, k, v = (torch.randn(10, 2, 8, requires_grad=True) for _ in range(3))
    tt = [t.detach().to("tt").requires_grad_() for t in (q, k, v)]
    for causal in (False, True):
        rows = [
            F.scaled_dot_product_attention(
                *(t[a:b].transpose(0, 1) for t in (q, k, v)), is_causal=causal
            ).transpose(0, 1)
            for a, b in zip(at[:-1], at[1:], strict=True)
            if b > a
        ]
        expected = torch.cat(rows)
        out = knn.sdpa_varlen(*tt, at, is_causal=causal)
        close(out, expected, 1e-4)
        w = torch.randn(10, 2, 8)
        grads = torch.autograd.grad(out, tt, w.to("tt"))
        for g, e in zip(
            grads, torch.autograd.grad(expected, (q, k, v), w), strict=True
        ):
            close(g, e, 1e-3, 1e-4)


def test_block_floats(close):
    model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8))
    x = torch.randn(4, 32)
    expected = model(x)
    model.to("tt")
    assert knn.block_float_linears(model, skip=("2",)) == ["0"]
    assert knn.storage_format(model[0].weight) == "bfp8"
    close(model(x.to("tt")), expected, 0.05, 0.05)
    with torch.no_grad():
        model[0].weight.add_(1)
    assert knn.storage_format(model[0].weight) != "bfp8"


@pytest.mark.parametrize("name, bits", [("bfp8", 7), ("bfp4", 3)])
def test_a_block_float_is_the_nearest(name, bits):
    x = torch.randn(3, 33, 70) * torch.exp2(torch.randint(-9, 9, (3, 33, 70)).float())
    x[0, 0, :4] = torch.tensor([2.0, 2.0**-127, 0.0, -0.0])
    on = knn.block_float_(x.to("tt"), name)
    rows = nn.functional.pad(x, (0, 10)).reshape(-1, 16).double()
    rows[rows.abs() < 2.0**-126] = 0
    top = torch.frexp(rows.abs().amax(1, keepdim=True)).exponent - bits
    unit = torch.exp2(top.double())
    most = 2**bits - 1
    held = (rows / unit).round().clamp(-most, most) * unit
    held = held.reshape(3, 33, 80)[..., :70].float()
    assert torch.equal(on.cpu(), held)
    # other calls read it, and it stays; a product by it is the held weight's
    assert torch.equal((on[1:, 3:9] + 0).cpu(), held[1:, 3:9])
    assert knn.storage_format(on) == name
    y = torch.randn(2, 70)
    got = nn.functional.linear(y.to("tt"), on[2]).cpu()
    assert (got - nn.functional.linear(y, held[2])).norm() < 1e-4 * got.norm()
    assert knn.storage_format(on) == name


def test_a_weight_an_embedding_shares_stays():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Embedding(40, 32)
            self.first, self.second = nn.Linear(32, 32), nn.Linear(32, 32)
            self.second.weight = self.first.weight
            self.head = nn.Linear(32, 40, bias=False)
            self.head.weight = self.table.weight

    model = Tied().to("tt")
    assert model.head.weight is model.table.weight
    assert knn.block_float_linears(model) == ["first", "second"]
    assert knn.storage_format(model.first.weight) == "bfp8"
    assert knn.storage_format(model.table.weight) != "bfp8"
    # another tensor over the same memory
    model.head.weight = nn.Parameter(model.table.weight.detach())
    assert "head" not in knn.block_float_linears(model)
    knn.block_float_(model.head.weight)
    assert knn.storage_format(model.table.weight) == "bfp8"


def test_a_block_float_is_split_along_its_rows_by_whole_tiles():
    layer = nn.Linear(48, 64).to("tt")
    knn.block_float_(layer.weight.detach())
    with pytest.raises(RuntimeError, match="16 neighbours share an exponent"):
        knn.place(layer, weight=1)
    knn.place(layer, weight=0)
    assert knn.storage_format(layer.weight) == "bfp8"


def test_a_block_float_split_along_its_rows(cards, close):
    layer, x = nn.Linear(128, 64), torch.randn(8, 128)
    on_tt = copy.deepcopy(layer).to("tt")
    knn.block_float_(on_tt.weight.detach())
    given = on_tt(x.to("tt")).cpu()
    knn.place(on_tt, weight=1)
    assert knn.storage_format(on_tt.weight) == "bfp8"
    assert knn.placement(on_tt.weight) == (
        "Sharded(dim=1)" if cards > 1 else "Replicated"
    )
    close(on_tt(x.to("tt")), given, 1e-5, 1e-5)


def test_decode_loop():
    loop = knn.DecodeLoop(
        lambda t: t * 2, torch.ones(1, device="tt"), lambda out, _: out, read_every=3
    )
    assert [int(v) for v in loop.run(5)] == [2, 4, 8, 16, 32]
    loop.reset(torch.ones(1, device="tt"))
    assert [int(v) for v in loop.run(9, stop=lambda v: v >= 8)] == [2, 4, 8]


def test_statistics():
    a = torch.randn(100)
    stats = knn.diff_stats(a.to("tt"), a)
    assert stats["abs_max"] == 0 and stats["nonfinite"] == 0
    assert "cos 1.0" in knn.format_stats(stats)


def test_device_module():
    assert torch.tt.is_available() and torch.tt.device_count() == 1
    assert torch.tt.current_device() == 0 and torch.tt.mesh_size() == knn.cards()
    torch.tt.synchronize()
    free, total = torch.tt.mem_get_info()
    assert 0 < free <= total


def test_accelerator():
    """What offloading libraries ask of the device in use."""
    x = torch.ones(1000, device="tt") + 1  # a constant alone may take none
    torch.accelerator.empty_cache()
    torch.accelerator.synchronize()
    assert torch.accelerator.memory_allocated() == torch.tt.memory_allocated() >= 4000
    free, total = torch.accelerator.get_memory_info()
    assert 0 < free < total
    with torch.tt.stream(torch.tt.Stream()):
        x.record_stream(torch.tt.current_stream())
    event = torch.tt.Event()
    event.record()
    assert event.query()


def test_small_reads_move_nothing():
    steps = torch.arange(1000, 0, -20, device="tt")
    before = knn.counters().get("move", 0)
    assert steps[3].item() == 940
    assert steps[::7].tolist() == list(range(1000, 0, -140))
    assert knn.counters().get("move", 0) == before


@pytest.mark.parametrize("scale", [2, 3, 1.5])
def test_enlarging_is_one_move(scale, close):
    x = torch.randn(2, 8, 6, 10).to(memory_format=torch.channels_last)
    y = x.to("tt")
    before = knn.counters()
    out = torch.nn.functional.interpolate(y, scale_factor=scale)
    after = knn.counters()
    close(out, torch.nn.functional.interpolate(x, scale_factor=scale))
    if isinstance(scale, int):
        assert after["calls"] - before["calls"] == 1
        assert after.get("uploads", 0) == before.get("uploads", 0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_indexed_writes_into_channels_last(dtype, close):
    x = torch.randn(2, 3, 4, 5, dtype=dtype).to(memory_format=torch.channels_last)
    at = torch.tensor([2, 0])
    y = x.to("tt")
    close(y, x)
    x[:, at] = 7.0
    y[:, at.to("tt")] = 7.0
    close(y, x)
    close(torch.cat([y, y], 1), torch.cat([x, x], 1))


def test_a_value_a_channel_spread_over_pixels_lies_as_images_do(close):
    """As the gradient of a mean over them is, to which the branches of residual blocks
    are added in place: in another order each addition would turn an image."""
    x = torch.randn(4, 40)
    y = x.to("tt")

    def spread(x):
        return x[:, :, None, None].expand(4, 40, 8, 6) / 48

    def pixels(image):
        return image.permute(0, 2, 3, 1).reshape(-1, 40)

    lies = pixels(spread(y))
    before = knn.counters()
    out = torch.cat([lies, lies])
    after = knn.counters()
    assert after["calls"] - before["calls"] == 1  # of whole rows, each a pixel's
    close(out, torch.cat([pixels(spread(x))] * 2))
    f = torch.randn(4, 40, 8, 6)
    close(spread(y).add_(f.to("tt")), spread(x) + f)
    for other in (torch.randn(4, 1, 8, 6), torch.randn(1, 40, 1, 1), f):
        close(spread(y) * other.to("tt"), spread(x) * other)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_pieces_that_follow_one_another_are_one(close, dim):
    """All of a tensor joined again is that tensor, until one of the two is written."""
    x = torch.randn(6, 64, 96)
    y = x.to("tt") * 1
    whole = torch.cat(y.chunk(3, dim), dim)
    again = torch.stack(y.unbind(dim), dim)
    y.add_(1)
    whole.mul_(2)
    close(y, x + 1)
    close(whole, x * 2)
    close(again, x)
    a, b, c = x.chunk(3, dim)
    p, q, r = again.chunk(3, dim)
    close(torch.cat([p, q, p, r], dim), torch.cat([a, b, a, c], dim))
    close(torch.cat([r, q, p], dim), torch.cat([c, b, a], dim))
    close(
        torch.stack(again.unbind(dim)[::2], dim), torch.stack(x.unbind(dim)[::2], dim)
    )


@pytest.mark.parametrize("keep", [False, True])
def test_reductions_of_what_lies_in_another_order(close, keep):
    x = torch.randn(4, 40, 64)
    y = x.to("tt") * 1
    image, w = torch.randn(3, 5, 9, 7), torch.randn(16, 5, 3, 3)
    pixels = F.conv2d(image, w)
    for a, b in (
        (x.transpose(1, 2), y.transpose(1, 2)),
        (x.permute(2, 0, 1), y.permute(2, 0, 1)),
        (pixels, F.conv2d(image.to("tt"), w.to("tt"))),
    ):
        for dim in (0, 1, 2, (0, 1), (0, 2), (1, 2)):
            close(b.sum(dim, keep), a.sum(dim, keep))
            close(b.sum(dim, True).expand(b.shape) / 3 + b, a.sum(dim, True) / 3 + a)
        for dim in (0, 1, 2):
            values, places = b.max(dim, keep)
            close(values, a.max(dim, keep)[0])
            assert torch.equal(places.cpu(), a.max(dim, keep)[1])


@pytest.mark.parametrize("sizes", [(2, 2, 2), (2, 2, 2, 2), (3, 5, 1, 2)])
def test_joined_tensors_have_torchs_strides(close, sizes):
    """Of pieces of a permuted tensor: view() and is_contiguous() ask for them."""
    x = torch.arange(float(torch.Size(sizes).numel())).reshape(sizes)
    y, rank = x.to("tt"), len(sizes)
    for order in itertools.permutations(range(rank)):
        for dim in range(rank):
            for pieces in (lambda t, d: t.unbind(d), lambda t, d: t.chunk(1, d)):
                a, b = pieces(x.permute(order), dim), pieces(y.permute(order), dim)
                for join in (torch.stack, torch.cat):
                    at = min(dim, a[0].dim() - 1)
                    right, ours = join(a, at), join(b, at)
                    assert ours.stride() == right.stride(), (order, dim)
                    close(ours, right)


@pytest.mark.parametrize(
    "tokens, heads, width", [(64, 4, 64), (50, 3, 32), (32, 6, 50)]
)
def test_heads_that_lie_joined(close, tokens, heads, width):
    """What a model does to them before attention: a norm of each head, half its width
    turned, some of the heads or tokens, and back to lines."""
    x = torch.randn(2, tokens, heads * width)
    y = x.to("tt") * 1

    def split(x):
        return x.view(2, tokens, heads, width)

    def normed(x):
        return split(x) * split(x).pow(2).mean(-1, True).add(1e-6).rsqrt()

    def turned(x):
        a, b = normed(x).transpose(1, 2).chunk(2, -1)
        return torch.cat([-b, a], -1) * 0.5 + normed(x).transpose(1, 2)

    close(split(y).sum((1, 3)), split(x).sum((1, 3)))
    close(split(y).amax(-1), split(x).amax(-1))
    for f in (normed, turned, lambda x: normed(x).flatten(2) + x):
        close(f(y), f(x))
    for dim in (1, 2):
        close(
            torch.cat([split(y) * 2, split(y)[:, :, :1].expand_as(split(y))], dim),
            torch.cat([split(x) * 2, split(x)[:, :, :1].expand_as(split(x))], dim),
        )
    close(split(y)[:, :, 1:].add(1).flatten(2), split(x)[:, :, 1:].add(1).flatten(2))


@pytest.mark.parametrize("norm", ["batch", "group", "layer"])
def test_norms_keep_the_weights_gradients_whole(norm):
    """With x in bf16 the gradients of fp32 weights are sums in fp32."""
    x, g = (torch.randn(8, 32, 16, 32).bfloat16() for _ in range(2))
    w, b = torch.rand(32) + 0.5, torch.randn(32)
    call = {
        "batch": lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True),
        "group": lambda x, w, b: F.group_norm(x, 4, w, b),
        "layer": lambda x, w, b: F.layer_norm(x, (32,), w, b),
    }[norm]

    def grads(x, g, w, b):
        weights = [v.requires_grad_() for v in (w, b)]
        return torch.autograd.grad(call(x, *weights), weights, g)

    ours = grads(*(v.to("tt") for v in (x, g, w, b)))
    for got, right in zip(
        ours, grads(*(v.double() for v in (x, g, w, b))), strict=True
    ):
        assert got.dtype == torch.float32
        assert (got.cpu() - right).abs().max() < 1e-5 * right.abs().max()


NORMS = {
    "layer": lambda x, w: F.layer_norm(x, x.shape[-1:], w),
    "rms": lambda x, w: F.rms_norm(x, x.shape[-1:], w, 1e-5),
}


@pytest.mark.parametrize("norm", NORMS)
def test_a_norm_with_and_without_a_gradient(norm, close):
    """Alone it makes no statistics; what follows on the same tensors has its own."""
    call, x, w = NORMS[norm], torch.randn(3, 40, 64), torch.rand(64) + 0.5
    y, v, right = x.to("tt"), w.to("tt"), call(x, w)
    with torch.inference_mode():
        close(call(y, v), right, 1e-5, 1e-5)
    learnt = [t.clone().requires_grad_() for t in (x, w)]
    ours = [t.clone().requires_grad_() for t in (y, v)]
    for _ in range(3):
        assert not call(y, v).requires_grad
        with torch.no_grad():
            close(call(*ours), right, 1e-5, 1e-5)
        got = torch.autograd.grad(call(*ours).square().sum(), ours)
        want = torch.autograd.grad(call(*learnt).square().sum(), learnt)
        for a, b in zip(got, want, strict=True):
            close(a, b, 1e-3, 1e-3)
    with forward_ad.dual_level():
        made = call(forward_ad.make_dual(y, y.cos()), v)
        want = call(forward_ad.make_dual(x, x.cos()), w)
        tangents = [forward_ad.unpack_dual(t).tangent for t in (made, want)]
        close(*tangents, 1e-4, 1e-4)
    close(torch.func.vmap(call, (0, None))(y, v), right, 1e-5, 1e-5)


@pytest.mark.parametrize("norm", NORMS)
def test_a_norm_is_seen_by_what_records(norm, close):
    call, w = NORMS[norm], torch.rand(64) + 0.5

    class Seen(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            ops.append(op.overloadpacket.__name__)
            return op(*args, **(kwargs or {}))

    ops, x = [], torch.randn(3, 40, 64)
    with Seen():
        call(x.to("tt"), w.to("tt"))
    assert {"layer": "native_layer_norm", "rms": "_fused_rms_norm"}[norm] in ops
    compiled = torch.compile(call, backend="tt", dynamic=norm == "layer")
    for rows in (40, 40, 7, 64):
        x = torch.randn(3, rows, 64)
        close(compiled(x.to("tt"), w.to("tt")), call(x, w), 1e-5, 1e-5)
    leaf = w.to("tt").requires_grad_()
    made = torch.autograd.grad(compiled(x.to("tt"), leaf).sum(), leaf)[0]
    w.requires_grad_()
    close(made, torch.autograd.grad(call(x, w).sum(), w)[0], 1e-3, 1e-3)


def test_a_layer_norm_of_no_dims():
    with pytest.raises(RuntimeError, match="at least 1-dimensional"):
        F.layer_norm(torch.zeros(4, 4, device="tt"), ())


def test_a_library_is_changed_when_it_is_imported(tmp_path, monkeypatch):
    """And one that has changed since is left as it is."""
    (tmp_path / "knn_late.py").write_text("def ask():\n    return False\n")
    (tmp_path / "knn_other.py").write_text("")

    def change(module):
        ask = module.ask
        module.ask = lambda: not ask()

    monkeypatch.syspath_prepend(tmp_path)
    for name in ("knn_late", "knn_other"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    finder = patches._AfterImport({"knn_late": change, "knn_other": change})
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    assert importlib.import_module("knn_late").ask()
    assert not hasattr(importlib.import_module("knn_other"), "ask")
    assert not finder.changes


def test_a_script_for_cuda_with_its_name_replaced():
    model = nn.Linear(8, 8).to("tt")
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.tt.amp.GradScaler(init_scale=16.0)
    with torch.tt.amp.autocast():
        y = model(torch.ones(2, 8, device="tt"))
    assert y.dtype == torch.bfloat16
    scaler.scale(y.sum()).backward()
    before = model.weight.detach().cpu()
    scaler.step(optimizer)
    scaler.update()
    assert not torch.equal(before, model.weight.detach().cpu())
    states = torch.tt.get_rng_state_all()
    a = torch.rand(4, device="tt")
    torch.tt.set_rng_state_all(states)
    assert torch.equal(a, torch.rand(4, device="tt"))
