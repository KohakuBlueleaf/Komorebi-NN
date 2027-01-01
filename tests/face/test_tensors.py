"""Tensors as torch users handle them: making, viewing, writing, printing, saving."""

import copy
import io
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

DTYPES = [
    torch.float32,
    torch.bfloat16,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
    torch.complex64,
]


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(), (0,), (3, 0, 2), (1,), (5, 7), (2, 3, 4, 5)])
def test_round_trip(dtype, shape):
    x = torch.randint(0, 2, shape).to(dtype)
    y = x.to("tt")
    assert (y.dtype, y.shape, y.device.type) == (dtype, x.shape, "tt")
    assert torch.equal(y.cpu(), x)
    assert torch.equal(y.clone().cpu(), x)


def test_making():
    assert torch.randn(3, 4, device="tt").shape == (3, 4)
    assert torch.equal(torch.ones(2, 3, device="tt").cpu(), torch.ones(2, 3))
    assert torch.equal(torch.arange(5, device="tt").cpu(), torch.arange(5))
    assert torch.equal(torch.full((2,), 7, device="tt").cpu(), torch.full((2,), 7))
    assert torch.equal(torch.eye(3, device="tt").cpu(), torch.eye(3))
    x = torch.tensor([[1.5, 2], [3, 4]], device="tt")
    assert x.tolist() == [[1.5, 2], [3, 4]] and x[1, 0].item() == 3
    with torch.device("tt"):
        assert torch.nn.Linear(2, 3).weight.device.type == "tt"


VIEWS = {
    "slice": lambda x: x[1:3, :, ::2],
    "select": lambda x: x[:, 2],
    "transpose": lambda x: x.transpose(0, 2),
    "permute": lambda x: x.permute(2, 0, 1),
    "diagonal": lambda x: x.diagonal(0, 0, 1),
    "unfold": lambda x: x.unfold(2, 2, 2),
    "reshape": lambda x: x.view(4, 30),
    "narrow": lambda x: x.narrow(1, 1, 3).transpose(0, 1),
    "unsqueeze": lambda x: x[:, None, 1],
    "unflatten": lambda x: x.unflatten(2, (2, 3)).transpose(1, 3),
}


@pytest.mark.parametrize("name", VIEWS)
def test_views_alias(name, close):
    view = VIEWS[name]
    x = torch.randn(4, 5, 6)
    y = x.to("tt")
    a, b = view(x), view(y)
    assert (b.shape, b.stride(), b.storage_offset()) == (
        a.shape,
        a.stride(),
        a.storage_offset(),
    )
    close(b, a)
    a.mul_(2).add_(1)
    b.mul_(2).add_(1)
    close(y, x)
    x[0] = 3
    y[0] = 3
    close(b, a)


def test_writes(close):
    x = torch.arange(24.0).view(4, 6)
    y = x.to("tt")
    for t in (x, y):
        t[:, 1:3] += 1
        t[2] = torch.arange(6.0, device=t.device)
        t[t > 20] = 0
        t[torch.tensor([0, 3], device=t.device), 1] = 9
        t[1:3, ::2].copy_(t[:2, 1::2].clone())
        t.t()[0].zero_()
        t.scatter_(1, torch.tensor([[1], [0]], device=t.device), -1.0)
    close(y, x)


def test_overlapping_copy(close):
    x = torch.arange(20.0)
    y = x.to("tt")
    y[1:].copy_(y[:-1].clone())
    close(y[1:], x[:-1])
    y = x.to("tt")
    y.add_(y.flip(0))
    close(y, x + x.flip(0))


def test_copies_of_conjugates(close):
    z = torch.randn(3, 4, dtype=torch.complex64)
    copies = (
        lambda t: t.copy_(t.conj()),
        lambda t: t.imag.copy_(t.conj().imag),
        lambda t: t.clone().copy_(t.conj()),
        lambda t: torch.stack([t, t])[1].copy_(t.conj()),
    )
    for copied in copies:
        close(copied(z.to("tt").clone()), copied(z.clone()))


@pytest.mark.parametrize("shape", [(), (7,), (64, 64), (2, 3, 8, 8)])
def test_a_copy_over_a_whole_tensor(shape):
    """The two hold one memory until either is written, by itself or by a view."""

    def written(x, y):
        part, other = x.view(-1), y.view(-1)
        x.copy_(y)
        seen = [part.clone()]
        y.add_(1)
        other[0] = 5
        seen += [x.clone(), y.clone()]
        x.mul_(2)
        part[-1] = 9
        seen += [x.clone(), y.clone()]
        x.copy_(y)
        z = y.clone()
        y.copy_(z)
        del z
        y.sub_(1)
        return [*seen, x, y]

    a, b = torch.randn(shape), torch.randn(shape)
    ours = written(a.to("tt"), b.to("tt"))
    for one, right in zip(ours, written(a, b), strict=True):
        assert torch.equal(one.cpu(), right)


def test_a_copy_over_a_constant_is_its_own():
    for made in (torch.zeros, torch.ones):
        x, y = made(64, 64, device="tt"), torch.randn(64, 64)
        there = y.to("tt")
        x.copy_(there)
        there.add_(1)
        assert torch.equal(x.cpu(), y)


def test_copies_are_apart(close):
    x = torch.randn(4, 8)
    y = x.to("tt")
    a, b = y.clone(), copy.deepcopy(y)
    y.zero_()
    a[0] += 1
    close(b, x)
    close(a[1:], x[1:])
    close(a[0], x[0] + 1)


def test_broadcasting(close):
    a, b = torch.randn(3, 1, 5), torch.randn(4, 1)
    close(a.to("tt") * b.to("tt") + 2, a * b + 2)
    close(torch.where(a.to("tt") > 0, b.to("tt"), 0.0), torch.where(a > 0, b, 0.0))
    with pytest.raises(RuntimeError, match="size of tensor a"):
        a.to("tt") + torch.ones(2, 3, device="tt")


def test_promotion(close):
    i, f = torch.arange(1, 7), torch.randn(6)
    h = f.bfloat16()
    for op in (torch.add, torch.mul, torch.true_divide, torch.sub, torch.eq):
        for a, b in ((i, f), (f, h), (i, i), (i, 2), (i, 2.5), (h, 2.5)):
            on = b.to("tt") if isinstance(b, torch.Tensor) else b
            close(op(a.to("tt"), on), op(a, b), 1e-2, 1e-2)


def test_empty_and_scalar(close):
    e = torch.empty(0, 4)
    t = e.to("tt")
    assert t.sum().item() == 0 and (t @ torch.ones(4, 2, device="tt")).shape == (0, 2)
    assert torch.cat([t, torch.ones(1, 4, device="tt")]).shape == (1, 4)
    assert t.mean().isnan().item() and t.sum(0).tolist() == [0, 0, 0, 0]
    with pytest.raises((RuntimeError, IndexError)):
        t.max()
    s = torch.tensor(3.0, device="tt")
    assert (s * 2).item() == 6 and s.sum().shape == () and float(s) == 3
    close(s + torch.ones(2, 2, device="tt"), torch.full((2, 2), 4.0))


def test_integers_wrap_and_are_exact():
    big = torch.tensor([2**31 - 1, -(2**31), 123456789], device="tt")
    assert (big - 1 + 1).tolist() == [2**31 - 1, -(2**31), 123456789]
    x = torch.tensor([100, 127], dtype=torch.int8)
    assert torch.equal((x.to("tt") + x.to("tt")).cpu(), x + x)
    x = torch.tensor([3, 250], dtype=torch.uint8)
    assert torch.equal((x.to("tt") - 10).cpu(), x - 10)


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1, 2**53 + 1, 2**63 - 1, -(2**63)])
def test_integer_out_of_range(value):
    x = torch.tensor([3, 1], device="tt")
    for enter in (
        lambda: torch.tensor([1, value]).to("tt"),
        lambda: torch.full((2,), value, device="tt"),
        lambda: x + value,
        lambda: x.masked_fill(x > 1, value),
        lambda: x.__setitem__(0, value),
    ):
        with pytest.raises(RuntimeError, match=f"the integer {value} does not fit"):
            enter()
    assert x.tolist() == [3, 1]


INTEGERS = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "neg": lambda a, b: -a,
    "abs": lambda a, b: a.abs(),
    "cube": lambda a, b: a**3,
    "shift": lambda a, b: a << 3,
    "sum": lambda a, b: a.sum(),
    "prod": lambda a, b: a.prod(),
    "cumsum": lambda a, b: a.cumsum(0),
    "matmul": lambda a, b: a[None] @ b[:, None],
    "scatter_add": lambda a, b: a.scatter_add(0, b * 0, b),
}


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.int16, torch.uint8])
def test_products_of_integers_wrap_and_are_exact(dtype):
    """Large ones are made of digits (native/face/digits.cpp), small ones apart."""
    info = torch.iinfo(torch.int32 if dtype == torch.int64 else dtype)

    def of(*shape):
        made = torch.randint(info.min, info.max + 1, shape, dtype=dtype)
        made.view(-1)[:2] = torch.tensor([info.min, info.max], dtype=dtype)
        return made

    def held(t):  # an int64 has 32 bits on the card
        return t.to(torch.int32).to(dtype) if dtype == torch.int64 else t

    for m, k, n in ((8, 8, 8), (160, 160, 160), (150, 170, 130), (40, 3000, 40)):
        a, b, c = of(m, k), of(k, n), of(m, n)
        on = [t.to("tt") for t in (a, b, c)]
        assert torch.equal((on[0] @ on[1]).cpu(), held(a @ b))
        made = torch.addmm(on[2], on[0], on[1], beta=3, alpha=2).cpu()
        assert torch.equal(made, held(torch.addmm(c, a, b, beta=3, alpha=2)))
    a, b = of(3, 130, 140), of(3, 140, 120)
    assert torch.equal((a.to("tt") @ b.to("tt")).cpu(), held(a @ b))


@pytest.mark.parametrize("name", INTEGERS)
def test_int64_wraps_at_32_bits(name):
    a = torch.tensor([2**31 - 1, -(2**31), 65536, 123456789, -7])
    b = torch.tensor([1, -1, 65536, 1000, 3])
    exact = INTEGERS[name](a, b)
    result = INTEGERS[name](a.to("tt"), b.to("tt"))
    assert result.dtype == torch.int64
    assert torch.equal(result.cpu(), (exact + 2**31) % 2**32 - 2**31)


def test_wider_dtypes_warn_once():
    code = """
import torch, warnings, komorebi_nn
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    for _ in range(2):
        x = torch.ones(3, dtype=torch.float64).to("tt")
        y = torch.ones(3, dtype=torch.float16).to("tt")
assert x.dtype == torch.float64 and y.dtype == torch.float16
assert x.cpu().dtype == torch.float64
text = [str(w.message) for w in seen]
assert sum("float64 is held as float32" in t for t in text) == 1, text
assert sum("float16 is held as bfloat16" in t for t in text) == 1, text
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_printing():
    x = torch.arange(6.0).view(2, 3)
    text = repr(x.to("tt"))
    assert text.replace(", device='tt:0'", "") == repr(x)
    assert "requires_grad=True" in repr(x.to("tt").requires_grad_())
    assert "tt" in repr(torch.empty(0, device="tt"))


def test_save_and_load(close):
    layer = torch.nn.Linear(3, 4).to("tt")
    file = io.BytesIO()
    torch.save({"model": layer.state_dict(), "x": layer.weight[1:]}, file)
    for where in (None, "cpu", "tt"):
        file.seek(0)
        got = torch.load(file, map_location=where)
        assert got["model"]["weight"].device.type == (where or "tt")
        close(got["model"]["weight"], layer.weight.cpu())
        close(got["x"], layer.weight[1:].cpu())
    layer.load_state_dict(got["model"])


def test_errors_name_what_to_change():
    x = torch.randn(3, 4, device="tt")
    with pytest.raises(RuntimeError, match=r"mat1 and mat2 .*3x4 and 3x4"):
        x @ x
    with pytest.raises(RuntimeError, match="at least two devices, tt:0 and cpu"):
        x + torch.randn(3, 4)
    with pytest.raises(NotImplementedError, match="svd.*KOMOREBI_NN_CPU_FALLBACK"):
        torch.linalg.svd(x)
    with pytest.raises(RuntimeError, match="index 9 is outside a dim of size 4"):
        x.gather(1, torch.tensor([[9]], device="tt")).cpu()
    assert (x + 1).shape == (3, 4)  # and the device goes on


def test_view_raises_where_torch_does():
    x = torch.randn(4, 6, device="tt").t()
    with pytest.raises(RuntimeError, match="view size is not compatible"):
        x.view(24)
    assert x.reshape(24).shape == (24,)


def test_bits_and_complex(close):
    f = torch.randn(4)
    close(f.to("tt").view(torch.int32), f.view(torch.int32))
    z = torch.randn(3, 4, dtype=torch.complex64)
    t = z.to("tt")
    close(t.real, z.real)
    close(torch.view_as_real(t * t.conj()), torch.view_as_real(z * z.conj()))
    close(torch.fft.ifft(torch.fft.fft(t)), z)


def test_the_parts_of_a_complex_tensor_need_not_lie_side_by_side(close):
    """An image is stored a pixel a row, whatever its shape in torch: with pairs as its
    last dim all first parts of a pixel's channels come before the second ones."""

    def image(x, w):
        return torch.view_as_complex(F.conv2d(x, w, padding=(1, 0)).contiguous())

    def turned(x, w):
        pairs = torch.stack([w, w * 2]).movedim(0, -1)
        return torch.view_as_complex(pairs.contiguous())

    def spread(x, w):
        value = x[:, :, :1, 0]
        return torch.complex(value, value * 3)

    x, w = torch.randn(2, 3, 8, 6), torch.randn(5, 3, 3, 5)
    for make in (image, turned, spread):
        z, t = make(x, w), make(x.to("tt"), w.to("tt"))
        close(t, z)
        close(t * 2, z * 2)
        close(t.abs(), z.abs())
        close(t * t.conj() + t, z * z.conj() + z)
    parts = torch.complex(x, -x), torch.complex(w, w * 2)
    pixel = [p[..., :3, :5] for p in parts]
    close(F.conv2d(*(p.to("tt") for p in pixel)), F.conv2d(*pixel))
