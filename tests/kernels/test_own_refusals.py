"""What of a class of your own cannot be built is said by build(), before any card is
opened: your line, and what to write instead (own_refusals.py)."""

import importlib

import komorebi as km
import pytest
import torch

import komorebi_nn

A, B = ((64, 96), torch.bfloat16), ((96, 64), torch.bfloat16)


@km.tile_function
def doubled(t):
    return t + t


@km.tile_function
def with_torch(total):
    return torch.tanh(total)


@km.tile_function
def squashed(total):
    return 1 + km.tanh(total) * 2


class Zipped(km.Program):
    @km.handler
    def rows(self, x: km.Tensor, y: km.Tensor):
        out = km.Stream(y.tiles[0:2, 0:3], write=True, block=3)
        for a, b in zip(
            km.Stream(x.tiles[0:2, 0:3], block=3, row=3),
            km.Stream(x.tiles[0:2, 0:3], block=3, row=3),
        ):
            out.push(doubled(a + b))


class Tanh(km.Program):
    x: km.Tensor
    w: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(3):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = with_torch(total)


class Squashed(km.Program):
    x: km.Tensor
    w: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(3):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = squashed(total)


@pytest.fixture(autouse=True)
def nothing_opens(monkeypatch, tmp_path):
    monkeypatch.setenv("KMR_CACHE", str(tmp_path))
    device = importlib.import_module("komorebi_nn.device")  # not the function
    monkeypatch.setattr(device, "_open", None)
    monkeypatch.setattr(device, "_pretended", None)


def test_a_line_of_a_handler_is_refused_by_build():
    kernel = komorebi_nn.kernel(Zipped, y=lambda x: x.shape)
    with pytest.raises(km.ProgramError, match="read alone") as caught:
        kernel.build(A)
    assert "Zipped.rows, line " in str(caught.value)
    assert "then zip the tensors tile by tile" in str(caught.value)


def test_a_threads_refusal_is_of_its_own_line():
    kernel = komorebi_nn.kernel(Tanh, y=lambda x, w: (x.shape[0], w.shape[1]))
    with pytest.raises(km.ProgramError, match=r"write km.tanh\(x\)") as caught:
        kernel.build(A, B)
    assert "`self.y.tiles[i, j] = with_torch(total)`" in str(caught.value)


def test_what_can_be_built_passes():
    kernel = komorebi_nn.kernel(Squashed, y=lambda x, w: (x.shape[0], w.shape[1]))
    assert kernel.build(A, B) is kernel
