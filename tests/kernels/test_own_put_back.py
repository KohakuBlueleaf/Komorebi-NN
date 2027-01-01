"""A kernel's class taken out for another and put back has the sources it had, whatever
shapes call it then: none is compiled again (own.Kernel; the cards are stand-ins)."""

import contextlib
import math
from types import SimpleNamespace

import komorebi as km
import pytest
import torch
from komorebi.device.tensor import Tensor
from komorebi.program.addon.code import RoomError

import komorebi_nn
from komorebi_nn import own

PAGE = {"bfloat16": 2048, "float32": 4096}


class Gate(km.Program):
    @km.handler
    def gate(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            out.push(km.silu(a) * b)


class Run:
    """A run whose room holds one added program; `sources`: the folder of each add."""

    def __init__(self):
        self.held, self.sources, self.taken_out = [], [], 0

    def addon(self, programs):
        if self.held:
            raise RoomError("no room")
        self.held = programs
        for program in programs:
            program.added_bytes = 0  # of its buffers, as an add says it
            self.sources.append(program.built.folder)

    def remove(self, programs):
        assert programs == self.held
        self.held, self.taken_out = [], self.taken_out + 1

    def island(self, i):
        return SimpleNamespace(
            command=lambda program, ranks, part: SimpleNamespace(program=1, words=[0])
        )


def described(shape, dtype):
    """A tensor on the cards, without them."""
    buffer = SimpleNamespace(
        page_size=PAGE[dtype],
        aligned_page_size=PAGE[dtype],
        num_pages=math.prod(shape) // 1024,
        address=0,
        accessor_args=lambda: [2],
    )
    return Tensor(buffer, shape, dtype, "tile")


@pytest.fixture
def run(monkeypatch, tmp_path):
    """The run of two stand-in cards, open for every kernel."""
    monkeypatch.setenv("KMR_CACHE", str(tmp_path))
    made = Run()
    cards = SimpleNamespace(
        run=made,
        kept=own.Kept(),
        programs=[SimpleNamespace(compute={}, handlers={"clear": 1, "settle": 2})],
        session=SimpleNamespace(
            sessions=[None, None], graph=SimpleNamespace(first=lambda i: 110 * i)
        ),
        workers=lambda i: 110,
        described=described,
    )
    monkeypatch.setattr(
        own.Kernel, "_open", lambda self: vars(self).update(_cards=cards) or cards
    )
    monkeypatch.setattr(own, "_held", contextlib.nullcontext)
    monkeypatch.setattr(own, "free_bytes", lambda program: 1 << 20)
    return made


def test_a_handler_put_back_for_another_shape_is_not_compiled_again(run):
    gate, other = (komorebi_nn.kernel(Gate, y=lambda h, g: h.shape) for _ in range(2))

    def build(kernel, shape, dtype):
        kernel.planned(*(torch.empty(shape, dtype=dtype, device="meta"),) * 2)
        return run.sources[-2:]

    first = build(gate, (64, 512), torch.bfloat16)
    between = build(other, (64, 512), torch.float32)
    assert between != first and run.taken_out == 1
    assert build(gate, (32, 32), torch.bfloat16) == first  # put back, for one tile
    assert build(other, (2048, 1024), torch.float32) == between
    assert build(gate, (3, 256, 256), torch.bfloat16) == first
    assert run.taken_out == 4 and len(set(run.sources)) == 2
