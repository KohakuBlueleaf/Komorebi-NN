"""Which handlers take tensors that end inside a tile (own_sizes.by_elements)."""

import re

import komorebi as km
import pytest
from komorebi.dsl.compiler import handler_methods

from komorebi_nn import own_sizes


@km.tile_function
def gated(h, g):
    return km.silu(h) * g


@km.tile_function
def scaled(h, g):
    return h * g.row()


class Gate(km.Program):
    @km.handler
    def run(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            out.push(gated(a, b) + 0.5 * a)


class Scaled(km.Program):
    @km.handler
    def run(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
            out.push(scaled(a, b))


class Picks(km.Program):
    @km.handler
    def run(self, h: km.Tensor, y: km.Tensor, count: int):
        out = km.Stream(y.tiles[0:count, 0:1], write=True, block=4)
        for a in km.Stream(h.tiles[0:count, 0:1], block=4):
            out.push(km.silu(a))


class Moved(km.Program):
    @km.handler
    def run(self, h: km.Tensor, y: km.Tensor):
        mine = self.partition(y.pages)
        mine = mine + 1
        out = km.Stream(y[mine], write=True, block=4)
        for a in km.Stream(h[mine], block=4):
            out.push(km.silu(a))


class Summed(km.Program):
    @km.handler
    def run(self, h: km.Tensor, y: km.Tensor):
        mine = self.partition(y.pages)
        out = km.Stream(y[mine], write=True, block=4)
        for a in km.Stream(h[mine], block=4):
            out.push(a * km.reduce_sum(a))


def said(cls):
    (method,) = handler_methods(cls)
    return own_sizes.by_elements(method)


def test_a_walk_over_all_tiles_by_elements_takes_any_size():
    assert said(Gate) is None


@pytest.mark.parametrize(
    "cls, why",
    [
        (Scaled, "scaled.*not element by element.*row"),
        (Picks, "picks tiles"),
        (Moved, "picks tiles"),
        (Summed, "reduce_sum.*not element by element"),
    ],
)
def test_any_other_handler_is_told_the_line(cls, why):
    text = said(cls)
    assert text.startswith("line ")
    assert re.search(why, text), text
