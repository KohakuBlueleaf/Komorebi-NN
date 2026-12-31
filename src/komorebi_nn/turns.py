"""What a formula may read beside its own element: its partner in the row, whose place
the last dim gives. Two ways of writing a rotary embedding,

    x * cos + turn_halves(x) * sin      # the halves of a row, as transformers' models
    x * cos + turn_pairs(x) * sin       # columns two by two, as diffusers' models

In a km.tile_function given to kernel(), and on whole tensors."""

import functools

import komorebi as km
import torch
from komorebi.dsl.tile.ir import Block, Node

from komorebi_nn.formula import Formula


@functools.cache
def on_tensors(turn):
    """The turn of a whole tensor: a formula of one step, one map."""

    def turned(x):
        return turn(x)

    def slope(d, x):  # a quarter turn's transpose is the turn back
        return -turn(d)

    turned.__name__ = turn.__name__
    return Formula(km.tile_function(turned), grad=km.tile_function(slope))


def turn_halves(x):
    """(-b, a) of the halves (a, b) of the last dim, `torch.cat((-b, a), -1)`: of a
    value in a formula, over the result's last dim, which is even, or of a tensor."""
    if isinstance(x, Block):
        return Block(Node("turn_halves", (x.node,), {}))
    if x.device.type == "tt":
        return on_tensors(turn_halves)(x)
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


def turn_pairs(x):
    """(-b, a) of each two columns (a, b) side by side of the last dim: of a value in a
    formula, over the result's last dim, which is even, or of a tensor."""
    if isinstance(x, Block):
        return Block(Node("turn_pairs", (x.node,), {}))
    if x.device.type == "tt":
        return on_tensors(turn_pairs)(x)
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-b, a), -1).flatten(-2)
