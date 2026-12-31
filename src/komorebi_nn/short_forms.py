"""Functions that a graph makes in fp32 of what is bf16, and whose results end in a bf16
again, take the forms that are right for one, as they do between two bf16:

    wide = h.to(torch.float32)
    y = (torch.tanh(wide / 4) * torch.sigmoid(wide)).to(torch.bfloat16)

An argument is made of bf16 tensors and numbers by casts, factors, signs, sums and
views, and by no other function. On every way from the result to the bf16 stand factors,
signs and views alone, which keep a relative error as it is: a value that is also
summed, compared, returned or kept for a gradient has the full function. A bf16 is off
by up to 2^-8 of itself; the functions behind one of them together by 2^-10 at most.

A division by a number is dearer than all of these: it is a product with 1 / the number
there and in their arguments, off by 2^-23, and by a power of two, exactly, anywhere."""

import math
import operator

import torch

aten = torch.ops.aten

#: The functions, and how many times 2^-12 the short form of each may be off.
OFF = {
    aten.tanh.default: 1,
    aten.sigmoid.default: 1,
    aten.exp.default: 1,
    aten.silu.default: 2,
    aten.gelu.default: 2,
}
MOST = 4
TYPES = (torch.bfloat16, torch.float32)

CAST = aten._to_copy.default
SIGNS = {aten.neg.default, aten.abs.default}
DIVISIONS = {aten.div.Tensor, aten.div.Scalar}
FACTORS = {aten.mul.Tensor, aten.mul.Scalar, *DIVISIONS}
SUMS = {aten.add.Tensor, aten.sub.Tensor, aten.add.Scalar, aten.sub.Scalar}
KEEP = {CAST, *SIGNS, *FACTORS}


def _type(node):
    value = node.meta.get("val")
    value = value[0] if isinstance(value, tuple | list) and value else value
    return value.dtype if isinstance(value, torch.Tensor) else None


def _keeps(node):
    """Whether what it gives is off no more than what it reads, relative to it."""
    view = node.target is operator.getitem or getattr(node.target, "is_view", False)
    return view or node.target in KEEP


def _off(node, off):
    """How far off a value is by the short forms it is made with."""
    if node in off or not _keeps(node):
        return off.get(node, 0)
    return sum(off.get(x, 0) for x in node.args if isinstance(x, torch.fx.Node))


def _too_far(nodes, taken):
    """The functions behind a value that would be off too far."""
    off, behind = {}, {}
    for node in nodes:
        is_taken = node in taken
        off[node] = OFF[node.target] if is_taken else _off(node, off)
        behind[node] = {node} if is_taken else set()
        if not is_taken and _keeps(node):
            behind[node] = set().union(*(behind[n] for n in node.all_input_nodes))
        if off[node] > MOST:
            return behind[node]
        if _type(node) != torch.float32:
            off[node], behind[node] = 0, set()  # rounded: what follows starts anew
    return set()


def _products(nodes, ends, taken):
    """Makes every such division a product."""
    unseen = set()  # what is read on such ways alone, sums among them
    for node in reversed(nodes):
        if node in ends or all(
            user in taken or (user in unseen and (_keeps(user) or user.target in SUMS))
            for user in node.users
        ):
            unseen.add(node)
    for node in nodes:
        if node.target not in DIVISIONS or node.kwargs or len(node.args) != 2:
            continue
        x, by = node.args
        if isinstance(by, torch.fx.Node | bool) or not 1e-30 < abs(by) < 1e30:
            continue
        exact = abs(math.frexp(by)[0]) == 0.5
        kind = _type(node)
        rounded = kind == torch.bfloat16 or (kind == torch.float32 and node in unseen)
        if _type(x) == kind and kind in TYPES and (exact or rounded):
            node.target, node.args = aten.mul.Tensor, (x, 1.0 / by)


def short_forms(graph):
    """Marks every such call, and makes such divisions products."""
    nodes, half, ends = list(graph.nodes), set(), set()
    for node in nodes:  # what is made of bf16 tensors and numbers
        made = (_keeps(node) or node.target in SUMS) and node.all_input_nodes
        if _type(node) == torch.bfloat16 or (
            made and half.issuperset(node.all_input_nodes)
        ):
            half.add(node)
    for node in reversed(nodes):  # what ends in a bf16 whatever reads it
        if _type(node) == torch.float32 and all(
            (user in ends and _keeps(user))
            or (user.target in KEEP and _type(user) == torch.bfloat16)
            for user in node.users
        ):
            ends.add(node)
    taken = {
        node
        for node in nodes
        if node.target in OFF
        and node in ends
        and node.args[0] in half
        and node.kwargs.get("approximate", "none") == "none"
    }
    while far := _too_far(nodes, taken):
        taken -= far
    for node in taken:
        node.meta["short"] = True
    _products(nodes, ends, taken)
