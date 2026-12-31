"""A linear layer whose result is only taken times a row of its width and added to
something makes that sum, as a residual with a gate does:

    y = x + linear(h) * gate
    y = torch.addcmul(x, linear(h), gate)

All of it is bf16, and nobody else reads what stands between. Which way it is made, by
one call or by the product and a map, the device's bridge decides."""

import torch

from komorebi_nn import _C

aten = torch.ops.aten
LINEAR = aten.linear.default


def gated_sum(x, weight, bias, gate, plus):
    """plus + (x's product with the weight and the bias) * gate."""
    return _C.product(x, weight.t(), bias, plus, x.dtype, scale=gate)


def _is_half(*nodes):
    """Whether they are bf16 tensors."""
    vals = [n.meta.get("val") for n in nodes if n is not None]
    return all(isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16 for v in vals)


def _linear(node):
    """x, the weight and the bias of a linear layer that one call alone reads."""
    if node.target is not LINEAR or len(node.users) != 1 or node.kwargs:
        return None
    x, weight, bias = (*node.args, None)[:3]
    if x.meta["val"].dim() < 2 or weight.meta["val"].dim() != 2:
        return None
    return (x, weight, bias) if _is_half(node, x, weight, bias) else None


def _is_row(gate, made):
    """Whether it is a row of the result's width, for all its matrices or for each."""
    if not isinstance(gate, torch.fx.Node) or not _is_half(gate):
        return False
    sizes, whole = gate.meta["val"].shape, made.meta["val"].shape
    if not 1 <= len(sizes) <= len(whole) or sizes[-1] != whole[-1]:
        return False
    *lead, rows = (1,) * (len(whole) - len(sizes)) + tuple(sizes[:-1])
    return rows == 1 and (all(n == 1 for n in lead) or lead == list(whole[:-2]))


def _gated_sum(node):
    """The arguments of gated_sum for a sum, and the calls it is made by."""
    ways = []  # what is added, the two factors, the calls between
    if node.kwargs or not _is_half(node):  # a factor of the sum's own
        return None
    if node.target is aten.addcmul.default:
        ways.append((*node.args, ()))
    elif node.target is aten.add.Tensor:
        for plus, by in (node.args, node.args[::-1]):
            if (
                isinstance(by, torch.fx.Node)
                and by.target is aten.mul.Tensor
                and len(by.users) == 1
            ):
                ways.append((plus, *by.args, (by,)))
    for plus, one, two, calls in ways:
        if not isinstance(plus, torch.fx.Node) or not _is_half(plus):
            continue
        if plus.meta["val"].shape != node.meta["val"].shape:
            continue
        for made, gate in ((one, two), (two, one)):
            layer = _linear(made) if isinstance(made, torch.fx.Node) else None
            if (
                layer
                and made.meta["val"].shape == node.meta["val"].shape
                and _is_row(gate, made)
            ):
                return (*layer, gate, plus), (*calls, made)
    return None


def gated_sums(graph):
    """Gives a layer the gate and the sum behind it, where the sum stood: what it adds
    is there."""
    for node in list(graph.nodes):
        if not (found := _gated_sum(node)):
            continue
        given, calls = found
        with graph.inserting_before(node):
            whole = graph.call_function(gated_sum, given)
        whole.meta = {**calls[-1].meta, "val": node.meta["val"], "tail": node}
        node.replace_all_uses_with(whole)
        for gone in (node, *calls):
            graph.erase_node(gone)
