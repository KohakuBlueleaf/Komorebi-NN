"""A linear layer whose result a function alone reads makes that function's result, and
one of twice the width, or two of one x, whose halves are multiplied, their product:

    a, b = linear(x).chunk(2, -1)
    y = a * gelu(b)
    y = silu(gate(x)) * up(x)
    y = relu(linear(x))

A layer whose result is only taken times a row of its width and added to something makes
that sum, as a residual with a gate does:

    y = x + linear(h) * gate
    y = torch.addcmul(x, linear(h), gate)

All of it is bf16, and nobody else reads what stands between. Which way it is made, by
one call or by the product and a map, the device's bridge decides."""

import operator

import torch

from komorebi_nn import _C

aten = torch.ops.aten
LINEAR = aten.linear.default
ENDS = {
    aten.silu.default: "silu",
    aten.gelu.default: "gelu",
    aten.relu.default: "relu",
}
SPLITS = {aten.split.Tensor, aten.split_with_sizes.default}


def ended_linear(x, weight, bias, end, gate=None, gate_bias=None, gate_at=None):
    """`end` of x's product with the weight and the bias; with a gate the product times
    `end` of the gate's; `gate_at` the half of the one weight that is the gate."""
    b = weight.t()
    if gate_at is None:
        gate = None if gate is None else gate.t()
    else:
        n = b.shape[1] // 2
        b, gate = (b.narrow(1, n * at, n) for at in (1 - gate_at, gate_at))
        if bias is not None:
            parts = [bias.narrow(0, n * at, n) for at in (1 - gate_at, gate_at)]
            bias, gate_bias = parts
    return _C.product(x, b, bias, None, end, gate, gate_bias, x.dtype)


def gated_sum(x, weight, bias, gate, plus):
    """plus + (x's product with the weight and the bias) * gate."""
    return _C.product(x, weight.t(), bias, plus, None, None, None, x.dtype, scale=gate)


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


def _part(node):
    """What a part of a tensor's last dim is taken of, where it begins and the calls
    between; None: it is something else, or others read it."""
    if len(node.users) != 1:
        return None
    if node.target is operator.getitem and node.args[0].target in SPLITS:
        split, at = node.args
        x, _, *dim = split.args
        sizes = [v.shape[-1] for v in split.meta["val"]]
        start, calls = sum(sizes[:at]), (node, split)
    elif node.target is aten.slice.Tensor and len(node.args) in (3, 4):
        x, *dim, start = node.args[:3]
        calls = (node,)
    else:
        return None
    last = x.meta["val"].dim() - 1
    return (x, start, calls) if (dim or [0])[0] in (-1, last) else None


def _halves(one, two):
    """The linear layer whose two halves these are, the half that `two` is, and the
    calls between."""
    parts = _part(one), _part(two)
    if None in parts or parts[0][0] is not parts[1][0]:
        return None
    of, readers = parts[0][0], {calls[-1] for *_, calls in parts}
    width, n = of.meta["val"].shape[-1], one.meta["val"].shape[-1]
    if set(of.users) != readers or of.target is not LINEAR or not isinstance(n, int):
        return None
    if any(n.target in SPLITS and len(n.users) != 2 for n in readers):
        return None
    starts = tuple(start for _, start, _ in parts)
    if 2 * n != width or starts not in ((0, n), (n, 0)):
        return None
    x, weight, bias = (*of.args, None)[:3]
    if of.kwargs or not _is_half(of, x, weight, bias) or x.meta["val"].dim() < 2:
        return None
    calls = dict.fromkeys((*(calls[0] for *_, calls in parts), *readers))
    return (x, weight, bias), int(starts[1] > 0), (*calls, of)


def _function(node):
    """The name of a function that a product can end with."""
    if not isinstance(node, torch.fx.Node) or node.target not in ENDS:
        return None
    exact = node.kwargs.get("approximate", "none") == "none"
    return ENDS[node.target] if exact and _is_half(node) else None


def _gated(node):
    """The arguments of ended_linear for a product of two, and the calls it is made
    by."""
    if node.target is not aten.mul.Tensor or node.kwargs or not _is_half(node):
        return None
    for one, two in (node.args, node.args[::-1]):
        end = _function(two)
        if not end or not isinstance(one, torch.fx.Node) or len(two.users) != 1:
            continue
        inner = two.args[0]
        if found := _halves(one, inner):
            layer, at, calls = found
            return (*layer, end, None, None, at), (two, *calls)
        layers = _linear(one), _linear(inner)
        if None in layers or layers[0][0] is not layers[1][0]:
            continue
        shapes = [n.meta["val"].shape for n in (one, inner)]
        biases = [layer[2] is None for layer in layers]
        if shapes[0] != shapes[1] or biases[0] != biases[1]:
            continue
        given = (*layers[0], end, *layers[1][1:], None)
        return given, (two, one, inner)
    return None


def _alone(node):
    """The same for a function of a whole layer."""
    end = _function(node)
    layer = _linear(node.args[0]) if end else None
    return ((*layer, end), (node.args[0],)) if layer else None


def end_products(graph):
    """Gives every such layer what follows it: a product of two before a function that
    is one of them."""
    for ending in (_gated, _alone):
        for node in list(graph.nodes):
            if not (found := ending(node)):
                continue
            given, calls = found
            tail = calls[0] if ending is _gated else node
            with graph.inserting_before(node):
                whole = graph.call_function(ended_linear, given)
            whole.meta = {**calls[-1].meta, "val": node.meta["val"], "tail": tail}
            node.replace_all_uses_with(whole)
            for gone in (node, *calls):
                graph.erase_node(gone)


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
