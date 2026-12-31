"""What stands right behind a layer norm or an RMS norm in a graph is made by its call:

    y = norm(x)
    y = y * (scale + 1) + shift  # each may be missing, `+ 1` too
    y = y.to(torch.bfloat16)

A scale and a shift have x's width and one row for each matrix, or for all: so a
diffusion transformer has them; a shift also follows a norm with a weight and no bias.
x is fp32 and y bf16 under autocast. The mean and the deviation, which a gradient
reads, are made where something reads them."""

import operator

import torch

from komorebi_nn import _C

aten = torch.ops.aten
TYPES = (torch.bfloat16, torch.float32)


def _value(node):
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return value if isinstance(value, torch.Tensor) else None


def _alone(node):
    """What reads a node's value, if it is one call and nobody else."""
    (reader, *others) = node.users or (None,)
    called = reader is not None and reader.op == "call_function"
    return reader if called and not others else None


def _row(node, x):
    """Whether it is a row of x's width for each matrix, or for several, or for all."""
    row = _value(node)
    if row is None or row.dtype not in TYPES or row.dim() > x.dim():
        return False
    sizes = (1,) * (x.dim() - row.dim()) + tuple(row.shape)
    pairs = zip(sizes[:-2], x.shape[:-2], strict=True)
    alike = all(a == 1 or a == b for a, b in pairs)
    return alike and sizes[-1] == x.shape[-1] and sizes[-2] == 1


def _other(node, target, y, x):
    """The row that `node`, a product or a sum, has beside y."""
    if node is None or node.target is not target or node.kwargs or len(node.args) != 2:
        return None
    a, b = node.args
    row = b if a is y else a
    return (
        row if a is not b and _row(row, x) and _value(node).shape == x.shape else None
    )


def _less_one(row):
    """What `row` is 1 more than, and whether it is that."""
    if row.target is aten.add.Tensor and not row.kwargs and len(row.args) == 2:
        of, one = row.args
        kept = _value(of) is not None and _value(of).shape == _value(row).shape
        if kept and not isinstance(one, (torch.fx.Node, bool)) and one == 1:
            return of, True
    return row, False


def _cast(node):
    """Whether it is a cast to one of the two types and nothing else."""
    if node.op != "call_function":
        return False
    only = set(node.kwargs) <= {"dtype"} and len(node.args) == 1
    return node.target is aten._to_copy.default and only and _value(node).dtype in TYPES


def _taken_in(graph, node, place):
    centred = node.target is aten.native_layer_norm.default
    if centred:
        x, shape, weight, bias, eps = node.args
    else:
        (x, shape, weight, eps), bias = node.args, None
        eps = torch.finfo(torch.float32).eps if eps is None else eps
    of = _value(x)
    results = {n.args[1]: n for n in node.users if n.target is operator.getitem}
    if len(shape) != 1 or of.dim() < 2 or of.dtype not in TYPES:
        return
    if len(results) != len(node.users) or 0 not in results:
        return
    last, ones, chain = results[0], False, []
    if weight is None and bias is None:
        by = _alone(last)
        weight = _other(by, aten.mul.Tensor, last, of)
        if weight is not None:
            chain += [weight, by]  # the first if it is the sum with 1
            last, (weight, ones) = by, _less_one(weight)
    if bias is None:
        by = _alone(last)
        bias = _other(by, aten.add.Tensor, last, of)
        if bias is not None:
            chain.append(by)
            last = by
    by, *same = sorted(last.users, key=place.__getitem__) or (None,)
    if same:  # autocast makes a cast for each product that reads y
        kinds = {_value(n).dtype if _cast(n) else None for n in (by, *same)}
        if kinds == {torch.bfloat16} and _value(last).dtype == torch.float32:
            for other in same:
                other.replace_all_uses_with(by)
                graph.erase_node(other)
    by = _alone(last)
    if by is not None and _cast(by) and _value(last).dtype != _value(by).dtype:
        after = _alone(by) if _value(by).dtype == torch.float32 else None
        if after is not None and _cast(after):  # wider, and back again
            chain.append(by)
            by = after
        chain.append(by)
        last = by
    kind = _value(last).dtype
    if kind not in (of.dtype, torch.bfloat16):
        return
    # where the norm stands, or if what it takes in is made later, where y is
    rows = [n for n in (weight, bias) if n is not None]
    where = node if all(place[n] < place[node] for n in rows) else last
    rest = [n for i, n in results.items() if i]
    if last is results[0] and rest:
        return
    if any(place[reader] < place[where] for n in rest for reader in n.users):
        return
    with graph.inserting_before(where):
        given = (x, weight, bias, eps, kind, ones, centred, bool(rest))
        whole = graph.call_function(_C.norm_of_rows, given)
        statistics = [n.meta["val"] for i, n in sorted(results.items()) if i]
        whole.meta = {**node.meta, **({"tail": last} if chain else {})}
        whole.meta["val"] = (_value(last), *statistics)
        y = graph.call_function(operator.getitem, (whole, 0))
        y.meta = {**last.meta}
        last.replace_all_uses_with(y)
        for i, was in results.items():
            if i and was.users:
                at = i if centred else 2  # an RMS norm has no mean
                made = graph.call_function(operator.getitem, (whole, at))
                made.meta = dict(was.meta)
                was.replace_all_uses_with(made)
    for gone in (*reversed(chain), *results.values(), node):
        if not gone.users and gone not in (weight, bias):
            graph.erase_node(gone)


def end_layer_norms(graph):
    """Gives every such norm what follows it."""
    norms = (aten.native_layer_norm.default, aten._fused_rms_norm.default)
    for node in [n for n in graph.nodes if n.target in norms]:
        _taken_in(graph, node, {n: i for i, n in enumerate(graph.nodes)})
