"""`torch.cat((-b, a), -1)` of the two halves (a, b) of one x, as transformers' models
turn a rotary embedding's columns, is one step of a formula in a compiled graph: it
joins the products around it, where a copy into a new tensor would stand between."""

import operator

import torch

TYPES = (torch.bfloat16, torch.float32)
NEGATIVE = (operator.neg, torch.neg, torch.negative, "neg", "negative")


def _seen(node):
    """What dynamo saw for a node."""
    return node.meta.get("example_value") if isinstance(node, torch.fx.Node) else None


def _source(node):
    """The tensor a view was taken of: directly, or as one of several."""
    x = node.args[0] if isinstance(node, torch.fx.Node) and node.args else None
    return x.args[0] if isinstance(_seen(x), tuple | list) and x.args else x


def _is_half(part, x, second):
    """Whether `part` is the first or second half of x's last dim, in x's own memory."""
    if not isinstance(part, torch.Tensor) or not isinstance(x, torch.Tensor):
        return False
    half = x.shape[-1] // 2 if x.dim() else 0
    return (
        part.shape == (*x.shape[:-1], half)
        and 2 * half == x.shape[-1]
        and part.dtype == x.dtype
        and part.stride() == x.stride()
        and part.storage_offset() == x.storage_offset() + second * half * x.stride(-1)
        and part.untyped_storage()._cdata == x.untyped_storage()._cdata
    )


def _halves(end):
    """x and the calls of the turn that ends with the concatenation `end`, or None."""
    if end.op != "call_function" or end.target not in (torch.cat, torch.concat):
        return None
    parts = end.args[0] if end.args else None
    dim = end.args[1] if len(end.args) > 1 else end.kwargs.get("dim", 0)
    y = _seen(end)
    if not isinstance(parts, tuple | list) or len(parts) != 2:
        return None
    if not isinstance(y, torch.Tensor) or dim not in (-1, y.dim() - 1):
        return None
    minus, a = parts
    if not isinstance(minus, torch.fx.Node) or minus.target not in NEGATIVE:
        return None
    b = minus.args[0]
    x = _source(a)
    if x is None or x is not _source(b):
        return None
    seen = _seen(x)
    if not _is_half(_seen(a), seen, False) or not _is_half(_seen(b), seen, True):
        return None
    if seen.device.type != "tt" or seen.dtype not in TYPES:
        return None
    between = minus.next  # x is not written between the two reads of it
    while between is not end:
        if between.target is not operator.getitem:
            return None
        between = between.next
    return x, (end, minus, a, b, a.args[0], b.args[0])


def _turn():
    """The number that graphs have of the formula of one turn."""
    from komorebi_nn.turns import on_tensors, turn_halves  # noqa: PLC0415

    return on_tensors(turn_halves).entry((True,))


def turns_beside_maps(graph, is_map):
    """Marks the turns whose results maps of the same shape alone read. Those lie heads
    first, where a turn lies as what it reads: only what lies alike is joined."""
    formula = torch.ops.komorebi_nn.formula.default
    turns = [n for n in graph.nodes if n.target is formula and len(n.args[0]) == 1]
    for node in turns:
        shape = node.meta["val"].shape
        if node.args[2] == _turn() and all(
            is_map(user)
            and user.target is not formula
            and user.meta["val"].shape == shape
            for user in node.users
        ):
            node.meta["heads_first"] = True


def turned_halves(module):
    """Dynamo's graph with every such turn as the formula's, its gradient too."""
    graph = module.graph
    found = [(end, f) for end in graph.nodes if (f := _halves(end)) is not None]
    if not found:
        return module
    which = _turn()
    for end, (x, calls) in found:
        with graph.inserting_before(end):
            y = graph.call_function(
                torch.ops.komorebi_nn.formula.default, ([x], [], which)
            )
        y.meta = dict(end.meta)
        end.replace_all_uses_with(y)
        for call in dict.fromkeys(calls):
            if call is not x and not call.users:
                graph.erase_node(call)
    module.recompile()
    return module
