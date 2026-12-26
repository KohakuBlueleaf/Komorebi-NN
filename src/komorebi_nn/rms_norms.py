"""An RMS norm written out, as transformers' Llama and its copies have it, is one
operator in a compiled graph: eight calls else. What is matched is that formula:

    wide = x.to(torch.float32)
    variance = wide.pow(2).mean(-1, keepdim=True)
    y = weight * (wide * torch.rsqrt(variance + eps)).to(x.dtype)

Under autocast x may be bf16 and the weight fp32, and y is fp32 then."""

import operator

import torch

TYPES = (torch.bfloat16, torch.float32)


def _made_by(node, op, target, users=1):
    """Whether `node` is this call, and read by so many others."""
    return (
        isinstance(node, torch.fx.Node)
        and (node.op, node.target) == (op, target)
        and len(node.users) == users
    )


def _tensor(node):
    """The tensor that dynamo saw for a node."""
    value = node.meta.get("example_value") if isinstance(node, torch.fx.Node) else None
    return value if isinstance(value, torch.Tensor) else None


def _formula(end):
    """x, the weight, eps and the calls of the formula that ends with the product
    `end`; None: it is something else."""
    if end.op != "call_function" or end.target is not operator.mul or end.kwargs:
        return None
    narrow, weight = end.args
    if not _made_by(narrow, "call_method", "to"):
        weight, narrow = end.args
    if not _made_by(narrow, "call_method", "to") or len(narrow.args) != 2:
        return None
    scaled, kind = narrow.args
    if not _made_by(scaled, "call_function", operator.mul):
        return None
    wide, root = scaled.args
    if not _made_by(root, "call_function", torch.rsqrt) or len(root.args) != 1:
        return None
    (added,) = root.args
    if not _made_by(added, "call_function", operator.add):
        return None
    variance, eps = added.args
    if not _made_by(variance, "call_method", "mean") or not isinstance(eps, float):
        return None
    if variance.args[1:] != (-1,) or variance.kwargs != {"keepdim": True}:
        return None
    square = variance.args[0]
    if not _made_by(square, "call_method", "pow") or square.args != (wide, 2):
        return None
    if not _made_by(wide, "call_method", "to", users=2):
        return None
    x = wide.args[0]
    calls = (wide, square, variance, added, root, scaled, narrow, end)
    if wide.args != (x, torch.float32) or any(
        c.kwargs for c in calls if c is not variance
    ):
        return None
    a, w = _tensor(x), _tensor(weight)
    if a is None or w is None or a.device.type != "tt" or a.dtype not in TYPES:
        return None
    alike = kind == a.dtype and w.dtype in TYPES and w.shape == a.shape[-1:]
    return (x, weight, eps, calls) if alike else None


def rms_norms(module):
    """Dynamo's graph with every such formula as torch's RMS norm, its gradient too."""
    graph = module.graph
    place = {node: i for i, node in enumerate(graph.nodes)}
    found = [f for f in map(_formula, place) if f is not None]
    for x, weight, eps, calls in found:
        if place[weight] > place[calls[0]]:
            continue
        with graph.inserting_before(calls[0]):  # x may be written after it
            shape = tuple(_tensor(weight).shape)
            # autocast knows this one not, and leaves its types
            made = graph.call_function(torch._fused_rms_norm, (x, shape, weight, eps))
            y = graph.call_function(operator.getitem, (made, 0))
            both = torch.promote_types(_tensor(x).dtype, _tensor(weight).dtype)
            if both != _tensor(x).dtype:  # the norm's result is of x's type
                y = graph.call_method("to", (y, both))
        y.meta = dict(calls[-1].meta)
        calls[-1].replace_all_uses_with(y)
        for call in reversed(calls):
            graph.erase_node(call)
    if found:
        module.recompile()
    return module
