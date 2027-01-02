"""An RMS norm written out is one operator in a compiled graph: eight calls else.
What is matched is what it computes, in whichever of torch's words:

    y = weight * (x / sqrt(mean(x^2 over the last dim) + eps))

with the root in fp32 and the casts and the weight in any order: transformers' Llama
says `wide = x.to(torch.float32)` and `wide.pow(2)`, other models `x.float().square()`.

Under autocast x may be bf16 and the weight fp32, and y is fp32 then."""

import operator

import torch

TYPES = (torch.bfloat16, torch.float32)
CASTS = {"to", "float", "bfloat16", "type", "type_as"}
PRODUCT = {operator.mul, torch.mul, "mul"}
QUOTIENT = {operator.truediv, torch.div, "div"}
SUM = {operator.add, torch.add, "add"}
POWER = {operator.pow, torch.pow, "pow"}
SQUARE = {torch.square, "square"}
MEAN = {torch.mean, "mean"}
ROOT = {torch.sqrt, "sqrt"}
INVERSE_ROOT = {torch.rsqrt, "rsqrt"}


def _is(node, targets, count=None):
    """Whether `node` is a call of one of these, of `count` operands and no more."""
    return (
        isinstance(node, torch.fx.Node)
        and node.op in ("call_function", "call_method")
        and node.target in targets
        and (count is None or (len(node.args) == count and not node.kwargs))
    )


def _tensor(node):
    """The tensor that dynamo saw for a node."""
    value = node.meta.get("example_value") if isinstance(node, torch.fx.Node) else None
    return value if isinstance(value, torch.Tensor) else None


def _uncast(node):
    """What `node` is a cast of, one that changes the type alone; else itself."""
    if not _is(node, CASTS):
        return node
    a, y = _tensor(node.args[0]), _tensor(node)
    if a is None or y is None or (a.shape, a.device) != (y.shape, y.device):
        return node
    return node.args[0]


def _squared(node):
    """What `node` is the square of, or None."""
    if _is(node, SQUARE, 1) or (_is(node, POWER, 2) and node.args[1] == 2):
        return node.args[0]
    if _is(node, PRODUCT, 2) and node.args[0] is node.args[1]:
        return node.args[0]
    return None


def _averaged(node):
    """What `node` is the mean of over its last dim, which it keeps, or None."""
    if not _is(node, MEAN):
        return None
    given = dict(zip(("x", "dim", "keepdim"), node.args, strict=False)) | node.kwargs
    x, dim = _tensor(given.get("x")), given.get("dim")
    if isinstance(dim, tuple | list) and len(dim) == 1:
        dim = dim[0]
    if (
        x is None
        or set(given) != {"x", "dim", "keepdim"}
        or given["keepdim"] is not True
    ):
        return None
    return given["x"] if dim in (-1, x.dim() - 1) else None


def _pair(node, wanted):
    """A call's two operands, the `wanted` one last; None: neither is."""
    a, b = node.args
    if wanted(b):
        return a, b
    return (b, a) if wanted(a) else None


def _core(end):
    """x, eps and the calls of `x / sqrt(mean(x^2) + eps)` that ends with `end`: its
    casts, then those nobody else may read; None: it is something else."""
    pair = None
    if _is(end, PRODUCT, 2):
        pair = _pair(end, lambda n: _is(n, INVERSE_ROOT, 1))
    elif _is(end, QUOTIENT, 2) and _is(end.args[1], ROOT, 1):
        pair = end.args
    if pair is None or not _is(pair[1].args[0], SUM, 2):
        return None
    wide, root = pair
    added = root.args[0]
    pair = _pair(added, lambda n: isinstance(n, float))
    square = _averaged(pair[0]) if pair else None
    again = None if square is None else _squared(square)
    if again is None:
        return None
    x = _uncast(wide)
    if x is not _uncast(again) or any(
        t is None or t.dtype != torch.float32 for t in map(_tensor, (wide, again))
    ):
        return None
    if wide is not again and any(_writes(user) for user in x.users):
        return None  # the two casts may be of two values
    casts = [n for n in dict.fromkeys((wide, again)) if n is not x]
    return x, pair[1], casts, [square, pair[0], added, root, end]


def _writes(node):
    """Whether a call writes into what it is given."""
    name = node.target if isinstance(node.target, str) else node.target.__name__
    return name.endswith("_") and not name.endswith("__") or name == "setitem"


def _formula(end, place):
    """x, the weight or None, eps, the casts and the other calls of a norm around the
    quotient `end`; None: there is none, or its result is wider than a norm's."""
    core = _core(end)
    if core is None:
        return None
    x, eps, casts, calls = core
    a = _tensor(x)
    if a is None or a.device.type != "tt" or a.dtype not in TYPES:
        return None
    first = min(place[n] for n in (*casts, *calls))
    weight, narrow = None, a.dtype == torch.float32
    while len(end.users) == 1:
        (user,) = end.users
        if not narrow and _uncast(user) is end and _tensor(user).dtype == a.dtype:
            narrow = True
        elif (
            weight is None
            and _is(user, PRODUCT, 2)
            and user.args[0] is not user.args[1]
        ):
            other = user.args[1] if user.args[0] is end else user.args[0]
            w = _tensor(other)
            if w is None or w.dtype not in TYPES or w.shape != a.shape[-1:]:
                break
            if place[other] > first:
                break
            weight = other
        else:
            break
        end = user
        calls.append(user)
    if not narrow or any(u not in calls for n in calls[:-1] for u in n.users):
        return None
    return x, weight, eps, casts, calls


def rms_norms(module):
    """Dynamo's graph with every such formula as torch's RMS norm, its gradient too."""
    graph = module.graph
    place = {node: i for i, node in enumerate(graph.nodes)}
    found = [f for f in (_formula(node, place) for node in place) if f is not None]
    made_of = {}  # a norm's last call -> what stands for it: another norm may read it
    for x, weight, eps, casts, calls in found:
        end = calls[-1]
        x, weight = made_of.get(x, x), made_of.get(weight, weight)
        with graph.inserting_before(min((*casts, *calls), key=place.__getitem__)):
            # there, for x may be written after it
            shape = (_tensor(x).shape[-1],)
            # autocast knows this one not, and leaves its types
            made = graph.call_function(torch._fused_rms_norm, (x, shape, weight, eps))
            y = graph.call_function(operator.getitem, (made, 0))
            if _tensor(end).dtype != _tensor(x).dtype:
                y = graph.call_method("to", (y, _tensor(end).dtype))
        y.meta = dict(end.meta)
        end.replace_all_uses_with(y)
        made_of[end] = y
        for call in (*reversed(calls), *reversed(casts)):
            if not call.users:
                graph.erase_node(call)
    if found:
        module.recompile()
    return module
