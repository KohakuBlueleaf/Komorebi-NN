"""What a compiled graph need not make at every call: a call that stands in it twice,
and what depends on none of its inputs. transformers builds the mask of a causal model
so, from the positions alone, once a call and in floats once a layer."""

import contextlib
import inspect

import torch
from torch import fx

aten = torch.ops.aten

ATTENTION = aten._scaled_dot_product_fused_attention_overrideable.default
ITS_GRADIENT = aten._scaled_dot_product_fused_attention_overrideable_backward.default

#: Where these take the mask, and whether they are causal.
MASKED = {ATTENTION: (3, 5), ITS_GRADIENT: (4, 13)}

#: Calls that take of their first argument its type, its place and its shape alone.
LIKE = {"new_full", "new_ones", "new_zeros", "new_empty"}
LIKE |= {"full_like", "ones_like", "zeros_like", "empty_like"}

#: Calls that fill a tensor with one number, which is made where it is read.
FILLS = {"full", "ones", "zeros", "scalar_tensor", "empty"} | LIKE

#: The bytes that a graph keeps between its calls at most.
KEPT = 64 << 20


def _name(node):
    return node.target._schema.name.removeprefix("aten::")


def _reads(node):
    """The nodes whose values its own depends on."""
    like = node.args[0] if _name(node) in LIKE else None
    return [read for read in node.all_input_nodes if read is not like]


def _is_constant(node, constants):
    """Whether a call gives one tensor on tt, of one shape, the same every time."""
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        return False
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.device.type != "tt":
        return False
    return (
        all(isinstance(size, int) for size in value.shape)
        and not node.target._schema.is_mutable
        and torch.Tag.nondeterministic_seeded not in node.target.tags
        and _name(node) not in {"empty", "new_empty", "empty_like"}
        and all(read in constants for read in _reads(node))
    )


def _is_filled(node, filled):
    """Whether a constant is one number everywhere, by a fill or a view of one."""
    if _name(node) in FILLS:
        return True
    shown = node.target.is_view or _name(node) in ("_to_copy", "clone")
    return shown and node.all_input_nodes[0] in filled


def _storage(node):
    value = node.meta.get("val")
    if isinstance(value, torch.Tensor):
        return value.untyped_storage()._cdata
    return None


def _constants(graph):
    """Its constants, and those among them that are one number everywhere."""
    constants, filled = {}, set()
    for node in graph.nodes:
        if _is_constant(node, constants):
            constants[node] = None
            if _is_filled(node, filled):
                filled.add(node)
    return constants, filled


def _worth_keeping(graph):
    """The constants that something else reads, itself or through views, which stay in
    the graph: what an expanded mask holds is less than what it shows."""
    constants, filled = _constants(graph)
    (output,) = graph.find_nodes(op="output")
    given = {_storage(node) for node in output.all_input_nodes}  # the script's own
    views = {node for node in constants if node.target.is_view}

    def is_written(user):
        target = user.target
        return isinstance(target, torch._ops.OpOverload) and target._schema.is_mutable

    return [
        node
        for node in constants
        if node not in views | filled
        and _storage(node) not in given
        and any(user in views or user not in constants for user in node.users)
        and not any(map(is_written, node.users))
    ]


def _made(nodes):
    """Their values."""
    values = {}

    def alike(read, sizes):
        """One number of `read`'s type, seen in such a shape."""
        of = read.meta["val"]
        return torch.zeros((), dtype=of.dtype, device=of.device).expand(sizes)

    def value(node):
        if node not in values:
            args = node.args
            if _name(node) in LIKE:
                args = (alike(args[0], node.meta["val"].shape), *args[1:])
            args = fx.node.map_arg(args, value)
            values[node] = node.target(*args, **fx.node.map_arg(node.kwargs, value))
        return values[node]

    return [value(node) for node in nodes]


def _is_causal(mask):
    """Whether a mask lets every query see the keys up to its own and no others."""
    rows, keys = mask.shape[-2:]
    if rows != keys:
        return False
    mask, lower = mask.cpu(), torch.ones(rows, keys, dtype=torch.bool).tril()
    if mask.dtype == torch.bool:
        return bool((mask == lower).all())
    return bool((mask == torch.zeros(rows, keys).masked_fill(~lower, -torch.inf)).all())


def _without_masks(graph):
    """Has the attentions whose mask is a constant and causal go by the word instead."""
    constants, _ = _constants(graph)
    causal = {}
    for node in graph.nodes:
        at, says = MASKED.get(node.target, (None, None))
        if at is None:
            continue
        args = [*node.args, *(None, 0.0, False)[len(node.args) - 3 :]]  # as torch has
        mask = args[at]
        if mask not in constants:
            continue
        q, k = (n.meta["val"] for n in args[at - 3 : at - 1])
        if args[says] or mask.meta["val"].shape[-2:] != (q.shape[-2], k.shape[-2]):
            continue
        if mask not in causal:
            causal[mask] = _is_causal(*_made([mask]))
        if causal[mask]:
            args[at], args[says] = None, True
            node.args = tuple(args)


@contextlib.contextmanager
def _for_real():
    """Calls inside it run, though a trace is under way around it."""
    from torch._subclasses.fake_tensor import unset_fake_temporarily  # noqa: PLC0415

    with unset_fake_temporarily(), torch.no_grad(), torch._C._DisableAutocast():
        yield


def _shared(graph):
    """`graph` with calls that stand twice in it as one. A backward graph's own calls
    stay: what a forward made would be kept for them."""
    from torch._functorch.compile_utils import fx_graph_cse  # noqa: PLC0415

    def side(node):
        return node.meta.get("partitioner_tag")

    if "extra_node_key" in inspect.signature(fx_graph_cse).parameters:
        return fx_graph_cse(graph, extra_node_key=side)
    # torch 2.10 and 2.11 cannot tell the two apart: then a graph of both stays as it is
    if len({side(node) for node in graph.nodes if node.op == "call_function"}) > 1:
        return graph
    return fx_graph_cse(graph)


def make_once(module):
    """Calls that stand twice in the graph of `module` are one, and what depends on none
    of its inputs is made here and kept by it."""
    graph = _shared(module.graph)
    with _for_real():
        _without_masks(graph)
        graph.eliminate_dead_code()
        nodes, kept = _worth_keeping(graph), 0
        values = _made(nodes)
    for number, (node, value) in enumerate(zip(nodes, values, strict=True)):
        size = value.numel() * value.element_size()
        if kept + size > KEPT:
            continue
        kept += size
        name = f"made_once_{number}"
        module.register_buffer(name, value, persistent=False)
        with graph.inserting_before(node):
            constant = graph.get_attr(name)
        constant.meta = {"val": node.meta["val"]}
        node.replace_all_uses_with(constant)
    graph.eliminate_dead_code()
    module.graph = graph
