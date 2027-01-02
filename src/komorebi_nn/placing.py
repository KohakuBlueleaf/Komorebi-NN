"""Where tensors live on several cards: whole on every card, or split on a dim.

Nothing here is needed: new large tensors are split, parameters are kept on every card
where they fit (fitting.py), and each call moves what it must. These functions choose
another place by hand.
"""

import torch

from komorebi_nn import _C


def placement(tensor):
    """ "Replicated", or "Sharded(dim=d)" with d a dim of `tensor`; "Partial(sum)" for a
    gradient that each card holds its own term of until it is read."""
    place = _C.placement(tensor)
    if place in ("same", "partial"):
        return "Replicated" if place == "same" else "Partial(sum)"
    return place.replace("split(", "Sharded(dim=")


def shard(tensor, dim):
    """A copy of `tensor` split on `dim`; for a module, its tensors in place."""
    if isinstance(tensor, torch.nn.Module):
        return _mark_all(tensor, dim)
    return _C.placed(tensor, dim)


def replicate(tensor):
    """A copy of `tensor` whole on every card; for a module, its tensors in place."""
    if isinstance(tensor, torch.nn.Module):
        return _mark_all(tensor, None)
    return _C.placed(tensor, None)


def colwise(module):
    """Splits a Linear or Conv by its outputs, an Embedding by its features."""
    if isinstance(module, torch.nn.Embedding):
        return place(module, weight=1)
    return place(module, weight=0, bias=0)


def rowwise(module):
    """Splits a Linear or Conv by its inputs, an Embedding by its rows."""
    if isinstance(module, torch.nn.Embedding):
        return place(module, weight=0)
    return place(module, weight=1, bias=None)


def place(module, **where):
    """Places tensors of `module` by name, now or once it is on tt: a dim to split on
    (also written "S(0)"), or None (also "R") for whole on every card."""
    for name, dim in where.items():
        if name not in module._parameters and name not in module._buffers:
            raise ValueError(f"{type(module).__name__} has no tensor {name!r} to place")
        module.__dict__.setdefault("_tt_places", {})[name] = _dim(dim)
    apply(module)
    return module


def _dim(where):
    """A dim or None from its written form."""
    if where is None or isinstance(where, int):
        return where
    if where == "R":
        return None
    if where.startswith("S(") and where.endswith(")"):
        return int(where[2:-1])
    raise ValueError(f'a placement is a dim, "S(dim)", None or "R"; got {where!r}')


def _mark_all(module, dim):
    for owner in module.modules():
        for name, tensor in (*owner._parameters.items(), *owner._buffers.items()):
            if tensor is not None and (dim is None or tensor.dim() > dim):
                owner.__dict__.setdefault("_tt_places", {})[name] = dim
    apply(module)
    return module


def places(module):
    """{name: dim or None} of the module's own tensors that the user placed."""
    return module.__dict__.get("_tt_places", {})


def fit_places(module):
    """{name: dim} of those that the library split for want of room (fitting.py)."""
    return module.__dict__.get("_tt_fit", {})


def formats(module):
    """{name: block float} of those stored so once they are on tt (block_float.py)."""
    return module.__dict__.get("_tt_formats", {})


def mark_format(module, name, format):
    """Has the module's tensor `name` stored as `format` once it goes up."""
    module.__dict__.setdefault("_tt_formats", {})[name] = format


def apply(module):
    """Puts every tensor of `module` that has a chosen place there."""
    for owner in module.modules():
        for name, dim in places(owner).items():
            tensor = owner._parameters.get(name, owner._buffers.get(name))
            if tensor is not None and tensor.device.type == "tt":
                _C.place_(tensor.detach(), dim, True)
