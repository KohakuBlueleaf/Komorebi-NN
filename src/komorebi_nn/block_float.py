"""Weights stored as block floats: 8 or 4 bits an element, for matrix products."""

import torch

from komorebi_nn import _C

FORMATS = ("bfp8", "bfp4")


def block_float_(tensor, format="bfp8"):
    """Stores the tt tensor `tensor` as "bfp8" or "bfp4" in place and returns it. Its
    dtype stays; a write into it stores it in full again."""
    if format not in FORMATS:
        raise ValueError(f"a block float is one of {FORMATS}, got {format!r}")
    _C.block_float_(tensor.detach(), format)
    return tensor


def storage_format(tensor):
    """How `tensor` is stored: "bfp8", "bfp4", or its element type."""
    return _C.format_of(tensor.detach())


def block_float_linears(module, format="bfp8", skip=()):
    """Stores the weight of every nn.Linear in `module` as block floats, but for those
    whose name begins with an entry of `skip`. Returns the names it converted."""
    names = [
        name
        for name, m in module.named_modules()
        if isinstance(m, torch.nn.Linear) and not name.startswith(tuple(skip))
    ]
    for name in names:
        block_float_(module.get_submodule(name).weight, format)
    return names
