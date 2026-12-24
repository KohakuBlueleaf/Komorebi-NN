"""What torch does in Python for its built-in devices only, for tt too: printing,
saving, torch.compile, parameters kept on every card, and tied ones kept tied.
"""

import os

import torch
from torch.nn.modules.module import register_module_parameter_registration_hook

from komorebi_nn import _C, placing

_format_data = torch._tensor_str._tensor_str
_reduce_ex_internal = torch.Tensor._reduce_ex_internal
_module_apply = torch.nn.Module._apply
_compile = torch._TorchCompileInductorWrapper.__call__


def setting(name):
    """True when the environment variable `name` is set to something but 0."""
    return os.environ.get(name, "0") not in ("", "0")


def _tensor_str(self, indent):
    """torch's text of the values, of a CPU copy for a tt tensor."""
    return _format_data(self.cpu() if self.device.type == "tt" else self, indent)


def _reduce_tensor(self, proto):
    """A tt tensor is pickled as a CPU copy and the device to rebuild it on."""
    if self.device.type != "tt":
        return _reduce_ex_internal(self, proto)
    return (
        torch._utils._rebuild_device_tensor_from_cpu_tensor,
        (self.detach().cpu(), self.dtype, str(self.device), self.requires_grad),
    )


def _compile_graph(self, graph, inputs):
    """torch.compile's default backend: a graph with tt tensors runs as it is."""
    held = [*inputs, *graph.parameters(), *graph.buffers()]
    if any(isinstance(t, torch.Tensor) and t.device.type == "tt" for t in held):
        return graph
    return _compile(self, graph, inputs)


def _apply(self, fn, recurse=True):
    """Module._apply with its new tensors whole on every card, parameters that were
    shared still shared, and the module's placements applied."""
    slots = {}
    for owner in self.modules():
        for name, param in owner._parameters.items():
            if param is not None:
                slots.setdefault(id(param), []).append((owner, name))
    outer = _C.everywhere_scope(True)
    try:
        result = _module_apply(self, fn, recurse)
    finally:
        _C.everywhere_scope(outer)
    for (first, first_name), *others in slots.values():
        for owner, name in others:
            owner._parameters[name] = first._parameters[first_name]
    if not outer:
        placing.apply(self)
    return result


def _keep_everywhere(module, name, param):
    """A parameter made on tt is kept whole on every card."""
    if param is not None and param.device.type == "tt":
        _C.keep_everywhere(param, True)


def install():
    """Installs them all."""
    torch._tensor_str._tensor_str = _tensor_str
    torch.Tensor._reduce_ex_internal = _reduce_tensor
    torch.nn.Module._apply = _apply
    torch._TorchCompileInductorWrapper.__call__ = _compile_graph
    register_module_parameter_registration_hook(_keep_everywhere)
