"""What torch does in Python for its built-in devices only, for tt too: printing,
saving, torch.compile, and parameters kept on every card. And safetensors' files,
and the optimizers' default form.
"""

import os

import torch
from torch.nn.modules.module import register_module_parameter_registration_hook
from torch.optim import adam, sgd

from komorebi_nn import _C, placing
from komorebi_nn.compiled import backend

try:
    import safetensors
    import safetensors.torch
except ImportError:
    safetensors = None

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
    """torch.compile's default backend: for a graph with tt tensors, tt's."""
    held = [*inputs, *graph.parameters(), *graph.buffers()]
    if any(isinstance(t, torch.Tensor) and t.device.type == "tt" for t in held):
        return backend(graph, inputs)
    return _compile(self, graph, inputs)


def _apply(self, fn, recurse=True):
    """Module._apply with its new tensors whole on every card, and the module's
    placements applied."""
    outer = _C.everywhere_scope(True)
    try:
        result = _module_apply(self, fn, recurse)
    finally:
        _C.everywhere_scope(outer)
    if not outer:
        placing.apply(self)
    return result


def _keep_everywhere(module, name, param):
    """A parameter made on tt is kept whole on every card."""
    if param is not None and param.device.type == "tt":
        _C.keep_everywhere(param, True)


def _fused_on_tt(many, fused):
    """An optimizer's step in several calls a parameter, for parameters on tt the same
    step in one: `fused` takes the same arguments."""

    def step(params, *args, **options):
        on_tt = params and all(p.device.type == "tt" for p in params)
        run = fused if on_tt and not options.get("has_complex") else many
        return run(params, *args, **options)

    return step


class _OpenedOnTt:
    """A safetensors file whose tensors are given on tt."""

    def __init__(self, file):
        self.file = file

    def __getattr__(self, name):
        return getattr(self.file, name)

    def __enter__(self):
        self.file.__enter__()
        return self

    def __exit__(self, *error):
        return self.file.__exit__(*error)

    def get_tensor(self, name):
        """The tensor `name`, on tt."""
        return self.file.get_tensor(name).to("tt")

    def get_tensors(self):
        """Every tensor by its name, on tt."""
        return {name: x.to("tt") for name, x in self.file.get_tensors().items()}


def _open_on_tt(open_file):
    """safetensors.safe_open that knows tt; a slice read from it is on the CPU."""

    def safe_open(filename, framework, device="cpu", **options):
        if str(device).partition(":")[0] != "tt":
            return open_file(filename, framework, device, **options)
        return _OpenedOnTt(open_file(filename, framework, "cpu", **options))

    return safe_open


def install():
    """Installs them all."""
    if safetensors is not None:
        opened = _open_on_tt(safetensors.safe_open)
        safetensors.safe_open = safetensors.torch.safe_open = opened
    torch._tensor_str._tensor_str = _tensor_str
    torch.Tensor._reduce_ex_internal = _reduce_tensor
    torch.nn.Module._apply = _apply
    torch._TorchCompileInductorWrapper.__call__ = _compile_graph
    register_module_parameter_registration_hook(_keep_everywhere)
    adam._multi_tensor_adam = _fused_on_tt(adam._multi_tensor_adam, adam._fused_adam)
    sgd._multi_tensor_sgd = _fused_on_tt(sgd._multi_tensor_sgd, sgd._fused_sgd)
