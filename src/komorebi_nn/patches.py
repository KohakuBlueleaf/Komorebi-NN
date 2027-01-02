"""What torch does in Python for its built-in devices only, for tt too: printing,
saving, torch.compile, and parameters kept on every card. And safetensors' files,
and the optimizers' default form. And two lists of devices in libraries.
"""

import functools
import importlib.util
import inspect
import os
import sys

import torch
from torch.nn.modules.module import register_module_parameter_registration_hook
from torch.optim import adam, sgd

from komorebi_nn import _C, fitting, placing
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
_autocast = torch.amp.autocast_mode.autocast.__init__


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
    """torch.compile's default backend: for a graph with tt tensors, tt's, be they given
    to it or made in it."""
    made = (node.meta.get("example_value") for node in graph.graph.nodes)
    held = [*inputs, *graph.parameters(), *graph.buffers(), *made]
    if any(isinstance(t, torch.Tensor) and t.device.type == "tt" for t in held):
        return backend(graph, inputs)
    return _compile(self, graph, inputs)


@functools.wraps(_autocast)
def _autocast_on_tt(self, device_type, dtype=None, enabled=True, cache_enabled=None):
    """torch.autocast, in which float16 on tt, torch's default for a device it does not
    know, is bf16: a tensor of float16 is held so too."""
    if device_type == "tt":
        dtype = torch.get_autocast_dtype("tt") if dtype is None else dtype
        dtype = torch.bfloat16 if dtype == torch.float16 else dtype
    _autocast(self, device_type, dtype, enabled, cache_enabled)


def _apply(self, fn, recurse=True):
    """Module._apply with its new tensors whole on every card where they fit, else
    split, and the module's placements applied."""
    outer = _C.everywhere_scope(True)
    try:
        if not outer and recurse:
            fn = fitting.moving(self, fn)
        result = _module_apply(self, fn, recurse)
    finally:
        _C.everywhere_scope(outer)
    if not outer:
        placing.apply(self)
    return result


def _keep_everywhere(module, name, param):
    """A parameter made on tt is kept whole on every card, where it fits."""
    if param is not None and param.device.type == "tt":
        fitting.made_on_tt(module, name, param)


def _with_room(make):
    """Optimizer.__init__, which looks first whether its state has room."""

    @functools.wraps(make)
    def made(self, *args, **options):
        make(self, *args, **options)
        fitting.training(self)

    return made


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


def _known_to_kernels(module):
    """transformers has `kernels` look for other code for a model's layers whenever it
    trains or is spread; that raises for a device it does not list. None is found."""
    check = module._validate_device_type

    @functools.wraps(check)
    def validate(device_type):
        if device_type != "tt":
            check(device_type)

    module._validate_device_type = validate


def _known_to_have_bf16(module):
    """transformers' Trainer asks this for bf16=True."""
    others = module.is_torch_bf16_gpu_available
    module.is_torch_bf16_gpu_available = lambda: others() or torch.tt.is_available()


def _known_to_trainer(module):
    """transformers' Trainer goes through a list of devices and ends at the CPU."""
    arguments = module.TrainingArguments
    choose = arguments.__dict__["_setup_devices"].func

    @functools.wraps(choose)
    def chosen(self):
        device = choose(self)
        if device.type != "cpu" or self.use_cpu or not torch.tt.is_available():
            return device
        self._n_gpu = 1
        return torch.device("tt", 0)

    arguments._setup_devices = functools.cached_property(chosen)
    arguments._setup_devices.__set_name__(arguments, "_setup_devices")


CHUNK_BYTES = 64 << 20  # of a chunk's logits in fp32


def _with_wide_chunks(module):
    """linear_cross_entropy in chunks goes over the rows, some twenty calls each time.
    How many rows are asked for only bounds its memory: on tt a chunk has at least as
    many as CHUNK_BYTES hold, or all."""
    chunked = module._linear_cross_entropy_batch_chunked_accumulator
    places = list(inspect.signature(chunked).parameters)
    at = places.index("batch_chunk_size")

    @functools.wraps(chunked)
    def accumulate(input, linear_weight, *args, **kwargs):
        if input.device.type == "tt" and len(args) > at - 2:
            rows = CHUNK_BYTES // (4 * max(linear_weight.shape[0], 1)) // 32 * 32
            rows = min(max(rows, 32), input.shape[0])
            args = (*args[: at - 2], max(args[at - 2], rows), *args[at - 1 :])
        return chunked(input, linear_weight, *args, **kwargs)

    module._linear_cross_entropy_batch_chunked_accumulator = accumulate


#: What is changed in a module of a library when a script imports it.
LATER = {
    "kernels._internals.layer.kernelize": _known_to_kernels,
    "torch.nn.modules.linear_cross_entropy": _with_wide_chunks,
    "transformers.training_args": _known_to_trainer,
    "transformers.utils.import_utils": _known_to_have_bf16,
}


class _AfterImport:
    """Finds the modules of LATER as Python does, and changes each once it has run."""

    def __init__(self, changes):
        self.changes = dict(changes)

    def find_spec(self, name, path=None, target=None):
        """The module's own spec; None for every other module."""
        change = self.changes.pop(name, None)
        spec = importlib.util.find_spec(name) if change else None
        if spec is None or spec.loader is None:
            return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _changed(module, change)

        spec.loader.exec_module = exec_module
        return spec


def _changed(module, change):
    try:
        change(module)
    except (AttributeError, KeyError):  # another version of the library: as it is
        pass


def install():
    """Installs them all."""
    for name in LATER.keys() & sys.modules.keys():
        _changed(sys.modules[name], LATER[name])
    sys.meta_path.insert(0, _AfterImport(LATER))
    if safetensors is not None:
        opened = _open_on_tt(safetensors.safe_open)
        safetensors.safe_open = safetensors.torch.safe_open = opened
    torch._tensor_str._tensor_str = _tensor_str
    torch.Tensor._reduce_ex_internal = _reduce_tensor
    torch.nn.Module._apply = _apply
    torch._TorchCompileInductorWrapper.__call__ = _compile_graph
    torch.amp.autocast_mode.autocast.__init__ = _autocast_on_tt
    torch.set_autocast_dtype("tt", torch.bfloat16)  # of this thread
    register_module_parameter_registration_hook(_keep_everywhere)
    torch.optim.Optimizer.__init__ = _with_room(torch.optim.Optimizer.__init__)
    adam._multi_tensor_adam = _fused_on_tt(adam._multi_tensor_adam, adam._fused_adam)
    sgd._multi_tensor_sgd = _fused_on_tt(sgd._multi_tensor_sgd, sgd._fused_sgd)
