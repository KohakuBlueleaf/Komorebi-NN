"""Komorebi-NN: Tenstorrent cards as the PyTorch device "tt".

Import it and use "tt" as any device: x.to("tt"), model.to("tt"), device="tt". The cards
open by themselves at the first use; device() and mesh() choose how many.
"""

import torch

from komorebi_nn import _C, device_module, patches
from komorebi_nn.attention import sdpa, sdpa_varlen
from komorebi_nn.auditing import NotFinite, audit
from komorebi_nn.block_float import block_float_, block_float_linears, storage_format
from komorebi_nn.decode import DecodeLoop, greedy_decode
from komorebi_nn.device import (
    cards,
    close,
    counters,
    device,
    fallback_counts,
    memory_stats,
    mesh,
    open,
    poison,
    reset_fallback_counts,
    synchronize,
)
from komorebi_nn.placing import (
    colwise,
    place,
    placement,
    replicate,
    rowwise,
    shard,
)
from komorebi_nn.plain import (
    Captured,
    Numerics,
    capture,
    current_numerics,
    numerics,
    numerics_for,
    sdpa_kernel,
)
from komorebi_nn.profiling import profile
from komorebi_nn.stats import diff_stats, format_stats

__version__ = "0.1.0"

__all__ = [
    "Captured",
    "DecodeLoop",
    "NotFinite",
    "Numerics",
    "audit",
    "block_float_",
    "block_float_linears",
    "capture",
    "cards",
    "close",
    "colwise",
    "counters",
    "current_numerics",
    "device",
    "diff_stats",
    "fallback_counts",
    "format_stats",
    "greedy_decode",
    "kernel",
    "memory_stats",
    "mesh",
    "numerics",
    "numerics_for",
    "open",
    "place",
    "placement",
    "poison",
    "profile",
    "replicate",
    "reset_fallback_counts",
    "rowwise",
    "sdpa",
    "sdpa_kernel",
    "sdpa_varlen",
    "shard",
    "storage_format",
    "synchronize",
]


def __getattr__(name):
    """`kernel` when first asked for: it imports Komorebi, most of a second."""
    if name != "kernel":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from komorebi_nn.own import kernel  # noqa: PLC0415

    globals()[name] = kernel
    return kernel


torch.utils.rename_privateuse1_backend("tt")
torch._register_device_module("tt", device_module)
torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)
patches.install()
_C.set_cpu_fallback(patches.setting("KOMOREBI_NN_CPU_FALLBACK"))
