"""torch.tt, the counterpart of torch.cuda. The cards in use are one device, tt:0."""

import contextlib
import types
from dataclasses import dataclass

import torch

from komorebi_nn import _C
from komorebi_nn.device import (  # noqa: F401
    card_name,
    chips_in_use,
    counters,
    in_bad_fork,
    memory_stats,
    synchronize,
)


def is_available():
    """True: the device is registered."""
    return True


#: torch.utils.checkpoint reads it to keep the generator's state for the recomputation;
#: tt's generator is there before a card is open.
_initialized = True


def is_initialized():
    """True when the cards are open."""
    return _C.cards() > 0


def _is_in_bad_fork():
    """True in a forked child of a process that had opened the cards."""
    return in_bad_fork()


def device_count():
    """1: the cards work as one device."""
    return 1


def current_device():
    """0, the only device."""
    return 0


def set_device(device):
    """Takes tt:0 (or 0) only."""
    index = device if isinstance(device, int) else torch.device(device).index
    if index not in (0, None):
        raise ValueError(
            f"tt has one device, tt:0; got {device}. Several cards work as that one: "
            "open them with komorebi_nn.mesh([0, 1])"
        )


class device:
    """A context in which tt:0 is the current device: it always is."""

    def __init__(self, device):
        set_device(device)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return None


class Stream(torch.Stream):
    """The one queue of the cards: calls run in the order they are made."""

    def __new__(cls, device=None, priority=0):
        """Any two are the same queue."""
        return super().__new__(cls, device="tt", priority=priority)


class Event(torch.Event):
    """A point in the queue."""

    def __new__(cls, enable_timing=False, blocking=False, interprocess=False):
        """As torch.Event on tt."""
        return super().__new__(
            cls,
            "tt",
            enable_timing=enable_timing,
            blocking=blocking,
            interprocess=interprocess,
        )


def current_stream(device=None):
    """The one stream."""
    return Stream()


default_stream = current_stream


def stream(stream):
    """A context in which calls go to `stream`: they always go to the one there is."""
    return contextlib.nullcontext(stream)


def mesh_size():
    """How many cards are open (0: none yet)."""
    return _C.cards()


def device_name(device=None):
    """What runs the calls: "host", or the card, as "Tenstorrent Blackhole P150A"."""
    return card_name()


get_device_name = device_name


def memory_allocated(device=None):
    """Bytes held by live tensors, over all cards."""
    return memory_stats()["allocated"]


def max_memory_allocated(device=None):
    """The peak of memory_allocated() since the last reset."""
    return memory_stats()["peak"]


memory_reserved = memory_allocated
max_memory_reserved = max_memory_allocated


def mem_get_info(device=None):
    """(free, total) bytes over all cards; before they are open, as memory_stats()."""
    stats = memory_stats()
    return stats["free"], stats["total"]


@dataclass(frozen=True)
class DeviceProperties:
    """What get_device_properties() tells: `total_memory` in bytes, over all `cards`."""

    name: str
    total_memory: int
    cards: int


def get_device_properties(device=None):
    """The name, the memory and the number of the cards in use."""
    return DeviceProperties(device_name(), memory_stats()["total"], len(chips_in_use()))


def memory_summary(device=None, abbreviated=False):
    """The memory of the cards in use, as text."""
    stats = memory_stats(per_chip=True)
    lines = [f"{device_name()}, {len(chips_in_use())} card(s); MiB on the fullest card"]
    lines += [f"{name:>10} {held / 2**20:12,.1f}" for name, held in stats.items()]
    return "\n".join(lines)


def reset_peak_memory_stats(device=None):
    """Counts the peak from what is held now."""
    if _C.cards():
        _C.reset_peak()


def empty_cache():
    """Does nothing: memory is given back when a tensor dies."""


def mesh_stats(device=None):
    """Exchanges between cards since they were opened: their number, their bytes, and
    the reads a kept copy served instead."""
    counts = counters()
    return {k: counts[k] for k in ("exchanges", "exchanged_bytes", "copies_used")}


def manual_seed(seed):
    """Seeds tt's generator."""
    _C.default_generator().manual_seed(int(seed))


manual_seed_all = manual_seed


def seed():
    """Seeds tt's generator from the system's randomness."""
    _C.default_generator().seed()


seed_all = seed


def initial_seed():
    """The seed of tt's generator."""
    return _C.default_generator().initial_seed()


def get_rng_state(device="tt"):
    """The state of tt's generator, a CPU tensor of bytes."""
    return _C.default_generator().get_state()


def set_rng_state(new_state, device="tt"):
    """Restores the state of tt's generator."""
    _C.default_generator().set_state(new_state)


def get_amp_supported_dtype():
    """The dtypes torch.autocast("tt") takes."""
    return [torch.bfloat16]


def is_bf16_supported(including_emulation=True):
    """True: bfloat16 is held and computed as it is."""
    return True


# ---- what scripts written for torch.cuda use besides ----

OutOfMemoryError = torch.OutOfMemoryError
reset_max_memory_allocated = reset_peak_memory_stats


def init():
    """Nothing: the cards open at their first use."""


def ipc_collect():
    """Nothing: no memory is shared with other processes."""


def get_rng_state_all():
    """The generator's state, in a list as of one device."""
    return [get_rng_state()]


def set_rng_state_all(new_states):
    """Sets what get_rng_state_all() gave."""
    for state in new_states:
        set_rng_state(state)


class _Autocast(torch.amp.autocast):
    """torch.amp.autocast("tt"), as torch.cuda.amp.autocast is for cuda."""

    def __init__(self, enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        super().__init__("tt", dtype, enabled, cache_enabled)


class _GradScaler(torch.amp.GradScaler):
    """torch.amp.GradScaler("tt"), as torch.cuda.amp.GradScaler is for cuda."""

    def __init__(self, *args, **options):
        super().__init__("tt", *args, **options)


amp = types.SimpleNamespace(autocast=_Autocast, GradScaler=_GradScaler)
