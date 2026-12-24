"""Opening the cards, and facts about what runs on them."""

import torch

from komorebi_nn import _C

#: Tensors of at least this many bytes are split over the cards when they are made.
SPLIT_FROM = 1 << 20
#: Bytes of each pretended card of the host implementation.
HOST_MEMORY = 32 << 30


def mesh(chips, shape=None, *, split_from=SPLIT_FROM, memory=HOST_MEMORY):
    """Opens the cards `chips` (a list of numbers) as one device and returns it. The
    same number of cards again returns the open one. `shape` is accepted and unused:
    the cards form one row."""
    _C.open("host", len(chips), split_from, memory)
    return torch.device("tt", 0)


def device(chip=0):
    """Opens one card and returns it as a torch.device."""
    return mesh([chip])


def open(device_ids=0, mesh_shape=None):
    """device() of one number, mesh() of a list."""
    return mesh([device_ids] if isinstance(device_ids, int) else device_ids)


def close(device=None):
    """Closes the cards. Tensors still on them can no longer be used."""
    _C.close()


def cards():
    """How many cards are open (0: none yet)."""
    return _C.cards()


def synchronize(device=None):
    """Waits until every queued call is done."""
    _C.synchronize()


def memory_stats(device=None, per_chip=False):
    """{allocated, peak, free, total} bytes: of the fullest card with `per_chip`, else
    that times the number of cards."""
    allocated, peak, total = _C.memory()
    stats = {
        "allocated": allocated,
        "peak": peak,
        "free": total - allocated,
        "total": total,
    }
    return stats if per_chip else {k: v * _C.cards() for k, v in stats.items()}


def counters():
    """Counts since the cards were opened: calls, uploads, downloads, exchanges between
    cards and their bytes, and the device's own (calls by name)."""
    return {**_C.device_counts(), **_C.counters()}


def fallback_counts():
    """{operator: calls} that ran on the CPU under KOMOREBI_NN_CPU_FALLBACK=1."""
    return _C.fallback_counts()


def reset_fallback_counts():
    """Clears fallback_counts()."""
    _C.reset_fallback_counts()
