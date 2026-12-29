"""A card that says at once that every call is done and computes nothing: the planner,
the memory and the queue run as over a real one, at any size, in milliseconds. Nothing
can be read back. open_pretended() before the first use of "tt"."""

import ctypes
import mmap

import numpy as np

from komorebi_nn import _C, session
from komorebi_nn.kernels.local import arena_bytes

CHANNEL, STATUS, STATE = 1 << 30, 1 << 20, 512  # queue/abi.h
STORE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32,
)
KEPT = []


def open_pretended(memory=29 << 30, arena=None):
    """Opens one card of `memory` bytes with the grid of a P150A, `arena` bytes of each
    core for a command. Returns the list of the calls given to it, as numbers."""
    host = mmap.mmap(-1, CHANNEL)
    channel = np.frombuffer(host, np.uint8)
    done = channel[STATUS : STATUS + 4].view(np.uint32)
    channel[STATUS + STATE : STATUS + STATE + 4].view(np.uint32)[0] = 1  # it serves
    calls, left = [], 0

    def store(window, first, words, count):
        nonlocal left
        for line in range(count):
            if left:
                left -= 1
                continue
            kind, number = words[16 * line + 1], words[16 * line + 2]
            left = max((kind >> 8 & 0xFF) - 1, 0)
            calls.append(number)
            done[0] = number

    kept = STORE(store)
    KEPT.append((host, channel, kept))
    cores, columns, panels = 120, 12, (0, 7)
    place = [ctypes.cast(kept, ctypes.c_void_p).value, 0, 0, cores]
    place += [64 << 20, memory // 8, channel.ctypes.data, CHANNEL]
    place += [300_000, 32 << 10, columns, sum(1 << p for p in panels)]
    place += [arena or arena_bytes(1)]
    kernels = list(range(1, len(session.KERNELS) + 1))
    quiet = lambda card, program: ""  # noqa: E731
    _C.open_cards(
        1 << 62, [place], 8, 30.0, len(kernels) + 1, kernels, "none", quiet, quiet
    )
    return calls
