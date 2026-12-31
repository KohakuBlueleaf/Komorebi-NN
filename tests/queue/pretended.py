"""A card that says at once that every call is done and computes nothing: the planner,
the memory and the queue run as over a real one, at any size, in milliseconds. Nothing
can be read back. open_pretended() before the first use of "tt". A call whose number is
added to LATE is given up instead; SAID: what the queue said of it. BLOCKS: the words of
each command's block, once it is a list."""

import ctypes
import mmap

import numpy as np

from komorebi_nn import _C, session
from komorebi_nn.kernels.local import arena_bytes

CHANNEL, STATUS, STATE = 1 << 30, 1 << 20, 512
RECORDS = STATUS + 4096  # queue/abi.h
STORE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32,
)
KEPT, LATE, SAID, ASKED = [], set(), [], []
GIVEN = []  # of each command: its handler, its program
STANDS = []  # and its count of cores, where a product stands (KNQ_A_PLACE)
BLOCKS = None


def open_pretended(memory=29 << 30, arena=None):
    """Opens one card of `memory` bytes with the grid of a P150A, `arena` bytes of each
    core for a command. Returns the list of the calls given to it, as numbers."""
    host = mmap.mmap(-1, CHANNEL)
    channel = np.frombuffer(host, np.uint8)
    done = channel[STATUS : STATUS + 4].view(np.uint32)
    channel[STATUS + STATE : STATUS + STATE + 4].view(np.uint32)[0] = 1  # it serves
    calls, left, entry = [], 0, []

    def store(window, first, words, count):
        nonlocal left
        for line in range(count):
            if BLOCKS is not None:
                if not left:
                    entry.clear()
                entry.extend(words[16 * line + p + p // 3 + 1] for p in range(12))
            if left:
                left -= 1
                if BLOCKS is not None and left == 0:
                    BLOCKS.append(entry[18 : 18 + entry[6]])  # KNQ_E_BODY, _BLOCK
                continue
            kind, number = words[16 * line + 1], words[16 * line + 2]
            left = max((kind >> 8 & 0xFF) - 1, 0)
            calls.append(number)
            header = words[16 * line + 6]
            GIVEN.append((header & 0xFF, header >> 24))
            STANDS.append((words[16 * line + 7] >> 16, words[16 * line + 13]))
            if number in LATE:
                record = channel[RECORDS + number % 2048 * 16 :][:8].view(np.uint32)
                record[:] = number, 2  # KNQ_LATE
            done[0] = number

    kept = STORE(store)
    KEPT.append((host, channel, kept))
    cores, columns, panels = 120, 12, (0, 7)
    place = [ctypes.cast(kept, ctypes.c_void_p).value, 0, 0, cores]
    place += [64 << 20, memory // 8, channel.ctypes.data, CHANNEL]
    place += [300_000, 32 << 10, columns, sum(1 << p for p in panels)]
    place += [arena or arena_bytes(1)]
    kernels = list(range(1, len(session.KERNELS) + 1))

    def quiet(card, program):
        return ""

    ASKED.append(quiet)
    _C.open_cards(
        1 << 62,
        [place],
        8,
        50.0,
        20.0,
        len(kernels) + 1,
        kernels,
        "none",
        quiet,
        quiet,
        SAID.append,
    )
    return calls
