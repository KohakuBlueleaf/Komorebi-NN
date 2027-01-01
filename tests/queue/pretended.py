"""A card that says at once that every call is done and computes nothing: the planner,
the memory and the queue run as over a real one, at any size, in milliseconds. Nothing
can be read back. open_pretended() before the first use of "tt". A call whose number is
added to LATE is given up instead; SAID: what the queue said of it. BLOCKS: the words of
each command's block, once it is a list."""

import ctypes
import mmap

import lists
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
STANDS = []  # and its first core, its cores, a product's place (KNQ_A_PLACE)
HOLD = []  # while it holds something no call is said to be done
BLOCKS = None


def open_pretended(memory=29 << 30, arena=None, cards=1, host_clock=0):
    """Opens `cards` cards of `memory` bytes with the grid of a P150A, `arena` bytes of
    each core for a command. Several have 118 cores each, for Komorebi keeps two of a
    card for its links. `host_clock` as KOMOREBI_NN_HOST_CLOCK. Returns the list of the
    calls given to the first, as numbers; the lists above hold what every card was
    given."""
    lists.watch()  # every list of a compiled graph is asked whether it is in order
    hosts = [mmap.mmap(-1, CHANNEL) for _ in range(cards)]
    channels = [np.frombuffer(host, np.uint8) for host in hosts]
    status, calls = channels[0][STATUS:], []

    def storing(card):
        """What takes the lines that `card` is given."""
        done = status[8 * card :][:4].view(np.uint32)
        status[STATE + 16 * card :][:4].view(np.uint32)[0] = 1  # it serves
        left, entry = 0, []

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
                if card == 0:
                    calls.append(number)
                header = words[16 * line + 6]
                GIVEN.append((header & 0xFF, header >> 24))
                group, place = words[16 * line + 7], words[16 * line + 13]
                STANDS.append((group & 0xFFFF, group >> 16, place))
                if number in LATE:
                    record = channels[card][RECORDS + number % 2048 * 16 :][:8]
                    record.view(np.uint32)[:] = number, 2  # KNQ_LATE
                if not HOLD:
                    done[0] = number

        return STORE(store)

    cores, columns, panels, places = 120 if cards == 1 else 118, 12, (0, 7), []
    for card in range(cards):
        kept = storing(card)
        KEPT.append((hosts, channels, kept))
        place = [ctypes.cast(kept, ctypes.c_void_p).value, 0, card * cores, cores]
        place += [64 << 20, memory // 8, channels[card].ctypes.data, CHANNEL]
        place += [300_000, 32 << 10, columns, sum(1 << p for p in panels)]
        places.append([*place, arena or arena_bytes(cards)])
    kernels = list(range(1, len(session.KERNELS) + 1))

    def quiet(card, program):
        return ""

    ASKED.append(quiet)
    _C.open_cards(
        1 << 62,
        host_clock,
        places,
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
