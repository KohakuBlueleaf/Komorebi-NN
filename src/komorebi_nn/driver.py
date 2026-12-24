"""The card's driver file: what the queue asks of the driver itself. A killed process
leaves its programs running on the card: the driver stops the queue's thread when the
process ends, and the next process takes the card back (take_back)."""

import fcntl
import os
import struct
import time

from komorebi.bench.power import driver_number
from komorebi.session import process

NOC_WRITE_AT_CLOSE, NOC_READ, NOC_WRITE = (0xFA << 8 | n for n in (14, 18, 19))
TIMEOUT = 5.0  # seconds a stopped program has to return

# The X280 tiles a session uses, by hardware index, and the register that holds a tile
# in reset (bit 4 + index: released), on Blackhole.
TILES = {0: (8, 3), 1: (8, 9)}
ARC, RESET = (8, 0), 0x80030014


class CardLeft(RuntimeError):
    """A card holds the programs of a process that is gone, and they do not stop."""


class DriverFile:
    """The driver's file of card `card` (as this process numbers them). A context
    manager; the file is open from here to close(). `held`: opened after a
    session; the driver then leaves the card's power state, and so the X280's clock."""

    def __init__(self, card, held=False):
        # O_APPEND: the driver's word for a file that asks for power itself. Opening
        # any other sets the clocks anew, the X280's to 800 MHz.
        flags = os.O_RDWR | (os.O_APPEND if held else 0)
        self.file = os.open(f"/dev/tenstorrent/{driver_number(card)}", flags)

    def _io(self, request, tile, address, value=0):
        """One 4- or 8-byte access over the NoC, by the driver."""
        width = 4 if tile == ARC else 8
        words = bytearray(
            struct.pack("<IIHHBB2xQQ", 32, 0, *tile, 0, width, address, value)
        )
        fcntl.ioctl(self.file, request, words)
        return struct.unpack_from("<Q", words, 24)[0]

    def read(self, tile, address):
        """The 8 bytes (4 of the ARC tile) at `address` of `tile` (x, y)."""
        return self._io(NOC_READ, tile, address)

    def write(self, tile, address, value):
        """Writes 8 bytes at `address` of `tile` (x, y)."""
        self._io(NOC_WRITE, tile, address, value)

    def write_at_close(self, tile, address, word):
        """The 4 bytes the driver writes when this file closes, a killed process's too
        and before its memory is unmapped; tile None: nothing after all."""
        x, y = tile or (0, 0)
        words = struct.pack(
            "<IIBBBxIQQ", 32, 0, tile is not None, x, y, 0, address, word
        )
        fcntl.ioctl(self.file, NOC_WRITE_AT_CLOSE, words)

    def close(self):
        """Closes the file (once)."""
        if self.file is not None:
            os.close(self.file)
            self.file = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _records(file, tile, first):
    """The word at `first` of each of the four cores' records, 64 bytes a core."""
    return [file.read(tile, first + 64 * core) for core in range(4)]


def _until(file, tile, first, phase, card):
    """Waits until all four cores of `tile` have `phase` in the word at `first`."""
    until = time.monotonic() + TIMEOUT
    while (seen := _records(file, tile, first)) != [phase] * 4:
        if time.monotonic() > until:
            raise CardLeft(
                f"card {card} holds the programs of a process that is gone, and its "
                f"X280 at {tile} did not stop within {TIMEOUT:g} s (phases "
                f"{[hex(one) for one in seen]}): {process.reset(card)}"
            )
        time.sleep(0.001)


def take_back(card, words):
    """Ends what a process that is gone left running on `card`'s X280, as that process
    would have: whether there was any. Nothing while a live process holds the card.
    `words`: the names of tt-metal's x280_hart_protocol.h (native/cards)."""
    if process.card_arch(card) != "blackhole" or process.chip_holder(card) is not None:
        return False
    with DriverFile(card) as file:
        released = file.read(ARC, RESET)
        left = []
        for index, tile in TILES.items():
            if released >> 4 + index & 1:  # in reset nothing of it can be read
                phases = _records(file, tile, words["PHASE"])
                ran = _records(file, tile, words["RAN"])
                same = ran == _records(file, tile, words["RUN"])
                if set(phases) <= {words["RUNNING"], words["RETURNED"]} and same:
                    left.append(tile)
        for tile in reversed(left):  # the thread before its dispatcher
            for step, phase in (("STOP", "RETURNED"), ("RETURN_ACK", "IDLE")):
                for core in range(4):
                    file.write(tile, words["COMMAND"] + 64 * core, words[step])
                _until(file, tile, words["PHASE"], words[phase], card)
        return bool(left)
