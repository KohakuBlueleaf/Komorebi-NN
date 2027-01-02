"""Opening the cards, and facts about what runs on them."""

import atexit
import math
import os
import threading
from pathlib import Path

import torch

from komorebi_nn import _C

#: Tensors of at least this many bytes are split over the cards when they are made.
SPLIT_FROM = 4 << 20
#: The least utilization, of 1024, that the threads which give calls ask the kernel to
#: clock their CPU for: the lowest of 512, 768 and 1024 that kept the clock up.
HOST_CLOCK = 768
#: The part of a card left free beside the weights where they are split to fit.
WORK = 0.1
#: Bytes of each pretended card of the host implementation.
HOST_MEMORY = 32 << 30
#: A card's memory by the beginning of the driver's card type, and what an opening keeps
#: of it for the programs, rounded up: what is told of a card that is not open.
CARD_MEMORY = {"p100": 28 << 30, "p150": 32 << 30}
KEPT_MEMORY = 1200 << 20
#: What counters() tells of any device.
COUNTS = "calls", "uploads", "downloads", "exchanges", "exchanged_bytes", "copies_used"

_lock = threading.RLock()
_open = None  # the session.Cards under the open device
_pretended = None  # a prebuild's, opened for a kernel's build() before any tensor
_openings = 0
_work = WORK  # the open cards'
_left = None  # in a forked child, [what _open was] when its parent had opened the cards


def _setting(name, none):
    return int(os.environ.get(name, none))


def _on_cards():
    """Whether the calls run on cards, or, for trying code without one, on the host."""
    kind = os.environ.get("KOMOREBI_NN_DEVICE", "cards")
    if kind not in ("cards", "host"):
        raise ValueError(f"KOMOREBI_NN_DEVICE is {kind!r}: write cards or host")
    return kind == "cards"


def _refuse_missing(chips):
    """Raises where the machine lacks one of `chips` and none is pretended (Komorebi's
    mock)."""
    # Here and in mesh(), so that the host device needs no Komorebi to be loaded.
    from komorebi.device import mock  # noqa: PLC0415
    from komorebi.session import process  # noqa: PLC0415

    if mock.active():
        return
    there = process.card_entries()
    if there and (absent := [chip for chip in chips if chip not in there]):
        raise RuntimeError(
            f"komorebi_nn: this machine has no Tenstorrent card {absent}; it has "
            f"{there}. Name those in mesh() or TT_VISIBLE_DEVICES"
        )
    if not there:
        raise RuntimeError(
            "komorebi_nn: this machine shows no Tenstorrent card (/dev/tenstorrent). "
            "KOMOREBI_NN_DEVICE=host computes on the CPU instead: right, but slow, for "
            "trying code without a card"
        )


def _forked():
    """In a forked child: the open cards stay the parent's, and are not closed here."""
    global _lock, _open, _left
    _lock = threading.RLock()
    if _C.leave() and _left is None:
        _left, _open = [_open], None
        atexit.unregister(close)
        if _left[0] is not None:
            atexit.unregister(_left[0].close)


os.register_at_fork(after_in_child=_forked)


def in_bad_fork():
    """Whether this is a forked child of a process that had opened the cards."""
    return _left is not None


def _visible():
    """The cards TT_VISIBLE_DEVICES names; empty: it hides none."""
    return [int(c) for c in os.environ.get("TT_VISIBLE_DEVICES", "").split(",") if c]


def work_share():
    """The part of each card that fitting.py leaves free for the work."""
    return _work


def openings():
    """How many times cards were opened."""
    return _openings


def mesh(chips, shape=None, *, split_from=None, memory=None, work=None):
    """Opens the cards `chips` (a list of numbers) as one device and returns it. The
    same number of cards again returns the open one. `shape` is accepted and unused:
    the cards form one row. `memory`: bytes to use of each card (default: all). `work`:
    the part of a card, below 1, to leave free beside the weights where a model is split
    because it does not fit (default: WORK).

    With KOMOREBI_NN_DEVICE=host the calls run on the CPU, as many pretended cards with
    `memory` each."""
    global _open, _openings, _pretended, _work
    chips = list(chips)
    if not chips:
        raise ValueError("komorebi_nn: no cards asked for")
    if in_bad_fork():
        raise RuntimeError(
            "Cannot re-initialize tt in forked subprocess: the cards are open in the "
            "process it was forked from. Let a DataLoader's workers give CPU tensors "
            "and move them to tt in the main process. To use tt with multiprocessing, "
            "you must use the 'spawn' start method, and cards for each process"
        )
    if split_from is None:
        split_from = _setting("KOMOREBI_NN_SPLIT_FROM", SPLIT_FROM)
    host_clock = _setting("KOMOREBI_NN_HOST_CLOCK", HOST_CLOCK)
    if memory is None:
        memory = _setting("KOMOREBI_NN_MEMORY", 0)
    if work is None:  # of an open one it stays
        told = float(os.environ.get("KOMOREBI_NN_WORK") or WORK)
        work = _work if _C.cards() == len(chips) else told
    if not 0 <= work < 1:
        raise ValueError(f"komorebi_nn: work is a part of a card, 0 to 1; got {work}")
    _work = work
    with _lock:
        if _C.cards() == len(chips):
            return torch.device("tt", 0)
        _openings += 1
        if _C.cards() or not _on_cards():
            _C.open_host(len(chips), split_from, memory or HOST_MEMORY)
        else:
            _refuse_missing(chips)
            from komorebi_nn import session  # noqa: PLC0415

            visible = _visible() or chips
            if hidden := [chip for chip in chips if chip not in visible]:
                raise ValueError(
                    f"komorebi_nn: cards {hidden} are hidden: TT_VISIBLE_DEVICES shows "
                    f"{visible}; name those, or leave mesh() out to use the first"
                )
            opened, _pretended = _pretended, None
            if opened is None:
                opened = session.Cards(session.families, chips, memory)
            if opened.queue is None:  # a prebuild: all is built, the script stops
                opened.close()
                session.said("built; a prebuild does not run the script")
                raise SystemExit(0)
            try:
                *kernels, send = opened.kernels()
                log = str(opened.log.path)  # a card's failure names it
                told = opened.waited, opened.ended, session.said
                own = split_from, host_clock
                _C.open_cards(*own, *opened.queue, send, kernels, log, *told)
            except BaseException:
                opened.close()
                raise
            _open = opened
            atexit.register(close)
    return torch.device("tt", 0)


def default_chips():
    """The cards the first use of the device opens: KOMOREBI_NN_CARDS of them, from 0 on
    or of those TT_VISIBLE_DEVICES names."""
    count = _setting("KOMOREBI_NN_CARDS", 1)
    chips = list(range(count))
    visible = _visible()
    if visible and _on_cards():
        chips = visible[:count]
        if len(chips) < count:
            raise ValueError(
                f"KOMOREBI_NN_CARDS asks for {count} cards and TT_VISIBLE_DEVICES "
                f"shows only {visible}"
            )
    return chips


def open_default():
    """Opens default_chips()."""
    mesh(default_chips())


def pretended():
    """A prebuild's cards, for what is built before the script's first tensor."""
    global _pretended
    from komorebi_nn import session  # noqa: PLC0415

    if _pretended is None:
        _pretended = session.Cards(session.families, default_chips())
    return _pretended


def device(chip=0):
    """Opens one card and returns it as a torch.device."""
    return mesh([chip])


def open(device_ids=0, mesh_shape=None):
    """device() of one number, mesh() of a list."""
    return mesh([device_ids] if isinstance(device_ids, int) else device_ids)


def close(device=None):
    """Closes the cards. Tensors still on them can no longer be used."""
    global _open
    with _lock:
        try:
            _C.close()
        finally:
            opened, _open = _open, None
            if opened is not None:
                atexit.unregister(close)
                opened.close()


def cards():
    """How many cards are open (0: none yet)."""
    return _C.cards()


def synchronize(device=None):
    """Waits until every queued call is done. Raises for a call that did not end: once
    it is given up, or the cards' run has ended."""
    _C.synchronize()


def chips_in_use():
    """The open cards, or those that the first use would open."""
    return default_chips() if _open is None else list(_open.session.cards)


def _card_type(chip):
    """The driver's card type, as "p150a"; None for Komorebi's mock."""
    from komorebi.device import mock  # noqa: PLC0415
    from komorebi.session import process  # noqa: PLC0415

    if mock.active():
        return None
    _refuse_missing([chip])
    entry = f"tenstorrent!{process.driver_number(chip)}"
    file = process.CARD_FILES["type"]
    return (
        (Path(process.SYS) / "class" / "tenstorrent" / entry / file).read_text().strip()
    )


def card_name():
    """What runs the calls: "host", or the card, as "Tenstorrent Blackhole P150A". Of
    the driver's files: it opens no card."""
    if not _on_cards() or (_C.cards() and _open is None):
        return _C.kind() if _C.cards() else "host"
    from komorebi.session import process  # noqa: PLC0415

    first = chips_in_use()[0]
    kind, arch = _card_type(first), process.card_arch(first)
    return " ".join(
        ["Tenstorrent", arch.capitalize(), *([kind.upper()] if kind else [])]
    )


def _unopened():
    """(allocated, peak, free, total) of one card before any is open: about what an
    opening would find, nothing free of a card that another process holds. None for a
    card of which that is not known."""
    most = _setting("KOMOREBI_NN_MEMORY", 0)
    if not _on_cards():
        return 0, 0, most or HOST_MEMORY, most or HOST_MEMORY
    from komorebi.session import process  # noqa: PLC0415

    each, holders = [], []
    for chip in default_chips():
        each.append(CARD_MEMORY.get((_card_type(chip) or "p150")[:4]))
        holders.append(process.chip_holder(chip))
    if None in each:
        return None
    total = min(each) - KEPT_MEMORY
    total = min(total, most or total)
    return 0, 0, 0 if any(holders) else total, total


def memory_stats(device=None, per_chip=False):
    """{allocated, peak, free, total} bytes: of the fullest card with `per_chip`, else
    that times the number of cards. Before the cards are open it opens none: `total` is
    then about what their type has, and nothing is free of a card in use."""
    cards = _C.cards()
    if not cards and (told := _unopened()):
        stats = dict(zip(("allocated", "peak", "free", "total"), told, strict=True))
        each = 1 if per_chip else len(default_chips())
        return {k: v * each for k, v in stats.items()}
    allocated, peak, total = _C.memory()
    stats = {
        "allocated": allocated,
        "peak": peak,
        "free": total - allocated,
        "total": total,
    }
    return stats if per_chip else {k: v * _C.cards() for k, v in stats.items()}


def hold_calls(on=True):
    """Whether eager's calls are held until the next are known and given joined where
    that is fewer commands (docs/running.md, "Calls given together"). Off, equal calls
    give equal bits in every run. Returns what it was."""
    return _C.hold_calls(on)


def poison(value=math.nan, only=None):
    """From now on fills the cores' working memory with `value` before every command,
    and the card's memory that a call's commands hand each other when it is made, so
    that one that reads what none has written gives a wrong answer at once; None ends
    it. Two values find more than one: NaN shows where 0 times it is taken, 1e30 where
    a comparison or a maximum drops a NaN. `only` fills the cores alone, before that
    one of the commands from here on, counted from 0, which tells whose fault it is.
    Every command then waits for the one before, so what goes wrong only between
    commands under way together is not found, and exchanges between cards are not
    covered."""
    if value is not None:
        half = torch.tensor(value, dtype=torch.bfloat16).view(torch.uint16).item()
        value = half << 16 | half  # the same number to a float32 and to two bfloat16
        if not _C.cards():
            open_default()
    if _C.cards():
        _C.poison(value, only)


def counters():
    """Counts since the cards were opened: calls, uploads, downloads, exchanges between
    cards and their bytes, and the device's own (calls by name)."""
    if not _C.cards():
        return dict.fromkeys(COUNTS, 0)
    return {**_C.device_counts(), **_C.counters()}


def fallback_counts():
    """{operator: calls} without a kernel on a card: they ran on the CPU, under
    KOMOREBI_NN_CPU_FALLBACK=1, or on the host device, where a card would raise."""
    return _C.fallback_counts()


def reset_fallback_counts():
    """Clears fallback_counts()."""
    _C.reset_fallback_counts()
