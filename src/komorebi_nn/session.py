"""The cards under the queue: one Komorebi session, one load of every program with the
queue's thread, each card's memory as one tensor, and the threads' lists started."""

import atexit
import contextlib
import copy
import functools
import hashlib
import importlib.util
import math
import os
import re
import shutil
import signal
import sys
import threading
import time
import warnings
from pathlib import Path

import komorebi as km
from komorebi import abi, formats
from komorebi.builder import flags
from komorebi.device import mock, remembered
from komorebi.device import native as metal
from komorebi.device.tensor import unwritten
from komorebi.program import thread
from komorebi.session import process
from komorebi.session.dispatch.left import DriverFile

from komorebi_nn import _C, matched, stuck
from komorebi_nn.kernels.kernels import kernels_for
from komorebi_nn.kernels.local import arena_bytes, with_rare_steps

HERE = Path(__file__).resolve().parent
CLUSTER = 1  # the X280 cluster whose thread runs the list
THREAD = HERE / "native" / "queue" / "thread" / "queue.c"
FIRST = 1  # the first call
LAYOUT = thread.layout()
# the handler of each nn::plan::Kernel (kernels/plan/plan.hpp), in its order: a new
# family is its handlers in kernels.py, here and in that list
KERNELS = [
    "copy",
    "blocks",
    "map",
    "reduce",
    "product",
    "attention",
    "normalize",
    "scatter",
    "attention_backward",
    "sort",
    "scan",
    "nonzero",
    "pool",
    "normalize_backward",
    "normalize_groups",
    "normalize_groups_backward",
    "poison",
    "scatter_images",
    "softmax",
    "softmax_backward",
    "lookup",
    "window",
    "reduce_tiles",
    "scan_tiles",
    "topk_tiles",
    "attention_long_backward",
    "map",  # of whole pages: what the movers do alone
    "uneven_blocks",
    "recode",
    "solve",
    "sort_exchange",
    "search",
]
MESH_KERNEL_BYTES = 100 << 10  # of a core's L1: the runtime's kernels on several cards
# The arena is one stretch of every bank whatever its page. Komorebi's own transfers
# keep room for two of the largest page in each core's L1, so it is a small one.
ARENA_PAGE = 16 << 10
# what a core moves at once to or from the host: a tensor's largest page is as fast
TRANSFER_CHUNK = 4 << 10
# left in every bank for what a load puts there (its parts, tables and regions)
LOAD_ROOM = 128 << 20
STAGING_LEAST = 64 << 20


def _words(header):
    """The KNQ_* constants of the header the host and the queue's thread share."""
    found = {}
    define = re.compile(r"^#define (KNQ_\w+) ([^/\n]+)", re.M)
    for name, value in define.findall(header.read_text()):
        found[name] = abi.evaluate(value, found)
    return found


ABI = HERE / "native" / "queue" / "abi.h"
WORDS = _words(ABI)


def families(opened):
    """The program behind the device's calls, for the Komorebi session `opened`: the
    families of nearly every call stay in a core's memory, the rare ones
    (`overlay=True`) take turns in one place beside them."""
    kernels = kernels_for(len(getattr(opened, "cards", "1")))  # a km.Session has one
    # ordered: a core takes the queue's commands one after another by itself
    made = kernels(session=opened, form="runtime", ordered=True, log=opened.log)
    made = with_rare_steps(made)
    return [made.slots(count=1, home=True, service="shared")]


def ports_file():
    """Where the module _cards of these sources is built."""
    source = HERE / "native" / "cards" / "cards.cpp"
    used = [source, ABI]
    digest = hashlib.sha256(b"".join(file.read_bytes() for file in used)).hexdigest()
    return metal.cache_directory() / f"komorebi-nn-{digest[:16]}" / "_cards.abi3.so"


def built_mark(count):
    """The file an opening of `count` cards leaves, named by what its builds are made
    from and where that stands. For the line of a first use alone: what is built, only
    the caches know, and a prebuild asks them by an opening."""
    tree = metal.metal_tree()
    digest = hashlib.sha256(remembered.code_digest().encode())
    digest.update(f"{HERE} {Path(km.__file__).parent}".encode())  # in the parts' keys
    for folder in (Path(km.__file__).parents[1] / "komorebi_native", HERE):
        for file in sorted(folder.rglob("*")):
            if file.is_file() and file.suffix not in (".pyc", ".so"):
                digest.update(file.name.encode() + file.read_bytes())
    library = tree / "build" / "lib" / "libtt_metal.so"
    made = library.stat().st_mtime_ns if library.exists() else 0
    digest.update(f"{tree} {made} {os.environ.get('TT_METAL_CACHE')}".encode())
    name = f"komorebi-nn-built-{count}-{digest.hexdigest()[:16]}"
    return metal.cache_directory() / name


def built(count):
    """Whether built_mark is there, and tt-metal's cache beside it still."""
    cache = Path(os.environ.get("TT_METAL_CACHE") or Path.home() / ".cache")
    return built_mark(count).exists() and any(cache.glob("tt-metal-cache*"))


@functools.cache
def ports():
    """The module _cards (native/cards), built at the first use on a tt-metal tree."""
    source = HERE / "native" / "cards" / "cards.cpp"
    out = ports_file()
    if not out.exists():
        made = out.parent / f"{os.getpid()}" / out.name
        includes = [HERE / "native"]
        flags.build_cxx("pymodule", metal.metal_tree(), made, source, includes)
        made.replace(out)
    spec = importlib.util.spec_from_file_location("_cards", out)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def said(line):
    """A line the user reads, on stderr."""
    print(f"komorebi_nn: {line}", file=sys.stderr, flush=True)


class Log:
    """What the openings of `cards` report: Komorebi's kernel and L1 tables, and
    tt-metal's lines, in one file of the cache for each process, the last KEPT of them.
    `echo`, when given, is also called with each of Komorebi's lines."""

    KEPT = 8

    def __init__(self, cards, echo=None):
        self.echo = echo
        self.name = f"komorebi-nn-card{'-'.join(map(str, cards))}"
        self.path = metal.cache_directory() / f"{self.name}.pid{os.getpid()}.log"
        self.held = []  # until save(): tt-metal empties the file at its first line

    def __call__(self, line):
        """Keeps a line of Komorebi's report."""
        self.held.append(f"{line}\n")
        if self.echo is not None:
            self.echo(line)

    def save(self):
        """Appends the lines kept to the file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # not open(): kmr prebuild would put the file beside, as a script's result
        appending = os.O_WRONLY | os.O_APPEND | os.O_CREAT
        with os.fdopen(os.open(self.path, appending), "a") as file:
            file.writelines(self.held)
        self.held = []

    def files(self):
        """The processes' files for these cards, the newest first."""
        found = []
        for path in self.path.parent.glob(f"{self.name}.pid*.log"):
            with contextlib.suppress(FileNotFoundError):  # another process clears too
                found.append((path.stat().st_mtime, path))
        return [path for _, path in sorted(found, reverse=True)]

    def clear(self):
        """Takes away the files of processes that are gone, but for the last KEPT."""
        for path in self.files()[self.KEPT :]:
            pid = path.suffixes[-2].removeprefix(".pid")
            if not Path(f"/proc/{pid}").exists():
                path.unlink(missing_ok=True)
                shutil.rmtree(path.with_suffix(""), ignore_errors=True)

    @contextlib.contextmanager
    def metal_lines(self):
        """tt-metal's logger, made at its first line and kept, writes to the file and
        not to stdout, and its reports go into a folder beside it, not into the
        script's; TT_LOGGER_FILE and TT_METAL_LOGS_PATH, when set, decide instead."""
        ours = {}
        if not {"TT_LOGGER_FILE", "TT_METAL_LOGGER_FILE"} & os.environ.keys():
            ours["TT_LOGGER_FILE"] = str(self.path)
        if "TT_METAL_LOGS_PATH" not in os.environ:
            folder = self.path.with_suffix("")
            folder.mkdir(parents=True, exist_ok=True)
            ours["TT_METAL_LOGS_PATH"] = str(folder)
        os.environ.update(ours)
        try:
            yield
        finally:
            for name in ours:
                del os.environ[name]


def refuse_held(cards):
    """Raises CardBusy when another process holds one of `cards`. Before any driver file
    is opened: an opening sets the clocks of a card anew, the holder's too."""
    for card in cards:
        holder = process.chip_holder(card)
        if holder is not None:
            raise km.errors.CardBusy(
                f"card {card} is in use by process {holder}: wait until it exits, or "
                "name a free card in TT_VISIBLE_DEVICES",
                pid=holder,
            )


def refuse_unmatched():
    """Raises where the library was built from other headers than the kernels are."""
    commands = Path(km.__file__).parents[1] / "komorebi_native" / "include"
    if changed := matched.changed(_C.headers(), commands):
        tree = HERE.parents[1]
        command = "pip install --no-build-isolation --force-reinstall --no-deps "
        command += "komorebi-nn's source tree"
        if (tree / "setup.py").is_file():
            command = f"cd {tree} && {sys.executable} setup.py build_ext --inplace"
        raise RuntimeError(
            "komorebi_nn: its library is not of the headers that the kernels are built "
            f"from; since it was built, {', '.join(changed)} changed. The two would "
            f"read each other's words wrong. Build the library again: {command}"
        )


@contextlib.contextmanager
def uninterrupted():
    """Ctrl-C waits until the block ends, on the main thread: a card must not be left
    running when its process goes."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    came = []
    before = signal.signal(signal.SIGINT, lambda *_: came.append(True))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before or signal.SIG_DFL)
        if came:
            signal.raise_signal(signal.SIGINT)


class Cards:
    """The programs `programs(session)` returns, loaded on `cards` with
    the queue's thread, `memory` bytes of each card (0: all) as one arena. `queue` is
    for places.hpp; its owner closes that queue before close(). `deadline`: the seconds
    one command may take, those before it on its cores included."""

    def __init__(
        self,
        programs,
        cards=(0,),
        memory=0,
        in_flight=32,
        deadline=20.0,
        log=None,
        **session,
    ):
        self.queue, self.files, self.lanes, self.session = None, [], [], None
        self.told = {}  # a card's last command whose cores' waits waited() told
        self.run = None
        self.like = {}  # a small tensor of each dtype, for described()
        refuse_unmatched()
        if not mock.active():
            refuse_held(cards)
        self.log = Log(cards, log)
        self.first, started = not built(len(cards)), time.monotonic()
        if self.first:
            said(
                "first use: building the card module and the kernels, once for this "
                "install and tt-metal tree (a minute or two); later starts take seconds"
            )
        if self.first and not mock.active():
            said("`python -m komorebi_nn.prebuild` does this before a card is taken")
        self.log.clear()
        try:
            with self.log.metal_lines():
                self._open(programs, cards, memory, in_flight, deadline, session)
        except BaseException:
            self.close()
            self.log.save()
            said(f"the cards did not open; the log: {self.log.path}")
            raise
        # until close(): dropped unclosed, it would free memory the threads write into
        atexit.register(self.close)
        self.log.save()
        if programs is families:  # what every session loads
            built_mark(len(cards)).touch()  # not open(): as Log.save
        if self.first:
            seconds = time.monotonic() - started
            what = "built" if mock.active() else "cards open"
            said(f"{what} ({seconds:.0f} s); the build's report: {self.log.path}")

    def _step(self, number, what):
        """At a first use, says the step of four that begins."""
        if self.first:
            said(f"first use, step {number} of 4: {what}")

    def _open(self, programs, cards, memory, in_flight, deadline, session):
        self._step(1, "the card module")
        ports()
        if not mock.active():
            # ordinary files: a dying process closes its last file first, and once those
            # that ask for power are gone the driver takes it from a running X280
            self.files = [DriverFile(card) for card in cards]
        if len(cards) > 1:  # several cards are not opened again to follow the kernels
            session.setdefault("kernel_bytes", MESH_KERNEL_BYTES)
        self._step(2, "Komorebi's host module, and opening the cards")
        self.session = km.Session(cards=list(cards), log=self.log, **session)
        self.session.open()
        self._load(programs, memory, in_flight, deadline)

    def kernel(self, handler):
        """The handler of that name for the native side: its number | program << 8."""
        for field, program in enumerate(self.programs):
            if handler in program.handlers:
                return program.handlers[handler] | field << 8
        raise km.KomorebiError(f"no program of this load has a handler {handler!r}")

    def kernels(self):
        """KERNELS as the native side names them, the exchange's behind them."""
        return [self.kernel(handler) for handler in [*KERNELS, "send"]]

    def _load(self, programs, memory, in_flight, deadline):
        session, count = self.session, len(self.session.cards)
        from komorebi_nn import own as kernels  # noqa: PLC0415 (it needs the module)

        self._step(3, "the kernel program and the thread that runs the queue")
        self.programs = programs(session)
        self.programs[0].thread(
            cluster=CLUSTER,
            sources=[THREAD],
            regions={"blocks": WORDS["KNQ_REGION_BYTES"]},
            handlers={"serve": WORDS["KNQ_HANDLER_SERVE"]},
            # its image is kept by its own text and its defines, not by what it includes
            defines={"KNQ_HEADER": f"0x{matched.digest(ABI)}"},
        )
        self._step(4, "compiling the kernels and loading them")
        bank, banks = self._room(memory)
        shape = (bank // ARENA_PAGE * banks, ARENA_PAGE // 4)
        self.arena = session.empty(shape, "uint32", copy=True)  # one on every card
        for i in range(count):  # the bytes a core moves at once, to or from the host
            session.island(i).transfer_chunk = TRANSFER_CHUNK
        self.kept = kernels.Kept()  # the programs of a user's kernels
        with warnings.catch_warnings(record=True) as warned:  # of these kernels
            warnings.simplefilter("always")
            self.run = session.load(  # buffers: an added class has the arena's
                self._placed(),
                depth=WORDS["KNQ_WINDOW"],
                deadline=deadline,
                wait=deadline + 5.0,
                recover=False,
                buffers=0,
                reserve=kernels.RESERVE,
            )
        for warning in warned:
            self.log(f"warning: {warning.message}")
        if mock.active():  # built, and nothing to run it on
            return
        for program in self.programs:
            if "clear" in program.handlers:  # words its commands leave zero
                self.run.wait(self.run.submit(program.handler("clear")))
        native, channels = ports(), [self._channel(i) for i in range(count)]
        own = WORDS["KNQ_CHANNEL_AT"]
        for i in range(count):  # behind it the queue's words and staging
            session.island(i).keep_channel(own)
        status = channels[0][own : own + WORDS["KNQ_STATUS_BYTES"]]
        status[:] = 0
        places = []
        for i, channel in enumerate(channels):
            records = WORDS["KNQ_RECORDS_AT"]
            channel[records : records + WORDS["KNQ_RECORDS_BYTES"]] = 0
            port = self.run.island(i).backend.port.work_info(CLUSTER)
            at = port["lim_bytes"] - WORDS["KNQ_LIST_BYTES"]
            x, y, base = port["virtual_x"], port["virtual_y"], port["lim_base"]
            bus = session.island(i).device.driver_device()[1]
            lane = native.Lane(bus, x, y, base + at, status.ctypes.data)
            self.lanes.append(lane)
            gone = LAYOUT["KMX_LIM_STOP"] + 4  # beside the word of the run's own stop
            self.files[i].write_at_close((x, y), base + gone, WORDS["KNQ_GONE"])
            page, base, tile = lane.host()
            base += records
            self.run.island(i).submit(
                "serve",
                cluster=CLUSTER,
                args=[
                    at,
                    page & 0xFFFFFFFF,
                    page >> 32,
                    tile,
                    i | in_flight << 8,
                    FIRST,
                    WORDS["KNQ_ENTRY_LINES"],  # the first line
                    base & 0xFFFFFFFF,
                    base >> 32,
                    gone - LAYOUT["KMX_LIM_ARGS"],
                ],
            )
            places.append(self._place(i, channel, bank))
        self.run.send()
        self._serving(status, count)
        self.queue = (places, banks, 2 * deadline + 10.0, deadline)

    def _placed(self):
        """What is loaded: the program as one that others may take the place of on the
        cores of every card (own.py)."""
        if len(self.programs) != 1:
            return self.programs
        from komorebi_nn import own as kernels  # noqa: PLC0415

        own = self.programs[0]
        own.ahead(kernels.example(self, own))
        return {own: (0, self.session.graph.ranks)}

    def workers(self, i):
        """The cores of card `i` that operations run on: with several cards the last
        serves the exchanges (CardMemory::workers)."""
        return self.session.graph.count(i) - (len(self.session.cards) > 1)

    def described(self, shape, dtype):
        """A tensor of the queue's memory as a class is made for: its address comes
        with every command."""
        if dtype not in self.like:
            self.like[dtype] = self.session.empty((32, 32), dtype, layout="tile")
        tensor = copy.copy(self.like[dtype])
        tensor.shape = formats.padded_shape(shape, "tile")
        tensor.pages = math.prod(tensor.shape) // 1024
        # past its edge the last tiles hold what the operation that made it left there
        unwritten(tensor, formats.logical_shape(shape, "tile"))
        return tensor

    def _room(self, most):
        """The bytes of every bank the arena takes (of `most` in all), and the banks."""
        if mock.active():  # a build off the card: any will do
            return ARENA_PAGE, 1
        sessions = [self.session.island(i) for i in range(len(self.session.cards))]
        rooms = [one.device.dram_room(ARENA_PAGE, ARENA_PAGE) for one in sessions]
        free = min(largest for _, _, largest, _ in rooms) - LOAD_ROOM
        banks = rooms[0][1]
        return (
            min(free, (most or free * banks) // banks) // ARENA_PAGE * ARENA_PAGE,
            banks,
        )

    def _channel(self, i):
        channel = self.session.island(i).channel
        if channel is None or channel.size < STAGING_LEAST:
            raise km.KomorebiError(
                f"card {self.session.cards[i]}: no host channel: the queue needs one "
                f"of {STAGING_LEAST >> 20} MiB or more (the driver maps 1 GiB a card "
                "at the open)"
            )
        return channel

    def _place(self, i, channel, bank):
        """Island i's numbers, in the order of places.hpp's Place."""
        transfer = self.run.island(i).backend.transfer
        nocs = self.session.island(i).nocs()
        graph = self.session.graph
        return [
            *self.lanes[i].port(),
            graph.first(i),
            graph.count(i),
            self.arena.addresses[i],
            bank,
            channel.ctypes.data,
            channel.size,
            transfer.address,
            transfer.chunk,
            nocs.grid[0],
            sum(1 << first for first, _ in nocs.panels),
            arena_bytes(len(self.session.cards)),
        ]

    def _serving(self, status, count):
        """Waits until every card's thread says it serves its list."""
        states = [status[512 + 16 * i :][:4].view("uint32") for i in range(count)]
        until = time.monotonic() + 10.0
        while any(state[0] != WORDS["KNQ_STATE_SERVING"] for state in states):
            if time.monotonic() > until:
                raise km.KomorebiError("a card's queue did not start within 10 s")
            time.sleep(0.0001)

    def _class_of(self, field):
        """The build of the user's class that is program `field` of the run, or None."""
        for planned in list(self.kept.programs.values()):
            if planned.commands and planned.commands[0][0][0] == field:
                return getattr(planned.made[0].program, "built", None)
        return None

    def waited(self, i, field):
        """Where the cores of card `i` waited in the command it gave up last, one of
        program `field`: for the error of its call."""
        run = self.run.island(i)
        seen = stuck.late(run)
        if seen is None or self.told.get(i) == seen[0]:  # not looked at: no give-up
            stuck.ending(run)
            return ""
        self.told[i] = seen[0]
        return stuck.told(seen[1], self._class_of(field))

    def ended(self, i, field):
        """Why card `i`'s run has ended by itself, in a command of program `field` or
        in the change to or from it; "": it runs. The cards are stopped then: only so
        the cores' words can be read, and nothing runs on them any more."""
        run = self.run.island(i)
        if not stuck.failed(run):
            return ""
        seen, more = stuck.late(run), ""
        try:
            with uninterrupted():
                self.run.abort()
        except km.KomorebiError as error:  # the card may need a reset: it says so
            more = f"; {error}"
        why = stuck.after_stop(run, seen, self._class_of(field)) + more
        self.log(f"card {self.session.cards[i]}'s run ended: {why}")
        self.log.save()
        return why

    def close(self):
        """Stops the run and closes the cards: the queue made from this is closed. An
        interrupt waits until the cards are stopped."""
        atexit.unregister(self.close)
        with uninterrupted():
            # the threads write into this process's memory while they run: a queue that
            # stood or was interrupted left them running, so they are stopped first
            if self.run is not None and not self.run.stopped:
                self.run.abort()
            for lane in self.lanes:  # mapped memory goes back before the card does
                lane.close()
            self.lanes = []
            for file in self.files:
                file.write_at_close(None, 0, 0)
            if self.session is not None:
                try:
                    self.session.close()
                except BaseException:
                    said(f"the cards did not close cleanly; the log: {self.log.path}")
                    raise
                finally:
                    self.log.save()
            for file in self.files:  # after the session: closing one sets clocks anew
                file.close()
            self.files = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
