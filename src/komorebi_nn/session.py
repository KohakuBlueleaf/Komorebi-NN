"""The cards under the queue: one Komorebi session, one load of every program with the
queue's thread, each card's memory as one tensor, and the threads' lists started."""

import functools
import hashlib
import importlib.util
import os
import re
import time
from pathlib import Path

import komorebi as km
from komorebi import abi
from komorebi.builder import flags
from komorebi.device import mock
from komorebi.device import native as metal
from komorebi.program import thread

from komorebi_nn.driver import DriverFile, take_back
from komorebi_nn.kernels.arena import apart
from komorebi_nn.kernels.contract.contract import Contract
from komorebi_nn.kernels.local import Local

HERE = Path(__file__).resolve().parent
CLUSTER = 1  # the X280 cluster whose thread runs the list
THREAD = HERE / "native" / "queue" / "thread" / "queue.c"
FIRST = 1  # the first call and the first line
LAYOUT = thread.layout()
# (class, handler) of each nn::plan::Kernel (kernels/plan/plan.hpp), in its order: a new
# family is its kernels here and in that list
KERNELS = [
    (Local, "copy"),
    (Local, "pages"),
    (Local, "map"),
    (Local, "reduce"),
    (Contract, "product"),
]
MESH_KERNEL_BYTES = 100 << 10  # of a core's L1, for the kernels of KERNELS
# programs whose parts a core holds; another is fetched from DRAM at its call
SLOTS = {"reader": 3, "writer": 3, "compute": 2}
ARENA_PAGE = 64 << 10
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


WORDS = _words(HERE / "native" / "queue" / "abi.h")


def exchange(compute):
    """The program that reads other cards' memory (kernels/exchange), built with the
    `compute` options of the load: the programs of one load share one set."""
    return km.Program(
        "exchange",
        kernels=HERE / "kernels" / "exchange",
        buffers=[km.Buffer(2, "uint32", 4096, 16)],
        compute=compute,
        handlers={"fetch": 1},
    )


def families(opened):
    """The programs behind the device's calls, for the Komorebi session `opened`."""
    made = []
    for family in dict.fromkeys(family for family, _ in KERNELS):
        made.append(family(session=opened, form="runtime", beside=apart(made)))
    for program in made:  # one set for the load: the last class has them all
        program.compute = made[-1].compute
    return made


@functools.cache
def ports():
    """The module _cards (native/cards), built at the first use on a tt-metal tree."""
    source = HERE / "native" / "cards" / "cards.cpp"
    used = [source, HERE / "native" / "queue" / "abi.h"]
    digest = hashlib.sha256(b"".join(file.read_bytes() for file in used)).hexdigest()
    folder = metal.cache_directory() / f"komorebi-nn-{digest[:16]}"
    out = folder / "_cards.abi3.so"
    if not out.exists():
        made = folder / f"{os.getpid()}" / out.name
        includes = [HERE / "native"]
        flags.build_cxx("pymodule", metal.metal_tree(), made, source, includes)
        made.replace(out)
    spec = importlib.util.spec_from_file_location("_cards", out)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Cards:
    """The programs `programs(session)` returns and the exchange, loaded on `cards` with
    the queue's thread, `memory` bytes of each card (0: all) as one arena. `queue` is
    for places.hpp; its owner closes that queue before close(). `deadline`: the seconds
    one command may take, those before it on its cores included."""

    def __init__(
        self,
        programs,
        cards=(0,),
        memory=0,
        in_flight=8,
        deadline=20.0,
        log=None,
        **session,
    ):
        self.queue, self.files, self.lanes = None, [], []
        if not mock.active():
            words = ports().hart_words()
            for card in cards:
                take_back(card, words)
            # ordinary files: a dying process closes its last file first, and once those
            # that ask for power are gone the driver takes it from a running X280
            self.files = [DriverFile(card) for card in cards]
        if len(cards) > 1:  # several cards are not opened again to follow the kernels
            session.setdefault("kernel_bytes", MESH_KERNEL_BYTES)
        self.session = km.Session(cards=list(cards), log=log, **session)
        self.session.open()
        try:
            self._load(programs(self.session), memory, in_flight, deadline)
        except BaseException:
            self.close()
            raise

    def field(self, name):
        """The program field of a command of the program called `name`."""
        return [program.name for program in self.programs].index(name)

    def kernel(self, name, handler):
        """A handler of a program as the native side names it: number | field << 8."""
        field = self.field(name)
        return self.programs[field].handlers[handler] | field << 8

    def kernels(self):
        """KERNELS as the native side names them."""
        return [
            self.kernel(family.__name__.lower(), handler) for family, handler in KERNELS
        ]

    def _load(self, programs, memory, in_flight, deadline):
        session, count = self.session, len(self.session.cards)
        if count > 1:  # only the exchange reads other cards: smaller without
            for program in programs:
                program.defines["KM_ISLAND_NEAR"] = 1
        self.programs = [*programs, exchange(programs[0].compute)]
        most = len(self.programs)
        self.programs[0].slots(count={k: min(most, n) for k, n in SLOTS.items()})
        self.programs[0].thread(
            cluster=CLUSTER,
            sources=[THREAD],
            regions={"blocks": WORDS["KNQ_REGION_BYTES"]},
            handlers={"serve": WORDS["KNQ_HANDLER_SERVE"]},
        )
        bank, banks = self._room(memory)
        shape = (bank // ARENA_PAGE * banks, ARENA_PAGE // 4)
        self.arena = session.empty(shape, "uint32", copy=True)  # one on every card
        self.run = session.load(self.programs, deadline=deadline, wait=deadline + 5.0)
        if mock.active():  # built, and nothing to run it on
            return
        for program in programs:
            if "clear" in program.handlers:  # words its commands leave zero
                self.run.wait(self.run.submit(program.handler("clear")))
        native, channels = ports(), [self._channel(i) for i in range(count)]
        status = channels[0][: WORDS["KNQ_STATUS_BYTES"]]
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
            stop = base + LAYOUT["KMX_LIM_STOP"]
            self.files[i].write_at_close((x, y), stop, LAYOUT["KMX_STOP_WORD"])
            for end in native.router_ends(bus):  # a file holds one such word
                self.files.append(DriverFile(session.cards[i], held=True))
                self.files[-1].write_at_close(end[:2], *end[2:])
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
                    FIRST,
                    base & 0xFFFFFFFF,
                    base >> 32,
                ],
            )
            places.append(self._place(i, channel, bank))
        self.run.send()
        self._serving(status, count)
        self.queue = (places, banks, 2 * deadline + 10.0)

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
                f"of {STAGING_LEAST >> 20} MiB or more (a 1 GiB hugepage a card)"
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
        ]

    def _serving(self, status, count):
        """Waits until every card's thread says it serves its list."""
        states = [status[512 + 16 * i :][:4].view("uint32") for i in range(count)]
        until = time.monotonic() + 10.0
        while any(state[0] != WORDS["KNQ_STATE_SERVING"] for state in states):
            if time.monotonic() > until:
                raise km.KomorebiError("a card's queue did not start within 10 s")
            time.sleep(0.0001)

    def close(self):
        """Stops the run and closes the cards: the queue made from this is closed."""
        for lane in self.lanes:  # mapped memory goes back before the card does
            lane.close()
        self.lanes = []
        for file in self.files:
            file.write_at_close(None, 0, 0)
        self.session.close()
        for file in self.files:  # after the session: closing one sets the clocks anew
            file.close()
        self.files = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
