"""The cards under the queue: one Komorebi session, one load of every program with the
queue's thread, each card's memory as one tensor, and the threads' lists started."""

from pathlib import Path

from komorebi_nn.driver import DriverFile, take_back

import komorebi as km
from komorebi.device import mock
from komorebi.program import thread

HERE = Path(__file__).resolve().parent
CLUSTER = 1  # the X280 cluster whose thread runs the list
LIST_BYTES = 2048 * 64  # KNQ_LIST_BYTES
REGION_BYTES = 32 * 256 * 4  # KNQ_REGION_BYTES
ARENA_PAGE = 64 << 10
# left in every bank for what a load puts there (its parts, tables and regions)
LOAD_ROOM = 128 << 20
STAGING_LEAST = 64 << 20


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


class Cards:
    """`programs` (km.Program in the runtime's form) and the exchange loaded on `cards`,
    a queue over them made by `native` (its open_cards). `deadline`: the seconds one
    command may take, those before it on its cores included. A context manager."""

    def __init__(
        self,
        native,
        programs,
        cards=(0,),
        arena_bytes=None,
        in_flight=8,
        deadline=20.0,
        log=None,
        **session,
    ):
        self.programs = [*programs, exchange(programs[0].compute)]
        if len(cards) > 1:  # only the exchange reads other cards: smaller without
            for program in programs:
                program.defines["KM_ISLAND_NEAR"] = 1
        self.programs[0].thread(
            cluster=CLUSTER,
            sources=[HERE / "native" / "queue" / "thread" / "queue.c"],
            regions={"blocks": REGION_BYTES},
            handlers={"serve": 1},
        )
        self.queue, self.files = None, []
        if not mock.active():
            for card in cards:
                take_back(card)
            # a dying process closes its files in this order: the threads' stop words go
            # before the session's own files, which unmap the host's memory
            self.files = [DriverFile(card) for card in cards]
        self.session = km.Session(cards=list(cards), log=log, **session)
        self.session.open()
        try:
            self._load(native, arena_bytes, in_flight, deadline)
        except BaseException:
            self.close()
            raise

    def field(self, program):
        """The program field of a command of the program at `program` in the list."""
        return self.programs.index(program)

    def _load(self, native, arena_bytes, in_flight, deadline):
        session, count = self.session, len(self.session.cards)
        bank, banks = self._room(arena_bytes)
        shape = (bank // ARENA_PAGE * banks, ARENA_PAGE // 4)
        self.arena = session.empty(shape, "uint32", copy=True)  # one on every card
        self.run = session.load(self.programs, deadline=deadline, wait=deadline + 5.0)
        if mock.active():  # built, and nothing to run it on
            return
        places = [self._place(native, i, bank) for i in range(count)]
        opened = native.open_cards(places, banks, in_flight, 2 * deadline + 10.0)
        for i, words in enumerate(opened.serve):
            self.run.island(i).submit("serve", cluster=CLUSTER, args=words)
        self.run.send()
        if not native.serving(places[0], count, 10.0):
            raise km.KomorebiError("a card's queue did not start within 10 s")
        self.queue = opened.queue
        self._end_with_the_process(native, places)

    def _end_with_the_process(self, native, places):
        """Has the driver end the threads and the link routers when the process ends."""
        words = thread.layout()
        for file, place in zip(self.files, places, strict=True):
            stop = place.arguments + words["KMX_LIM_STOP"]
            file.write_at_close((place.x, place.y), stop, words["KMX_STOP_WORD"])
        for card, place in zip(self.session.cards, places, strict=True):
            for end in native.router_ends(place.bus):  # a file holds one such word
                self.files.append(DriverFile(card))
                self.files[-1].write_at_close((end.x, end.y), end.address, end.word)

    def _room(self, most):
        """The bytes of every bank the arena takes (at most `most`), and the banks."""
        if mock.active():  # a build off the card: any will do
            return ARENA_PAGE, 1
        sessions = [self.session.island(i) for i in range(len(self.session.cards))]
        rooms = [one.device.dram_room(ARENA_PAGE, ARENA_PAGE) for one in sessions]
        free = min(largest for _, _, largest, _ in rooms) - LOAD_ROOM
        return min(free, most or free) // ARENA_PAGE * ARENA_PAGE, rooms[0][1]

    def _place(self, native, i, bank):
        """native.CardPlace of island i."""
        island, run = self.session.island(i), self.run.island(i)
        if island.channel is None or island.channel.size < STAGING_LEAST:
            raise km.KomorebiError(
                f"card {self.session.cards[i]}: no host channel: the queue needs one "
                f"of {STAGING_LEAST >> 20} MiB or more (a 1 GiB hugepage a card)"
            )
        port = run.backend.port.work_info(CLUSTER)
        transfer = run.backend.transfer
        return native.CardPlace(
            bus=island.device.driver_device()[1],
            x=port["virtual_x"],
            y=port["virtual_y"],
            arguments=port["lim_base"],
            list=port["lim_base"] + port["lim_bytes"] - LIST_BYTES,
            channel=island.channel.ctypes.data,
            channel_bytes=island.channel.size,
            first_core=self.session.graph.first(i),
            cores=self.session.graph.count(i),
            arena=self.arena.addresses[i],
            arena_bytes=bank,
            buffer=transfer.address,
            chunk=transfer.chunk,
        )

    def close(self):
        """Every call done, the lists ended, the run stopped, the cards closed."""
        if self.queue is not None:
            self.queue.close()
            self.queue = None
        for file in self.files:
            file.write_at_close(None, 0, 0)
            file.close()
        self.files = []
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
