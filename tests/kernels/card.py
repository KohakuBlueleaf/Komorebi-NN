"""What the kernel tests share: tensors in an image of a card's DRAM, the planners
through ctypes, and a call's commands run on the host or on a card. A card job
(on_card.py) only sends an image, runs commands and fetches it: the rest needs no card.
"""

import ctypes
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src/komorebi_nn/kernels"
FOLDER = Path(os.environ.get("NN_TEST_FOLDER", HERE / "build"))
PAGE = 1024
BASE = int(os.environ.get("NN_TEST_BASE", "0"), 0)  # the arena's, where given
CORES, BANKS = 120, 8  # a Blackhole card's
# nn::plan::Kernel's move_blocks and move_uneven, move_pages
BLOCKS, PAGES = (1, 27), 26
DTYPES = {"bf16": 0, "fp32": 1, "i32": 2, "u8": 3}
WORDS = {"bf16": np.uint16, "fp32": np.float32, "i32": np.int32, "u8": np.uint8}


def start_job(log, *words):
    """on_card.py with `words`, started by $NN_ON_CARD: a queue's command, or none."""
    start = shlex.split(os.environ.get("NN_ON_CARD", ""))
    job = [*start, sys.executable, str(HERE / "on_card.py"), *map(str, words)]
    with open(log, "w") as out:
        ended = subprocess.run(job, check=False, stdout=out, stderr=out)
    if ended.returncode:
        tail = log.read_text()[-3000:]
        raise SystemExit(f"the card job ended {ended.returncode}:\n{tail}")


def card_base():
    """The arena's bank address on a card: $NN_TEST_BASE, else what a session gives,
    asked once and kept in the tests' folder."""
    kept = FOLDER / "base.txt"
    if not BASE and not kept.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        start_job(FOLDER / "base.log", "--base", kept)
    return BASE or int(kept.read_text(), 0)


def built(name, *units):
    """The library of these units of this folder, loaded. Its file's name tells what
    its sources hold: trees that share FOLDER do not take one another's."""
    told = hashlib.sha256()
    for source in sorted([*HERE.glob("*.[ch]*"), *KERNELS.rglob("*.[ch]*")]):
        told.update(f"{source.name} {source.stat().st_size} ".encode())
        told.update(source.read_bytes())
    FOLDER.mkdir(parents=True, exist_ok=True)
    out = FOLDER / f"{name}.{told.hexdigest()[:16]}.so"
    if not out.exists():
        command = ["g++", "-std=c++20", "-O2", "-shared", "-fPIC", "-fpermissive", "-w"]
        fresh = out.with_suffix(f".{os.getpid()}")
        made = [str(HERE / unit) for unit in units]
        subprocess.run([*command, *made, "-o", str(fresh)], check=True)
        fresh.replace(out)
    return ctypes.CDLL(str(out))


def library():
    """The planners' library."""
    lib = built("nn_plan", "api.cpp", "movers.cpp")
    lib.nn_message.restype = ctypes.c_char_p
    lib.nn_pages.restype = ctypes.c_int64
    lib.nn_run_blocks.restype = lib.nn_run_pages.restype = ctypes.c_char_p
    return lib


def to_bf16(values):
    """float32 to bfloat16 bits, to nearest even."""
    values = np.ascontiguousarray(values, np.float32)
    bits = values.view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return np.where(np.isnan(values), 0x7FC0, rounded).astype(np.uint16)


def from_bf16(bits):
    return (np.ascontiguousarray(bits, np.uint32) << 16).view(np.float32)


class Tensor:
    """A storage: its shape in one layout at a bank address of a memory."""

    def __init__(self, memory, dtype, shape, tiles):
        self.memory, self.dtype, self.shape = memory, dtype, tuple(shape)
        self.tiles, self.address = tiles, 0
        pages = memory.lib.nn_pages(memory.words(self.words()))
        self.address = memory.take(pages, PAGE * WORDS[dtype]().itemsize)

    def store(self, values):
        values = np.ascontiguousarray(values, WORDS[self.dtype])
        self.memory.elements(self.words(), values, 1)
        return self

    def load(self):
        values = np.empty(self.shape, WORDS[self.dtype])
        self.memory.elements(self.words(), values, 0)
        return values

    def words(self, sizes=None, strides=None, offset=0):
        """The tensor, or a view of it, as the planners' words."""
        if sizes is None:
            sizes = self.shape
            strides = [int(np.prod(sizes[i + 1 :])) for i in range(len(sizes))]
        store = [self.address, DTYPES[self.dtype], int(self.tiles)]
        store += [len(self.shape), *self.shape]
        return [*store, len(sizes), *sizes, *strides, offset]


class Memory:
    """`megabytes` of a card's DRAM from bank address `base` on, as the pages of 4096
    bytes of one tensor hold it, and the planners for it."""

    def __init__(self, megabytes, base=0, cores=CORES, banks=BANKS, lib=None):
        self.lib, self.base = lib or library(), base
        self.cores, self.banks = cores, banks
        self.image = np.zeros((megabytes * 256 // banks * banks, PAGE), np.uint32)
        self.next = 0  # bytes of each bank given
        self.areas = {}  # by a command's block: the storages its call may touch
        self.rooms = {}  # by a command's block: Command::room
        self.asked = np.zeros(7, np.uint64)  # of the NoC, movers.cpp's Counts

    @staticmethod
    def words(values):
        return (ctypes.c_int64 * len(values))(*values)

    def use(self):
        at = ctypes.c_void_p(self.image.ctypes.data)
        self.lib.nn_memory(at, ctypes.c_uint32(self.base), self.banks)

    def take(self, pages, page_bytes):
        at = -(-self.next // page_bytes) * page_bytes  # no page crosses 4096 bytes
        self.next = at + -(-pages // self.banks) * page_bytes
        if self.next * self.banks > self.image.nbytes:
            raise MemoryError("the test's memory is full")
        return self.base + at

    def elements(self, words, values, put):
        self.use()
        at = ctypes.c_void_p(values.ctypes.data)
        self.lib.nn_elements(self.words(words), at, put)

    def plan(self, name, words, *more):
        """The commands of a call: [(kernel, cores, block)]; its scratch is kept."""
        self.use()
        start = -(-self.next // 4096) * 4096
        scratch = ctypes.c_uint32(self.base + start)
        count = getattr(self.lib, name)(self.words(words), *more, self.cores, scratch)
        if count < 0:
            raise ValueError(self.lib.nn_message().decode())
        out, block = (ctypes.c_uint32 * 3)(), (ctypes.c_uint8 * 1024)()
        areas = (ctypes.c_int64 * 5000)()
        areas = areas[: 5 * self.lib.nn_areas(areas)]
        commands = []
        for i in range(count):
            size = self.lib.nn_command(i, out, block)
            commands.append((out[0], out[1], bytes(block[:size])))
            self.areas[commands[-1][2]] = areas
            self.rooms[commands[-1][2]] = self.lib.nn_room(i)
            if out[2] != self.base + start:  # it took scratch
                self.next = out[2] - self.base
        if self.next * self.banks > self.image.nbytes:
            raise MemoryError("the test's memory is full")
        return commands

    def run_on_host(self, commands):
        self.use()
        for kernel, cores, block in commands:
            if kernel == PAGES:
                self.run_pages([(kernel, cores, block)])
                continue
            if kernel in BLOCKS:
                self.run_blocks(cores, block)
                continue
            areas = self.areas[block]
            self.lib.nn_may_touch(self.words(areas), len(areas) // 5)
            failed = self.lib.nn_host_run(kernel, cores, block, len(block))
            if failed < 0:
                raise RuntimeError("an access of no storage of the call")
            if failed:
                raise RuntimeError(f"core {failed - 1} did not end")

    def run_blocks(self, cores, block):
        """A move by blocks by the movers' own code: its accesses checked, counted."""
        self.run_movers(
            "nn_run_blocks", self.areas.get(block, []), cores, block, len(block)
        )

    def run_pages(self, commands):
        """Moves of whole pages in a row that read nothing of one another."""
        areas = [n for *_, block in commands for n in self.areas[block]]
        about = [(cores, self.rooms[b], len(b)) for _, cores, b in commands]
        about = (ctypes.c_uint32 * (3 * len(about)))(*sum(about, ()))
        blocks = b"".join(block.ljust(1024, b"\0") for *_, block in commands)
        self.run_movers("nn_run_pages", areas, len(commands), about, blocks)

    def run_movers(self, name, areas, *what):
        at, base = ctypes.c_void_p(self.image.ctypes.data), ctypes.c_uint32(self.base)
        asked = (ctypes.c_uint64 * 7)()
        more = self.words(areas), len(areas) // 5, *what, asked
        fault = getattr(self.lib, name)(at, base, self.banks, *more)
        if fault:
            raise RuntimeError(fault.decode())
        most = max(self.asked[6], asked[6])  # reads with one tag at once
        self.asked += np.array(asked)
        self.asked[6] = most

    def run_on_card(self, calls, name, repeat=1):
        """Runs the calls (lists of commands) in one card job and takes back the memory.
        Returns the best microseconds of each command of each call, or the error of a
        call."""
        folder = FOLDER / name
        folder.mkdir(parents=True, exist_ok=True)
        used = -(-self.next // 4096) * self.banks
        np.save(folder / "before.npy", self.image[: max(used, self.banks)])
        flat = [command for call in calls for command in call]
        blocks = np.zeros((len(flat), 1024), np.uint8)
        for row, (_, _, block) in zip(blocks, flat, strict=True):
            row[: len(block)] = np.frombuffer(block, np.uint8)
        call = np.repeat(np.arange(len(calls)), [len(c) for c in calls])
        sizes = [[k, n, len(b), self.rooms[b]] for k, n, b in flat]
        np.savez(folder / "commands.npz", call=call, sizes=sizes, blocks=blocks)
        start_job(folder / "log.txt", folder, hex(self.base), repeat)
        after = np.load(folder / "after.npy", mmap_mode="r")
        self.image[: len(after)] = after
        said = json.loads((folder / "said.json").read_text())
        print(said["times"])
        times = [[] for _ in calls]
        for i, us in zip(call, said["us"], strict=True):
            times[i].append(us)
        return times, {int(i): error for i, error in said["failed"].items()}
