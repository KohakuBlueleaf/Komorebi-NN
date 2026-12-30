"""Builds what the queue's tests run: the native module, and the simulated card (the
card's own thread code, compiled for the host)."""

import importlib.util
import itertools
import shutil
import subprocess
from pathlib import Path

import komorebi
from komorebi.builder import flags
from komorebi.device import native

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[1] / "src" / "komorebi_nn"
NATIVE = Path(komorebi.__file__).parents[1] / "komorebi_native"
COPIES = itertools.count()  # of a simulated card's library


def _newest():
    """When the last of the sources changed."""
    kinds = ("*.c", "*.h", "*.cpp", "*.hpp")
    places = (HERE, HERE.parent / "kernels", SOURCES)
    found = [f for at in places for kind in kinds for f in at.rglob(kind)]
    return max(file.stat().st_mtime for file in found)


def _old(out):
    return not out.exists() or out.stat().st_mtime < _newest()


def module(folder):
    """The native module (probe.cpp) built into `folder`."""
    out = Path(folder) / "probe.abi3.so"
    if _old(out):
        includes = [SOURCES / "native", SOURCES, HERE, NATIVE / "include"]
        source = HERE / "probe.cpp"
        flags.build_cxx("pymodule", native.metal_tree(), out, source, includes)
    spec = importlib.util.spec_from_file_location("probe", out)
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


def simulated_card(folder):
    """The library of a simulated card: thread/queue.c as it is, on sim/."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "card.so"
    if _old(out):
        places = [HERE / "sim", NATIVE / "x280" / "kmx", NATIVE / "include"]
        given = ["-O2", "-fPIC", "-Wall", "-Wextra", "-Werror"]
        given += [f"-I{place}" for place in places]
        thread = SOURCES / "native" / "queue" / "thread" / "queue.c"
        built = folder / "thread.o"
        c = ["clang-20", "-std=gnu11", *given, "-c", thread, "-o", built]
        gxx = ["g++", "-std=c++20", "-O2", "-fPIC", "-fpermissive", "-w", "-c"]
        cxx = ["clang++-20", "-std=c++20", *given, "-shared", HERE / "sim" / "card.cpp"]
        subprocess.run(c, check=True)
        moves = [folder / "api.o", folder / "movers.o"]
        for made in moves:
            unit = HERE.parent / "kernels" / f"{made.stem}.cpp"
            subprocess.run([*gxx, unit, "-o", made], check=True)
        subprocess.run([*cxx, built, *moves, "-o", out], check=True)
    return out


def simulated(probe, library, folder, cards, seed, first=1, bank=1 << 17, limit=10.0):
    """probe.Calls over `cards` simulated cards of `bank` bytes in each of 8 banks, each
    a copy of `library` (which holds its state) with a name of its own: a run that ended
    may still have threads in its copies. Calls and lines are numbered from `first`.
    """
    copies = []
    for card in range(cards):
        copy = Path(folder) / f"card{next(COPIES)}.so"
        shutil.copy(library, copy)
        copies.append(str(copy))
    in_flight, channel = 32, 64 << 20
    return probe.simulated(
        copies, bank, channel, in_flight, seed, first, first % (1 << 32), limit
    )
