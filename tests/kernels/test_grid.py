"""Attentions of the real planner, run by the product's own movers and compute on a grid
of cores over a stand-in for tt-metal: a thread for each of a core's five CPUs, reads
and writes that land late, up to twenty calls in a row, the shapes models use first.
Every CPU must end, and every number be what float64 makes of the inputs."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_threads import SHORT, VECTOR

from komorebi_nn.kernels.kernels import Kernels

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src" / "komorebi_nn" / "kernels"
CPUS = {
    "TRISC_UNPACK": "TRISC=0",
    "TRISC_MATH": "TRISC=1",
    "TRISC_PACK": "TRISC=2",
    "BRISC": "BRISC",
    "NCRISC": "NCRISC",
}
HEADERS = (
    "cb_api",
    "compute_kernel_api",
    "matmul",
    "pack",
    "reconfig_data_format",
    "tile_move_copy",
    "experimental/matmul_custom",
    "experimental/reg_api",
)


MOVERS, COMPUTE = (3, 4), (0, 1, 2)


def build(folder, changed=None, made=None):
    """The program, its libraries and a folder for their copies. `changed`: (attention/
    file, text, other text), for which the libraries that have it are built, the rest
    being those of `made`."""
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    kernels = folder / "kernels"
    shutil.copytree(KERNELS, kernels)
    shutil.copy(HERE / "grid_vector.h", kernels / "attention" / "vector.hpp")
    (kernels / "contract" / "vector.hpp").write_text(VECTOR)
    (kernels / "map" / "short.hpp").write_text(SHORT)
    wanted = range(5)
    if changed:
        path = kernels / "attention" / changed[0]
        text = path.read_text()
        assert text.count(changed[1]) == 1
        path.write_text(text.replace(*changed[1:]))
        wanted = COMPUTE if changed[0] == "attend.hpp" else MOVERS
    for name in HEADERS:
        header = folder / "api" / "compute" / f"{name}.h"
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text('#include "grid_metal.h"\n')
    flags = [compiler, "-std=c++20", "-O2", "-w", "-fpermissive", "-pthread"]
    flags += [f"-I{folder}", f"-I{kernels}", f"-I{HERE}", f"-I{KERNELS.parent}"]
    paths = list(made or [folder / "grid", *range(5)])
    jobs = [] if made else [[*flags, HERE / "grid.cpp", "-ldl", "-o", paths[0]]]
    for cpu, (name, compiled) in enumerate(CPUS.items()):
        if cpu not in wanted:
            continue
        paths[1 + cpu] = folder / f"cpu{cpu}.so"
        here = [f"-DCPU={cpu}", f"-D{name}", f"-DCOMPILE_FOR_{compiled}"]
        # hidden, or g++ makes one variable of all CPUs' of a name
        here += ["-shared", "-fPIC", "-Wl,-Bsymbolic", "-fvisibility=hidden"]
        here += ["-fvisibility-inlines-hidden", HERE / "grid_cpu.cpp"]
        jobs.append([*flags, *here, "-o", paths[1 + cpu]])
    running = [subprocess.Popen(job, stderr=subprocess.PIPE, text=True) for job in jobs]
    said = [each.communicate()[1] for each in running]
    assert not any(each.returncode for each in running), "".join(said)[:4000]
    (folder / "copies").mkdir()
    return [*paths[:6], folder / "copies"]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    return build(tmp_path_factory.mktemp("grid"))


def ran(made, trials, first=0):
    command = [*made, str(trials), str(first)]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode == 77:
        pytest.skip(done.stdout)
    return done.returncode, "\n".join(done.stdout.splitlines()[-24:])


def test_the_rings_hold_what_is_waited_for():
    header = (KERNELS / "attention" / "attention.h").read_text()
    pages = int(re.search(r"kReady = (\d+);", header)[1])
    for ring in ("ready_a", "ready_b", "stepped"):
        assert Kernels.__annotations__[ring].shape[0] == pages


@pytest.mark.parametrize(
    "first, trials", [(0, 5), (5, 5), (10, 10), (20, 10), (30, 10)]
)
def test_every_cpu_ends_and_every_number_is_right(made, first, trials):
    code, said = ran(made, trials, first)
    assert code == 0, said


@pytest.mark.parametrize(
    "file, text, other",
    [
        # a block of keys is handed on before the core after has room for it
        ("flow_movers.hpp", "words_.told(kFlowRoom) < passed_ + 1", "false"),
        # a core's rank on its card is taken for one among the cores of all cards
        (
            "flow_movers.hpp",
            "core_.core_noc(rank, address)",
            "core_.core_noc(core_.core_of(rank), address)",
        ),
        # its place is filled again while compute still reads it
        ("flow_movers.hpp", "used - before_ - at_.tokens()", "0"),
        # the core after is told of a block that has not left: it may hear of it first
        (
            "flow_movers.hpp",
            "told_ = words_.tell_data(run.after, kFlowCame);",
            "told_ = (words_.tell_room(run.after, kFlowCame), true);",
        ),
        # tokens asked for as one item: they may lie over the end of their ring
        (
            "attend.hpp",
            "has_tokens<true>(compute_, buffer, count)",
            "has_tokens(compute_, buffer, count)",
        ),
        # compute adds states that have not come
        (
            "flow_movers.hpp",
            "words_.told(kFlowStates + round_) < seen_[round_] + 1",
            "false",
        ),
        # the words of a command are left to the one that has them next
        ("flow_movers.hpp", "l1_words(at)[i] = 0;", ""),
        # the values meet powers that pack has not made
        (
            "attend.hpp",
            "            if (!arrived(part.item)) {\n                return false;",
            "            if (false) {\n                return false;",
        ),
        # a kept block's place is filled while a run still has it
        ("flow_movers.hpp", "words_.told(kFlowFreed) < at.needs", "false"),
        # a core's line says that it is there before it is
        (
            "flow_movers.hpp",
            "const uint32_t* const from = reinterpret_cast<const uint32_t*>(&here);",
            "const uint32_t* const from = reinterpret_cast<const uint32_t*>(&here);\n"
            "        l1_words(flow)[kSeatMade] = 1;\n"
            "        std::this_thread::sleep_for(std::chrono::microseconds(50));",
        ),
        # the keys past the last count
        ("attend.hpp", "tail_ = p_.rest;", ""),
        # compute is told of values whose rows past the last key are not zeroed yet
        (
            "flow_movers.hpp",
            "if (!landed(tag_of(at.slot(), step_))) {",
            "if (false) {",
        ),
        # mover A begins while unpack and math still read the arena
        ("../common/ahead.h", "? drained_.ring().out()", "? true"),
        # states with a v of their own are added as if they had none
        ("attend.hpp", "flag_of(from) != kPlain", "false"),
    ],
)
def test_it_sees_a_wait_that_is_missing(made, tmp_path, file, text, other):
    code, said = ran(build(tmp_path, (file, text, other), made), 100)
    assert code == 1, said
