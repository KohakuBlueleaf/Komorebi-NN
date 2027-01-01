"""Attentions of the real planner, run by the product's own movers and compute on a grid
of cores over a stand-in for tt-metal: a thread for each of a core's five CPUs, reads
and writes that land late, up to twenty calls in a row, the shapes models use first.
Every CPU must end, and every number be what float64 makes of the inputs."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_threads import PHASES, SHORT, VECTOR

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
    "eltwise_binary",
    "matmul",
    "pack",
    "reconfig_data_format",
    "tile_move_copy",
    "transpose_dest",
    "experimental/matmul_custom",
    "experimental/reg_api",
)


MOVERS, COMPUTE = (3, 4), (0, 1, 2)


def build(folder, changed=None, made=None, program="grid"):
    """`program`.cpp, its libraries and a folder for their copies. `changed`: (a file of
    attention/, text, other text), for which the libraries that have it are built, the
    rest being those of `made`."""
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    kernels = folder / "kernels"
    shutil.copytree(KERNELS, kernels)
    shutil.copy(HERE / "grid_vector.h", kernels / "attention" / "vector.hpp")
    (kernels / "attention" / "matrix.hpp").write_text("")  # grid_compute.h has it
    (kernels / "contract" / "vector.hpp").write_text(VECTOR)
    (kernels / "contract" / "phases.hpp").write_text(PHASES)
    (kernels / "map" / "short.hpp").write_text(SHORT)
    wanted = range(5)
    if changed:
        path = kernels / "attention" / changed[0]
        text = path.read_text()
        assert text.count(changed[1]) == 1
        path.write_text(text.replace(*changed[1:]))
        parts = {name: COMPUTE for name in ("attend.hpp", "backward.hpp", "long.hpp")}
        parts["flow.h"] = MOVERS + COMPUTE
        wanted = parts.get(changed[0], MOVERS)
    for name in HEADERS:
        header = folder / "api" / "compute" / f"{name}.h"
        header.parent.mkdir(parents=True, exist_ok=True)
        header.write_text('#include "grid_metal.h"\n')
    flags = [compiler, "-std=c++20", "-O2", "-w", "-fpermissive", "-pthread"]
    flags += [f"-I{folder}", f"-I{kernels}", f"-I{HERE}", f"-I{KERNELS.parent}"]
    paths = list(made or [folder / "grid", *range(5)])
    jobs = [] if made else [[*flags, HERE / f"{program}.cpp", "-ldl", "-o", paths[0]]]
    for cpu, (name, compiled) in enumerate(CPUS.items()):
        if cpu not in wanted:
            continue
        paths[1 + cpu] = folder / f"cpu{cpu}.so"
        here = [f"-DCPU={cpu}", f"-D{name}", f"-DCOMPILE_FOR_{compiled}"]
        # hidden, or g++ makes one variable of all CPUs' of a name
        here += ["-shared", "-fPIC", "-Wl,-Bsymbolic", "-fvisibility=hidden"]
        here += ["-fvisibility-inlines-hidden", HERE / f"{program}_cpu.cpp"]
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
    "first, trials",
    [
        *[(0, 5), (5, 5), (10, 10), (20, 10), (30, 10)],
        # small calls as they are dealt: on a whole grid, on one core and on a few
        *[(100000, 64), (100256, 64), (100512, 64), (101280, 64)],
        # norms of keys that go from core to core, not needed by all of them
        *[(200000, 40), (200100, 40)],
    ],
)
def test_every_cpu_ends_and_every_number_is_right(made, first, trials):
    code, said = ran(made, trials, first)
    assert code == 0, said


@pytest.mark.parametrize(
    "file, text, other",
    [
        # a step of keys is handed on before the core beside has room for it
        ("flow_movers.hpp", "words_.told(kFlowRoom + side) <= number", "false"),
        # and before it is there itself
        ("flow_movers.hpp", "if (!there || ", "if ("),
        # the mover that hands steps on stands at one side while the other could go on
        (
            "flow_movers.hpp",
            "goes |= ways_[side].sends && hand_on(side);",
            """const uint32_t other = 1 - side, odd = rank_ / p_.across % 2;
                const bool waits = side != odd && ways_[other].sends &&
                    ways_[other].at.block <= ways_[side].at.block + kKeySlots;
                goes |= ways_[side].sends && !waits && hand_on(side);""",
        ),
        # who hands a block on takes its own number of it for that of the core beside
        ("flow.h", "return block - first_[kSides] + first_[side];", "return block;"),
        # it counts only the runs in which the two hand keys on to one another
        ("flow.h", "there < p.lines && nn_run_of", "at.run.has(there) && nn_run_of"),
        # a core's rank on its card is taken for one among the cores of all cards
        (
            "flow_movers.hpp",
            "core_.core_noc(rank, address)",
            "core_.core_noc(core_.core_of(rank), address)",
        ),
        # its place is filled again while compute still reads it
        ("flow_movers.hpp", "used <= used_.number", "false"),
        # the core beside is told of a step that has not left: it may hear of it first
        (
            "flow_movers.hpp",
            "if (!words_.tell_data(beside(side), word)) {",
            "if (words_.tell_room(beside(side), word); false) {",
        ),
        # a step's place is free before it has left to both sides
        ("flow_movers.hpp", "way.sends && way.at.number <= used_.number", "false"),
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
        # a block's place is filled while the one before is still in use
        (
            "flow_movers.hpp",
            "words_.told(kFlowFreed) < at.block - (kKeySlots - 1)",
            "false",
        ),
        # a mover does not wait for the commands before
        (
            "flow_movers.hpp",
            "NN_EVENT(kCame, 1);\n        if (!before()) {",
            "NN_EVENT(kCame, 1);\n        if (false) {",
        ),
        (
            "flow_movers.hpp",
            "if (!before()) {\n            return false;\n        }\n"
            "        values.begin();",
            "values.begin();",
        ),
        # it tells other cores of room while it prepares
        (
            "flow_movers.hpp",
            "core.consume(made);\n        }\n\n        void begin() {\n",
            "core.consume(made);\n            make_room();\n        }\n\n"
            "        void begin() {\n            return;\n",
        ),
        # the keys past the last count
        ("attend.hpp", "tail_ = p_.rest;", ""),
        # two rows that do not see the same keys share their sums of P
        ("attend.hpp", "parts[0].end == parts[1].end", "true"),
        # compute is told of values whose rows past the last key are not zeroed yet
        (
            "flow_movers.hpp",
            "zeros = true;\n                if (!landed(tag)) {",
            "zeros = true;\n                if (false) {",
        ),
        # mover A begins while unpack and math still read the arena
        ("../common/ahead.h", "? drained_.ring().out()", "? true"),
        # states with a v of their own are added as if they had none
        ("attend.hpp", "flag_of(from) != kPlain", "false"),
    ],
)
def test_it_sees_a_wait_that_is_missing(made, tmp_path, file, text, other):
    code, said = ran(build(tmp_path, (file, text, other), made), 200)
    assert code == 1, said


@pytest.mark.parametrize(
    "file, text, other",
    [
        # a core that has left the short form makes no norm, and tells nobody
        (
            "attend.hpp",
            "while (owned_next_ == block) {",
            "while (owned_next_ == block && short_) {",
        ),
        # it says that the keys it has not looked at are small
        ("attend.hpp", "word = kNotMade;", "word = 0;"),
        # a step goes on before its norm is made
        ("flow_movers.hpp", "norm_at(norm).block == at.block + 1", "true"),
        # the norm of an earlier block's step in the same place is taken for its own
        (
            "flow_movers.hpp",
            "norm_at(norm).block == at.block + 1",
            "norm_at(norm).block",
        ),
    ],
)
def test_it_sees_a_norm_that_is_missing(made, tmp_path, file, text, other):
    code, said = ran(build(tmp_path, (file, text, other), made), 200, 200000)
    assert code == 1, said
