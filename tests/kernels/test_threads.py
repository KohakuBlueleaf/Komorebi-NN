"""The product's code as it is, a thread for each of the five CPUs of every core of a
small machine, over a stand-in for tt-metal and a NoC that takes its time: it must end,
each time with the same tiles. On a card what this finds is a hang."""

import shutil
import subprocess
from pathlib import Path

import komorebi
import pytest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src" / "komorebi_nn" / "kernels"
# What the vector unit does is no step of these.
VECTOR = """#pragma once
namespace nn {
    inline void clear_partial_sums() {}
    inline void mask_columns(uint32_t) {}
    inline void add_products(uint32_t) {}
    inline void fold_sums(uint32_t) {}
}
"""
SHORT = """#pragma once
#include "../common/tail.h"
namespace nn {
    constexpr uint32_t kVectors = 32;
    struct Operand { uint32_t at; Operand(uint32_t i, void*) : at(i) {} };
    template <class... T> void gelu_short(T...) {}
    template <class... T> void silu_short(T...) {}
    template <class... T> void times_gelu(T...) {}
    inline void times(uint32_t, uint32_t) {}
    inline void relu_short(uint32_t) {}
}
"""


def build(folder, changed=None):
    """The program and its libraries; `changed`: (file of contract/, text, other)."""
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    kernels = folder / "kernels"
    shutil.copytree(KERNELS, kernels)
    (kernels / "contract" / "vector.hpp").write_text(VECTOR)
    (kernels / "map" / "short.hpp").write_text(SHORT)
    watch = kernels / "common" / "watch.hpp"
    text, silent = watch.read_text(), "#define NN_EVENT(which, number)\n"
    assert text.count(silent) == 1
    watch.write_text(text.replace(silent, silent[:-1] + " event(#which, number)\n"))
    if changed:
        path = kernels / "contract" / changed[0]
        text = path.read_text()
        assert text.count(changed[1]) == 1
        path.write_text(text.replace(*changed[1:]))
    for name in (
        "cb_api.h",
        "compute_kernel_api.h",
        "matmul.h",
        "pack.h",
        "reconfig_data_format.h",
        "tile_move_copy.h",
    ):
        (folder / "api" / "compute").mkdir(parents=True, exist_ok=True)
        (folder / "api" / "compute" / name).write_text('#include "threads_metal.h"\n')
    flags = [compiler, "-std=c++20", "-O1", "-w", "-fpermissive", "-pthread"]
    flags += [f"-I{folder}", f"-I{kernels}", f"-I{HERE}", f"-I{KERNELS.parent}"]
    flags += [f"-I{Path(komorebi.__file__).parents[1]}"]
    made = [folder / "threads"]
    jobs = [[*flags, HERE / "threads.cpp", "-ldl", "-o", made[0]]]
    for cpu, name in enumerate(("UNPACK", "MATH", "PACK", "BRISC", "NCRISC")):
        made.append(folder / f"{name.lower()}.so")
        here = [f"-DCPU={cpu}"]
        here += (
            [f"-DTRISC_{name}", f"-DCOMPILE_FOR_TRISC={cpu}"]
            if cpu < 3
            else [f"-DCOMPILE_FOR_{name}"]
        )
        # hidden, or g++ makes one variable of the three CPUs' of a name
        here += ["-shared", "-fPIC", "-Wl,-Bsymbolic", "-fvisibility=hidden"]
        here += ["-fvisibility-inlines-hidden", HERE / "threads_cpu.cpp"]
        jobs.append([*flags, *here, "-o", made[-1]])
    running = [subprocess.Popen(job, stderr=subprocess.PIPE, text=True) for job in jobs]
    said = [each.communicate()[1] for each in running]
    assert not any(each.returncode for each in running), "".join(said)[:4000]
    return made


def ran(made):
    done = subprocess.run(made, capture_output=True, text=True, timeout=300)
    if done.returncode == 77:
        pytest.skip(done.stdout)
    return done.returncode, "\n".join(done.stdout.splitlines()[-2:])


def test_a_command_ends_and_its_tiles_are_right(tmp_path):
    code, said = ran(build(tmp_path))
    assert code == 0, said


MAKES = """            bool goes = false;
            while (this->landed_ != this->own_ && land()) {"""
WAITS = """            if (this->staged_ && this->own_ < this->total_ && !issuing_) {
                this->core_.wait([&] {
                    return this->may_begin();
                });
            }
"""


@pytest.mark.parametrize(
    "file, text, other",
    [
        # math goes by an address that only unpack and pack know
        ("multiply.hpp", "= compute_.handed(ckernel::ThreadId::UnpackThreadId)", "= 0"),
        # the table looked for where the source tiles are
        (
            "multiply.hpp",
            "uint32_t table = part_at(p_, arena_, from, chunk.block.row_block);",
            "uint32_t table = from;",
        ),
        # a mover waits for a place while the stage it asks for is in its hand
        ("stream.hpp", MAKES, WAITS + MAKES),
        # a chunk selected when its own products are to begin already
        (
            "multiply.hpp",
            "!select_until(at + p_.slots_a)",
            "at != 0 && !select_until(at - 1)",
        ),
        # compute has fewer stages than the mover that hands them on
        ("multiply.hpp", "next_ / cores % p_.stages_a", "0"),
        # a chunk that reads nothing, all of it padding, is not told of
        (
            "gather.hpp",
            "if (takes_turns(p_)) {  //",
            "if (takes_turns(p_) && sources_) {  //",
        ),
        # a command that begins before all cores have left the one before it
        ("../common/leave.hpp", "left != 0; left &= left - 1", "false;"),
        # a mover reads and casts before the cores have left the commands before
        (
            "movers.hpp",
            "(lays || before()) && run_all(core, rest..., maker_b, maker_a)",
            "run_all(core, rest..., maker_b, maker_a) && (lays || before())",
        ),
        # compute does another core's part than its movers where a product is moved
        ("multiply.hpp", "core = from_place(p, core, place);", ""),
        # the casts of a moved product go to where it would stand unmoved
        ("product.h", "group->x = small(group->x + left);", ""),
        # compute looks for the bias from the mover that reads the weight
        ("multiply.hpp", "bias_by_a(p, here, core) ? ready.bias_a : ", ""),
        # mover A does not take what a map that it left early still owes
        (
            "../common/ahead.h",
            "if (!room(need, all, at) && !told(true)) {",
            "if (false) {",
        ),
    ],
)
def test_it_sees_what_hangs_a_card(tmp_path, file, text, other):
    code, said = ran(build(tmp_path, (file, text, other)))
    assert code == 1, said
