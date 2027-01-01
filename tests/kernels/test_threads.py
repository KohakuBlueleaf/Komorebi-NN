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
PHASES = """#pragma once
#include "product.h"
namespace nn {
    inline void set_phases(const Phases&) {}
}
"""
SHORT = """#pragma once
#include <stdint.h>
namespace nn {
    constexpr uint32_t kVectors = 32;
    struct Operand { uint32_t at; Operand(uint32_t i, const uint32_t*) : at(i) {} };
    template <class... T> void gelu_short(T...) {}
    template <class... T> void silu_short(T...) {}
    template <class... T> void times_gelu(T...) {}
    template <class... T> void tanh_short(T...) {}
    template <class... T> void exp_short(T...) {}
    template <class... T> void arithmetic(T...) {}
    template <class... T> void multiply_add(T...) {}
    inline void relu_short(uint32_t) {}
#if CPU == 2 && !defined(NN_GRID)
    inline void times_columns(uint32_t at, uint32_t by, uint32_t band) {
        dst[at] = mix(dst[at], dst[by] + band);
    }
#else
    inline void times_columns(uint32_t, uint32_t, uint32_t) {}
#endif
}
"""


def build(folder, *changed):
    """The program and its libraries; each of `changed`: (file of contract/, text,
    other)."""
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    kernels = folder / "kernels"
    shutil.copytree(KERNELS, kernels)
    (kernels / "contract" / "vector.hpp").write_text(VECTOR)
    (kernels / "contract" / "phases.hpp").write_text(PHASES)
    (kernels / "map" / "short.hpp").write_text(SHORT)
    watch = kernels / "common" / "watch.hpp"
    text, silent = watch.read_text(), "#define NN_EVENT(which, number)\n"
    assert text.count(silent) == 1
    watch.write_text(text.replace(silent, silent[:-1] + " event(#which, number)\n"))
    for file, old, new in changed:
        path = kernels / "contract" / file
        text = path.read_text()
        assert text.count(old) == 1
        path.write_text(text.replace(old, new))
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
        # b read and cast to other cores while these are in the commands before
        (
            "product.h",
            """p.rows == 1 && p.runs == 1 && p.channels * p.columns >= 256 &&
            p.gather == kNone && !p.totals && p.share_x * p.share_y == 1;""",
            "p.gather == kNone && !p.totals;",
        ),
        # compute does another core's part than its movers where a product is moved
        ("multiply.hpp", "core = from_place(p, core, place);", ""),
        # the casts of a moved product go to where it would stand unmoved
        ("product.h", "group->x = small(group->x + left);", ""),
        # a core sends a part on to the next rectangle before it has come
        (
            "stream.hpp",
            "const uint32_t here = (first_ ? kHanded : 0) | (next_ + 1);",
            "const uint32_t here = (first_ ? kHanded : 0) | (next_ + 1);\n"
            "            if (!first_) { return next_; }",
        ),
        # it does not send on the last one
        (
            "stream.hpp",
            "return next_ >= total_;",
            "return next_ + (first_ ? 0 : route_.lanes) >= total_;",
        ),
        # compute looks for the bias from the mover that reads the weight
        ("multiply.hpp", "bias_by_a(p, here, core) ? ready.bias_a : ", ""),
        # mover A does not take what a map that it left early still owes
        (
            "../common/ahead.h",
            "if (!room(need, all, at) && !told(true)) {",
            "if (false) {",
        ),
        # a gate laid out before its row has come
        (
            "results.hpp",
            """            if (state_ == kScales) {
                if (!ncrisc_noc""",
            """            if (state_ == kScales) {
                if (false && !ncrisc_noc""",
        ),
        # sums taken times the gate before the other cores' are added
        ("multiply.hpp", "if (shared && !packed()) {", "if (false) {"),
    ],
)
def test_it_sees_what_hangs_a_card(tmp_path, file, text, other):
    code, said = ran(build(tmp_path, (file, text, other)))
    assert code == 1, said


def test_a_part_keeps_its_place_until_it_is_sent_on(tmp_path):
    # a core that falls behind with what it sends on to the next rectangle
    late = (
        "stream.hpp",
        "const uint32_t here = (first_ ? kHanded : 0) | (next_ + 1);",
        "static thread_local uint32_t turn = 0;\n"
        "            if (!first_ && ++turn % 512 != 0) { return ~0u; }\n"
        "            const uint32_t here = (first_ ? kHanded : 0) | (next_ + 1);",
    )
    code, said = ran(build(tmp_path / "late", late))
    assert code == 0, said
    early = ("stream.hpp", "return !passes_[lane] ||", "return true ||")
    code, said = ran(build(tmp_path / "early", late, early))
    assert code == 1, said
