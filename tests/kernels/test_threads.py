"""The product's compute code as it is, a thread for each of a core's three CPUs, over a
stand-in for tt-metal: unpack must send what math takes, step for step. On a card a
difference is a hang."""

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
    """The program and its libraries; `changed`: (text, other text) of multiply."""
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    kernels = folder / "kernels"
    shutil.copytree(KERNELS, kernels)
    (kernels / "contract" / "vector.hpp").write_text(VECTOR)
    (kernels / "map" / "short.hpp").write_text(SHORT)
    if changed:
        path = kernels / "contract" / "multiply.hpp"
        text = path.read_text()
        assert text.count(changed[0]) == 1
        path.write_text(text.replace(*changed))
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
    for cpu, name in enumerate(("UNPACK", "MATH", "PACK")):
        made.append(folder / f"{name.lower()}.so")
        here = [f"-DCPU={cpu}", f"-DTRISC_{name}", f"-DCOMPILE_FOR_TRISC={cpu}"]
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


def test_the_three_cpus_do_the_same_steps(tmp_path):
    code, said = ran(build(tmp_path))
    assert code == 0, said


@pytest.mark.parametrize(
    "text, other",
    [
        # math goes by an address that only unpack and pack know
        ("table = compute_.handed(ckernel::ThreadId::UnpackThreadId)", "0"),
        # and the table is read before the chunk it comes with is waited for
        ("!NN_TIMED(kChunkA, feed_a_.need(compute_, 1)) ||", "false ||"),
        ("!NN_TIMED(kChunkB, feed_b_.need(compute_, 1)) ||", "false ||"),
        # b's table looked for where its source tiles are
        ("? from + p_.at_table", "? from"),
    ],
)
def test_it_sees_what_hangs_a_card(tmp_path, text, other):
    code, said = ran(build(tmp_path, (text, other)))
    assert code == 1, said
