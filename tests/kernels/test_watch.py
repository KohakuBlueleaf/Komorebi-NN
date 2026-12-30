"""Watched kernels whose commands come in a row (common/watch.hpp), off the card: the
CPU that reads a command's counters writes a register and waits to read that back, and
the CPU that starts them for the next one writes the same register."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src" / "komorebi_nn" / "kernels"
WRITES = "            debug(bank[1]) = mode;\n"


def watched(folder, how, changed=None):
    """What the program says of commands in a row, and how it ended."""
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    text = (KERNELS / "common" / "watch.hpp").read_text()
    # as on a card the write is there before the register is read; a host's CPU would
    # read its own store back
    for old, new in ((WRITES, WRITES + "__sync_synchronize();\n"), *(changed or ())):
        assert text.count(old) == 1
        text = text.replace(old, new)
    for name, given in (("common/watch.hpp", text), ("hostdev/dev_msgs.h", "")):
        (folder / name).parent.mkdir()
        (folder / name).write_text(given)
    size = "namespace kernel_profiler { constexpr unsigned PROFILER_L1_VECTOR_SIZE = "
    (folder / "hostdev" / "dev_msgs.h").write_text(size + "512; }\n")
    flags = ["-std=c++20", "-O1", "-w", "-include", "signal.h", f"-I{folder}"]
    flags += [f"-I{HERE}", "-pthread"]
    made = [folder / "math.so", folder / "mover.so", folder / "watch"]
    cpus = ["-DCOMPILE_FOR_TRISC=1", "-DTRISC_MATH"], ["-DCOMPILE_FOR_NCRISC"]
    for out, cpu in zip(made, cpus, strict=False):
        unit = ["-shared", "-fPIC", "-fvisibility=hidden", HERE / "watch_cpu.cpp"]
        subprocess.run([compiler, *flags, *cpu, *unit, "-o", out], check=True)
    main = [HERE / "watch.cpp", "-ldl", "-o", made[2]]
    subprocess.run([compiler, *flags, *main], check=True)
    done = subprocess.run([made[2], *made[:2], how], capture_output=True, text=True)
    if done.returncode == 77:
        pytest.skip(done.stdout)
    return done.returncode, done.stdout


def test_counted_commands_in_a_row_end(tmp_path):
    code, said = watched(tmp_path, "counters")
    assert code == 0, said


def test_counters_started_beside_their_reader_hang_it(tmp_path):
    changed = [("                await_counters();\n", "")]
    code, said = watched(tmp_path, "counters", changed)
    assert code == 1 and "waits for ever" in said


def test_logged_commands_overlap(tmp_path):
    """The log takes no counters: math begins a command while mover B is in the last."""
    code, said = watched(tmp_path, "log")
    assert code == 0, said
