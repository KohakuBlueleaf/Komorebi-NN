"""Whether a core is told of data only once the data has left (wakes.cpp): on a card the
other core could add up what lay there before, and say nothing. On the host, in
seconds."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src" / "komorebi_nn" / "kernels"
WAKE = Path("common/wake.hpp")
# What waits for the writes there, and the same without waiting.
WAITS = (
    ("!core.flushed(km::kFlushSent, word)", "false"),
    ("!ncrisc_noc_nonposted_writes_sent(noc_index)", "false"),
)


def told(folder, changed=()):
    """The program's words, a line for each kind of sender, and its exit code."""
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    kernels = folder / "kernels"
    shutil.copytree(KERNELS, kernels)
    text = (kernels / WAKE).read_text()
    for waits, other in changed:
        assert text.count(waits) == 1
        text = text.replace(waits, other)
    (kernels / WAKE).write_text(text)
    built = folder / "wakes"
    flags = ["-std=c++20", "-O1", "-w", "-fpermissive", f"-I{kernels}"]
    command = [compiler, *flags, str(HERE / "wakes.cpp"), "-o", str(built)]
    subprocess.run(command, check=True)
    ran = subprocess.run([built], capture_output=True, text=True, check=False)
    if ran.returncode == 77:
        pytest.skip(ran.stdout)
    return ran.stdout, ran.returncode


def test_data_leaves_before_its_wake(tmp_path):
    said, code = told(tmp_path)
    assert code == 0, said


def test_it_sees_a_wake_that_does_not_wait(tmp_path):
    said, code = told(tmp_path, WAITS)
    early = [int(n) for n in re.findall(r"(\d+) before their data", said)]
    assert code == 1 and len(early) == 7 and all(early), said


def test_all_wakes_go_through_one_place():
    found = [
        path.relative_to(KERNELS)
        for path in KERNELS.rglob("*")
        if path.suffix in (".h", ".hpp", ".cpp", ".py")
        and "noc_semaphore_inc" in path.read_text()
    ]
    assert found == [WAKE]
