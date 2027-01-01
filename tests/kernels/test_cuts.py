"""The cut that an attention's planner picks, for few and many heads of any width: none
that fits a core takes less by the planner's own estimate."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src" / "komorebi_nn" / "kernels"


def test_no_cut_that_fits_is_cheaper_than_the_one_picked(tmp_path):
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    made = tmp_path / "cuts"
    flags = ["-std=c++20", "-O2", "-w", f"-I{KERNELS}", f"-I{KERNELS.parent}"]
    subprocess.run([compiler, *flags, HERE / "cuts.cpp", "-o", made], check=True)
    done = subprocess.run([made], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, "\n".join(done.stdout.splitlines()[-12:])
