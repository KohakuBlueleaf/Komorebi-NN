"""The waits of an attention's flow, run off the card for whole grids of cores and
several commands in a row, with writes and wakes that land late: everybody ends, and
every row meets every key it sees once. On a card a circle of waits is a hang."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src" / "komorebi_nn" / "kernels"


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    made = tmp_path_factory.mktemp("flow") / "flow"
    flags = ["-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{KERNELS}"]
    subprocess.run([compiler, *flags, HERE / "flow.cpp", "-o", made], check=True)
    return made


def ran(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    return done.returncode, "\n".join(done.stdout.splitlines()[-2:])


def test_every_core_ends_and_every_row_meets_its_keys(flow):
    code, said = ran(flow)
    assert code == 0, said


@pytest.mark.parametrize(
    "broken, why",
    [
        # keys are handed on before the core beside has a place for them: they land on
        # some still in use, or it leaves with some
        ("room", "in use"),
        # the mover that hands them on stands at one side while the other could go on
        ("stands", "they wait for one another"),
        # who hands a block on takes its own number of it for that of the core beside:
        # for its place there, or to know whether there is room
        ("places", "a core works on other keys than it means"),
        ("numbers", "cores: "),  # it goes too early, or never: whichever comes first
        # it counts only the runs in which the two hand keys on to one another
        ("chains", "cores: "),  # keys land on some in use, or are not those it means
        # a block is read while the one two before is still in use
        ("early", "lands on one still in use"),
        # a core takes the states of a round before it gives its own
        ("order", "they wait for one another"),
        # states come for a run before those of the last are joined
        ("ready", "a state lands on one not yet joined"),
        # words that do not say which command they are of
        ("words", "cores: "),  # it leaves with some still to come, or waits for ever
    ],
)
def test_it_sees_what_would_go_wrong_on_a_card(flow, broken, why):
    code, said = ran(flow, broken)
    assert code == 1 and why in said, said
