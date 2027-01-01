"""A core's movers and compute that each go on to the next command by themselves, run
off the card over the code that keeps account of it (common/ahead.h): groups of cores
that overlap, words and writes that land late, commands given up, changes of program.
On a card a circle of waits is a hang, and room taken too early a wrong result."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / "src" / "komorebi_nn" / "kernels"


@pytest.fixture(scope="module")
def ahead(tmp_path_factory):
    compiler = shutil.which("g++") or pytest.skip("no C++ compiler")
    made = tmp_path_factory.mktemp("ahead") / "ahead"
    flags = ["-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{KERNELS}"]
    subprocess.run([compiler, *flags, HERE / "ahead.cpp", "-o", made], check=True)
    return made


def ran(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    return done.returncode, "\n".join(done.stdout.splitlines()[-2:])


def test_every_command_ends_and_reads_what_was_written(ahead):
    code, said = ran(ahead)
    assert code == 0, said


@pytest.mark.parametrize(
    "broken, why",
    [
        # the room of the command before is taken while it is in use
        ("room", "still in use"),
        # a command's room goes over the arena's end
        ("piece", "over the arena's end"),
        # several tokens are taken at once, where the ring may end between them
        ("pieces", "over the ring's end"),
        # tokens are taken back only when room is wanted: small commands fill the buffer
        ("begins", "they wait for one another"),
        # a command given up sends fewer tokens than it owes
        ("ends", "they wait for one another"),
        # a token of the command before is taken for one of this
        ("own", ""),
        # mover A leaves with more tokens to come than their buffer holds
        ("fits", "they wait for one another"),
        # a page's room is free before the page has left it
        ("sent", "still in use"),
        # a page is read before the commands that it waits for are left
        ("early", "read before it is written"),
        # an operand is read before its own writer is left
        ("operand", "an operand is read before it is written"),
        # mover A reads it into room that the command before still uses
        ("claims", "still in use"),
        # mover B does, for it ended that command before compute had left the room
        ("joins", "still in use"),
        # a core writes to others that have not left the commands before
        ("casts", ""),
        # a word that others count up is cleared at the command's begin
        ("clears", "they wait for one another"),
        # the word that a command is over comes before what it wrote
        ("overtakes", "read before it is written"),
        # compute's last token is not its last look at the block
        ("compute", "still in use"),
        # nor is it where both movers have met at the command's end
        ("met", "still in use"),
        # a kernel that takes all the arena does not wait for it
        ("meets", ""),
        # the program changes with no command before it that takes what is owed
        ("settle", "a program changes with tokens in a buffer"),
    ],
)
def test_it_sees_what_would_go_wrong_on_a_card(ahead, broken, why):
    code, said = ran(ahead, broken)
    assert code == 1 and why in said, said
