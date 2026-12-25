"""Whether a reduction's plan keeps equal pages alone and gives every core one, over
random sizes (kept_pages.cpp): what it finds can be a plain wrong value, which a filled
memory (tests/queue/poisoned.py) does not show. On the host, in seconds."""

import argparse
import subprocess
import sys

from card import FOLDER, HERE


def look(cases, seed=1):
    """Builds the program and runs it: its exit code, 1 where a plan is wrong."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    built = FOLDER / "kept_pages"
    command = ["g++", "-std=c++20", "-O2", str(HERE / "kept_pages.cpp")]
    subprocess.run([*command, "-o", str(built)], check=True)
    return subprocess.run([built, str(cases), str(seed)], check=False).returncode


def test_kept_pages():
    assert look(20000) == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1)
    asked = parser.parse_args()
    sys.exit(look(asked.cases, asked.seed))
