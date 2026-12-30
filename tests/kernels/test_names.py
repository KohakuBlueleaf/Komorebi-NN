"""No constant of the planners (namespace nn::plan) has the name of one of the kernels
(nn): inside plan/ it would hide it, and a planner that means the kernel's number would
take the other without a word from the compiler."""

import re

from card import KERNELS


def constants(files):
    """The constants of a namespace's own level, enumerators too, with their files."""
    found = {}
    for file in files:
        text = re.sub(r"//.*", "", file.read_text())
        names = re.findall(
            r"^ {4}(?:inline )?const(?:expr)? [^=;(]*?\b(k\w+)", text, re.M
        )
        for body in re.findall(r"^ {4}enum \w*[^{;]*\{(.*?)\}", text, re.M | re.S):
            names += re.findall(r"\bk\w+", re.sub(r"=[^,]*", "", body))
        for name in names:
            found.setdefault(name, set()).add(str(file.relative_to(KERNELS)))
    return found


def test_no_constant_of_a_planner_hides_a_kernel_s():
    files = [*KERNELS.rglob("*.h"), *KERNELS.rglob("*.hpp")]
    planners = constants(f for f in files if f.parent.name == "plan")
    kernels = constants(f for f in files if f.parent.name != "plan")
    assert {"kMostPieces", "kOfA"} <= set(kernels)
    hidden = {n: (planners[n], kernels[n]) for n in planners.keys() & kernels.keys()}
    assert not hidden
