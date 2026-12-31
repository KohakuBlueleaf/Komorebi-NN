"""Every step of a map has its code in one place: always in a core's memory
(map/ops.hpp), or in the overlay that rare_step or special_step names
(map/functions.hpp, map/special.hpp). A step in none would leave its register as it
was, and say nothing."""

import re

from card import KERNELS, library


def cases(file):
    """The codes that a switch of the file has a case for."""
    return set(re.findall(r"\bcase (k\w+):", (KERNELS / "map" / file).read_text()))


def test_each_step_has_its_code_in_one_place():
    text = re.sub(r"//.*", "", (KERNELS / "map/codes.h").read_text())
    listed = text.split("enum Code : uint8_t {")[1].split("kCodes")[0]
    codes = re.findall(r"\bk\w+", listed)
    leaves = codes.index("kDrawBelow") + 1  # no cases: an element's place, a draw
    files = [cases(f"{name}.hpp") for name in ("ops", "functions", "special")]
    lib = library()
    for number, code in enumerate(codes):
        named = lib.nn_rare_step(number)
        if number < leaves:
            assert named == (code == "kDrawNormal"), code  # its words are ops.hpp's
        else:
            assert [code in file for file in files] == [n == named for n in range(3)]
