"""Every step of a map has its code in one place: always in a core's memory
(map/ops.hpp), or in the overlay (map/functions.hpp) where rare_step names it. A step in
neither would leave its register as it was, and say nothing."""

import re

from card import KERNELS, library


def cases(file):
    """The codes that a switch of the file has a case for."""
    return set(re.findall(r"\bcase (k\w+):", (KERNELS / "map" / file).read_text()))


def test_each_step_has_its_code_in_one_place():
    text = re.sub(r"//.*", "", (KERNELS / "map/codes.h").read_text())
    listed = text.split("enum Code : uint8_t {")[1].split("kCodes")[0]
    codes = re.findall(r"\bk\w+", listed)
    leaves = codes.index("kDrawNormal") + 1  # no cases: an element's place, a draw
    always, rare = cases("ops.hpp"), cases("functions.hpp")
    lib = library()
    for number, code in enumerate(codes):
        named = bool(lib.nn_rare_step(number))
        if number < leaves:
            assert named == (code == "kDrawNormal"), code  # its words are ops.hpp's
        else:
            assert (code in always, code in rare) == (not named, named), code
