"""Whether the keys that attentions and their gradients cast can meet on the NoC, for
every height and number of strips and every number of lanes a plan may have (routes.hpp;
test_contract.py looks at the products' plans)."""

from contract_card import library

WIDE, HIGH = 12, 10  # the grid


def strips():
    """Every (height, number of strips)."""
    for height in range(1, HIGH + 1):
        for number in range(1, WIDE * (HIGH // height) + 1):
            yield height, number


def test_strips_never_meet():
    lib = library()
    for backward in (0, 1):
        for height, number in strips():
            for lanes in (1, 2):
                core = lib.nn_strips_meet(backward, height, number, lanes, 0)
                assert (
                    not core
                ), f"{number} strips of {height}, {lanes} lanes: core {core - 1}"


def test_casters_at_the_far_end_would_meet():
    # five strips of two in a column, as an SDXL U-Net's attentions have them
    assert library().nn_strips_meet(0, 2, 60, 1, 1)
