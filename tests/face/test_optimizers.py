"""Every fused optimizer over ten steps between which something changes."""

import pytest
from optimizer_steps import EVENTS, KINDS, run

MIXES = 12


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", [*EVENTS, *range(MIXES)])
def test_steps_are_those_of_the_cpu(kind, case, close):
    for result, expected in zip(
        run(kind, case, "tt"), run(kind, case, "cpu"), strict=True
    ):
        close(result, expected, 1e-3, 1e-4)
