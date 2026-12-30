"""Random programs whose results are used by the next call, on the host."""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parents[1] / "queue"))

from chains_in_torch import check  # noqa: E402


@pytest.mark.parametrize("first", range(0, 1200, 300))
def test_a_chain_of_calls_on_sides_of_one(first):
    ran, wrong = check(first, 300)
    assert ran == 300 and not wrong, "\n".join(text for *_, text in wrong[:3])
