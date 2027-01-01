"""The gradients of attentions of the real planner, in one command and in two, with and
without that of the scores, run by the product's own movers and compute as test_grid.py
runs an attention: every CPU must end, every number be float64's. In every other call
a write to the card's memory lands only when nobody can go on without it."""

import pytest
from test_grid import build, ran


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    return build(tmp_path_factory.mktemp("backward"), program="backward")


@pytest.mark.parametrize("first", range(0, 120, 20))
def test_every_cpu_ends_and_every_gradient_is_right(made, first):
    code, said = ran(made, 20, first)
    assert code == 0, said


@pytest.mark.parametrize(
    "file, text, other",
    [
        # D is made anew while the one before is still being written
        ("backward.hpp", "!p_.learns || has_room(compute_, results_)", "true"),
        (
            "long.hpp",
            "p_.learns && !has_room(compute_, ready_.made)",
            "false",
        ),
        # blocks of which no query sees a key leave what lay in the scores' place
        (
            "long.hpp",
            "seen(rows_.count - 1) != 0 || p_.learns",
            "seen(rows_.count - 1)",
        ),
    ],
)
def test_it_sees_what_is_missing(made, tmp_path, file, text, other):
    changed = (file, text, other)
    code, said = ran(build(tmp_path, changed, made, program="backward"), 20)
    assert code == 1, said
