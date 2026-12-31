"""A library and kernels of different headers are refused when the cards open."""

from pathlib import Path

import pytest

import komorebi_nn as knn
from komorebi_nn import matched, session

HEADER = """
struct Level {  // a level's words
    uint32_t count, step;
};
#define LINES 4  /* of an entry */
"""


def test_the_library_is_of_the_headers_that_are_there():
    built = knn._C.headers()
    assert {"native/queue/abi.h", "kernels/plan/plan.hpp", "komorebi/abi/km_abi.h"} <= (
        built.keys()
    )
    session.refuse_unmatched()


@pytest.mark.parametrize(
    "old, new",
    [
        ("step;", "step, more;"),
        ("count, step", "step, count"),
        ("LINES 4", "LINES 5"),
        ("/* of an entry */\n", "+ 1\n"),
    ],
)
def test_a_changed_header_is_found(tmp_path, monkeypatch, old, new):
    monkeypatch.setattr(matched, "HERE", tmp_path)
    header = tmp_path / "words.h"
    header.write_text(HEADER)
    built = {"words.h": matched.digest(header), "not_there.h": "0"}
    assert matched.changed(built, tmp_path) == []
    header.write_text(HEADER.replace(old, new))
    assert matched.changed(built, tmp_path) == ["words.h"]


def test_comments_and_spacing_are_no_change():
    other = "/* new\n */ struct Level{uint32_t count,\n step; };\n# define  LINES 4\n"
    assert matched.meaning(HEADER) == matched.meaning(other)
    assert matched.meaning('a = "x // y";') != matched.meaning('a = "x // z";')


def test_the_refusal_names_the_header_and_the_command(monkeypatch):
    stale = {**knn._C.headers(), "native/queue/abi.h": "0"}
    monkeypatch.setattr(session, "_C", type("Old", (), {"headers": lambda: stale}))
    with pytest.raises(RuntimeError, match=r"native/queue/abi\.h changed") as raised:
        session.refuse_unmatched()
    tree = Path(session.__file__).resolve().parents[2]
    if (tree / "setup.py").is_file():
        assert "setup.py build_ext --inplace" in str(raised.value)
