"""python -m komorebi_nn.prebuild: everything a session loads, built on pretended cards
with no script, so that no opening of a card has a build left to do."""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

from komorebi.builder import prebuild
from komorebi.device import mock
from komorebi.program import overlay
from komorebi.session import process

from komorebi_nn import session

LEAST_LEFT = 8 << 10  # bytes of a core's L1: with less the next kernel does not fit
TABLE = re.compile(r"^ +total +([\d,]+) B of ([\d,]+) B", re.M)
BUILT = re.compile(r"built: \d+ found, (\d+) compiled \(kernels and parts\)")


def build(cards, noted):
    """The script's process of a prebuild: opening `cards` builds what they load; its
    log, and the parts compiled that no line of it counts (a load refused by its size),
    go into the file `noted`, a line an opening."""
    try:
        session.Cards(session.families, cards).close()
    finally:
        line = f"{overlay.PARTS_BUILT['compiled']} {session.Log(cards).path}\n"
        # not open(): kmr prebuild would put the file beside, as a script's result
        with os.fdopen(os.open(noted, os.O_WRONLY | os.O_APPEND), "a") as file:
            file.write(line)


def done(notes):
    """(whether the openings `notes` tells of found every kernel and part built; the
    bytes of a core's L1 the last one left, or None)."""
    already, left = False, None
    compiled = 0
    for line in notes:
        rest, path = line.split(" ", 1)
        text = Path(path).read_text(errors="replace")
        counts = BUILT.findall(text)
        compiled += sum(map(int, [rest, *counts]))
        already = bool(counts) and compiled == 0
        if rows := TABLE.findall(text):
            taken, whole = (int(word.replace(",", "")) for word in rows[-1])
            left = whole - taken
    return already, left


def main():
    """Opens each set of cards, pretended, which builds what is not there: the exit code
    of the build that failed, 1 where the kernels leave too little L1, or 0."""
    parser = argparse.ArgumentParser(
        prog="python -m komorebi_nn.prebuild", description=__doc__
    )
    parser.add_argument(
        "--cards",
        help="0, or 0,1 for two cards; unset: one card, and two where the machine has",
    )
    asked = parser.parse_args().cards
    if asked:
        sets = [[int(card) for card in asked.split(",")]]
    else:
        sets = [[0], [0, 1]] if len(process.card_entries()) > 1 else [[0]]
    roomy = True
    for cards in sets:
        named = f"{len(cards)} card{'s' if len(cards) > 1 else ''}"
        session.said(f"{named}: opening pretended ones")
        listed = ",".join(map(str, cards))
        with tempfile.NamedTemporaryFile("r") as noted:
            if code := prebuild.run(__file__, [listed, noted.name], cards):
                return code
            already, left = done(noted.read().splitlines())
        room = "" if left is None else f"; the kernels leave {left:,} B of a core's L1"
        session.said(f"{named}: built{' already' if already else ''}{room}")
        if left is not None and left < LEAST_LEFT:
            session.said(f"too little: {LEAST_LEFT:,} B are to be left for what comes")
            roomy = False
    return 0 if roomy else 1


if __name__ == "__main__":
    if mock.active():
        build([int(card) for card in sys.argv[1].split(",")], sys.argv[2])
    else:
        sys.exit(main())
