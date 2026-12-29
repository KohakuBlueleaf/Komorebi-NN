"""python -m komorebi_nn.prebuild: everything a session loads, built on pretended cards
with no script, so that no opening of a card has a build left to do."""

import argparse
import sys

from komorebi.builder import prebuild
from komorebi.device import mock
from komorebi.session import process

from komorebi_nn import session

LEAST_LEFT = 8 << 10  # bytes of a core's L1: with less the next kernel does not fit


def build(cards):
    """The script's process of a prebuild: opening `cards` builds what they load."""
    session.Cards(session.families, cards).close()


def has_room(cards, named):
    """Says what the kernels leave of a core's L1; whether that is LEAST_LEFT."""
    left = session.Log(cards).l1_left()
    if left is None:  # built already, and the report is gone
        return True
    session.said(f"{named}: the kernels leave {left:,} B of a core's L1")
    if left < LEAST_LEFT:
        session.said(f"too little: {LEAST_LEFT:,} B are to be left for what comes next")
    return left >= LEAST_LEFT


def main():
    """Builds what is not built yet: the exit code of the build that failed, 1 where
    the kernels leave too little of a core's L1, or 0."""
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
        if session.built(len(cards)):
            session.said(f"{named}: built already")
            roomy &= has_room(cards, named)
            continue
        session.said(f"{named}: building")
        listed = ",".join(map(str, cards))
        if code := prebuild.run(__file__, [listed], cards):
            session.built_mark(len(cards)).unlink(missing_ok=True)  # a later pass
            return code
        roomy &= has_room(cards, named)
    return 0 if roomy else 1


if __name__ == "__main__":
    if mock.active():
        build([int(card) for card in sys.argv[1].split(",")])
    else:
        sys.exit(main())
