"""python -m komorebi_nn.prebuild: everything a session loads, built on pretended cards
with no script, so that no opening of a card has a build left to do."""

import argparse
import sys

from komorebi.builder import prebuild
from komorebi.device import mock
from komorebi.session import process

from komorebi_nn import session


def build(cards):
    """The script's process of a prebuild: opening `cards` builds what they load."""
    session.Cards(session.families, cards).close()


def main():
    """Builds what is not built yet: the exit code of the build that failed, or 0."""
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
    for cards in sets:
        named = f"{len(cards)} card{'s' if len(cards) > 1 else ''}"
        if session.built(len(cards)):
            session.said(f"{named}: built already")
            continue
        session.said(f"{named}: building")
        listed = ",".join(map(str, cards))
        if code := prebuild.run(__file__, [listed], cards):
            session.built_mark(len(cards)).unlink(missing_ok=True)  # a later pass
            return code
    return 0


if __name__ == "__main__":
    if mock.active():
        build([int(card) for card in sys.argv[1].split(",")])
    else:
        sys.exit(main())
