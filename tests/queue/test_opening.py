"""What an opening does before it has the cards. No card is needed."""

from komorebi.errors import CardBusy

import pytest
from komorebi_nn import session


def test_a_card_in_use_is_refused_untouched(monkeypatch):
    """The second of two cards is held: CardBusy, and no driver file was opened."""
    touched = []
    monkeypatch.setattr(session.mock, "active", lambda: False)
    monkeypatch.setattr(session, "DriverFile", touched.append)
    monkeypatch.setattr(session, "take_back", lambda card, words: touched.append(card))
    held = {1: 4321}
    monkeypatch.setattr(session.process, "chip_holder", held.get)
    with pytest.raises(CardBusy, match="card 1 is in use by process 4321") as said:
        session.Cards(session.families, [0, 1])
    assert said.value.pid == 4321 and touched == []
