"""What an opening does before it has the cards, and what is left when nobody closes
them. No card is needed."""

import atexit
import gc
import weakref
from types import SimpleNamespace

import pytest
from komorebi.errors import CardBusy

from komorebi_nn import session


def test_a_card_in_use_is_refused_untouched(monkeypatch):
    """The second of two cards is held: CardBusy, and no driver file was opened."""
    touched = []
    monkeypatch.setattr(session.mock, "active", lambda: False)
    monkeypatch.setattr(session, "DriverFile", touched.append)
    held = {1: 4321}
    monkeypatch.setattr(session.process, "chip_holder", held.get)
    with pytest.raises(CardBusy, match="card 1 is in use by process 4321") as said:
        session.Cards(session.families, [0, 1])
    assert said.value.pid == 4321 and touched == []


def test_cards_dropped_unclosed_are_closed_at_the_exit(monkeypatch, tmp_path):
    """A script that dies half way: what the threads write into stays until the exit,
    and goes only once the run is stopped."""
    told = []

    def opened(self, *_):
        run = SimpleNamespace(stopped=False, abort=lambda: told.append("run"))
        self.run, self.lanes = run, [SimpleNamespace(close=lambda: told.append("lane"))]
        self.session = SimpleNamespace(close=lambda: told.append("session"))

    at_exit = []
    monkeypatch.setattr(atexit, "register", at_exit.append)
    monkeypatch.setattr(atexit, "unregister", at_exit.remove)
    monkeypatch.setattr(session.mock, "active", lambda: True)
    monkeypatch.setattr(session, "built", lambda count: True)
    monkeypatch.setattr(session.Log, "save", lambda self: None)
    monkeypatch.setattr(session.Cards, "_open", opened)
    cards = session.Cards(lambda session: [], [0])
    left = weakref.ref(cards)
    del cards
    gc.collect()
    assert left() is not None and told == []
    at_exit[0]()
    assert told == ["run", "lane", "session"] and at_exit == []
