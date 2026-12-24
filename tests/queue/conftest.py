"""The queue's tests make their own cards: none of them needs torch's device."""

import pytest


@pytest.fixture(autouse=True)
def cards():
    """In place of the fixture that runs every test on one pretended card and on two."""
