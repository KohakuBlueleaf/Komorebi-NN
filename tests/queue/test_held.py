"""Calls that are held and given joined, on a card that computes nothing: how many
commands it is given, and when. held_in_torch.py holds the values against the CPU's."""

import pytest
from test_pretended import planned

# given(call): the commands of a run whose calls are kept, before and after what is held
# is asked for.
GIVEN = """
    import komorebi_nn, torch.nn.functional as F
    from komorebi_nn import _C
    _C.hold_behind(0, 0)
    HALF = torch.bfloat16
    def of(*shape):
        return torch.zeros(*shape, device="tt", dtype=HALF) + 0
    x, y, w, v = of(2, 256, 256), of(2, 256, 256), of(256, 256), of(256, 256)
    full = x.float()
    image, taps = of(2, 32, 16, 16), of(32, 32, 3, 3)
    image = image.to(memory_format=torch.channels_last)
    def given(call):
        for _ in range(6):
            torch.tt.synchronize()
            before = len(calls)
            made = call()
            now = len(calls) - before
        torch.tt.synchronize()
        return now, len(calls) - before
    def counts():
        return dict(_C.kept_calls())
"""
ONE = {
    "a map behind a product": "F.silu(F.linear(x, w))",
    "two maps": "torch.tanh(x + y)",
    "a sum behind a product": "y + F.linear(x, w)",
    "a sum behind a convolution": "image + F.conv2d(image, taps, padding=1)",
    "two products of one": "F.silu(F.linear(x, w)) * F.linear(x, v)",
    "a cast behind a product": "F.linear(x, w).float()",
    "a cast, then a sum behind a product": "full + F.linear(x, w).float()",
    "a cast behind a norm": "F.layer_norm(full, (256,)).bfloat16()",
    "a sum that ends a map": "(x * y).sum()",
    "casts of both gradients": "[g.float() for g in torch.ops.aten.linear_backward("
    "x, y, w, [False, True, True])[1:]]",
}
TWO = {
    "a value between that stays": "(z := F.linear(x, w), F.silu(z))",
    "two that read one": "(x + y, x * y)",
    "a cast there and back, which rounds": "x.float().bfloat16().tanh()",
    "a cast norm that a product reads": "F.linear(F.layer_norm(full, (256,)).bfloat16(), w)",
}


@pytest.mark.parametrize(("cases", "count"), [(ONE, 1), (TWO, 2)])
def test_how_many_commands(cases, count):
    planned(f"""{GIVEN}
    for name, text in {cases!r}.items():
        call = eval("lambda: " + text)
        found = given(call)
        assert found[0] < found[1] == {count}, (name, found)
        was = _C.hold_calls(False)
        alone = given(call)
        _C.hold_calls(was)
        assert alone[0] == alone[1] >= {count}, (name, alone)
    assert counts()["asked late"] == 0
    """)


def test_what_gives_them():
    """Each of these, and the next call of another thread."""
    planned(f"""{GIVEN}
    import threading
    def other():
        one = threading.Thread(target=lambda: x * 2)
        one.start(), one.join()
    point = torch.tt.Event()
    asks = dict(
        memory=torch.tt.memory_allocated, event=lambda: point.record() or point.synchronize(),
        write=lambda: x.add_(1), part=lambda: y[:1].zero_(), switch=lambda:
        _C.hold_calls(True), thread=other, softmax=lambda: made.softmax(-1),
    )
    for k, (name, ask) in enumerate(asks.items()):
        for _ in range(4):
            torch.tt.synchronize()
            before = len(calls)
            made = x * (2 + k)  # one that never gains is soon held no more
            held = len(calls) == before
            ask()
        assert held and len(calls) > before, name
    """)


def test_a_card_with_nothing_to_do_waits_for_none():
    planned(f"""{GIVEN}
    _C.hold_behind(8, 2)
    assert given(lambda: F.silu(x + y)) == (2, 2)
    assert counts()["held"] == 0
    """)


def test_closing_with_some_held():
    planned(f"""{GIVEN}
    for _ in range(4):
        made = F.silu(x + y)
    before = counts()["held"]
    made = F.silu(x + y)
    assert counts()["held"] == before + 2
    komorebi_nn.close()
    calls = open_pretended()
    torch.zeros(3, device="tt") + 1
    """)
