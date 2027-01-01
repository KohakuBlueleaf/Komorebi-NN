"""Kept calls on a card that computes nothing: the commands that they give, and closing
while other threads give some."""

from pathlib import Path

import pytest
from test_pretended import planned

FACE = str(Path(__file__).parents[1] / "face")

# The kept calls take memory in another order, so a block's addresses may be others: but
# one for each, and all else, a step's numbers among it, is the same.
ALIKE = """
    import pretended
    from komorebi_nn import _C
    FIRST, END = 4 << 20, 128 << 20  # where tensors lie here; a number's bits are more
    def is_address(word):
        return FIRST <= word < END and word % 64 == 0
    def alike(a, b):
        there, back = {}, {}
        for x, y in zip(a, b, strict=True):
            if is_address(x) and is_address(y):
                if there.setdefault(x, y) != y or back.setdefault(y, x) != x:
                    return False
            elif x != y:
                return False
        return True
    def given():
        return dict(_C.kept_calls())["given"]
    def blocks(mode, call):
        _C.keep_calls(mode)
        torch.tt.synchronize()
        pretended.BLOCKS = []
        call()
        torch.tt.synchronize()
        return pretended.BLOCKS
"""
# Ten steps of an optimizer, planned and given again.
STEPS = f"""
    import sys
    sys.path.insert(0, {FACE!r})
    from optimizer_steps import EVENTS, run
    kinds = (torch.float32, "host"), (torch.bfloat16, "host"), (torch.float32, False)
    for dtype, scaled in kinds:
        for case in (*EVENTS, *range(12)):
            def steps():
                run("KIND", case, "tt", dtype, scaled)
            blocks("off", steps)  # the programs are loaded
            right = blocks("off", steps)
            before = given()
            for _ in range(2):
                seen = blocks("on", steps)
                assert len(seen) == len(right), (case, len(seen), len(right))
                for k, (a, b) in enumerate(zip(right, seen)):
                    assert alike(a, b), (case, dtype, k, a, b)
            assert given() >= before + 60, case
"""

KINDS = "adam adam_most adamw adamw_up sgd sgd_momentum sgd_nesterov adagrad".split()


@pytest.mark.parametrize("kind", KINDS)
def test_a_kept_step_gives_the_planned_commands(kind):
    planned(ALIKE + STEPS.replace("KIND", kind))


# Lists as long as they come are kept, each by its tensors' places and by which of them
# lie in one storage: the last two differ in nothing else. All rows of a tensor would be
# that tensor, without a command: the first list has every other one.
LONG = """
    rows = (torch.zeros(32 * 600, 32, device="tt") + 0).split(32)[::2]
    apart = [torch.zeros(32, 32, device="tt") + 0 for _ in range(120)]
    lists = rows, apart, [*apart, *rows[:50]]
    lists += [*apart, *apart], [*apart, *apart[:-1], apart[0]]
    def joined():
        for some in lists:
            torch.cat(some)
    blocks("off", joined)
    right = blocks("off", joined)
    for turn in range(4):
        before = given()
        seen = blocks("on", joined)
        assert len(seen) == len(right) and all(map(alike, right, seen)), turn
    assert given() == before + len(lists)
"""


def test_a_long_list_is_kept():
    planned(ALIKE + LONG)


# Every thread ends with an error that says it, whatever it was in.
CLOSING = """
    import sys, threading, time
    from pretended import KEPT
    from komorebi_nn import _C
    def refuse():
        raise RuntimeError("closed, and not opened again")
    sys.modules["komorebi_nn.device"].open_default = refuse
    said = []
    def work(x, w):
        try:
            p = torch.nn.Parameter(w)
            p.grad = w.clone()
            step_of = torch.optim.AdamW([p], fused=True)
            while True:
                (torch.nn.functional.linear(x, w) + 1).tanh()
                step_of.step()
                torch.rand(64, device="tt")
        except RuntimeError as error:
            said.append(str(error))
    _C.close()
    for turn in range(200):
        open_pretended()
        both = [
            threading.Thread(
                target=work,
                args=[torch.zeros(64, 64, device="tt") + 1 for _ in range(2)],
            )
            for _ in range(3)
        ]
        for one in both:
            one.start()
        time.sleep(0.002 * (turn % 7))
        _C.close()
        for one in both:
            one.join(20)
            assert not one.is_alive(), "it hangs"
        del KEPT[:-2]
    assert len(said) == 600 and all("closed" in error for error in said), set(said)
    open_pretended()
"""


def test_closing_while_threads_give_calls():
    planned(CLOSING)


# More calls in turn than any count of them would hold: from the third turn on each is
# given from the kept ones, from two threads at once too.
TURNS = """
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from komorebi_nn import _C
    def given():
        return dict(_C.kept_calls())["given"]
    SIZES = [(rows, columns) for rows in range(1, 61) for columns in range(1, 101)]
    x = torch.zeros(60, 100, device="tt", dtype=torch.bfloat16)
    def turn(scale):
        for rows, columns in SIZES:
            x[:rows, :columns].mul(scale)
    for scales in ((2,), (3, 4)):
        with ThreadPoolExecutor(len(scales)) as threads:
            for k in range(4):
                before = given()
                list(threads.map(turn, scales))
                more = given() - before
                assert k < 2 or more == len(SIZES) * len(scales), (scales, k, more)
"""


def test_calls_in_turn_stay():
    planned(TURNS)
