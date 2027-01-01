"""The ordering rule, the errors and the reuse of memory and of the list, on simulated
cards whose commands end in any order (sim/). They need a tt-metal tree, no card."""

import ast
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import builds
import numpy as np
import pytest
from replay import Replay


@pytest.fixture(scope="session")
def made(tmp_path_factory):
    """(probe, the simulated card's library, a folder)."""
    folder = tmp_path_factory.mktemp("queue")
    return builds.module(folder), builds.simulated_card(folder), folder


@pytest.mark.parametrize(
    "cards, seed, first",
    [(1, 1, 1), (2, 2, 1), (4, 3, 1), (1, 4, 2**32 - 5000), (2, 5, 2**32 - 5000)],
)
def test_random_calls_equal_their_replay(made, cards, seed, first):
    """10^4 random calls, one in 1500 bad, in memory so small that it is reused at once;
    the numbers wrap in the last two."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, cards, seed, first)
    replay = Replay(probe, queue, seed, live=40, most=12)
    replay.run(10_000, bad=range(500, 10_000, 1500))
    assert replay.wrong == [] and queue.lost() == ""
    assert replay.compared > 100 and replay.full > 1000
    replay.pairs.clear()
    assert queue.allocated() == 0
    queue.close()


@pytest.mark.parametrize("cards", [1, 2])
def test_the_numbers_go_round_under_a_full_window(made, cards):
    """As many commands in flight as there can be where the dispatcher's count of 32
    bits goes round: it leaves 0 out, and with it a place of its ring."""
    probe, library, folder = made
    for seed in range(8):
        queue = builds.simulated(
            probe, library, folder, cards, seed, 2**32 - 100, bank=1 << 19
        )
        outs = [queue.empty(1, True) for _ in range(40)]
        for word in range(400):
            queue.fill(outs[word % 40], word)
        queue.wait(queue.last())
        got = np.empty(1024, np.uint32)
        for at, out in enumerate(outs):
            queue.download(out, 0, got.view(np.uint8))
            assert out.failure() is None and (got == 360 + at).all()
        assert queue.lost() == ""
        outs.clear()
        queue.close()


def test_several_threads_give_calls(made):
    """Four host threads with tensors of their own on one queue: each one's replay."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 2, 50, bank=1 << 19)
    replays = [Replay(probe, queue, 50 + n, live=20, most=8) for n in range(4)]
    with ThreadPoolExecutor(4) as threads:
        bad = range(500, 3000, 900)
        runs = [threads.submit(one.run, 3000, bad=bad) for one in replays]
    assert all(run.result() for run in runs) and queue.lost() == ""
    assert [one.wrong for one in replays] == [[]] * 4


def test_a_failed_call_names_itself_and_ends_alone(made):
    """Its result and what was made from it are failed, a later writer of the same
    memory is not, and other calls go on."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 2, 21)
    good, bad, after = (queue.empty(1, True) for _ in range(3))
    queue.fill(good, 0)
    queue.fail(bad, good, 7)
    queue.add(after, bad, good)
    other = queue.empty(1, True)
    queue.add(other, good, good)
    queue.wait(queue.last())
    for tensor in (bad, after):
        said = tensor.failure()
        assert "fail(fp32[1024]) -> fp32[1024] failed on card 0" in said
        assert "reported error 7" in said
    assert good.failure() is None and other.failure() is None


@pytest.mark.parametrize("cards, idle", [(1, True), (1, False), (2, True), (2, False)])
def test_a_program_of_its_own_runs_alone(made, cards, idle):
    """Two classes in any order between other calls, or on an idle queue, into which the
    session wrote the program: every call waits for those before it, and none is refused
    for a program the cores do not hold, nor a load for what they still do."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, cards, 60 + cards + 2 * idle)
    one, own, total = (queue.empty(4, True) for _ in range(3))
    got, dice = np.empty(4 * 4096, np.uint8), np.random.default_rng(cards)
    for turn in range(300):
        if idle:
            queue.wait(queue.last())
        value = np.float32(turn).tobytes()
        queue.fill(one, int.from_bytes(value, "little"))
        if idle:
            queue.hold(True)
            queue.session_writes()
            queue.hold(False)
        for before in range(dice.integers(3)):  # what they write is written over
            which, clears = map(int, dice.integers(0, 2, 2))
            queue.own(own, before, which, bool(clears))
        queue.own(own, int.from_bytes(value, "little"), turn % 2)
        if idle:  # the class stays on the cores until the next call
            queue.wait(queue.last())
        gives = (
            queue.take if turn % 4 < 2 else queue.add
        )  # the class's result read early
        gives(total, one, own)
        queue.download(total, 0, got)
        assert own.failure() is None and total.failure() is None
        assert (got.view(np.float32) == 2 * turn).all()


def test_a_held_queue_takes_no_call_of_another_thread(made):
    """While one thread adds a program, with commands of the session's own, another goes
    on giving calls: they wait, and none comes between those commands."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 2, 71)
    one, total = queue.empty(4, True), queue.empty(4, True)
    queue.fill(one, int.from_bytes(np.float32(1).tobytes(), "little"))
    queue.fill(total, 0)
    stop, given = threading.Event(), [0]

    def goes_on():
        while not stop.is_set():
            queue.add(total, total, one)
            given[0] += 1

    other = threading.Thread(target=goes_on)
    other.start()
    for turn in range(40):
        while given[0] < 20 * turn:
            time.sleep(0.0005)
        queue.hold(True)
        last = queue.last()
        time.sleep(0.002)
        queue.session_writes()
        assert queue.last() == last
        queue.hold(False)
    stop.set()
    other.join()
    got = np.empty(4 * 4096, np.uint8)
    queue.download(total, 0, got)
    assert (got.view(np.float32) == given[0]).all() and given[0] >= 780


@pytest.mark.parametrize("through", [False, True])
def test_an_exclusive_command_waits_for_all_before_it(made, through):
    """Also where it waits for another card, itself or through a call that has no part
    on this one: the commands before it have nothing to do with it and are long."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 2, 80 + through)
    given, came, passed = (queue.empty(2, True) for _ in range(3))
    queue.fill(given, 0)
    others = [queue.empty(1, True) for _ in range(4)]
    for turn in range(300):
        for other in others:
            queue.fill(other, turn)
        queue.send(came, given)
        if through:
            queue.copy_on(turn % 2, passed, came)
        out = queue.empty(1, True)
        queue.exclusive(out, passed if through else came)
        queue.wait(queue.last())
        assert out.failure() is None, turn


def test_timed_calls_tell_when_they_ran(made):
    """Every call of a chain over twice the list, on each card: it is given in its turn
    and ends after the one before it. Calls given before and after are not told."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 2, 23)
    one, other = queue.empty(1, True), queue.empty(1, True)
    queue.fill(one, 0)
    queue.wait(queue.last())
    assert queue.time(True) == []
    first = queue.last() + 1
    for turn in range(5000):
        queue.add(*((one, other, other) if turn % 2 else (other, one, one)))
    queue.wait(queue.last())
    rows = queue.time(False)
    queue.fill(one, 0)
    queue.wait(queue.last())
    assert queue.time(False) == []
    for card in (0, 1):
        mine = [row for row in rows if row[2] == card]
        assert [row[1] for row in mine] == list(range(first, first + 5000))
        given = ended = 0.0
        for name, *_, came, started, end in mine:
            assert name == "add" and came <= started <= end and end >= ended
            assert started >= given
            given, ended = started, end


def test_a_call_past_its_deadline_is_named(made):
    """The dispatcher gives the command up: the call fails, the queue goes on."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 1, 22)
    late, good = queue.empty(1, True), queue.empty(1, True)
    queue.hang(late, 0)
    queue.fill(good, 1)
    queue.wait(queue.last())
    assert "given up" in late.failure() and good.failure() is None


def test_a_synchronize_raises_a_call_given_up_once(made):
    """It names the call and where its cores waited, also behind calls that go on; the
    next one is quiet, and its result keeps the failure."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 1, 90)
    late, good, after = (queue.empty(1, True) for _ in range(3))
    queue.hang(late, 0)
    queue.add(after, late, late)
    queue.fill(good, 1)
    with pytest.raises(probe.Error, match="given up: cores of card 0 wait in program"):
        queue.synchronize()
    queue.synchronize()
    queue.download(late, 0, np.empty(4096, np.uint8))
    assert "given up" in late.failure() and after.failure() == late.failure()
    assert good.failure() is None and queue.lost() == ""


def test_a_loop_that_reads_nothing_is_told(made):
    """The next call says it, once, with no wait; what was made of the result fails, a
    tensor written in place and what is made of that too, and nothing else does."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 1, 95)
    late, weight, after, last, good = (queue.empty(1, True) for _ in range(5))
    queue.fill(weight, 1)
    queue.hang(late, 0)
    queue.add(weight, weight, late)  # an optimizer's step
    until = time.monotonic() + 30
    while not queue.said():
        assert time.monotonic() < until
        queue.fill(good, 1)
        time.sleep(0.01)
    assert "hang() -> " in queue.said()[0] and "given up" in queue.said()[0]
    queue.add(after, weight, good)
    queue.add(after, after, good)
    queue.add(last, after, good)
    queue.wait(queue.last())
    for tensor in (weight, after, last):
        assert tensor.failure() == late.failure() == queue.said()[0]
    assert good.failure() is None and len(queue.said()) == 1


@pytest.mark.parametrize("cards, more", [(1, 0), (1, 10), (1, 20), (2, 0), (2, 10)])
@pytest.mark.parametrize("load", [False, True])
def test_a_run_that_ended_is_told_at_once(made, cards, more, load):
    """A command its cores do not leave, or the load behind a class that left a buffer
    uneven, ends the dispatcher: no event comes, and the wait does not sit out its
    limit; the error names the class, whose own command was done."""
    probe, library, folder = made
    queue = builds.simulated(
        probe, library, folder, cards, 100 + more + 2 * load + cards
    )
    late = queue.empty(1, True)
    if load:
        queue.stuck()
        queue.own(late, 3)
        queue.fill(queue.empty(1, True), 0)  # the device's program comes back
    else:
        queue.hang(late, 1)
    began = time.monotonic()
    # told late by the dispatcher or not: the run's end is what is said, once
    with pytest.raises(probe.Error, match="'s run ended: a load in program") as said:
        queue.synchronize()
    assert time.monotonic() - began < 3
    oldest = "own" if load else "hang"
    assert f"the oldest call not done is {oldest}" in str(said.value)
    if load:  # not the device's, which was to come back
        assert f"in program {probe.OWN};" in str(said.value)
    assert len(queue.said()) == 1 and "'s run ended" in queue.said()[0]
    calls = queue.synchronize, lambda: queue.fill(late, 0), lambda: queue.hold(True)
    for again in calls:
        with pytest.raises(probe.Error, match="'s run ended"):
            again()


def test_a_run_that_ended_is_told_beside_busy_threads(made):
    """The cards' threads never sleep: on one core with them, the thread that waits has
    it back a whole time slice after each time that it gives it away."""
    probe, library, folder = made
    cores = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(cores)})
    try:
        for seed in range(3):  # in some the dispatcher has a last word, told at once
            queue = builds.simulated(probe, library, folder, 2, 104 + seed)
            queue.stuck()
            queue.own(queue.empty(1, True), 3)
            queue.fill(queue.empty(1, True), 0)
            began = time.monotonic()
            with pytest.raises(probe.Error, match="'s run ended"):
                queue.synchronize()
            assert time.monotonic() - began < 2
    finally:
        os.sched_setaffinity(0, cores)


def test_large_transfers_share_the_channel(made):
    """Tensors larger than a piece and, together, than the channel."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 1, 23, bank=16 << 20)
    pages, kept = 10_000, []
    dice = np.random.default_rng(0)
    for _ in range(3):
        data = dice.integers(0, 256, pages * 4096, np.uint8)
        tensor = queue.empty(pages, True)
        queue.upload(tensor, 0, data)
        kept.append((tensor, data))
    for tensor, data in kept:
        got = np.empty_like(data)
        queue.download(tensor, 0, got)
        assert np.array_equal(got, data)


def test_no_room_says_what_is_there(made):
    """The error names the bytes asked and free; the queue goes on."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 1, 24)
    with pytest.raises(probe.OutOfMemory, match="1081344 bytes: 1048576 are free"):
        queue.empty(257, True)
    queue.fill(queue.empty(256, True), 0)
    queue.wait(queue.last())


def test_cards_that_stop_are_named(made):
    """A card's thread ended: what waits ends, later calls raise the cause."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 1, 25)
    tensor = queue.empty(1, True)
    queue.fill(tensor, 0)
    queue.wait(queue.last())
    queue.stop()
    time.sleep(0.2)
    queue.fill(tensor, 0)
    queue.wait(queue.last())
    assert "card 0's queue ended" in queue.lost()
    assert "card 0's queue ended" in tensor.failure()
    with pytest.raises(probe.Error, match="take no more calls"):
        queue.fill(tensor, 0)


def test_a_process_that_is_gone_is_not_written_to(made):
    """The driver's word ends every card's thread, and none answers into the memory."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 2, 26)
    queue.fill(queue.empty(1, True), 0)
    queue.wait(queue.last())
    assert queue.gone()


@pytest.mark.parametrize("cards, seed", [(1, 1), (2, 2), (3, 3), (4, 4)])
def test_exchanges_equal_the_host_reference(made, cards, seed):
    """Random exchanges between every pair of placements (through_host.hpp)."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, cards, 30 + seed, bank=8 << 20)
    assert probe.exchanges(queue, seed, 300, False) == ""  # moved by the kernels
    queue.kernels = []
    assert probe.exchanges(queue, seed, 300, True) == ""  # and by the host, with maps
    for count in (1, 7, 300) if cards > 1 else ():  # a command lists 85 tensors
        assert probe.combines(queue, seed + count, count) == ""
    assert queue.lost() == "" and queue.allocated() == 0


@pytest.mark.parametrize("cards, seed", [(1, 1), (2, 2), (3, 3)])
def test_moves_equal_the_host_reference(made, cards, seed):
    """Random moves, writes, concats and gathers over views (random_calls.hpp)."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, cards, 40 + seed, bank=8 << 20)
    assert probe.moves(queue, seed, 400) == ""
    assert queue.lost() == "" and queue.allocated() == 0


@pytest.mark.parametrize("cards, first", [(1, 100), (2, 110)])
def test_lists_given_again_equal_the_host_reference(made, cards, first):
    """Random calls kept as a list, on other values each time (random_lists.hpp)."""
    probe, library, folder = made
    for seed in range(first, first + 5):
        queue = builds.simulated(probe, library, folder, cards, seed, bank=8 << 20)
        assert probe.lists(queue, seed, 120, 6) == ""
        assert queue.lost() == "" and queue.allocated() == 0


@pytest.mark.parametrize("cards", [1, 2])
@pytest.mark.parametrize("first", [1, 2**32 - 1500])
def test_an_operand_is_read_before_the_rest_is_done(made, cards, first):
    """Each sum names the input that its cores read early (Command::early): call by
    call, by kept plans and as lists (random_early.hpp), while others fill what is
    freed.
    It is read with commands before it under way, and never while one of them still
    writes it, in memory that was another tensor's a moment before too."""
    probe, library, folder = made
    for seed in range(4):
        lists = builds.simulated(
            probe, library, folder, cards, 300 + seed, first, bank=1 << 19
        )
        assert probe.takes(lists, seed, 60, 3, False) == "" and lists.lost() == ""
        early, unwritten = lists.sooner()
        assert early > 100 and unwritten == 0, (early, unwritten)
        queue = builds.simulated(probe, library, folder, cards, 300 + seed, first)
        replay = Replay(probe, queue, seed, live=12, most=8)
        replay.run(1500, bad=[700])
        assert replay.wrong == [] and queue.lost() == ""
        early, unwritten = queue.sooner()
        assert early > 100 and unwritten == 0, (early, unwritten)


@pytest.mark.parametrize("wrong", ["names another operand", "a list forgets"])
def test_an_operand_read_too_early_is_found(made, wrong):
    """The same where the call names its other input, and where a list does not say what
    the named one waits for: pages are read that a command before is still to write."""
    probe, library, folder = made
    queue = builds.simulated(probe, library, folder, 1, 310, bank=1 << 19)
    if wrong == "a list forgets":
        assert probe.takes(queue, 1, 60, 3, True) == ""
    else:
        queue.named = 0
        replay = Replay(probe, queue, 1, live=12, most=8)
        replay.run(1500)
        assert replay.wrong
    early, unwritten = queue.sooner()
    assert early > 20 and unwritten > 5, (early, unwritten)


def test_every_mover_waits_for_the_calls_before():
    """A handler whose movers do not both begin with nn::enter and end with nn::leave
    reads before its operands are written, seldom. Where mover A goes ahead it says so
    (nn::Way) and hands its wait to the reader, which calls it before its first read
    (tests/kernels/api.cpp and movers.cpp see to that); in every other it waits for what
    one that did so owes. A product's takes the arena, prepares and hands its wait on
    (test_threads.py sees to that), and so do both of an attention's (test_grid.py)."""
    folder = Path(__file__).resolve().parents[2] / "src/komorebi_nn/kernels"
    apart = {"clear", "settle", "poison", "send"}  # they read no storage, or wait
    ahead = {"map"}
    seen = set()
    for name in ("local.py", "kernels.py"):
        for made in ast.walk(ast.parse((folder / name).read_text())):
            if not isinstance(made, ast.FunctionDef):
                continue
            for call in ast.walk(made):
                on = {
                    word.arg: getattr(word.value, "value", None)
                    for word in getattr(call, "keywords", [])
                }.get("on", "")
                if not str(on).startswith("mover") or made.name in apart:
                    continue
                source = call.args[0].value
                goes_ahead = made.name in ahead and on == "mover_a"
                prepares = made.name == "product" and on == "mover_a"
                if goes_ahead:
                    assert "return nn::wait_before(movement, command);" in source
                    assert "load,\n                before\n" in source, made.name
                elif prepares:
                    alone = source.index("!nn::alone(movement, left_a)")
                    parts = source.index("nn::bring_a(")
                    early = source.index("return nn::wait_early(movement, command);")
                    waits = source.index("return nn::wait_before(movement, command);")
                    assert alone < parts < early < waits < source.index("nn::leave(")
                elif made.name == "attention":
                    prepares = True
                    assert "return nn::wait_before(movement, command);" in source, on
                    parts = source.index(
                        "nn::bring_" + ("keys(" if on == "mover_a" else "values(")
                    )
                    assert parts < source.index("before\n", parts), on
                    if on == "mover_a":
                        assert source.index("nn::alone(movement, left_a)") < parts
                else:
                    assert "nn::enter(" in source, (made.name, on)
                if made.name in ahead:
                    assert ("nn::Way" in source) == (on == "mover_a"), (made.name, on)
                    assert "nn::leave(" not in source, (made.name, on)
                    continue
                assert "nn::leave(" in source, (made.name, on)
                if on == "mover_a" and not prepares:
                    assert "nn::enter(movement, command, left_a)" in source, made.name
                seen.add((made.name, on))
    assert len(seen) > 20
