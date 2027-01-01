"""The queue on the cards: random calls against their numpy replay, a bad call among
them, what a call costs. Run it through the machine's card queue."""

import argparse
import contextlib
import ctypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import builds
import komorebi as km
import numpy as np
from komorebi.device import mock
from replay import Replay

from komorebi_nn import session
from komorebi_nn.kernels.kernels import kernels_for
from komorebi_nn.kernels.local import with_rare_steps

HERE = Path(__file__).resolve().parent


def calls_program(number=0):
    """The test's kernels (kernels/calls); `number` tells copies of them apart."""
    page = dict(format="float32", page_bytes=4096, pages=4)
    return km.Program(
        f"calls{number}",
        defines={"CALLS_NUMBER": number},
        ordered=True,
        kernels=HERE / "kernels" / "calls",
        buffers=[
            km.Buffer(0, **page),
            km.Buffer(1, **page),
            km.Buffer(3, "uint32", 4096, 1),
            km.Buffer(16, **page),
        ],
        compute={
            "math_fidelity": "HiFi4",
            "fp32_dest_acc_en": True,
            "unpack_to_dest_mode": dict.fromkeys((0, 1), "UnpackToDestFp32"),
        },
        handlers={
            "fill": 1,
            "add": 2,
            "fail": 3,
            "hang": 4,
            "sum": 5,
            "stamp": 6,
            "take": 8,
        },
    )


def with_calls(opened, copies):
    """`copies` of the test's kernels beside the package's, whose `send` the exchange
    needs, all with one set of compute options."""
    made = [calls_program(n) for n in range(copies)]
    kernels = kernels_for(len(opened.cards))
    own = kernels(session=opened, form="runtime", ordered=True, beside=made[:1])
    made.append(with_rare_steps(own))
    compute = made[-1].compute | made[0].compute
    for program in made:
        program.compute = compute
    return made


@contextlib.contextmanager
def watched(calls, seconds=5.0):
    """Prints where the calls are every `seconds`."""
    over = threading.Event()

    def look():
        while not over.wait(seconds):
            last = calls.last()
            behind = next((n for n in range(64) if calls.done(last - n)), 64)
            print(f"  call {last} given, {behind} not done", flush=True)

    thread = threading.Thread(target=look)
    thread.start()
    try:
        yield
    finally:
        over.set()
        thread.join()


def replay(probe, calls, options):
    """Random calls, one in 1500 bad, against numpy. Whether all were right."""
    test = Replay(probe, calls, options.seed, live=40, most=options.pages)
    began = time.perf_counter()
    given = test.run(options.calls, bad=range(500, options.calls, 1500))
    took = time.perf_counter() - began
    print(
        f"{given} calls on {calls.cards} card(s) in {took:.1f} s: {test.compared} "
        f"tensors compared, {test.failed_seen} failed ones seen, room made "
        f"{test.full} times, wrong {test.wrong[:5]}, lost {calls.lost()!r}"
    )
    test.pairs.clear()
    print(f"bytes still allocated: {calls.allocated()}")
    return not test.wrong and not calls.lost()


def good(calls, tensor):
    """Whether a fill and its download still give the right values."""
    got = np.zeros(1024, np.uint32)
    calls.fill(tensor, 7)
    calls.download(tensor, 0, got.view(np.uint8))
    return bool((got == 7).all()) and tensor.failure() is None


def hangs(calls):
    """Kernels that never end, alone and with calls behind them on the same cores: one
    that looks at its stop word, and one that looks at nothing (deaf). Whether the next
    call was right each time."""
    right = True
    late, other, fresh = (calls.empty(1, True) for _ in range(3))
    for deaf in (0, 1):
        for behind in (0, 6):
            calls.cores = [118]
            began = time.perf_counter()
            calls.hang(late, deaf)
            for word in range(behind):
                calls.fill(other, word)
            calls.wait(calls.last())
            took = time.perf_counter() - began
            print(
                f"hang (deaf {deaf}, {behind} calls behind it): {took:.1f} s, its "
                f"result {late.failure()!r}, theirs {other.failure()!r}, "
                f"lost {calls.lost()!r}"
            )
            if calls.lost():
                return right
            late, other = calls.empty(1, True), calls.empty(1, True)
            right &= (fine := good(calls, fresh))
            print("  the next call right:", fine, flush=True)
    return right


def bulk(calls):
    """Uploads and downloads of large tensors: at what rate. Whether all are equal."""
    dice, right = np.random.default_rng(0), True
    for pages in (1, 256, 4096, 131072):
        data = dice.integers(0, 256, pages * 4096, np.uint8)
        got, tensor = np.zeros_like(data), calls.empty(pages, True)
        rates = []
        for give, host in ((calls.upload, data), (calls.download, got)):
            began = time.perf_counter()
            for _ in range(3):
                give(tensor, 0, host)
            calls.wait(calls.last())
            took = (time.perf_counter() - began) / 3
            rates.append(f"{took * 1e6:.0f} us, {data.nbytes / took / 1e9:.2f} GB/s")
        right &= (equal := np.array_equal(data, got))
        print(f"{data.nbytes} B: up {rates[0]}; down {rates[1]}; equal {equal}")
    return right


def killed(probe, calls, options):
    """Gives calls without end until this process is killed (--die), after `die` s."""
    # another program, not a fork: a fork keeps the driver's files open
    subprocess.Popen(["sh", "-c", f"sleep {options.die}; kill -9 {os.getpid()}"])
    test = Replay(probe, calls, options.seed, live=40, most=options.pages)
    test.run(1 << 60)


def appends(calls):
    """Microseconds the host takes to give a call, the cards idle and not waited for."""
    calls.cores = [1]
    a, b = calls.empty(1, True), calls.empty(1, True)
    for name, give in (
        ("fill", lambda: calls.fill(a, 1)),
        ("add", lambda: calls.add(b, a, a)),
        ("a 256-word block", lambda: calls.sum(b, [1] * 256)),
    ):
        took = []
        for _ in range(50):
            began = time.perf_counter()
            for _ in range(64):
                give()
            took.append((time.perf_counter() - began) / 64 * 1e6)
            calls.wait(calls.last())
        print(f"append of {name}: {np.median(took):.2f} us (worst {max(took):.2f})")


def account(calls, opened, block):
    """Where the time between two calls goes when the second waits for the first, each
    with `block` words: medians on card 0, in microseconds."""
    page = 1024 // 4  # of the status page in words: calls.h's TIMES_AT
    channel = opened.queue[0][0][6]
    words = np.ctypeslib.as_array((ctypes.c_uint32 * 1024).from_address(channel))
    out, got = calls.empty(1, True), np.zeros(1024, np.uint32)
    calls.cores = [1]
    calls.stamp(out, 0, 0, 0, True, block)
    calls.download(out, 0, got.view(np.uint8))
    tile = int(got[0])
    for index in range(1, 127):  # the readings of the clock before and after
        at = tile if index in (1, 126) else 0
        calls.stamp(out, index, at, index // 126, False, block)
    calls.stamp(out, 127, 0, 0, True, block)
    calls.download(out, 0, got.view(np.uint8))
    notes = got[2:258].reshape(128, 2)[10:120].astype(np.int64)
    times = words[page : page + 130 * 4].reshape(130, 4).astype(np.int64)
    (at, cycle, width, own), (later, cycles, _, owns) = times[128:]
    rate = (cycles - cycle) % 2**32 / ((later - at) % 2**32)  # cycles a tick
    x280 = (owns - own) % 2**32 / ((later - at) % 2**32)
    first, last = ((notes[:, i] - cycle) / rate + at for i in (0, 1))
    before, after, taken, ticks = times[10:120].T
    print(
        f"a core at {rate * 50:.0f} MHz, the X280 at {x280 * 50:.0f}, read to "
        f"+-{width / 100:.2f} us; a call with a block of {block} words, after the "
        f"one before it, in us:"
    )
    for name, spent in (
        ("whole", np.diff(before)),
        # a call's end lets the thread take one more entry, until the last is taken
        ("thread: event to submit, taking an entry", (before[1:] - taken[:-1])[:80]),
        ("thread: event to submit, none to take", (before[1:] - taken[:-1])[90:]),
        ("thread: the submit", after - before),
        ("submitted to the core's first instruction", first - after),
        ("the kernel", last - first),
        ("the kernel's end to the event taken", taken - last),
        ("dispatcher: its submit to its acknowledgement", ticks),
    ):
        low, middle, high = np.percentile(spent / 50, (10, 50, 90))
        print(f"| {name}: {middle:.2f} ({low:.2f} to {high:.2f})")


def many(calls, programs):
    """Calls of each of `programs` programs in turn, their results, and what a call
    costs whose program the cores hold, and one whose program they fetch first. Whether
    the results were right."""
    calls.cores = [118]
    taken = [calls.empty(118, True) for _ in range(programs)]
    got, wrong = np.zeros(118 * 1024, np.uint32), 0
    for turn in range(3):
        for number, tensor in enumerate(taken):
            calls.program = number
            calls.fill(tensor, 1000 * turn + number)
        for number, tensor in enumerate(taken):
            calls.download(tensor, 0, got.view(np.uint8))
            wrong += not (got == 1000 * turn + number).all()
    print(f"{programs} programs in one load: {wrong} results wrong")
    for name, step in (("one program", 0), ("another each time", 1)):
        began = time.perf_counter()
        for turn in range(3000):
            calls.program = turn * step % programs
            calls.fill(taken[0], turn)
        calls.wait(calls.last())
        took = (time.perf_counter() - began) / 3000 * 1e6
        print(f"118 cores, a page each, in a chain, {name}: {took:.2f} us a call")
    calls.program = 0
    return wrong == 0


def rates(calls):
    """What Device::rates() says: elements a second of an fp32 add on every core, and
    a link's bytes a second and start, each card writing the next one's memory."""
    for name in ("add", "send") if calls.cards > 1 else ("add",):
        calls.cores = [118 if name == "add" else 1]
        for pages in (1, 1024, 32768):
            a, b = calls.empty(pages, True), calls.empty(pages, True)
            calls.fill(a, 0)
            calls.wait(calls.last())
            turns = 20 if pages > 1024 else 400
            began = time.perf_counter()
            for _ in range(turns):
                calls.add(b, a, a) if name == "add" else calls.send(b, a)
            calls.wait(calls.last())
            took = (time.perf_counter() - began) / turns
            print(
                f"{name} of {pages} pages of 4 KiB: {took * 1e6:.1f} us, "
                f"{pages * 1024 / took:.3g} elements/s, {pages * 4096 / took:.3g} B/s"
            )


def cost(calls, options):
    """Microseconds of a call on the cards, by cores and pages."""
    appends(calls)
    count = options.costs
    for cores in (1, 118):
        calls.cores = [cores]
        spare, taken = calls.empty(1, True), [calls.empty(1, True) for _ in range(8)]
        for name, targets in (("each on the one before", 1), ("apart", 8)):
            began = time.perf_counter()
            for i in range(count):
                calls.fail(taken[i % targets], spare, 0)
            calls.wait(calls.last())
            took = (time.perf_counter() - began) / count * 1e6
            print(f"{cores:3} cores, nothing to do, {name}: {took:5.2f} us a call")
    for words in (1, 32, 128, 256):
        calls.cores, block = [1], [1] * words
        began = time.perf_counter()
        for _ in range(count):
            calls.sum(spare, block)
        calls.wait(calls.last())
        took = (time.perf_counter() - began) / count * 1e6
        print(f"  1 cores, 1 page, a block of {words} words, chained: {took:5.2f} us")
    for cores in (1, 118):
        for pages in (1, 118):
            calls.cores = [cores]
            chain = [calls.empty(pages, True) for _ in range(3)]
            apart = [calls.empty(pages, True) for _ in range(8)]
            for tensor in chain + apart:
                calls.fill(tensor, 0)
            calls.wait(calls.last())
            for name, targets in (("each on the one before", chain), ("apart", apart)):
                began = time.perf_counter()
                for i in range(count):
                    out = targets[i % len(targets)]
                    if name == "apart":
                        calls.fill(out, i)
                    else:
                        calls.add(out, targets[(i + 1) % 3], targets[(i + 2) % 3])
                calls.wait(calls.last())
                took = (time.perf_counter() - began) / count * 1e6
                kind = "fill" if name == "apart" else "add"
                print(
                    f"{cores:3} cores, {pages:3} pages, {kind}, {name}: "
                    f"{took:5.2f} us a call"
                )


def main():
    """What the options name, in one load. 1: something was wrong."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", default="0")
    parser.add_argument("--build", required=True, help="a folder for the native module")
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--pages", type=int, default=24)
    parser.add_argument(
        "--rounds", type=int, default=1, help="of the calls, a seed each"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--arena", type=int, default=0, help="KiB a bank (0: all)")
    parser.add_argument(
        "--costs", type=int, default=0, help="calls a line of the table"
    )
    parser.add_argument("--die", type=float, default=0, help="killed after so long")
    parser.add_argument("--exchanges", type=int, default=0, help="random ones")
    parser.add_argument("--combines", type=int, default=0, help="terms at once")
    parser.add_argument("--moves", type=int, default=0, help="random ones over views")
    parser.add_argument("--hangs", action="store_true")
    parser.add_argument("--bulk", action="store_true")
    parser.add_argument("--deadline", type=float, default=20.0)
    parser.add_argument("--in-flight", type=int, default=32)
    parser.add_argument("--programs", type=int, default=1, help="copies of the test's")
    parser.add_argument("--rates", action="store_true", help="a card's and a link's")
    parser.add_argument("--account", action="store_true", help="of a dependent call")
    options = parser.parse_args()
    if options.account:
        session.THREAD = HERE / "kernels" / "times.c"
    if "KQ_CARDS" not in os.environ and not mock.active():
        sys.exit("on_cards.py opens a card: run it through the card queue")
    cards = [int(card) for card in options.cards.split(",")]
    probe = None if mock.active() else builds.module(options.build)
    own = (
        options.moves or options.exchanges or options.combines
    )  # the device's kernels, not the test's
    start = time.perf_counter()
    with (
        session.Cards(
            (
                session.families
                if own
                else lambda opened: with_calls(opened, options.programs)
            ),
            cards,
            memory=options.arena << 13,
            in_flight=options.in_flight,
            deadline=options.deadline,
            log=lambda line: print(
                f"[{time.perf_counter() - start:6.2f}] {line}"[:300]
            ),
        ) as opened,
        contextlib.ExitStack() as stack,
    ):
        if probe is None:
            return 0
        *kernels, send = opened.kernels()
        calls = probe.on_cards(*opened.queue[:3], send, kernels if own else [])
        stack.callback(calls.close)
        calls.cores = [1, 2, 7, 32, 118]
        right = True
        print(f"open after {time.perf_counter() - start:.1f} s", flush=True)
        if options.die:
            killed(probe, calls, options)
        with watched(calls):
            for _ in range(options.rounds if options.calls else 0):
                right &= replay(probe, calls, options)
                options.seed += 1
        for name in ("exchanges", "combines", "moves"):
            if count := getattr(options, name):
                began = time.perf_counter()
                run = getattr(probe, name)
                more = (True,) if name == "exchanges" else ()  # with partial values
                for seed in range(options.seed, options.seed + options.rounds):
                    if wrong := run(calls, seed, count, *more):
                        right = False
                        break
                took = time.perf_counter() - began
                did = f"{options.rounds} x {count} {name} in {took:.1f} s"
                print(f"{did}: wrong {wrong!r}", flush=True)
        if options.programs > 1:
            right &= many(calls, options.programs)
        if options.rates:
            rates(calls)
        if options.account:
            for words in (0, 122):  # 122: a move's descriptor
                account(calls, opened, words)
        if options.bulk:
            right &= bulk(calls)
        if options.hangs:
            right &= hangs(calls)
        if options.costs:
            cost(calls, options)
    return int(not right)


if __name__ == "__main__":
    np.seterr(all="raise")
    sys.exit(main())
