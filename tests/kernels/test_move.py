"""Random moves, exact against numpy: on the host in the reader's own code, or with
--card in one job on a card."""

import argparse
import sys
import time
from collections import Counter

import numpy as np
from card import BLOCKS, CORES, PAGES, Memory, Tensor, card_base
from move_cases import case_of, image_of_a_product


def way_of(block):
    """The `way` of a command's nn::Blocks: whole, or packed, where it comes behind both
    sides, whose spans are as many as each says."""
    if len(block) == 1024:
        return block[281]
    at = 0
    for _ in range(2):
        at += 60 + 12 * int.from_bytes(block[at + 56 : at + 58], "little")
    return block[at + 17]


def draw(args, memory):
    """The cases that fit the memory, each with its commands; a known one first."""
    known = image_of_a_product(memory)
    cases = [(known, memory.plan(known.plan, known.words))]
    for i in range(args.cases):
        rng, start = np.random.default_rng((args.seed, i)), memory.next
        case = case_of(rng, memory, args.most)
        if case is not None:
            try:
                cases.append((case, memory.plan(case.plan, case.words, *case.more)))
                continue
            except MemoryError:
                pass
        memory.next = start
    return cases


def in_a_row(memory, calls, failed):
    """The calls that are one move of whole pages, up to seven one after another."""
    single = [i for i, call in enumerate(calls) if [c[0] for c in call] == [PAGES]]
    for at in range(0, len(single), 7):
        some = single[at : at + 1 + at % 7]
        for few in (some, single[at + len(some) : at + 7]):
            try:
                if few:
                    memory.run_pages([calls[i][0] for i in few])
            except RuntimeError as error:
                failed.update((i, str(error)) for i in few)


def taken_too_far():
    """The moves past 2^31 elements of rows that the planner does not refuse."""
    memory, lies = Memory(8), []
    small = Tensor(memory, "bf16", (4, 1024), False)
    huge = Tensor(memory, "bf16", (1,), False)
    huge.shape = (3, 1 << 30)  # its elements are never touched
    step = [1 << 30, 1]
    for offset in (0, 1 << 30):
        view = huge.words([2, 1024], step, offset)
        part = small.words([2, 1024], [1024, 1], 0)
        for what, words in (("source", view + part), ("target", part + view)):
            try:
                memory.plan("nn_plan_move", words)
                refused = False
            except ValueError as error:
                refused = f"of its {what}" in str(error)
            if refused != (offset != 0):
                lies.append((what, offset))
    return lies


def main(words=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cores", type=int, default=CORES)
    parser.add_argument("--banks", type=int, default=8)
    parser.add_argument("--most", type=int, default=3000, help="elements of a tensor")
    parser.add_argument("--megabytes", type=int, default=1024)
    parser.add_argument("--card", action="store_true")
    args = parser.parse_args(words)
    began = time.time()
    base = card_base() if args.card else 4096
    memory = Memory(args.megabytes, base, args.cores, args.banks)
    cases = draw(args, memory)
    drawn, failed = time.time(), {}
    calls = [commands for _, commands in cases]
    if args.card:
        _, failed = memory.run_on_card(calls, "move")
    else:
        for i, commands in enumerate(calls):
            try:
                if [kernel for kernel, *_ in commands] != [PAGES]:
                    memory.run_on_host(commands)
            except RuntimeError as error:
                failed[i] = str(error)
        in_a_row(memory, calls, failed)
    ran, wrong, ways = Counter(), Counter(), Counter()
    done = time.time()
    for i, (case, commands) in enumerate(cases):
        kind = case.told.split()[0]
        ran[kind] += 1
        for kernel, _, block in commands:
            if kernel in BLOCKS:
                ways["blocks, way " + str(way_of(block))] += 1
                continue
            if kernel == PAGES:
                ways["pages"] += 1
                ways["pages' parts"] += block[0]
                continue
            ways["copy"] += 1
            ways["divided"] += block[15]
            ways["keep"] += block[83]
        same = case.out.load().tobytes() == np.ascontiguousarray(case.want).tobytes()
        if i in failed or not same:
            wrong[kind] += 1
            if sum(wrong.values()) <= 12:
                shown = [command[:2] for command in commands]
                print(f"case {i}: {case.told}: {failed.get(i, 'differs')} {shown}")
    ended = time.time()
    print(
        f"drawn {drawn - began:.1f} s, ran {done - drawn:.1f},"
        f" compared {ended - done:.1f}"
    )
    print(f"ran {dict(ran)}, commands {dict(ways)}, wrong {dict(wrong)}")
    print(
        "blocks' reads, bytes, writes, bytes, runs, turns, tagged, adds: "
        f"{memory.asked}"
    )
    far = taken_too_far()
    print(f"past 2^31 elements, wrong {far}")
    return bool(wrong or far)


def test_moves_on_the_host():
    assert not main(["--cases", "1500"])


if __name__ == "__main__":
    sys.exit(main())
