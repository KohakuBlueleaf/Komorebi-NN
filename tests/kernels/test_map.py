"""Random maps: the inputs' way to the outputs, on the host in the reader's own code or
with --card; --steps whole programs, exact; --ops each operation against float64."""

import argparse
import sys

import numpy as np
from card import CORES, Memory, card_base
from map_cases import of_steps, passed_through, turned
from map_ops import draw_ops, judge


def draw(args, memory, case_of):
    """The cases that fit the memory, each with its commands."""
    cases = []
    for i in range(args.cases):
        rng, start = np.random.default_rng((args.seed, i)), memory.next
        try:
            case = case_of(rng, memory, args.most)
            cases.append((case, memory.plan(case.plan, case.words, *case.more)))
        except MemoryError:
            memory.next = start
    return cases


def operations(args, memory):
    """Every operation on a card, a line each; the operations out of their bounds."""
    cases = draw_ops(np.random.default_rng(args.seed), memory)
    calls = [memory.plan(c.plan, c.words, *c.more) for _, c in cases]
    times, failed = memory.run_on_card(calls, "map")
    wrong = 0
    for i, (label, case) in enumerate(cases):
        if i in failed:
            print(f"{label:14} {failed[i]}")
            wrong += 1
            continue
        most, middle, bad, shown = judge(label, case)
        line = f"{label:14} {times[i][0]:7.1f} us, largest {most:9.1f} u,"
        print(f"{line} median {middle:5.2f} u, outside {bad}", *shown[:5], sep="\n    ")
        wrong += bad != 0 or bool(shown)
    print(f"ran {len(cases)} operations, {wrong} with elements outside their bounds")
    return bool(wrong)


def main(words=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cores", type=int, default=CORES)
    parser.add_argument("--banks", type=int, default=8)
    parser.add_argument("--most", type=int, default=3000, help="elements of a tensor")
    parser.add_argument("--megabytes", type=int, default=1024)
    parser.add_argument("--card", action="store_true")
    parser.add_argument("--ops", action="store_true", help="each operation, on a card")
    parser.add_argument("--steps", action="store_true", help="programs, on a card")
    parser.add_argument("--turns", action="store_true", help="turn_pairs, on a card")
    args = parser.parse_args(words)
    on_card = args.card or args.ops or args.steps or args.turns
    base = card_base() if on_card else 4096
    memory = Memory(args.megabytes, base, args.cores, args.banks)
    if args.ops:
        return operations(args, memory)
    # a program of steps needs a card's math
    case_of = of_steps if args.steps else turned if args.turns else passed_through
    cases = draw(args, memory, case_of)
    calls, failed = [commands for _, commands in cases], {}
    if on_card:
        _, failed = memory.run_on_card(calls, "map")
    else:
        for i, commands in enumerate(calls):
            try:
                memory.run_on_host(commands)
            except RuntimeError as error:
                failed[i] = str(error)
    wrong = 0
    for i, (case, commands) in enumerate(cases):
        bad = [
            k
            for k, (out, want) in enumerate(case.outputs)
            if out.load().tobytes() != want.tobytes()
        ]
        if i in failed or bad:
            wrong += 1
            if wrong <= 8:
                shown = [command[:2] for command in commands]
                print(f"case {i}: {case.told}: {failed.get(i, bad)} {shown}")
    commands = sum(len(call) for call in calls)
    print(f"ran {len(cases)} cases, {commands} commands, wrong {wrong}")
    return bool(wrong)


def test_maps_on_the_host():
    assert not main(["--cases", "1000"])


def test_a_core_of_many_pages():
    """One core walks more pages than it keeps."""
    assert not main(["--cases", "300", "--cores", "1", "--most", "100000"])


if __name__ == "__main__":
    sys.exit(main())
