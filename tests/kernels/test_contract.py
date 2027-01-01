"""Random matmuls and convolutions of every rank against float64: on the host card (the
planner, the tables and the movers' readers), or on a card with --card."""

import argparse
import json
import sys
import time

import numpy as np
from card import CORES, card_base
from contract_card import (
    PRODUCT,
    Memory,
    draw_conv,
    draw_conv_weight_grad,
    draw_matmul,
    errors,
)

DRAWS = {
    "matmul": draw_matmul,
    "conv": draw_conv,
    "conv_weight_grad": draw_conv_weight_grad,
}


def main(words=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--megabytes", type=int, default=1024)
    parser.add_argument("--dtype", choices=["bf16", "fp32"])
    parser.add_argument("--only", choices=DRAWS)
    parser.add_argument("--card", action="store_true")
    parser.add_argument(
        "--limit", type=float, help="the error allowed, a power of 2; the host's is -20"
    )
    args = parser.parse_args(words)
    rng = np.random.default_rng(args.seed)
    memory = Memory(args.megabytes, card_base() if args.card else 0)
    start, cases, found, failed = time.time(), [], [], {}
    for _ in range(args.cases):
        memory.cores = int(rng.choice([CORES, CORES - 3]))  # of two linked cards: 117
        draw = DRAWS[args.only or str(rng.choice(list(DRAWS), p=[0.4, 0.4, 0.2]))]
        cases.append(draw(memory, rng, dtype=args.dtype))
        if not args.card:  # one after the other, in the same memory
            memory.run_on_host(cases[-1].commands)
            found.append(errors(cases[-1]))
            memory.next = 0
    print(f"{len(cases)} cases in {time.time() - start:.1f} s")
    if args.card:
        _, failed, said = memory.run_on_card([c.commands for c in cases], "random")
        print(said["times"])
        found = [errors(case) for case in cases]
    limit = args.limit if args.limit is not None else 99 if args.card else -20
    bad, worst = 0, {}
    for i, (case, (largest, rms)) in enumerate(zip(cases, found, strict=True)):
        kind, phases = case.said["dtype"], case.said["phases"]
        kind += "" if kind != "bf16" else f" HiFi{phases}" if phases > 1 else " LoFi"
        worst.setdefault(kind, []).append((largest, rms))
        if i in failed or not largest <= 2.0**limit:
            bad += 1
            if bad <= 8:
                print(
                    i,
                    failed.get(i, f"error 2^{np.log2(largest):.1f}"),
                    json.dumps(case.said),
                )
    for kind, both in worst.items():
        top, rms = np.max(both, axis=0)
        with np.errstate(divide="ignore"):
            print(
                f"{kind}: {len(both)} cases, largest 2^{np.log2(top):.2f}, "
                f"rms 2^{np.log2(rms):.2f}"
            )
    print(f"{bad} of {len(cases)} wrong")
    return bool(bad)


def test_products_on_the_host():
    assert not main(["--cases", "200"])


def test_folded_tables():
    """A large image's table says each part that differs once, behind an index."""
    rng = np.random.default_rng(5)
    memory, folded = Memory(1024), {"conv": 0, "grad": 0}
    memory.lib.nn_whole_table(0)
    try:
        for i in range(48):
            dims, grad = int(rng.integers(1, 3)), i % 2 == 1
            draw = draw_conv_weight_grad if grad else draw_conv
            case = draw(memory, rng, dims=dims, dtype="bf16", most=[0, 6000, 110][dims])
            memory.run_on_host(case.commands)
            assert errors(case)[0] <= 2.0**-20, case.said
            memory.next = 0
            folded["grad" if grad else "conv"] += any(
                kernel == PRODUCT and memory.lib.nn_indexed(block)
                for kernel, _, block, _ in case.commands
            )
    finally:
        memory.lib.nn_whole_table(1 << 20)
    assert min(folded.values()) >= 5, folded


def test_one_row_of_tiles_by_a_long_weight():
    """Its cut is a rule's (cut_of_row), on all rows of cores that there are."""
    rng = np.random.default_rng(0)
    memory, seen = Memory(1024), set()
    sizes = [(32, 1024, 1024), (7, 2048, 640), (32, 512, 2048), (1, 3000, 400)]
    for cores, high in ((CORES, 10), (CORES - 3, 8)):
        memory.cores = cores
        for size in sizes * 4:
            case = draw_matmul(memory, rng, dtype="bf16", sizes=size)
            memory.run_on_host(case.commands)
            assert errors(case)[0] <= 2.0**-20, case.said
            memory.next = 0
            for wide, tall, across, down, parts in memory.cuts(case.commands):
                if (wide, tall, across, down * parts) == (6, high, 6, high):
                    seen.add((high, parts))
    assert seen == {(10, 2), (10, 5), (10, 1), (8, 2), (8, 4), (8, 1)}, seen


if __name__ == "__main__":
    sys.exit(main())
