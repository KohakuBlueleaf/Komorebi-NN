"""A product may stand anywhere on the grid, by what the command before it left free:
the same product again and again, behind itself and behind calls on few and on many
cores, must give the same bits each time, and the CPU's values. Ends with 1 when
something is off."""

import argparse
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

BF16 = torch.bfloat16
# Rows, what is summed over, columns: on 1 x 4 cores to nearly all, some with the sum
# split over cores, one that is a batch.
SHAPES = [
    (64, 64, 64),
    (128, 128, 128),
    (64, 256, 256),
    (256, 256, 256),
    (512, 256, 256),
    (256, 512, 512),
    (512, 512, 512),
    (1024, 256, 256),
    (512, 1280, 1280),
    (64, 2048, 64),
    (32, 2048, 256),
    (6, 128, 128, 128),
]


def between(x):
    """Calls that leave other cores free: none, on 1, 4, 16 and all cores."""
    few, rows = x[:32, :32], x[:128, :128]
    wide = torch.ones(512, 1280, device="tt", dtype=BF16)
    return (
        lambda: None,
        lambda: few + 1,
        lambda: F.layer_norm(rows, rows.shape[-1:]),
        lambda: rows + 1,
        lambda: wide + 1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--most", type=float, default=2e-2)
    options = parser.parse_args()
    komorebi_nn.mesh(range(options.cards))
    torch.manual_seed(3)
    calls = between(torch.randn(128, 128, dtype=BF16).to("tt"))
    off = 0
    for *batch, rows, inner, columns in SHAPES:
        for biased in (False, True):
            a = torch.randn(*batch, rows, inner, dtype=BF16)
            b = (torch.randn(columns, inner) / inner**0.5).to(BF16)
            bias = torch.randn(columns, dtype=BF16) if biased else None
            right = F.linear(a.float(), b.float(), bias.float() if biased else None)
            on = [t if t is None else t.to("tt") for t in (a, b, bias)]
            made = []
            for _ in range(3):
                for call in calls:
                    call()
                    made.append(F.linear(*on))
            made = [t.cpu() for t in made]
            other = sum(not torch.equal(t, made[0]) for t in made)
            away = float((made[0].float() - right).norm() / right.norm())
            if other or not away < options.most:
                off += 1
                print(
                    f"{(*batch, rows, inner, columns)}, bias {biased}: {other} of "
                    f"{len(made)} with other bits, {away:.1e} from the CPU's"
                )
    print(f"{2 * len(SHAPES)} products at {3 * len(calls)} turns each, {off} off")
    komorebi_nn.close()
    sys.exit(off > 0)


if __name__ == "__main__":
    main()
