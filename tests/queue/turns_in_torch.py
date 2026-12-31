"""Small commands take turns over the grid: maps, moves and reductions on 1 to 60 cores,
given again and again between products, attention, norms and maps on all cores, eagerly
and from kept calls, must give the same bits at each place, and the CPU's values. Ends
with 1 when something is off, or when a kernel was not seen at many places."""

import argparse
import contextlib
import os
import sys

import torch
import torch.nn.functional as F

import komorebi_nn
from komorebi_nn import _C

BF16 = torch.bfloat16
PAGES = (1, 2, 4, 16, 30, 60)
CALLS = {
    "neg": lambda x, y: x.neg(),
    "lerp": lambda x, y: x * 0.3 + y * 0.7,
    "exp": lambda x, y: x.exp(),
    "cast": lambda x, y: x.float(),
    "sum of all": lambda x, y: x.sum(),
    "sum down": lambda x, y: x.sum(0),
    "sum along": lambda x, y: x.sum(-1),
    "largest": lambda x, y: x.amax(-1),
    "transposed": lambda x, y: x.t() + 0,
    "cat": lambda x, y: torch.cat([x, y]),
    "cat along": lambda x, y: torch.cat([x[:, :-8], y], 1),
    "repeat": lambda x, y: x.repeat(2, 1),
    "part": lambda x, y: x[3:, 5:].clone(),
    "roll": lambda x, y: x.roll(7, -1),
    "written in place": lambda x, y: x.clone().mul_(2).add_(y),
}
MOVED = ("map", "reduce", "concat", "write")  # as the profile names those that move


def between():
    """Calls that leave the grid otherwise: none, a product, attention, a norm, map."""
    x = torch.randn(128, 128, dtype=BF16).to("tt")
    wide = torch.randn(512, 1280, dtype=BF16).to("tt")
    q = torch.randn(1, 4, 128, 64, dtype=BF16).to("tt")
    return (
        lambda: None,
        lambda: x @ x,
        lambda: F.scaled_dot_product_attention(q, q, q),
        lambda: F.layer_norm(x, x.shape[-1:]),
        lambda: wide + 1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--least", type=int, default=20, help="first cores a kernel")
    parser.add_argument("--most", type=float, default=2e-2)
    options = parser.parse_args()
    live = os.environ.get("KOMOREBI_NN_DEVICE", "cards") == "cards"
    if options.cards > 1:
        komorebi_nn.mesh(range(options.cards))
    torch.manual_seed(3)
    others = between()
    large = torch.zeros(6144 if live else 32, 6144, device="tt", dtype=BF16)
    pairs = {
        n: [torch.randn(32, 32 * n, dtype=BF16).to("tt") for _ in range(2)]
        for n in PAGES
    }
    made = {}
    seen = komorebi_nn.profile() if live else contextlib.nullcontext()
    with seen as profile:
        for mode in ("off", "on"):
            _C.keep_calls(mode)
            for turn in range(options.rounds):
                for n, on in pairs.items():
                    # The card is behind, so that they stand in line; what is let go
                    # here would be the next one's memory, and that one would wait.
                    held = [large @ large.t()]
                    for at, (name, call) in enumerate(CALLS.items()):
                        held.append(others[(turn + at) % len(others)]())
                        made.setdefault((name, n), []).append(call(*on))
                    del held
    off = 0
    for (name, n), results in made.items():
        results = [t.cpu() for t in results]
        right = CALLS[name](*(t.cpu().float() for t in pairs[n]))
        other = sum(not torch.equal(t, results[0]) for t in results)
        away = float((results[0].float() - right).norm() / right.norm())
        if other or not away < options.most:
            off += 1
            print(
                f"{name}, {n} pages: {other} of {len(results)} with other bits, "
                f"{away:.1e} from the CPU's"
            )
    print(f"{len(made)} calls at {2 * options.rounds} turns each, {off} off")
    if live:
        places = {}
        for command in profile.commands:
            if command.cores <= 60:
                places.setdefault(command.kernel, set()).add(command.first_core)
        print({kernel: len(firsts) for kernel, firsts in places.items()})
        off += any(len(places.get(name, ())) < options.least for name in MOVED)
    komorebi_nn.close()
    sys.exit(off > 0)


if __name__ == "__main__":
    main()
