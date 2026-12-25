"""The time of a training step of examples/diffusion.py, for a small and a large model:

    python docs/measure/steps.py --device tt
    python docs/measure/steps.py --device tt --cards 2
    python docs/measure/steps.py --device cuda
    python docs/measure/steps.py --device tt --steps 6 --batch 32 64 128 256 512
    python docs/measure/steps.py --width 256 --depth 6 --profile [--cards 2]
    python docs/measure/steps.py --width 256 --depth 6 --shares [--batch 4] [--cards 2]

Each model runs the example's own step on images that are ready. The time is the median
of --steps steps after half as many, each waited for, and that of as many given in a
row. Then the parts of a step, each waited for. --profile: komorebi_nn.profile() over
the steps in a row, and nothing else. --shares: of the same, what belongs to the images,
to the parameters, to neither."""

import argparse
import collections
import copy
import itertools
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from diffusion import CLASSES, DiT, flow_loss, update  # noqa: E402

# What a step does once for the parameters, whatever the batch: the operators of the
# gradients' norm, of AdamW and of the averaged weights.
OF_PARAMETERS = ("_foreach_norm", "linalg_vector_norm", "_fused_adamw_", "lerp")


def shares(profile, count, cards):
    """A line: the first card's time by what the work belongs to, ms a step."""
    mine, seconds, late, _ = profile.shares(profile.cards()[0])
    of = {"images": 0.0, "parameters": 0.0, "exchanges": 0.0}
    for command, spent in zip(mine, seconds, strict=True):
        kind = "parameters" if command.operator in OF_PARAMETERS else "images"
        of["exchanges" if command.kernel == "exchange" else kind] += spent
    of["python"] = late
    of["rest"] = profile.seconds - sum(of.values())
    parts = [f"{name} {s * 1e3 / profile.steps:.1f}" for name, s in of.items()]
    return "\t".join(["shares", str(count), str(cards), *parts])


def main():
    """Prints a line for each model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, nargs="+", default=[128])
    parser.add_argument("--width", type=int, nargs="+", default=[256, 384])
    parser.add_argument("--depth", type=int, nargs="+", default=[6, 12])
    parser.add_argument("--profile", action="store_true", help="what the cards do")
    parser.add_argument("--shares", action="store_true", help="and what for")
    args = parser.parse_args()
    models = list(zip(args.width, args.depth, strict=True))
    device = args.device
    if device == "tt":
        import komorebi_nn  # noqa: PLC0415

        if args.cards > 1:
            komorebi_nn.mesh(range(args.cards))
    wait = getattr(torch, device).synchronize
    for (width, depth), count in itertools.product(models, args.batch):
        torch.manual_seed(0)
        images = torch.rand(count, 3, 32, 32).mul(2).sub(1)
        labels = torch.randint(0, CLASSES, (count,))
        model = DiT(width, depth, width // 64).to(device)
        ema = copy.deepcopy(model).requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

        def step(
            done, images=images, labels=labels, model=model, ema=ema, opt=optimizer
        ):
            batch, of = images.to(device), labels.to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = flow_loss(model, batch, of)
            done("forward")
            loss.backward()
            done("backward")
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            done("clip")
            opt.step()
            opt.zero_grad()
            update(ema, model, 0.999)
            done("update")

        def go_on(_):
            pass

        for _ in range(args.steps // 2):
            step(go_on)
        wait()
        if args.profile or args.shares:
            with komorebi_nn.profile(steps=args.steps) as p:
                for _ in range(args.steps):
                    step(go_on)
            print(shares(p, count, args.cards) if args.shares else p, flush=True)
            continue
        each = []
        for _ in range(args.steps):
            began = time.perf_counter()
            step(go_on)
            wait()
            each.append(time.perf_counter() - began)
        before = komorebi_nn.counters() if device == "tt" else {}
        began = time.perf_counter()
        for _ in range(args.steps):
            step(go_on)
        wait()
        chain = (time.perf_counter() - began) / args.steps
        size = sum(p.numel() for p in model.parameters()) / 1e6
        whole = statistics.median(each)
        line = f"{size:.1f} M parameters, {count} images: {whole * 1e3:.1f} ms waited "
        line += f"for, {chain * 1e3:.1f} ms in a row"
        if device == "tt":
            after = komorebi_nn.counters()
            sent = (after["exchanged_bytes"] - before["exchanged_bytes"]) / args.steps
            times = (after["exchanges"] - before["exchanges"]) / args.steps
            line += f"; {times:.0f} exchanges of {sent / 1e6:.1f} MB in all a step"
        print(line, flush=True)
        parts = collections.defaultdict(list)

        def note(part, parts=parts):
            wait()
            parts[part].append(time.perf_counter())

        for _ in range(args.steps):
            note("begin")
            step(note)
        ends = list(parts.items())
        for (_, before), (part, after) in itertools.pairwise(ends):
            took = (b - a for a, b in zip(before, after, strict=True))
            print(f"    {part}: {statistics.median(took) * 1e3:.1f} ms", flush=True)


if __name__ == "__main__":
    main()
