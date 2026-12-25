"""The time of a training step of examples/diffusion.py, for a small and a large model:

    python docs/measure/steps.py --device tt
    python docs/measure/steps.py --device tt --cards 2
    python docs/measure/steps.py --device cuda

Each model runs the example's own step on images that are ready; the time is the median
of 20 steps after 10, each waited for, and that of 20 steps given one after the other."""

import argparse
import copy
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from diffusion import CLASSES, DiT, flow_loss, update  # noqa: E402

MODELS = [(256, 6), (384, 12)]  # width, depth


def main():
    """Prints a line for each model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--cards", type=int, default=1)
    args = parser.parse_args()
    device = args.device
    if device == "tt":
        import komorebi_nn  # noqa: PLC0415

        if args.cards > 1:
            komorebi_nn.mesh(range(args.cards))
    wait = getattr(torch, device).synchronize
    for width, depth in MODELS:
        torch.manual_seed(0)
        images = torch.rand(128, 3, 32, 32).mul(2).sub(1)
        labels = torch.randint(0, CLASSES, (128,))
        model = DiT(width, depth, width // 64).to(device)
        ema = copy.deepcopy(model).requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

        def step(images=images, labels=labels, model=model, ema=ema, opt=optimizer):
            batch, of = images.to(device), labels.to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = flow_loss(model, batch, of)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            update(ema, model, 0.999)

        for _ in range(10):
            step()
        wait()
        each = []
        for _ in range(20):
            began = time.perf_counter()
            step()
            wait()
            each.append(time.perf_counter() - began)
        before = komorebi_nn.counters() if device == "tt" else {}
        began = time.perf_counter()
        for _ in range(20):
            step()
        wait()
        chain = (time.perf_counter() - began) / 20
        size = sum(p.numel() for p in model.parameters()) / 1e6
        line = (
            f"{size:.1f} M parameters: {statistics.median(each) * 1e3:.1f} ms waited "
        )
        line += f"for, {chain * 1e3:.1f} ms in a row"
        if device == "tt":
            after = komorebi_nn.counters()
            sent = (after["exchanged_bytes"] - before["exchanged_bytes"]) / 20
            count = (after["exchanges"] - before["exchanges"]) / 20
            line += f"; {count:.0f} exchanges of {sent / 1e6:.1f} MB in all a step"
        print(line, flush=True)


if __name__ == "__main__":
    main()
