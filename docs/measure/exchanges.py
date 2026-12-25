"""Which operators of a training step of examples/diffusion.py exchange numbers between
two cards, and how many bytes in all:

    KOMOREBI_NN_CARDS=2 python docs/measure/exchanges.py [--width 256] [--depth 6]

The bridge decides this from the shapes, so it needs no card: with
KOMOREBI_NN_DEVICE=host the calls run on the host reference."""

import argparse
import collections
import copy
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import komorebi_nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from diffusion import CLASSES, DiT, flow_loss, update  # noqa: E402


class Watch(TorchDispatchMode):
    """Adds up what each operator's call exchanged."""

    def __init__(self):
        super().__init__()
        self.stage, self.seen = "", collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        before = komorebi_nn.counters()
        out = func(*args, **(kwargs or {}))
        after = komorebi_nn.counters()
        count = after["exchanges"] - before["exchanges"]
        if count:
            shapes = [
                " x ".join(map(str, x.shape)) + f" {str(x.dtype)[6:]}"
                for x in args
                if isinstance(x, torch.Tensor)
            ]
            key = self.stage, f"{func.overloadpacket.__name__} of {', '.join(shapes)}"
            self.seen[(*key, "exchanges")] += count
            sent = after["exchanged_bytes"] - before["exchanged_bytes"]
            self.seen[(*key, "bytes")] += sent
        return out


def main():
    """Prints a line for each stage and operator of the third step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    args = parser.parse_args()
    torch.manual_seed(0)
    images = torch.rand(128, 3, 32, 32).mul(2).sub(1)
    labels = torch.randint(0, CLASSES, (128,))
    model = DiT(args.width, args.depth, args.width // 64).to("tt")
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    for _ in range(3):
        watch = Watch()
        with watch:
            watch.stage = "forward"
            with torch.autocast("tt", dtype=torch.bfloat16):
                loss = flow_loss(model, images.to("tt"), labels.to("tt"))
            watch.stage = "backward"
            loss.backward()
            watch.stage = "clip"
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            watch.stage = "update"
            optimizer.step()
            optimizer.zero_grad()
            update(ema, model, 0.999)
    for stage, name, what in sorted(watch.seen):
        if what == "bytes":
            count, sent = (watch.seen[stage, name, k] for k in ("exchanges", "bytes"))
            print(f"{stage}: {name}: {count} exchanges, {sent / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
