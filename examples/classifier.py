"""Trains a small vision transformer to tell CIFAR-10's ten classes apart:
python examples/classifier.py [--device cuda] [--resume classifier/last.pt]
With KOMOREBI_NN_CARDS=2 in the environment the same script trains on two cards."""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusion import CLASSES, Cifar
from torch import nn
from torch.utils.data import DataLoader


class Block(nn.Module):
    """Attention and an MLP."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        """The tokens `x` after the block."""
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, n, c)))
        return x + self.drop(self.mlp(self.norm2(x)))


class ViT(nn.Module):
    """Patches, blocks, the mean of the tokens, a linear head."""

    def __init__(self, width, depth, dropout, patch=4, size=32):
        super().__init__()
        self.embed = nn.Conv2d(3, width, patch, stride=patch)
        self.place = nn.Parameter(torch.randn(1, (size // patch) ** 2, width) * 0.02)
        blocks = [Block(width, width // 64, dropout) for _ in range(depth)]
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, CLASSES)

    def forward(self, x):
        """A score for each class."""
        x = self.embed(x).flatten(2).transpose(1, 2) + self.place
        return self.head(self.norm(self.blocks(x)).mean(1))


@torch.no_grad()
def evaluate(model, loader, device):
    """The mean loss and the share of right answers over the held-out images."""
    model.eval()
    loss = right = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            scores = model(images)
        loss += F.cross_entropy(scores.float(), labels, reduction="sum")
        right += (scores.argmax(1) == labels).sum()
    model.train()
    count = len(loader.dataset)
    return loss.item() / count, right.item() / count


def main():
    """Trains, and after every epoch evaluates and saves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, default=Path("classifier"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", type=Path, help="a checkpoint to go on from")
    args = parser.parse_args()
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    load = {"batch_size": args.batch, "num_workers": 4, "pin_memory": True}
    images = DataLoader(Cifar(args.data, True), shuffle=True, drop_last=True, **load)
    held_out = DataLoader(Cifar(args.data, False), **load)
    model = ViT(args.width, args.depth, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(images)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda n: min((n + 1) / 200, 0.5 + 0.5 * math.cos(math.pi * n / steps)),
    )
    parts = {"model": model, "optimizer": optimizer, "schedule": schedule}
    first = 0
    if args.resume:
        saved = torch.load(args.resume, map_location=device)
        first = saved.pop("epoch")
        for name, state in saved.items():
            parts[name].load_state_dict(state)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")

    for epoch in range(first, args.epochs):
        losses, began = [], time.perf_counter()
        for batch, labels in images:
            batch = batch.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = F.cross_entropy(model(batch), labels, label_smoothing=0.1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            schedule.step()
            losses.append(loss.detach())
        mean = torch.stack(losses).mean().item()
        each = (time.perf_counter() - began) / len(losses)
        held, right = evaluate(model, held_out, device)
        print(f"epoch {epoch + 1}: loss {mean:.4f}, held out {held:.4f}", end=", ")
        print(f"{100 * right:.1f} % right, {1000 * each:.0f} ms a step", flush=True)
        state = {name: part.state_dict() for name, part in parts.items()}
        torch.save({"epoch": epoch + 1, **state}, args.out / "last.pt")


if __name__ == "__main__":
    main()
