"""Trains a small diffusion transformer on CIFAR-10 from nothing and draws its classes:
python examples/diffusion.py [--device cuda]. It is a rectified flow: the network learns
the velocity from noise to image, and a picture is that velocity followed from noise."""

import argparse
import copy
import math
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
CLASSES = 10


class Cifar(Dataset):
    """CIFAR-10's images in [-1, 1] and their labels, downloaded once into `folder`;
    those for training are flipped at random."""

    def __init__(self, folder, train):
        self.train = train
        files = Path(folder) / "cifar-10-batches-bin"
        if not files.exists():
            files.parent.mkdir(parents=True, exist_ok=True)
            packed = files.parent / "cifar-10-binary.tar.gz"
            torch.hub.download_url_to_file(URL, str(packed))
            with tarfile.open(packed) as tar:
                tar.extractall(files.parent, filter="data")
        names = (
            [f"data_batch_{n}.bin" for n in range(1, 6)]
            if train
            else ["test_batch.bin"]
        )
        rows = np.concatenate([np.fromfile(files / n, np.uint8) for n in names])
        rows = torch.from_numpy(rows.reshape(-1, 1 + 3 * 32 * 32))
        self.labels = rows[:, 0].long()
        self.images = rows[:, 1:].reshape(-1, 3, 32, 32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = self.images[i].float() / 127.5 - 1
        if self.train and torch.rand(()) < 0.5:
            image = image.flip(-1)
        return image, self.labels[i]


class Block(nn.Module):
    """Attention and an MLP, each scaled, shifted and gated by the condition."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )
        self.condition = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)

    def attention(self, x):
        """Every token looks at every token."""
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.out(x.transpose(1, 2).reshape(b, n, c))

    def forward(self, x, c):
        """The tokens `x` under the condition `c`."""
        a, b, g, d, e, h = self.condition(F.silu(c))[:, None].chunk(6, dim=-1)
        x = x + g * self.attention(self.norm1(x) * (1 + a) + b)
        return x + h * self.mlp(self.norm2(x) * (1 + d) + e)


def places(side, width):
    """A row for each patch of a square: sines and cosines of its two coordinates."""
    waves = torch.exp(torch.arange(width // 4) * (-math.log(10000) / (width // 4)))
    angles = torch.arange(side)[:, None] * waves
    line = torch.cat([angles.sin(), angles.cos()], dim=-1)
    down, across = line[:, None].expand(-1, side, -1), line.expand(side, -1, -1)
    return torch.cat([down, across], dim=-1).flatten(0, 1)


class DiT(nn.Module):
    """The velocity of noisy images at times in [0, 1], for labels (CLASSES: none)."""

    def __init__(self, width=256, depth=6, heads=4, patch=2, size=32):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv2d(3, width, patch, stride=patch)
        self.place = nn.Parameter(places(size // patch, width))
        self.time = nn.Sequential(
            nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.label = nn.Embedding(CLASSES + 1, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.condition = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, 3 * patch * patch)
        for layer in (self.condition, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, labels):
        """The velocity at `x`."""
        b, _, h, w = x.shape
        waves = torch.exp(torch.arange(128, device=x.device) * (-math.log(10000) / 128))
        angles = 1000 * t[:, None] * waves
        c = self.time(torch.cat([angles.cos(), angles.sin()], dim=-1)) + self.label(
            labels
        )
        x = self.embed(x).flatten(2).transpose(1, 2) + self.place
        for block in self.blocks:
            x = block(x, c)
        scale, shift = self.condition(F.silu(c))[:, None].chunk(2, dim=-1)
        x = self.out(self.norm(x) * (1 + scale) + shift)
        x = x.view(b, h // self.patch, w // self.patch, 3, self.patch, self.patch)
        return x.permute(0, 3, 1, 4, 2, 5).reshape(b, 3, h, w)


def flow_loss(model, images, labels):
    """The mean square error of the velocity at random times between noise and image."""
    t = torch.sigmoid(torch.randn(len(images), device=images.device))
    noise = torch.randn_like(images)
    noisy = torch.lerp(noise, images, t[:, None, None, None])
    return F.mse_loss(model(noisy, t, labels).float(), images - noise)


@torch.no_grad()
def sample(model, x, labels, steps=50, guidance=2.5):
    """Pictures of `labels` from noise `x`, led away from those without a label."""
    both = torch.cat([labels, torch.full_like(labels, CLASSES)])
    for i in range(steps):
        t = torch.full((len(both),), i / steps, device=x.device)
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            v, free = model(torch.cat([x, x]), t, both).float().chunk(2)
        x = x + (free + guidance * (v - free)) / steps
    return x.clamp(-1, 1)


@torch.no_grad()
def update(ema, model, decay):
    """Moves the averaged weights towards the model's."""
    ours, theirs = list(ema.parameters()), list(model.parameters())
    torch._foreach_lerp_(ours, theirs, 1 - decay)


def save_grid(images, path, columns):
    """Writes the images as one PNG, `columns` in a row."""
    n, c, h, w = images.shape
    grid = images.view(n // columns, columns, c, h, w).permute(0, 3, 1, 4, 2)
    grid = grid.reshape(n // columns * h, columns * w, c)
    Image.fromarray(((grid + 1) * 127.5).round().byte().cpu().numpy()).save(path)


@torch.no_grad()
def evaluate(model, loader, device):
    """The mean loss over the held-out images."""
    losses = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            losses.append(flow_loss(model, images, labels))
    return torch.stack(losses).mean().item()


def main():
    """Trains, and every --every steps reports, saves and draws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, default=Path("diffusion"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--every", type=int, default=200)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--resume", type=Path, help="a checkpoint to go on from")
    args = parser.parse_args()
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    load = {"batch_size": args.batch, "num_workers": 4, "pin_memory": True}
    images = DataLoader(
        Cifar(args.data, True),
        shuffle=True,
        drop_last=True,
        persistent_workers=True,
        **load,
    )
    held_out = DataLoader(Cifar(args.data, False), **load)
    model = DiT(args.width, args.depth, args.width // 64).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: min(1, (n + 1) / 100))
    parts = {"model": model, "ema": ema, "optimizer": optimizer, "warm": warm}
    step = 0
    if args.resume:
        saved = torch.load(args.resume, map_location=device)
        step = saved.pop("step")
        for name, state in saved.items():
            parts[name].load_state_dict(state)
    print(
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters",
        flush=True,
    )

    losses, began = [], time.perf_counter()
    while step < args.steps:
        for batch, labels in images:
            batch = batch.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            labels = labels.masked_fill(
                torch.rand(len(labels), device=device) < 0.1, CLASSES
            )
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = flow_loss(model, batch, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            warm.step()
            update(ema, model, min(0.999, (step + 1) / (step + 10)))
            losses.append(loss.detach())
            step += 1
            if step % args.every == 0 or step == args.steps:
                mean = torch.stack(losses).mean().item()
                each = (time.perf_counter() - began) / len(losses)
                held = evaluate(ema, held_out, device)
                print(f"step {step}: loss {mean:.4f}, held out {held:.4f}", end=", ")
                print(f"{each:.3f} s a step", flush=True)
                state = {name: part.state_dict() for name, part in parts.items()}
                torch.save({"step": step, **state}, args.out / "last.pt")
                classes = torch.arange(CLASSES, device=device).repeat(8)
                noise = torch.randn(len(classes), 3, 32, 32, device=device)
                pictures = sample(ema, noise, classes)
                save_grid(pictures, args.out / f"{step:06}.png", CLASSES)
                losses, began = [], time.perf_counter()
            if step == args.steps:
                break


if __name__ == "__main__":
    main()
