"""The same training on two devices: examples/diffusion.py's model from one seed, its
batches, noise and times drawn on the CPU, so that every device sees the same numbers.

    python docs/measure/losses.py --device cuda --out losses/v100
    python docs/measure/losses.py --device tt --out losses/card --seconds 80

Writes the loss of every step to OUT/loss.txt and the held-out loss to OUT/held.txt.
With --seconds it saves, stops after so long and exits 75: run it again to go on."""

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from diffusion import CLASSES, Cifar, DiT, sample, save_grid, update  # noqa: E402


class Batches(Dataset):
    """Item n is the n-th batch, whole: images, labels, noise and times."""

    def __init__(self, data, first, last, seed):
        self.data, self.first, self.last, self.seed = data, first, last, seed

    def __len__(self):
        return self.last - self.first

    def __getitem__(self, i):
        n = self.first + i
        dice = torch.Generator().manual_seed(self.seed + n)
        if self.data.train:
            at = torch.randint(0, len(self.data), (128,), generator=dice)
        else:
            at = torch.arange(n * 250, n * 250 + 250)
        images = self.data.images[at].float() / 127.5 - 1
        labels = self.data.labels[at].clone()
        if self.data.train:
            flip = torch.rand(128, generator=dice) < 0.5
            images[flip] = images[flip].flip(-1)
            labels[torch.rand(128, generator=dice) < 0.1] = CLASSES
        noise = torch.randn(images.shape, generator=dice)
        return (
            images,
            labels,
            noise,
            torch.sigmoid(torch.randn(len(at), generator=dice)),
        )


def feed(data, first, last, seed):
    """The batches first to last - 1."""
    batches = Batches(data, first, last, seed)
    return DataLoader(batches, batch_size=None, num_workers=4, pin_memory=True)


def loss_of(model, batch, device):
    """The example's loss, of numbers that are given."""
    images, labels, noise, t = (x.to(device, non_blocking=True) for x in batch)
    with torch.autocast(device, dtype=torch.bfloat16):
        noisy = torch.lerp(noise, images, t[:, None, None, None])
        return F.mse_loss(model(noisy, t, labels).float(), images - noise)


def main():
    """Trains, or goes on from OUT/last.pt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    began, device = time.time(), args.device
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = DiT().to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    warm = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: min(1, (n + 1) / 200))
    parts = {"model": model, "ema": ema, "optimizer": optimizer, "warm": warm}
    step, last = 0, args.out / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device)
        step = saved.pop("step")
        for name, state in saved.items():
            parts[name].load_state_dict(state)
    losses, first = [], step

    def keep():
        with open(args.out / "loss.txt", "a") as out:
            for i, loss in enumerate(torch.stack(losses).tolist()):
                out.write(f"{first + i} {loss:.6f}\n")
        state = {name: part.state_dict() for name, part in parts.items()}
        torch.save({"step": step, **state}, last)

    for batch in feed(Cifar(args.data, True), step, args.steps, 10**6):
        loss = loss_of(model, batch, device)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        warm.step()
        step += 1
        update(ema, model, min(0.999, step / (step + 9)))
        losses.append(loss.detach())
        if step % 50 == 0:
            loss.item()  # so that the clock below is the device's
        if step < args.steps and time.time() - began > args.seconds:
            keep()
            sys.exit(75)
    keep()
    with torch.no_grad():
        test = feed(Cifar(args.data, False), 0, 40, 10**9)
        held = torch.stack([loss_of(model, b, device) for b in test]).mean().item()
    (args.out / "held.txt").write_text(f"{step} {held:.5f}\n")
    noise = torch.randn(80, 3, 32, 32, generator=torch.Generator().manual_seed(7))
    classes = torch.arange(CLASSES).repeat(8).to(device)
    save_grid(
        sample(ema, noise.to(device), classes), args.out / "pictures.png", CLASSES
    )
    print(f"step {step}: held-out loss {held:.5f}")


if __name__ == "__main__":
    main()
