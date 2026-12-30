"""Whether whole models get the same gradients from several cards as from one: the
language model and the ViT of examples/ and a small net with a group norm, under
autocast, and a ResNet-18 in fp32, for in bf16 its gradients are rounding on any device.
One backward pass each, with the settings a user has; every parameter by name. Ends with
1 when one is off. Needs the cards: the host device takes many minutes."""

import argparse
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "examples"), str(ROOT / "docs" / "measure")]
from classifier import ViT  # noqa: E402
from language import Language  # noqa: E402
from models import resnet18  # noqa: E402

LETTERS, CONTEXT = 118, 256
MOST = 3e-2  # of a gradient's norm


def group_norm_net():
    return nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.GroupNorm(8, 64),
        nn.SiLU(),
        nn.Conv2d(64, 10, 3, padding=1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


MODELS = {  # what makes it, whether it reads text, and whether under autocast
    "language": (lambda: Language(LETTERS, CONTEXT, 256, 6, 0.0), True, True),
    "ViT": (lambda: ViT(256, 6, 0.0), False, True),
    "group norm net": (group_norm_net, False, True),
    "ResNet-18, fp32": (resnet18, False, False),
}


def batches():
    """Images and text, each with its labels: always the same."""
    torch.manual_seed(0)
    text = torch.randint(0, LETTERS, (64, CONTEXT + 1))
    images = torch.rand(128, 3, 32, 32), torch.randint(0, 10, (128,))
    return images, (text[:, :-1], text[:, 1:])


def backward(name, batch):
    """A model, always the same one, after one backward pass, and its loss."""
    make, reads, autocast = MODELS[name]
    torch.manual_seed(1)
    model = make().to("tt")
    x, labels = (t.to("tt") for t in batch[reads])
    with torch.autocast("tt", dtype=torch.bfloat16, enabled=autocast):
        y = model(x).float()
        loss = F.cross_entropy(y.flatten(0, -2), labels.flatten())
    loss.backward()
    return model, loss


def gradients(name, batch):
    """The loss of a model and its gradients by name."""
    model, loss = backward(name, batch)
    found = {n: p.grad.float().cpu().numpy() for n, p in model.named_parameters()}
    return loss.item(), found


def on(cards, names):
    """gradients() of the models on so many cards."""
    batch = batches()
    komorebi_nn.mesh(range(cards))
    try:
        return {name: gradients(name, batch) for name in names}
    finally:
        komorebi_nn.close()


def away(got, right):
    got, right = torch.from_numpy(got), torch.from_numpy(right)
    if not got.isfinite().all():
        return float("inf")
    return float((got - right).norm() / right.norm().clamp_min(1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=2)
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=MODELS)
    options = parser.parse_args()
    made = []
    spawn = multiprocessing.get_context("spawn")
    for cards in (1, options.cards):  # a process that opened one card opens no two
        with ProcessPoolExecutor(1, spawn) as process:  # waited for, never ended
            made.append(process.submit(on, cards, options.models).result())
    off = 0
    for name in options.models:
        (loss, right), (other, got) = (each[name] for each in made)
        errors = {n: away(got[n], g) for n, g in right.items()}
        wrong = [n for n, error in errors.items() if not error < MOST]
        off += len(wrong)
        worst = max(errors, key=errors.get)
        print(
            f"{name}: loss {loss:.4f} and {other:.4f}, {len(wrong)} of {len(errors)} "
            f"gradients off, the furthest {errors[worst]:.1e} ({worst})"
        )
        for n in wrong[:5]:
            print(f"  {n} {list(right[n].shape)}: {errors[n]:.1e}")
    return off > 0


if __name__ == "__main__":
    sys.exit(main())
