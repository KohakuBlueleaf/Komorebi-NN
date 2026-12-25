"""Trains a small language model, a character a token, on the text of Python's own
manual, which ships with Python, and lets it write:
python examples/language.py [--device cuda] [--resume language/last.pt]
With KOMOREBI_NN_CARDS=2 in the environment the same script trains on two cards."""

import argparse
import math
import time
from pathlib import Path
from pydoc_data import topics

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    """Attention to what came before, and an MLP."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        """The tokens `x` after the block."""
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(c, dim=-1)
        q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        dropout = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
        x = x + F.dropout(self.out(a.transpose(1, 2).reshape(b, n, c)), dropout)
        return x + self.mlp(self.norm2(x))


class Language(nn.Module):
    """Scores for the next character after each of up to `context` characters."""

    def __init__(self, letters, context, width, depth, dropout):
        super().__init__()
        self.context = context
        self.embed = nn.Embedding(letters, width)
        self.place = nn.Embedding(context, width)
        self.drop = nn.Dropout(dropout)
        blocks = [Block(width, width // 64, dropout) for _ in range(depth)]
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, letters, bias=False)
        self.head.weight = self.embed.weight
        for name, weight in self.named_parameters():
            if weight.dim() == 2:
                last = name.endswith(("out.weight", "mlp.2.weight"))
                nn.init.normal_(
                    weight, std=0.02 / (math.sqrt(2 * depth) if last else 1)
                )

    def forward(self, text):
        """The scores, [batch, length, letters]."""
        places = torch.arange(text.shape[1], device=text.device)
        x = self.drop(self.embed(text) + self.place(places))
        return self.head(self.norm(self.blocks(x)))


@torch.no_grad()
def write(model, text, count, temperature=0.8, best=20):
    """`text` [batch, length] and `count` more characters, each drawn from the scores of
    the `best` ones."""
    model.eval()
    for _ in range(count):
        with torch.autocast(text.device.type, dtype=torch.bfloat16):
            scores = model(text[:, -model.context :])[:, -1]
        scores = scores.float() / temperature
        least = scores.topk(best).values[:, -1:]
        chances = scores.masked_fill(scores < least, -torch.inf).softmax(-1)
        text = torch.cat([text, torch.multinomial(chances, 1)], dim=1)
    model.train()
    return text


def batch_of(data, size, context):
    """`size` pieces of the text at random places, and the same one character on."""
    at = torch.randint(len(data) - context, (size, 1), device=data.device)
    pieces = data[at + torch.arange(context + 1, device=data.device)]
    return pieces[:, :-1], pieces[:, 1:]


def loss_of(model, batch):
    """The mean cross entropy of the next character."""
    text, following = batch
    with torch.autocast(text.device.type, dtype=torch.bfloat16):
        scores = model(text)
    return F.cross_entropy(scores.float().flatten(0, 1), following.flatten())


@torch.no_grad()
def evaluate(model, data, size, batches=20):
    """The mean loss on the held-out text."""
    model.eval()
    losses = [
        loss_of(model, batch_of(data, size, model.context)) for _ in range(batches)
    ]
    model.train()
    return torch.stack(losses).mean().item()


def main():
    """Trains, and every --every steps evaluates, saves and writes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--out", type=Path, default=Path("language"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--every", type=int, default=500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", type=Path, help="a checkpoint to go on from")
    args = parser.parse_args()
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    manual = "\n\n".join(topics.topics[name] for name in sorted(topics.topics))
    letters = sorted(set(manual))
    number = {letter: i for i, letter in enumerate(letters)}
    data = torch.tensor([number[letter] for letter in manual], device=device)
    held_out, data = data[: len(data) // 20], data[len(data) // 20 :]

    model = Language(len(letters), args.context, args.width, args.depth, args.dropout)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    warm = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: min(1, (n + 1) / 100))
    parts = {"model": model, "optimizer": optimizer, "warm": warm}
    step = 0
    if args.resume:
        saved = torch.load(args.resume, map_location=device)
        step = saved.pop("step")
        for name, state in saved.items():
            parts[name].load_state_dict(state)
    size = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{size:.1f} M parameters, {len(manual) / 1e6:.2f} M characters", flush=True)

    losses, began = [], time.perf_counter()
    while step < args.steps:
        loss = loss_of(model, batch_of(data, args.batch, args.context))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        warm.step()
        losses.append(loss.detach())
        step += 1
        if step % args.every == 0 or step == args.steps:
            mean = torch.stack(losses).mean().item()
            each = (time.perf_counter() - began) / len(losses)
            held = evaluate(model, held_out, args.batch)
            print(f"step {step}: loss {mean:.4f}, held out {held:.4f}", end=", ")
            print(f"{1000 * each:.0f} ms a step", flush=True)
            state = {name: part.state_dict() for name, part in parts.items()}
            torch.save({"step": step, **state}, args.out / "last.pt")
            began = time.perf_counter()
            start = torch.tensor([[number["\n"]]], device=device)
            written = write(model, start, 400)[0].tolist()
            each = (time.perf_counter() - began) / 400
            print("".join(letters[i] for i in written))
            print(f"-- {1000 * each:.1f} ms a character\n", flush=True)
            losses, began = [], time.perf_counter()


if __name__ == "__main__":
    main()
