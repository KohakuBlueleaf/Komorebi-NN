"""torch.compile against eager on the cards, bit for bit: each case four times, with new
values each time, so that the lists of its first run are given again.

    python tests/face/compiled_on_cards.py"""

import collections
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn as knn
from komorebi_nn import compiled

GRAPHS = []


class Attention(nn.Module):
    """Heads taken apart by unpacking, a dropout inside and one behind."""

    def __init__(self, dropout):
        super().__init__()
        self.dropout = dropout
        self.norm = nn.LayerNorm(64)
        self.qkv, self.out = nn.Linear(64, 192), nn.Linear(64, 64)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, n, 3, 2, 32).permute(2, 0, 3, 1, 4)
        p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        a = self.out(a.transpose(1, 2).reshape(b, n, c))
        return x + F.dropout(a, self.dropout, self.training)


def images():
    """A small network over images: skips, norms of both kinds, both ways of scaling."""
    down = nn.Sequential(nn.Conv2d(4, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.SiLU())
    up = nn.Sequential(
        nn.Upsample(scale_factor=2), nn.Conv2d(32, 8, 3, 1, 1), nn.GroupNorm(2, 8)
    )
    return nn.Sequential(down, up, nn.ReLU(inplace=True), nn.Conv2d(8, 4, 1))


def cache(x):
    """Parts of a tensor written one after another, and it is read between them."""
    held = torch.zeros(4, 32, 64, device=x.device, dtype=x.dtype)
    held[:, 2:18] = x
    mean = held.mean()
    held[:, 0] = x[:, 3] * mean
    held.index_copy_(1, torch.tensor([20, 21], device=x.device), x[:, :2])
    return held


def drawn(x):
    """Numbers drawn between two stretches."""
    y = (x * 2 + 1).sigmoid()
    return (y + torch.randn_like(y) * 0.5).tanh() @ y.transpose(-1, -2)


def joined(x):
    """What lies side by side, and views that leave the graph beside their base."""
    a, b = x.chunk(2, -1)
    y = torch.cat([b, a.cos(), a], -1)
    return y, y[:, 1:3], y.transpose(-1, -2)


def empty(x):
    return x[:, :0].sum(1) + x.mean(1), x[:, 9:9]


CASES = {
    # name: (what runs, the shapes of its input, whether it trains)
    "attention": (lambda: Attention(0.0), [(4, 16, 64)], False),
    "attention, trained": (lambda: Attention(0.0), [(4, 16, 64)], True),
    "attention with dropout": (lambda: Attention(0.2), [(4, 16, 64)], True),
    "images": (images, [(2, 4, 32, 32)], False),
    "images, trained": (images, [(2, 4, 32, 32)], True),
    "written in parts": (lambda: cache, [(4, 16, 64)], False),
    "random numbers": (lambda: drawn, [(4, 16, 64)], False),
    "joined": (lambda: joined, [(4, 16, 64)], False),
    "no elements": (lambda: empty, [(4, 16, 64)], False),
    "other shapes": (lambda: Attention(0.0), [(4, 16, 64), (2, 40, 64)], False),
}


def run(name, dtype, through):
    """The results of a case's four steps, and its weights and their gradients."""
    make, shapes, trains = CASES[name]
    torch.manual_seed(0)
    call = make()
    model = call.to("tt").train(trains) if isinstance(call, nn.Module) else None
    call, given = through(call), []
    for step in range(4):
        x = torch.randn(shapes[step % len(shapes)], device="tt", dtype=torch.float32)
        autocast = torch.autocast("tt", dtype=dtype, enabled=dtype != torch.float32)
        with torch.set_grad_enabled(trains), autocast:
            out = call(x)
        out = list(out) if isinstance(out, tuple) else [out]
        if trains:
            out[0].float().square().mean().backward()
        given += [t.detach().cpu() for t in out]
        if model is not None:
            given += [t.cpu() for t in model.buffers()]
            given += [p.grad.cpu() for p in model.parameters() if p.grad is not None]
    return given


def names_its_line():
    """Whether the message of an index outside its dim names the script's line, when the
    list is given again."""
    folder = Path(tempfile.mkdtemp())
    (folder / "picks.py").write_text("def pick(x, i):\n    return (x + 1)[i] * 2\n")
    sys.path.insert(0, str(folder))
    from picks import pick  # noqa: PLC0415

    call, x = torch.compile(pick), torch.randn(8, 64, device="tt")
    for at in (1, 2, 3):
        call(x, torch.tensor([0, at], device="tt")).cpu()
    try:
        call(x, torch.tensor([0, 99], device="tt")).cpu()
    except RuntimeError as error:
        return "picks.py:2" in str(error)
    return False


def main():
    """A line for each case; 1 where one is not eager's to the bit."""
    build = compiled.Graph.__init__

    def noted(graph, module):
        build(graph, module)
        GRAPHS.append(graph)

    compiled.Graph.__init__ = noted
    wrong = 0
    for name in CASES:
        for dtype in (torch.float32, torch.bfloat16):
            eager = run(name, dtype, lambda f: f)
            GRAPHS.clear()
            ours = run(name, dtype, torch.compile)
            same = len(eager) == len(ours) and all(
                a.dtype == b.dtype and torch.equal(a, b)
                for a, b in zip(eager, ours, strict=False)
            )
            lists = [
                [s.listed.steps if s.listed else 0 for s in run.stretches]
                for graph in GRAPHS
                for run in graph.runs
            ]
            missing = not any(map(sum, lists))
            wrong += not same or missing
            loose = collections.Counter(
                f"{g.nodes[i].target}: {why}"
                for g in GRAPHS
                for i, why in g.loose.items()
                if g.nodes[i].op == "call_function"
            )
            print(
                f"{name}, {str(dtype)[6:]}: {'same' if same else 'WRONG'}, "
                f"commands of the lists {lists}, outside them {dict(loose)}",
                flush=True,
            )
    told = names_its_line()
    print(f"an error names the script's line: {told}")
    knn.close()
    return int(wrong != 0 or not told)


if __name__ == "__main__":
    sys.exit(main())
