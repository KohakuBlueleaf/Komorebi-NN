"""torch.compile against eager on the cards, bit for bit: each case four times, with new
values each time, so that the lists of its first run are given again.

    python tests/face/compiled_on_cards.py [CASE ...]"""

import collections
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn as knn
from komorebi_nn import compiled

sys.path.append(str(Path(__file__).parents[1] / "queue"))
import lists as orders  # noqa: E402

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
    """A small network over images: skips, norms of both kinds, both ways of scaling.
    No bias before the batch norm: its gradient is zero but for rounding."""
    first = nn.Conv2d(4, 32, 3, 2, 1, bias=False)
    down = nn.Sequential(first, nn.BatchNorm2d(32), nn.SiLU())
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


class Dropouts(nn.Module):
    """Dropouts of one value twice, between maps, and numbers of both kinds beside."""

    def __init__(self):
        super().__init__()
        self.line = nn.Linear(64, 64)

    def forward(self, x):
        y = x + F.dropout(self.line(x) * 2, 0.3, self.training)
        a, b = (F.dropout(y, 0.5, self.training) for _ in range(2))
        noise = torch.randn_like(y) * 0.1 + torch.rand(64, device=y.device)
        return a * 3 + b + noise, a.sum(1)


def joined(x):
    """What lies side by side, and views that leave the graph beside their base."""
    a, b = x.chunk(2, -1)
    y = torch.cat([b, a.cos(), a], -1)
    return y, y[:, 1:3], y.transpose(-1, -2)


class Placed(nn.Module):
    """A rotary embedding of a linear's heads: maps that wait for one product."""

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(64, 64)

    def forward(self, x):
        h = self.project(x).unflatten(-1, (4, 16)).transpose(1, 2)
        angle = x[:, None, :, :16]
        a, b = h.chunk(2, -1)
        return h * angle.cos() + torch.cat((-b, a), -1) * angle.sin()


def scaled(x):
    """Maps in a row: one between them read again later, one broadcast, one on
    integers and truths."""
    a, b = x.chunk(2, -1)
    gate = F.gelu(a) * b
    keep = (gate > 0) & (a < 1)
    level = keep.to(torch.uint8) * 200 + 100  # wraps
    mean = (gate.abs() + 1).mean(-1, keepdim=True).sqrt()
    return gate, torch.where(keep, gate * mean + b, a) * level.float()


def special(x):
    """Maps whose code is two overlays, which no map has both of."""
    return ((x.abs() + 1).lgamma() * 0.1).tan() + (x.tanh() * 0.9).erfinv().sinh()


def rewritten(x):
    """A map's operands written after it, by calls that write in place."""
    held = x * 2 + 1
    first = held.sigmoid() * x
    held[:, 2:5] = x[:, :3]
    second = held.tanh() + first
    held.index_fill_(1, torch.tensor([0, 7], device=x.device), 0.5)
    return first + 1, second, held


def summed(x):
    """Sums of maps: of one that nobody else reads, of one that is read again, two of
    one map, one of truths, one over all."""
    a, b = x.chunk(2, -1)
    gate = a * b + 1
    more = gate * a
    square = (gate - b).square()
    return (
        (gate * b.sigmoid()).sum(1),
        gate.sum((0, 1), keepdim=True) + gate.mean(-1, keepdim=True),
        more.sum(-1) * 2,
        more.transpose(-1, -2) @ b,
        square.sum(1) + square.mean(1),
        (gate > a).sum(1),
        (x.exp() + 3).mean(),
    )


def norms():
    """Group norms that end with each function a norm can make, and with others."""
    ends = nn.SiLU(), nn.GELU(), nn.ReLU(), nn.GELU("tanh"), nn.Sigmoid()
    parts = [nn.Conv2d(4, 32, 3, 1, 1)]
    for end in ends:
        parts += [nn.GroupNorm(8, 32), end, nn.Conv2d(32, 32, 1)]
    return nn.Sequential(*parts)


class WrittenOut(nn.Module):
    """RMS norms as transformers writes them, which become one call, and formulas like
    it that must not: another dim, a weight of 1 + w, a variance that is read again."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 2, 64))
        self.put = nn.Linear(64, 64)

    def scaled(self, x, dim=-1):
        wide = x.to(torch.float32)
        variance = wide.pow(2).mean(dim, keepdim=True)
        wide = wide * torch.rsqrt(variance + 1e-6)
        return wide.to(x.dtype), variance

    def forward(self, x):
        half = self.put(x)  # bf16 under autocast
        weight = self.weight.to(half.dtype)
        first = self.weight * self.scaled(x)[0]
        second = weight * self.scaled(half)[0] + self.weight * self.scaled(half)[0]
        other = weight * self.scaled(half, 1)[0]
        more = self.scaled(x * 2)[0] * (1 + self.weight)
        again, variance = self.scaled(x + 1)
        return first + second + other, more, self.weight * again + variance


class Spelled(nn.Module):
    """The same norm in other words, each one call: two casts, a root to divide by, a
    weight before the cast back, a square as a product, and none of a weight."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 2, 64))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        first = y.to(x.dtype) * self.weight
        wide = (first + x).float()
        y = self.weight * (wide / (wide.pow(2).mean((-1,), True) + 1e-6).sqrt())
        second = y.to(x.dtype)
        wide = (second - x).to(dtype=torch.float32)
        y = (1e-6 + torch.mean(wide * wide, dim=2, keepdim=True)).rsqrt() * wide
        return first, second, y.type_as(x)


class Modulated(nn.Module):
    """Norms with a scale and a shift for each image, as a diffusion transformer has
    them, and with what else may follow one; a y that is read again stays."""

    def __init__(self):
        super().__init__()
        self.condition = nn.Linear(64, 4 * 64)
        self.put = nn.ModuleList(nn.Linear(64, 64) for _ in range(5))
        self.whole = nn.LayerNorm(64)

    def forward(self, x):
        # a linear each: of one used twice eager adds the gradients up in bf16
        first, second, third, fourth, last = self.put
        a, b, c, d = self.condition(x.mean(1))[:, None].chunk(4, -1)
        x = x + first(F.layer_norm(x, (64,)) * (1 + a) + b)
        x = x + second(F.rms_norm(x, (64,)) * c)
        y = self.whole(x)
        again = F.layer_norm(x, (64,)) + d
        return third(y) + fourth(y) + last(again), again.sum(-1)


class Plain(nn.Module):
    """A transformer's block as its script writes it: heads whose rotary embedding turns
    their halves, a norm with a weight and a shift behind it, gates of one layer in both
    orders and of two, and one written out in fp32, once returned too."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 2, 64))
        self.shift = nn.Parameter(torch.linspace(-1, 1, 64))
        self.heads = nn.Parameter(torch.linspace(0.5, 2, 32))
        self.qkv, self.out = nn.Linear(64, 192, bias=False), nn.Linear(64, 64)
        self.up = nn.ModuleList(nn.Linear(64, 256) for _ in range(4))
        self.pair = nn.ModuleList(nn.Linear(64, 128, bias=False) for _ in range(2))
        self.down = nn.ModuleList(nn.Linear(128, 64) for _ in range(5))

    def turned(self, x, at):
        a, b = x.chunk(2, -1)
        return x * at.cos() + torch.cat((-b, a), -1) * at.sin()

    def forward(self, x):
        b, n, c = x.shape
        y = F.rms_norm(x, (64,), self.weight, 1e-6) + self.shift * 0.1
        q, k, v = self.qkv(y).view(b, n, 3, 2, 32).permute(2, 0, 3, 1, 4)
        at = torch.arange(n, device=x.device)[:, None] / 10.0
        at = (at * torch.ones(32, device=x.device)).to(q.dtype)
        q, k = (self.turned(F.rms_norm(t, (32,), self.heads, 1e-6), at) for t in (q, k))
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, c))
        first, second, third, last = (up(x) for up in self.up)
        h, g = first.chunk(2, -1)
        x = x + self.down[0](h * F.gelu(g))
        g, h = second.chunk(2, -1)
        x = x + self.down[1](F.silu(g) * h)
        gate, up = self.pair
        x = x + self.down[2](F.silu(gate(x)) * up(x))
        h, g = third.float().chunk(2, -1)
        y = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(h / 25))
        x = x + self.down[3](y.to(third.dtype))
        wide = torch.tanh(last.float() / 4)
        return x + self.down[4](wide.to(last.dtype)[..., :128]), wide


class Sums(nn.Module):
    """Products with an add behind: alone, through views and a factor of 1, two of one
    add, on an image, and those that keep it: read twice, broadcast, by a factor."""

    def __init__(self):
        super().__init__()
        self.line = nn.ModuleList(nn.Linear(64, 64, bias=k % 2 == 0) for k in range(8))
        self.conv = nn.ModuleList(nn.Conv2d(64, 64, k, 1, k // 2) for k in (3, 1, 3, 1))
        self.up = nn.ConvTranspose2d(64, 64, 1)

    def forward(self, x):
        a, b, c, d, e, f, g, h = self.line
        x = a(x) + x
        x = x + b(x) / 1.0
        x = c(x) + d(x)
        n, _, w = x.shape
        image = x.transpose(1, 2).reshape(n, w, 4, 4)
        first, short, second, last = self.conv
        image = short(image) + first(image)
        flat = image.permute(0, 2, 3, 1).reshape(n, 16, w)
        back = e(flat).view(n, 4, 4, w).permute(0, 3, 1, 2).contiguous()
        image = second(back + image).add(image, alpha=2) + last(image)
        image = self.up(image) + image
        flat = image.flatten(2).mT
        twice = f(flat)
        level = g(flat.mean(1, keepdim=True)) + flat
        whole = flat @ flat.mT + x @ x.mT
        return h(level + twice) + x, twice * 2, whole


class Gates(nn.Module):
    """Residuals with a gate: a row for all, one for each matrix cut from one layer's
    result, on both ways of writing it; and those that keep it: read twice, a number."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Parameter(torch.linspace(-1, 1, 64))
        self.given = nn.Linear(64, 192)
        self.line = nn.ModuleList(nn.Linear(64, 64, bias=k % 2 == 0) for k in range(7))

    def forward(self, x):
        a, b, c, d, e, f, g = self.line
        y = a(x)
        x, gate = x.to(y.dtype), self.gate.to(y.dtype)
        x = torch.addcmul(x, y, gate)
        x = b(x) * gate + x
        one, two, three = self.given(x.mean(1))[:, None].chunk(3, -1)
        x = x + one * c(x)
        x = torch.addcmul(x, two, d(x))
        x = x + e(x[:, :7]).mean(1, keepdim=True) * three
        x = torch.addcmul(x, g(x), one, value=0.5)
        twice = f(x)
        return x + twice * gate, twice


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
    "dropouts": (Dropouts, [(4, 16, 64)], False),
    "dropouts, trained": (Dropouts, [(4, 16, 64)], True),
    "joined": (lambda: joined, [(4, 16, 64)], False),
    "one token placed": (Placed, [(4, 1, 64)], False),
    "tokens placed": (Placed, [(4, 16, 64)], False),
    "scaled": (lambda: scaled, [(4, 16, 64)], False),
    "functions of two overlays": (lambda: special, [(4, 16, 64)], False),
    "written after a map": (lambda: rewritten, [(4, 16, 64)], False),
    "sums": (lambda: summed, [(4, 16, 64)], False),
    "norms and their ends": (norms, [(2, 4, 32, 32)], False),
    "norms, trained": (norms, [(2, 4, 32, 32)], True),
    "RMS norms written out": (WrittenOut, [(4, 16, 64)], False),
    "RMS norms, trained": (WrittenOut, [(4, 16, 64)], True),
    "RMS norms in other words": (Spelled, [(4, 16, 64)], False),
    "RMS norms in other words, trained": (Spelled, [(4, 16, 64)], True),
    "norms and what follows": (Modulated, [(4, 32, 64)], False),
    "norms and what follows, trained": (Modulated, [(4, 32, 64)], True),
    "sums in products": (Sums, [(4, 16, 64)], False),
    "sums in products, trained": (Sums, [(4, 16, 64)], True),
    "gates": (Gates, [(4, 40, 64)], False),
    "gates, trained": (Gates, [(4, 40, 64)], True),
    "a block of plain torch": (Plain, [(4, 32, 64)], False),
    "a block of plain torch, trained": (Plain, [(4, 32, 64)], True),
    "no elements": (lambda: empty, [(4, 16, 64)], False),
    "other shapes": (lambda: Attention(0.0), [(4, 16, 64), (2, 40, 64)], False),
}


#: A gradient there lies in memory otherwise than in eager, equal to the bit, and the
#: sum over it for a bias is rounded in another order.
SUMMED_OTHERWISE = {("sums in products, trained", torch.float32)}


def _compiled(call):
    """With the calls of eager, each by itself."""
    return torch.compile(call, backend=compiled.backend, options={"join": False})


def _name(node):
    return getattr(node.target, "__name__", str(node.target)).partition(".")[0]


def near(name, dtype, eager, ours):
    """Prints how far the results with joined maps lie from eager's, and what was
    joined; whether that is within the rounding of `dtype`."""
    far = 0.0
    for a, b in zip(eager, ours, strict=True):
        if a.is_floating_point() and a.numel():
            far = max(far, float((a - b).norm() / a.norm().clamp(min=1e-6)))
    together = collections.Counter()
    for graph in GRAPHS:
        for stretch in graph.runs[0].stretches if graph.runs else []:
            of = collections.defaultdict(list)
            for made in stretch.made:
                for command in made.commands:
                    of[command].append(_name(made.node))
            together.update("+".join(some) for some in of.values() if len(some) > 1)
            made = [n for n in graph.nodes if "tail" in n.meta]
            tails = [f"{_name(n)}+{_name(n.meta['tail'])}" for n in made]
            together.update(tails)
    print(f"  joined: {far:.1e} from eager, {dict(together)}", flush=True)
    return far < (1e-5 if dtype == torch.float32 else 2e-2)


def run(name, dtype, through):
    """The results of a case's four steps, and its weights and their gradients."""
    make, shapes, trains = CASES[name]
    torch._dynamo.reset()  # it compiles one script's code eight times at most
    torch.manual_seed(0)
    call = make()
    model = call.to("tt").train(trains) if isinstance(call, nn.Module) else None
    step_of = torch.optim.SGD(model.parameters(), 0.01, 0.9) if trains else None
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
            given += [p.detach().cpu() for p in model.parameters()]
        if trains:  # it writes what the next run's lists read
            step_of.step()
    return given


def moved():
    """How often a graph is recorded for eight calls as a sampler and a loader make
    them, and whether the results are eager's: one line a case, true where the third
    call and the later ones are given from a list."""

    def call(x, t):
        level = t.expand(x.shape[0])[:, None].float() * 0.01
        return (x * level.to(x.dtype) + 1).tanh() @ x.transpose(-1, -2)

    def late(x, t):  # the part is read behind random numbers alone
        y = (x @ x.transpose(-1, -2)) + torch.rand_like(x[:, :1]) * 0
        return y * t.float()

    times, data = torch.linspace(999, 1, 8), torch.randn(8 * 64, 128)
    ways = {
        "views of one element": (call, [(data[:64], times[i]) for i in range(8)]),
        "of an integer": (call, [(data[:64], times.long()[i]) for i in range(8)]),
        "of its own": (call, [(data[:64], times[i].clone()) for i in range(8)]),
        "views of rows": (call, [(data[64 * i :][:64], times[0]) for i in range(8)]),
        "read late": (late, [(data[:64], times[i]) for i in range(8)]),
    }
    good, first = True, compiled.Graph._first
    for name, (what, given) in ways.items():
        torch._dynamo.reset()
        firsts = []
        compiled.Graph._first = lambda g, *a, to=firsts: to.append(1) or first(g, *a)
        ours, counts, same = _compiled(what), [], True
        whole = {}
        for x, t in given:
            pair = []
            for one in (x, t):  # as the host has it: a view of a tensor on the card
                base = one if one._base is None else one._base
                if id(base) not in whole:
                    whole[id(base)] = base.to("tt")
                at = (one.shape, one.stride(), one.storage_offset())
                pair.append(whole[id(base)].as_strided(*at))
            same &= torch.equal(what(*pair).cpu(), ours(*pair).cpu())
            counts.append(len(firsts))
        compiled.Graph._first = first
        print(f"  {name}: same {same}, recorded after each call {counts}")
        good &= same and counts[-1] == counts[2]
    return good


def written_parts():
    """Whether a function that writes into a part of a tensor, which its graph is given
    as a copy, writes into the caller's tensor, step after step in another place."""

    def add(x, y):
        x.add_(1)
        return x * y

    def put(x, y):
        x.copy_(y * 2)
        return y + 1

    def twice(x, y):
        x.mul_(0.9).add_(y, alpha=0.1)
        return x + y

    def at_index(x, y):
        x[0] = y[0]
        return x.sum() + y.sum()

    good = True
    for write in (add, put, twice, at_index):
        for n in (8, 4096):  # below and above what is copied from the first call on
            for trains in (False, True):
                given = []
                for through in (lambda f: f, _compiled):
                    torch._dynamo.reset()
                    torch.manual_seed(0)
                    whole = torch.randn(6 * n, device="tt")
                    y = torch.randn(n, device="tt")
                    y.requires_grad_(trains and write is not at_index)
                    call, made = through(write), []
                    with torch.set_grad_enabled(trains):
                        for i in range(4):
                            part = whole[i * n :][:n]
                            made.append(call(part, y).detach().cpu())
                    given.append([whole.cpu(), *made])
                same = all(map(torch.equal, *given))
                if not same:
                    print(f"  {write.__name__}, {n} elements, trains {trains}: WRONG")
                good &= same
    return good


def _taken(*shape):
    """Zeros that have their memory: on several cards they take it when first read."""
    zeros = torch.zeros(shape, device="tt")
    zeros.flatten()[0].item()
    return zeros


def without_room():
    """Whether a call is right where the memory left is in pieces too short for the
    list's one block, and is not recorded anew for it."""

    def many(x):
        parts = [x.softmax(-1) * i for i in range(1, 13)]
        total = parts[0]
        for part in parts[1:]:
            total = total + part
        return total

    call = _compiled(many)
    x = torch.randn(512, 1024, device="tt")  # 2 MiB
    want = many(x).cpu()
    GRAPHS.clear()
    first = call(x).cpu(), call(x).cpu()
    used, _, total = knn._C.memory()
    piece, left = 1 << 22, 1 << 27
    rows = (total - used - left) // (1 << 22)
    whole = _taken(rows * knn.cards(), 1 << 20)  # split: each card its rows
    pieces = []
    while True:
        try:
            pieces.append(_taken(knn.cards() * piece // 4))
        except torch.OutOfMemoryError:
            break
    del pieces[::2]
    crowded = call(x).cpu(), call(x).cpu()
    runs = [len(g.runs) for g in GRAPHS]
    del whole, pieces
    after = call(x).cpu()
    return all(torch.equal(want, y) for y in (*first, *crowded, after)) and runs == [1]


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


def other_sizes():
    """Whether small functions compiled once are right for other sizes too, which torch
    then has as symbols, and their gradients: a line for each that is not."""

    def rows(x):
        return x[:, torch.tensor([0, 2], device=x.device)] + x[:, :2].cumsum(1)

    calls = {
        "dropout, eval": lambda x: F.dropout(x * 2, 0.1, False) + x,
        "instance norm": lambda x: F.instance_norm(x.mT).mT,
        "products": lambda x: torch.baddbmm(x, x @ x.mT, x) + F.linear(x, x[0, :, :]),
        "rows": rows,
        "one_hot": lambda x: x[..., :2] * F.one_hot((x[..., 0] > 0).long(), 2),
        "norms": lambda x: F.silu(F.group_norm(x.mT, 8)).mT + F.layer_norm(x, (64,)),
    }
    good = True
    for name, call in calls.items():
        torch._dynamo.reset()
        compiled_call, right = torch.compile(call), True
        for batch in (2, 3, 5, 2, 1):
            x = torch.randn(batch, 64, 64, device="tt", requires_grad=True)
            for a, b in zip(
                *(
                    (y, *torch.autograd.grad(y.square().sum(), x))
                    for y in (call(x), compiled_call(x))
                ),
                strict=True,
            ):
                right &= torch.allclose(a, b, atol=1e-3, rtol=1e-3)
        if not right:
            print(f"  {name}: WRONG")
        good &= right
    return good


def tells_a_wrong_class():
    """Whether one_hot raises for a class that there is not, with torch's words and the
    script's line, also from a list."""
    call = torch.compile(lambda i: F.one_hot(i, 4) * 2)
    for _ in range(2):
        call(torch.tensor([1, 3], device="tt")).cpu()
    try:
        call(torch.tensor([1, 7], device="tt")).cpu()
    except RuntimeError as error:
        return "Class values" in str(error) and "compiled_on_cards.py" in str(error)
    return False


def names_all_its_lines():
    """Whether a joined call has the script's line of each of its parts, in the profile
    and so in an error, when the list is given again."""
    folder = Path(tempfile.mkdtemp())
    (folder / "parts.py").write_text(
        "def parts(x, y):\n    a = x.sin()\n    b = a * y\n    return b.sum(0)\n"
    )
    sys.path.insert(0, str(folder))
    from parts import parts  # noqa: PLC0415

    call, x = torch.compile(parts), torch.randn(64, 64, device="tt")
    for _ in range(3):
        call(x, x).cpu()
    knn.synchronize()
    knn._C.time(True)
    call(x, x)
    knn.synchronize()
    names = [name for name, *_ in knn._C.time(False)]
    print(f"  {names}")
    return len(set(names)) == 1 and all(f"parts.py:{i}" in names[0] for i in (2, 3, 4))


def main():
    """A line for each case; 1 where one is not eager's to the bit."""
    build = compiled.Graph.__init__

    def noted(graph, *given):
        build(graph, *given)
        GRAPHS.append(graph)

    compiled.Graph.__init__ = noted
    orders.watch()  # each list is asked whether it is in order
    knn._C.hold_calls(False)  # eager's joined calls may differ in the last bits
    wrong = 0
    for name in sys.argv[1:] or CASES:
        for dtype in (torch.float32, torch.bfloat16):
            eager = run(name, dtype, lambda f: f)
            GRAPHS.clear()
            ours = run(name, dtype, _compiled)
            same = len(eager) == len(ours) and all(
                a.dtype == b.dtype and torch.equal(a, b)
                for a, b in zip(eager, ours, strict=False)
            )
            if (name, dtype) in SUMMED_OTHERWISE and not same:
                same = near(name, dtype, eager, ours)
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
            GRAPHS.clear()
            wrong += not near(name, dtype, eager, run(name, dtype, torch.compile))
    stays = moved()
    print(f"a part of a tensor in another place needs no new list: {stays}")
    reaches = written_parts()
    print(f"a write into such a part reaches the caller's tensor: {reaches}")
    fits = without_room()
    print(f"right where there is no room for the list: {fits}")
    told = names_its_line()
    print(f"an error names the script's line: {told}")
    sizes = other_sizes()
    print(f"other sizes than the first call's: {sizes}")
    classes = tells_a_wrong_class()
    print(f"a class that there is not is told: {classes}")
    parts = names_all_its_lines()
    print(f"a joined call names the lines of its parts: {parts}")
    print(f"lists asked for their order: {orders.SEEN['lists']}")
    knn.close()
    right = told, fits, parts, stays, reaches, sizes, classes
    return int(wrong != 0 or not all(right))


if __name__ == "__main__":
    sys.exit(main())
