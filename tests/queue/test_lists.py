"""Whether the lists of compiled graphs are in order (lists.py): of graphs drawn at
random, in which one result has two or three readers that no call can make together, and
of a Llama's layer at one token and at several. Every other test on the pretended card
asks it of its graphs too."""

import types

import pytest
from lists import faults
from test_pretended import planned

# graph(rng): a call of x alone. Each round makes a value and gives it to readers of
# other kinds, which wait for it in other ways; some results are made from further.
DRAWN = """
    import lists, random
    import torch.nn.functional as F
    HALF, N, D = torch.bfloat16, 64, 128
    def of(*shape):
        return torch.zeros(*shape, device="tt", dtype=HALF) + 0
    W = [of(D, D) for _ in range(3)]
    rows, wide, flat = of(2, N, D), of(2, 2 * N, D // 2), of(2, 8, D)
    cache, at = of(2, 256, D), torch.arange(8, device="tt")
    def turned(y):
        a, b = y.chunk(2, -1)
        return torch.cat((-b, a), -1)
    MAKERS = [
        lambda y, k: F.linear(y, W[k]),
        lambda y, k: F.linear(y, W[k]),
        lambda y, k: F.linear(y, W[k], rows[0, 0]),
        lambda y, k: y * rows.cos(),
        lambda y, k: F.silu(y) + k,
        lambda y, k: F.layer_norm(y, (D,)),
    ]
    READERS = [
        lambda y: y * rows.cos(),
        lambda y: y * 2 + 1,
        lambda y: y.view(2, 2 * N, D // 2) * wide.sin(),
        lambda y: y[:, :8] * flat.cos(),
        lambda y: y[..., : D // 2] * wide[:, :N].exp(),
        lambda y: turned(y) * rows.sin() + y * rows.cos(),
        lambda y: y.view(2, N, 4, D // 4).transpose(1, 2) * 3,
        lambda y: F.silu(y),
        lambda y: torch.erf(y),
        lambda y: F.linear(y, W[0]),
        lambda y: F.linear(y[:, :8], W[1]) * flat.sin(),
        lambda y: y.sum(-1),
        lambda y: (y * rows.sin()).mean(1),
        lambda y: F.softmax(y, -1),
        lambda y: torch.cat((y, y.cos()), 1),
        lambda y: y @ y.transpose(1, 2),
        lambda y: cache.index_copy(1, at, y[:, :8]),
        lambda y: (y + 1).index_fill(1, at, 0.5) * y,
    ]
    def graph(rng):
        rounds = [
            (rng.random(), rng.choice(MAKERS), rng.randrange(3),
             rng.sample(READERS, rng.choice((2, 2, 3))), rng.random() < 0.3)
            for _ in range(rng.randint(1, 4))
        ]
        def call(x):
            values, out = [x], []
            for which, maker, k, readers, kept in rounds:
                y = maker(values[int(which * len(values))], k)
                made = [reader(y) for reader in readers]
                values += [y, *(m for m in made if m.shape == x.shape)]
                out += made + [y] * kept
            return out
        return call
    def record(seeds):
        x = of(2, N, D)
        for seed in seeds:
            call = torch.compile(graph(random.Random(seed)), backend="tt")
            try:
                call(x), call(x)
            except AssertionError as error:
                raise AssertionError(f"the graph of seed {seed}: {error}") from None
            torch._dynamo.reset()
"""


@pytest.mark.parametrize("cards", [1, 2])
@pytest.mark.parametrize("part", range(4))
def test_graphs_at_random(part, cards):
    planned(
        f"""{DRAWN}
    record(range({40 * part}, {40 * part + 40}))
    assert lists.SEEN["lists"] >= 40, lists.SEEN
""",
        f"cards={cards}",
    )


LLAMA = """
    import lists
    import torch.nn.functional as F
    from torch import nn
    D, H, KV, W = 512, 8, 2, 64
    def norm(x, weight):
        wide = x.float()
        root = torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-5)
        return weight * (wide * root).to(x.dtype)
    def turned(x):
        a, b = x.chunk(2, -1)
        return torch.cat((-b, a), -1)
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            sizes = dict(q=(D, D), k=(D, KV * W), v=(D, KV * W), o=(D, D))
            sizes |= dict(gate=(D, 4 * D), up=(D, 4 * D), down=(4 * D, D))
            self.of = nn.ModuleDict(
                {name: nn.Linear(*size, bias=False) for name, size in sizes.items()}
            )
            self.one, self.two = (nn.Parameter(torch.ones(D)) for _ in range(2))
        def forward(self, x, places, keys, values, turns):
            of, (batch, rows, _) = self.of, x.shape
            angle = places[None, :, None].float() * turns
            angle = torch.cat((angle, angle), -1)
            c, s = (f().to(x.dtype).unsqueeze(1) for f in (angle.cos, angle.sin))
            y = norm(x, self.one)
            q, k, v = (
                of[n](y).view(batch, rows, -1, W).transpose(1, 2) for n in "qkv"
            )
            q, k = q * c + turned(q) * s, k * c + turned(k) * s
            keys.index_copy_(2, places, k)
            values.index_copy_(2, places, v)
            k, v = (
                t[:, :, None].expand(-1, -1, H // KV, -1, -1).reshape(batch, H, -1, W)
                for t in (keys, values)
            )
            seen = torch.arange(k.shape[2], device=x.device) <= places[:, None]
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=seen[None, None])
            x = x + of["o"](a.transpose(1, 2).reshape(batch, rows, D))
            y = norm(x, self.two)
            return x + of["down"](F.silu(of["gate"](y)) * of["up"](y))
    layer = Layer().to("tt", torch.bfloat16)
    turns = torch.ones(W // 2, device="tt")
    def cache():
        shape = (1, KV, 256, W)
        return torch.zeros(shape, device="tt", dtype=torch.bfloat16)
    run = torch.compile(layer, backend="tt")
    for rows in (16, 1):
        x = torch.zeros(1, rows, D, device="tt", dtype=torch.bfloat16)
        with torch.no_grad():
            keys, values = cache(), cache()
            for step in range(3):
                places = torch.arange(rows, device="tt") + step
                run(x, places, keys, values, turns)
    assert lists.SEEN["lists"] >= 2, lists.SEEN
"""


@pytest.mark.parametrize("cards", [1, 2])
def test_a_llama_at_many_tokens_and_at_one(cards):
    planned(LLAMA, f"cards={cards}")


# What a list of three calls says: 0 is given, 1 lies inside, and so does 2.
RIGHT = [
    ("a", [0], [1], [0, 1], []),
    ("b", [1], [2], [1, 2], [1]),
    ("c", [2], [3], [2, 3], [1]),
]
PLACES = [(True, []), (False, [(0, 8)]), (False, [(8, 16)]), (False, [])]


def _said(calls=RIGHT, values=PLACES):
    return " ".join(faults(types.SimpleNamespace(calls=calls, values=values)))


def test_it_sees_each_fault():
    a, b, c = RIGHT
    assert not _said()
    assert "call 0 (b) reads 1, which call 1 (a) writes after it" in _said(
        [(*b[:4], []), a, c]
    )
    assert "call 1 (b) reads 1 while call 0 (a) writes" in _said([a, (*b[:4], []), c])
    assert "has the address of 3" in _said([a, b, (*c[:2], [], *c[3:])])
    again = [a, b, ("c", [0], [1], [0, 1], [])]
    assert "call 2 (c) writes 1 while call 0 (a) runs" in _said(again)
    over = [*PLACES[:2], (False, [(4, 12)]), PLACES[3]]
    assert "call 1 (b) writes 2 over 1, which call 1 (b) still reads" in _said(
        values=over
    )
    late = [*PLACES[:3], (False, [(0, 8)])]
    assert not _said(values=late)
    unasked = ("c", [0], [3], [0, 3], [])
    assert "call 2 (c) writes 3 over 1 while call 1 (b) runs" in _said(
        [a, b, unasked], late
    )


# A list as it is kept, and the same with one call put behind the next: a product is
# given after a map that reads it, a value written over before its reader has it.
TURNED = """
    import lists, types
    import torch.nn.functional as F
    def of(*shape):
        return torch.zeros(*shape, device="tt", dtype=torch.bfloat16) + 0
    def kept(call, *given):
        run = torch.compile(call, backend="tt")
        run(*given)
        return lists.LAST
    def put_behind(calls, i):
        waits = [{k - n for n in after} for k, (*_, after) in enumerate(calls)]
        order = [*range(i), i + 1, i, *range(i + 2, len(calls))]
        place = {k: to for to, k in enumerate(order)}
        return [
            (*calls[k][:4], [to - place[n] for n in waits[k] if place[n] < to])
            for to, k in enumerate(order)
        ]
"""


def test_a_product_behind_its_reader_is_refused():
    planned(TURNED + """
    x, w, a, b = of(2, 64, 64), of(64, 64), of(2, 64, 64), of(2, 32, 64)
    def call(x, w):
        h = F.linear(x, w)
        return h * a.cos(), h[:, :32] * b.sin()
    _, stretch = kept(call, x, w)
    calls, values = stretch.listed.calls, stretch.listed.values
    (i,) = [k for k, (op, *_) in enumerate(calls) if op.startswith("linear")]
    turned = types.SimpleNamespace(calls=put_behind(calls, i), values=values)
    found = " ".join(lists.faults(turned))
    assert f"call {i} (" in found and f"call {i + 1} (linear" in found, found
    assert "writes after it" in found, found
""")


def test_a_write_before_the_older_value_is_read_is_refused():
    planned(TURNED + """
    x, at = of(2, 64, 64), torch.arange(8, device="tt")
    def call(x):
        y = x.cos()
        return y[:, :32] * 2, y.index_fill(1, at, 0.5)
    graph, stretch = kept(call, x)
    assert graph.dies and not lists.turned_round(graph, stretch)
    (i,) = graph.dies
    made = {one.place: one for one in stretch.made if one.commands}
    (reader,) = [one for k, one in made.items() if k < i and "mul" in one.node.name]
    writer = made[i]
    reader.commands, writer.commands = writer.commands, reader.commands
    (found,) = lists.turned_round(graph, stretch)
    assert "reads the older value" in found and "wrong side" in found, found
""")
