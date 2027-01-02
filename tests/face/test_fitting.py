"""A model that has no room whole on a card: what is split, that it computes the same,
and that everything one does with a model still works. And what crosses, by module."""

import copy
import io

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import komorebi_nn as knn
from komorebi_nn import _C, fitting

WORDS, WIDTH = 2000, 128


class Block(nn.Module):
    """Attention and two linears, each behind a norm."""

    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nn.Linear(WIDTH, WIDTH))
        self.mlp = nn.Sequential(
            nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH)
        )

    def forward(self, x):
        y = self.norm1(x)
        q, k, v = (
            project(y).unflatten(-1, (4, -1)).transpose(1, 2)
            for project in (self.q_proj, self.k_proj, self.v_proj)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(y.transpose(1, 2).flatten(2))
        return x + self.mlp(self.norm2(x))


class Words(nn.Module):
    """A small language model."""

    def __init__(self, tied=False):
        super().__init__()
        self.embed = nn.Embedding(WORDS, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(4))
        self.head = nn.Linear(WIDTH, WORDS, bias=False)
        if tied:
            self.head.weight = self.embed.weight

    def forward(self, tokens):
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def _bytes(model):
    return sum(p.nbytes for p in model.parameters())


@pytest.fixture
def opened(cards, monkeypatch):
    """opened(memory, ..): the cards anew, each of so many bytes."""
    monkeypatch.setattr(fitting, "LEAST", 1 << 13)
    monkeypatch.setattr(fitting, "_squeezed", False)

    def again(memory, **options):
        knn.close()
        knn.mesh(range(cards), memory=int(memory), split_from=1 << 16, **options)

    return again


@pytest.fixture
def large(cards, opened):
    """large(model, by): `model`, `by` times as large as what a card has, on tt."""
    if cards == 1:
        pytest.skip("one card has no room for it")

    def moved(model, by=1.5, work=0.2):
        opened(_bytes(model) / by, work=work)
        return copy.deepcopy(model).to("tt")

    return moved


def _split(model):
    """{name: its dim} of the parameters that are split."""
    places = {name: knn.placement(p) for name, p in model.named_parameters()}
    return {k: v for k, v in places.items() if v != "Replicated"}


def _tokens():
    return torch.randint(WORDS, (2, 16))


# ---- what is split


def test_what_fits_stays_whole(opened, capfd):
    model = Words()
    opened(1.3 * _bytes(model))
    model.to("tt")
    assert not _split(model)
    assert not capfd.readouterr().err


def test_one_card_says_what_would_help(cards, opened):
    if cards > 1:
        pytest.skip("two cards split it")
    model = Words()
    opened(_bytes(model) / 1.6)
    with pytest.raises(torch.OutOfMemoryError, match=r"mesh\(\[0, 1\]\).*block_float"):
        model.to("tt")
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert _C.memory()[0] == 0


def test_too_large_for_two(cards, opened):
    if cards == 1:
        pytest.skip("of two cards")
    model = Words()
    opened(_bytes(model) / 2.5)
    with pytest.raises(torch.OutOfMemoryError, match="split as far as they can be"):
        model.to("tt")
    assert all(p.device.type == "cpu" for p in model.parameters())


def test_linears_are_split_in_pairs(large, capfd):
    on_tt = large(Words(), by=1.2, work=0.1)
    split = _split(on_tt)
    assert split["embed.weight"] == "Sharded(dim=1)"
    assert split["blocks.0.mlp.0.weight"] == "Sharded(dim=0)"
    assert split["blocks.0.mlp.0.bias"] == "Sharded(dim=0)"
    assert split["blocks.0.mlp.2.weight"] == "Sharded(dim=1)"
    assert "blocks.0.mlp.2.bias" not in split
    assert "head.weight" not in split  # as few as needed
    said = capfd.readouterr().err
    assert said.count("\n") == 1 and "1 Embedding" in said
    allocated, _, total = _C.memory()
    assert allocated < 0.92 * total


def test_attention_is_split_by_its_heads(large):
    split = _split(large(Words(), by=1.6, work=0.1))
    ups = {split[f"blocks.0.{name}_proj.weight"] for name in "qkv"}
    assert ups == {"Sharded(dim=0)"}
    assert split["blocks.0.o_proj.weight"] == "Sharded(dim=1)"


def test_marks_of_the_user_stay(large):
    model = Words()
    knn.replicate(model.blocks[0])
    knn.rowwise(model.blocks[1].mlp[0])
    split = _split(large(model, by=1.3))
    assert not [name for name in split if name.startswith("blocks.0")]
    assert split["blocks.1.mlp.0.weight"] == "Sharded(dim=1)"


# ---- what one does with it


@pytest.mark.parametrize("tied", [False, True])
def test_it_computes_the_same(large, close, tied):
    model, tokens = Words(tied), _tokens()
    on_tt = large(model, by=1.3, work=0.35)
    assert (on_tt.head.weight is on_tt.embed.weight) == tied
    with torch.no_grad():
        close(on_tt(tokens.to("tt")), model(tokens), 1e-4, 1e-4)


@pytest.mark.parametrize("make", ["AdamW", "SGD"])
def test_it_trains_the_same(large, close, capfd, make):
    """The weights have room whole, but not with the gradients and the state."""
    model, tokens = Words(), _tokens()
    options = {"lr": 1e-2} if make == "SGD" else {}
    times = 3 if make == "SGD" else 4
    options |= {"momentum": 0.9} if make == "SGD" else {}
    on_tt = large(model, by=1.6 / times, work=0.1)
    assert not _split(on_tt)
    optimizers = [
        getattr(torch.optim, make)(m.parameters(), **options) for m in (model, on_tt)
    ]
    assert "optimizer's state" in capfd.readouterr().err
    assert _split(on_tt)
    for _ in range(3):
        for m, optimizer in zip((model, on_tt), optimizers, strict=True):
            there = tokens.to(next(m.parameters()).device)
            optimizer.zero_grad()
            F.cross_entropy(m(there).flatten(0, 1), there.flatten()).backward()
            optimizer.step()
    for p, q in zip(on_tt.parameters(), model.parameters(), strict=True):
        close(p, q, 1e-3, 1e-3)
        states = optimizers[1].state[p].values()
        for x in (p.grad, *(x for x in states if x is not None and x.dim())):
            if knn.placement(p) != "Replicated":
                assert knn.placement(x) != "Replicated"
    kept = optimizers[1].state_dict()
    fresh = getattr(torch.optim, make)(on_tt.parameters(), **options)
    del optimizers, optimizer
    fresh.load_state_dict(copy.deepcopy(kept))


def test_it_is_saved_and_loaded(large, close):
    model = Words()
    on_tt = large(model)
    split = _split(on_tt)
    file = io.BytesIO()
    torch.save(on_tt.state_dict(), file)
    file.seek(0)
    for name, x in torch.load(file, map_location="cpu").items():
        close(x, model.state_dict()[name], 0, 0)
    other = Words()
    on_tt.load_state_dict(other.state_dict())
    assert _split(on_tt) == split
    close(on_tt.blocks[1].mlp[0].weight, other.blocks[1].mlp[0].weight, 0, 0)
    back = on_tt.to("cpu")
    close(back.embed.weight, other.embed.weight, 0, 0)
    assert _split(back.to("tt")) == split


def test_it_takes_another_dtype(large):
    on_tt = large(Words())
    split = _split(on_tt)
    on_tt.to(torch.bfloat16)
    assert split == _split(on_tt)
    assert on_tt.embed.weight.dtype == torch.bfloat16


def test_assigned_tensors_take_their_places(large, close):
    model = Words()
    on_tt = large(model, by=1.3, work=0.35)
    split = _split(on_tt)
    given = {k: v.to("tt") for k, v in model.state_dict().items() if "mlp" in k}
    on_tt.load_state_dict(given, strict=False, assign=True)
    assert split == _split(on_tt)


def test_a_model_made_on_tt(cards, opened, close, capfd):
    if cards == 1:
        pytest.skip("of two cards")
    size = _bytes(Words())
    opened(size / 1.4, work=0.2)
    with torch.device("tt"):
        on_tt = Words()
    assert _split(on_tt)
    assert "komorebi_nn.fit(model)" in capfd.readouterr().err
    assert str(knn.fit(on_tt))
    split = _split(on_tt)
    assert split["blocks.0.mlp.0.weight"] == "Sharded(dim=0)"
    assert split["blocks.0.mlp.2.weight"] == "Sharded(dim=1)"
    model, tokens = Words(), _tokens()
    model.load_state_dict({k: v.cpu() for k, v in on_tt.state_dict().items()})
    with torch.no_grad():
        close(on_tt(tokens.to("tt")), model(tokens), 1e-4, 1e-4)


def test_fit_makes_whole_what_has_room_again(large):
    on_tt = large(Words(), by=1.05, work=0.2)
    assert _split(on_tt)
    on_tt.head = None
    assert knn.fit(on_tt, work=0.05) is None
    assert not _split(on_tt)


# ---- block floats marked before


def test_linears_marked_before_they_go_up(opened, close):
    model, tokens = Words().bfloat16(), _tokens()
    opened(0.95 * _bytes(model), work=0.05)  # only so it has room on one
    names = knn.block_float_linears(model, "bfp8", skip=("head",))
    on_tt = copy.deepcopy(model).to("tt")
    for name, m in on_tt.named_modules():
        if isinstance(m, nn.Linear):
            stored = knn.storage_format(m.weight)
            assert stored == ("bfp8" if name in names else "bf16")
    assert "blocks.3.mlp.2" in names and "head" not in names
    assert not _split(on_tt)
    other = copy.deepcopy(model)
    opened(1 << 30)
    other.to("tt")
    with torch.no_grad():
        given = other(tokens.to("tt")).cpu()
    assert torch.nn.functional.mse_loss(given.float(), model(tokens).float()) < 1e-2


def test_block_floats_are_split_too(large, close):
    model, tokens = Words().bfloat16(), _tokens()
    knn.block_float_linears(model, "bfp8", skip=("head",))
    knn.replicate(model.embed), knn.replicate(model.head)  # the linears are to do it
    on_tt = large(model, by=1.45, work=0.25)
    split = _split(on_tt)
    assert split["blocks.0.mlp.2.weight"] == "Sharded(dim=1)"
    assert knn.storage_format(on_tt.blocks[0].mlp[2].weight) == "bfp8"
    with torch.no_grad():
        close(on_tt(tokens.to("tt")), model(tokens), 1e-1, 2e-1)


# ---- what crosses


def test_what_crosses_is_told_by_module(large):
    on_tt, tokens = large(Words(), by=0.45, work=0.1), _tokens().to("tt")
    knn.colwise(on_tt.blocks[0].mlp[0])
    knn.rowwise(on_tt.blocks[0].mlp[2])
    on_tt(tokens)
    with knn.profile() as seen:
        on_tt(tokens)
    assert {(c.module, c.kind) for c in seen.crossed} == {("blocks.0.mlp.2", "summed")}
    terms = tokens.numel() * WIDTH * 4
    assert sum(c.bytes for c in seen.crossed) in (terms, 2 * terms)
    assert "blocks.*.mlp.*" in seen.crossings(fold=True)
    with knn.profile() as seen:
        on_tt(tokens).sum().backward()
        on_tt.blocks[0].mlp[0].weight.grad.cpu()
    backward = {c.module for c in seen.crossed if "backward" in c.operator}
    assert backward and backward <= {"blocks.0.mlp.0", "blocks.0.mlp.2"}
    counts = _C.note_crossings(False)
    on_tt(tokens)
    assert not counts and not _C.note_crossings(False)  # nobody asks: nothing is noted
