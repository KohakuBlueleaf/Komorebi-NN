"""What a call costs: moves, exchanges between cards, and how work is shared."""

import torch
import torch.nn as nn
import torch.nn.functional as F

import komorebi_nn as knn


def _moves(counts):
    return counts.get("move", 0)


def test_views_reach_the_device_unmoved(counted, close):
    x, y = torch.randn(4, 6), torch.randn(4, 2)
    a, b = x.to("tt"), y.to("tt")

    def add():
        a[:, 1:3] += b

    _, counts = counted(add)
    x[:, 1:3] += y
    assert _moves(counts) == 0
    out, counts = counted(lambda: a.t() @ b)
    assert _moves(counts) == 0
    close(a, x)
    close(out, x.t() @ y)


def test_heads_reach_the_device_unmoved(counted, close):
    q = torch.randn(2, 8, 12)

    def attend(t):
        h = t.view(2, 8, 3, 4).transpose(1, 2)
        return F.scaled_dot_product_attention(h, h, h).transpose(1, 2).reshape(2, 8, 12)

    t = q.to("tt")
    out, counts = counted(lambda: attend(t))
    assert _moves(counts) == 0
    close(out, attend(q))


def test_a_weight_crosses_once(cards, counted, close):
    x, w = torch.randn(8, 32), torch.randn(32, 64)
    a, b = x.to("tt"), knn.shard(w.to("tt"), 1)

    def forwards():
        return [a @ b for _ in range(10)][-1]

    _, counts = counted(forwards)
    first = counts["exchanges"]
    assert first <= (1 if cards > 1 else 0)
    _, counts = counted(forwards)
    assert counts["exchanges"] == 0
    b.t()[3] += 1  # through a view
    w.t()[3] += 1
    out, counts = counted(forwards)
    assert counts["exchanges"] <= 1
    close(out, x @ w, 1e-4, 1e-4)


def test_parameters_are_on_every_card(cards, counted):
    layer = nn.Linear(64, 64).to("tt")
    assert knn.placement(layer.weight) == "Replicated"
    optimizer = torch.optim.AdamW(layer.parameters(), fused=True)
    x = torch.randn(32, 64, device="tt")
    layer(x).sum().backward()
    optimizer.step()
    assert knn.placement(layer.weight) == "Replicated"
    _, counts = counted(lambda: layer(x))
    assert counts["exchanges"] == 0


def test_large_convolutions_are_shared(cards, counted):
    net = nn.Sequential(*[nn.Conv2d(256, 256, 3, padding=1) for _ in range(3)])
    x = torch.randn(1, 256, 32, 32, device="tt")
    net.to("tt")
    _, counts = counted(lambda: net(x))
    work = [counts[f"multiplies.card{c}"] for c in range(cards)]
    assert max(work) == min(work)
    assert sum(work) == 3 * 256 * 256 * 9 * 32 * 32


def test_small_work_stays(cards, counted):
    knn.close()
    knn.mesh(range(cards))
    a, b = torch.randn(3, 4, device="tt"), torch.randn(3, 4, device="tt")
    out, counts = counted(lambda: a + b)
    assert _moves(counts) == counts["exchanges"] == 0
    assert knn.placement(out) == "Replicated"


def test_placing_by_hand(cards, close):
    x = torch.randn(6, 8)
    for dim in (0, 1, None):
        t = knn.replicate(x.to("tt")) if dim is None else knn.shard(x.to("tt"), dim)
        split = dim is not None and cards > 1
        assert knn.placement(t) == (f"Sharded(dim={dim})" if split else "Replicated")
        close(t @ t.t(), x @ x.t())
    layer = knn.colwise(nn.Linear(8, 6)).to("tt")
    where = "Sharded(dim=0)" if cards > 1 else "Replicated"
    assert knn.placement(layer.weight) == where


def test_random_numbers_do_not_depend_on_the_cards(cards):
    torch.manual_seed(7)
    x = torch.randn(64, 8, device="tt").cpu()
    state = torch.tt.get_rng_state()
    y = torch.rand(100, device="tt").cpu()
    torch.tt.set_rng_state(state)
    assert torch.equal(torch.rand(100, device="tt").cpu(), y)
    knn.close()
    knn.mesh(range(3 - cards), split_from=16)
    torch.manual_seed(7)
    assert torch.equal(torch.randn(64, 8, device="tt").cpu(), x)


def test_distributions():
    n = 40000
    for x, mean, std in (
        (torch.randn(n, device="tt"), 0, 1),
        (torch.rand(n, device="tt"), 0.5, 12**-0.5),
        (torch.empty(n, device="tt").normal_(2, 3), 2, 3),
        (torch.randint(0, 11, (n,), device="tt").float(), 5, 10**0.5),
        (torch.empty(n, device="tt").exponential_(2.0), 0.5, 0.5),
        (torch.full((n,), 0.3, device="tt").bernoulli(), 0.3, 0.21**0.5),
        (F.dropout(torch.ones(n, device="tt"), 0.2), 1, 0.5),
    ):
        assert abs(x.mean().item() - mean) < 0.05 * max(std, 0.5)
        assert abs(x.std().item() - std) < 0.05 * std
    order = torch.randperm(1000, device="tt").cpu()
    assert torch.equal(order.sort().values, torch.arange(1000))
    assert not torch.equal(order, torch.arange(1000))


def test_memory_is_given_back():
    knn.synchronize()
    held = torch.tt.memory_allocated()
    x = torch.zeros(1000, 1000, device="tt") + 1
    assert torch.tt.memory_allocated() - held >= 4_000_000
    del x
    knn.synchronize()
    assert torch.tt.memory_allocated() == held
    assert torch.tt.max_memory_allocated() >= held + 4_000_000
