"""What a call costs: moves, exchanges between cards, and how work is shared."""

import copy
import itertools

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


def test_gradients_are_summed_when_they_are_read(cards, counted, close):
    layers = nn.Linear(8, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 4)
    on_cpu = nn.Sequential(*layers)
    net = copy.deepcopy(on_cpu).to("tt")
    x = torch.randn(2, 64, 8)
    there = [knn.shard(part.to("tt"), 0) for part in x]
    # nothing kept, a pass given twice, gradients scaled: each card's own terms
    for part, on_tt in zip(x, there, strict=True):
        on_cpu(part).square().sum().backward()
        net(on_tt).square().sum().backward()
    for p, q in zip(net.parameters(), on_cpu.parameters(), strict=True):
        p.grad.mul_(0.5), q.grad.mul_(0.5)
        p.grad /= 3
        q.grad /= 3
    if cards > 1:
        assert {knn.placement(p.grad) for p in net.parameters()} == {"Partial(sum)"}
    _, counts = counted(lambda: [p.grad.cpu() for p in net.parameters()])
    assert counts["exchanges"] == (1 if cards > 1 else 0)
    torch.optim.AdamW(net.parameters(), fused=True).step()
    torch.optim.AdamW(on_cpu.parameters()).step()
    for p, q in zip(net.parameters(), on_cpu.parameters(), strict=True):
        assert knn.placement(p.grad) == "Replicated"
        close(p.grad, q.grad, 1e-4, 1e-4)
        close(p, q, 1e-4, 1e-4)


def test_autocast_leaves_gradients_to_one_sum(cards, counted, close):
    on_cpu = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 4))
    net = copy.deepcopy(on_cpu).to("tt")
    x = torch.randn(64, 8)
    there = knn.shard(x.to("tt"), 0)
    on_cpu(x).square().sum().backward()

    def backward():
        with torch.autocast("tt", torch.bfloat16):
            out = net(there)
        out.float().square().sum().backward()

    backward()
    if cards > 1:
        assert {knn.placement(p.grad) for p in net.parameters()} == {"Partial(sum)"}
    _, counts = counted(lambda: [p.grad.cpu() for p in net.parameters()])
    assert counts["exchanges"] == (1 if cards > 1 else 0)
    for p, q in zip(net.parameters(), on_cpu.parameters(), strict=True):
        assert p.grad.dtype == torch.float32
        close(p.grad, q.grad, 5e-2, 5e-2)


def test_a_cast_of_an_open_tensor_is_its_own(close):
    x, w = torch.randn(64, 8), torch.randn(64, 6)
    a, b = (knn.shard(t.to("tt", torch.bfloat16), 0) for t in (x, w))
    p = x.t() @ w
    y = a.t() @ b
    wide = y.float()
    y.mul_(3)
    y[1] = 5
    close(wide, p, 5e-2, 5e-2)
    y = a.t() @ b
    wide = y.float()
    wide.zero_()
    close(y.float(), p, 5e-2, 5e-2)


def test_an_open_gradient_is_a_tensor_like_any(counted, close):
    x, w = torch.randn(64, 8), torch.randn(64, 6)
    a, b = knn.shard(x.to("tt"), 0), knn.shard(w.to("tt"), 0)
    p, extra = x.t() @ w, torch.randn(8, 6)

    def product():
        return a.t() @ b

    close(product(), p, 1e-4, 1e-4)
    close(product().t(), p.t(), 1e-4, 1e-4)
    close(product()[2:5, ::2], p[2:5, ::2], 1e-4, 1e-4)
    close(product() + 2 * product().clone(), 3 * p, 1e-4, 1e-4)
    close(product() - product().t().t() * 3, -2 * p, 1e-4, 1e-4)
    close(product() * product(), p * p, 1e-4, 1e-3)
    close(product() + extra.to("tt"), p + extra, 1e-4, 1e-4)
    close(product().clamp(-1, 1), p.clamp(-1, 1), 1e-4, 1e-4)
    close(product().bfloat16().float(), p.bfloat16().float(), 1e-2, 1e-2)
    y = product()
    y[1] = 5
    q = p.clone()
    q[1] = 5
    close(y, q, 1e-4, 1e-4)
    lost, zero, copied = product(), product(), product()
    del lost
    _, counts = counted(zero.zero_)
    assert counts["exchanges"] == 0
    copied.copy_(extra)
    close(zero, torch.zeros(8, 6))
    close(copied, extra)


def test_stacking_leaves_the_parts_where_they_are(counted, close):
    x = torch.randn(3, 8, 6, 4)
    parts = [knn.shard(part.to("tt"), 0) for part in x]
    out, counts = counted(lambda: torch.stack(parts))
    assert counts["exchanges"] == 0
    close(out, x)
    close(torch.stack(parts, -1), torch.stack(tuple(x), -1))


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


def test_a_product_of_parts_cut_anywhere(close):
    """Batches cut along any dim by weights cut along any: also where the sum over the
    cards comes before the result's own shape."""
    x, w = torch.randn(2, 2, 13, 59), torch.randn(59, 44)
    for rows, inner in itertools.product((None, 0, 1, 2, 3), (None, 0, 1)):
        a, b = (
            t.to("tt") if dim is None else knn.shard(t.to("tt"), dim)
            for t, dim in ((x, rows), (w, inner))
        )
        close(a @ b, x @ w, 1e-4, 1e-4)
        close(a.flatten(0, 2) @ b, x.flatten(0, 2) @ w, 1e-4, 1e-4)
        close(a[1, 0] @ b, x[1, 0] @ w, 1e-4, 1e-4)
        close(b.t() @ a.mT, w.t() @ x.mT, 1e-4, 1e-4)


def test_a_placed_weight_stays_split(cards, close):
    """Through the calls that read it, its gradient and an optimizer's steps."""
    layer, there = nn.Linear(64, 48), nn.Linear(64, 48).to("tt")
    there.load_state_dict(layer.state_dict())
    there = knn.colwise(there)
    where = knn.placement(there.weight)
    assert cards == 1 or where.startswith("Sharded")
    x = torch.randn(32, 64)
    for m, given in ((layer, x), (there, x.to("tt"))):
        optimizer = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
        for _ in range(3):
            optimizer.zero_grad()
            m(given).square().mean().backward()
            optimizer.step()
    assert knn.placement(there.weight) == where
    close(there.weight, layer.weight, 1e-4, 1e-4)


def test_a_batch_norm_crosses_once_each_way(cards, counted, close):
    """And gives what the CPU gives, for halves of the batch that are not alike."""
    norm = nn.BatchNorm2d(8)
    there = copy.deepcopy(norm).to("tt")
    x = torch.randn(16, 8, 12, 12) * torch.linspace(0.1, 4, 16).view(-1, 1, 1, 1)
    x[8:] += 3
    # placed by hand: so small a tensor would be gathered instead
    a, b = x.clone().requires_grad_(), knn.shard(x.to("tt"), 0).requires_grad_()
    g = torch.randn_like(x)
    h = knn.shard(g.to("tt"), 0)
    y, expected = there(b), norm(a)
    _, counts = counted(lambda: there(b.detach()))
    assert counts["exchanges"] == (1 if cards > 1 else 0)
    assert counts["exchanged_bytes"] < x.nbytes / 4  # the statistics, not the batch
    norm(a.detach())
    _, counts = counted(lambda: y.backward(h))
    assert counts["exchanges"] == (1 if cards > 1 else 0)
    assert counts["exchanged_bytes"] < x.nbytes / 4
    expected.backward(g)
    close(y, expected, 1e-4, 1e-4)
    close(b.grad, a.grad, 1e-3, 1e-4)
    close(there.weight.grad, norm.weight.grad, 1e-3, 1e-3)
    close(there.bias.grad, norm.bias.grad, 1e-3, 1e-3)
    close(there.running_mean, norm.running_mean, 1e-4, 1e-4)
    close(there.running_var, norm.running_var, 1e-4, 1e-4)


def test_what_follows_a_split_does_not_cross(counted, close):
    """Dims folded into one, and constants written into."""
    x, w = torch.randn(32, 16, 64), torch.randn(64, 24)
    a, b = x.to("tt"), knn.replicate(w.to("tt"))

    def run(x, w):
        flat = x.transpose(0, 1).reshape(16, 32, 64).flatten(0, 1)
        into = torch.zeros(3, 16, 32, 64, device=x.device)
        into[1] = x.transpose(0, 1)
        return (flat * 2) @ w, into * 3

    got, counts = counted(lambda: run(a, b))
    assert counts["exchanges"] == 0
    for one, expected in zip(got, run(x, w), strict=True):
        close(one, expected, 1e-4, 1e-4)


def test_a_diagonal_is_written_where_it_is(cards, counted, close):
    """Each card has its part of a diagonal of a split tensor, along whichever dim."""
    for shape, dim in (((24, 24), 0), ((24, 24), 1), ((6, 8, 5, 8), 1), ((8, 3, 8), 2)):
        x = torch.randn(shape)
        y = knn.shard(x.to("tt"), dim)
        ends = (0, 1) if len(shape) == 2 else (len(shape) - 3, len(shape) - 1)

        def run(t, ends=ends):
            t.diagonal(0, *ends).mul_(3)
            return t.diagonal(0, *ends) + 1

        got, counts = counted(lambda y=y: run(y))
        assert counts["exchanges"] == 0
        close(got, run(x))
        close(y, x)


def test_a_split_along_rows_gives_the_same_numbers(cards, close):
    # a card's part has 16 rows a matrix: what is made of it lies in another order
    x, w, b = torch.randn(40, 32, 24), torch.randn(16, 24), torch.randn(16)
    y = torch.randn(40, 32, 16)

    def run(x, w, b, y):
        x, w = x.clone().requires_grad_(), w.clone().requires_grad_()
        out = F.linear(x, w, b)
        flat = F.linear(x.reshape(-1, 24), w).view(40, 32, 16)
        three = torch.stack([out, flat + y, out.transpose(0, 1).transpose(0, 1) * 2])
        total = F.layer_norm(three.unbind(0)[1] + three[2], (16,)) + y
        total.square().sum().backward()
        return out, flat, three, total, x.grad, w.grad

    here = run(x, w, b, y)
    split = [knn.shard(x.to("tt"), 1), w.to("tt"), b.to("tt"), knn.shard(y.to("tt"), 1)]
    for a, c in zip(run(*split), here, strict=True):
        close(a, c)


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
