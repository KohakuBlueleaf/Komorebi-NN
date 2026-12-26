"""Networks forward, backward and through optimizer steps, against the CPU."""

import copy
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import komorebi_nn as knn


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, stride=2, padding=1, groups=2, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(16, 5)

    def forward(self, x):
        return self.head(self.body(x))


class Transformer(nn.Module):
    """An embedding tied to the head, attention from one projection, and a gated MLP."""

    def __init__(self, vocab=32, width=16, heads=4):
        super().__init__()
        self.heads = heads
        self.embed = nn.Embedding(vocab, width)
        self.norms = nn.ModuleList([nn.LayerNorm(width), nn.RMSNorm(width)])
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(2 * width, width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, ids):
        x = self.embed(ids)
        b, s, d = x.shape
        qkv = self.qkv(self.norms[0](x)).view(b, s, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, s, d))
        a, gate = self.up(self.norms[1](x)).chunk(2, -1)
        return self.head(x + self.down(a * F.silu(gate)))


class Block(nn.Module):
    """A U-Net block: conv, group norm, SiLU, conv and a sum with its input."""

    def __init__(self, channels, attention):
        super().__init__()
        self.a = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.GroupNorm(4, channels)
        self.b = nn.Conv2d(channels, channels, 3, padding=1)
        self.q = nn.Linear(channels, 3 * channels) if attention else None

    def forward(self, x):
        x = x + self.b(F.silu(self.norm(self.a(x))))
        if self.q is None:
            return x
        flat = x.flatten(2).transpose(1, 2)
        q, k, v = (
            t.unflatten(2, (4, -1)).transpose(1, 2)
            for t in self.q(flat).chunk(3, dim=-1)
        )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return x + y.transpose(1, 2).unflatten(2, x.shape[2:])


def _images():
    return torch.randn(4, 3, 16, 16), torch.randint(0, 5, (4,))


def _tokens():
    ids = torch.randint(0, 32, (3, 9))
    return ids[:, :-1], ids[:, 1:]


def _loss(model, x, y):
    out = model(x)
    return F.cross_entropy(out.flatten(0, -2), y.flatten())


# eps: some biases have a gradient of 0 but for rounding, which Adam would scale up.
OPTIMIZERS = {
    "sgd": lambda p: torch.optim.SGD(p, 0.05, momentum=0.9, weight_decay=0.01),
    "adamw": lambda p: torch.optim.AdamW(p, 1e-3, eps=1e-4),
    "adamw_fused": lambda p: torch.optim.AdamW(p, 1e-3, eps=1e-4, fused=True),
    "adam_amsgrad": lambda p: torch.optim.Adam(
        p, 1e-3, eps=1e-4, amsgrad=True, fused=True
    ),
    "sgd_fused": lambda p: torch.optim.SGD(p, 0.05, momentum=0.9, fused=True),
}


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("network, data", [(ConvNet, _images), (Transformer, _tokens)])
def test_training(network, data, optimizer, close):
    cpu = network()
    tt = copy.deepcopy(cpu).to("tt")
    x, y = data()
    steps = [OPTIMIZERS[optimizer](m.parameters()) for m in (cpu, tt)]
    for _ in range(3):
        losses = []
        for model, step in zip((cpu, tt), steps, strict=True):
            device = next(model.parameters()).device
            loss = _loss(model, x.to(device), y.to(device))
            step.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            losses.append(loss)
        close(losses[1], losses[0], 1e-4, 1e-5)
        for p, q in zip(tt.parameters(), cpu.parameters(), strict=True):
            close(p.grad, q.grad, 1e-3, 1e-5)
        for step in steps:
            step.step()
    for p, q in zip(tt.state_dict().values(), cpu.state_dict().values(), strict=True):
        close(p, q, 1e-3, 1e-4)
    cpu.eval(), tt.eval()
    close(tt(x.to("tt")), cpu(x), 1e-3, 1e-4)


def test_tied_weights_stay_tied():
    model = Transformer().to("tt")
    assert model.head.weight is model.embed.weight


@pytest.mark.parametrize("attention", [False, True])
def test_unet_block_moves_nothing(attention, close, counted):
    cpu = Block(16, attention)
    tt = copy.deepcopy(cpu).to("tt")
    x, y = torch.randn(2, 16, 8, 8), torch.randn(2, 16, 8, 8)
    a, b = x.clone().requires_grad_(), x.to("tt").requires_grad_()
    F.mse_loss(cpu(a), y).backward()
    target = y.to("tt")

    def step():
        out = tt(b)
        F.mse_loss(out, target).backward()
        return out

    step()  # which lays the convolutions' weights out, once
    tt.zero_grad(), setattr(b, "grad", None)
    out, counts = counted(step)
    assert counts.get("move", 0) == 0
    close(out, cpu(x), 1e-4, 1e-5)
    close(b.grad, a.grad, 1e-3, 1e-6)
    for p, q in zip(tt.parameters(), cpu.parameters(), strict=True):
        close(p.grad, q.grad, 1e-3, 1e-5)


def test_autocast(close):
    cpu = Transformer()
    tt = copy.deepcopy(cpu).to("tt")
    x, y = _tokens()
    with torch.autocast("tt", dtype=torch.bfloat16):
        hidden = tt.qkv(tt.embed(x.to("tt")))
        loss = _loss(tt, x.to("tt"), y.to("tt"))
    assert hidden.dtype == torch.bfloat16 and loss.dtype == torch.float32
    loss.backward()
    expected = _loss(cpu, x, y)
    expected.backward()
    close(loss, expected, 0.05, 0.05)
    assert tt.qkv.weight.grad.dtype == torch.float32


def test_unseen_shapes_and_checkpointing(close):
    cpu = Transformer()
    tt = copy.deepcopy(cpu).to("tt")
    for b, s in ((1, 1), (2, 7), (5, 3)):
        ids = torch.randint(0, 32, (b, s))
        close(tt(ids.to("tt")), cpu(ids), 1e-4, 1e-4)
        run = torch.utils.checkpoint.checkpoint(tt, ids.to("tt"), use_reentrant=False)
        run.sum().backward()


def test_second_derivatives(close):
    x = torch.randn(3, 4)
    results = []
    for device in ("cpu", "tt"):
        torch.manual_seed(1)
        net = nn.Sequential(nn.Linear(4, 6), nn.LayerNorm(6), nn.Tanh()).to(device)
        with torch.no_grad():
            for i, p in enumerate(net.parameters()):
                p.copy_(
                    torch.randn(p.shape, generator=torch.Generator().manual_seed(i))
                )
        z = x.clone().to(device).requires_grad_()
        (g,) = torch.autograd.grad(net(z).square().sum(), z, create_graph=True)
        g.square().sum().backward()
        results.append(z.grad)
    close(results[1], results[0], 1e-3, 1e-3)


@pytest.mark.parametrize("network", [nn.LSTM, nn.GRU, nn.RNN])
def test_recurrent(network, close):
    cpu = network(6, 8, num_layers=2, bidirectional=True)
    tt = copy.deepcopy(cpu).to("tt")
    x = torch.randn(5, 3, 6)
    a, b = cpu(x)[0], tt(x.to("tt"))[0]
    close(b, a, 1e-4, 1e-5)
    a.square().sum().backward()
    b.square().sum().backward()
    for p, q in zip(tt.parameters(), cpu.parameters(), strict=True):
        close(p.grad, q.grad, 1e-3, 1e-4)


def test_torch_encoder(close):
    layer = nn.TransformerEncoderLayer(8, 2, 16, dropout=0, batch_first=True)
    cpu = nn.TransformerEncoder(layer, 2)
    tt = copy.deepcopy(cpu).to("tt")
    x = torch.randn(2, 5, 8)
    mask = torch.arange(5) >= torch.tensor([[5], [3]])
    keep = ~mask
    for training in (True, False):
        cpu.train(training), tt.train(training)
        with torch.set_grad_enabled(training):
            a = cpu(x, src_key_padding_mask=mask)
            b = tt(x.to("tt"), src_key_padding_mask=mask.to("tt"))
        close(b.cpu()[keep], a[keep], 1e-4, 1e-4)


def test_pinned_batches():
    data = torch.utils.data.TensorDataset(torch.randn(8, 3))
    loader = torch.utils.data.DataLoader(data, batch_size=4, pin_memory=True)
    assert sum(x.to("tt", non_blocking=True).shape[0] for (x,) in loader) == 8


def test_calls_of_older_scripts(close):
    model = nn.Linear(4, 3).to("tt")
    x = torch.randn(2, 4, device="tt")
    expected = model(x).cpu()
    close(knn.capture(model, x)(x), expected)
    close(torch.compile(model, backend="tt")(x), expected)
    close(torch.compile(model)(x), expected)


def test_each_call_has_the_numerics_of_its_scope(close):
    model = nn.Linear(4, 3).to("tt")
    seen = []

    class Seen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            seen.append(knn.current_numerics().fidelity)
            return grad

    base = knn.current_numerics()
    assert base == knn.plain.Numerics("HiFi2", False, False)
    x = torch.randn(2, 4, device="tt", requires_grad=True)
    with knn.numerics(fidelity="HiFi3") as outer:
        with knn.numerics(approx=True):
            assert knn.current_numerics() == knn.plain.Numerics("HiFi3", True, False)
        assert knn.current_numerics() == outer
        with ThreadPoolExecutor(1) as other:
            assert other.submit(knn.current_numerics).result() == base
        Seen.apply(model(x)).sum().backward()
    assert seen == ["HiFi3"]
    assert knn.current_numerics() == base
    undo = knn.numerics_for(model, fidelity="HiFi4")
    close(model(x), nn.Linear.forward(model, x).cpu())
    undo()
    with pytest.raises(ValueError, match="fidelity"):
        knn.numerics(fidelity="HiFi5")


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_ctc(reduction, close):
    logits = torch.randn(12, 3, 6)
    targets = torch.tensor([[1, 2, 2, 5], [3, 3, 3, 3], [4, 0, 0, 0]])
    lengths = (torch.tensor([12, 10, 9]), torch.tensor([4, 4, 1]))
    results = []
    for device in ("cpu", "tt"):
        x = logits.clone().to(device).requires_grad_()
        loss = F.ctc_loss(
            x.log_softmax(2), targets.to(device), *lengths, reduction=reduction
        )
        loss.backward()
        results.append((loss, x.grad))
    close(results[1][0], results[0][0], 1e-4, 1e-4)
    close(results[1][1], results[0][1], 1e-3, 1e-4)


def test_data_between_devices(close):
    """Offloading assigns .data: the parameter stays the object it was."""
    model = torch.nn.Linear(6, 5)
    weight, x = model.weight, torch.randn(3, 6)
    want = model(x)
    for device in ("tt", "cpu", "tt"):
        for p in model.parameters():
            p.data = p.data.to(device)
        assert model.weight is weight and weight.device.type == device
        close(model(x.to(device)), want)
    model(x.to("tt")).sum().backward()
    assert weight.grad.device.type == "tt"
    assert model.to("cpu").weight is weight and weight.grad.device.type == "cpu"
