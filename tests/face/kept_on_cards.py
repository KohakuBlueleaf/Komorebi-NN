"""Eager calls given from the kept ones (native/face/kept.hpp) against the same calls
made by their operators, to the bit, where something changes between two calls:

    python tests/face/kept_on_cards.py            (one card)

torch's own samples of every operator are held against it by operators_on_cards.py with
KOMOREBI_NN_KEPT_CALLS=checked, which gives each call both ways."""

import itertools
import sys
import threading

import torch
import torch.nn.functional as F
from torch import nn

import komorebi_nn
from komorebi_nn import _C

BF16 = torch.bfloat16


def given():
    return dict(_C.kept_calls())["given"]


class Net(nn.Module):
    """Products, convolutions, norms, attention, dropouts and views between them."""

    def __init__(self):
        super().__init__()
        self.image, self.norm = nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32)
        self.rows, self.heads = nn.LayerNorm(32), nn.Linear(32, 96)
        self.out, self.last = nn.Linear(32, 32), nn.Linear(32, 5)

    def forward(self, x):
        x = F.silu(self.norm(self.image(x))).flatten(2).mT
        q, k, v = (
            self.heads(self.rows(x)).unflatten(-1, (3, 2, 16)).permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)
        x = x + F.dropout(self.out(a.transpose(1, 2).flatten(2)), 0.2)
        return self.last(x.mean(1))


def training():
    """A loss a step, with an optimizer that writes the weights in place, then the
    weights and what the generator gives next."""
    torch.manual_seed(1)
    net, seen = Net().to("tt"), []
    step_of = torch.optim.AdamW(net.parameters(), 1e-2)
    for step in range(8):
        batch = 4 if step % 3 else 6  # two shapes in turns
        x, y = torch.randn(batch, 3, 16, 16, device="tt"), torch.arange(batch) % 5
        with torch.autocast("tt", dtype=BF16):
            loss = F.cross_entropy(net(x), y.to("tt"))
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        step_of.step()
        step_of.zero_grad()
        seen.append(loss.detach())
    return [*seen, *net.parameters(), torch.rand(7, device="tt")]


def learned():
    """A linear with a bias and without: its forward and its backward are both kept."""
    torch.manual_seed(8)
    x, w, g = (torch.randn(64, 64, device="tt", dtype=BF16) for _ in range(3))
    b, seen = torch.randn(64, device="tt", dtype=BF16), []
    for bias in ((), (b,)):
        leaves = [t.detach().requires_grad_() for t in (x, w, *bias)]
        for _ in range(4):
            seen += torch.autograd.grad(F.linear(*leaves), leaves, g)
    return seen


def normed():
    """Norms that a gradient follows and that none does, in turns on one x."""
    torch.manual_seed(10)
    x, w, b, g = (torch.randn(s, 64, device="tt", dtype=BF16) for s in (96, 1, 1, 96))
    seen = []
    for norm in (
        lambda x, w, b: F.layer_norm(x, (64,), w[0], b[0]),
        lambda x, w, b: F.rms_norm(x, (64,), w[0]),
    ):
        leaves = [t.detach().requires_grad_() for t in (x, w, b)]
        for _ in range(4):
            seen.append(norm(x, w, b))
            with torch.no_grad():
                seen.append(norm(*leaves))
            y = norm(*leaves)
            learnt = torch.autograd.grad(y, leaves, g, allow_unused=True)
            seen += [y, *(t for t in learnt if t is not None)]
    return seen


def attended():
    """Attentions and their gradients: plain, causal with dropout, whose gradient is
    given its numbers, with a mask, and with fewer heads of keys."""
    torch.manual_seed(9)
    q, k, v, g = (torch.randn(2, 4, 96, 32, device="tt", dtype=BF16) for _ in range(4))
    mask, seen = torch.randn(2, 1, 96, 96, device="tt") > -1, []
    for few, how in (
        (4, {}),
        (4, {"is_causal": True, "dropout_p": 0.3}),
        (4, {"attn_mask": mask}),
        (2, {"dropout_p": 0.1, "enable_gqa": True}),
    ):
        leaves = [t.detach().requires_grad_() for t in (q, k[:, :few], v[:, :few])]
        for _ in range(5):
            a = F.scaled_dot_product_attention(*leaves, **how)
            seen += [a.detach(), *torch.autograd.grad(a, leaves, g)]
    return [*seen, torch.rand(7, device="tt")]


def written():
    """A weight and its rows written between products that keep a copy of it."""
    torch.manual_seed(2)
    x, w = (torch.randn(64, 64, device="tt", dtype=BF16) for _ in range(2))
    seen = []
    for step in range(6):
        seen += [F.linear(x, w), x.t() @ w, w + w, torch.add(w, x, alpha=step)]
        w[step : step + 9] = x[:9] * step
        w.mul_(1.1)
        seen.append(w.clone())
    return seen


def into():
    """Tensors that hold something, written by copy_, out= and in place: alone, while a
    clone shares their memory, through views, over themselves, in other dtypes."""
    torch.manual_seed(10)
    x, y = (torch.randn(64, 64, device="tt", dtype=BF16) for _ in range(2))
    wide, high = torch.randn(32, 320, device="tt"), torch.zeros(320, 32, device="tt")
    out, whole = torch.zeros_like(x), torch.zeros(64, 64, device="tt", dtype=torch.int)
    seen = []
    for step in range(8):
        torch.mul(x, y, out=out)
        seen.append(out.cpu() if step % 2 else out.clone())  # shared or not next time
        torch.add(x, y, out=x if step % 3 == 2 else out)
        high.copy_(wide.t())
        wide[:, 32:192] = wide[:, :160]
        wide[1:] = wide[:-1]
        seen += [out.cpu(), high.clone(), wide.cpu(), F.linear(x, y)]
        y.mul_(0.9)  # and the copy of it that the product kept
        x.copy_(x.t())
        whole.copy_(x * 100)
        x.view(-1)[100:3000] = y.view(-1)[7:2907]
        out.t().copy_(x)
        seen += [F.linear(x, y), x.cpu(), whole.cpu(), out.cpu()]
        seen += [x.uniform_().cpu(), y.normal_().clone(), y.clamp_(-1, 1).cpu()]
    return [*seen, torch.rand(7, device="tt")]


def one_by_one():
    """Optimizers that write a tensor after the other, a convolution's weight too."""
    torch.manual_seed(11)
    seen = []
    for kind, how in ((torch.optim.Adam, {}), (torch.optim.SGD, {"momentum": 0.9})):
        net = Net().to("tt")
        step_of = kind(net.parameters(), 1e-2, foreach=False, **how)
        for _ in range(5):
            x = torch.randn(4, 3, 16, 16, device="tt")
            net(x).square().mean().backward()
            step_of.step()
            step_of.zero_grad()
        seen += net.parameters()
    return seen


def fused():
    """Steps of all parameters in one call: at a rate of each step's own, which begins
    as another number of the call does; a weight laid anew, one held by a second tensor,
    two gradients in one memory, an infinite one."""
    generator = torch.Generator().manual_seed(12)
    sizes = [(64, 64), (33, 70), (70,), (1,), (8, 3, 3, 3), (64, 64)]
    adam, sgd, adagrad = torch.optim.AdamW, torch.optim.SGD, torch.optim.Adagrad
    kinds = (
        (adam, 0.1, {"weight_decay": 0.1}),
        (torch.optim.Adam, 0.9, {"amsgrad": True, "weight_decay": 0.1}),
        (sgd, 0.9, {"momentum": 0.9, "nesterov": True}),
        (sgd, 0.5, {"maximize": True}),
        (adagrad, 0.1, {"lr_decay": 0.1}),
        (adam, torch.tensor(0.1, device="tt"), {}),
    )
    seen = []
    for (kind, rate, how), dtype in itertools.product(kinds, (torch.float32, BF16)):
        weights = [torch.randn(s, generator=generator).to(dtype) for s in sizes]
        weights = [nn.Parameter(w.to("tt")) for w in weights]
        step_of = kind(weights, rate, fused=True, **how)
        rates = torch.optim.lr_scheduler.ExponentialLR(step_of, 0.7)
        for step in range(7):
            for w, size in zip(weights, sizes, strict=True):
                w.grad = torch.randn(size, generator=generator).to("tt", dtype)
            weights[5].grad = weights[0].grad
            if step == 3:
                weights[1].data = weights[1].data.mT.clone().mT
                second = weights[0].detach().clone()
                weights[0].data = second
            if step == 5:
                weights[2].grad[3] = torch.inf
            step_of.step()
            rates.step()
        seen += [*weights, second]
        for w in weights:
            seen += [s for s in step_of.state[w].values() if torch.is_tensor(s)]
    return [x.nan_to_num(123.0) for x in seen]


def cast():
    """Casts of tensors that lie in every way, and the lists of norms."""
    generator = torch.Generator().manual_seed(13)
    x = torch.randn(4, 6, 40, 40, generator=generator).to("tt")
    seen = []
    for _ in range(4):
        for t in (x, x.mT, x[1:, ::2], x.permute(0, 2, 3, 1), x[0, 0, 0], x[:, :1]):
            t = t.detach().requires_grad_()
            for how in (BF16, torch.float32, torch.int32, torch.bool):
                y = t.to(how)
                z = t.to(how, copy=True, memory_format=torch.contiguous_format)
                seen += [y, z, torch.tensor(y.stride()), torch.tensor(z.stride())]
            t.to(BF16).square().sum().backward()
            seen += [t.grad, t.to("cpu", BF16)]
        some = [x[k % 4, k % 6] for k in range(70)]
        seen += [*torch._foreach_norm(some), *torch._foreach_norm(some, 1)]
        x = x * 1.5
    return seen


def precision():
    """The same product at other numerics."""
    torch.manual_seed(3)
    x, w = (torch.randn(96, 96, device="tt", dtype=BF16) for _ in range(2))
    seen = []
    for fidelity in ("HiFi2", "HiFi4", "HiFi2", "HiFi3", "HiFi4") * 2:
        with komorebi_nn.numerics(fidelity=fidelity):
            seen += [x @ w for _ in range(3)]
    return seen


def results():
    """Results that share memory, several results, and results written by the script."""
    torch.manual_seed(4)
    x, seen = torch.randn(32, 48, device="tt"), []
    for _ in range(4):
        top, at = x.topk(5)
        y = x * 2
        z = y.clone()
        y.add_(1)
        out = torch.empty(32, 48, device="tt")
        torch.mul(x, 3, out=out)
        torch.mul(x, 4, out=out)
        least = x.min(1)
        seen += [top, at, y, z, out, least.values, least.indices, x.relu_().clone()]
        x = x - 0.1
    return seen


def scalars():
    """Numbers that change from call to call: of Python, on the host, on the card."""
    torch.manual_seed(5)
    x, seen = torch.randn(33, 5, device="tt"), []
    for step in range(5):
        for _ in range(3):
            seen += [x * (1 + step), x * torch.tensor(1.5 * step), x + x[step, 0]]
            seen += [x.sum(step % 2), x.to(BF16 if step % 2 else torch.float32)]
    return seen


def looked_up():
    """A module's table and a plain tensor looked up and written in turns. The second
    lookup of the first, and later the 33rd after a write, begin to read a copy in rows;
    of the other the ninth after each."""
    torch.manual_seed(7)
    module = nn.Embedding(1000, 96, dtype=BF16, device="tt").requires_grad_(False)
    plain = torch.randn(1000, 96, dtype=BF16, device="tt")
    at, seen = torch.randint(0, 1000, (3, 70)).to("tt"), []
    with torch.no_grad():
        for table in (module.weight, plain):
            for step in range(4):
                seen += [nn.functional.embedding(at, table) for _ in range(40)][::8]
                table[100 * step : 100 * step + 90] = step
                seen += [nn.functional.embedding(at, table)]
                seen += [table[300:900].index_select(0, at[0] % 600)]
    return seen


def threads():
    """Two threads that give the same calls on tensors of their own."""
    torch.manual_seed(6)
    given = [torch.randn(64, 64, device="tt") for _ in range(2)]
    seen = [None, None]

    def work(k):
        x = given[k]
        for _ in range(40):
            x = torch.tanh(x @ given[k]) + x
        seen[k] = x

    both = [threading.Thread(target=work, args=(k,)) for k in range(2)]
    for one in both:
        one.start()
    for one in both:
        one.join()
    return seen


# Calls of a case given from the kept ones at least: all but the first two of a kind.
LEAST = {"learned": 24, "normed": 48, "attended": 72, "into": 60, "one_by_one": 500}
LEAST |= {"fused": 800, "cast": 300}


def main():
    wrong = 0
    # A kept call gives the bits of the one it keeps; one that is held may join others,
    # which rounds once less: tests/queue/held_in_torch.py looks at those.
    komorebi_nn.hold_calls(False)
    for case in (
        training,
        learned,
        normed,
        attended,
        written,
        into,
        one_by_one,
        fused,
        cast,
        precision,
        results,
        scalars,
        looked_up,
        threads,
    ):
        seen, count = {}, {}
        for mode in ("off", "on", "checked"):
            before = _C.keep_calls(mode)
            count[mode] = -given()
            for _ in range(2):  # most of the second round comes from what is kept
                seen[mode] = [x.detach().cpu() for x in case()]
            count[mode] += given()
            _C.keep_calls(before)
        same = all(
            torch.equal(a, b) and a.dtype == b.dtype
            for mode in ("on", "checked")
            for a, b in zip(seen["off"], seen[mode], strict=True)
        )
        fine = same and count["off"] == 0 and count["on"] >= LEAST.get(case.__name__, 1)
        wrong += not fine
        print(
            f"{case.__name__}: {'same' if fine else 'WRONG'}, given {count}", flush=True
        )
    komorebi_nn.close()
    return wrong


if __name__ == "__main__":
    sys.exit(main())
