"""Torch's norms and softmax on tt at a model's shapes, with their gradients, against
float64 on the CPU, and what they cost. On cards: KOMOREBI_NN_DEVICE=cards, through the
machine's card queue."""

import argparse
import copy
import time

import torch
from torch import nn

import komorebi_nn

LAST = torch.channels_last
CASES = {
    "LayerNorm of tokens": (nn.LayerNorm(1280), (4, 1024, 1280), None),
    "LayerNorm of a prompt": (nn.LayerNorm(768), (2, 77, 768), None),
    "LayerNorm, no weights": (nn.LayerNorm(1536, 1e-6, False), (2, 1024, 1536), None),
    "RMSNorm": (nn.RMSNorm(1024), (2, 512, 1024), None),
    "GroupNorm of a latent": (nn.GroupNorm(32, 320), (2, 320, 64, 64), LAST),
    "GroupNorm, channels first": (nn.GroupNorm(32, 640), (2, 640, 32, 32), None),
    "GroupNorm of an image": (nn.GroupNorm(32, 128), (1, 128, 512, 512), LAST),
    "BatchNorm": (nn.BatchNorm2d(256), (16, 256, 56, 56), LAST),
    "softmax of scores": (nn.Softmax(-1), (2, 8, 1024, 1024), None),
    "log_softmax of logits": (nn.LogSoftmax(-1), (2, 512, 32000), None),
    "softmax over channels": (nn.Softmax(1), (4, 64, 64, 64), None),
}


def away(got, right):
    """The largest error against the largest value."""
    got = got.detach().cpu().double()
    if got.shape != right.shape or not got.isfinite().all():
        return float("inf")
    return float((got - right).abs().max() / right.abs().max())


def tensors(module, shape, dtype):
    """An input of the module and a gradient for its output, on the CPU."""
    x = torch.randn(shape) * 1.5 + 0.25
    return [t.to(dtype) for t in (x, torch.randn(shape))]


def placed(tensor, lies):
    """The tensor on tt; with `lies`, channels last in rows as convolutions give it."""
    if not lies:
        return tensor.to("tt")
    n, c, h, w = tensor.shape
    rows = tensor.permute(0, 2, 3, 1).reshape(-1).to("tt")
    return rows.view(n, h, w, c).permute(0, 3, 1, 2)


def look(name, dtype, split):
    """Prints the errors of one case; its names of what is wrong."""
    module, shape, lies = CASES[name]
    host = tensors(module, shape, dtype)
    there = [placed(t, lies) for t in host]
    if split:
        there = [komorebi_nn.shard(t, 0) for t in there]
    said = []
    for (x, grad), where, kind in (
        (there, "tt", dtype),
        ([t.double() for t in host], "cpu", torch.float64),
    ):
        module = copy.deepcopy(CASES[name][0]).to(where, kind)
        x.requires_grad_()
        y = module(x)
        y.backward(grad)
        found = [("y", y.detach()), ("dx", x.grad)]
        found += [(f"d{n}", p.grad.clone()) for n, p in module.named_parameters()]
        found += [(n, b.clone()) for n, b in module.named_buffers() if b.dim()]
        said.append(found)
    # a gradient of softmax starts from its rounded result
    bound = 2**-6 if dtype == torch.bfloat16 else 2**-17
    line, wrong = [], []
    for (what, got), (_, right) in zip(*said, strict=True):
        error = away(got, right)
        line.append(f"{what} {error:.1e}")
        if not error <= bound:
            wrong.append(f"{name} {dtype}: {what} {error:.1e}")
    print(f"{name} {list(shape)} {dtype}: " + ", ".join(line), flush=True)
    return wrong


def cost(name, count):
    """Microseconds of a case's forward, and of its backward, waited for and in a
    chain, on bf16."""
    module, shape, lies = CASES[name]
    dtype = torch.bfloat16
    module = copy.deepcopy(module).to("tt", dtype)
    x, grad = (placed(t, lies) for t in tensors(module, shape, dtype))

    def forward():
        with torch.no_grad():
            module(x)

    x.requires_grad_()
    y = module(x)

    def backward():
        y.backward(grad, retain_graph=True)

    line = []
    for what, call in (("forward", forward), ("backward", backward)):
        for each in (True, False):
            call()
            komorebi_nn.synchronize()
            began = time.perf_counter()
            for _ in range(count):
                call()
                if each:
                    komorebi_nn.synchronize()
            komorebi_nn.synchronize()
            took = (time.perf_counter() - began) / count * 1e6
            line.append(f"{what} {'alone' if each else 'in a chain'} {took:.0f} us")
    print(f"{name} {list(shape)} bf16: " + ", ".join(line), flush=True)


def main():
    """The comparisons and the costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--count", type=int, default=50, help="calls of a cost")
    parser.add_argument("--only", default="", help="the cases whose names have this")
    options = parser.parse_args()
    komorebi_nn.mesh(range(options.cards))
    torch.manual_seed(3)
    wrong = []
    names = [name for name in CASES if options.only in name]
    for name in names:
        for dtype in (torch.float32, torch.bfloat16):
            wrong += look(name, dtype, split=options.cards > 1)
    for name in names if options.count else ():
        cost(name, options.count)
    print(komorebi_nn.counters())
    komorebi_nn.close()
    if wrong:
        raise SystemExit("wrong: " + "; ".join(wrong))


if __name__ == "__main__":
    main()
