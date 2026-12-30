"""Torch operators that only move elements, on tt against the CPU bit for bit, and what
one costs as Python sees it. Without a card: KOMOREBI_NN_DEVICE=host."""

import argparse
import time

import torch

import komorebi_nn


def operators(x, other, index, rows):
    """Each operator's result by name, on the device of its arguments."""
    yield "view", x.view(6, 20, 77)
    yield "transpose", x.transpose(1, 2)
    yield "transpose, reshape", x.transpose(1, 2).reshape(4, -1)
    yield "permute, contiguous", x.permute(2, 0, 1).contiguous()
    yield "slice", x[1:, 3:30, 5::3]
    yield "flip", x.flip(0, 2)
    yield "expand, clone", x[:, :1].expand(-1, 5, -1).clone()
    yield "cat", torch.cat([x, other], 1)
    yield "cat of a view", torch.cat([x.transpose(1, 2), x.transpose(1, 2)], 2)
    yield "stack", torch.stack([x, x], 1)
    lines = x[:, :32, :64].clone(), x[:, 8:, :64].clone()  # two heads of 32 in each
    heads = [t.view(3, 32, 2, 32) for t in lines]
    yield "stack of heads", torch.stack(heads, 2)
    yield "stack of turned heads", torch.stack([t.transpose(1, 2) for t in heads])
    yield "cat of heads", torch.cat(heads, 2).view(3, 32, -1)
    yield "index_select", x.index_select(1, index)
    yield "gather", x.gather(2, rows)
    yield "repeat", x.repeat(1, 2, 1)
    yield "repeat, last dim", x.repeat(1, 1, 4)
    y = x.clone()
    y[:, 2:9, ::2] = other[:, :7, ::2]
    yield "assignment to a slice", y
    y = x.clone()
    y.transpose(1, 2)[:, 4:8] = other.transpose(1, 2)[:, 4:8, :1]
    yield "assignment through a transpose", y


def compare(dtype):
    """The names of the operators whose result on tt is not the CPU's."""
    if dtype.is_floating_point:
        x = torch.randn(3, 40, 77, dtype=dtype, device="tt")
        other = torch.randn(3, 11, 77, dtype=dtype, device="tt")
    else:
        x = torch.randint(0, 200, (3, 40, 77), dtype=dtype).to("tt")
        other = torch.randint(0, 200, (3, 11, 77), dtype=dtype).to("tt")
    index = torch.tensor([39, 0, 7, 7, 21])
    rows = torch.randint(0, 77, (3, 40, 9))
    here = operators(x, other, index.to("tt"), rows.to("tt"))
    there = operators(x.cpu(), other.cpu(), index, rows)
    wrong, names = [], []
    for (name, got), (_, right) in zip(here, there, strict=True):
        names.append(name)
        if got.shape != right.shape or not torch.equal(got.cpu(), right):
            wrong.append(name)
    print(f"{dtype}: {len(names)} operators, wrong {wrong}")
    return wrong


def cost(count):
    """Microseconds of an operator: waited for, in a chain, and Python's own part."""
    for shape in ((32, 32), (1024, 1024)):
        x = torch.randn(shape, dtype=torch.bfloat16, device="tt")
        for name, step in (
            ("whole pages copied", lambda t: torch.cat([t[:32], t[32:]])),
            ("flip of the rows", lambda t: t.flip(0)),
        ):
            for _ in range(20):
                x = step(x)
            komorebi_nn.synchronize()
            began = time.perf_counter()
            for _ in range(count):
                step(x)
                komorebi_nn.synchronize()
            alone = (time.perf_counter() - began) / count * 1e6
            given = 0
            for _ in range(20):  # so few that the list has room for them
                began = time.perf_counter()
                for _ in range(40):
                    x = step(x)
                given += (time.perf_counter() - began) / 800 * 1e6
                komorebi_nn.synchronize()
            began = time.perf_counter()
            for _ in range(count):
                x = step(x)
            komorebi_nn.synchronize()
            chain = (time.perf_counter() - began) / count * 1e6
            print(
                f"{name} of {list(shape)} bf16: alone {alone:.1f} us, in a chain "
                f"{chain:.1f} us; Python and the host give one in {given:.1f} us"
            )


def main():
    """The comparison, then an operator that has no kernel, then the costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--split-from", type=int, default=None, help="bytes")
    parser.add_argument("--count", type=int, default=2000, help="calls of a cost")
    parser.add_argument("--end", default="close", help="close, leave, keep or raise")
    options = parser.parse_args()
    began = time.perf_counter()
    komorebi_nn.mesh(range(options.cards), split_from=options.split_from)
    print(f"{options.cards} card(s), open after {time.perf_counter() - began:.1f} s")
    torch.manual_seed(3)
    wrong = []
    for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.uint8):
        wrong += compare(dtype)
    x = torch.randn(8, 8, device="tt")
    try:
        print("x + x:", (x + x).cpu().sum())
    except RuntimeError as error:
        print("x + x:", str(error).splitlines()[0])
    print("x is still right:", torch.equal(x.t().cpu(), x.cpu().t()))
    cost(options.count)
    print(komorebi_nn.counters())
    if options.end == "raise":
        raise SystemExit("ended by an exception, the device open")
    if options.end == "keep":  # a tensor that outlives the device
        komorebi_nn.kept = x
    if options.end in ("close", "keep"):
        komorebi_nn.close()
    if wrong:
        raise SystemExit(f"wrong: {wrong}")


if __name__ == "__main__":
    main()
