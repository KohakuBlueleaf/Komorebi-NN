"""A small convolutional block on tt beside the same block on the CPU: python
conv_block.py [--cards 2]. KOMOREBI_NN_DEVICE=cards runs it on Tenstorrent cards."""

import argparse
import copy
import time

import torch
from torch import nn
from torch.nn import functional

import komorebi_nn


class Block(nn.Module):
    """Convolutions of an image, its channels mixed by their products, a linear head."""

    def __init__(self, channels, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.down = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.wide = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=4)
        self.line = nn.Conv1d(channels, channels, 5, padding=2, bias=False)
        self.head = nn.Linear(channels, classes)

    def forward(self, x):
        """[N, 3, H, W] to [N, channels, classes]."""
        x = self.down(self.stem(x).relu())
        x = (x + self.wide(x.relu())).relu()
        x = self.line(x.flatten(2))  # [N, channels, pixels]
        alike = x @ x.transpose(1, 2) / x.shape[2]
        return self.head(alike)


def error(got, right):
    """The largest and the rms difference, in units of the right answer's rms."""
    miss = (got.double().cpu() - right.double()) / right.double().square().mean().sqrt()
    return miss.abs().max().item(), miss.square().mean().sqrt().item()


def main():
    """Prints each layer's and the block's difference from float64 on the CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    options = parser.parse_args()
    if options.cards > 1:  # one card opens by itself
        komorebi_nn.mesh(range(options.cards))
    torch.manual_seed(0)
    block = Block(options.channels, 10)
    image = torch.randn(options.batch, 3, options.size, options.size)
    volume, kernel = torch.randn(2, 32, 6, 20, 20), torch.randn(48, 32, 3, 3, 3)
    a, b = torch.randn(3, 200, 300), torch.randn(300, 170)
    for dtype in (torch.float32, torch.bfloat16):
        typed = copy.deepcopy(block).to(dtype)
        there, here = copy.deepcopy(typed).double(), typed.to("tt")
        x = image.to(dtype)
        with torch.no_grad():
            results = {
                "conv3d": [
                    functional.conv3d(volume.to(dtype).to(d), kernel.to(dtype).to(d))
                    for d in ("tt", torch.float64)
                ],
                "a @ b": [
                    a.to(dtype).to(d) @ b.to(dtype).to(d) for d in ("tt", torch.float64)
                ],
                "stem": [here.stem(x.to("tt")), there.stem(x.double())],
                "block": [here(x.to("tt")), there(x.double())],
            }
            for name, (got, right) in results.items():
                most, rms = error(got, right)
                print(f"{dtype} {name}: largest {most:.1e}, rms {rms:.1e}")
            x = x.to("tt")
            here(x)
            host = 0.0
            for _ in range(
                100
            ):  # the queue empty, so that nothing waits for room in it
                komorebi_nn.synchronize()
                began = time.perf_counter()
                here(x)
                host += time.perf_counter() - began
            komorebi_nn.synchronize()
            began = time.perf_counter()
            for _ in range(100):
                here(x)
            given = time.perf_counter() - began
            komorebi_nn.synchronize()
            took = time.perf_counter() - began
        print(
            f"{dtype} block: {took * 1e4:.0f} us one after another; the host works "
            f"{host * 1e4:.0f} us on one and waits {(given - host) * 1e4:.0f} for room "
            f"in the queue"
        )
    print(komorebi_nn.counters())


if __name__ == "__main__":
    main()
