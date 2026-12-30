"""Whether a bf16 image passes a convolution at HiFi2 with all eight bits: a weight that
is one 1 an output and else zeros gives the image's own numbers, bit for bit. Ends with
1 when one is off. Without a card: KOMOREBI_NN_DEVICE=host."""

import argparse
import itertools
import sys

import torch
import torch.nn.functional as F

import komorebi_nn

# channels in and out, and groups
CHANNELS = (
    (1, 1, 1),
    (1, 3, 1),
    (3, 1, 1),
    (1, 64, 1),
    (32, 1, 1),
    (40, 70, 1),
    (64, 64, 1),
    (3, 3, 3),
    (40, 40, 40),
    (64, 128, 2),
)
KERNELS = (1, 1), (2, 2), (3, 1), (3, 2), (5, 1)  # and strides
SIZES = (32, 32), (37, 50)


def ones(inputs, outputs, groups, kernel):
    """Output o takes one of its group's inputs, at one tap."""
    each = inputs // groups
    weight = torch.zeros(outputs, each, kernel, kernel, dtype=torch.bfloat16)
    for o in range(outputs):
        weight[o, o % each, o % kernel, (o + 1) % kernel] = 1
    return weight


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.manual_seed(7)
    cases = off = 0
    for channels, (kernel, stride), size in itertools.product(CHANNELS, KERNELS, SIZES):
        inputs, outputs, groups = channels
        x = torch.randn(2, inputs, *size, dtype=torch.bfloat16)
        weight = ones(inputs, outputs, groups, kernel)
        how = {"stride": stride, "padding": kernel // 2, "groups": groups}
        right = F.conv2d(x.float(), weight.float(), **how)
        got = F.conv2d(x.to("tt"), weight.to("tt"), **how).cpu().float()
        cases += 1
        wrong = (got != right).float().mean().item()
        if wrong:
            off += 1
            print(f"{channels} k{kernel} s{stride} {size}: {wrong:.1%} of the numbers")
    print(f"{cases} cases, {off} off")
    komorebi_nn.close()
    return off > 0


if __name__ == "__main__":
    sys.exit(main())
