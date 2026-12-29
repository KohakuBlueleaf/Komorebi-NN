"""Microseconds of a convolution's gradients among many in a row, bf16, one card: the
weight's alone and asked in fp32, all three together, and the forward."""

import statistics
import time

import torch
import torch.nn.functional as F

import komorebi_nn

SHAPES = [  # images, side, channels, kernel, stride
    (1, 16, 320, 3, 1),
    (1, 64, 320, 3, 1),
    (1, 256, 320, 3, 1),
    (1, 8, 1280, 3, 1),
    (1, 32, 1280, 3, 1),
    (16, 16, 64, 3, 1),
    (16, 64, 64, 3, 1),
    (1, 64, 320, 3, 2),
    (16, 64, 64, 3, 2),
    (1, 64, 320, 1, 1),
    (1, 8, 1280, 1, 1),
]


def in_a_row(call, times=32):
    """The median of five rounds of `times` calls, microseconds a call."""
    for _ in range(3):
        call()
    komorebi_nn.synchronize()
    rounds = []
    for _ in range(5):
        began = time.perf_counter()
        for _ in range(times):
            call()
        komorebi_nn.synchronize()
        rounds.append((time.perf_counter() - began) / times * 1e6)
    return statistics.median(rounds)


def measure(images, side, channels, kernel, stride):
    """The four times of a shape, in the table's order."""
    pad = kernel // 2
    out = (side + 2 * pad - kernel) // stride + 1
    lies = {"device": "tt", "memory_format": torch.channels_last}
    x = torch.randn(images, channels, side, side).bfloat16().to(**lies)
    grad = torch.randn(images, channels, out, out).bfloat16().to(**lies)
    w = torch.randn(channels, channels, kernel, kernel).bfloat16().to("tt")
    how = [stride] * 2, [pad] * 2, [1, 1], False

    def gradients(wanted, dtype):
        given = grad, x, w, *how, 1, wanted, dtype
        return komorebi_nn._C.convolution_gradients(*given)

    weight = (False, True, False)
    return [
        in_a_row(lambda: gradients(weight, torch.bfloat16)),
        in_a_row(lambda: gradients(weight, torch.float32)),
        in_a_row(lambda: gradients((True, True, True), torch.bfloat16)),
        in_a_row(lambda: F.conv2d(x, w, None, stride, pad)),
    ]


def main():
    """Prints the table."""
    print(
        "| Images, side, channels, kernel, stride | weight | in fp32 | all | forward |"
    )
    print("|---|---:|---:|---:|---:|")
    with torch.no_grad():
        for shape in SHAPES:
            row = " | ".join(f"{us:,.0f}" for us in measure(*shape))
            print(f"| {', '.join(map(str, shape))} | {row} |", flush=True)
    komorebi_nn.close()


if __name__ == "__main__":
    main()
