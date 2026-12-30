"""Microseconds of a linear's gradients among many in a row, bf16, one card: the
weight's alone, with the bias', all three together, and the forward."""

import torch
import torch.nn.functional as F
from conv_gradients import in_a_row

import komorebi_nn

ROWS = (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
SHAPES = [  # the leading dims, inputs, outputs
    *(((rows,), wide, wide) for wide in (320, 1280) for rows in ROWS),
    ((64, 256), 256, 256),
    ((64, 256), 256, 768),
    ((64, 256), 256, 1024),
    ((64, 256), 1024, 256),
]


def measure(lead, inputs, outputs):
    """The four times of a shape, in the table's order."""
    x, grad, w, b = (
        torch.randn(*sizes).bfloat16().to("tt")
        for sizes in ((*lead, inputs), (*lead, outputs), (outputs, inputs), (outputs,))
    )

    def gradients(*wanted):
        return torch.ops.aten.linear_backward(x, grad, w, wanted)

    times = 24 if x.numel() < 1 << 22 else 8
    return [
        in_a_row(lambda: gradients(False, True, False), times),
        in_a_row(lambda: gradients(False, True, True), times),
        in_a_row(lambda: gradients(True, True, True), times),
        in_a_row(lambda: F.linear(x, w, b), times),
    ]


def main():
    """Prints the table."""
    print("| Rows, inputs to outputs | Weight | And bias | All three | Forward |")
    print("|---|---:|---:|---:|---:|")
    with torch.no_grad():
        for lead, inputs, outputs in SHAPES:
            said = f"{' x '.join(f'{n:,}' for n in lead)}, {inputs:,} to {outputs:,}"
            times = measure(lead, inputs, outputs)
            print(
                f"| {said} | {' | '.join(f'{us:,.0f}' for us in times)} |", flush=True
            )
    komorebi_nn.close()


if __name__ == "__main__":
    main()
