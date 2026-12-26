"""Calls that a real card alone would plan, over one that computes nothing."""

import subprocess
import sys
from pathlib import Path

import pytest

GRADIENT_OF_ROWS_APART = """
    base = torch.zeros(1, 1024, 48, device="tt", dtype=torch.bfloat16)
    x = torch.zeros(1, 64, 32, device="tt", dtype=torch.bfloat16)
    w = torch.zeros(48, 32, device="tt", dtype=torch.bfloat16)
    every = [True, True, True]
    torch.ops.aten.linear_backward(x, base[:, ::16], w, every)
"""
TRAINING = """
    from torch import nn
    layer = nn.TransformerEncoderLayer(1024, 16, 4096, batch_first=True, device="tt")
    optimizer = torch.optim.AdamW(layer.parameters())
    with torch.autocast("tt", dtype=torch.bfloat16):
        y = layer(torch.zeros(8, 1024, 1024, device="tt"))
    y[:, ::16].sum().backward()
    optimizer.step()
"""


@pytest.mark.parametrize("script", [GRADIENT_OF_ROWS_APART, TRAINING])
def test_a_script_is_planned(script):
    """In a process of its own: what goes wrong here may end it."""
    lines = ["import torch", "from pretended import open_pretended"]
    lines += ["calls = open_pretended()", *(line[4:] for line in script.splitlines())]
    lines += ["torch.tt.synchronize()", "assert calls, 'none was given'"]
    ran = subprocess.run(
        [sys.executable, "-c", "\n".join(lines)],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert ran.returncode == 0, ran.stderr[-2000:]
