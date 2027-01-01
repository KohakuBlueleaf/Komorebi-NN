"""torchvision's operators on tt, and that none of it is loaded for them."""

import subprocess
import sys

import pytest
import torch


def test_torchvision_is_not_asked_for():
    code = (
        "import sys; sys.modules['torchvision'] = None; import torch, komorebi_nn; "
        "assert torch.ones(2, device='tt').sum().item() == 2; komorebi_nn.close()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def boxes(n, high, wide):
    low = torch.rand(n, 2) * torch.tensor([wide / 2, high / 2])
    return torch.cat([low, low + 1 + torch.rand(n, 2) * min(high, wide) / 2], 1)


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("threshold", [0.0, 1 / 3, 0.5, 1.0])
def test_nms(whole, threshold):
    ops = pytest.importorskip("torchvision.ops")
    for n in (0, 1, 33, 700):
        b, s = boxes(n, 40, 40), (torch.rand(n) * 16).round()
        b = b.round() if whole else b  # then overlaps of exactly the threshold
        kinds = torch.randint(0, 3, (n,))
        on = [t.to("tt") for t in (b, s, kinds)]
        assert torch.equal(ops.nms(*on[:2], threshold).cpu(), ops.nms(b, s, threshold))
        got = ops.batched_nms(*on, threshold)
        assert torch.equal(got.cpu(), ops.batched_nms(b, s, kinds, threshold))


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("samples", [-1, 2])
def test_roi_align(close, aligned, samples):
    ops = pytest.importorskip("torchvision.ops")
    for n in (0, 5, 40):
        x = torch.randn(3, 5, 24, 30)
        rois = torch.cat([torch.randint(0, 3, (n, 1)).float(), boxes(n, 48, 60)], 1)
        results = []
        for device in ("cpu", "tt"):
            a = x.clone().to(device).requires_grad_()
            y = ops.roi_align(a, rois.to(device), (7, 3), 0.5, samples, aligned)
            (y * y).sum().backward()
            results.append((y, a.grad))
        close(results[1][0], results[0][0], atol=1e-4)
        close(results[1][1], results[0][1], rtol=1e-4, atol=1e-3)
