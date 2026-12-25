"""Every test runs on one pretended card and on two, where nearly all is split."""

import os

import pytest
import torch

import komorebi_nn as knn

os.environ.setdefault("KOMOREBI_NN_DEVICE", "host")
torch.set_num_threads(1)  # each of xdist's processes would take every core


@pytest.fixture(autouse=True, params=[1, 2], ids=["1card", "2cards"])
def cards(request):
    knn.close()
    knn.mesh(range(request.param), split_from=16)
    torch.manual_seed(0)
    return request.param


@pytest.fixture
def close():
    """close(tt, cpu): the same dtype, shape and values."""

    def check(result, expected, rtol=1e-5, atol=1e-5):
        torch.testing.assert_close(
            result.detach().cpu(), expected.detach(), rtol=rtol, atol=atol
        )

    return check


@pytest.fixture
def counted():
    """counted(fn): fn's result, and the device's counts over it."""

    def run(fn):
        knn.synchronize()
        before = knn.counters()
        result = fn()
        after = knn.counters()
        return result, {k: after[k] - before.get(k, 0) for k in after}

    return run
