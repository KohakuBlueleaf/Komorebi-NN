"""What a script written for another device meets first on tt: torch.autocast as it
stands, a tensor that is too large, a process that is forked, a card in use."""

import threading
import warnings

import pytest
import torch
from torch import nn


@pytest.mark.parametrize("given", [{}, {"dtype": torch.float16}])
@pytest.mark.parametrize("apart", [False, True], ids=["here", "thread"])
def test_autocast_is_in_bf16(given, apart):
    """Also in another thread: torch keeps the default dtype for each."""
    layer, x = nn.Linear(8, 8).to("tt"), torch.ones(2, 8, device="tt")
    seen = []

    def run():
        with torch.autocast("tt", **given):
            seen.append(layer(x).dtype)

        @torch.autocast("tt", **given)
        def called():
            return layer(x).dtype

        seen.append(called())
        seen.append(torch.compile(called)())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if apart:
            thread = threading.Thread(target=run)
            thread.start()
            thread.join()
        else:
            run()
    assert seen == [torch.bfloat16] * 3


def test_autocast_of_another_dtype_or_device():
    layer, x = nn.Linear(8, 8).to("tt"), torch.ones(2, 8, device="tt")
    with pytest.warns(UserWarning, match="not supported"):
        with torch.autocast("tt", dtype=torch.float64):
            assert layer(x).dtype == torch.float32
    with torch.autocast("tt", enabled=False):
        assert layer(x).dtype == torch.float32
    with torch.autocast("cpu") as on_cpu:
        assert on_cpu.fast_dtype == torch.bfloat16
    with torch.autocast("cpu", dtype=torch.float16) as on_cpu:
        assert on_cpu.fast_dtype == torch.float16
