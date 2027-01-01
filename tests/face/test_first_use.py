"""What a script written for another device meets first on tt: torch.autocast as it
stands, a tensor that is too large, a process that is forked, a card in use."""

import threading
import warnings

import pytest
import torch
import torch.nn.functional as F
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


TOO_LARGE = {
    "zeros": lambda n, m: torch.zeros(n, m, device="tt") + 1,
    "randn": lambda n, m: torch.randn(n, m, device="tt"),
    "bf16": lambda n, m: torch.rand(2 * n, m, device="tt", dtype=torch.bfloat16),
    "randint": lambda n, m: torch.randint(9, (n, m), device="tt"),
    "complex": lambda n, m: torch.randn(n, m, device="tt", dtype=torch.complex64),
    "bernoulli_": lambda n, m: torch.empty(4 * n, m, device="tt").bernoulli_(),
    "dropout": lambda n, m: F.dropout(torch.ones(1, 1, device="tt").expand(n, m)),
    "randperm": lambda n, m: torch.randperm(n * m, device="tt"),
    "linspace": lambda n, m: torch.linspace(0, 1, n * m, device="tt"),
    "logspace": lambda n, m: torch.logspace(0, 1, n * m, device="tt"),
    "indices": lambda n, m: torch.tril_indices(n, m, device="tt"),
    "upload": lambda n, m: torch.ones(1).expand(n, m).to("tt"),
    "linear": lambda n, m: nn.Linear(n, m, device="tt"),
    "product": lambda n, m: torch.ones(n, 1, device="tt") @ torch.ones(1, m).to("tt"),
}


@pytest.mark.parametrize("name", TOO_LARGE)
def test_a_tensor_larger_than_the_cards(name):
    """torch's OutOfMemoryError, whatever else would fail at that size, and at once: a
    script that halves its batch on it goes on."""
    columns = 1 << 17
    rows = 2 * torch.tt.mem_get_info()[1] // (4 * columns)
    with pytest.raises(torch.OutOfMemoryError):
        TOO_LARGE[name](rows, columns)
    assert torch.rand(3, device="tt").shape == (3,)
