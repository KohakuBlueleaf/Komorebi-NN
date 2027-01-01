"""What a script written for another device meets first on tt: torch.autocast as it
stands, a tensor that is too large, a process that is forked, a card in use."""

import os
import subprocess
import sys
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


class Moved(torch.utils.data.Dataset):
    """What a worker makes of a tensor that it moves to tt, or has from its parent."""

    def __init__(self, held):
        self.held = held

    def __len__(self):
        return 2

    def __getitem__(self, at):
        return (self.held + 1 if at else torch.ones(3).to("tt")).cpu()


@pytest.mark.parametrize("at", [0, 1], ids=["moved", "held"])
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_a_forked_worker_is_told_what_to_do(at):
    """The open cards are the parent's: cuda's sentence, and the parent goes on."""
    x = torch.ones(3, device="tt") + 1
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(Moved(x), [at]),
        num_workers=1,
        multiprocessing_context="fork",
    )
    with pytest.raises(RuntimeError, match="Cannot re-initialize tt in forked"):
        next(iter(loader))
    assert (x + 1).tolist() == [3, 3, 3]
    assert not torch.tt._is_in_bad_fork()


FORKED = """
import os, sys, torch
if sys.argv[1] == "opened":
    x = torch.ones(3, device="tt") + 1
child = os.fork()
if child == 0:
    bad = torch.tt._is_in_bad_fork()
    torch.manual_seed(1)
    torch.tt.synchronize()
    if bad:
        del x
        sys.exit(3)  # with all that Python does at an exit
    sys.exit(int(torch.ones(4, device="tt").sum()))
status = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
assert status == {"opened": 3, "closed": 4}[sys.argv[1]], status
assert torch.ones(2, device="tt").sum() == 2
"""


@pytest.mark.parametrize("parent", ["opened", "closed"])
def test_a_forked_child_ends_and_may_be_the_first(parent):
    """A child leaves its parent's cards as they are, and opens them where none has."""
    command = [sys.executable, "-W", "ignore", "-c", FORKED, parent]
    ran = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr[-2000:]


ASKED = """
import sys
import torch
import komorebi_nn as knn
from komorebi_nn import session

def opened(*_, **__):
    raise AssertionError("a card was opened")

def told():
    tt, acc = torch.tt, torch.accelerator
    for ask in (
        tt.is_available, tt.is_initialized, tt.device_count, tt.current_device,
        tt.memory_allocated, tt.max_memory_allocated, tt.memory_summary,
        tt.reset_peak_memory_stats, tt.mesh_stats, tt.empty_cache, tt.synchronize,
        tt.get_device_properties, knn.memory_stats, knn.counters,
        acc.memory_allocated, acc.get_memory_info, acc.reset_peak_memory_stats,
    ):
        ask()
    assert knn.cards() == 0
    return tt.get_device_name(0), *tt.mem_get_info()

session.Cards = opened
"""
OF_THE_HOST = """
assert told() == ("host", 32 << 30, 32 << 30)
torch.ones(3, device="tt")
assert torch.tt.get_device_name() == "host"
"""
OF_A_CARD = """
from komorebi.session import process
from pathlib import Path
entry = Path(sys.argv[1]) / "class" / "tenstorrent" / "tenstorrent!0"
entry.mkdir(parents=True)
(entry / "tt_card_type").write_text("p150a\\n")
process.SYS = sys.argv[1]
process.card_entries = lambda: [0]
process.driver_number = lambda card: card
for holder in (None, 4321):
    process.chip_holder = lambda card: holder
    name, free, total = told()
    assert name == "Tenstorrent Blackhole P150A"
    assert 30 << 30 < total < 32 << 30 and free == (0 if holder else total)
"""


@pytest.mark.parametrize("device", ["host", "cards"])
def test_what_is_told_without_opening_a_card(device, tmp_path):
    """Its name, its memory and what was counted, also while another process has it."""
    script = ASKED + {"host": OF_THE_HOST, "cards": OF_A_CARD}[device]
    ran = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script, str(tmp_path)],
        env={**os.environ, "KOMOREBI_NN_DEVICE": device},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert ran.returncode == 0, ran.stderr[-2000:]
