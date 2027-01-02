"""A model that has no room whole on either of two cards, against the CPU: a forward,
three steps of training, and everything one does with a model (saved, loaded, moved,
cast, made on tt, opened from safetensors). The cards are made small for it. Ends with 1
when something is off. Without a card: KOMOREBI_NN_DEVICE=host. --fits: a model that has
room, which stays whole and crosses nothing."""

import argparse
import copy
import io
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[1] / "face"))

import test_fitting  # noqa: E402

import komorebi_nn as knn  # noqa: E402
from komorebi_nn import _C  # noqa: E402

WRONG = []


def check(name, value, most):
    """Notes `value`, an error, and whether it is over `most`."""
    ok = value <= most
    print(
        f"{'ok ' if ok else 'OFF'} {name}: {value:.2e}, at most {most:.0e}", flush=True
    )
    if not ok:
        WRONG.append(name)


def off(a, b):
    """How far `a` is from `b`, of its norm."""
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def split(model):
    return {n: knn.placement(p) for n, p in model.named_parameters()}


def opened(memory, work=0.25):
    knn.close()
    knn.mesh([0, 1], memory=int(memory), work=work)


def size_of(model):
    return sum(p.nbytes for p in model.parameters())


def at_the_limit(_, tokens, by):
    """`by` times a card's whole memory, the work's share included: a forward, and steps
    of training, the gradients and the state counted."""
    test_fitting.WORDS = 4000
    model, tokens = test_fitting.Words(), tokens % 4000
    opened(size_of(model) / by, work=0.1)
    on_tt = copy.deepcopy(model).to("tt")
    _, _, total = _C.memory()
    check("of a card's memory", by - size_of(model) / total, 0.01)
    with torch.no_grad():
        check("forward", off(on_tt(tokens.to("tt")), model(tokens)), 1e-4)
    del on_tt
    opened(4 * size_of(model) / by, work=0.1)
    steps(model, copy.deepcopy(model).to("tt"), tokens)


def runs(model, tokens, by):
    """A forward, and all that is done with the weights."""
    # room for a second copy of the largest tensor too, as a file's beside the model's
    opened(size_of(model) / by + 450e6, work=0.45)
    on_tt = copy.deepcopy(model).to("tt")
    places = split(on_tt)
    parts = sum(place != "Replicated" for place in places.values())
    held, _, total = _C.memory()
    print(f"{size_of(model) / 1e6:.0f} MB, {parts} tensors split; a card holds "
          f"{held / 1e6:.0f} of {total / 1e6:.0f} MB")  # fmt: skip
    check("something is split", 0 if parts else 1, 0)
    with torch.no_grad():
        check("forward", off(on_tt(tokens.to("tt")), model(tokens)), 1e-4)
        check("again", off(on_tt(tokens.to("tt")), model(tokens)), 1e-4)
    with knn.profile() as seen, torch.no_grad():
        on_tt(tokens.to("tt"))
    print(seen.crossings(rows=6, fold=True))
    file = io.BytesIO()
    torch.save(on_tt.state_dict(), file)
    file.seek(0)
    saved = torch.load(file, map_location="cpu")
    check("saved", max(off(saved[k], v) for k, v in model.state_dict().items()), 0)
    on_tt.load_state_dict(model.state_dict())
    check("places after load_state_dict", split(on_tt) != places, 0)
    with tempfile.TemporaryDirectory() as folder:
        from safetensors.torch import load_file, save_file  # noqa: PLC0415

        path = Path(folder) / "model.safetensors"
        save_file(dict(list(saved.items())[:3]), path)
        part = load_file(path, device="tt")
        on_tt.load_state_dict(part, strict=False, assign=True)
        check("places after assign", split(on_tt) != places, 0)
        del part
    on_tt.to("cpu")
    there = zip(on_tt.parameters(), model.parameters(), strict=True)
    check("moved to the CPU", max(off(p, q) for p, q in there), 0)
    on_tt.to("tt").to(torch.bfloat16)
    check("places after .to(dtype)", split(on_tt) != places, 0)
    with torch.no_grad():
        check("in bf16", off(on_tt(tokens.to("tt")).float(), model(tokens)), 0.1)
    del on_tt, seen


def steps(on_cpu, on_tt, tokens):
    """Three steps of both; gives each model with its optimizer."""
    sets = [(m, torch.optim.AdamW(m.parameters(), lr=1e-4)) for m in (on_cpu, on_tt)]
    parts = sum(place != "Replicated" for place in split(on_tt).values())
    check("split with one", 0 if parts else 1, 0)
    for step in range(3):
        losses = []
        for m, optimizer in sets:
            there = tokens.to(next(m.parameters()).device)
            optimizer.zero_grad()
            loss = F.cross_entropy(m(there).flatten(0, 1), there.flatten())
            loss.backward()
            optimizer.step()
            losses.append(loss)
        check(f"loss {step}", off(losses[1], losses[0]), 1e-4)
    there = zip(on_tt.parameters(), on_cpu.parameters(), strict=True)
    check("weights after them", max(off(p, q) for p, q in there), 1e-3)
    return sets


def trains(model, tokens, by):
    """Three steps, whose gradients and state have no room beside whole weights."""
    opened(4 * size_of(model) / by + 1e9)
    on_cpu, on_tt = copy.deepcopy(model), copy.deepcopy(model).to("tt")
    whole = set(split(on_tt).values()) == {"Replicated"}
    check("whole before there is an optimizer", not whole, 0)
    sets = steps(on_cpu, on_tt, tokens)
    _, peak, total = _C.memory()
    print(f"peak {peak / 1e6:.0f} of {total / 1e6:.0f} MB a card")
    state = sets[1][1].state_dict()
    sets[1][1].load_state_dict(copy.deepcopy(state))
    print("the optimizer's state is given and taken back")


def made_there(model, tokens, by):
    """Made on tt, layer by layer."""
    opened(size_of(model) / by + 300e6)
    with torch.device("tt"):
        on_tt = type(model)()
    print(knn.fit(on_tt))
    on_tt.load_state_dict(model.state_dict())
    with torch.no_grad():
        check("made on tt", off(on_tt(tokens.to("tt")), model(tokens)), 1e-4)


def main():
    asked = argparse.ArgumentParser(description=__doc__)
    asked.add_argument("--fits", action="store_true")
    asked.add_argument("--by", type=float, default=1.6)
    options = asked.parse_args()
    test_fitting.WORDS, test_fitting.WIDTH = 32000, 1024
    torch.manual_seed(0)
    model, tokens = test_fitting.Words(), torch.randint(32000, (2, 128))
    began = time.perf_counter()
    if options.fits:
        opened(3 * size_of(model))
        on_tt = copy.deepcopy(model).to("tt")
        check("all whole", set(split(on_tt).values()) != {"Replicated"}, 0)
        with knn.profile() as seen, torch.no_grad():
            check("forward", off(on_tt(tokens.to("tt")), model(tokens)), 1e-4)
        check("bytes that cross", sum(c.bytes for c in seen.crossed), 0)
    else:
        for part in (runs, trains, made_there, at_the_limit):
            print(f"---- {part.__name__}, {time.perf_counter() - began:.0f} s")
            part(model, tokens, options.by)
    print("OFF: " + ", ".join(WRONG) if WRONG else "all right")
    return bool(WRONG)


if __name__ == "__main__":
    sys.exit(main())
