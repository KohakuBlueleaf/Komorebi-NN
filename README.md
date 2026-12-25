# Komorebi-NN

A PyTorch device for Tenstorrent cards, its kernels and execution written with
[Komorebi](https://github.com/KohakuBlueleaf/Komorebi).

**Early development.** `tt` is the machine's Tenstorrent card, or two of them: the first use opens it. An operator with no
kernel yet raises and names itself. Without a card, `KOMOREBI_NN_DEVICE=host` runs the same calls on the CPU: right, but
slow, for trying code; it warns where a card would raise. `examples/conv_block.py` is a block beside its answer on the CPU.
`examples/diffusion.py` trains a small diffusion transformer on CIFAR-10 and draws its classes, `examples/classifier.py` a
vision transformer that tells them apart, each in about two minutes. `examples/language.py` trains on the text of
Python's manual and writes; its sampling needs `KOMOREBI_NN_CPU_FALLBACK=1`, since the cards have no `topk` and `cumsum` yet.

```python
import torch

x = torch.randn(4, 8, device="tt")
model = torch.nn.Linear(8, 3).to("tt")
loss = model(x).square().mean()
loss.backward()
print(loss, model.weight.grad.norm())
```

`import torch` loads the installed package. `tt` is used as any torch device: `.to("tt")`, autograd, `torch.optim`
(also `fused=True`), `torch.autocast("tt")`, `torch.save` and `torch.load`, `torch.compile`, and `torch.tt` as the counterpart of `torch.cuda`.

## Install

Linux, Python 3.13, a C++20 compiler, PyTorch and Komorebi. Komorebi-NN follows Komorebi's `main`, which is ahead of
the releases on PyPI, so install Komorebi from a clone:

```
git clone https://github.com/KohakuBlueleaf/Komorebi
git clone https://github.com/KohakuBlueleaf/Komorebi-NN
python3.13 -m venv .venv && source .venv/bin/activate
pip install torch
pip install -e ./Komorebi
pip install --no-build-isolation ./Komorebi-NN
```

The last step compiles the torch side, about half a minute. For the cards you also need what Komorebi asks of a clone
([its install page](https://github.com/KohakuBlueleaf/Komorebi/blob/main/docs/install.md)): a tt-metal tree at the
pinned version, built with its X280 runtime, `clang++-20`, and `export TT_METAL_HOME=/path/to/tt-metal`. It has been
built and tested with PyTorch 2.15; with 2.16 it builds and runs the example above.

## First run

The first use of a card builds what runs on it: Komorebi-NN's card module, Komorebi's host module and the kernels. It
takes a minute or two, once for an install and a tt-metal tree, and a line on stderr says each step. Later starts take a
few seconds and print nothing.

The build can be done before a card is taken (on a shared machine, or so that a job does not wait), with no script:

```
python -m komorebi_nn.prebuild
```

It builds, on pretended cards, everything a session loads: for one card and, on a machine with two, for the two
(`--cards 0` or `--cards 0,1` for one of these). Where that is done already it says so in a few seconds. `kmr prebuild
--cards 0 your_script.py` on a script that uses Komorebi-NN builds the same at the script's first use of a card and
ends the script there.

What is built is kept in two folders, and a later run finds it when it looks in the same ones:

- Komorebi's cache: `KMR_CACHE`; unset, `build/komorebi` in a Komorebi clone installed with `-e`, else
  `~/.cache/komorebi`;
- tt-metal's cache: `~/.cache/tt-metal-cache`, or under `TT_METAL_CACHE`.

With neither variable set, a prebuild and a run use the same folders. When a job queue or a wrapper sets one for the
run, set it for the prebuild too.

What the build and tt-metal report, the kernel and L1 tables and tt-metal's log lines, goes to
`komorebi-nn-card<N>.log` in Komorebi's cache, written anew by each process; a card that does not open prints the file's path. Komorebi's own examples print their report, which is
what they are for; Komorebi-NN keeps it in that file. When `TT_LOGGER_FILE` is set, tt-metal's lines go there instead.

## Several cards

The cards in use are one device, `tt:0`. The first use opens one; choose more before it:

```python
komorebi_nn.mesh([0, 1])
```

or set `KOMOREBI_NN_CARDS=2`. Large tensors are split over the cards and parameters kept on each. `shard`, `replicate`,
`colwise` and `rowwise` place tensors by hand, `placement(x)` tells where one is, and `counters()` what was exchanged.

## What is different from the CPU

float16 is held as bfloat16 and float64 as float32. int64 stays int64 in torch but is held as 32 bits: a scalar or an
upload outside -2147483648 to 2147483647 raises and names the value (so `torch.iinfo(torch.int64).min` cannot be a
mask's fill; use int32's), and arithmetic wraps at 32 bits. An operator
without a kernel raises and names itself; `KOMOREBI_NN_CPU_FALLBACK=1` runs such operators on the CPU instead. They
are listed in [operators](docs/internals/operators.md); what changed from Kohaku-TT: [changes](docs/internals/changes.md).

- Products in fp32 take 60 to 85 times as long as in bf16: use `torch.autocast("tt", dtype=torch.bfloat16)`.
- `torch.load` puts a checkpoint saved from `tt` back there; for a machine without cards write `map_location="cpu"`.
- A second card helps where a step has work enough: a transformer of 5 M parameters trained 1.3 times as fast on two
  with 128 images of 65 tokens a step, 1.6 times with 512.

## Tests

```
pip install pytest pytest-xdist expecttest hypothesis
pytest -n 8
```

The tests of the queue build against tt-metal's headers: `komorebi-runtime`, or a source tree named by
`TT_METAL_HOME`. No test opens a card by itself.

`tests/face` compares every operator in torch's own operator database, small networks and their training with the CPU, on one
pretended card and on two. `KNN_ALL_SAMPLES=1` runs all of torch's samples.

Before a release every sample runs on the cards themselves, on one and on two: `tests/face/operators_on_cards.py`
says how, in parts of under two minutes, and lists what is wrong, what a card refuses and what ran on the CPU instead.

Inside: [the bridge](docs/internals/bridge.md) between the torch side and a device.
