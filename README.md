# Komorebi-NN

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-4C9989)](LICENSE)
[![Kernels: Komorebi](https://img.shields.io/badge/kernels-Komorebi-BC4C00)](https://github.com/KohakuBlueleaf/Komorebi)

**Change the device. Keep the code.**

A PyTorch device for Tenstorrent cards. Models, autograd, optimizers and `torch.autocast` run on `tt` as they do on
`cuda`. Every kernel is written in [Komorebi](https://github.com/KohakuBlueleaf/Komorebi) and built once: after that a
call of any shape runs at once, with nothing to compile and nothing to capture. It is in early development.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="880" alt="Three columns. You write: lines of examples/diffusion.py, the device argument whose default is tt, the loss, backward and the optimizer's step; a linear layer, attention, a norm and a GELU, each in the colour of the kernel it runs; a batch of 160 images after steps of 128, with nothing to compile; and komorebi_nn.mesh([0, 1]) for two cards. The card runs it by itself: Python gives calls and goes on, the calls wait in a queue in the card, 120 cores all work on one product; one training step as a band of its kernels; a diffusion model's step on one card, on two and on a V100. What comes out: a 1024 x 1024 picture of an autumn lake with a red gate, four small pictures learned on the card beside the same four learned on a V100, and four measured numbers.">
</picture>

*Left, real lines of the examples, in the colour of the kernel each one runs. Middle, the card: Python only gives the
calls, a queue in the card starts them. Right, what came out of it.*

| Program | One card | Two cards | TT-NN, one card | tt-xla, one card | V100 |
|---|---:|---:|---:|---:|---:|
| SDXL U-Net, a step with guidance, 1024 x 1024 | **275 ms** | | *to measure* | *to measure* | |
| SDXL VAE, decoding 1024 x 1024 | **198 ms** | | *to measure* | *to measure* | |
| SDXL, a whole picture, 28 steps | **9.3 s** | | | | |
| Training a diffusion transformer, 32.6 M parameters, a step of 128 images | **0.47 s** | **0.31 s** | *to measure* | *to measure* | 0.70 s |
| Training a vision transformer, 300 steps of 128 images | **15.3 s** | **14.1 s** | *to measure* | *to measure* | 41.2 s |

One card is a Blackhole P150A. Everything runs in bfloat16, eagerly, from the same script on each side. A V100 has no
bfloat16 of its own and emulates it, which makes it slower here than in float16. How each number is measured:
[measured](docs/measured.md).

## Install

Linux, Python 3.13, a C++20 compiler, and Komorebi from its `main`, which is ahead of the releases on PyPI:

```
git clone https://github.com/KohakuBlueleaf/Komorebi
git clone https://github.com/KohakuBlueleaf/Komorebi-NN
python3.13 -m venv .venv && source .venv/bin/activate
pip install torch
pip install -e ./Komorebi
pip install --no-build-isolation ./Komorebi-NN
```

The last line compiles the torch side, about half a minute. For a card you also need what
[Komorebi asks of a clone](https://github.com/KohakuBlueleaf/Komorebi/blob/main/docs/install.md): a tt-metal tree at the
pinned version, built with its X280 runtime, `clang++-20`, and `export TT_METAL_HOME=/path/to/tt-metal`. It is built and
tested with PyTorch 2.15.

No card at hand? `KOMOREBI_NN_DEVICE=host` runs the same calls on the CPU: right, but slow, for trying code. It warns
where a card would raise.

## Quick start

**A tensor.** `import torch` finds the installed device; the first use of `tt` opens the card.

```python
import torch

x = torch.randn(4, 8, device="tt")
model = torch.nn.Linear(8, 3).to("tt")
loss = model(x).square().mean()
loss.backward()
print(loss, model.weight.grad.norm())
```

The first time, this builds the kernels: a minute or two, once for an install, with a line for each step. Later starts
take a few seconds. [Running](docs/running.md) says how to build before a card is taken and where the result is kept.

**A small network**, trained on the card and on the CPU from the same start, their losses side by side:

```
python examples/mlp.py
```

**A diffusion model from nothing.** This downloads CIFAR-10, trains a transformer of 7.4 M parameters for 400 steps and
draws eight pictures of each class into `diffusion/`, in about two minutes. `--device cuda` runs the same file on a GPU.

```
python examples/diffusion.py
```

[classifier.py](examples/classifier.py) trains a vision transformer on the same images. In your own script:

```python
with torch.autocast("tt", dtype=torch.bfloat16):  # products in bf16, the matrix unit's format
    loss = model(x).square().mean()
torch.save(model.state_dict(), "model.pt")  # load it elsewhere with map_location="cpu"
```

For two cards, one line before the first use of `tt`; the rest of the script stays:

```python
import komorebi_nn

komorebi_nn.mesh([0, 1])
```

## How a call runs

A Tenstorrent card is a grid of small processors, the Tensix cores. Each has its own memory and its own matrix and
vector units, and a network on the chip joins them to each other and to the card's DRAM. A Blackhole P150A gives a program
120 of them.

Most software for such a card compiles a kernel for the shapes it is asked for, so a new shape waits for the compiler.
Here a kernel is written for every shape. Take one line of `examples/diffusion.py`, the linear layer that makes the
queries, keys and values:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-dark.svg">
  <img src="docs/images/call-light.svg" width="880" alt="The line q, k, v = self.qkv(x) twice: in training with 128 images, and when pictures are drawn with 160. Each becomes a command, a page of 106 words, of which the same 16 are marked as different: 1,024 tile rows in blocks of 13 against 1,280 in blocks of 11, and addresses. Only these 424 bytes travel to the card, into a queue among other calls. The product at the queue's head runs on all 120 cores. One core is opened: it holds every kernel, product, attention, map, normalize, reduce, move and scatter, and the product kernel runs.">
</picture>

*The same line for 128 images and for 160. Each small square is a word of the command; the 16 orange ones differ. The
kernels never move: every core has held all of them since the start.*

On the host a planner turns the call into words: sizes, strides, addresses, and how the cores share the work. The words
go into a list in the card's own memory. A thread on one of the card's X280 processors takes them from there, starts each
call as soon as the calls it depends on have ended, and starts what comes next without asking the host.

### One form for products

There is one kernel for matrix products, and convolutions run on it too. A product is `out[i, j]`: row `i` of `a`
against column `j` of `b`, summed over `k`. In a convolution `k` runs over the places under the window and over the
channels. The window only says which rows of the input are read.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-dark.svg">
  <img src="docs/images/product-light.svg" width="880" alt="Four rows with the same columns: what is read, row i of a, column j of b, the element out[i, j]. A matrix product reads one row. A 1-D convolution reads three neighbouring places and lays them in one row, three times the channels long; a 2-D convolution nine places, a 3-D convolution twenty-seven. From there on the four rows are the same picture. Below, a grid of cores: a row of cores shares the same rows of a, a column shares the same columns of b, and each core sums its own block of the result.">
</picture>

*Read each line from the left: only the first picture differs. The places under the window are laid end to end in row
`i`, and from there a 3-D convolution is a matrix product. Below, how the cores share it: what a row or a column of
cores has in common is read from DRAM once and sent to all of them.*

### A few families

> *Figure 4, to be drawn: torch's own table of operators as an area for each kernel family, what is missing left empty.*

*Every operator is one or a few calls of these families. What has no kernel is drawn as a gap, and raises an error that
names it.*

Elementwise arithmetic, casts, comparisons and random numbers are **maps**. Views, copies, `cat` and indexing are
**moves**. Sums, means and extremes are **reductions**. Then come **products**, **attention**, **normalisations** and
**scatters**, and the **exchanges** that carry pages between two cards. [The kernels](docs/internals/kernels.md) describes
each one, and [operators](docs/internals/operators.md) lists what is missing.

### Python runs ahead

> *Figure 5, to be drawn: some 30 calls of one training step; when Python gave each, when the card ran it.*

*Two lines of time. Python gives a call and goes on to the next; the card runs them in its own time, one after the
other.*

Giving a call does not wait for its result, so the time Python takes is hidden as long as the queue has work. It shows
when a script asks for a value (`loss.item()`, a print): then Python waits for the card, and the card for Python. The list
is finite, so a script far ahead waits for a free place.

## Two cards are one device

> *Figure 6, to be drawn: one training step on two cards; what each holds, what crosses the links, the time for a small
> and a large model.*

*Parameters are on both cards, the batch is split, and the gradients are added over the links between them.*

After `komorebi_nn.mesh([0, 1])`, or with `KOMOREBI_NN_CARDS=2`, both cards are the one device `tt:0`. Large tensors are
split over them where that takes less time, parameters are kept on each, and random numbers are the same as on one card.
`shard`, `replicate`, `colwise` and `rowwise` place a tensor by hand, and `placement(x)` tells where one is.

A second card pays when a step has work enough. A transformer of 5 M parameters on images of 65 tokens trained 1.3 times
as fast on two cards with 128 images a step, and 1.6 times with 512.

## Right numbers

> *Figure 7, to be drawn: torch's own samples on the cards; the loss of card and V100 over 3,000 steps; a picture and its
> difference from the float32 reference.*

*Three ways to be wrong, each looked for: one operator, a long training, a whole model.*

- **Every operator.** PyTorch's own test samples, 38,738 of them, ran on the cards and were compared with the CPU: 0 wrong.
- **A long training.** The same diffusion model from the same weights and batches, 3,000 steps on a card and on a V100: the
  loss on held-out images ends at 0.1507 and 0.1504.
- **A whole model.** The same picture of SDXL from the same noise: against the V100 in float32, the card in bfloat16
  differs by 5.6 of 255 a pixel on average, and the V100 in bfloat16 by 5.1.

## Beside TT-NN and tt-xla

> *Figure 8, to be drawn: the same script on each side from the start of the program: waiting for the compiler, steps,
> then a new shape.*

*From the start of the program, not from the first fast step: what you wait for is part of the time.*

## Results

> *The tables, and the 80 pictures of `examples/diffusion.py` after 3,000 steps, card beside V100.*

## What it does not do yet

- **Without a kernel on the cards**: `sort`, `topk`, `cumsum`, `cumprod` and max pooling, with what is made of them. On
  no device: matrix decompositions, most special polynomials, many operators on complex numbers. Each raises
  and names itself; `KOMOREBI_NN_CPU_FALLBACK=1` runs it on the CPU instead. The whole list is in
  [operators](docs/internals/operators.md).
- **Slow in float32**: products take 60 to 85 times as long as in bfloat16. Use `torch.autocast`.
- **Not held at all**: sparse, quantized and nested tensors, and the float8 dtypes.
- **Cards**: one or two Blackhole P150A. No wheel on PyPI yet.

## Different from the CPU

float16 is held as bfloat16 and float64 as float32. int64 stays int64 in torch and is held as 32 bits: a scalar or an
upload outside -2147483648 to 2147483647 raises and names the value, so take a mask's fill from int32's limits;
arithmetic wraps at 32 bits. The rest, and what changed from Kohaku-TT, is in [changes](docs/internals/changes.md).

## The repository

| Folder | What |
|---|---|
| [examples](examples) | a network, a convolution block, a classifier and a diffusion model to run |
| [src/komorebi_nn/native](src/komorebi_nn/native) | the torch side, the [bridge](docs/internals/bridge.md) below it, and the [queue](docs/internals/queue.md) |
| [src/komorebi_nn/kernels](src/komorebi_nn/kernels) | the [kernels](docs/internals/kernels.md), a folder a family, and their planners |
| [tests](tests) | the operators, models, kernels and the queue |
| [docs](docs) | [running](docs/running.md), [measured](docs/measured.md), and the internals |

## Tests

```
pip install pytest pytest-xdist expecttest hypothesis
pytest -n 8
```

No test opens a card by itself. [Running](docs/running.md#tests) says what they compare and how the same samples run on
the cards.

## Licence

[Apache 2.0](LICENSE).
