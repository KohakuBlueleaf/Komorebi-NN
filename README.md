# Komorebi-NN

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-4C9989)](LICENSE)
[![Kernels: Komorebi](https://img.shields.io/badge/kernels-Komorebi-BC4C00)](https://github.com/KohakuBlueleaf/Komorebi)

**Change the device. Keep the code.**

A PyTorch device for Tenstorrent cards. Models, autograd, optimizers and `torch.autocast` run on `tt` as they do on
`cuda`. Every kernel is written in [Komorebi](https://github.com/KohakuBlueleaf/Komorebi) and built once: after that a
call of any shape runs at once, with nothing to compile and nothing to capture. It is in early development.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="880" alt="Three columns. You write: lines of examples/diffusion.py, the device argument whose default is tt, the loss, backward and the optimizer's step; a linear layer, attention, a norm and a GELU, each in the colour of the kernel it runs; a batch of 160 images after steps of 128, with nothing to compile; and komorebi_nn.mesh([0, 1]) for two cards. The card runs it by itself: Python gives calls and goes on, the calls wait in a queue in the card, 120 cores all work on one product; one training step on two lines of time, where Python has given the forward pass after 9 ms and the card ends it after 28, of 98 in all; the step of a larger model on one card, on two and on a V100. What comes out: a 1024 x 1024 picture of an autumn lake with a red gate, four small pictures learned on the card beside the same four learned on a V100, and four measured numbers.">
</picture>

*Left, real lines of the examples, in the colour of the kernel each one runs. Middle, the card: Python only gives the
calls, a queue in the card starts them; in the step, Python's time is above and the card's below. Right, what came out
of it.*

| Program | Komorebi-NN | TT-NN | tt-xla | V100 |
|---|---:|---:|---:|---:|
| Matrix product, 1024 x 1024 x 1024 | **41 µs** † | 92 µs † | *open* | |
| SDXL U-Net, a step with guidance, 1024 x 1024 | **275 ms** † | *open* | *open* | |
| SDXL VAE, decoding 1024 x 1024 | **198 ms** † | *open* | 3.1 s, not finite † | |
| Training a diffusion transformer, 7.4 M parameters, a step of 128 images | **98 ms** | *open* | *open* | 227 ms |
| The same with 32.6 M parameters | **276 ms** | *open* | *open* | 665 ms |

† *Draft: from earlier runs, not all measured the same way; each is replaced by its row in docs/measured.md.*

One card is a Blackhole P150A, in bfloat16. Komorebi-NN, tt-xla and the V100 run the same PyTorch script; TT-NN runs
Tenstorrent's own version of the model, written for the card by hand. A result that is wrong is said to be wrong, and its
time does not count. A V100 has no bfloat16 of its own and emulates it. Details: [measured](docs/measured.md).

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

[classifier.py](examples/classifier.py) trains a vision transformer on the same images. [language.py](examples/language.py)
trains on the text of Python's manual and writes; its sampling needs `KOMOREBI_NN_CPU_FALLBACK=1`, since the cards have no
`cumsum` yet. In your own script:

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
  <img src="docs/images/call-light.svg" width="880" alt="The line q, k, v = self.qkv(x) twice: in training with 128 images, and when pictures are drawn with 160. Each becomes a command, a page of 106 words, of which the same 20 are marked as different: 1,024 tile rows in blocks of 9 against 1,280 in blocks of 11, and addresses. Only these 424 bytes travel to the card, into a queue among other calls. The product at the queue's head runs on all 120 cores. One core is opened: it holds every kernel, product, attention, map, normalize, reduce, move and scatter, and the product kernel runs.">
</picture>

*The same line for 128 images and for 160. Each small square is a word of the command; the 20 orange ones differ. The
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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/families-dark.svg">
  <img src="docs/images/families-light.svg" width="880" alt="Torch's own table of 663 operators as areas: 562 run. Maps 204, reductions 96, views that need no kernel 93, products 59, moves 38, scatters 27, random numbers 18, norms 16, sorts 11. Apart from them, hatched, 101 that are missing, such as svd, inv and det.">
</picture>

*Each operator of PyTorch's own test table, under the family that does its main work. What has no kernel is the hatched
part, and raises an error that names it.*

Elementwise arithmetic, casts, comparisons and random numbers are **maps**. Views, copies, `cat` and indexing are
**moves**. Sums, means and extremes are **reductions**. Then come **products**, **attention**, **normalisations** and
**scatters**, and the **exchanges** that carry pages between two cards. [The kernels](docs/internals/kernels.md) describes
each one, and [operators](docs/internals/operators.md) lists what is missing.

### Python runs ahead

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-dark.svg">
  <img src="docs/images/ahead-light.svg" width="880" alt="One training step of 1,464 calls on two lines of time, 98 ms long. Python gives the forward pass in 9 ms, the card ends it after 28; in the backward pass the list is full and Python stays 284 calls ahead; both reach the end of the step together. Below, 31 calls of the forward pass: Python gives them in 1 ms, the card runs them over 7 ms, one kernel close after the other.">
</picture>

*A step of `examples/diffusion.py`, 7.4 M parameters. Python is done with the forward pass while the card is at its
beginning; from then on the list is full, and Python only refills it.*

Giving a call does not wait for its result, so the time Python takes is hidden as long as the queue has work. The list has
2,048 lines, a few for each call: a script that is far ahead waits there for a free place, which costs the card nothing.
What does cost is asking for a value (`loss.item()`, a print): Python waits for the card, and then the card for Python.

## Two cards are one device

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-dark.svg">
  <img src="docs/images/cards-light.svg" width="880" alt="One training step of 128 images on two cards. Each card holds its half of the batch, all the parameters and the gradients of its half; arrows both ways between them add the gradients over the four links, 26 MB a step for the small model. Below, the time of a step: 7.4 M parameters, 98 ms on one card and 66 on two, 1.49 times as fast; 32.6 M, 276 and 180 ms, 1.53 times as fast.">
</picture>

*Parameters are on both cards, the batch is split, and the gradients are added over the links between them.*

After `komorebi_nn.mesh([0, 1])`, or with `KOMOREBI_NN_CARDS=2`, both cards are the one device `tt:0`. Large tensors are
split over them where that takes less time, parameters are kept on each, and random numbers are the same as on one card.
`shard`, `replicate`, `colwise` and `rowwise` place a tensor by hand, and `placement(x)` tells where one is.

What a second card gives depends on how much a step computes beside what it exchanges:

| Diffusion transformer, a step of 128 images | One card | Two cards | | Over the links |
|---|---:|---:|---:|---:|
| 7.4 M parameters | 98 ms | **66 ms** | 1.49 x | 26 MB |
| 32.6 M parameters | 276 ms | **180 ms** | 1.53 x | 151 MB |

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

A step time says how fast a program is once it runs. Someone who changes a model all day also waits for the first step,
and again after each new shape.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/beside-dark.svg">
  <img src="docs/images/beside-light.svg" width="880" alt="One script from its start on two devices: ten SDXL pictures decoded at 1024 pixels, then ten at 512. On tt-xla a long wait for the first call, a short stretch of work, a second wait at the new shape, and work again, about three minutes in all. On Komorebi-NN the ten pictures at 1024 pixels are done within ten seconds, drawn again below at a larger scale: opening the card and the first call, then the ten pictures.">
</picture>

*From the start of the program, not from the first fast step. Pale is waiting, full is work. A draft, put together from
separate runs; tt-xla's pictures there are not finite. Not in the picture: Komorebi-NN builds its kernels once for an
install, a minute or two.*

[TT-NN](https://github.com/tenstorrent/tt-metal) is Tenstorrent's library of operators: a model is written for it by hand.
[tt-xla](https://github.com/tenstorrent/tt-xla) compiles a PyTorch model for the shapes it is given. The tables, with
the first call, a step, a new shape and the error of each side, and the rows Komorebi-NN loses, are in
[measured](docs/measured.md).

## Results

> *The tables, and the 80 pictures of `examples/diffusion.py` after 3,000 steps, card beside V100.*

## What it does not do yet

- **Without a kernel on the cards**: `cumsum`, `cumprod` and max pooling, with what is made of them. On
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
| [examples](examples) | a network, a convolution block, a classifier, a language model and a diffusion model to run |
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
