# Komorebi-NN

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-4C9989)](LICENSE)
[![Kernels: Komorebi](https://img.shields.io/badge/kernels-Komorebi-BC4C00)](https://github.com/KohakuBlueleaf/Komorebi)

**Change the device. Keep the code.**

A PyTorch device for Tenstorrent cards. Models, autograd, optimizers and `torch.autocast` run on `tt` as they do on
`cuda`. Its kernels are written in [Komorebi](https://github.com/KohakuBlueleaf/Komorebi), built once and loaded once:
after that a call of any shape is a few hundred bytes to a queue in the card, and nothing is compiled for it. It is in
early development.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/teaser-dark.svg">
  <img src="docs/images/teaser-light.svg" width="880" alt="Three columns. You write: six pieces of real code, each with an arrow in the colour of what it causes: the device argument and a training step, attention with the family of kernels each line runs, convolutions, a batch of 160 images after steps of 128, komorebi_nn.mesh([0, 1]), and the product's handler in Komorebi. The card runs it by itself: the tile grid of a P150A with its DRAM banks, X280 processors and 120 cores cut into four cells for one matrix product; the call goes to X280 1, from there to the dispatcher and to the cores; a chunk of x is cast along a row, one of the weight down a column. Below, one training step of 98 ms on three lines, Python, X280 1 and the cores, and the step of a larger model: 276 ms on one card, 180 on two, 665 on a V100. What comes out: a picture of a red gate in an autumn lake, small pictures learned on the card and on a V100, a loss curve, and six measured numbers.">
</picture>

*Left, lines of the examples and of a kernel. Middle, the card while it runs one of them, the linear layer of the
attention: the cores, banks and arrows are those of the real plan. Right, what came out of it. This page is a draft:
what is marked open is not measured yet.*

| Program | Komorebi-NN | TT-NN | tt-xla | V100 |
|---|---:|---:|---:|---:|
| Matrix product, 1024 x 1024 x 1024 | **41 µs** | 92 µs † | *open* | |
| SDXL U-Net, a step with guidance, 1024 x 1024 | **275 ms** † | *open* | *open* | |
| SDXL VAE, decoding 1024 x 1024 | **198 ms** † | *open* | 3.1 s, not finite † | |
| Training a diffusion transformer, 7.4 M parameters, a step of 128 images | **98 ms** | *open* | *open* | 227 ms |
| The same with 32.6 M parameters | **276 ms** | *open* | *open* | 665 ms |

† *Draft: from earlier runs, not all measured the same way; each is replaced by its row in docs/measured.md.*

One card is a Blackhole P150A, in bfloat16. Komorebi-NN, tt-xla and the V100 run the same PyTorch script; TT-NN runs
Tenstorrent's own version of the model, written for the card by hand. A result that is wrong is said to be wrong, and
its time does not count. A V100 has no bfloat16 of its own and emulates it. Details: [measured](docs/measured.md).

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

The last line compiles the torch side, about half a minute. For a card you also need what [Komorebi asks of a
clone](https://github.com/KohakuBlueleaf/Komorebi/blob/main/docs/install.md): a tt-metal tree at the pinned version,
built with its X280 runtime, `clang++-20`, and `export TT_METAL_HOME=/path/to/tt-metal`. It is built and tested with
PyTorch 2.15.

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

[classifier.py](examples/classifier.py) trains a vision transformer on the same images.
[language.py](examples/language.py) trains on the text of Python's manual and writes; its sampling needs
`KOMOREBI_NN_CPU_FALLBACK=1`, since the cards have no `cumsum` yet. In your own script:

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

## What happens to a line

A training step makes 1,464 calls, and nothing is compiled for any of them. So what runs?

A Tenstorrent card is a grid of small processors, the Tensix cores. Each has 1.5 MB of memory of its own, a matrix unit,
a vector unit and two processors that only move data; a network on the chip joins the cores to each other and to eight
banks of DRAM. A Blackhole P150A gives a program 120 of them. Beside them sit four larger processors, the X280s, which
run ordinary C. Follow one line of `examples/diffusion.py` through all of this, the linear layer that makes the queries,
keys and values:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-dark.svg">
  <img src="docs/images/call-light.svg" width="880" alt="Four panels. First: the line q, k, v = self.qkv(x) passes torch, the planner, the queue's order and the list in the card; one call takes the host 20 microseconds, of which 0.9 are for its plan and 2.8 for writing it. Second: the command as 106 words, a row for each part, such as where x lies, how the cores are cut, a core's block and the addresses in its memory; the 20 words that differ for 160 images are marked, with their values beside those for 128. Third: the P150A's tile grid; the host's 11 lines land in the memory of X280 1, its thread passes the command to X280 0, which sends it to all 120 cores; one core's memory is opened: code, 807 KB of buffers for this product, and the ten kernels that are there since the start. Fourth, on one scale of time: a plan looked up 0.9 microseconds, an empty call 4.2, a call on the host 20, the product 248, and the plan of a new shape, once, 4.5 milliseconds.">
</picture>

*One call, from the line to the cores. The command in the second panel is printed by the planner itself; the times are
from one recorded training step.*

**On the host, a call becomes words.** Torch sees that `x` is on `tt` and hands the call to the device. There a planner
decides how the cores share the work: which of them work on the same rows, how many tiles each takes at a time, where in
its memory each buffer begins. (A tile is 32 x 32 numbers, the unit the matrix hardware works on.) For this layer the
decision is 106 words, 424 bytes. They say everything about the shape; the kernel's code says nothing about it.

**On the card, a thread takes over.** The words go into a list in the memory of an X280, together with the numbers of
the calls that must end first: those that write what this one reads, or use what it writes. A thread on that X280 walks
the list and starts each call as soon as those have ended, up to eight side by side. Python is not asked. It has long
gone on to the next line: of the 98 ms of a step, the card waits for Python half a millisecond.

**On the cores, nothing is loaded.** All kernels are one program, which every core holds from the moment the device
opens: maps, moves, reductions, norms, products, attention and its gradient, sorts, scatters and the sends to a second
card. A command names one of them and brings its words. That is why there is no build when a shape changes, and why the
batch of 160 pictures at the end of the example runs on the kernel that trained with 128.

**A new shape is not quite free.** The planner tries the ways to cut the card and estimates each one's time; for this
layer that takes the host 4.5 ms, once. From then on the plan is looked up in under a microsecond. Twenty of the 106
words change from 128 images to 160, and the most interesting are those that say how the cores are cut: from four groups
to three. What those groups do is the kernel's business.

## One form for products

So what is that kernel? It is the one for matrix products, and it is also the one for convolutions, in one, two and
three dimensions, with strides, dilation and groups. A product is `out[i, j]`: row `i` of `a` against column `j` of `b`,
summed over `k`. In a convolution `k` runs over the places under the window and over the channels at each of them, and
that is the whole difference:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-dark.svg">
  <img src="docs/images/product-light.svg" width="880" alt="Four panels. First: a matrix product and convolutions in one, two and three dimensions as four rows of one picture: the places that are read, laid end to end as row i of a, times column j of b, give out[i, j]; only the places differ, 1, 3, 9 and 27. Second: the P150A's grid as the planner cuts it for 128 images, four cells of 3 by 10 cores; the first core of a row reads a chunk from its bank and casts it along the row, the first of a column casts the weight's down the column, results go back to the banks; the cells begin at different pairs of banks. Beside it the cut for 160 images, three cells of 4 by 10. Third: one core, with its matrix unit, mover A and mover B above its memory drawn to scale: sums, result, chunks to be cast and chunks that have come; and the kernel's lines. Fourth: time against the number of multiplications for two matrix products and three convolutions, beside the line of what the matrix units alone could do: between 24 and 70 percent of it.">
</picture>

*One kernel, from its formula to its speed. The cut, the banks and the memory are those of the call in the last
section.*

**A row of cores shares rows, a column shares columns.** A core that makes rows 0 to 24 of the result needs rows 0 to 24
of `a`, and so do its neighbours to the left and right; the cores above and below it need the same columns of `b`. So a
page is read from DRAM once, by one core, and cast to the others over the network on the chip. They take turns at
reading: the next chunk is another core's.

**Why cells.** Twelve cores in a row would leave each only two of this result's 24 tile columns. The planner compares
the ways to cut the grid by an estimate of their time, and for this layer it takes four cells of 3 x 10: every cell
makes a quarter of the images, and a core works on blocks of 9 x 8 tiles. The weight is then read four times, once for
each cell, and the cells begin at different banks, so that their reads spread over the DRAM. With 160 images three cells
of 4 x 10 come out ahead. Nobody tunes a layer by hand.

**Three processors work at once in a core.** One mover brings `a`, the other brings `b` and carries the result away, and
the matrix unit multiplies the chunk that has come while up to two more are on their way. The sums stay in the core's
memory in float32 until the last chunk is in; only then are they rounded to bfloat16. For a convolution there is one
thing more: `a` is put together by a table, made by the planner, of the input's rows that lie under the window.

**How fast is that?** The matrix units of 120 cores can do 1.1 x 10¹⁴ multiplications a second at the precision used
here. A large product, 4096 cubed, reaches 70 % of that. A small one, 1024 cubed, is over in 41 µs and reaches 24 %. The
convolutions lie between.

Products are where the arithmetic is, but of the step's 1,464 calls only about a hundred are products. What are the
others?

## A few families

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

## Python runs ahead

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
