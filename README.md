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

One card is a Blackhole P150A in bfloat16. The V100 is measured in float16, its faster format: it has no bfloat16 of its
own. Both run the same script, and a time is a median after a warm-up. In bold, the fastest of a row; the rows we lose
are here too. All of it, with the commands, the versions and the machine's load: [measured](docs/measured.md).

### Whole models

| Program | Batch | One card | Two cards | V100 | Card / V100 |
|---|---|---:|---:|---:|---:|
| SDXL U-Net, a step with guidance | 2 latents | **271.6** ms | not measured yet | 298.9 ms | 0.91 |
| SDXL VAE, decoding | 1 latent | **195.6** ms | not measured yet | 262.3 ms | 0.75 |
| ViT-B/16, 32 images | 32 images | 35.6 ms | not measured yet | **24.6** ms | 1.45 |
| ViT-B/16, one image | 1 image | **5.8** ms | not measured yet | 8.5 ms | 0.68 |
| Diffusion transformer, 7.4 M | 128 images | 97.7 ms | 65.9 ms | **60.8** ms | 1.61 |
| Diffusion transformer, 32.6 M | 128 images | 274.1 ms | **176.7** ms | 178.3 ms | 1.54 |
| Vision transformer, 4.8 M | 256 images | 79.6 ms | not measured yet | **26.0** ms | 3.06 |
| Language model, 4.8 M | 64 x 256 characters | 162.8 ms | not measured yet | **26.1** ms | 6.24 |
| ResNet-18, 11.2 M | 128 images | 184.1 ms | not measured yet | **18.9** ms | 9.74 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-models-dark.svg">
  <img src="docs/images/results-models-light.svg" width="880" alt="Three panels of bars. One step forward: the SDXL U-Net takes 272 ms on one card and 299 on a V100, the VAE 196 and 262, ViT-B/16 on 32 images 35.6 and 24.6, on one image 5.8 and 8.5. One training step: the diffusion transformer of 7.4 M parameters 97.7 ms on one card, 65.9 on two, 60.8 on the V100; of 32.6 M 274, 177 and 178; a vision transformer 79.6 and 26.0, a language model 163 and 26.1, ResNet-18 184 and 18.9. One SDXL picture from the prompt to the host: 8.23 s on the card, 9.08 on the V100.">
</picture>

*A step, its result waited for. The SDXL model is Kohaku-XL Zeta at 1024 x 1024; the trainings run forward, backward, the
clipping and AdamW. TT-NN and tt-xla are not measured yet on whole models.*

The card is ahead on the SDXL models and on a single image. In training one card is behind a V100, and two are level with it
on the diffusion transformers. The language model's attention has a causal mask, for which there is no kernel yet; why
ResNet-18 is so far behind has not been looked into yet.

| Device | Picture, s | A step, ms | Decoding, ms | Pixels apart |
|---|---:|---:|---:|---:|
| one card, bf16 | 8.23 | 284.7 | 220 | 3.14 |
| V100, fp16 | 9.08 | 300.4 | 622 | 0.83 |
| V100, bf16 | 50.81 | 1758.9 | 1,380 | 2.97 |

*One SDXL picture: 28 steps with guidance. Pixels apart: the mean distance to the V100's float32 picture, of 255.*

### Single operators

Called from Python, one after another. TT-NN is Tenstorrent's own library on the same card: with its tensors in DRAM, as
ours are, and at its fastest, which may keep them in the cores' own memory, split as one shape needs it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-operators-dark.svg">
  <img src="docs/images/results-operators-light.svg" width="880" alt="Bars for 24 operators in four panels: Komorebi-NN, TT-NN at its fastest, a V100, and a black mark for the least time the card could take. Against the V100 the card is ahead in most products and convolutions, such as 883 against 1,747 microseconds for a product of 4096 cubed. Against TT-NN it is ahead in attention, 1,022 against 2,230 for 4,096 tokens, in gather and in sort, and behind in the others. Far behind both: attention with a causal mask, 3,044 against 171 and 102; a permute, 2,238 against 150 and 194; an embedding, 981 against 50 and 24.">
</picture>

*Microseconds a call. The two columns at the right are our time over theirs: under 1, in bold, we are faster.*

| Operator, µs a call | Komorebi-NN | TT-NN, in DRAM | TT-NN, fastest | V100, fp16 |
|---|---:|---:|---:|---:|
| matmul 128 x 896 x 128 | 19.7 | 18.7 | **17.7** | 24.5 |
| matmul 32 x 4096 x 4096 | 96.1 | **84.2** | **84.2** | 88.2 |
| matmul 1024 x 1024 x 1024 | 43.3 | 42.8 | **31.0** | 42.1 |
| matmul 2048 x 2048 x 2048 | **145.0** | not measured yet | not measured yet | 246.1 |
| matmul 4096 x 4096 x 4096 | 882.9 | **830.1** | **830.1** | 1,747 |
| conv2d 3x3, 320 ch, 64 x 64 | 168.7 | 99.3 | **79.8** | 202.9 |
| conv2d 3x3, 512 ch, 64 x 64 | 229.6 | 152.7 | **131.7** | 283.1 |
| conv2d 3x3, 1280 ch, 32 x 32 | 253.4 | 199.8 | **180.0** | 605.8 |
| conv2d 3x3, 320 ch, 128 x 128 | 326.0 | 282.5 | **249.5** | 544.1 |
| attention 1 x 8 x 1024 x 64 | 116.6 | 202.9 | 202.9 | **114.0** |
| attention 1 x 8 x 4096 x 64 | **1,022** | 2,230 | 2,230 | 1,374 |
| attention 1 x 8 x 1024 x 64, causal | 3,044 | 170.8 | 170.8 | **101.8** |
| layer norm 4 x 1024 x 1280 | 87.8 | 100.5 | 39.3 | **37.8** |
| group norm 1 x 320 x 128 x 128 | 294.1 | 1,393 | 230.6 | **182.6** |
| softmax 8 x 1024 x 1024 | 598.7 | 168.1 | 141.2 | **51.2** |
| gelu 2 x 1024 x 5120 | 197.5 | 184.7 | 183.1 | **46.1** |
| add 2 x 1024 x 5120 | 149.3 | 150.6 | **11.4** | 65.0 |
| sum 8 x 1024 x 1024 over dim 1 | 110.7 | 73.3 | 51.2 | **29.0** |
| concat two 1 x 320 x 128 x 128, dim 1 | 120.6 | 114.5 | **40.5** | 45.9 |
| permute 2 x 320 x 128 x 128 to 0231 | 2,238 | 848.1 | **149.9** | 194.2 |
| transpose 4096 x 4096 | 478.4 | **178.6** | **178.6** | 319.2 |
| embedding 8 x 512 of 32000 x 1024 | 980.6 | 53.9 | 50.3 | **24.0** |
| gather 1024 of 8 x 32000, dim 1 | 116.7 | 348.2 | 188.1 | **14.0** |
| sort 8 x 32000 | 748.8 | 3,163 | 2,837 | **109.6** |
| topk 50 of 8 x 32000 | 335.9 | 184.0 | 179.1 | **104.9** |

What costs most today: attention with a causal mask has no kernel of its own and is composed from other calls, and an
embedding, a permute and a softmax are far from what the card could do.

### Where a step's time goes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-where-dark.svg">
  <img src="docs/images/results-where-light.svg" width="880" alt="A bar for each of four models, cut by kernel family. SDXL U-Net, 271.8 ms: products 121, maps 68, attention 51, normalisations 11. SDXL VAE, 197.9 ms: products 104, maps 60, reductions 18, attention 9.7. ViT-B/16 on 32 images, 35.2 ms: products 20, maps 7.6, attention 3.0. A training step of the diffusion transformer, 98.7 ms: maps 47, reductions 16, moves 15, products 11, attention 5.0. Below, the five longest calls of each.">
</picture>

*By the card's own clock, at the begin and the end of every command. Below, the longest calls with the shapes of their
tensors, the number of commands in brackets, in the colour of the family that takes most of the call.*

| ms | Step | Commands | product | map | attention | normalize | reduce | move | scatter | nothing runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SDXL U-Net | 271.8 | 1879 | 121.3 | 68.3 | 51.4 | 11.2 | 6.4 | 2.3 | 0 | 11.0 |
| SDXL VAE | 197.9 | 243 | 103.8 | 59.6 | 9.7 | 0 | 17.6 | 6.7 | 0 | 0.4 |
| ViT-B/16, 32 images | 35.2 | 202 | 20.3 | 7.6 | 3.0 | 1.9 | 0 | 1.9 | 0 | 0.5 |
| diffusion, training | 98.7 | 1464 | 11.0 | 46.7 | 5.0 | 1.5 | 16.0 | 15.3 | 0.0 | 3.1 |

In a step of the U-Net almost half the time is products. In a training step of a small model it is maps: the gradients, the
optimizer and the averaged weights are elementwise arithmetic.

### When the batch grows

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-batch-dark.svg">
  <img src="docs/images/results-batch-light.svg" width="880" alt="Images a second against the batch, 16 to 1024. Diffusion transformer of 7.4 M parameters: one card from 528 to 1,628, the V100 from 748 to 2,556. Vision transformer of 4.8 M: one card from 627 to 3,871, the V100 from 860 to 12,752.">
</picture>

*Training on one card and on a V100. The card's throughput grows slowly from 256 images on.*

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
