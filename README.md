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
  <img src="docs/images/teaser-light.svg" width="880" alt="Three columns. You write: six pieces of real code, each with an arrow in the colour of what it causes: the device argument and a training step, attention with the family of kernels each line runs, convolutions, a batch of 160 images after steps of 128, komorebi_nn.mesh([0, 1]), and the product's handler in Komorebi. The card runs it by itself: the tile grid of a P150A with its DRAM banks, X280 processors and 120 cores cut into four cells for one matrix product; the call goes to X280 1, from there to the dispatcher and to the cores; a chunk of x is cast along a row, one of the weight down a column. Below, one training step of 66 ms on three lines, Python, X280 1 and the cores, and the same step on one card, on two and on a V100 in float16: 66, 41 and 61 ms. What comes out: a picture of a red gate in an autumn lake, small pictures learned on the card and on a V100, the right answers of a classifier after each epoch on both, and six measured numbers, each beside its fastest rival: five where the card is ahead and one, a training step, where it is behind.">
</picture>

*Left, lines of ordinary PyTorch and of a kernel. Middle, the card while it runs one of them, the linear layer of the
attention, without Python's help: the cores, banks and arrows are those of the real plan. Right, what came out of it,
with the times where a V100 or TT-NN is faster in red.*

| Program | One card | Two cards | V100 |
|---|---:|---:|---:|
| SDXL U-Net, a step with guidance, 1024 x 1024 | **181&nbsp;ms** | | 299&nbsp;ms |
| The same with its blocks compiled | **153&nbsp;ms** | | |
| SDXL VAE, decoding 1024 x 1024 | **174&nbsp;ms** | | 262&nbsp;ms |
| An SDXL picture, 28 steps, from the prompt to the host | **5.2&nbsp;s** | | 9.1&nbsp;s |
| Training a diffusion transformer, 7.4 M parameters, a step of 128 images | 66&nbsp;ms | **41&nbsp;ms** | 61&nbsp;ms |
| The same with 32.6 M parameters | 184&nbsp;ms | **109&nbsp;ms** | 178&nbsp;ms |

**Pictures are made faster on one card than on a V100. In training the two are about level:** a step on one card takes
from as long to 8 % longer, and two cards are ahead. [Where the time of a step goes](#python-runs-ahead) says why, and
[Results](#results) has the rows we lose, against TT-NN too. A product's answer is less exact than it was: it takes two
passes now and not three, as TT-NN's do here.

One card is a Blackhole P150A, in bfloat16. The V100 computes in float16, its fastest format that gives right results.
It is a 32 GB board with 72 compute units where a usual V100 has 80, and with faster memory, 1,133 GB a second against
898: a usual one should be somewhat faster in products and slower in additions, so read a difference of 10 % as even.
Both run the same PyTorch script. The conditions are in [measured](docs/measured.md).

## Have it in five minutes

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
PyTorch 2.15; with 2.16 it builds and its host tests run.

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

**A training.** This downloads CIFAR-10, trains a diffusion transformer of 7.4 M parameters from nothing for 400 steps
and draws eight pictures of each class into `diffusion/`. On a card that takes about a minute; `--device cuda` runs the
same file on a GPU.

```
python examples/diffusion.py
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/start-dark.svg">
  <img src="docs/images/start-light.svg" width="880" alt="Three panels. First: the lines of examples/diffusion.py that name the device: the argument --device with tt as its default, the model moved to it, and autocast in bfloat16 around the loss. Second: sixteen pictures of four classes before the first step and after 100, 200 and 400 steps, from noise to vague small pictures of planes, cars, horses and ships, with the loss of each hundred steps and that on held-out images below. Third: the time of the whole run as one bar: 4 seconds for the start, 39 for the steps, 9 for the held-out images and 8 for the pictures, 60 in all.">
</picture>

*What the script prints and draws on one card, here with `--every 100`: four of its ten classes, a column each. Before
the first step the network's last layer is zero, so its picture is the noise. After one minute shapes and colours are
there and details are not; the pictures of a longer training are under [Results](#results).*

[mlp.py](examples/mlp.py) trains a small network on the card and on the CPU from the same start, their losses side by
side. [classifier.py](examples/classifier.py) trains a vision transformer on the same images, and
[language.py](examples/language.py) a transformer on the text of Python's manual, from which it then writes.
[sdxl.py](examples/sdxl.py) draws with SDXL through diffusers, with `--compile` through `torch.compile`, and
[qwen.py](examples/qwen.py) has a language model of transformers write, learn a sentence in ten steps, and write again;
`pip install diffusers transformers accelerate` for these.
[own_kernel.py](examples/own_kernel.py) writes an operation of its own as a formula, the gate of a SwiGLU layer with its
gradient, and trains with it; [Kernels of your own](docs/own_kernels.md) says how.

**In your own script** three things matter:

```python
model.to("tt")
with torch.autocast("tt", dtype=torch.bfloat16):  # products in bf16, the matrix unit's format
    loss = model(x).square().mean()
torch.save(model.state_dict(), "model.pt")  # load it elsewhere with map_location="cpu"
```

In diffusers, transformers and accelerate name the device as you would name `cuda`: `.to("tt")`, `device_map="tt"`,
`torch.Generator("tt")`. `Trainer(bf16=True)` and `Accelerator()` find the card by themselves.

**No card at hand?** `KOMOREBI_NN_DEVICE=host` runs the same calls on the CPU: right, but slow, for trying code. It
warns where a card would raise.

None of these scripts was written for a card, and nothing was compiled between their first step and their last. What
does the card run, then?

## What happens to a line

A step of that training makes 892 calls to the device, and each is started by itself.

A Tenstorrent card is a grid of small processors, the Tensix cores. Each has 1.5 MB of memory of its own, a matrix unit,
a vector unit and two processors that only move data; a network on the chip joins the cores to each other and to eight
banks of DRAM. A Blackhole P150A gives a program 120 of them. Beside them sit four larger processors, the X280s, which
run ordinary C. Follow one line of `examples/diffusion.py` through all of this, the linear layer that makes the queries,
keys and values:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-dark.svg">
  <img src="docs/images/call-light.svg" width="880" alt="Four panels. First: the line q, k, v = self.qkv(x) passes torch, the planner, the queue's order and the list in the card; one call takes the host 20 microseconds, of which 0.9 are for its plan and 2.8 for writing it. Second: the command as 106 words, a row for each part, such as where x lies, how the cores are cut, a core's block and the addresses in its memory; the 20 words that differ for 160 images are marked, with their values beside those for 128. Third: the P150A's tile grid; the host's 11 lines land in the memory of X280 1, its thread passes the command to X280 0, which sends it to all 120 cores; one core's memory is opened: code, 807 KB of buffers for this product, and every kernel, there since the start. Fourth, on one scale of time: a plan looked up 0.9 microseconds, an empty call 4.2, a call on the host 20, the product 248 for 128 images and 307 for 160, and the first call with 160 images, once, 5 to 7 milliseconds; the whole model forward with 160 images takes 47 milliseconds the first time and 32 the second.">
</picture>

*One call, from the line to the cores: a line of Python becomes 106 words, and the card does the rest. Another batch
changes 20 of the words and no code. The words are the planner's own, the times those of one recorded training step.*

**On the host, a call becomes words.** Torch sees that `x` is on `tt` and hands the call to the device. There a planner
decides how the cores share the work: which of them work on the same rows, how many tiles each takes at a time, where in
its memory each buffer begins. (A tile is 32 x 32 numbers, the unit the matrix hardware works on.) For this layer the
decision is 106 words, 424 bytes. They say everything about the shape; the kernel's code says nothing about it.

**On the card, a thread takes over.** The words go into a list in the memory of an X280, together with the numbers of
the calls that must end first: those that write what this one reads, or use what it writes. A thread on that X280 walks
the list and starts each call as soon as those have ended, up to eight side by side. Python is not asked. It has long
gone on to the next line: of the 66 ms of a step, the card waits for Python less than one.

**On the cores, nothing is loaded.** All kernels are one program, which every core holds from the moment the device
opens: maps, moves, reductions, norms, products, attention and its gradient, sorts, scatters, running sums, pooling and
the sends to a second card. A command names one of them and brings its words. That is why there is no build when a shape
changes, and why the batch of 160 pictures at the end of the example runs on the kernel that trained with 128.

**A new shape is not quite free.** The planner tries the ways to cut the card and estimates each one's time; for this
layer that takes the host 16 ms, once. From then on the plan is looked up in under a microsecond, and a call with 160
images takes 218 µs, beside 175 with 128. All layers together: the example's model needs 91 ms for its first forward
pass with 160 images and 27 ms for the second. Twenty of the 106 words change from 128 images to 160, and the most
interesting are those that say how the cores are cut: from four groups to three. What those groups do is the kernel's
business. (The words and the cut shown on this page are those of the build of 2026-12-25. Today's planner takes one
group of 12 x 10 cores for this layer, and 6 of 126 words change.)

## One form for products

So what is that kernel? It is the one for matrix products, and it is also the one for convolutions, in one, two and
three dimensions, with strides, dilation and groups. A product is `out[i, j]`: row `i` of `a` against column `j` of `b`,
summed over `k`. In a convolution `k` runs over the places under the window and over the channels at each of them, and
that is the whole difference:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-dark.svg">
  <img src="docs/images/product-light.svg" width="880" alt="Four panels. First: a matrix product and convolutions in one, two and three dimensions as four rows of one picture: the places that are read, laid end to end as row i of a, times column j of b, give out[i, j]; only the places differ, 1, 3, 9 and 27. Second: the P150A's grid as the planner cuts it for 128 images, four cells of 3 by 10 cores; the first core of a row reads a chunk from its bank and casts it along the row, the first of a column casts the weight's down the column, results go back to the banks; the cells begin at different pairs of banks. Beside it the cut for 160 images, three cells of 4 by 10. Third: one core, with its matrix unit, mover A and mover B above its memory drawn to scale: sums, result, chunks to be cast and chunks that have come; and the kernel's lines. Fourth: time against the number of multiplications for two matrix products and three convolutions, beside the line of what the matrix units alone could do: between 21 and 62 percent of it.">
</picture>

*One kernel for matrix products and for convolutions of any dimension. Cores in a row share what they read of `a`, cores
in a column what they read of `b`. The cut, the banks and the memory are those of the call in the last section.*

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

**How fast is that?** The matrix units of 120 cores can do 1.7 x 10¹⁴ multiplications a second at the precision used
here. Called from torch, a large product, 4096 cubed, reaches 62 % of that; a small one, 1024 cubed, is over in 31 µs
and reaches 21 %. The 3 x 3 convolutions here reach 25 to 46 %, on an image that lies as the convolution before left it.
An image fresh from the CPU has its channels first and is turned round before its first convolution; send it as
`channels_last` and that is saved. [Measured](docs/measured.md) has these times beside TT-NN's and a V100's.

Products are where the arithmetic is, but of the step's 892 calls only about a hundred are products. What are the
others?

## A few families

The others fall into a few families, each with one kernel or two. Attention comes first, because it could have been
three calls and is one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-dark.svg">
  <img src="docs/images/attention-light.svg" width="880" alt="Four panels. First: the call scaled_dot_product_attention on a P150A: 60 strips of two cores, each with 68 or 69 of the 4,096 rows of query tiles; one head is drawn larger, its eight rows dealt to cores 26 and 38 in turn, eight key tiles above it that meet the rows three at a time. Second: three tiles of scores in the registers become powers of two in place, are multiplied with the values and added to three tiles of sums; at the end the sums are divided; in a causal attention a row's keys end at its diagonal tile. All scores of the call would be 67 megabytes, a core keeps 20 kilobytes of a row. Third: the backward pass, a block of 6 by 8 pairs of tiles that gives the gradients of queries, keys and values, with its formulas and a core's memory to scale. Fourth: times for four shapes; for the example's, 359 microseconds against 3.17 milliseconds forward and 523 microseconds against 3.4 milliseconds for the gradients; with 4,096 queries and keys 2.42 against 24 milliseconds forward, the gradients not measured yet.">
</picture>

*The attention of the same model. A row of queries stays on one core and the keys come to it, so the matrix of scores is
never stored. That takes a ninth of the time of a matrix product, a softmax and another product.*

**Why one kernel.** Made of three calls, an attention writes its matrix of scores to DRAM, reads it for the softmax, and
reads the result again for the second product. For this layer that is 67 MB each time, and nobody wants to see it: what
matters is one weighted sum of the values for each query. So the kernel turns the work round. A row of queries stays on
one core, and all keys and values of its head are brought to it, a few at a time. The scores are made in the registers,
turned into weights in the same registers, used, and forgotten. Where there are fewer rows than cores, several cores
share the keys of a row, and their sums are added up at the end.

**A softmax needs a sum it does not have yet.** The weights must be divided by the sum over all keys, and the last keys
have not come when the first are used. The kernel adds up both, the weighted values and the weights, and divides once at
the end. The other difficulty is size: an exponential soon leaves the range of a float. So each weight is a power of two
of the score's distance from the largest one so far, and when a larger one comes that would push a weight past 2^16, the
two sums are scaled down to it.

**The backward pass is one kernel too.** Its three gradients need the same weights again. Instead of keeping the matrix,
the forward pass keeps one number a query, the logarithm of its sum, and with it the backward pass makes any weight
again from its query and its key alone. It goes over the pairs once and adds to all three gradients on the way.

**A causal attention, a mask and dropout are the same two kernels.** In a causal one a row's keys end at its diagonal
tile. Within that tile the later keys get a score of -1e30, whose weight is zero, and the tiles after it are never
computed. Any other mask is added to the scores while they are in the registers. Dropout draws its random numbers there
too, and the backward pass draws the same ones again instead of keeping them.

**Long keys take two commands backward.** In one, the sums for all keys of a head must fit into a core. With 512 keys
they do. From about 600 on, for heads 64 wide, the pairs are gone over twice: once with the queries' rows shared out to
the cores, for the queries' gradient, and once with the keys' rows, for the other two. A core then holds sums for its
own rows only, so the number of keys has no limit but the card's memory.

**Where it ends.** Float32 inputs, a mask of its own for each query beside a causal order, a mask that is itself trained
and heads 1,024 numbers wide are made of ordinary calls.

The other families are simpler, and most of torch is made of them:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/families-dark.svg">
  <img src="docs/images/families-light.svg" width="880" alt="Two panels. First: torch's own table of 663 operators as areas: 580 run. Maps 204, reductions 96, views that need no kernel 93, products 59, moves 38, scatters 27, random numbers 18, norms 16, scans 16, sorts 13; hatched, 83 that are missing, such as svd, inv and det. Second: eight small pieces of the card, one for each family, with the cores the planner lights for one call and arrows for what they read and write: maps, reductions, norms, moves, scatters, sorts, exchanges between cards, and views, which make no call; each with its measured time.">
</picture>

*Above, PyTorch's own test table: 580 of its 663 operators run, each under the family that does its main work; the
hatched part has no kernel and raises an error that names it. Below, one call of each family: which cores work, who
reads what, and how long it takes.*

**Maps** make up a third of the table and more than half of the step's calls: arithmetic, casts, comparisons, random
numbers, the optimizer. A map's formula travels with the call as a short list of steps that the vector unit reads. So
the AdamW update of a parameter and its two averages is one call, and a new formula is not a new kernel. **Moves** are
what is left when nothing is computed: `cat`, indexing, a copy in another order. Most changes of shape are not even
that. A view changes sizes and strides, and every kernel can read through them, so `permute` and `chunk` cost no call at
all.

**Reductions** and **norms** differ in who holds what. A sum over a whole tensor has more cores than results, so each
core adds up a part and a few cores add up the parts. A norm over the last dimension keeps each row on one core, which
reads it from DRAM once for the mean, the spread and the result. **Scatters** turn the question round: every core takes
a
share of the index and sends each update to the core that owns its page, so no two cores ever write one page.

[The kernels](docs/internals/kernels.md) describes each one, and [operators](docs/internals/operators.md) lists what is
missing. A step strings 892 such calls together, and half of them are over within 20 µs. Who starts the next one?

## Python runs ahead

The card does. Python gives the calls and does not wait for them; a processor on the card starts each one. Here is a
whole step, recorded while it ran:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-dark.svg">
  <img src="docs/images/ahead-light.svg" width="880" alt="Four panels. First: one training step of 892 calls over 66 milliseconds on four lines: Python, which gives the forward pass in 2.8 milliseconds; the calls waiting in the list, which fills up and stays full with about 311 calls; the cores, coloured by family, which end the forward pass after 22 milliseconds; and the memory, at most 2.7 gigabytes, falling through the backward pass. Second: the same step by family, maps 34 milliseconds, moves 2, reductions 8, products 15, attention 3, norms 3.5; beside it one call of some families against a V100 in float16, which is 2.3 times as fast at an addition, 2.4 at gelu, 1.7 at a sum and 1.9 at a transpose, while the card is 2 times as fast at a large product and 3.0 at an attention. Third: 31 calls of the forward pass, given within 0.3 milliseconds and run over 6; casts of weights run early beside others. Fourth: ten of these calls as the card holds them: their lines in the list, their cores, the calls each waits for and when it ran, each starting as the last one it waits for ends; and the three lines of the thread on X280 1 that do it.">
</picture>

*One step of `examples/diffusion.py`: when Python has given the whole forward pass, the card has done an eighth of it,
and in all the cores wait 0.02 ms for Python. The colours are the families of the last section; the numbers
in the third and the fourth panel are those of the same calls.*

**The time Python takes is hidden.** Torch needs about 11 µs for a call, most of it in its own layers above the device,
and four in ten of the calls take the card no longer than that. If each had to wait for Python, much of the step would
be waiting. Instead Python has given the whole forward pass when the card has done an eighth of it, and stays ahead from
then on. When the list is full, Python waits for a free line, which costs the card nothing: the long stretch it seems to
spend in the backward pass is mostly that.

**Where the time goes.** So the step is as long as the card's own work, and half of that is maps: additions,
scalings, casts between float32 and bfloat16, activations. A map does little with each number it reads. Adding two
tensors of 8.4 million numbers moves 50 MB and takes 126 µs, 400 GB a second, where the card's DRAM gives at most 496.
More cores would not make that faster; faster memory would, and a V100 has it: its additions move 960 GB a second. Gelu,
sums and moves are near that limit too, most at 70 to 86 % of it. A product is the opposite case: every number it reads
is used many times, and there the card is ahead of the V100 in all but one of the sizes measured, by up to 3 times. That
is why the U-Net, which spends nearly two thirds of its time in products and attention, runs faster than on a V100, and
this training, which spends a quarter there, does not.

**The order is kept where it matters.** Each call carries the numbers of the calls it must wait for, worked out on the
host from the memory it reads and writes: whoever writes what it reads, whoever still reads what it overwrites. Calls
that share nothing may pass each other. Nobody asked for the casts of the weights to run early; they wait for nothing,
so they fill the cores that are free, and when their product comes they are done.

**Memory follows the same rule.** A tensor that dies in Python gives its memory back at once, while calls that use it
may still wait in the list. The next tensor can take that memory, because its first writer then waits for them. That is
why the memory of a step is what the program holds at one time, not what is on its way.

**What does cost** is asking for a value. `loss.item()`, a print or an `if` on a tensor makes Python wait until the card
has caught up, and then the card waits for Python to run ahead again. The example keeps its losses as tensors and prints
their mean every few hundred steps.

**And your step?** `komorebi_nn.profile()` tells where its time goes, by the cards' own clocks:

```python
with komorebi_nn.profile(steps=20) as p:
    for _ in range(20):
        step()
print(p)  # p.save("trace.json") writes every command for ui.perfetto.dev
```

`python docs/measure/steps.py --width 256 --depth 6 --profile` does so for the step above. On one card, the first of its
lines and the last two:

```
65.24 ms, a step of 20, on 1 card
operator                                                   commands   card 0, ms     %
linear_backward                                                  90        12.43  19.1
mul                                                             151         8.23  12.6
add                                                              59         8.05  12.3
sum                                                              41         7.88  12.1
copy_                                                           228         5.51   8.4
...
idle: no call given yet                                                     0.01   0.0
idle: between calls                                                         0.00   0.0
```

"Idle: no call given yet" is the time in which nothing ran and the card did not have the next call: it waited for your
program. If that line is large, a faster kernel would not help; a larger batch does, or fewer places where Python asks
for a value.

So this step loses less than a millisecond to Python, and the rest is the card's own work. To go faster, there must be
more of it.

## Two cards are one device

Two lines before the first use of `tt` put a second card under the same device; `KOMOREBI_NN_CARDS=2` does it without
them. The script stays as it is:

```python
import komorebi_nn
komorebi_nn.mesh([0, 1])
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-dark.svg">
  <img src="docs/images/cards-light.svg" width="880" alt="Five panels. First: two P150A cards side by side, 118 cores of each at work, one core that names what is exchanged and two link cores, four links between the cards; below, each card holds 64 of the 128 images, all 7.4 million parameters and the gradients of its images. Second: the sum of the gradients in three steps: each card sends the half it does not add up, adds up its own half in float32 and sends the sums back. Third: the operators of a step that exchange: one exchange sums the gradients of all weights, 19 of the 26 megabytes, and 14 gather small tensors. Fourth: where the time of a step goes on one card and on two: with 512 images the work on the images falls from 236 to 124 milliseconds, with 128 from 64 to 37, while the norm, AdamW and the average take about 1 on one card and on two and the exchanges 1; a step of 4 images on two cards takes 19 milliseconds, of which the cards wait 6 for Python. Fifth: two cards against one: 1.85 times as fast with 512 images, 1.44 for the classifier, 1.61 with 128 images, 1.50 for the language model, 1.07 with 32.">
</picture>

*Two cards, joined by four links, on the same training step: each takes half of the images, and the gradients of all
weights cross in one sum. A large batch is 1.85 times as fast on two cards; a small one gains nothing, because Python
sets the pace.*

**Nobody says how to split.** Before each call the device compares the ways to share it: every card doing all of it, or
each a half along one of its dimensions, with the exchange that this may need now or later. It takes the one with the
least time. A large batch is split along its images. The parameters stay on both cards, because every image needs them.
Tensors below 4 MiB are not split: each card works on all of them, because half of so short a call saves less than the
second card's commands cost. A model that fits on neither card is [split over the two](docs/running.md#a-model-larger-than-a-card). `shard`, `replicate`, `colwise` and `rowwise` place a tensor
by hand, and `placement(x)` says where one is.

**A gradient can wait to be summed.** Each card has the gradients of its own images, and the true gradient is their sum.
The device does not add them at once. It notes that the tensor is a sum still to be made, and makes it when somebody
reads the number, for all such tensors in one go. In this training that is the clip: autocast has turned each weight's
gradient back into float32 by then, which works on each card's part. So the gradients of the weights cross in one
exchange, and the loss in a second, very small one. Together they keep the cards busy for less than a millisecond.

**What the second card gives** depends on how much of the step belongs to the images. With 512 of them a step falls from
239 to 130 ms, 1.85 times as fast: the work on the images is nearly halved. What belongs to the parameters, the norm of
the gradients, AdamW and the average, takes about 1 ms on one card and on two, since both hold them all. Nor does Python
get faster. It has as many calls to give whatever the batch, and how long that takes depends on what else the host does:
a step of 4 images took 19 ms on two cards, and for 6 of them the cards waited for Python. With 32 images one card
needs 22 ms, and three runs on two cards took 20 to 21, so there is next to nothing to gain. With 128 images it is 66
against
41 ms.

Random numbers do not depend on how many cards there are, and a sum is made in float32 and rounded once, so a training
on two cards should end where it ends on one. Should. How would one know?

## Is it right?

A wrong kernel does not stop a training. It makes it a little worse, and nobody notices. So four things are compared,
from the smallest to the largest:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-dark.svg">
  <img src="docs/images/right-light.svg" width="880" alt="Four panels. First: torch's own samples of every operator as a bar, 38,738 run on the cards and none is wrong, 22,081 are refused by name. Second: the error of eight single calls against float64 on a logarithmic axis: the card's norms, sums and gelu lie on bfloat16's own rounding, 0.0017, its convolutions at 0.0033, its products at 0.0044 and its attention at 0.0063; a V100's in float16 are at 0.0002 to 0.0003, TT-NN's at its fastest settings between 0.0016 and 0.011. Third: the right answers of a classifier after each of five epochs, on one card, two cards and a V100 in bfloat16 and in float16: four curves on each other that end between 62.0 and 62.9 percent. Fourth: one SDXL picture, a red gate in an autumn lake, drawn four times from the same noise, with two details and the difference from the V100's in float32: 4.7 of 255 for the card in bfloat16, 3.0 for the V100 in bfloat16, 0.8 in float16; in bfloat16 bars of the gate are missing on both devices, and the card's stone is taller.">
</picture>

*None of the samples is wrong, single calls are off by one to four times bfloat16's rounding, a training ends where a
V100's does, and a picture is 4.7 of 255 from the float32 one, where a V100's in the same format is 3.0.*

**One operator at a time.** PyTorch tests its own backends with a table of operators and samples: ordinary shapes, empty
ones, broadcasts, views with odd strides, special values. In the last full run 38,738 samples ran on the cards and were
compared with the CPU. None is wrong. In 17 a sum cancels almost to zero, and what is left is bfloat16's rounding.
Another 22,081 are refused by name, for want of a kernel or a dtype. This finds a wrong formula or a wrong corner among
the shapes it has, and only there: two wrong gradients got through, and were [repaired
later](#what-it-does-not-do-yet).

**One call, to the last bit it has.** The samples allow a tolerance, so an error that is small everywhere and always
points the same way would pass. Larger calls are therefore held against float64. Norms, sums and maps are as near as
bfloat16 can write the answer down. A product is off by 2.6 times that and a convolution by twice, because two passes of
the matrix unit leave a product's last bits out; an attention by up to 3.7 times. TT-NN's are as far off or further.
`numerics(fidelity="HiFi3")` adds the third pass where that matters.

**A whole training.** What is left could still add up over steps. So the same script,
[classifier.py](examples/classifier.py), a vision transformer on CIFAR-10, trains on a card, on two and on a V100, and
each is asked about images it has not seen. After five epochs 62.8 % of the answers are right on one card and 62.9 % on
the V100. It is one run each: an earlier one on one card was up to 2.2 points away from this one in the first three
epochs.

**A whole model.** SDXL draws a picture in 28 steps, each on the result of the one before, from the same noise on every
device. The reference is a V100 in float32. A pixel of the card's picture in bfloat16 is 4.7 of 255 away from it on
average, and one of the V100's, also in bfloat16, 3.0. Most of that is the format's. The rest is mostly the two passes
of a product: with three the card comes to 3.5, and a picture takes 5.9 s for 5.2. It is not the same
picture, though. Small things settle differently in bfloat16, bars of the gate on both devices, the shape of a stone on
the card. In float16, which has three more bits, the V100 comes to 0.8.

Each family's page in [the kernels](docs/internals/kernels.md) gives its bounds and the largest error seen. If the
numbers are right, one question is left: how fast is it?

## Results

One card is a Blackhole P150A in bfloat16. The V100 is measured in float16, its faster format: it has no bfloat16 of its
own. Both run the same script, and a time is a median after a warm-up. In bold, the fastest of a row; the rows we lose
are here too. All of it, with the commands, the versions and the machine's load: [measured](docs/measured.md).

### Whole models

| Program, ms a step | Batch | One card | Two cards | V100 | Card / V100 |
|---|---|---:|---:|---:|---:|
| SDXL U-Net, a step with guidance | 2 latents | **180.8** | – | 298.9 | 0.60 |
| SDXL U-Net, its blocks compiled | 2 latents | **153.1** | – | – | – |
| SDXL VAE, decoding | 1 latent | **174.2** | – | 262.3 | 0.66 |
| ViT-B/16, 32 images | 32 images | **19.0** | – | 24.6 | 0.77 |
| ViT-B/16, one image | 1 image | **2.4** | – | 8.5 | 0.28 |
| Diffusion transformer, 7.4 M | 128 images | 65.8 | **40.8** | 60.8 | 1.08 |
| Diffusion transformer, 32.6 M | 128 images | 184.5 | **109.3** | 178.3 | 1.03 |
| Vision transformer, 4.8 M | 256 images | 25.7 | **17.8** | 26.0 | 0.99 |
| Language model, 4.8 M | 64 x 256 characters | 27.7 | **18.5** | 26.1 | 1.06 |
| ResNet-18, 11.2 M | 128 images | 19.5 | – | **18.9** | 1.03 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-models-dark.svg">
  <img src="docs/images/results-models-light.svg" width="880" alt="Three panels of bars. One step forward: the SDXL U-Net takes 181 ms on one card and 299 on a V100, the VAE 174 and 262, ViT-B/16 on 32 images 19.0 and 24.6, on one image 2.4 and 8.5. One training step: the diffusion transformer of 7.4 M parameters 65.8 ms on one card, 40.8 on two, 60.8 on the V100; of 32.6 M 184, 109 and 178; a vision transformer 25.7, 17.8 and 26.0, a language model 27.7, 18.5 and 26.1, ResNet-18 20 and 18.9. One SDXL picture from the prompt to the host: 5.23 s on the card, 9.08 on the V100.">
</picture>

*A step, its result waited for. The SDXL model is Kohaku-XL Zeta at 1024 x 1024; the trainings run forward, backward,
the clipping and AdamW. A dash: not measured yet.*

One card is ahead on the SDXL models and on ViT-B/16. In training it is even with a V100 on the vision transformer, 3 %
behind on the larger diffusion transformer and on ResNet-18, 7 % on the language model and 8 % on the small diffusion
transformer; two cards are ahead on all that were measured. The V100 has not run the U-Net with compiled blocks.

| Device | Picture, s | A step, ms | Decoding, ms | Pixels apart |
|---|---:|---:|---:|---:|
| one card, bf16 | 5.24 | 184.4 | 194 | 4.69 |
| V100, fp16 | 9.08 | 300.4 | 622 | 0.83 |
| one card, bf16, HiFi3 | 5.94 | 207.7 | 245 | 3.46 |

*One SDXL picture: 28 steps with guidance. Pixels apart: the mean distance to the V100's float32 picture, of 255. HiFi3:
three passes for a product, not two.*

### Single operators

Ours called from Python, one after another. TT-NN is Tenstorrent's own library on the same card, called from Python or
recorded beforehand, whichever is faster: with its tensors in DRAM, as ours are, and at its fastest, which may keep them
in the cores' own memory, split as one shape needs it. Both take two passes for a product.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-operators-dark.svg">
  <img src="docs/images/results-operators-light.svg" width="880" alt="Bars for 25 operators in four panels: Komorebi-NN, TT-NN at its fastest, a V100, and a black mark for the least time the card could take. Against the V100 the card is ahead in most products and convolutions, such as 673 against 1,747 microseconds for a product of 4096 cubed. Against TT-NN it is ahead in attention, 461 against 2,230 for 4,096 tokens and 66 against 167 for 1,024 with a causal mask, in group norm, softmax, gelu, gather, sort and topk, and in the largest product; it is behind in the convolutions, and where TT-NN keeps the tensors in the cores' memory, as in an addition, 146 against 6. Behind both: an embedding, 54 against 39 and 24.">
</picture>

*Microseconds a call. The two columns at the right are our time over theirs: under 1 we are faster, in bold where by
more than 3 %.*

| Operator, µs a call | Komorebi-NN | TT-NN, in DRAM | TT-NN, fastest | V100, fp16 |
|---|---:|---:|---:|---:|
| matmul 128 x 896 x 128 | **10.4** | 12.4 | 12.4 | 24.5 |
| matmul 32 x 4096 x 4096 | 97.4 | **82.1** | **82.1** | 88.2 |
| matmul 1024 x 1024 x 1024 | 31.0 | 30.1 | **18.9** | 42.1 |
| matmul 2048 x 2048 x 2048 | **111.8** | 112.1 | 112.1 | 246.1 |
| matmul 4096 x 4096 x 4096 | **673.0** | 777.4 | 777.4 | 1,747 |
| conv2d 3x3, 320 ch, 64 x 64 | 90.4 | 88.0 | **70.1** | 202.9 |
| conv2d 3x3, 512 ch, 64 x 64 | 172.7 | 147.2 | **122.8** | 283.1 |
| conv2d 3x3, 1280 ch, 32 x 32 | 199.7 | 191.4 | **173.0** | 605.8 |
| conv2d 3x3, 320 ch, 128 x 128 | 241.7 | 276.3 | **214.4** | 544.1 |
| attention 1 x 8 x 1024 x 64 | **62.4** | 202.4 | 202.4 | 114.0 |
| attention 1 x 8 x 4096 x 64 | **460.6** | 2,230 | 2,230 | 1,374 |
| attention 1 x 8 x 1024 x 64, causal | **65.9** | 166.9 | 166.9 | 101.8 |
| layer norm 4 x 1024 x 1280 | 65.8 | 98.2 | **29.6** | 37.8 |
| group norm 1 x 320 x 128 x 128 | **70.8** | 1,385 | 203.3 | 182.6 |
| softmax 8 x 1024 x 1024 | 90.4 | 163.6 | 136.4 | **51.2** |
| gelu 2 x 1024 x 5120 | 110.2 | 175.8 | 175.4 | **46.1** |
| add 2 x 1024 x 5120 | 146.3 | 142.0 | **6.0** | 65.0 |
| sum 8 x 1024 x 1024 over dim 1 | 48.3 | 61.0 | 39.7 | **29.0** |
| concat two 1 x 320 x 128 x 128, dim 1 | 97.9 | 110.7 | **33.5** | 45.9 |
| permute 2 x 320 x 128 x 128 to 0231 | 171.4 | 838.0 | **145.0** | 194.2 |
| transpose 4096 x 4096 | 171.0 | 173.8 | **52.5** | 319.2 |
| embedding 8 x 512 of 32000 x 1024 | 53.5 | 42.5 | 38.8 | **24.0** |
| gather 1024 of 8 x 32000, dim 1 | 55.6 | 340.8 | 179.6 | **14.0** |
| sort 8 x 32000 | 778.3 | 3,156 | 2,830 | **109.6** |
| topk 50 of 8 x 32000 | 108.5 | 177.9 | 173.6 | **104.9** |

With both in DRAM, TT-NN is faster by 26 % at an embedding and by 17 to 19 % at a convolution of 512 channels and a
product of 32 rows; six more are within 5 %, and we are faster at the other 16. With its tensors in the cores'
memory TT-NN is faster at 13 of the 25. The smaller the call, the better TT-NN does: at 32 rows it is ahead at
products, `cat`, transposes and attention. And it has an attention that is faster than ours, by 11 to 28 %, if an
error of 2.4 % instead of 0.6 % will do. All this is of a card that was not busy before. Seconds of heavy work lower
its clock: large products and convolutions then take 1.1 to 1.7 times as long, TT-NN's too, and of the convolution
that we do faster in DRAM the two are even. [Measured](docs/measured.md#operators) has both tables. Furthest
from what the card could do is attention, at 13 to 22 % of it; the convolutions are at 25 to 46 %.

### Where a step's time goes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-where-dark.svg">
  <img src="docs/images/results-where-light.svg" width="880" alt="A bar for each of four models, cut by kernel family. SDXL U-Net, 163.6 ms: products 77, maps 45, attention 29, normalisations 12. SDXL VAE, 164.1 ms: products 102, maps 30, normalisations 24, attention 5. ViT-B/16 on 32 images, 18.5 ms: products 8.2, maps 5.4, attention 2.1. A training step of the diffusion transformer, 65.3 ms: maps 34, moves 2, reductions 8, products 15, attention 3.1, norms 3.0. Below, the five longest calls of each.">
</picture>

*By the card's own clock, at the begin and the end of every command. Below, the longest calls with the shapes of their
tensors, the number of commands in brackets, in the colour of the family that takes most of the call. One step on a
card that was not busy before; the table above has steps over several seconds.*

| ms | Step | Commands | product | map | attention | normalize | reduce | move | nothing runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SDXL U-Net | 163.6 | 1681 | 77.0 | 45.4 | 28.9 | 11.9 | 0 | 0.3 | 0.1 |
| SDXL VAE | 164.1 | 122 | 102.0 | 30.0 | 5.0 | 23.8 | 0 | 3.4 | 0 |
| ViT-B/16, 32 images | 18.5 | 153 | 8.2 | 5.4 | 2.1 | 1.7 | 0 | 1.1 | 0 |
| diffusion, training | 65.3 | 892 | 14.9 | 33.6 | 3.1 | 3.0 | 8.0 | 2.5 | 0.0 |

In a step of the U-Net almost half the time is products. In a training step of a small model it is maps: the gradients,
the optimizer and the averaged weights are elementwise arithmetic.

### When the batch grows

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-batch-dark.svg">
  <img src="docs/images/results-batch-light.svg" width="880" alt="Images a second against the batch, 16 to 1024. Diffusion transformer of 7.4 M parameters: one card from 1,221 to 2,189, the V100 from 748 to 2,556. Vision transformer of 4.8 M: one card from 2,105 to 11,106, the V100 from 860 to 12,752.">
</picture>

*Training on one card and on a V100. The card's throughput grows slowly from 256 images on.*

## What it does not do yet

| | |
|---|---|
| Repaired on 2026-12-25 | builds from before gave wrong gradients, without an error, in two cases. Layer, group and batch norm at some shapes: the weight's gradient of a layer norm at `[7, 1, 300]`, the input's of a batch norm on large images. And attention with dropout, once more than 16 million random numbers had been drawn: the gradient dropped other weights than the output. If a training of yours used one of these, update and train it again |
| On no device | matrix decompositions, most special polynomials, many operators on complex numbers; of torchvision, `roi_pool`, `ps_roi_align`, `ps_roi_pool` and `deform_conv2d` |
| Not held | sparse, quantized and nested tensors, the float8 dtypes |
| Repaired on 2026-12-26 | builds from before gave attention's gradients for queries and keys wrong, without an error, where tokens are much alike: in the third step of a ViT-H/16 from random weights the last block's queries' gradient was 240 % off, now 4 % (9 % on the CPU in bfloat16). If a training of yours may have met this, update and train it again |
| Slow in float32 | products take 60 to 85 times as long as in bfloat16: use `torch.autocast` |
| Slow so far | attention in float32, attention with heads wider than 640 or a mask that learns, `grid_sample`, a loss of images with the classes at dim 1, the first call with a new shape, max pooling in float32 |
| Cards | one or two Blackhole P150A |
| Install | from source; no wheel on PyPI yet |

What has no kernel raises an error that names the operator; `KOMOREBI_NN_CPU_FALLBACK=1` runs it on the CPU instead. The
whole list is in [operators](docs/internals/operators.md).

## Different from the CPU

| | On `tt` |
|---|---|
| float16 | held as bfloat16 |
| float64 | held as float32 |
| int64 | int64 in torch, 32 bits on the card. A scalar or an upload outside -2147483648 to 2147483647 raises and names the value, so take a mask's fill from int32's limits; arithmetic wraps at 32 bits |
| Equal values | may come in another order from `topk` and an unstable `sort` |

The rest, and what changed from Kohaku-TT, is in [changes](docs/internals/changes.md).

## The repository

| Folder | What |
|---|---|
| [examples](examples) | a small network, convolutions, a classifier, a language model and a diffusion model to run |
| [src/komorebi_nn/native](src/komorebi_nn/native) | the torch side, the [bridge](docs/internals/bridge.md) below it, and the [queue](docs/internals/queue.md) |
| [src/komorebi_nn/kernels](src/komorebi_nn/kernels) | the [kernels](docs/internals/kernels.md), a folder a family, and their planners |
| [tests](tests) | the operators, models, kernels and the queue |
| [docs/measure](docs/measure) | the scripts behind the numbers of this page |
| [docs](docs) | [running](docs/running.md), [kernels of your own](docs/own_kernels.md), [from a formula to a class](docs/own_classes.md), [which call is wrong](docs/auditing.md), [weights in 8 or 4 bits](docs/block_floats.md), [measured](docs/measured.md), and the internals |

## Tests

```
pip install pytest pytest-xdist expecttest hypothesis
pytest -n 8
```

No test opens a card by itself. [Running](docs/running.md#tests) says what they compare and how the same samples run on
the cards.

## Licence

[Apache 2.0](LICENSE).
