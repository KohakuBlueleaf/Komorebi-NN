---
title: Running
summary: The first run, building before a card is taken, where the build and the logs are kept, the environment variables, and the tests.
---

# Running

## The first run

The first use of a card builds what runs on it: Komorebi-NN's card module, Komorebi's host module and the kernels. It
takes a minute or two, once for an install and a tt-metal tree, and a line on stderr says each step. Later starts take a
few seconds and print nothing.

## Building before a card is taken

On a shared machine, or so that a job does not wait, build first, with no script:

```
python -m komorebi_nn.prebuild
```

It builds, on pretended cards, everything a session loads: for one card and, on a machine with two, for the two
(`--cards 0` or `--cards 0,1` for one of these). It opens them as a run does, about 15 s each, and says "built already"
where nothing was left to build. Run it again after the environment was moved or copied: what is built belongs to its
place. `kmr prebuild --cards 0 your_script.py` on a script that uses Komorebi-NN builds the same at the script's first
use of a card and ends the script there.

The library is built when the package is installed, the kernels where the cards are, from the headers beside the package
and those of Komorebi. When one of the headers that both use has changed since the library was built (Komorebi was
updated, or a source tree was), opening a card raises an error that names the header and the command that builds the
library again, before the card is touched. A comment or a line break is no change.

A [kernel of your own](own_kernels.md) that is a formula has nothing to build. One that is a class is built at its first
call, about 4 s of compiling. `build` takes that ahead, and under `kmr prebuild` off the card, when it stands before the
script's first tensor on `tt`:

```python
matmul.build(((1024, 512), torch.bfloat16), ((512, 640), torch.bfloat16))
```

## Where it is kept

What is built is kept in two folders, and a later run finds it when it looks in the same ones:

- Komorebi's cache: `KMR_CACHE`; unset, `build/komorebi` in a Komorebi clone installed with `-e`, else
  `~/.cache/komorebi`;
- tt-metal's cache: `~/.cache/tt-metal-cache`, or under `TT_METAL_CACHE`.

With neither variable set, a prebuild and a run use the same folders. When a job queue or a wrapper sets one for the
run, set it for the prebuild too.

## Logs

What the build and tt-metal report, the kernel and L1 tables and tt-metal's log lines, goes to
`komorebi-nn-card<N>.pid<PID>.log` in Komorebi's cache, a file for each process, of which the last eight stay. The
errors of a card that does not open and of a kernel that does not end name the file. Komorebi's own examples print their
report; Komorebi-NN keeps it in that file. When `TT_LOGGER_FILE` is set, tt-metal's lines go there instead. tt-metal's
reports, which it would write into a folder `generated` where the script runs, go to a folder of the same name beside
the log, or where `TT_METAL_LOGS_PATH` says.

## A kernel that does not end

It is given up after 20 s, with a line on stderr at the next call: the operator, its shapes and where its cores waited.
The cores are asked to leave it, and the run goes on where they do; that they do is tested on the host, not yet on a
card. The values of its result are undefined, and so are those of everything made from it, a tensor written in place
included: after an optimizer's step with such a gradient the parameters are lost, and every later use of them raises.
Load a checkpoint into new tensors, or start again. `torch.tt.synchronize()` raises it too, once.

When the cores do not leave the kernel, or the next kernels cannot be loaded, the run is over: a line says so, and every
later call raises. A program that makes no call and waits for none is not told before its next one.

## Workers and other processes

A card belongs to the process that opened it. A process forked from that one, as a `DataLoader`'s workers are on Linux,
cannot use it, and is told so as with CUDA: "Cannot re-initialize tt in forked subprocess". Let the workers give CPU
tensors and move them to tt in the main process. A process started by `spawn`, or forked before the first use of tt,
opens cards of its own, which no other may hold.

What is asked before the first use opens no card: `torch.tt.get_device_name()`, `mem_get_info()`, `memory_allocated()`
and their like answer from the driver's files, also while another process trains. The total is then about 1 % from what
an opening finds, and of a card that another process holds nothing is free.

## A model larger than a card

Two cards are one device (`komorebi_nn.mesh([0, 1])`, or `KOMOREBI_NN_CARDS=2`), and each keeps every weight whole while
that fits: then no weight crosses between them. Where the weights do not fit, `model.to("tt")` splits as few of them as
it must, each half on one card, and says so in a line on stderr. Nothing has to be changed in the script:

```python
import komorebi_nn as knn
knn.mesh([0, 1])
model.to("tt")      # "the weights take .. and a card has room for ..: 1 Embedding, 96 Linears of .. are split .."
```

- **Before anything goes up** the sizes of all tensors, in the type they will have, are held against the memory that is
  free, less a tenth of a card for the work. `mesh([0, 1], work=0.2)` or `KOMOREBI_NN_WORK=0.2` leaves a fifth: for long
  sequences, large images, or a backward that keeps many activations. A model that fits in no way raises
  `torch.OutOfMemoryError` with the sizes, and nothing was moved. So does one that is too large for one card alone.
- **What is split**: what saves the most memory for what then crosses. An embedding by its features; the two linears of a
  feed-forward and the four of an attention together, so that what is between them stays on its card; the others by
  themselves. Whether a call then works on the halves or has the weight gathered for it is decided call by call, by what
  is sooner.
- **Training** needs room for the gradients and the optimizer's state as well. They are known when the optimizer is made:
  if they do not fit beside whole weights, more weights are split then, and their gradients and state with them. Make the
  optimizer after `.to("tt")`, as always.
- **Your own choice stays**: `knn.colwise(layer)`, `knn.rowwise(layer)` and `knn.replicate(layer)` on a module, before or
  after `.to("tt")`.
- **A model made on tt** (`with torch.device("tt"):`) comes layer by layer, and nobody knows yet how large it will be.
  Once whole parameters have no more room, they are split as they come. `knn.fit(model)` afterwards chooses with the
  whole model in view. It is also for a model beside which there is now more or less room; it returns what it split.
- `state_dict`, `load_state_dict`, `torch.save`, `.to("cpu")` and `.to(dtype)` are as ever: a split tensor is an ordinary
  one. Loading needs, for a moment, room for half of the largest tensor.

What it costs, on two P150A whose memory was made small so that the weights take 1.8 times the room that a card has for
them; bf16, the median of a step in ms, and GB on a card:

| | one card, whole | two, whole | two, split | | crosses a step |
|---|---:|---:|---:|---:|---:|
| a language model of 12 layers, 4 x 1,024 tokens | 75 | 51 | 69 | 0.89 of 1.5 GB | 1.1 GB |
| a video transformer of 12 layers, 7,800 tokens | 823 | 656 | 759 | 4.95 of 8.9 GB | 12.0 GB |
| SDXL's U-Net, 2 images of 1,024 x 1,024 | 134 | 104 | 220 | 3.23 of 5.1 GB | 4.0 GB |
| training 4 layers of the language model, AdamW | 137 | 119 | 121 | 1.11 of 2.0 GB | 3.4 GB |
| training 3 layers of the video transformer | 827 | 662 | 682 | 4.09 of 7.7 GB | 14.9 GB |
| training a smaller U-Net | | 239 | 378 | 2.19 of 3.9 GB | 6.6 GB |

The fourth column is the weights, for training with AdamW's state, of what they take whole.

A model on two cards that hold it whole is the quickest, so give it the room if there is any:
[block floats](block_floats.md) halve the weights of linears.

## What crosses between the cards

```python
with knn.profile(steps=5) as p:
    for _ in range(5):
        step()
print(p.crossings())           # by module, the most bytes first
print(p.crossings(fold=True))  # layers.0, layers.1, .. as one: layers.*
p.crossed                      # every tensor: module, operator, kind, bytes, seconds
```

```
1142 MB crossed between the cards, in 10.90 ms
module                           operator      what               times        MB       ms
model.layers.*.mlp.down_proj     linear        summed                12   805.306    5.376
model.layers.*.mlp.gate_proj     linear        gathered              12   201.327    2.223
model.layers.*.self_attn.q_proj  linear        weight gathered        5    41.943    0.557
```

`what` says what happened: a value was `gathered` on both cards, `moved` to a split along another dimension, or `summed`,
each card having had its own terms; `weight gathered` is a weight that was split and that a call took whole. The bytes
are those on the links, both ways. In a backward the module is the one whose forward made the step; the sums of many
gradients cross in one exchange, whose time is shared by their bytes. Inside a compiled model the module is the
outermost one. While no profile is on, nothing is noted.

## The first step of a compiled model

`torch.compile` traces the whole model at its first call, and for a large one that is most of the wait: of 20 s for
SDXL's U-Net the device's own part is half a second. A model made of many blocks of one kind need not be traced whole.
diffusers' `compile_repeated_blocks()` compiles each such block, and those that are alike share one trace; in a model of
your own call `block.compile()` on each. SDXL's U-Net in bf16, a step with guidance at 1024 x 1024, one P150A, the median
of 40 steps, over which the card lowers its clock (the first few take a tenth less):

| | First step, s | Every other, ms |
|---|---:|---:|
| eager | 0.4 | 178 |
| `torch.compile(unet)` | 21 | 155 |
| `unet.compile_repeated_blocks()` | 1.6 | 151 |

What lies between the blocks runs in eager then, and nothing is joined over a block's end.

The tracing leaves objects behind that Python's garbage collector takes away later, in one of the first fifty steps or so:
with the blocks compiled that step took 0.4 to 0.5 s. `gc.collect()` after the first step has it over at once.

## An RMS norm written out

Many models write their RMS norm in single steps, transformers' `LlamaRMSNorm` among them. In eager each step is a call
of its own. `torch.nn.RMSNorm` and `F.rms_norm` are one, and so is their gradient; 2 x 1,024 x 2,048 in bf16, one
P150A, microseconds of the card:

| | Forward | Gradients |
|---|---:|---:|
| `F.rms_norm(x, (2048,), weight, eps)` | 54 | 105 |
| written out, eager | 447 | 1,092 |

`torch.compile` finds the norm however it is written, in fp32 over the last dimension, and gives the one call for it ([graphs](internals/graphs.md)). In eager
the device does not replace a module's code: write `F.rms_norm` where speed matters.

## Functions in fp32 between bf16 tensors

Below HiFi4 the device makes `tanh`, `sigmoid`, `exp`, `silu` and `gelu` of a bf16 tensor as exact as a bf16 needs, and
sooner than of an fp32 one. `torch.compile` does the same where a script casts to fp32 before such a function and back
to bf16 behind it, with only factors and signs between them ([the rule](internals/graphs.md#maps-joined)); what is
summed, compared, returned or kept in fp32 has the full function. `komorebi_nn.numerics(fidelity="HiFi4")` around the
call makes all of them the full ones, and so does `torch.compile(model, backend="tt", options={"join": False})` for
these casts, at the price of every joined call.

## Products in one phase

The matrix unit multiplies two tiles in phases, each of which takes a part of the factors' bits. At HiFi2, the default,
it takes two: 7 bits of the first factor and all 8 of a bf16 weight. `komorebi_nn.numerics(fidelity="LoFi")` around a
call, or `KOMOREBI_NN_FIDELITY=LoFi`, asks for the first phase alone, which leaves the weight 5. The error of a product,
as the norm of what differs from float64 over the norm of the result, for normal values:

| Weight | LoFi | HiFi2 | HiFi4 |
|---|---:|---:|---:|
| bf16 | 0.026 | 0.0044 | 0.0017 |
| [bfp8](block_floats.md) | 0.019 | 0.0044 | 0.0017 |
| bfp4 | 0.0044 | 0.0044 | 0.0017 |

These are against the weight as its format holds it. Bits that are left out are cut off, not rounded: at LoFi a product
with a bf16 weight is 2 % too small on average, at HiFi2 0.3 %. A bfp4 weight has 3 bits, so it is multiplied in one
phase at HiFi2 too. That changes no bit of a product, and nobody has to ask for it.

At LoFi it is always the second factor, a weight or a convolution's kernel, that keeps 5 bits, whatever the shapes, so the
error is the same for every layer: 0.025 to 0.028 in convolutions and their gradients. With a block float as the *first*
factor the second is a bf16 and loses its bits: 0.024 with bfp8 and bfp4 alike.

**What LoFi reaches**: `linear`, `matmul`, convolutions, attention and their gradients, in bf16 and with block floats; and
the products of a [class of your own](own_classes.md) whose threads name no fidelity, if its kernel has no
`min_fidelity`. **What it does not**: fp32 products, which the vector unit makes; products inside another operation, as in
an average pool; a kernel or a tile function of yours that names its `fidelity=`.

**What it gains** depends on what a product waits for. Of 46 linear products, bf16 and bfp8, 42 took as long as at HiFi2
or less, up to 21 % less; four took 3 to 17 % longer, for the plan is chosen by an estimate that is not exact. On average
it is 3 % less. Large models gain most: they run at the card's limit of power, and a phase less is energy saved.

**What it costs a model**: one forward of a diffusion transformer of 42 blocks with its trained weights, at three times of
its schedule, against the CPU in fp32, and the time of a step of two images of 4,396 tokens on one P150A:

| | Off by | A step |
|---|---|---:|
| the CPU in bf16 | 0.022, 0.018, 0.025 | |
| bfp8, HiFi2 | 0.027, 0.026, 0.034 | 839 ms |
| bfp8, LoFi for attention alone | 0.054, 0.049, 0.097 | |
| bfp8, LoFi | 0.068, 0.058, 0.097 | 720 ms |
| bfp4, HiFi2 | 0.18, 0.21, 0.35 | 662 ms |

Look at your own model's output before you keep it. `komorebi_nn.numerics_for(module, fidelity="LoFi")` sets it for a
part of a model.

## Calls given together

In eager a call is given to the card when the script makes it. While the card has other calls to do, one that could be a
single command together with the next is held until that is known: a `gelu` behind a `linear`, a sum behind a product or a
convolution, a map behind a map. What nobody reads between them is then not written. Nothing has to be changed for it.

- **The last bits may differ.** A value between joined calls is not rounded to bf16, and whether two calls are joined
  depends on how much the card has to do. So two runs of one script may differ in the last bits. A cast to bf16 that the
  script writes rounds as ever. For equal bits in every run set `KOMOREBI_NN_HOLD=0`, or call
  `komorebi_nn.hold_calls(False)`.
- **A script that stops giving calls** may leave up to eight that the card has not been given. They are given by the next
  call, by whatever reads a value or waits, as `torch.tt.synchronize()`, and when the cards close.
- **An error** of a held call, no memory for its result for one, may come at a later call.
- On several cards, and while `komorebi_nn.profile()` runs, no call is held: a profile shows them one by one.

## The host's clock

The calls of a training step are given by two threads in turns, yours and the one autograd runs `backward()` in. Each is
idle about half the time, so a kernel that sets a CPU's clock by its load (the governor `schedutil`) lets it sink, and
giving takes longer. Where a step is over before the host has given the next, in small models, that is the step's time.

So on the cards each thread that gives calls asks the kernel, once, to take it for at least 768 of 1024 busy
(`sched_setattr` with a minimum utilization). It needs no rights. What to know of it:

- It holds whenever that thread runs, for the rest of the thread's life: for your own Python in it as well, and where
  the card sets the pace too. A higher clock takes more power.
- Threads and processes that the thread starts, a `DataLoader`'s workers among them, do not inherit it. For that the
  thread carries the kernel's flag `SCHED_FLAG_RESET_ON_FORK`, which stays on it: they do not inherit a real-time policy
  or a negative nice value of yours either. The thread's own policy and nice value stay.
- A thread that has as high a minimum already, under `uclampset -m 1024` for one, is left alone.
- A kernel without it, or a container that forbids it, refuses. Nothing is said and all runs as without.
- `KOMOREBI_NN_HOST_CLOCK=0` asks for nothing, another number up to 1024 for that much.

Under another governor it may do nothing; `performance` holds the clock up by itself.
`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` says which one runs.

## Environment variables

| Variable | What |
|---|---|
| `KOMOREBI_NN_DEVICE` | `host` runs the calls on the CPU, without a card |
| `KOMOREBI_NN_CARDS` | how many cards the first use opens |
| `KOMOREBI_NN_CPU_FALLBACK` | `1` runs an operator without a kernel on the CPU |
| `KOMOREBI_NN_FIDELITY` | how many phases multiply two bf16 where no `numerics()` says it, and at `HiFi4` the full functions for bf16 too ([short ones](internals/kernels.md#a-map)): `LoFi`, `HiFi2`, `HiFi3` or `HiFi4`; unset, `HiFi2` |
| `KOMOREBI_NN_HOLD` | `0` gives every eager call by itself, as it comes ([calls given together](#calls-given-together)); `always`, for tests, holds some even when the card has nothing to do |
| `KOMOREBI_NN_HOST_CLOCK` | how busy, of 1024, the kernel is to take a thread that gives calls for when it sets the clock of its CPU; `0` asks for nothing; unset, 768 ([the host's clock](#the-hosts-clock)) |
| `KOMOREBI_NN_LOOKUP_COPIES` | `0` keeps no copies in rows of the weights that are looked up by an index ([what they take](internals/changes.md#better-for-a-user)) |
| `KOMOREBI_NN_MEMORY` | bytes to use of each card; unset, all |
| `KOMOREBI_NN_WORK` | the part of each card left free for the work where a model is split because it does not fit ([a model larger than a card](#a-model-larger-than-a-card)); unset, 0.1 |
| `KOMOREBI_NN_SPLIT_FROM` | the size in bytes from which a new tensor is split over two cards; unset, 4 MiB |

`komorebi_nn.fallback_counts()` says what ran on the CPU, and `komorebi_nn.counters()` what the cards ran and exchanged.

## Tests

`pytest -n 8` opens no card. The tests of the queue build against tt-metal's headers: `komorebi-runtime`, or a source
tree named by `TT_METAL_HOME`.

`tests/face` compares every operator in torch's own operator database, small networks and their training with the CPU, on
one pretended card and on two. `KNN_ALL_SAMPLES=1` runs all of torch's samples.

`tests/kernels/test_map.py`, `test_move.py` and `test_contract.py` run random maps, moves and products by the movers' own
code on the host. pytest runs a short draw of each. After a change of one's kernel or plan run it as a script too, with
another `--seed` and more `--cases`, and with `--card`: of five faults put into the movers and their plans on purpose,
the other tests of `tests/kernels` saw none.

`tests/queue/pretended.py` opens a card that says at once that each call is done and computes nothing. The planner, the
memory and the queue run over it as over a real card, at any size and in seconds, which the CPU's reference cannot show:
it keeps no tiles and would take hours. It has no values, so it finds a crash, a missing kernel or a lack of memory, never
a wrong number; `test_pretended.py` plans SDXL, Flux, Qwen3 and a ViT-H with it, forward and training.

Every list that a compiled graph keeps there is asked whether it is in order (`tests/queue/lists.py`): no call reads what
none before it has written, and none writes where another is still at work. `test_lists.py` asks it of graphs drawn at
random. A wrong order gives wrong values on a card and no error.

`tests/queue/same_commands.py` writes down every command that four whole models give such a card and compares two trees:
run it before a change of a planner is committed. A change that should not touch a plan differs in none; a constant
that hid another of the same name once changed 13 commands of a kernel nobody had meant.

`tests/queue/fitting_in_torch.py`, on two cards made small, runs, trains, saves and loads a model that fits on neither,
against the CPU.

Before a release every sample runs on the cards themselves, on one and on two: `tests/face/operators_on_cards.py` says
how, in parts of under two minutes, and lists what is wrong, what a card refuses and what ran on the CPU instead.

The last time on two cards, 2027-01-02, 54,807 samples ran. 54,659 were within torch's tolerance, and in 110 only
bfloat16's rounding of a sum that cancels was left. 38 were past the tolerance, in seven operators of the matrix unit
(attention, multi-head attention, 2-D and 3-D convolutions, transposed 1-D and 2-D ones, `bilinear`), at the two passes
a product takes by default; with `KOMOREBI_NN_FIDELITY=HiFi3` none of theirs is. 6,012 were refused by name. An operator
counts as running where at least half of its samples do, in the first of bfloat16, float32, int64 and complex64 that it
has: 584 of 663 (`docs/images/count_families.py`).
