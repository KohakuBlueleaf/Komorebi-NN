<h1 align="center"><img src="docs/images/mark.svg" width="44" align="center" alt=""> Komorebi-NN</h1>

<p align="center"><b>Change the device. Keep the code.</b><br>A PyTorch device for Tenstorrent cards.</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-1b6b5a?labelColor=4a4038" alt="License: Apache 2.0"></a>
  <a href="https://github.com/KohakuBlueleaf/Komorebi"><img src="https://img.shields.io/badge/kernels-Komorebi-9c2a10?labelColor=4a4038" alt="Kernels: Komorebi"></a>
  <a href="#install"><img src="https://img.shields.io/badge/PyTorch-2.15-0f52ba?labelColor=4a4038" alt="PyTorch 2.15"></a>
</p>

Komorebi-NN gives PyTorch the device `tt`: models, autograd, optimizers and `torch.autocast` run on a Blackhole P150A
as they do on `cuda`. Its kernels are written in [Komorebi](https://github.com/KohakuBlueleaf/Komorebi) and are one
program, which is loaded once and stays on the cores. Python appends commands to a list in the card, and the card runs
them by itself.

## One line changed

```python
import torch
from transformers import ViTForImageClassification

model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224", dtype=torch.bfloat16
)
model.to("tt")  # the changed line: it was "cuda"
model = torch.compile(model)  # one more, if you like: fewer commands

with torch.no_grad():
    images = torch.randn(32, 3, 224, 224, dtype=torch.bfloat16, device="tt")
    classes = model(pixel_values=images).logits.argmax(-1)
```

Images a second with this model, ViT-B/16, on one card:

| Batch | Ours | Ours, compiled | TT-NN | tt-xla |
|---:|---:|---:|---:|---:|
| 1 | 407 | 404 | – | 35 |
| 10 | 1,384 | 1,596 | **3,700** | 154 |
| 32 | 1,704 | 2,144 | – | 184 |

*Ours and tt-xla, Tenstorrent's compiler for PyTorch, are [measured alike](docs/measured.md#vit-b16-beside-tt-xla):
random weights in bfloat16, the logits brought to the host each time. tt-xla is 1.5.0.dev20260831000501 at
optimization level 0, its default and the only level that ran; its answers are as near to the CPU's as ours. TT-NN's
number is [published](https://github.com/tenstorrent/tt-metal/blob/v0.81.1/models/README.md) by Tenstorrent, for a
program written for this one model, in bfp8.*

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/whole-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/whole-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/whole-dark.svg">
  <img src="docs/images/whole-light.svg" width="100%" alt="Three columns. You write: pipe.to('tt'); loss.backward() and optimizer.step(); two lines of a formula with km.row_mean; torch.compile(model); komorebi_nn.mesh([0, 1]). The card runs it by itself: the tile grid of a P150A, and in the colour of each piece what its cores do: in an attention, keys go from core to core; in a product, tiles are cast along a row and down a column; in a mean, parts go up to one core; commands go from the host to the X280s and on to the cores; two link cores join a second card. Under it one training step of 66 milliseconds: Python gives the forward pass in 2.7, the cores run it in 22. What comes out: a picture by MOSS-Image, four small pictures by a network trained on a card, and five times. SDXL's U-Net 179 milliseconds, compiled 156; a training step 66, on two cards 41; a product 674 microseconds, TT-NN 777; an attention 63, TT-NN 202; a convolution 90, TT-NN 70.">
</picture>

*What you write, in the colour of what it makes the cores do, and what comes out. The ways of the tiles are drawn
schematically; the step and the times are measured.*

## How far it is

| | |
|---|---|
| Operators | 584 of the 663 in PyTorch's own test table. One that has no kernel raises an error with its name |
| Libraries | transformers and its `Trainer`, diffusers, accelerate, PEFT, timm, torchvision with its detection models |
| Training | autograd, `torch.autocast`, the clipping of gradients, PyTorch's optimizers |
| Cards | one Blackhole P150A, or two in one machine as one device |
| State | early development: built from source, and its interface may still change |
| Missing | matrix decompositions, sparse and quantized tensors; products in float32 are slow: [the list](#what-it-does-not-do-yet) |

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
PyTorch 2.15; with 2.16 it builds and its host tests run.

Without a card, `KOMOREBI_NN_DEVICE=host` runs the same calls on the CPU: right, but slow, for trying code. It warns
where a card would raise.

## Quick start

`import torch` finds the installed device, and the first use of `tt` opens the card:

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

### A picture

This is the example from the model card of [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), a
text-to-image model, with `"cuda"` read `"tt"`, and 16 steps in place of its 50. This and what follows need
`pip install diffusers transformers accelerate peft timm torchvision`.

```python
import torch
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(
    "OpenMOSS-Team/MOSS-Image-SFT",
    custom_pipeline="pipeline_moss_image",
    trust_remote_code=True,
    torch_dtype={"default": torch.bfloat16, "vae": torch.float32},
)
pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
pipe.to("tt")  # the model card says "cuda"

prompt = '''A wide view of a refrigerator beside a kitchen counter with a fruit bowl. A small sticky note on the refrigerator door is handwritten in Chinese:
"记得买牛奶和鸡蛋！
牛奶两盒，鸡蛋一打。
顺便带一袋面包。"'''

image = pipe(
    prompt,
    height=1024,
    width=1024,
    num_inference_steps=16,
    guidance_scale=3.0,
    uncond_skip_layers=[22],
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]
image.save("refrigerator_note.png")
```

<p align="center"><img src="docs/images/moss.jpg" width="512" alt="A steel refrigerator beside a kitchen counter with a bowl of fruit. On its door a yellow note with three lines of handwritten Chinese: remember to buy milk and eggs, two boxes of milk and a dozen eggs, and a bag of bread on the way."></p>

*The picture this made on one card. The prompt is the model card's own; the model is Apache-2.0.*

The text encoder, the transformer and the VAE all run on the card, one call after another. Moving the 26 GB there took
18 s, a step 1.8 s, and the picture was there 32 s after the prompt. Two more lines before the call compile the
transformer and hold its weights in [8 bits](docs/block_floats.md):

```python
import komorebi_nn

komorebi_nn.block_float_linears(pipe.transformer)
pipe.transformer.forward = torch.compile(pipe.transformer.forward)
```

Then the first step took 4 s, for the compiling, each later one 0.85 s, and all 16 took 16 s where they had taken 29.
The weights are rounded, so the picture is not quite the same one. These are times of one run each, the files already
in the host's memory.

### A training

```
python examples/diffusion.py
```

This downloads CIFAR-10, trains a diffusion transformer of 7.4 M parameters from nothing for 400 steps and draws eight
pictures of each class into `diffusion/`: a minute on one card, 39 s of it the steps. `--device cuda` runs the same
file on a GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/start-pictures-dark.svg">
  <img src="docs/images/start-pictures-light.svg" width="100%" alt="Sixteen pictures of four classes before the first step and after 100, 200 and 400 steps, from noise to vague small planes, cars, horses and ships, with the loss of each hundred steps and that on held-out images below.">
</picture>

*With `--every 100`, four of the ten classes. Before the first step the network's last layer is zero, so its picture
is the noise. What the network draws after a longer training is in the figure at the top.*

In a training script of your own three things matter:

```python
model.to("tt")
with torch.autocast(
    "tt", dtype=torch.bfloat16
):  # products in bf16, the matrix unit's format
    loss = model(x).square().mean()
torch.save(model.state_dict(), "model.pt")  # load it elsewhere with map_location="cpu"
```

### With the libraries

Libraries take `tt` where they take `cuda`: `.to("tt")`, `device_map="tt"`, `torch.Generator("tt")`. Those that look
for a device themselves find the card. The models here are small and begin from random weights, so that each block
runs as it stands.

**Trainer** finds the card by itself:

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments

data = [{"input_ids": x, "labels": x} for x in torch.randint(0, 256, (1024, 64))]
model = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_embd=128, n_layer=2, n_head=4))
args = TrainingArguments("out", bf16=True, max_steps=40)
Trainer(model=model, args=args, train_dataset=data).train()
```

**accelerate, and LoRA with PEFT**, going on with that model:

```python
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model

accelerator = Accelerator(mixed_precision="bf16")
model = get_peft_model(
    model, LoraConfig(target_modules=["c_attn"], fan_in_fan_out=True)
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loader = torch.utils.data.DataLoader(data, batch_size=32)
model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
for batch in loader:
    accelerator.backward(model(**batch).loss)
    optimizer.step()
    optimizer.zero_grad()
```

**timm**, with `torch.autocast`, which takes bfloat16 when no type is named:

```python
import timm

model = timm.create_model("convnext_atto", num_classes=10).to("tt")
with torch.autocast("tt"):
    loss = model(torch.randn(8, 3, 224, 224, device="tt")).square().mean()
loss.backward()
```

**Detection with torchvision**: Faster, Mask and Keypoint R-CNN train and infer. Their `nms` and `roi_align` have
kernels:

```python
from torchvision.models.detection import fasterrcnn_resnet50_fpn

model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=5)
model.to("tt")
images = [torch.rand(3, 480, 640, device="tt")]
boxes = torch.tensor([[40.0, 60.0, 200.0, 300.0]], device="tt")
targets = [{"boxes": boxes, "labels": torch.tensor([1], device="tt")}]
sum(model(images, targets).values()).backward()
found = model.eval()(images)
```

### The examples

| Script | What it does |
|---|---|
| [mlp.py](examples/mlp.py) | trains a small network on the card and on the CPU from the same start, their losses side by side |
| [classifier.py](examples/classifier.py) | trains a vision transformer on CIFAR-10 |
| [diffusion.py](examples/diffusion.py) | the training above; most of the figures below show one of its steps |
| [language.py](examples/language.py) | trains a transformer on the text of Python's manual, and writes from it |
| [sdxl.py](examples/sdxl.py) | draws with SDXL through diffusers; `--compile` for `torch.compile` |
| [qwen.py](examples/qwen.py) | a language model of transformers writes, learns a sentence in ten steps, and writes again |
| [own_kernel.py](examples/own_kernel.py) | trains a SwiGLU layer whose gate is a kernel of your own |

## A kernel of your own

Torch has no call for everything, and for what it lacks you can write the kernel yourself. Most of that is saying how
the work is divided: the card has 120 cores, each with its own small memory, and the same arithmetic divided another way
can take ten times as long. You can leave the division to Komorebi or make it yourself. Here is one computation, the
gated product inside a SwiGLU layer, `(x @ w1) * silu(x @ w2)`, written at three levels:

| You say | What is worked out for you | For |
|---|---|---|
| [what one element is](#one-element), a formula | everything else | arithmetic element by element, with sums and means of a row |
| [what one tile is](#one-tile), a thread | which core makes which tiles, who reads what and passes it to whom | products, and what follows them |
| [what one core does](#one-core), a handler | the code for the processors inside the core | a division of your own, steps that need the step before |

A tile is a square of 32 x 32 numbers. The card stores matrices in tiles, and its matrix unit multiplies one tile by
another.

### One element

```python
import komorebi as km
import torch

import komorebi_nn

kind = {"device": "tt", "dtype": torch.bfloat16}
x = torch.randn(16384, 1024, **kind)
w1, w2 = torch.randn(1024, 2048, **kind) / 32, torch.randn(1024, 2048, **kind) / 32


@km.tile_function
def gated(a, b):
    return a * km.silu(b)


gate = komorebi_nn.kernel(gated)
y = gate(x @ w1, x @ w2)
```

Read `gated` as if `a` and `b` were numbers: it is computed for every element. Of other elements it can use only sums,
means and extremes of its row, so it says only the gate, and the two products stay torch's. In return there is nothing
to divide and nothing to compile. It takes any shape, broadcasts, runs on both cards and has its place in a graph of
`torch.compile`. Its gradient is [a second formula](docs/own_kernels.md#its-gradient).

### One tile

To have the products in the kernel too, say what one tile of `y` is: the sum over `k` of tiles of `x` times tiles of the
weights, and then the gate.

```python
class GatedProduct(km.Program):
    K = km.constant()  # the tiles in a row of x
    x: km.Tensor
    w1: km.Tensor
    w2: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        a = km.Held[km.fp32, 32, 32]()  # a tile of sums, zero at first
        b = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            a += self.x.tiles[i, k] @ self.w1.tiles[k, j]
            b += self.x.tiles[i, k] @ self.w2.tiles[k, j]
        self.y.tiles[i, j] = gated(a, b)


product = komorebi_nn.kernel(
    GatedProduct,
    y=lambda x, w1, w2: (x.shape[0], w1.shape[1]),
    K=lambda x, w1, w2: -(-x.shape[1] // 32),
)
y = product(x, w1, w2)
```

`komorebi_nn.kernel` is told the shape of the result and the value of `K`, both from the shapes of the inputs. `tile` is
run once for each tile of `y`, here 512 x 64 times, and says nothing of cores. **The division follows from the
indices.** `x.tiles[i, k]` does not name `j`, so all tiles in row `i` of `y` need the same tile of `x`: one core reads
it from DRAM and casts it to the others that make row `i`. The weights do not name `i` and go the other way. How many
tiles a core makes follows from the shapes, and the kernel tells you:

```python
print(product.planned(x, w1, w2).made[0].report())
# ...
#   512 x 64 threads on 12 x 10 cores, 9 of i by 7 of j a core; i along the rows of cores
#   5 rounds, 5 of i by 1 of j: the sums of one take 516,096 B of a core's L1
# ...
```

### One core

At this level you cut the tiles. All 120 cores run the same handler. Each asks which one it is, `self.rank` of 120 or
column `self.x` and row `self.y` of the grid, and takes its tiles by that. The first cut that comes to mind gives each
core one column of `y`:

```python
# ByColumn: this core makes column j of y
j = self.rank
self.mine1.fill(km.Stream(w1.tiles[0 : self.K, j : j + 1]))
self.mine2.fill(km.Stream(w2.tiles[0 : self.K, j : j + 1]))
for i in range(rows):
    a = km.tile.zeros(km.fp32)
    for xs in km.Stream(x.tiles[i : i + 1, 0 : self.K], block=4):
        a += self.times(xs, self.mine1)
    # ... b in the same way, from mine2
    y.tiles[i : i + 1, j : j + 1].write(gated(a, b))
```

It keeps its column of both weights in its own memory and lets `x` stream past. Every line is reasonable, and it is the
slow one: each core at work reads all of `x`. The other cut gives each core a block of `y`, and then **the cores talk to each
other**. Those in one row of the grid need the same rows of `x`, so one of them reads and casts to the rest; those in
one column share the weights in the same way:

```python
# ByBlock: this core makes HIGH x WIDE tiles of y, from row i and column j, in each round
across = km.Broadcast(self, along="row", window=2)
down = km.Broadcast(self, along="column", window=2)
j = min(self.x * self.WIDE, columns - 1)
for turn in range(rounds):
    i = min((turn * 10 + self.y) * self.HIGH, rows - 1)
    for step in range(self.K // self.STEP):
        k = step * self.STEP
        if across.sender():  # one core of the row reads, the others receive
            xs = across.cast(
                x.tiles[i : min(i + self.HIGH, rows), k : k + self.STEP].read()
            )
        else:
            xs = across.arrive()
        # ... ws in the same way from w1, down the column
        self.a += self.times(xs, ws)
        # ... and w2, into self.b
    y.tiles[
        i : min(i + self.HIGH, rows), j : min(j + self.WIDE, columns)
    ].write(gated(self.a, self.b))
```

Both classes are whole in [own_kernel_cut.py](examples/own_kernel_cut.py), which runs all the ways of this section and
holds them against the CPU.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/own-cut-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/own-cut-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/own-cut-dark.svg">
  <img src="docs/images/own-cut-light.svg" width="100%" alt="Two cuts of y for the 120 cores, side by side. Cut by columns: 64 cores make a column of tiles each and 56 have none; each of the 64 reads its column of the weights and all of x from DRAM, x twice, 4 GiB in all; 10.7 milliseconds. Cut by blocks: 110 cores make 13 by 6 tiles in each of 4 rounds; the first core of each row of the grid reads its part of x and passes it along the row, the last core of each column reads a part of the weights and passes it up the column, so x is read from DRAM once, 32 MiB; 1.0 milliseconds.">
</picture>

*The tiles of `y` on the 120 cores, for `x` of 16,384 x 1,024 and weights of 1,024 x 2,048. At the left of each, what
one core takes of `x` and the weights and makes of `y`, schematically.*

**The cut alone makes it ten times faster.** By columns, 64 cores each read all of `x` twice. That is 4 GiB for a matrix
of 32 MiB, about as fast as the DRAM can give it, and the other 56 cores have nothing to do. By blocks, `x` is read
once. All the ways, in microseconds a call:

| Rows of `x` | 64 | 1,024 | 16,384 |
|---|---:|---:|---:|
| one element: torch's products, your gate | 53 | 136 | 1,246 |
| one tile | 77 | **95** | 1,041 |
| one core, by columns | 71 | 698 | 10,667 |
| one core, by blocks | 107 | 134 | 1,045 |
| torch's calls, one by one | 58 | 156 | 1,581 |
| torch's calls, joined by the device | 54 | 140 | **771** |

*One card, bfloat16, weights of 1,024 x 2,048; medians of calls in a row, at 1,343 MHz or more. Torch's calls are
`(x @ w1) * F.silu(x @ w2)`. At 1,024 rows they took 70 µs in some runs: how many of them the device joins depends on
what it has waiting.*

**Torch's own calls come first.** Given in a row, the device [joins them](docs/running.md#calls-given-together), the gate to
the product before it, and at 16,384 rows none of the kernels above is as fast. Measure them before you write a class, and
write one for what they do badly or cannot say. `r + (x @ w1) * g`, a residual with one row of scales, takes 646 µs as a
thread and 1,099 with torch's calls, at the same 16,384 rows. A recurrence, `h[t] = a[t] * h[t-1] + b[t]`, over 1,024
steps of 32 x 256 takes 836 µs as a handler and some 14,000 as a loop in Python. Both are in
[From a formula to a class](docs/own_classes.md), with what to ask before choosing a cut.

### Before you write a class

A formula is a command like the device's own. A class, with a thread or a handler, is a program of its own, and that has
its price:

- **Changing programs takes time.** The cores hold one program at a time. A class between other calls costs about 15 µs
  more, to change to it and back, so it is for work of 30 µs and more.
- **It is compiled at its first call**, in about 3.5 s. [`build`](docs/running.md#building-before-a-card-is-taken) does
  that ahead, without a card.
- **`torch.compile` does not take it into its graph.** The class runs between two graphs.
- **Two cards take as long as one**: each does the whole.
- **Sizes.** A thread takes any. A handler that picks its tiles itself needs multiples of 32 in the last two dimensions.
- **More tensors** may follow a thread's sums. A bias of shape `[1, 2048]` is `a + self.bias.tiles[0, j].row()`: one
  row, the same for all.
- **Its gradient** is [a Python function](docs/own_kernels.md#a-class) you give as `grad=`.

[Kernels of your own](docs/own_kernels.md) has all that a formula may contain, and the rest about classes.

## How it works

A Tenstorrent card is a grid of small processors, the Tensix cores. Each has 1.5 MB of memory of its own, a matrix
unit, a vector unit and two processors that only move data. A network on the chip joins the cores to each other and to
eight banks of DRAM. A Blackhole P150A gives a program 120 of them. Beside them sit four larger processors, the X280s,
which run ordinary C.

Most numbers of this chapter are of one program, a training step of `examples/diffusion.py` with 128 images on one
card. It makes 892 calls to the device.

### The way of a call

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/flow-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/flow-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/flow-dark.svg">
  <img src="docs/images/flow-light.svg" width="100%" alt="On the host, an eager line, a backward pass and a compiled graph go down through four parts: the face, which finds the kernel family; the bridge, which says how the result lies; the planner, which turns shapes into words; the queue, which finds the calls to wait for. A new shape stops in all four and takes 16 milliseconds once, a call seen before in the face and the queue and takes 3.8 microseconds, a compiled graph in the queue alone at 1.7 microseconds a command. Lines of 64 bytes then cross PCIe to X280 1 in the card, whose thread passes commands to X280 0 and on to 120 cores. A core holds every kernel in one program and takes the next command by itself. One word a card goes back to the host, which only loss.item() waits for.">
</picture>

*Three ways to the same cores. The dispatcher and the program on the cores are Komorebi's, and the kernels are written
in its language; the rest is this repository's.*

**Four parts on the host.** The face takes the operator from torch and finds its family: a product, a map, a move. The
bridge decides how the result lies and on which card, and reads a view as it lies, without a copy. The planner turns
the shapes into words: how the cores are cut, the blocks, the buffers. It makes no code. The queue finds which earlier
calls this one must wait for and writes it into the card. The plan of a shape is kept, so the next such call needs the
face and the queue alone, and what `torch.compile` has recorded needs only the queue.

One line of the example closer up, the linear layer that makes the queries, keys and values:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-closer-dark.svg">
  <img src="docs/images/call-closer-light.svg" width="100%" alt="Above, a line of Python on the host: torch finds the device of x, the planner cuts the work for the cores, the queue finds which calls it must wait for, and the list in the card is written; 6 microseconds in all, 1.0 for the plan and 3.0 for writing. Dashed lines open the writing into the card below: the tile grid of a P150A, where the host's lines land in the memory of X280 1, its thread gives the command to X280 0 at once, in its turn, and that one sends it to all 120 cores, where each core waits for the calls it needs and the product runs for 176 microseconds. One core's memory is opened: code, 418 KB of buffers for this product, and every kernel, there since the start.">
</picture>

**On the card, a thread takes over.** The words land in a list of 2,048 lines in the memory of an X280, with the
numbers of the calls this one must wait for: those that write what it reads, or use what it writes. The thread gives
the commands to the cores in the order of the calls and does not wait until those before have ended, for the cores see
to that themselves. Small calls are placed on cores that the last small ones left free, so several run side by side.

**On the cores, nothing is loaded.** All kernels are one program, which every core holds from the moment the device
opens. A command names one of them and brings its words. So what does a new shape change?

### A new shape is other words

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cuts-dark.svg">
  <img src="docs/images/cuts-light.svg" width="100%" alt="Above, a core's memory of 1.5 MB to scale: the program with every kernel, there since the start, and the part in which each command lays out its own buffers. Below, the 120 cores cut for five calls. 1,024 cubed: 88 cores, 11 by 8, 31 microseconds, 21 percent of the matrix units' speed. 4,096 cubed: all 120, 674 microseconds, 61 percent. 32 by 4,096 times 4,096 by 4,096: 60 cores in two halves that all have the one row of a, each with its own columns of b, 84 microseconds, 4 percent. 128 by 896 by 128: 32 cores in two halves, 10 microseconds, 1 percent. A 3 by 3 convolution of 320 channels: 110 cores, 90 microseconds, 25 percent. In the two cuts with halves each half sums its part of k, and the parts are added.">
</picture>

*Five calls of one kernel, as the planner cuts them for one card. Under each: the cores, the tiles a core makes at a
time and the steps of `k`, the dimension summed over, that it takes; the time, and the share of what the matrix units
of all 120 cores could do. A tile is 32 x 32 numbers, the unit the matrix hardware works on.*

**Each shape has its own cut.** The planner estimates the time of each way to cut the grid and takes the shortest.
Cores that make the same rows need the same rows of `a`, those that make the same columns the same columns of `b`; so
a page is read from DRAM by one core and cast to the others. One row of tiles against a wide weight leaves no rows to
share out: every core has that row and reads its own columns of the weight, 34 MB in all, which is most of that call's
time.

The cut is part of the command, and no cut needs a program of its own. This is the whole command of the linear layer
above, for two batches:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-words-dark.svg">
  <img src="docs/images/call-words-light.svg" width="100%" alt="The command as 126 words, a row for each part, such as where x lies, how the cores are cut, a core's block and the addresses in its memory. The 6 words that differ for 160 images are marked, with their values beside those for 128: the images, twice; the result's address and its step; the tile rows, 1,024 and 1,280; the blocks a core makes, 22 and 27. The cut, 12 by 10 cores, is the same.">
</picture>

**A new shape is not quite free.** Planning this layer takes the host 16 ms, once; from then on the plan is looked up
in a microsecond. With 160 images the call takes 218 µs on the card, with 128 it takes 176. The whole model needs 91
ms for its first forward pass with 160 images and 27 ms for the second. The cards compile nothing for it.

All five calls in the figure, the convolution too, are one kernel. How can it be both?

### One form for products

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-form-dark.svg">
  <img src="docs/images/product-form-light.svg" width="100%" alt="A matrix product and convolutions written as one sum over k: in a product k runs over the columns of a and the rows of b, in a convolution over the places under the window and the channels at each.">
</picture>

A matrix product sums `a[i, k] b[k, j]` over `k`. In a convolution `k` runs over the places under the window and over
the channels at each of them, and that is the whole difference. So one kernel makes matrix products and convolutions
in one, two and three dimensions, with strides, dilation and groups. For a convolution the planner adds a table that
says which rows of the input lie under the window. This is one core at work on the linear layer:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-core-dark.svg">
  <img src="docs/images/product-core-light.svg" width="100%" alt="One core at work on the linear layer: mover A reads chunks of x and casts them to 5 cores, mover B reads the weight and casts it to 12, both write finished blocks, and the matrix unit multiplies 2 by 8 tiles by 8 by 5. Its memory for this product, 418 KB to scale: three blocks of results, the bias, eight chunks of x, the weight's one. Below, the lines of the kernel that do it.">
</picture>

**Five processors work at once in a core.** Two movers bring the operands and carry finished blocks away. The other
three drive the matrix and vector units: unpack hands the tiles over, math multiplies, pack takes the sums out of the
registers, Dst.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/core-units-dark.svg">
  <img src="docs/images/core-units-light.svg" width="100%" alt="Five processors of one core over time, for silu of x times w plus b in three chunks. Mover A reads and casts x, mover B the weight, one chunk ahead of the math processor; unpack hands both over; math multiplies into one half of the register file Dst while pack adds b, runs silu on the other half and packs it, and the halves change places; mover B writes finished tiles. A frame marks a moment in which all five work. Below, to scale: product and silu as two calls take 290 microseconds with a trip to DRAM between them, as one call 171.">
</picture>

*Drawn in steps and not to scale. That silu is part of the product is so under `torch.compile`; eager makes two
calls.*

Dst has two halves. Math fills one while pack empties the other, and pack can run a short formula on the finished sums
before they leave. Where `k` is long, the sums stay in the core's memory in float32 until the last chunk is in, and
only then are they rounded to bfloat16.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-speed-dark.svg">
  <img src="docs/images/product-speed-light.svg" width="100%" alt="Five products against the least time the matrix units alone would need, on logarithmic axes. 1,024 cubed takes 31.0 microseconds and reaches 21 percent, 4,096 cubed 674.4 and 61 percent; 3 by 3 convolutions of 320, 512 and 1,280 channels take 90.4, 172.7 and 202.1 and reach 25, 34 and 45 percent.">
</picture>

*The line is what the matrix units of 120 cores can do with the two passes of a bfloat16 product: 1.7 x 10¹⁴
multiplications a second at 1,350 MHz.*

The image of a convolution lies here as the convolution before left it. One fresh from the CPU has its channels first
and is turned round before its first convolution; sent as `channels_last`, it is not.

Of the step's 892 calls only about a hundred are products. Attention could have been two of them with a softmax
between. Why is it not?

### Attention in one kernel

Made of three calls, an attention writes its matrix of scores to DRAM, reads it for the softmax and reads the result
again for the second product. Nobody wants to see that matrix: what matters is one weighted sum of the values for each
query. So a row of queries stays on one core, and the keys and values come to it, a few at a time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/deal-plain-dark.svg">
  <img src="docs/images/deal-plain-light.svg" width="100%" alt="An attention of 8 heads with 1,024 queries and keys, dealt to the 120 cores of a P150A: 56 lines of two cores, each head cut in seven pieces that lie side by side. A closer look at three lines of head 0, cores 8 to 13: each line has four or five tile rows of queries, its first core the keys 0 to 15 and its second the keys 16 to 31. The middle line reads a step of keys from DRAM and hands it to the lines above and below; each core has room for two blocks of keys; the two cores of a line send each other the sums of the rows that the other writes. The command has 100 words, the same for all cores.">
</picture>

*An attention of 8 heads and 1,024 tokens on the 120 cores, and three lines of its first head.*

**Nobody hands the work out.** From the words of the command and its own number a core works out which rows are its
own, which keys it reads from DRAM, which come from a neighbour and whom it hands them to. DRAM gives a step of keys
once for all lines that work on the same part of a head. While a core works on one block of keys, the next is coming
in beside it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-registers-dark.svg">
  <img src="docs/images/attention-registers-light.svg" width="100%" alt="Three tiles of scores in the registers become powers of two in place, are multiplied with the values and added to the row's sums; at the end the sums are divided. In a causal attention a row's keys end at its diagonal tile. All scores of the call would be 67 megabytes; a core keeps 20 kilobytes of a row.">
</picture>

**A softmax needs a sum it does not have yet.** The weights must be divided by the sum over all keys, and the last
keys have not come when the first are used. The kernel adds up both, the weighted values and the weights, and divides
once at the end. An exponential soon leaves the range of a float, so each weight is a power of two of the score's
distance from the largest one so far; when a larger one comes that would push a weight past 2^16, the two sums are
scaled down to it.

**A causal attention, a mask and dropout are the same kernel.** In a causal one a row's keys end at its diagonal tile.
Its first rows see few keys and its last rows all of them, so a core gets a piece from each end:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/deal-causal-dark.svg">
  <img src="docs/images/deal-causal-light.svg" width="100%" alt="The triangle of scores of a causal head, 32 by 32 tiles, cut in six pieces of rows for three cores. Each core has a piece near the top and one near the bottom: 176, 160 and 192 tiles of scores. One piece a core would be 15 to 177.">
</picture>

A mask is added to the scores while they are in the registers, and dropout draws its random numbers there.

**The backward pass keeps no matrix either.** The forward pass leaves one number a query, the logarithm of its sum,
and with it the backward pass makes any weight again from its query and its key. It goes over the pairs once and adds
to all three gradients on the way.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-times-dark.svg">
  <img src="docs/images/attention-times-light.svg" width="100%" alt="Times of four attentions, forward and the three gradients, as one kernel and as a product, a softmax and another product: the one kernel is 4 to 11 times as fast forward and 2 to 4 times backward. The example's own, 128 x 4 heads of 256 tokens, takes 247 microseconds forward and not 1,510.">
</picture>

*Grey: a matrix product, a softmax and another product, its bar always as long.*

[The kernels](docs/internals/kernels.md#an-attention) has the formulas of the backward pass, what changes when a head
has more keys than a core can hold sums for, and which attentions are still made of ordinary calls: float32 inputs,
heads 1,024 numbers wide, and a causal order with a mask of its own for each query.

What is left is most of torch, and it is simpler.

### The other families

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/families-table-dark.svg">
  <img src="docs/images/families-table-light.svg" width="100%" alt="Torch's own table of 663 operators as areas, one for each kernel family: 584 run. Maps are the largest, then reductions, views that need no kernel, products, moves, scatters, scans, random numbers, norms and sorts. Hatched, 79 that are missing, such as svd, inv and det.">
</picture>

PyTorch tests its own backends with this table. Each operator stands under the family that does its main work, and a
family is one kernel or two:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/families-cores-dark.svg">
  <img src="docs/images/families-cores-light.svg" width="100%" alt="Eight small pieces of the card, one for each family, with the cores that one call lights and arrows for what they read and write: maps, reductions, norms, moves, scatters, sorts, exchanges between cards, and views, which make no call; each with its measured time.">
</picture>

**Maps** are more than half of the step's calls: arithmetic, casts, comparisons, the optimizer. A map's formula
travels with the call as a short list of steps that the vector unit reads. So the AdamW update of a parameter and its
two averages is one call, and a new formula is not a new kernel. **Scatters** turn the work round: every core takes a
share of the index and sends each update to the core that owns its page, so no two cores ever write one page.

**Views** make no call at all. Every kernel can read through changed sizes and strides, and a result is left as the
next call reads it:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/lies-dark.svg">
  <img src="docs/images/lies-light.svg" width="100%" alt="Two storages and the lines of Python that look at them, each with the commands it makes. A projection's output of 1 x 1,024 x 512, its tiles coloured by head, two columns of tiles each: F.linear 1 command, view into heads 0, transpose 0, attention 1, transpose and reshape back 0, the next linear 1. A convolution's image of 320 channels and 64 x 64 pixels, kept as a matrix whose rows are the pixels: conv2d 1, group_norm 1, flatten and transpose into 4,096 tokens 0, attention 1.">
</picture>

*Commands of each line, counted on a card. A line with 0 only looks at the tiles in another way.*

A projection's output is a matrix of tiles, and its heads are columns of those tiles; attention reads them where they
are and leaves its result in the same order. A convolution leaves its image with a row for each pixel, and a norm
keeps it so, which makes an image a list of tokens without turning it.

[The kernels](docs/internals/kernels.md) describes each family, [operators](docs/internals/operators.md) lists what is
missing. A step strings 892 such calls together, and more than half of them are over within 20 µs. Who starts the next
one?

### Python runs ahead

The card does. Python gives the calls and does not wait for them:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-step-dark.svg">
  <img src="docs/images/ahead-step-light.svg" width="100%" alt="One training step of 892 calls on four lines: Python, which gives the forward pass in 2.7 milliseconds; the calls waiting in the list, which fills up and stays full; the cores, coloured by family, which end the forward pass after 22 milliseconds; and the memory, falling through the backward pass.">
</picture>

*One recorded step. The cores wait 0.01 ms for Python in all.*

**The time Python takes is hidden.** In the forward pass a call costs it 10 µs on average, most of that in torch's own
layers above the device, and nearly half of the calls take the card no longer. If each had to wait for Python, much of
the step would be waiting. When the list is full, Python waits for a free line, which costs the card nothing: the long
stretch it seems to spend in the backward pass is mostly that.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-calls-dark.svg">
  <img src="docs/images/ahead-calls-light.svg" width="100%" alt="31 calls of the forward pass, given in 0.3 milliseconds and run over 2.6, one behind the other, from 2.9 milliseconds on. Small casts take a few microseconds on one core beside the large calls.">
</picture>

**A core goes on by itself.** Every core has the next commands already and takes them in order. Each command carries a
bit for every earlier one that it must wait for, worked out on the host from the memory it reads and writes:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cores-go-on-dark.svg">
  <img src="docs/images/cores-go-on-light.svg" width="100%" alt="Above, small: a command at a time leaves 4.2 microseconds between two kernels. Below, ten recorded commands of a training step, numbers 78 to 87, given 2.8 to 3.2 milliseconds before they run. Each has a bit for each call it waits for. One core runs them one behind the other with no gap: map, product, attention, two small maps, product, maps and a norm. The product's weight is read while the map before it still runs. At the right, a core asks the first core of its row whether every core has left command 79, and goes on when it has.">
</picture>

*Ten of the calls in the figure before, under the same numbers. When a kernel begins and ends is recorded; what the
core does inside it is drawn schematically.*

What nobody is writing need not be waited for: a product's mover reads the weight while the call before still runs.
The thread itself waits only for another card, or for data that goes to the host or comes from it.

**Memory follows the same rule.** A tensor that dies in Python gives its memory back at once, while calls that use it
may still wait in the list. The next tensor can take that memory, because its first writer then waits for them. So the
memory of a step is what the program holds at one time, not what is on its way.

**What does cost** is asking for a value. `loss.item()`, a print or an `if` on a tensor makes Python wait until the
card has caught up, and then the card waits for Python to run ahead again. The example keeps its losses as tensors and
prints their mean every few hundred steps.

So the step is as long as the card's own work:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-spent-dark.svg">
  <img src="docs/images/ahead-spent-light.svg" width="100%" alt="The same step by family, in milliseconds: maps 32, products 15, reductions 8, attention 4.5, norms 3.9, moves 2.5. Beside it one call of some families against TT-NN's with its tensors in DRAM: an addition is as fast within 3 percent and a transpose within 2, and ours is quicker at gelu by 1.6 times, at a sum by 1.3, at a large product by 1.2 and at an attention by 4.8.">
</picture>

*Right, one call of ours beside TT-NN's, both with their tensors in DRAM.*

A map does little with each number it reads. Adding two tensors of 8.4 million numbers moves 50 MB and takes 126 µs,
400 GB a second, where the card's DRAM gives at most 496: more cores would not make it faster. Gelu, sums and
transposes are near that limit too, at 70 to 79 % of it. A product uses every number it reads many times, and there
the cores count.

`komorebi_nn.profile()` tells where the time of your own step goes, by the cards' clocks:

```python
with komorebi_nn.profile(steps=20) as p:
    for _ in range(20):
        step()
print(p)  # p.save("trace.json") writes every command for ui.perfetto.dev
```

`python docs/measure/steps.py --width 256 --depth 6 --profile` does so for the step above, here with the first of its
lines and the last two:

```
65.26 ms, a step of 20, on 1 card
operator                                                   commands   card 0, ms     %
linear_backward                                                  90        12.45  19.1
mul                                                             151         8.23  12.6
add                                                              59         8.05  12.3
sum                                                              41         7.87  12.1
copy_                                                           228         5.49   8.4
...
idle: no call given yet                                                     0.00   0.0
idle: between calls                                                         0.00   0.0
```

"Idle: no call given yet" is the time in which the card had no next call. If that line is large, a faster kernel would
not help; a larger batch does, or fewer places where Python asks for a value.

Here it is nothing. To go faster, there must be less work.

### A graph is a shorter list

Eager gives a call when it sees one, and cannot know what comes next. `torch.compile(model)` can. One block of the
example's transformer, forward, both ways:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/compiled-dark.svg">
  <img src="docs/images/compiled-light.svg" width="100%" alt="The commands of one transformer block on a scale of time. Eager: 33 commands, 3.4 milliseconds, each reading from DRAM and writing back. Compiled: 23 commands, 2.2 milliseconds. Ribbons join each eager command to the one that took it in: the maps behind each of the two layer norms go into the norm, and two maps behind each of the two branches become one. Python needs 0.23 milliseconds in eager and 0.09 compiled.">
</picture>

*Every box is a recorded command, as wide as it takes; a ribbon leads to the command that does its work in the
compiled list.*

**The commands are eager's, but fewer.** The first run goes through the device as in eager, and a recorder keeps the
commands. Before they are kept, neighbours are joined: a layer norm takes in the scale, the shift and the cast behind
it, maps that read each other become one map, a product takes in the sum or the silu behind it. What lies between
joined commands is not written to DRAM and not read again, and that is where the time goes. It is also rounded less
often, so the results are not eager's to the last bit.

**From the second run on, the list is given at once.** Python makes no call for each operator, and nothing is compiled
for the card, for the kernels are the same. [Graphs](docs/internals/graphs.md) has the rules.

That is as short as the list gets. The other way is a second card.

### Two cards are one device

Two lines before the first use of `tt`, or `KOMOREBI_NN_CARDS=2` without them. The script stays as it is:

```python
import komorebi_nn

komorebi_nn.mesh([0, 1])
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-two-dark.svg">
  <img src="docs/images/cards-two-light.svg" width="100%" alt="Two P150A cards side by side, 118 cores of each at work, one core that names what is exchanged and two link cores, with four links between the cards. Each card holds 64 of the 128 images, all 7.4 million parameters and the gradients of its images.">
</picture>

**Nobody says how to split.** Before each call the device compares the ways to share it: every card doing all of it,
or each a half along one of its dimensions, with the exchange that this may need now or later. It takes the one with
the least time. Tensors below 4 MiB are not split: half of so short a call saves less than the second card's commands
cost. `shard`, `replicate`, `colwise` and `rowwise` place a tensor by hand, and `placement(x)` says where one is, in
the words of the figure.

**A model that fits on neither card is split over the two.** `model.to("tt")` finds that out before it moves anything,
splits as few weights as it must and says which. A model that fits stays as it is, whole on each card. With weights 1.8
times what a card has room for, a language model of 12 layers took 69 ms a step, 51 whole on both cards and 75 on one.
What then crosses between the cards, layer by layer, a profile tells:
[a model larger than a card](docs/running.md#a-model-larger-than-a-card).

**A gradient can wait to be summed.** Each card has the gradients of its own images, and the true gradient is their
sum. The device notes that the tensor is a sum still to be made, and makes it when somebody reads the number, for all
such tensors in one go. In this training that is the clip:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-sum-dark.svg">
  <img src="docs/images/cards-sum-light.svg" width="100%" alt="The sum of the gradients in three steps: each card sends the half it does not add up, adds up its own half in float32, and sends the sums back.">
</picture>

*All gradients of the weights cross in this one exchange. [The
bridge](docs/internals/bridge.md#gradients-are-summed-together) says what may be done with a gradient before it is
summed.*

**What the second card gives** depends on how much of the step belongs to the images:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-gain-dark.svg">
  <img src="docs/images/cards-gain-light.svg" width="100%" alt="Two cards against one: 1.84 times as fast with 512 images, less for smaller batches, and almost nothing gained with 32.">
</picture>

With 32 images, three runs on two cards took 20 to 25 ms, so the gain in the last row is not a sure one. This is why:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-parts-dark.svg">
  <img src="docs/images/cards-parts-light.svg" width="100%" alt="Where the time of a step goes on one card and on two: the work on the images is nearly halved, the norm, AdamW and the average take about a millisecond on one card and on two, and the exchanges about one. A step of 4 images on two cards waits for Python for a third of its time.">
</picture>

*Timed with the profile on. The bars of 128 and of 4 images have one scale, those of 512 their own.*

Both cards hold all parameters, so their update takes as long as on one. And Python has as many calls to give whatever
the batch, so with a very small one the cards wait for it.

Random numbers do not depend on how many cards there are, and a sum is made in float32 and rounded once, so a training
on two cards should end where it ends on one. Whether it does is measured.

## Correctness

A wrong kernel does not stop a training. It makes it a little worse, and nobody notices. So four things are compared,
from the smallest to the largest.

**One operator at a time.** PyTorch's table comes with samples: ordinary shapes, empty ones, broadcasts, views with
odd strides, special values. Each that runs on the cards is compared with the CPU:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-samples-dark.svg">
  <img src="docs/images/right-samples-light.svg" width="100%" alt="Torch's own samples of every operator as a bar: 54,807 ran on two cards and 6,012 are refused by name. Of those that ran 54,659 are within torch's tolerance, in 110 only bfloat16's rounding of a cancelling sum is left, and 38 are past the tolerance, none of them with HiFi3.">
</picture>

The 38 past torch's tolerance are all in seven operators of the matrix unit: attention, multi-head attention,
convolutions in two and three dimensions, transposed ones in one and two, and `bilinear`. They come from the two passes
that a product takes by default; with three, `numerics(fidelity="HiFi3")`, none of these samples is past it. In another
110 a sum cancels almost to zero, and what is left is bfloat16's rounding. The refused ones want a kernel or a dtype.

This finds a wrong formula or a wrong corner among the shapes it has, and only there: wrong gradients got through three
times, and were [repaired later](docs/internals/changes.md#wrong-gradients-in-earlier-builds).

**One call, to the last bit it has.** The samples allow a tolerance, so an error that is small everywhere and always
points the same way would pass. Larger calls are therefore held against float64:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-errors-dark.svg">
  <img src="docs/images/right-errors-light.svg" width="100%" alt="The error of single calls against float64 on a logarithmic axis. The card's norms, sums and gelu lie on bfloat16's own rounding, its convolutions, products and attention above it; TT-NN's are as far off as the card's or further.">
</picture>

*The rms of the difference over the rms of the answer, TT-NN's at its fastest setting for the shape.*

Norms, sums and maps are as near as bfloat16 can write the answer down. A product is off by 2.6 times that, a
convolution by twice and an attention by up to 3.7 times, because two passes of the matrix unit leave a product's last
bits out. `numerics(fidelity="HiFi3")` adds the third pass where that matters.

**A whole training.** What is left could still add up over steps. So [classifier.py](examples/classifier.py), a vision
transformer on CIFAR-10, trains on one card, on two, and with PyTorch on CUDA, and each is asked about images it has
not seen:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-training-dark.svg">
  <img src="docs/images/right-training-light.svg" width="100%" alt="The right answers of a classifier after each of five epochs, on one card, on two and with PyTorch on CUDA in bfloat16 and float16: curves that lie on each other and end at 62 to 63 percent.">
</picture>

*One run each. An earlier one on one card was up to 2.2 points away from this one in the first three epochs.*

**A whole model.** SDXL draws a picture in 28 steps, each on the result of the one before, from the same noise. The
reference is PyTorch on CUDA in float32:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-picture-dark.svg">
  <img src="docs/images/right-picture-light.svg" width="100%" alt="One SDXL picture, a red gate in an autumn lake, drawn four times from the same noise, with two details and the difference from the float32 one of PyTorch on CUDA: 4.7 of 255 for the card in bfloat16, 3.0 for CUDA in bfloat16, 0.8 in float16. In bfloat16 bars of the gate are missing on both devices.">
</picture>

Most of the distance is the format's: in bfloat16 CUDA is 3.0 of 255 away too. The rest is mostly the two passes of a
product. With three the card comes to 3.3, and a picture takes 6.0 s where it took 5.2.

Each family's page in [the kernels](docs/internals/kernels.md) gives its bounds and the largest error seen.

## Results

One card is a Blackhole P150A in bfloat16, and a time is a median after a warm-up. TT-NN is Tenstorrent's own library
on the same card. The commands, the versions, the machine's load and the tables in full are in
[measured](docs/measured.md).

### Whole models

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/results-models-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/results-models-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-models-dark.svg">
  <img src="docs/images/results-models-light.svg" width="100%" alt="Three panels of bars. One step forward: the SDXL U-Net takes 179 ms on one card, 156 with its blocks compiled and 141 as Tenstorrent publishes of its own, the VAE 173 and 254, ViT-B/16 on 32 images 19.0, on one image 2.4. One training step: the diffusion transformer of 7.4 M parameters 65.6 ms on one card and 40.7 on two; of 32.6 M 184 and 109; a vision transformer 25.7 and 17.9, a language model 27.7 and 18.5, ResNet-18 19.5 on one. One SDXL picture from the prompt to the host: 5.23 s, and 5.96 s with three passes for a product.">
</picture>

*The SDXL model is Kohaku-XL Zeta at 1024 x 1024; the trainings run forward, backward, the clipping and AdamW under
`torch.autocast`, each step waited for.*

TT-NN's two times are published, not measured here: they are the targets of Tenstorrent's [own performance
test](https://github.com/tenstorrent/tt-metal/blob/v0.81.1/models/demos/stable_diffusion_xl_base/tests/test_sdxl_perf.py)
for SDXL on a P150, the card's time without the host's. Each model there is a program written for it, the U-Net's
linear weights in bfp8. Its U-Net runs one latent in 70.7 ms, so a step with guidance is twice that, and faster than
ours even with compiled blocks. For the trainings there is nothing to put beside ours.

With a larger batch a card does more: the diffusion transformer of 7.4 M goes from 1,221 images a second at a batch of
16 to 2,188 at 1,024, the vision transformer from 2,162 to 11,106. Most of that is reached at 256.

### Single operators

Ours are called from Python, one after another, with their tensors in DRAM. TT-NN is called from Python or recorded
beforehand, whichever is faster: once with its tensors in DRAM too, and once at its fastest, which may keep them in
the cores' own memory, split as one shape needs it. Both take two passes for a product.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-operators-dark.svg">
  <img src="docs/images/results-operators-light.svg" width="100%" alt="Bars for 25 operators in four panels: Komorebi-NN, TT-NN with its tensors in DRAM and at its fastest, and a black mark for the least time the card could take. Ours is ahead of both in attention, 464 against 2,230 microseconds for 4,096 tokens and 66 against 167 for 1,024 with a causal mask, in group norm, softmax, gelu, gather, sort and topk, and in the largest product, 674 against 777. It is behind TT-NN's fastest in the convolutions, and where that keeps the tensors in the cores' memory, as in an addition, 146 against 6. Behind both: an embedding, 54 against 43 and 39.">
</picture>

**With both in DRAM**, TT-NN is faster by 26 % at an embedding, by 17 % at a convolution of 512 channels and by 6 % at
one of 1,280. Six are within 3 %, and we are faster at the other 16.

**At its fastest**, TT-NN is ahead at 13 of the 25, nearly always with its tensors in the cores' memory: in all four
convolutions, and by far in an addition.

Three things the figure does not show. The smaller the call, the better TT-NN does: at 32 rows it is ahead at
products, `cat`, transposes and attention. It has an attention that is faster than ours, by 11 to 28 %, if an error of
2.4 % instead of 0.6 % will do. And seconds of heavy work lower the card's clock: large products and convolutions then
take 1.1 to 1.7 times as long, TT-NN's too. [Measured](docs/measured.md#operators) has the tables of all three.

### Where a step's time goes

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-where-dark.svg">
  <img src="docs/images/results-where-light.svg" width="100%" alt="A bar for each of four models, cut by kernel family. SDXL U-Net, 163.1 ms: products 78, maps 44, attention 29, normalisations 12. SDXL VAE, 163.7 ms: products 102, maps 30, normalisations 24, attention 5. ViT-B/16 on 32 images, 18.5 ms: products 8.2, maps 5.4, attention 2.1. A training step of the diffusion transformer, 65.5 ms: maps 32, moves 3, reductions 8, products 15, attention 4.5, norms 3.8. Below, the five longest calls of each.">
</picture>

*By the card's own clock, at the begin and the end of every command, in one step on a card that was not busy before;
the times of whole models are of steps over several seconds.*

In the U-Net products and attention take nearly two thirds of the time. In a training step of a small model it is
maps: the gradients, the optimizer and the averaged weights are elementwise arithmetic.

## What it does not do yet

| | |
|---|---|
| On no device | matrix decompositions, most special polynomials, many operators on complex numbers; of torchvision, `roi_pool`, `ps_roi_align`, `ps_roi_pool` and `deform_conv2d` |
| Not held | sparse, quantized and nested tensors, the float8 dtypes |
| Slow in float32 | products take 60 to 85 times as long as in bfloat16: use `torch.autocast` |
| Slow so far | attention in float32 or with heads 1,024 wide, `grid_sample`, a loss of images with the classes at dim 1, the first call with a new shape, max pooling in float32 |
| Cards | one or two Blackhole P150A |
| Install | from source; no wheel on PyPI yet |

`KOMOREBI_NN_CPU_FALLBACK=1` runs an operator that has no kernel on the CPU instead of raising. The whole list is in
[operators](docs/internals/operators.md).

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
| [examples](examples) | the scripts of [the examples](#the-examples), a convolution block and kernels of your own |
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

No test opens a card by itself. [Running](docs/running.md#tests) says what they compare and how the same samples run
on the cards.

## Licence

[Apache 2.0](LICENSE).
