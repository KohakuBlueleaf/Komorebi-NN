<h1 align="center"><img src="docs/images/mark.svg" width="44" align="center" alt=""> Komorebi-NN</h1>

<p align="center"><b>Change the device. Keep the code.</b><br>A PyTorch device for Tenstorrent cards.</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-1b6b5a?labelColor=4a4038" alt="License: Apache 2.0"></a>
  <a href="https://github.com/KohakuBlueleaf/Komorebi"><img src="https://img.shields.io/badge/kernels-Komorebi-9c2a10?labelColor=4a4038" alt="Kernels: Komorebi"></a>
  <a href="#install"><img src="https://img.shields.io/badge/PyTorch-2.15-0f52ba?labelColor=4a4038" alt="PyTorch 2.15"></a>
</p>

This is the example from the model card of [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), a
text-to-image model, with `"cuda"` read `"tt"`, and 16 steps in place of its 50:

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

Nothing was added for the card. The text encoder, the transformer and the VAE all run on it, one call after another, the
first two in bfloat16 and the VAE in float32, as the model card has them. Moving the 26 GB there took 18 s, a step 1.8
s, and the picture was there 32 s after the prompt: one run on one Blackhole P150A, the files already in the host's
memory. [Two more lines](#what-runs-with-the-device-changed) make a step about half as long.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/whole-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/whole-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/whole-dark.svg">
  <img src="docs/images/whole-light.svg" width="100%" alt="Three columns. You write: pipe.to('tt'); loss.backward() and optimizer.step(); two lines of a formula with km.row_mean; torch.compile(model); komorebi_nn.mesh([0, 1]). The card runs it by itself: the tile grid of a P150A, and in the colour of each piece what its cores do: in an attention, keys go from core to core; in a product, tiles are cast along a row and down a column; in a mean, parts go up to one core; commands go from the host to the X280s and on to the cores; two link cores join a second card. Under it one training step of 66 milliseconds: Python gives the forward pass in 2.8, the cores run it in 22. What comes out: a picture by MOSS-Image, four small pictures by a network trained on a card, and five times. SDXL's U-Net 181 milliseconds, a V100 299; a training step 66, a V100 61; a product 673 microseconds, TT-NN 777; an attention 62, TT-NN 202; a convolution 90, TT-NN 70.">
</picture>

*What you write, in the colour of what it makes the cores do, and what comes out. The ways of the tiles are drawn
schematically; the step and the times are measured.*

Models, autograd, optimizers and `torch.autocast` run on `tt` as they do on `cuda`. The kernels are written in
[Komorebi](https://github.com/KohakuBlueleaf/Komorebi), built once and loaded once: after that a call of any shape is a
few hundred bytes to a queue in the card, and nothing is compiled for it.

## Is it for you?

**It fits** if you have a Blackhole P150A, or two in one machine, and PyTorch code that you would rather not rewrite: to
make pictures, to train small and middle-sized models, to try a kernel of your own.

**It does not fit** if you need another card, more than two, a wheel from PyPI, sparse or quantized tensors, or much
float32 arithmetic in products. [What it does not do yet](#what-it-does-not-do-yet) has the list.

**Its state:** early development. It is built from source, and its interface may still change. PyTorch's own table of
operators has 663 entries, of which 580 run; what has no kernel raises an error that names it.

**How fast it is**, beside a V100:

| Program | One card | V100 |
|---|---:|---:|
| SDXL U-Net, a step with guidance, 1024 x 1024 | **181&nbsp;ms** | 299&nbsp;ms |
| The same with its blocks compiled | **153&nbsp;ms** | |
| SDXL VAE, decoding 1024 x 1024 | **174&nbsp;ms** | 262&nbsp;ms |
| An SDXL picture, 28 steps, from the prompt to the host | **5.2&nbsp;s** | 9.1&nbsp;s |
| Training a diffusion transformer, 7.4 M parameters, a step of 128 images | 66&nbsp;ms | 61&nbsp;ms |
| The same with 32.6 M parameters | 184&nbsp;ms | 178&nbsp;ms |

**Pictures are made faster on one card than on a V100. In training the two are about level:** a step on one card takes
from as long to 8 % longer. [Where the time of a step goes](#python-runs-ahead) says why, and [Results](#results) has the
rows we lose, against TT-NN too.

One card is a Blackhole P150A, in bfloat16. The V100 computes in float16, its fastest format that gives right results.
It is a 32 GB board with 72 compute units where a usual V100 has 80, and with faster memory, 1,133 GB a second against
898: a usual one should be somewhat faster in products and slower in additions, so read a difference of 10 % as even.
Both run the same PyTorch script. The conditions are in [measured](docs/measured.md).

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
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/start-lines-dark.svg">
  <img src="docs/images/start-lines-light.svg" width="100%" alt="The lines of examples/diffusion.py that name the device: the argument --device with tt as its default, the model moved to it, and autocast in bfloat16 around the loss.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/start-pictures-dark.svg">
  <img src="docs/images/start-pictures-light.svg" width="100%" alt="Sixteen pictures of four classes before the first step and after 100, 200 and 400 steps, from noise to vague small planes, cars, horses and ships, with the loss of each hundred steps and that on held-out images below.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/start-time-dark.svg">
  <img src="docs/images/start-time-light.svg" width="100%" alt="The time of the whole run as one bar: the start, the steps, which take most of it, the held-out images and the pictures, a minute in all.">
</picture>

*What the script prints and draws on one card, here with `--every 100`: four of its ten classes, a column each. Before
the first step the network's last layer is zero, so its picture is the noise. After one minute shapes and colours are
there and details are not; the pictures of a longer training are under [Is it right?](#is-it-right)*

[mlp.py](examples/mlp.py) trains a small network on the card and on the CPU from the same start, their losses side by
side. [classifier.py](examples/classifier.py) trains a vision transformer on the same images, and
[language.py](examples/language.py) a transformer on the text of Python's manual, from which it then writes.
[sdxl.py](examples/sdxl.py) draws with SDXL through diffusers, with `--compile` through `torch.compile`, and
[qwen.py](examples/qwen.py) has a language model of transformers write, learn a sentence in ten steps, and write again;
`pip install diffusers transformers accelerate` for these.

**In your own script** three things matter:

```python
model.to("tt")
with torch.autocast(
    "tt", dtype=torch.bfloat16
):  # products in bf16, the matrix unit's format
    loss = model(x).square().mean()
torch.save(model.state_dict(), "model.pt")  # load it elsewhere with map_location="cpu"
```

**No card at hand?** `KOMOREBI_NN_DEVICE=host` runs the same calls on the CPU: right, but slow, for trying code. It
warns where a card would raise.

## What runs with the device changed

Libraries take `tt` where they take `cuda`: `.to("tt")`, `device_map="tt"`, `torch.Generator("tt")`. Those that look for a
device themselves find the card. What follows needs
`pip install diffusers transformers accelerate peft timm torchvision`; the models here are small and begin from random
weights, so that each block runs as it stands.

**MOSS-Image** is the example above. Two more lines before the call compile its transformer and hold that one's weights
in [8 bits](docs/block_floats.md):

```python
import komorebi_nn

komorebi_nn.block_float_linears(pipe.transformer)
pipe.transformer.forward = torch.compile(pipe.transformer.forward)
```

On the same card, with the same prompt and 16 steps, the later steps then took 0.85 s each where they took 1.8. The first
took 4 s, for the compiling, and all 16 took 16 s and not 29: one run each. The weights are rounded, so the picture is not
quite the same one.

**SDXL** runs through diffusers too: [sdxl.py](examples/sdxl.py) draws with it, and its times are under
[Results](#results). Moving parts of a pipeline to the CPU and back, slicing and tiling were tried on a tiny SDXL.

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

**timm**, here with `torch.autocast`, which takes bfloat16 when no type is named:

```python
import timm

model = timm.create_model("convnext_atto", num_classes=10).to("tt")
with torch.autocast("tt"):
    loss = model(torch.randn(8, 3, 224, 224, device="tt")).square().mean()
loss.backward()
```

**Detection with torchvision**: Faster, Mask and Keypoint R-CNN train and infer. Their `nms` and `roi_align` have kernels:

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

## A kernel of your own

When torch has no operator for what you want, several calls do it, and each reads its inputs from the card's memory and
writes its result there. Write it as one formula instead. Read it as if `h` and `g` were numbers: it is computed for every
element, and `km.row_mean` is the mean of the row the element stands in.

```python
import komorebi as km
import torch
import torch.nn.functional as F

import komorebi_nn


@km.tile_function
def centred(h, g):
    d = h - km.row_mean(h)
    return km.silu(d) * g


@km.tile_function
def centred_slope(up, h, g):  # up: the gradient of the result
    d = h - km.row_mean(h)
    s = km.sigmoid(d)
    e = up * g * s * (1 + d * (1 - s))
    return e - km.row_mean(e), up * km.silu(d)  # of h, of g


gate = komorebi_nn.kernel(centred, grad=centred_slope)

h, g = torch.randn(2, 64, 512, device="tt", dtype=torch.bfloat16).unbind()
h.requires_grad_(), g.requires_grad_()
gate(h, g).sum().backward()
```

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/own-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/own-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/own-dark.svg">
  <img src="docs/images/own-light.svg" width="100%" alt="Left, a formula of two lines: d = h - km.row_mean(h), and return km.silu(d) * g. Ribbons tie its pieces to what they become. km.row_mean(h) becomes the first command, a reduction that makes one mean of each row. The subtraction, silu and the product with g become three steps of the second command, a map: each core reads h, the mean and g, its vector unit does the three steps one after another, and the core writes the result.">
</picture>

*A line of a formula, and what the cores do with it. The mean of a row needs the whole row, so it is a command before the
other; the rest is one.*

There is nothing to compile: the steps travel with the call, and the first one runs at once. Written with torch's
operators the same is four commands, and every value between them goes through DRAM. For 2048 x 5120 elements in bfloat16
the formula took 294 µs and torch's operators 448, on one P150A, the median of five rounds of 60 calls. Check a gradient
against torch's own on the CPU, in float64:

```python
a, b = (t.detach().cpu().double().requires_grad_() for t in (h, g))
(F.silu(a - a.mean(-1, keepdim=True)) * b).sum().backward()
print((h.grad.cpu() - a.grad).abs().max(), (g.grad.cpu() - b.grad).abs().max())
```

Here the largest differences were 0.008 and 0.009, bfloat16's rounding. A formula joins the others around it under
`torch.compile`. It takes any shape, views, broadcasting and both cards. What it cannot say, a product with what follows
it or a recurrence, is a class of Komorebi: [Kernels of your own](docs/own_kernels.md) has both, and
[own_kernel.py](examples/own_kernel.py) trains a SwiGLU layer with its gate as a formula.

None of the scripts above was written for a card, and a new shape compiles nothing. What does the card run, then?

## What happens to a line

A step of `examples/diffusion.py` makes 892 calls to the device, and each is started by itself.

A Tenstorrent card is a grid of small processors, the Tensix cores. Each has 1.5 MB of memory of its own, a matrix unit,
a vector unit and two processors that only move data; a network on the chip joins the cores to each other and to eight
banks of DRAM. A Blackhole P150A gives a program 120 of them. Beside them sit four larger processors, the X280s, which
run ordinary C. This is the way from a line of PyTorch to the cores, and back:

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/flow-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/flow-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/flow-dark.svg">
  <img src="docs/images/flow-light.svg" width="100%" alt="On the host, an eager line, a backward pass and a compiled graph go down through four parts: the face, which finds the kernel family; the bridge, which says how the result lies; the planner, which turns shapes into words; the queue, which finds the calls to wait for. A new shape stops in all four and takes 16 milliseconds once, a call seen before in the face and the queue and takes 5.7 microseconds, a compiled graph in the queue alone at 2.4 microseconds a command. Lines of 64 bytes then cross PCIe to X280 1 in the card, whose thread passes commands to X280 0 and on to 120 cores. A core holds every kernel in one program and takes the next command by itself. One word a card goes back to the host, which only loss.item() waits for.">
</picture>

*Three ways to the same cores. A new shape passes all four parts once; after that a call passes two of them, and a
compiled graph one.*

**Four parts on the host.** The face takes the operator from torch and finds its family: a product, a map, a move. The
bridge decides how the result lies and on which card, and reads a view as it lies, without a copy. The planner turns the
shapes into words: how the cores are cut, the blocks, the buffers. It makes no code. The queue finds which earlier calls
this one must wait for and writes it into the card. The plan of a shape is kept, so the next such call needs the
face and the queue alone. What `torch.compile` has recorded needs only the queue. The dispatcher and the program on the
cores are Komorebi's, and the kernels are written in its language; the rest is this repository's.

Now one line of `examples/diffusion.py` in detail, the linear layer that makes the queries, keys and values:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-closer-dark.svg">
  <img src="docs/images/call-closer-light.svg" width="100%" alt="Above, a line of Python on the host: torch finds the device of x, the planner cuts the work for the cores, the queue finds which calls it must wait for, and the list in the card is written; 7 microseconds in all, 0.9 for the plan and 3.0 for writing. Dashed lines open the writing into the card below: the tile grid of a P150A, where the host's lines land in the memory of X280 1, its thread gives the command to X280 0 at once, in its turn, and that one sends it to all 120 cores, where each core waits for the calls it needs. One core's memory is opened: code, 418 KB of buffers for this product, and every kernel, there since the start.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-words-dark.svg">
  <img src="docs/images/call-words-light.svg" width="100%" alt="The command as 126 words, a row for each part, such as where x lies, how the cores are cut, a core's block and the addresses in its memory. The 6 words that differ for 160 images are marked, with their values beside those for 128: the images, twice; the result's address and its step; the tile rows, 1,024 and 1,280; the blocks a core makes, 22 and 27. The cut, 12 by 10 cores, is the same.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-scale-dark.svg">
  <img src="docs/images/call-scale-light.svg" width="100%" alt="On one scale of time, from under a microsecond to milliseconds: looking a plan up, an empty call, a call on the host, the product on the card with 128 and with 160 images, and, once, the first call with a new shape.">
</picture>

*One call, from the line to the cores: a line of Python becomes 126 words, and the card does the rest. Another batch
changes 6 of the words and no code. The words are the planner's own, the times those of one recorded training step.*

**On the host, a call becomes words.** Torch sees that `x` is on `tt` and hands the call to the device. There a planner
decides how the cores share the work: which of them work on the same rows, how many tiles each takes at a time, where in
its memory each buffer begins. (A tile is 32 x 32 numbers, the unit the matrix hardware works on.) For this layer the
decision is 126 words, 504 bytes. They say everything about the shape; the kernel's code says nothing about it. None of
them is a constant of the code.

**On the card, a thread takes over.** The words go into a list in the memory of an X280, together with the numbers of
the calls it must wait for: those that write what this one reads, or use what it writes. A thread on that X280 walks the
list, which has 2,048 lines, and gives the commands to the cores at once, in the order of the calls. It does not wait
until the calls before have ended: the cores do that themselves. A small call is placed on cores that the last small one
left free, so that several can run side by side. Python is not asked. It has long gone on to the next line: of the 66 ms
of a step, the card waits for Python less than one.

**On the cores, nothing is loaded.** All kernels are one program, which every core holds from the moment the device
opens: maps, moves, reductions, norms, products, attention and its gradient, sorts, scatters, running sums, pooling and
the sends to a second card. A command names one of them and brings its words. That is why there is no build when a shape
changes, and why the batch of 160 pictures at the end of the example runs on the kernel that trained with 128.

**A new shape is not quite free.** The planner tries the ways to cut the card and estimates each one's time; for this
layer that takes the host 16 ms, once. From then on the plan is looked up in under a microsecond, and a call with 160
images takes 218 µs, beside 175 with 128. All layers together: the example's model needs 91 ms for its first forward
pass with 160 images and 27 ms for the second. The cards compile nothing for it. Six of the 126 words change from 128
images to 160: how many images there are, where the result goes, how many rows it has, and how many blocks each core
makes of it. The cut of the cores stays. For another layer it would not, and that is the kernel's business.

## One form for products

So what is that kernel? It is the one for matrix products, and it is also the one for convolutions, in one, two and
three dimensions, with strides, dilation and groups. A product is `out[i, j]`: row `i` of `a` against column `j` of `b`,
summed over `k`. In a convolution `k` runs over the places under the window and over the channels at each of them, and
that is the whole difference:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-form-dark.svg">
  <img src="docs/images/product-form-light.svg" width="100%" alt="A matrix product and convolutions written as one sum over k: in a product k runs over the columns of a and the rows of b, in a convolution over the places under the window and the channels at each.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cuts-dark.svg">
  <img src="docs/images/cuts-light.svg" width="100%" alt="Above, a core's memory of 1.5 MB to scale: the program with every kernel, there since the start, and the part in which each command lays out its own buffers. Below, the 120 cores cut for five calls. 1,024 cubed: 88 cores, 11 by 8, 31 microseconds, 21 percent of the matrix units' speed. 4,096 cubed: all 120, 673 microseconds, 62 percent. 32 by 4,096 times 4,096 by 4,096: 60 cores in two halves that all have the one row of a, each with its own columns of b, 97 microseconds, 3 percent. 128 by 896 by 128: 32 cores in two halves, 10 microseconds, 1 percent. A 3 by 3 convolution of 320 channels: 110 cores, 90 microseconds, 25 percent. In the two cuts with halves each half sums its part of k, and the parts are added.">
</picture>

*Five calls of one kernel, as the planner cuts them for one card. Under each: the cores, the tiles a core makes at a time
and the steps of k it takes, the time, and the share of what the matrix units of all 120 cores could do.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-core-dark.svg">
  <img src="docs/images/product-core-light.svg" width="100%" alt="One core at work on the linear layer: mover A reads chunks of x and casts them to 5 cores, mover B reads the weight and casts it to 12, both write finished blocks, and the matrix unit multiplies 2 by 8 tiles by 8 by 5. Its memory for this product, 418 KB to scale: three blocks of results, the bias, eight chunks of x, the weight's one. Below, the lines of the kernel that do it.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/core-units-dark.svg">
  <img src="docs/images/core-units-light.svg" width="100%" alt="Five processors of one core over time, for silu of x times w plus b in three chunks. Mover A reads and casts x, mover B the weight, one chunk ahead of the math processor; unpack hands both over; math multiplies into one half of the register file Dst while pack adds b, runs silu on the other half and packs it, and the halves change places; mover B writes finished tiles. A frame marks a moment in which all five work. Below, to scale: product and silu as two calls take 290 microseconds with a trip to DRAM between them, as one call 171.">
</picture>

*Inside a core, drawn in steps and not to scale: math fills one half of Dst while pack empties the other. That silu is
part of the product is so under `torch.compile`; eager makes two calls.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/product-speed-dark.svg">
  <img src="docs/images/product-speed-light.svg" width="100%" alt="Bars for products and convolutions of several sizes: what part of the matrix units' own speed each reaches when called from torch.">
</picture>

*One kernel for matrix products and for convolutions of any dimension. The places under a convolution's window are laid
end to end in row `i`. The core and its memory are those of the call in the last section.*

**Cores share what they read.** Two cores that make the same rows of the result need the same rows of `a`; two that make
the same columns need the same columns of `b`. The planner puts the first one under the other and the second side by
side. So a page is read from DRAM once for a whole group, by one core, and cast to the others over the network on the
chip: `a` down a column of cores, `b` along a row.

**Each shape has its own cut.** The planner weighs the ways to cut the grid by an estimate of their time. A large square
product takes all 120 cores, a smaller one 88. One row of tiles against a wide weight leaves no rows to share out: all
cores have that row, and each reads its own columns of the weight. In such a product `k` is shared out too: one half of
the cores sums the first part, the other half the second, and the two sums are added. Most of its time is the reading of
the weight, 34 MB, so the matrix units have little to do. Nobody tunes a layer by hand, and no cut needs a program of
its own: it is a few words of the command, and the kernel is in the core already.

**Five processors work at once in a core.** One mover brings `a`, the other `b`, and both can carry finished blocks
away. The other three drive the matrix and vector units: unpack hands the tiles over, math multiplies, pack takes the
sums out. The chunk that has come is multiplied while the next ones are on their way. The registers, Dst, have two
halves, which math and pack exchange. So pack can run a short formula, such as silu, on finished sums while math makes
the next ones, and a product with a silu takes 171 µs, where a product and a silu as two calls take 290. Where `k` is
long, the sums stay in the core's memory in float32 until the last chunk is in; only then are they rounded to bfloat16.
In the layer above one chunk has all eight tiles of `k`, and a block is finished with it: 2 x 5 tiles, 22 such blocks a
core. For a convolution there is one thing more: `a` is put together by a table, made by the planner, of the input's
rows that lie under the window.

**How fast is that?** The matrix units of 120 cores can do 1.7 x 10¹⁴ multiplications a second at the precision used
here: 2,048 a cycle and core at 1,350 MHz, halved by the two passes of a bfloat16 product. Called from torch, a large
product, 4096 cubed, reaches 62 % of that; a small one, 1024 cubed, is over in 31 µs and reaches 21 %. The 3 x 3
convolutions here reach 25 to 46 %, on an image that lies as the convolution before left it. An image fresh from the CPU
has its channels first and is turned round before its first convolution; send it as
`channels_last` and that is saved. [Measured](docs/measured.md) has these times beside TT-NN's and a V100's.

Products are where the arithmetic is, but of the step's 892 calls only about a hundred are products. What are the
others?

## A few families

The others fall into a few families, each with one kernel or two. Attention comes first, because it could have been
three calls and is one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/deal-plain-dark.svg">
  <img src="docs/images/deal-plain-light.svg" width="100%" alt="An attention of 8 heads with 1,024 queries and keys, dealt to the 120 cores of a P150A: 56 lines of two cores, each head cut in seven pieces that lie side by side. A closer look at three lines of head 0, cores 8 to 13: each line has four or five tile rows of queries, its first core the keys 0 to 15 and its second the keys 16 to 31. The middle line reads a step of keys from DRAM and hands it to the lines above and below; each core has room for two blocks of keys; the two cores of a line send each other the sums of the rows that the other writes. The command has 100 words, the same for all cores.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/deal-causal-dark.svg">
  <img src="docs/images/deal-causal-light.svg" width="100%" alt="The triangle of scores of a causal head, 32 by 32 tiles, cut in six pieces of rows for three cores. Each core has a piece near the top and one near the bottom: 176, 160 and 192 tiles of scores. One piece a core would be 15 to 177.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-registers-dark.svg">
  <img src="docs/images/attention-registers-light.svg" width="100%" alt="Three tiles of scores in the registers become powers of two in place, are multiplied with the values and added to the row's sums; at the end the sums are divided. In a causal attention a row's keys end at its diagonal tile. All scores of the call would be 67 megabytes; a core keeps 20 kilobytes of a row.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-backward-dark.svg">
  <img src="docs/images/attention-backward-light.svg" width="100%" alt="The backward pass: a block of pairs of query and key tiles that gives the gradients of queries, keys and values, with its formulas, the kernel's lines and a core's memory to scale.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/attention-times-dark.svg">
  <img src="docs/images/attention-times-light.svg" width="100%" alt="Times of four attentions, forward and backward, as one kernel and as a product, a softmax and another product: the one kernel is several times as fast in each.">
</picture>

*Above, one attention of 8 heads and 1,024 tokens, and head 0 of a causal one of 2 x 16 heads; then the attention of
the example's model. A row of queries stays on one core and the keys come to it, so the matrix of scores is
never stored. For the example's shape that takes a sixth of the time of a matrix product, a softmax and another
product. Grey is those calls, its bar always as long.*

**Why one kernel.** Made of three calls, an attention writes its matrix of scores to DRAM, reads it for the softmax, and
reads the result again for the second product. For this layer that is 67 MB each time, and nobody wants to see it: what
matters is one weighted sum of the values for each query. So the kernel turns the work round. A row of queries stays on
one core, and all keys and values of its head are brought to it, a few at a time. The scores are made in the registers,
turned into weights in the same registers, used, and forgotten. Where there are fewer rows than cores, several cores
share the keys of a row, and their sums are added up at the end.

**Nobody hands the work out.** The command has 100 words, and they are the same for every core: how many heads, in how
many pieces each is cut, how many cores make a line. From them and its own number a core works out which rows are its
own, which keys it reads from DRAM, which come from a neighbour and whom it hands them to. No thread and no host is asked
while the attention runs. Lines that work on one head at the same time form a chain: one of them reads a step of keys
and the others get it from core to core, so DRAM gives it once for all of them. In the next block of keys other lines
read. While a core works on one block the next one is already coming in beside it.

**A causal head is cut in pairs.** Its first rows see few keys and its last rows all of them. So where each core gets
two pieces, it is one from the top and one from the bottom: in the figure 160 to 192 tiles of scores a core, where single
pieces would be 15 to 177.

**A softmax needs a sum it does not have yet.** The weights must be divided by the sum over all keys, and the last keys
have not come when the first are used. The kernel adds up both, the weighted values and the weights, and divides once at
the end. The other difficulty is size: an exponential soon leaves the range of a float. So each weight is a power of two
of the score's distance from the largest one so far, and when a larger one comes that would push a weight past 2^16, the
two sums are scaled down to it. Often that is not needed: with many keys the kernel first bounds the scores by the lengths
of the queries and keys, and where none can leave the range it looks for no largest one.


**The backward pass is one kernel too.** Its three gradients need the same weights again. Instead of keeping the matrix,
the forward pass keeps one number a query, the logarithm of its sum, and with it the backward pass makes any weight
again from its query and its key alone. It goes over the pairs once and adds to all three gradients on the way.

**A causal attention, a mask and dropout are the same two kernels.** In a causal one a row's keys end at its diagonal
tile. Within that tile the later keys get a score of -1e30, whose weight is zero, and the tiles after it are never
computed. Keys that padding hides are left out the same way. Any other mask is added to the scores while they are in the
registers, and one that is trained gets its gradient from the same backward pass. Dropout draws its random numbers there
too, and the backward pass draws the same ones again instead of keeping them.

**Long keys take two commands backward.** In one, the sums for all keys of a head must fit into a core. With 512 keys
they do. From about 600 on, for heads 64 wide, the pairs are gone over twice: once with the queries' rows shared out to
the cores, for the queries' gradient, and once with the keys' rows, for the other two. A core then holds sums for its
own rows only, so the number of keys has no limit but the card's memory.

**Where it ends.** Float32 inputs, a mask of its own for each query beside a causal order and heads 1,024 numbers wide are
made of ordinary calls.

The other families are simpler, and most of torch is made of them:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/families-table-dark.svg">
  <img src="docs/images/families-table-light.svg" width="100%" alt="Torch's own table of 663 operators as areas, one for each kernel family: 580 run. Maps are the largest, then reductions, views that need no kernel, products, moves, scatters, random numbers, norms, scans and sorts. Hatched, 83 that are missing, such as svd, inv and det.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/families-cores-dark.svg">
  <img src="docs/images/families-cores-light.svg" width="100%" alt="Eight small pieces of the card, one for each family, with the cores that one call lights and arrows for what they read and write: maps, reductions, norms, moves, scatters, sorts, exchanges between cards, and views, which make no call; each with its measured time.">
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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/lies-dark.svg">
  <img src="docs/images/lies-light.svg" width="100%" alt="Two storages and the lines of Python that look at them, each with the commands it makes. A projection's output of 1 x 1,024 x 512, its tiles coloured by head, two columns of tiles each: F.linear 1 command, view into heads 0, transpose 0, attention 1, transpose and reshape back 0, the next linear 1. A convolution's image of 320 channels and 64 x 64 pixels, kept as a matrix whose rows are the pixels: conv2d 1, group_norm 1, flatten and transpose into 4,096 tokens 0, attention 1.">
</picture>

*Commands of each line, counted on a card. A line with 0 only looks at the tiles in another way.*

**A result lies as the next call reads it.** A projection's output is a matrix of tiles, and its heads are columns of
those tiles. Attention reads them where they are and leaves its result in the same order, so joining the heads again is
a view too. A convolution leaves its image with a row for each pixel, and a norm keeps it so: for an attention over the
pixels nothing has to be turned. What belongs to a part of a row, such as a mean over the width of a head, is made in
another order, heads first, which attention reads as well.

**Reductions** and **norms** differ in who holds what. A sum over a whole tensor has more cores than results, so each
core adds up a part and a few cores add up the parts. A norm over the last dimension keeps each row on one core, which
reads it from DRAM once for the mean, the spread and the result. **Scatters** turn the question round: every core
takes a share of the index and sends each update to the core that owns its page, so no two cores ever write one page.

[The kernels](docs/internals/kernels.md) describes each one, and [operators](docs/internals/operators.md) lists what is
missing. A step strings 892 such calls together, and half of them are over within 20 µs. Who starts the next one?

## Python runs ahead

The card does. Python gives the calls and does not wait for them; the cores take them one after another. Here is a
whole step, recorded while it ran:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-step-dark.svg">
  <img src="docs/images/ahead-step-light.svg" width="100%" alt="One training step of 892 calls on four lines: Python, which gives the forward pass in 2.8 milliseconds; the calls waiting in the list, which fills up and stays full; the cores, coloured by family, which end the forward pass after 22 milliseconds; and the memory, falling through the backward pass.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-spent-dark.svg">
  <img src="docs/images/ahead-spent-light.svg" width="100%" alt="The same step by family, in milliseconds: maps 34, products 15, reductions 8, norms 3.5, attention 3, moves 2.5. Beside it one call of some families against a V100: the V100 is faster at an addition, gelu, a sum and a transpose, the card at a large product and an attention.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ahead-calls-dark.svg">
  <img src="docs/images/ahead-calls-light.svg" width="100%" alt="31 calls of the forward pass, given within a fraction of a millisecond and run over several, one behind the other. Small casts take a few microseconds on one core beside the large calls.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cores-go-on-dark.svg">
  <img src="docs/images/cores-go-on-light.svg" width="100%" alt="Above, small: a command at a time leaves 4.2 microseconds between two kernels. Below, ten recorded commands of a training step, numbers 78 to 87, given 2.8 to 3.2 milliseconds before they run. Each has a bit for each call it waits for. One core runs them one behind the other with no gap: map, product, attention, two small maps, product, maps and a norm. The product's weight is read while the map before it still runs. At the right, a core asks the first core of its row whether every core has left command 79, and goes on when it has.">
</picture>

*One step of `examples/diffusion.py`: when Python has given the whole forward pass, the card has done an eighth of it,
and in all the cores wait 0.02 ms for Python. The colours are the families of the last section; the numbers
in the third and the fourth panel are those of the same calls. When a kernel begins and ends is recorded; what the core
does inside it is drawn schematically. The card computes in bfloat16, the V100 in float16.*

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

**A core goes on by itself.** If the card were given one command at a time, 4.2 µs would pass between two kernels: the
end goes up, the next command comes down. Instead every core has the next commands already. It takes them in order, and
each command carries a bit for every earlier one that it must wait for, worked out on the host from the memory it reads
and writes: whoever writes what it reads, whoever still uses what it overwrites. The core asks the first core of its row
whether all cores have left that command, and goes on when they have. What nobody is writing it need not wait for: the
mover of a product reads the weight while the call before still runs. The thread itself waits only for another card, or
for data that goes to the host or comes from it.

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
less of it.

## A graph is a shorter list

Eager gives a call when it sees one, and cannot know what comes next. `torch.compile(model)` can. Here is one block of
the example's transformer, forward, both ways:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/compiled-dark.svg">
  <img src="docs/images/compiled-light.svg" width="100%" alt="The commands of one transformer block on a scale of time. Eager: 33 commands, 3.4 milliseconds, each reading from DRAM and writing back. Compiled: 23 commands, 2.2 milliseconds. Ribbons join each eager command to the one that took it in: the maps behind each of the two layer norms go into the norm, and two maps behind each of the two branches become one. Python needs 0.25 milliseconds in eager and 0.13 compiled.">
</picture>

*One block of `examples/diffusion.py`, 128 images, no gradient, on one card. Every box is a recorded command, as wide as
it takes; a ribbon leads to the command that does its work in the compiled list.*

**The commands are eager's, but fewer.** The first run goes through the device as in eager, and a recorder keeps the
commands. Before they are kept, neighbours are joined. A layer norm takes the scale, the shift and the cast behind it,
so five commands become one. Maps that read each other become one map. What lies between joined commands is not written
to DRAM and not read again, and that is where the time goes: this block takes 2.2 ms and not 3.4. Products, attention
and the gelu stay as they were.

**From the second run on, the list is given at once.** Python makes no call for each operator: it gives the block in
0.13 ms, where eager needs 0.25. Nothing is compiled for the card, for the kernels are the same.

**Other graphs join other things.** A product takes in the sum behind it, or a [silu](#one-form-for-products). Neither
happens in this block: its residual is float32, and its gelu is the tanh form. [Graphs](docs/internals/graphs.md) has all
the rules. Values between joined commands are rounded less often, so the results are not eager's to the last bit.

## Two cards are one device

Two lines before the first use of `tt` put a second card under the same device; `KOMOREBI_NN_CARDS=2` does it without
them. The script stays as it is:

```python
import komorebi_nn

komorebi_nn.mesh([0, 1])
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-two-dark.svg">
  <img src="docs/images/cards-two-light.svg" width="100%" alt="Two P150A cards side by side, 118 cores of each at work, one core that names what is exchanged and two link cores, with four links between the cards. Each card holds 64 of the 128 images, all 7.4 million parameters and the gradients of its images.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-sum-dark.svg">
  <img src="docs/images/cards-sum-light.svg" width="100%" alt="The sum of the gradients in three steps: each card sends the half it does not add up, adds up its own half in float32, and sends the sums back.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-crossing-dark.svg">
  <img src="docs/images/cards-crossing-light.svg" width="100%" alt="The operators of a step that exchange between the cards: one exchange sums the gradients of all weights and is most of the bytes, the others gather small tensors.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-parts-dark.svg">
  <img src="docs/images/cards-parts-light.svg" width="100%" alt="Where the time of a step goes on one card and on two: the work on the images is nearly halved, the norm, AdamW and the average take about a millisecond on one card and on two, and the exchanges about one. A step of 4 images on two cards waits for Python for a third of its time.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-gain-dark.svg">
  <img src="docs/images/cards-gain-light.svg" width="100%" alt="Two cards against one: 1.85 times as fast with 512 images, less for smaller batches, and almost nothing gained with 32.">
</picture>

*Two cards, joined by four links, on the same training step: each takes half of the images, and the gradients of all
weights cross in one sum. A large batch is 1.85 times as fast on two cards; a small one gains nothing, because Python
sets the pace.*

*The parts of a step are timed with the profile on, the gains are medians without it. In the parts, the bars of 128 and of
4 images have one scale, those of 512 their own.*

**Nobody says how to split.** Before each call the device compares the ways to share it: every card doing all of it, or
each a half along one of its dimensions, with the exchange that this may need now or later. It takes the one with the
least time. A large batch is split along its images. The parameters stay on both cards, because every image needs them.
Tensors below 4 MiB are not split: each card works on all of them, because half of so short a call saves less than the
second card's commands cost. `shard`, `replicate`, `colwise` and `rowwise` place a tensor
by hand, and `placement(x)` says where one is, in the words of the figure.

**A gradient can wait to be summed.** Each card has the gradients of its own images, and the true gradient is their sum.
The device does not add them at once. It notes that the tensor is a sum still to be made, and makes it when somebody
reads the number, for all such tensors in one go. Adding two such gradients, scaling one or casting it needs no exchange:
each card works on its own part. In this training that is the clip: autocast has turned each weight's
gradient back into float32 by then, which works on each card's part. So the gradients of the weights cross in one
exchange, and the loss in a second, very small one. Together they keep the cards busy for less than a millisecond.

**What the second card gives** depends on how much of the step belongs to the images. With 512 of them a step falls from
239 to 130 ms, 1.85 times as fast: the work on the images is nearly halved. What belongs to the parameters, the norm of
the gradients, AdamW and the average, takes about 1 ms on one card and on two, since both hold them all. Nor does Python
get faster. It has as many calls to give whatever the batch, and how long that takes depends on what else the host does:
a step of 4 images took 19 ms on two cards, and for 6 of them the cards waited for Python. With 32 images one card
needs 22 ms, and three runs on two cards took 20 to 21, so there is next to nothing to gain. With 128 images it is 66
against 41 ms.

Random numbers do not depend on how many cards there are, and a sum is made in float32 and rounded once, so a training
on two cards should end where it ends on one. Should. How would one know?

## Is it right?

A wrong kernel does not stop a training. It makes it a little worse, and nobody notices. So four things are compared,
from the smallest to the largest:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-samples-dark.svg">
  <img src="docs/images/right-samples-light.svg" width="100%" alt="Torch's own samples of every operator as a bar: 38,738 ran on the cards and none is wrong; 22,081 are refused by name.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-errors-dark.svg">
  <img src="docs/images/right-errors-light.svg" width="100%" alt="The error of single calls against float64 on a logarithmic axis. The card's norms, sums and gelu lie on bfloat16's own rounding, its convolutions, products and attention above it; a V100's in float16 are lower, and TT-NN's are as far off as the card's or further.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-training-dark.svg">
  <img src="docs/images/right-training-light.svg" width="100%" alt="The right answers of a classifier after each of five epochs, on one card, on two and on a V100: curves that lie on each other and end at 62 to 63 percent.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/right-picture-dark.svg">
  <img src="docs/images/right-picture-light.svg" width="100%" alt="One SDXL picture, a red gate in an autumn lake, drawn four times from the same noise, with two details and the difference from the V100's in float32: 4.7 of 255 for the card in bfloat16, 3.0 for the V100 in bfloat16, 0.8 in float16. In bfloat16 bars of the gate are missing on both devices.">
</picture>

*None of the samples is wrong, single calls are off by one to four times bfloat16's rounding, a training ends where a
V100's does, and a picture is 4.7 of 255 from the float32 one, where a V100's in the same format is 3.0.*

**One operator at a time.** PyTorch tests its own backends with a table of operators and samples: ordinary shapes, empty
ones, broadcasts, views with odd strides, special values. In the last full run 38,738 samples ran on the cards and were
compared with the CPU. None is wrong. In 17 a sum cancels almost to zero, and what is left is bfloat16's rounding.
Another 22,081 are refused by name, for want of a kernel or a dtype. This finds a wrong formula or a wrong corner among
the shapes it has, and only there: wrong gradients got through three times, and were [repaired
later](docs/internals/changes.md#wrong-gradients-in-earlier-builds).

**One call, to the last bit it has.** The samples allow a tolerance, so an error that is small everywhere and always
points the same way would pass. Larger calls are therefore held against float64. Norms, sums and maps are as near as
bfloat16 can write the answer down. A product is off by 2.6 times that and a convolution by twice, because two passes of
the matrix unit leave a product's last bits out; an attention by up to 3.7 times. TT-NN's are as far off or further. The
figure shows the rms of the difference over the rms of the answer, TT-NN's at its fastest setting for the shape.
`numerics(fidelity="HiFi3")` adds the third pass where that matters.

**A whole training.** What is left could still add up over steps. So the same script,
[classifier.py](examples/classifier.py), a vision transformer on CIFAR-10, trains on a card, on two and on a V100, and
each is asked about images it has not seen. After five epochs 62.8 % of the answers are right on one card and 62.9 % on
the V100. It is one run each: an earlier one on one card was up to 2.2 points away from this one in the first three
epochs. The loss in the figure is the one after the fifth epoch.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/learned-dark.svg">
  <img src="docs/images/learned-light.svg" width="100%" alt="Two strips of four small pictures, a red car, a horse, a boat and a truck, drawn by the example's network after a longer training: one trained on the card, one on a V100. They are nearly the same pictures.">
</picture>

*Drawn by the network of `examples/diffusion.py` after a longer training, on the card and on a V100, both in bfloat16.*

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
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/results-models-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/results-models-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-models-dark.svg">
  <img src="docs/images/results-models-light.svg" width="100%" alt="Three panels of bars. One step forward: the SDXL U-Net takes 181 ms on one card and 299 on a V100, the VAE 174 and 262, ViT-B/16 on 32 images 19.0 and 24.6, on one image 2.4 and 8.5. One training step: the diffusion transformer of 7.4 M parameters 65.8 ms on one card, 40.8 on two, 60.8 on the V100; of 32.6 M 184, 109 and 178; a vision transformer 25.7, 17.8 and 26.0, a language model 27.7, 18.5 and 26.1, ResNet-18 20 and 18.9. One SDXL picture from the prompt to the host: 5.23 s on the card, 9.08 on the V100.">
</picture>

*A step, its result waited for. The SDXL model is Kohaku-XL Zeta at 1024 x 1024; the trainings run forward, backward,
the clipping and AdamW under `torch.autocast`. Ours are medians of 40 or 100 steps, each waited for, and of three such
runs in training; the V100's of 10 and 20. A dash: not measured yet.*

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
| On no device | matrix decompositions, most special polynomials, many operators on complex numbers; of torchvision, `roi_pool`, `ps_roi_align`, `ps_roi_pool` and `deform_conv2d` |
| Not held | sparse, quantized and nested tensors, the float8 dtypes |
| Slow in float32 | products take 60 to 85 times as long as in bfloat16: use `torch.autocast` |
| Slow so far | attention in float32 or with heads 1,024 wide, `grid_sample`, a loss of images with the classes at dim 1, the first call with a new shape, max pooling in float32 |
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
