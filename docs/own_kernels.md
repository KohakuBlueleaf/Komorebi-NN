---
title: Kernels of your own
summary: One formula as an operation on tensors with its gradient, what it may contain, what it costs, and when to write a class of Komorebi instead.
---

# Kernels of your own

`komorebi_nn.kernel` makes an operation out of something you wrote for the card. There are two ways. A **formula** says
what one element of the result is, and is all that most operations need. A **class** of Komorebi says what each core
does, for a computation that is not element by element.

## A formula

```python
import komorebi as km
import komorebi_nn


@km.tile_function
def gated(h, g):
    return km.silu(h) * g


gate = komorebi_nn.kernel(gated)
y = gate(h, g)  # h and g are tensors on "tt"
```

Read `gated` as if `h` and `g` were numbers: it is computed for every element. The functions come from `komorebi`
instead of `torch`, and `komorebi_nn.kernel` turns it into an operation. There is nothing to compile and nothing to
size; the first call runs at once. [own_kernel.py](../examples/own_kernel.py) trains a layer with one.

**Tensors.** A call takes tensors as torch's own operators do:

- any shape, and any view: slices, transposed, flipped, expanded, what a convolution gave;
- broadcast as torch broadcasts: a row, a column, one value, missing dimensions in front;
- of different types. The result has the type torch would give it, `float32` for a `float32` and a `bfloat16`; or say it,
  `kernel(gated, dtype=torch.bfloat16)`. In between everything is computed in fp32 and rounded once, at the end;
- on the card. A tensor on the CPU is refused with its name, and is not copied for you.

**Numbers.** Any argument may be a number: `gate(h, 0.5)`. A new number costs nothing. Arguments can also be given by
name, and have defaults, as in any Python function.

**Several results.** A function that returns two values gives two tensors:

```python
@km.tile_function
def split(x, at):
    return km.maximum(x - at, 0.0), km.minimum(x - at, 0.0)


above, below = komorebi_nn.kernel(split)(x, 0.25)
```

### What it may contain

| | |
|---|---|
| arithmetic | `+` `-` `*` `/`, `-x`, `abs(x)`, Python numbers; a power as `x * x` or `km.square(x)` |
| functions | `km.exp`, `exp2`, `log`, `sqrt`, `rsqrt`, `reciprocal`, `sigmoid`, `silu`, `tanh`, `erf`, `relu`, `square`, `floor` |
| two values | `km.maximum(a, b)`, `km.minimum(a, b)` |
| a choice | `km.where(a > b, x, y)`, with `>` `<` `>=` `<=` `==` `!=` between values or a value and a number |
| the partner in the row | `komorebi_nn.turn_halves(x)`, `komorebi_nn.turn_pairs(x)` |
| the whole row | `km.row_sum(x)`, `km.row_mean(x)`, `km.row_max(x)`, `km.row_min(x)` |

GELU, for one, is `0.5 * x * (1 + km.erf(x * 0.70710678))`. An `if` on a value is written with `km.where`; an `if` on
something Python knows is an ordinary `if`. One formula may call another. The function runs once for each way of
mixing tensors and numbers, to be read, and not again: a `print` in it prints once.

A formula sees one element, and may look at one other: **its partner in the row**. `turn_halves(x)` is (-b, a) of the
halves (a, b) of the last dimension, `torch.cat((-b, a), -1)`; `turn_pairs(x)` is (-b, a) of each two columns (a, b) side
by side. They are the two ways a rotary embedding is written, transformers' models the first and diffusers' the second,
and `x * cos + komorebi_nn.turn_halves(x) * sin` is then one command. The last dimension is that of the result, and
even. The gradient of either is minus the same turn of the incoming one, so for `x` above it is
`d * cos - komorebi_nn.turn_halves(d * sin)`. Both also take a whole tensor, outside a formula, and have their gradient
there. Halves are turned within one command where they are whole tiles, the last dimension a multiple of 64 and at
most 512; else they are exchanged by copies first, which is right but costs about what torch's operators do, and each
tensor that is turned then counts twice among the 8.

**A value of the whole row** is the sum, the mean, the largest or the smallest of anything a formula computes, over the
last dimension of the result. Every element of the row reads the same one, and it may stand in what the next is made of:

```python
@km.tile_function
def layer_norm(x):
    d = x - km.row_mean(x)
    return d * km.rsqrt(km.row_mean(d * d) + 1e-5)


@km.tile_function
def softmax(x):
    e = km.exp(x - km.row_max(x))
    return e / km.row_sum(e)
```

A row counts all the result's columns: an operand that is broadcast along it counts as often as it is read. What lies
behind the end of a last tile does not count. The results keep the formula's one shape, so a sum alone is better
`x.sum(-1)`. In a gradient each such value gives one of its own: that of `x - km.row_mean(x)` is `d - km.row_mean(d)`.

A whole example, `silu(h - mean) * g` with its [gradient](#its-gradient), and what the cores do with it:

```python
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
```

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/own-tall-dark.svg">
  <source media="(max-width: 600px)" srcset="images/own-tall-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/own-dark.svg">
  <img src="images/own-light.svg" width="100%" alt="Left, a formula of two lines: d = h - km.row_mean(h), and return km.silu(d) * g. Ribbons tie its pieces to what they become. km.row_mean(h) becomes the first command, a reduction that makes one mean of each row. The subtraction, silu and the product with g become three steps of the second command, a map: each core reads h, the mean and g, its vector unit does the three steps one after another, and the core writes the result.">
</picture>

The mean needs the whole row, so it is a command before the other; the rest is one. For 2,048 x 5,120 elements in bf16
it takes 295 µs, torch's operators 298.

A sum over another dimension, a product of matrices or any other neighbour's value is not in a formula: use torch's
operators beside it, or a class. Such a line is refused by name at the first call. One formula has at most 8 tensors, 4
results and about 90 operations; a longer one is two formulas.

### Its gradient

Write it as any gradient of your own in torch: a kernel for the forward, one for the backward, and a
`torch.autograd.Function` around them.

```python
@km.tile_function
def gated_slope(d, h, g):  # d: the gradient of y
    s = km.sigmoid(h)
    return d * g * s * (1 + h * (1 - s)), d * km.silu(h)  # of h, of g


forward, backward = komorebi_nn.kernel(gated), komorebi_nn.kernel(gated_slope)


class Gated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, g):
        ctx.save_for_backward(h, g)
        return forward(h, g)

    @staticmethod
    def backward(ctx, d):
        return backward(d, *ctx.saved_tensors)


Gated.apply(h, g).sum().backward()
```

`torch.compile` takes it into its graph, and `torch.utils.checkpoint` works with it. What is kept, which gradients are
computed (`ctx.needs_input_grad`) and the sum over what was broadcast are yours to say, as in any `Function`.

`grad=` is the shorter way and does those three for you. It takes **the gradient of each result first, then the inputs**
as they were given, and returns a gradient for each input, in their order. For an input that is always a number it may
leave the gradient out:

```python
gate = komorebi_nn.kernel(gated, grad=gated_slope)
gate(h, g).sum().backward()
```

With neither, a call that needs a gradient is an error.

What the backward does not need (`g` is a constant) is then not computed, and of the inputs only those are kept that the
gradients read: for `x + y * g` with a constant `g`, neither `x` nor `y`. A gradient that is the incoming one, as that of
`x` there, is that tensor and no copy. Where an input was broadcast, its gradient is summed to its shape. A gradient that
is more than a formula is an ordinary Python function with the same arguments, `grad=lambda d, h, g: (...)`, over torch's
operators and other kernels; it may return `None` for an input. For a gradient of the gradient, `grad=` is itself a
kernel with a `grad=`.

To check a gradient, compare it with torch's on the CPU, in `float64`:

```python
a, b = (t.detach().cpu().double().requires_grad_() for t in (h, g))
(torch.nn.functional.silu(a) * b).sum().backward()  # a.grad beside h.grad
```

### What it costs

`silu(h) * g` in bf16 on one card, in microseconds a call, calls after another with their results kept and the wait for
the last:

| | formula | `F.silu(h) * g` | the class below |
|---|---|---|---|
| 64 x 512 | 13 | 10 | 11 |
| 512 x 1280 | 14 | 13 | 17 |
| 2048 x 5120 | 142 | 154 | 197 |
| 64 x 512, with the backward | 150 | 99 | 156 |
| 2048 x 5120, with the backward | 686 | 652 | 655 |

The small ones are the host's time to give the command; the card is done sooner. The class follows itself here; between
other calls it costs [12 to 17 µs more](own_classes.md).

A formula is one of the device's own [maps](internals/kernels.md#a-map): it runs in the queue with every other
operation, several cards share it as they share those, and `KOMOREBI_NN_DEVICE=host` runs it without a card. A formula
reads and writes the card's memory once. Torch's operators, one by one, do so each; in a row the device [gives them
together](running.md#calls-given-together), and then there is little between the two. A formula does it always, and its
values between are never rounded to bf16.

Where a call's tensors and results are bf16, `silu`, `tanh`, `sigmoid` and `exp` are right to 2^-11 or better, not to
fp32, wherever only products, quotients, signs and magnitudes follow them: `h * km.tanh(g * 0.25)` is within 0.51 of a bf16's
last place, where a rounded float64 has 0.50. Where anything else follows, as in `1.0 + km.exp(x)`, they are the full
ones. `fidelity="HiFi4"`, in `numerics()` around the call or in `km.tile_function()`, makes all of them the full ones, which
is slower (the gate `4 tanh(g / 4) sigmoid(g) 25 tanh(h / 25)` takes 2.5 times as long). A formula's products are
fp32 ones of the vector unit at every fidelity.

### In a compiled model

`torch.compile` takes a formula and its gradient as operators of the graph, with no break, and
[joins them](internals/graphs.md#maps-joined) with the elementwise operators around them. A layer of two products with
`gate(h * 0.5, g) + 0.125` between them, bf16 on one card, in microseconds; the four are one command when compiled:

| | forward, 64 rows | with the backward | forward, 1024 rows | with the backward |
|---|---|---|---|---|
| the formula | 142 | 639 | 142 | 513 |
| the formula, model compiled | 112 | 554 | 122 | 438 |
| `F.silu(h * 0.5) * g`, model compiled | 107 | 514 | 118 | 428 |

Where a formula alone reads a linear layer's result, or the two halves of one (`gate(*up(x).chunk(2, -1))`), in bf16 and of
short functions, products and sums, the layer's product [ends with it](internals/kernels.md#a-product-that-ends-its-result):
one command, and nothing is written between. There is nothing to write for it. In training the product is kept for the
backward, and it stays two.

A fraction given to a formula is a constant of the graph: each new value compiles another, and torch gives up after eight.
One that changes from step to step is given as a tensor on the card, `gate(h, torch.tensor(k, device="tt"))`, for one graph.
A gradient that is a function in Python is traced as what it calls: torch's operators, sums among them, and other kernels.
One that torch cannot trace, because it changes something outside itself, breaks the graph and stays right. A gradient of
the gradient works in a model that is not compiled.

## A class

A class of Komorebi says which tiles a core reads, what it keeps in its memory and what it sends to others. Write one
for what a formula cannot say, or to try an order of work of your own.
[own_kernel_class.py](../examples/own_kernel_class.py) has the gate above as a class, twice as long.
[own_kernel_cut.py](../examples/own_kernel_cut.py) writes one gated product as a formula, as a thread and as two
handlers. [own_kernel_thread.py](../examples/own_kernel_thread.py) says a gated product and a residual by one tile of
the result. [From a formula to a class](own_classes.md) shows how to write one that is fast, with a recurrence and a
gated product, and what each refusal means; [Komorebi's documentation](https://github.com/KohakuBlueleaf/Komorebi)
explains the language.

```python
matmul = komorebi_nn.kernel(
    MatMul,
    y=lambda x, w: (*x.shape[:-1], w.shape[-1]),
    K=lambda x, w: -(-x.shape[-1] // 32),
)
```

A sum along a row reads the row's tiles together: a stream of `row=` tiles, and a tile function whose parameter is the
whole row. `.col()` hands the sum, one value a row, back to every tile of it:

```python
class RowNorm(km.Program):
    WIDE = km.constant()  # tiles of a row

    @km.tile_function
    def norm(row, columns, eps=1e-6):
        mean = km.reduce_sum(row * row, exact=True) * (1 / columns)
        return row * km.rsqrt(mean + eps).col()

    @km.handler
    def rows(self, x: km.Tensor, y: km.Tensor, count: int):
        for r in range(
            self.rank * count // self.size, (self.rank + 1) * count // self.size
        ):
            out = km.Stream(
                y.tiles[r : r + 1, 0 : self.WIDE], write=True, block=self.WIDE
            )
            for row in km.Stream(
                x.tiles[r : r + 1, 0 : self.WIDE], block=self.WIDE, row=self.WIDE
            ):
                out.push(self.norm(row, 32 * self.WIDE))


norm = komorebi_nn.kernel(
    RowNorm,
    y=lambda x: x.shape,
    WIDE=lambda x: x.shape[1] // 32,
    count=lambda x: x.shape[0] // 32,
)
```

A number the build knows, as `32 * self.WIDE` here, is an argument like a tile: it is written into the function's code.
A core holds eight such rows of the input at once, so a row has at most 32 tiles or so. Of a wider row, or where there
are fewer rows than cores, let several cores take a part each and add their sums up:
`self.total.write(squares(row))`, then `km.all_reduce(self.total, group=cores)`.

- `kernel` is told which tensors are results, each by a function that gives its shape, and the class's constants. `grad=`
  is a Python function, with the arguments a formula's has.
- Its tensors are `bfloat16` or `float32` of two dimensions or more, and what a thread multiplies is `bfloat16`. A class
  with a thread takes any size. A handler does where it goes element by element, as the gate does; one that picks its
  tiles itself takes last two dimensions that are multiples of 32
  ([sizes](own_classes.md#sizes-that-are-not-whole-tiles)).
- **Several results**: name each, `kernel(Both, y=..., z=...)`, and a call gives a tuple in that order; `grad=` then takes
  the gradient of each first, as a formula's does. [own_kernel_results.py](../examples/own_kernel_results.py) has a class
  of two results in a model.
- In a compiled model a class's call is no operator of the graph: it runs between two graphs, as it does without
  `torch.compile`, with its gradient.
- It is built at its first call, about 4 s; [`build`](running.md#building-before-a-card-is-taken) takes that ahead. A class
  with a thread is built for each set of shapes, one with a handler for the types alone (and for a tensor's width, where
  it reads rows of tiles).
- Some 45 of them are held at once, in 4 MiB of each of a card's DRAM banks; of threads over large tensors fewer, since
  their tables lie in the cores' memory. The next one takes the place of the one not used for longest; when that is
  called again it is put back in 0.2 s, on two cards 0.5 s, and nothing is compiled.
- On several cards each card computes the whole of every result from whole inputs. Inputs that are split over the cards,
  or summed on each in part, are brought together first, and the results are whole on every card. So a class is right
  there and refuses nothing more, but two cards take as long as one, and an exchange longer where an input was split.
- Without a card it gives no numbers: `KOMOREBI_NN_DEVICE=host` runs the device's own operators and formulas, and a
  class is refused there. What can be had before a card is taken: `kmr prebuild` compiles it, and a class that could not
  run is refused with its line; and a tile function of it that works element by element gives its numbers as a formula,
  `komorebi_nn.kernel(Gate.gated)`.
