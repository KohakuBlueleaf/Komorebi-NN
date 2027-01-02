---
title: Weights in 8 or 4 bits
summary: Storing the weights of matrix products as block floats, bfp8 or bfp4, what it saves, what it costs in accuracy, and what still reads such a weight in full.
---

# Weights in 8 or 4 bits

A weight is held in bfloat16, 16 bits an element, unless you ask for less:

```python
import komorebi_nn as knn

names = knn.block_float_linears(model)              # the nn.Linears' weights, as bfp8
knn.block_float_linears(model, skip=("head",))      # but for some
knn.block_float_(layer.weight, "bfp4")              # one tensor
knn.storage_format(layer.weight)                    # "bfp4"
```

Before the model is on a card `block_float_linears` only marks the linears, and `.to("tt")` then stores each weight so as it
goes up, one after the other. So a model that fits only in block floats can be loaded:

```python
knn.block_float_linears(model)   # on the CPU: marked
model.to("tt")                   # bfp8 from the start
```

**When to use it.** When the weights do not fit, or take the room that something else needs. bfp8 halves the
weights' memory and doubles a matrix product's error. It is not chosen for speed: some products are faster by it, some
are slower. bfp4 is mostly faster, for the matrix unit takes [one phase](running.md#products-in-one-phase) for it and not
two, but its error is another order. bfloat16 stays the default.

| | bytes of a tile of 32 x 32 | of bf16's | bits of an element | error of a product |
|---|---:|---:|---|---:|
| bf16 | 2,048 | 100 % | a sign, 8 of exponent, 8 significant | 0.0044 |
| bfp8 | 1,088 | 53 % | a sign and 7; 16 neighbours in a row share an exponent | 0.0087 |
| bfp4 | 576 | 28 % | a sign and 3, the same way | 0.12 |

The error is the norm of what differs from float64 over the norm of the result, at HiFi2, for normally distributed
values; it does not depend on the size. The weights of a language model of 0.6 B parameters give the same: 0.0041,
0.0086 and 0.12. A few large values among small ones make it worse, for they set the exponent of their neighbours: with
one column in 64 ten times as large bfp8 gives 0.012 and bfp4 0.16. At bfp4, look at your model's own output first.

**The conversion** rounds to nearest, ties to even, as every core's own CPU does it: 4.76 G elements in 168 weights
take 1.4 s on one card. The tensor's `dtype` stays what it was. Reading the weight back gives exactly what is stored.

**What reads it as it is**: `F.linear`, `@`, `mm`, `bmm`, `addmm` and the gradient towards their input, with the block
float as the *second* factor (`nn.Linear`'s weight is one), transposed or not, with a bias, an activation or a sum
behind it, on one card and on several.

**What takes a copy in full**, made for the call: everything else. A sum, a print, an embedding, a convolution, a slice
that does not begin at a multiple of 32, the first factor of a product. The numbers are right, but nothing is
saved there, so convert the weights of linears and leave the others.

**A weight that an embedding shares** (`lm_head` of many language models) is left alone by `block_float_linears`, and its
name is not returned: the embedding would take that copy at every call, 57 ms for a table of 151,936 x 1,024. If you
want it all the same, for the memory: `knn.block_float_(model.lm_head.weight)`.

**What stores it in full again**: any write into it, an optimizer's step too. Convert a model that you run, not one
that you train.

**On several cards** a weight may be whole on each or split. Along its last dimension, whose neighbours share exponents, it
is split only where each card's part is a multiple of 32 columns: `knn.place` says so. `knn.shard` returns a copy in full.

## Measured

A diffusion transformer of 42 blocks on one P150A, two images of 4,396 tokens, 4.76 G elements of weights, both forms
in turns in one run. Under this load the card lowers its clock by its power, so the clock is told.

| | bf16 | bfp8 |
|---|---:|---:|
| a step | 1,101 ms at 933 MHz | 1,028 ms at 940 MHz |
| 3,072 to 16,384 | 4.20 ms | 3.63 ms |
| 3,072 to 9,216 | 2.39 ms | 2.02 ms |
| 8,192 to 3,072 | 1.85 ms | 1.76 ms |
| 3,072 to 3,072 | 0.78 ms | 0.73 ms |

The products are timed alone, at 1,350 MHz.

A later version's step, compiled, with bfp8 weights: 839 ms at 1,045 MHz; with bfp4: 662 ms at 1,196 MHz, and 756 ms at
1,124 MHz when they were still multiplied in two phases. Of 23 products with bfp4 weights, timed alone, one phase made
19 faster or left them as they were, by up to 27 %, and four slower, by 5 to 8 %; on average they take 8 % less. What bfp4
costs that model's output is [told here](running.md#products-in-one-phase).

`python tests/queue/block_floats_in_torch.py --cards 2` compares all of this with its definition on the cards.
