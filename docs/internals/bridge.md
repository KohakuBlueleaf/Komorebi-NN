---
title: The bridge
summary: The interface between the torch side and the cards - its files, how a call runs, where results live on several cards, and which call every operator uses.
---

# The bridge

`src/komorebi_nn/native/bridge/` is plain C++ with no torch and no Komorebi types.

| File | What |
|---|---|
| `tensor.hpp` | `Tensor`, `View`, `Input`, `Placement`, `Storage`, `Error` |
| `expr.hpp` | `Expr`, the operation of a map, and `Program`, its steps on registers |
| `bridge.hpp` | `Bridge`, what the torch side calls |
| `device.hpp` | `Device`, what an implementation provides |
| `host/` | the reference implementation: host memory, plain loops |
| `card/` | the Tenstorrent implementation |

## How a call runs

`Bridge` is written once, for every implementation. For a call it

1. checks the arguments, and raises for an input whose own call failed;
2. chooses the placement of the inputs and the result (below), and exchanges the inputs
   that live elsewhere;
3. asks the device (`Device::takes`) for each input that is a view whether the call can read
   it as it lies, and makes contiguous (`Device::move`) only the others;
4. makes the outputs (`Device::empty`) and gives the device operands: a base tensor and one
   view of it a card.

Rows that are swapped with a batch (`x.transpose(0, 1)`, as torch's own encoder does between its attention
and the rest) are taken in the order they have in memory: a linear and a map go over them so, and their result
lies the same way, with nothing copied. Where two operands lie in different orders, or a product has a matrix a
batch, `Bridge::ordered` copies one into the other's order and keeps the copy beside its base. Read row by row
instead, a linear of 8192 rows from 512 to 2048 took 1,500 us and not 140.

So a `Device` checks nothing and knows no broadcasting of ranks, no dtype promotion and no
placement rule: it does the same work on each card, on that card's part. `x[:, 1:3] += y`, heads
split from a projection and a transposed operand are one pass over the data. A map writes
its outputs in place through a view too. The reference implementation takes every view,
so the way without copies is the one the tests run.

A map's expression is steps on at most 8 registers, with constants outside the
steps: `x + 2 * y` and `x + 3 * y` have the same steps. A device can interpret the steps, or
keep something prepared by them.

### Memory order

A result keeps the memory order of its operands. A call that does so returns an `Input`: a new dense tensor and the
view of it that has the asked shape.

- **A result lies as the largest input lies, unless the call itself makes it in another order.** It holds for `map`,
  `cast`, `normalize` and its gradient, and `concat` (`Bridge::fresh_as`):
  - in its order: what is written in place, else the first full operand (none of its dims broadcast) that is not
    row-major, else row-major; for a `concat` its largest part;
  - in rows or in tiles as it does, also where it is a part of a tensor in rows. Of several operands in row-major order
    the first in tiles counts, then the first (`laying`);
  - in its shape (`stored_as`): dims that go on in one dim of its storage are one dim of the result's too. So heads and
    their width stay one line of a projection, the pixels of an image one column of rows, a weight by patches one matrix.
    Over cards the split dim must be a dim of that shape, else the result is stored as it is seen.
- Why it is right for what comes next: a call that leaves the order alone is mostly read together with, or in place of,
  its input. Its tiles are then the same tiles, and the way back to the projection, or on to the next call, moves whole
  pages or nothing. Laid as they are seen, heads of 16 x 128 are matrices that fill half a tile, and each side moves them.
- The call makes another order where a value belongs to a part of a line, as one a head does: a `mean` over a head's
  width, and `x * scale` after it. They run heads first (`heads_first`: [B, H, T, D] for [B, T, H, D]), where the heads
  are whole tiles, and the result lies so, which is how attention reads it.
- Parts of a `concat` that follow one another in one storage are one part (`goes_on`): the pieces of a `chunk` or an
  `unbind`, the norms that `_foreach_norm` makes side by side, 72 a command. All of a tensor is that tensor, shared until
  one of the two is written, as a `clone` is. `clip_grad_norm_` stacks a number a weight: 80 of them are two moves.
- With no operand as large as the result, it lies in the order of the largest there is (`largest_order`): the gradient of
  a mean over a head's width, one value a head, is spread heads first, as the head it is added to. An image's channels
  say no order of their own: `over_pixels` below.
- A `reduce` gives its result in its input's order too, where the dims that stay have one: turned rows stay turned, a mean
  over a batch of images is an image. A mean over their channels is in order as it is.
- Which card holds a result (`place_beside`), and the shape a storage gets when a view of it does not fit
  (`laid_as`), are not of this rule: they ask where a value is, not in what order.
- `conv`, `conv_input_grad` and `max_pool` make their images channels last: the matrix [N, H W, C], a row a pixel,
  seen as [N, C, H, W]. Its tiles are full whatever the width, and flattening the pixels for attention is a view.
  Images of whole tiles of pixels go on from one into the next, so the frames of a video are read as one image where
  they lie (`in_pixel_rows`).
  `map` and `concat` give an image in this form where the operand they follow has it. So does a `map` of [N, C] over
  all pixels, the gradient of a mean, where no operand is as large as the result (`over_pixels`): the branches' gradients
  are added to it in place, and would each be turned into its order. A tensor torch marks `channels_last` is stored so
  from its upload. Over cards an image is split by N or by C.
- A device always takes images channels last; `Device::takes` is asked about any other, and what it does not take is
  moved to channels last.
- `attention`'s output lies as q does, and its gradients as q, k and v do, where `Device::takes` allows that order
  of an output. Heads split from a projection are then joined again by a view. The face asks `attends` and
  `attends_backward` about each call, and makes what the device does not take of `matmul` and `softmax`
  (`face/attention.cpp`).
- The face asks `Device::runs` about `conv_input_grad`, and makes it of `conv` where there is no kernel
  (`face/convolution.cpp`): at a stride by the weight's phases, a `conv` with `Phases` and a `weigh` that shuffles its
  images into one; else the gradient, spread by the stride, under the weight with its channels exchanged and its
  taps turned round.
- `conv_weight_grad`'s result lies [.., O, C], a matrix for each of the kernel's taps, and is seen as the weight is.
- The weight itself comes to lie so, and its optimizer's state with it. A map that writes all of a weight in place, and
  reads a tensor that lies by taps, puts the result by taps (`Map::whole`): the first step of `AdamW`, `SGD`, the update
  of an average. No call is made for it, but that first map gathers rows and is slow: 80 ms and not 30 for the step of
  four weights of 1,280 x 1,280 x 3 x 3. All later ones read and write whole tiles, and so does the copy that a
  convolution keeps of its weight.
  - A weight uploaded, or a state loaded, lies in rows until its next step. A model that is not trained stays so.
  - `weight.view(out, -1)` cannot be taken of it. The weight is laid in rows for it, and stays there for good
    (`TtStorage::plain`), as its state then does: a script that asks for such a view at each step would have it go to
    and fro.
  - Weights of 1 x 1, and those with one channel a group, lie in rows as before; so does one that you placed.
- A convolution over patches (the kernel as large as the stride, no padding, no dilation, one group; 1 to 3 dims) is a
  product: a move makes each patch a row [.., C] of the image's pixels, and a linear layer's product takes the rows,
  the bias in it (`Patches` in `face/convolution.cpp`). Both gradients are products of the same rows.
  - The weight then lies [O, .. C], one matrix in tiles, from its first forward on (`patches()`), and its gradient, its
    optimizer's state and an average of it lie so too. A map over such tensors alone runs over their matrices. A weight
    that lies in rows for good, for a view was taken of it, is multiplied as [O, C ..], and so are the patches.
  - An image that lies by planes is laid channels last first: from planes a patch is gathered number by number.
  - The convolution stays for patches of fewer than 16 pixels of 32 channels or more, whose tiles it takes whole,
    and for patches whose runs of neighbours are odd and short (2 x 2 of 3 channels): there it is the faster one, or
    as fast. The gradients are products there too.
  - ViT-B/16 on 32 images takes 19.4 ms and not 24.5.
- Everything else returns row-major order.

## Several cards

A tensor is on every card (`same`), on one (`one`), or split over them along a dim
(`split`): card c holds `ceil(n / cards)` elements from `c * ceil(n / cards)`, the last cards
fewer or none. Any size can be split.

### Where a tensor lies

Four rules, the first that applies:

1. **What you placed stays there.** `shard`, `replicate`, `colwise`, `rowwise` and `place` mark a
   tensor, and an in-place write leaves it where it is. A call that needs it elsewhere takes
   another way if there is one, and works on a copy if there is none. A weight you `shard` stays split.
2. **A weight is whole on every card**, unless you placed it, and so is what is made of weights
   alone: its bf16 copy under autocast, the optimizer's state. Where the weights have no room
   whole, some are *spread* (below).
3. **Everything else follows its data.** A new tensor of at least 4 MiB (`KOMOREBI_NN_SPLIT_FROM`)
   is split along its first dim that has an element for each card, a smaller one is `same`. From
   there a call runs where its operands are split, and its result is split the same way. So a
   batch that was split once stays split to the loss and back. What is made of data that every card
   has whole stays whole, up to 16 MiB: a split late in a step would have the gradients of all
   weights cross for the sake of one call.
4. **A new constant has no place yet.** `zeros` and `full` note their number; the first write into
   a part of them, or the first read, decides where they lie. Until then they take no memory on
   several cards, so a card that has no room for them says so there and not at `zeros`.

**A spread weight** (`Storage::Role::spread`) is one that `fitting.py` split for want of room. Unlike
one the user placed it may leave its split: `choose()` weighs gathering it against moving the other operands, by time
alone. Three things follow from why it is split:

- What is gathered of it is not kept beside it: kept copies would fill the room that was missing, be dropped before
  the next step comes round to them, and leave the free memory in pieces.
- What a lookup reads of a spread table is laid as if the table were whole. Else the whole model would run split along
  its features, and every product and norm would sum terms: a language model took 137 ms so and takes 69.
- Its storage says where it goes (`TtStorage::along`) before it holds anything, so it is uploaded split, never whole.

`fitting.py` chooses them in groups by the bytes a group saves over what crosses for a token: linears in pairs, up by
their outputs and down by their inputs; an embedding by its features; a linear by itself by its inputs, for then either
the terms are summed or the weight is gathered, and nothing behind it is left split along its features. What lies on tt
already is laid anew by way of the host, since moving one weight after the other leaves no large run of free memory.

What crosses is noted while `profile()` asks (`crossings.hpp`): each exchange has a number, which its commands carry
too, so that their times are found. `face/whose.cpp` tells the module: the one whose forward runs, or in a backward the
one that ran when the node was made, by the node's sequence number.

Below 4 MiB the second card saves less than the commands and the exchanges it needs: half of a call
over 4 MiB is some 20 us, and each command that waits for another begins 15 us after it. So a call on
whole data is shared only where that saves more than 50 us.

A norm over the batch is the exception to following: on split images it takes two passes instead of
one, and between them its statistics cross, 100 us and more. So a small image is gathered at its first
batch norm and stays whole from there on, and only a large one is worked on in halves.

A split decides how a tensor lies, too. `[256, 32, 512]` split along dim 1 leaves a card 256
matrices of 16 rows, each in tiles of 32: as many pages as the whole tensor has, and no call would be
quicker for the split. So a product with one weight and a map put the split dim outermost and give a
view of `[32, 256, 512]`; what must lie in its own order lies in rows, without tiles.

A call leaves the split of its operands only where that is quicker even with the way back: `choose()`
compares the ways of the table below by

- the busiest card's work: the bytes the call reads and writes over `Rates::memory`, or its
  multiplications over `Rates::multiplies`, whichever takes longer;
- each exchange: its start, which includes waiting for the calls before it, and the bytes a card
  sends over the link's rate. Reading a part of a `same` tensor is no exchange;
- the same once more for a result that then lies elsewhere than the operands did. Ways that take
  equally long: the outermost dim.

These are two numbers for all operators, and no table of constants. Against calls timed alone on one
card they are within a factor of two for maps, sums and norms of 100 us and more: `relu` of 256 x 64 x 32
x 32 took 224 us (estimate 224), `gelu` 551 (447), a sum 120 (112), batch norm 221 (336), a linear of
8192 rows from 512 to 2048 141 (172). Shorter calls take up to three times the estimate, because starting
a call is not in it.

A view that folds two dims into one, `[N, L, C]` seen as `[N L, C]`, is worked on with the two dims
apart, so that a tensor split along `L` is not fetched for it (`Seam` in `placing.hpp`).

A tensor gathered for a call is kept beside the split one and serves later calls, until the
tensor is written, or a card has no room: then the copies go first, the one used longest ago
before the others.

A table that is looked up by an index gets a copy in rows, which the lookup reads faster (`Bridge::table`):

- A table of 256 rows or more; a slice of it with that many reads the same copy. A smaller one takes as long from tiles.
- Of a module's parameter or a tensor placed by `shard` the second lookup makes it. A write drops it, and from then on it
  takes 32 lookups without a write, so that a weight in training has none: one that is looked up twice in a step, or in
  several steps before the optimizer's, gets one copy, in the first step.
- Any other tensor may be gone before a copy has paid for itself, so its lookups pay first. A row out of tiles takes about
  four times what laying one in rows takes: once the lookups since the last write have read a quarter as many rows as the
  table has, and some for the copy's own command, they have cost what a copy costs, and the next one makes it. So the
  lookups of a tensor take at most about twice what they would if their number were known. 4,096 rows of 32,000 x 1,024
  make it at the third lookup: 250 us each before, 550 once, then 50; 616 rows at the 15th.
- It is dropped before all other copies, and made only where there is room without dropping one; where there is none the
  lookup reads the tiles.
- Kept calls and a graph's lists hold which way they were made (`Storage::by_rows`) and are given again only to a weight
  that is read the same way. A list counts as one lookup of each table.

The conversion takes 0.36 ms for 32,000 x 1,024 and 1.6 ms for 32,000 x 4,096, once. The tied head reads the tiles, which
is why the weight itself stays in them: a product of 512 rows out of rows took 748 us and not 294.

| Call | Ways, besides everything `same` |
|---|---|
| map | everything split along one dim |
| map in place | where the weight, the placed tensor or else the first one it writes is |
| reduce | split along a kept dim; along a reduced dim (sum, mean, max, min: a term a card) |
| softmax, scan, sort | split along another dim |
| normalize and its gradients | split along a dim not normalised; along a normalised one (a batch norm's batch) each card's own statistics, which cross once each way |
| matmul | a batch dim, a's rows, or b's columns split; the inner dim split (a term a card) |
| conv | the batch; the output channels (w split along O, x `same`); whole groups |
| conv_input_grad | the batch; the input channels (w split along C); whole groups |
| conv_weight_grad | the batch (a term a card); the output or the input channels; whole groups |
| attention and its gradients | batch or heads |
| max_pool, weigh | batch or channels |
| concat, gather, scatter | split along another dim; gather also with the index split along `dim` |
| move, write, a view as an operand | where the base is, when the view keeps each card's elements on it |

A term is held in fp32 whatever the result's dtype, and the combined sum is rounded
once, so two cards give a bf16 result as good as one card's.

### Gradients are summed together

A product, a reduction and the gradients of a weight or a bias may leave their result *open*: placed
`partial`, each card with its own term (`placement()` says `Partial(sum)`). The first read of any
open tensor sums the terms of all of them, in the same few commands for one tensor or a hundred:
each card has its share of the pages from every card, adds the shares up in fp32, rounds once
and gives its share back to every card. Below 8 MiB between two cards the terms go across whole
instead, and each card adds them all up: one crossing, not two. A large tensor is summed where it lies;
the small ones are copied side by side first. All tensors of one sum cross together. So a training step's backward exchanges nothing, and the
optimizer, a norm or a clip sums once.

- Adding two open tensors and scaling one by a number work on the terms and stay open: gradients
  accumulate without an exchange. So does a cast from bf16 to fp32, which autocast makes of every
  weight's gradient: the terms are fp32 already and serve as they are. All of them take a tensor
  whole, transposed or in another shape. Everything else is a read, also writing a part in place
  and a cast to bf16.
- A result that dies or is overwritten before it is read is never summed.
- The terms are held in fp32, at most 256 MiB of them on a card; then they are summed.

Below the face (`closed()`, `on_terms()`, `widened()` in `face/tensor.cpp`) only `Bridge::closed`,
`has_terms`, `on_terms` and `widened` take an open tensor.

In a training step of `examples/diffusion.py` with 128 images this is what crosses:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/cards-crossing-dark.svg">
  <img src="../images/cards-crossing-light.svg" width="100%" alt="The operators of a step that exchange between the cards: one exchange sums the gradients of all weights and is most of the bytes, the others gather small tensors.">
</picture>

### Between two cards

The link cores serve one line after another, and a line takes them 4 to 8 us whatever it carries.
So one core names all the pages of a tensor in one put line, from DRAM to DRAM; a box of many
short runs is packed first. It is a put and not a get: a link core that sends a long line does
not pass its own card's request on before the end, so two cards that ask each other take turns.
On several cards the last core does only this. Nothing else runs on the cards meanwhile: pages that
cross beside calls that load the DRAM can stop the network on the chip for good. So an exchange waits for
all calls before it, and what several tensors need crosses in one go.

`tests/queue/on_cards.py --cards 0,1 --calls 0 --rates` measures it. The planner's start is
longer, 70 us, since it counts the wait. Two p150a cards over four links, both ways at once, each call waiting
for the one before:

| Bytes each way | A call | GB/s each way |
|---|---:|---:|
| 4 KiB | 25.0 us | 0.16 |
| 4 MiB | 73.7 us | 56.9 |
| 128 MiB | 1,361.7 us | 98.6 |

## Every Core ATen operator

A *view* changes sizes and strides only and makes no call; the call that reads it gets the
view in its `Input`. `into` names a map writing in place.

| Calls | Operators |
|---|---|
| map, one input | `abs` `acos` `acosh` `asin` `asinh` `atan` `atanh` `bitwise_not` `ceil` `cos` `cosh` `elu` `erf` `exp` `expm1` `floor` `gelu` `hardtanh` `isinf` `isnan` `leaky_relu` `log` `log10` `log1p` `log2` `logical_not` `neg` `reciprocal` `relu` `round` `rsqrt` `sigmoid` `sign` `sin` `sinh` `sqrt` `tan` `tanh` `trunc` |
| map, two inputs or a scalar | `add.Scalar` `add.Tensor` `atan2` `atan2.out` `bitwise_and.Scalar` `bitwise_and.Tensor` `bitwise_or.Scalar` `bitwise_or.Tensor` `bitwise_xor.Scalar` `bitwise_xor.Tensor` `div.Scalar` `div.Scalar_mode` `div.Tensor` `div.Tensor_mode` `eq.Scalar` `eq.Tensor` `fmod.Scalar` `fmod.Tensor` `ge.Scalar` `ge.Tensor` `gt.Scalar` `gt.Tensor` `le.Scalar` `le.Tensor` `logical_and` `logical_or` `logical_xor` `lt.Scalar` `lt.Tensor` `maximum` `minimum` `mul.Scalar` `mul.Tensor` `ne.Scalar` `ne.Tensor` `pow.Scalar` `pow.Tensor_Scalar` `pow.Tensor_Tensor` `remainder.Scalar` `remainder.Tensor` `sub.Scalar` `sub.Tensor` |
| map, more inputs | `clamp` `clamp.Tensor` `where.self` |
| map, no input (constants, `index`) | `arange.start_step` `fill.Scalar` `full` `full_like` `scalar_tensor` |
| map (cast), exchange, upload, download | `_to_copy` `_local_scalar_dense` `copy` |
| empty | `empty.memory_format` `empty_strided` `resize_` |
| reduce | `amax` `amin` `any` `any.dim` `any.dims` `argmax` `argmin` `max.dim` (with gather) `mean` `mean.dim` `min.dim` (with gather) `prod` `prod.dim_int` `sum.dim_IntList` `var.correction` `var.dim` |
| norms (a reduction of many tensors) and map | `_foreach_norm.Scalar` `linalg_vector_norm.out` of a whole tensor |
| softmax | `_softmax` `_log_softmax` |
| normalize, normalize_backward | `_native_batch_norm_legit` `_native_batch_norm_legit.no_stats` `native_group_norm` `native_group_norm_backward` `native_layer_norm` `native_layer_norm_backward` |
| map with given statistics | `_native_batch_norm_legit_no_training` |
| matmul; with alpha = beta = 1 and a sum of the result's shape, the sum in the same call | `addmm` `bmm` `mm` |
| two matmuls: of the two operands whose product is the smallest, then by the third; at most 2^27 elements between them at a time | `_trilinear` (`torch.nn.functional.bilinear` and its gradients) |
| weigh in bf16, all dims at once or one after the other; else rows picked and a map for up to four taps, matmul in parts for more | `_adaptive_avg_pool2d` `_adaptive_avg_pool2d_backward` `_adaptive_avg_pool3d` `adaptive_avg_pool1d` `upsample_bilinear2d.vec` |
| weigh without weights in bf16, else a copy or gather a dim | `upsample_nearest2d.vec` |
| matmul with weights made by map | `_fft_r2c` `_fft_c2r` |
| map and reduce | `_cdist_forward` `_pdist_forward` |
| conv, conv_input_grad, conv_weight_grad; at a stride conv by phases and weigh | `convolution` `convolution_backward` |
| conv and weigh in bf16 with whole tiles of channels, else a view | `pixel_shuffle` `pixel_unshuffle` |
| the same; fp32 images of up to 65,536 pixels with whole tiles of channels: conv with a weight of ones | `avg_pool1d` `avg_pool2d` `avg_pool3d` |
| the same with conv_input_grad | `avg_pool2d_backward` |
| reduce for a window as large as the image; weigh without weights in bf16; max_pool for few taps with places or in fp32; else rows picked and a map (`face/pooling.cpp`); scatter add | `max_pool1d` `max_pool2d` `max_pool3d` without places where no gradient needs them, `max_pool2d_with_indices` `max_pool3d_with_indices`; `max_pool2d_with_indices_backward` |
| view | `alias` `as_strided` `diagonal` `expand` `permute` `select.int` `slice.Tensor` `split_with_sizes` `squeeze.dim` `squeeze.dims` `unsqueeze` `view` |
| sizes only, no tensor | `sym_is_contiguous` `sym_numel` `sym_size.int` `sym_storage_offset` `sym_stride.int` |
| move | `clone` `flip` (negative strides) `repeat` (strides of 0) |
| pad | `constant_pad_nd` by whole tiles, of the types that a storage holds as they are |
| write put | any other `constant_pad_nd` (over a fill) `select_scatter` `slice_scatter` |
| write add | `col2im` |
| concat | `cat` |
| gather | `embedding` `gather` `index.Tensor` `index_select` `reflection_pad1d` `reflection_pad2d` `reflection_pad3d` `replication_pad2d` `replication_pad3d` |
| gather and map | `grid_sampler_2d` |
| scatter | `scatter.src` `scatter.value` `scatter_add` `scatter_reduce.two` `index_put` `embedding_dense_backward` |
| gather and reduce | `_embedding_bag` |
| scan | `cumsum` |
| scan, gather and map | `masked_scatter` |
| sort | `sort` `topk` |
| solve, and with more than 64 rows matmul between two halves | `linalg_solve_triangular` `triangular_solve` `_cholesky_solve_helper` |
| nonzero | `nonzero` |
| sort, nms and nonzero | torchvision's `nms` |
| gather and reduce | torchvision's `roi_align` |
| map and scatter | torchvision's `_roi_align_backward` |
| map with a draw, a random number for each element | `rand` `randn` `native_dropout` |
| random and sort | `randperm` |

Without a kernel for scatter (`Device::runs`), a sum of floats along an index, an embedding's gradient among
them, is a matmul with a matrix of zeros and ones, one row for each place of the result.

### A result that is given

A kernel registered for an `out=` form replaces all that torch's own does around it: that sizes the result, looks
whether its dtype can hold what comes and whether it overlaps an input, and checks the arguments. Here every kernel
sizes its results by `fit(out, sizes, type)`. For the checks of the 226 structured operators `face/outs.cpp` asks
torch's own function (`at::meta::cat_outf` and so on) with the call's tensors as they are but without values.

It is asked only for a result that a caller gave, and where the kernel runs (not for a kept call). torch's functional and
in-place forms have checked the call before they come to the same kernel: the result that the first has just made has
no Python object, and the second gives one handle as the input and as the result (`outs::by_caller`).

A result that is an input as well and takes other sizes, where torch lets it, is made into a new tensor first
(`made_anew`): torch resizes the input and then reads past its end.

`tests/face/test_out.py` goes through every registered kernel that is given its results, with the calls that torch's
samples make of it, and holds a structured operator that torch is not asked about for a fault.

## The old bridge's calls

What the torch side of Kohaku-TT calls, and what it becomes.

| Kohaku-TT's bridge | Here |
|---|---|
| `unary` `binary` `binary_scalar` `clamp` `where` `addcmul` `addcdiv` `lerp` `typecast` `bitcast` `complex_mul` `gelu_backward` `tril` `full` `full_like` `shared_full` `empty_like` `arange` `arange_range` `scaled_copy` `adam_step` `rotary` | `map` |
| `group_norm_affine` `nll_loss` `nll_loss_backward` | `map`, with `reduce`, `gather` and `scatter` |
| `sum` `mean` `prod` `amax` `argmax_last` `argmax_own` | `reduce` |
| `softmax` | `softmax` |
| `layer_norm` `rms_norm` `rms_norm_train` `group_norm_moments` `group_norm_stats` `group_norm_rows` `group_norm_rows_sums` `group_norm_rows_supported` `group_norm_twin_supported` `own_norm_kernels` | `normalize` |
| `layer_norm_backward` `rms_norm_backward` `group_norm_rows_backward` | `normalize_backward` |
| `mm` `linear` `is_block` | `matmul` (a transposed operand is a view) |
| `conv2d` `conv2d_nhwc` `nhwc_conv` `own_grouped_conv` `ttnn_grouped_conv` | `conv` |
| `conv2d_input_grad` `conv2d_nhwc_input_grad` `own_grouped_input_grad` | `conv_input_grad` |
| `conv2d_weight_grad` `conv2d_nhwc_weight_grad` `own_grouped_weight_grad` | `conv_weight_grad` |
| `sdpa` `sdpa_train` `sdpa_pitched` `sdpa_lengths` `sdpa_varlen` and what asks first: `sdpa_refusal` `sdpa_flash_supported` `sdpa_pitched_supported` `sdpa_train_ragged` `flash_attention_enabled` `ktt_flash` `count_math_attention` `debug_flash_dump` | `attention` (lengths: a mask; varlen: offsets; `sdpa_pitched`: views) |
| `sdpa_train_backward` `sdpa_lengths_backward` `sdpa_varlen_backward` | `attention_backward` |
| `reshape` `permute` `slice` `repeat` `select_last` `split_heads` `split_qkv_heads` `concat_heads` `pixel_shuffle` `upsample_nearest` `clone` `as_stored` | a view, read by the call that needs it; `move`, `dense` |
| `copy_into` `note_in_place` `aliases` | `write`, or `map` with `into` |
| `concat` `interleave_columns` | `concat` |
| `gather` `embedding_rows` `row_gather` | `gather` |
| `scatter` `index_copy_rows` | `scatter` |
| `cumsum` `cumprod` | `scan` |
| `sort` `topk` | `sort` |
| `uniform` `normal` `bernoulli` `philox_uniform` `philox_enabled` | `map` with a draw |
| `upload` `upload_auto` `upload_placed` `download` `empty` `empty_auto` | `upload`, `download`, `empty` with `placement_for` |
| `distribute`, and `replicated` `converted` `conversions_of` `reduce_add` `reduce_linear` `mesh_rs` | `place`; copies kept inside `Bridge` |
| `placement` `dtype` `device_sizes` | fields of `Tensor` |
| `local_view` `adopt_placed` `local_sizes` `download_local` | inside `Bridge`; `Tensor::local()` |
| `stale` `never_computed` | `Error` at the use |
| `synchronize` `memory_stats` `mem_info` `reset_peak_memory` `counters` `mesh_counters` `reset_mesh_counters` `mesh_size` `mesh_shape` `shard_min_bytes` | `wait`, `Device::memory`, `counters`, `cards` |
| `open` `close` `mark_exiting` | making and dropping the `Bridge` |
| `numerics_push` `numerics_pop` `numerics_current` `numerics_set_backward_probe` | `numerics::push` `numerics::pop` `numerics::current` |
| formats: `format` `to_format` `to_nchw` `to_nhwc` `to_head_major` `convert_layout` `view_as` `stored_sizes_of` `device_sizes_of` `fold_rule` `fold_enabled` `flat_vector` `flat_from_taps` `tap_major` `head_major_rule` `head_major_reads` `reset_head_major_reads` `count_head_major_read` `layout_reader` `layout_conversions` `layout_expansions` `nhwc_propagation` `padding_max` `column_programs` | none: the device picks tile or row for each tensor |
| traces: `trace_begin` `trace_end` `trace_abort` `trace_execute` `trace_release` `trace_placement` `trace_footprint` `trace_l1_state` `traces_alive` `tracing` `set_tracing` `capturing` `keep_in_dram` `try_fence` `unsafe_buffers` `write_epoch` `buffer_range` | none: nothing is captured |
| TT-NN and its kernels: `cb_budget` `clear_program_cache` `compute_grid` `read_device_profiler` `launch_phases` `reset_launch_phases` `conv_weight_preps` `nhwc_conv_runs` `nhwc_conv_fallbacks` `nhwc_conv_input_moves` `nhwc_conv_last_plan` `nhwc_conv_debug_plan` `nhwc_wgrad_runs` `nhwc_wgrad_last_plan` `nhwc_wgrad_debug_plan` `nhwc_xt_rotates` | none |
| `run_program` `run_registered` `user_program` | later: a user's Komorebi class as an operator |

## Dtypes

The cards hold six: bf16, fp32, i32, u8, bfp8, bfp4. The torch side holds the others so:

| torch | held as | |
|---|---|---|
| `int64` | i32 | a value outside -2147483648 .. 2147483647, uploaded or as a scalar, raises, naming it; arithmetic wraps at 32 bits |
| `int16` `int8` | i32 | wrapped at their own width after each operation |
| `uint8` `bool` | u8 | |
| `float16` | bf16 | 8 significant bits for 11; one warning a process. `torch.autocast("tt")` takes it as bf16, its default, without one |
| `float64` | fp32 | 24 significant bits for 53; one warning a process |
| `complex64` | fp32 pairs | |

`dtype` and `itemsize` stay what the user asked for.

bfp8 and bfp4 are a storage's, by `block_float_` alone ([Weights in 8 or 4 bits](../block_floats.md)). `factor(t)` gives
one as it lies, for the second factor of a product; `input(t)` and `elements(t)` give every other call a copy in full,
bf16 or fp32, and the storage stays as it is. In the bridge `Bridge::recoded` makes one or undoes it
(`Device::recode`). `Bridge::operand` reads one only where each card's part is whole tiles of its storage
(`in_whole_tiles`), and takes a copy in bf16 else, which holds every block float exactly. Parts of a split one are joined
through bf16, once a weight: the exchange moves elements, and these share exponents.
