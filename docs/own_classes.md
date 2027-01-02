---
title: From a formula to a class
summary: What a class of Komorebi gets on the card, how to divide the work of one among the cores, kernels with their times, a product written as a thread whose division is made for you, the same one by hand, and what each refusal means.
---

# From a formula to a class

A [formula](own_kernels.md#a-formula) says what one element is. This page is for what it cannot say, and shows how to
get from the formula you have to a class that uses the card well. The times are microseconds a call, many calls after
another with their results kept, `bfloat16` on one card at 1,343 MHz or more, by `docs/measure/own.py` where it has the
shape. Torch's calls are faster here than in older versions of this page: eager [gives calls
together](running.md#calls-given-together) now, so a map behind a product or behind another map costs no trip to the
card's memory.

| you want | write |
|---|---|
| each element from the same element of the inputs | a formula |
| a formula, and beside it a sum, a product or a softmax that torch has | the formula and torch's call |
| each step from the step before | a class: [a recurrence](#each-step-from-the-one-before) |
| a sum over a row inside the arithmetic | a class: [a norm](#a-sum-along-a-row) |
| products and what follows them in one, where torch's calls are not [as fast already](#products-said-as-a-thread) | a class with a thread: a residual, a gated product |
| full control of which core does what | a class with a handler: [the same product by hand](#dividing-the-work) |

The cores hold one program at a time: the device's own, with every operator and formula, or a class. What a call of a
class costs beside its work:

| the call before it is | beside the class's work |
|---|---|
| of the same class | 1 to 4 µs |
| of the device's own, and so is the next | 12 to 17 µs, to put the class on the cores and the device's program back |
| of another class | 10 to 20 µs, the more the longer its code is |

An operator that few models use (a sort, say) has its code in the same place, so a class behind it costs the 5 to 13 µs
of reading its own code as well. A class is for work of some 30 µs and more between other calls, for any work where it
follows itself, or for what torch can only do in a loop.

## What a class gets

- **All 120 cores of the card**, 12 across and 10 down. Every core runs the same handler. `self.rank` of `self.size`
  says which it is, `self.x` and `self.y` its place. What each does follows from these numbers and from nothing else: a
  class that does not use them does the whole work 120 times.
- **Tiles**: 32 x 32 elements. `x.tiles[r0:r1, c0:c1]` is a rectangle of them in the card's memory, and a `km.Stream` of
  it brings them to the core one after another while it computes.
- **A core's own memory**, of which some 850 KB are free for the fields the class declares (`km.L1[...]`) and the tiles
  under way. The device's own buffers keep the rest.
- **The other cores**: `km.Broadcast` hands a block to a row or a column of cores, `km.all_reduce` adds a field up over
  a group of them.
- **Tile functions**, which are written as formulas are, and may also see a whole tile or a row of tiles: a product `x @
  w`, a sum `km.reduce_sum`.

The class's constants and the integers of its handler come from `kernel(...)`, as functions of the inputs' shapes.

## Each step from the one before

`h[t] = a[t] * h[t-1] + b[t]`, the inside of small recurrent and state space models. The arithmetic is a formula,
`step`. What a formula cannot say is that `h` is the result of the step before; in a class that is a variable:

```python
import komorebi as km
import komorebi_nn


@km.tile_function
def step(a, b, h):
    return a * h + b


class Recurrence(km.Program):
    """h[t] = a[t] * h[t - 1] + b[t] over the first dimension of [time, batch, width]."""

    @km.handler
    def run(
        self, a: km.Tensor, b: km.Tensor, y: km.Tensor, time: int, deep: int, wide: int
    ):
        chains = deep * wide
        for c in range(
            self.rank * chains // self.size, (self.rank + 1) * chains // self.size
        ):
            r = c // wide
            w = c % wide
            h = km.tile.zeros(km.fp32)
            out = km.Stream(
                y.tiles[r : time * deep : deep, w : w + 1], write=True, block=4
            )
            for at, bt in zip(
                km.Stream(a.tiles[r : time * deep : deep, w : w + 1], block=4),
                km.Stream(b.tiles[r : time * deep : deep, w : w + 1], block=4),
            ):
                h = step(at, bt, h)
                out.push(h)


recurrence = komorebi_nn.kernel(
    Recurrence,
    y=lambda a, b: a.shape,
    time=lambda a, b: a.shape[0],
    deep=lambda a, b: a.shape[1] // 32,
    wide=lambda a, b: a.shape[2] // 32,
)
```

The tiles of one step do not depend on each other, so each core takes some of them through all the time steps. The
line with `self.rank` is the whole division, and the usual one: piece `rank * n // size` to `(rank + 1) * n // size`.

| steps of 32 x 256 | 64 | 1,024 | 16,384 |
|---|---|---|---|
| the class | 58 | 835 | 13,219 |
| a loop of torch's calls | 824 | 13,985 | 830,000 |

The loop is the quicker of two, one that stacks the steps and one that writes each into `y`, from its third run on; its
first takes two to four times as long, and the times of the longest scatter by a third.

Its limit is in the division too. A step of 32 x 256 is 8 tiles, so 8 cores work and 112 have nothing to do. By the
count [below](#what-to-ask-before-writing), a step of some 60 tiles would take about as long, on 60 cores; from there on
the card's memory is what it waits for.

## A sum along a row

[Kernels of your own](own_kernels.md#a-class) has the class, `RowNorm`: a stream with `row=` hands the tile function a
whole row of tiles, and `.col()` gives each row's sum back to every tile of it.

Torch has a kernel for the plain norm, and it is as good or better: 26 µs for the class against 18 for `F.rms_norm` at
1,024 rows of 1,024, and 177 against 167 at 16,384. More in the class does not turn that. With a learned scale and a
gate, `F.rms_norm(x, ...) * g` in one, over rows of 2,048 that two cores or more share:

| rows of 2,048 | 64 | 1,024 | 16,384 |
|---|---|---|---|
| the class | 21 | 77 | 882 |
| `F.rms_norm(x, (2048,), w) * g` | 17 | 65 | 858 |

So write such a class for a norm that torch does not have.

## Products said as a thread

`y = (x @ w1) * silu(x @ w2)`, a gated product. A class may have a **thread** instead of a handler: it says what one
tile of the result is, and Komorebi divides the work.

```python
import komorebi as km
import komorebi_nn


@km.tile_function
def gated(a, b):
    return a * km.silu(b)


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
```

What the cores share follows from the indices. `x.tiles[i, k]` does not name `j`, so one core reads it and hands it to
all that make a tile of row `i`; the weights go the other way. Both products use the same `x`, which is read once. How
many threads a core takes, how much of the loop goes in one step, and in how many rounds where the sums do not fit a
core's memory, is chosen from the shapes. `print(product.planned(x, w1, w2).made[0].report())` says all of it.

After the loop, the stored tile may use more tensors: `self.r.tiles[i, j]`, a residual; `self.g.tiles[0, j].row()`, one
row for all, read once:

```python
        self.y.tiles[i, j] = self.r.tiles[i, j] + total * self.g.tiles[0, j].row()
```

It may store more than one result, all of one shape, and what they share is made once:

```python
        self.y.tiles[i, j] = gated(a, b)
        self.z.tiles[i, j] = b
```

`komorebi_nn.kernel(..., y=shape, z=shape)` then gives a tuple of both.

[own_kernel_thread.py](../examples/own_kernel_thread.py) runs the first two, and [Komorebi's
page](https://github.com/KohakuBlueleaf/Komorebi/blob/main/docs/reference/thread-programs.md#regular-threads) has the
whole form. Microseconds a call, the three in turns, each behind itself:

| `x` | weights | the thread | [by hand](#dividing-the-work) | `(x @ w1) * F.silu(x @ w2)` |
|---|---|---|---|---|
| 64 x 1,024 | 1,024 x 2,048 | 77 | 107 | **54** |
| 320 x 1,024 | 1,024 x 2,048 | **72** | 107 | 76 |
| 1,024 x 1,024 | 1,024 x 2,048 | **95** | 134 | 140 |
| 4,096 x 1,024 | 1,024 x 2,048 | 268 | 269 | **189** |
| 16,384 x 1,024 | 1,024 x 2,048 | 1,041 | 1,045 | **771** |
| 4,096 x 512 | 512 x 4,096 | 402 | 406 | **244** |
| 320 x 2,048 | 2,048 x 640 | 43 | 121 | **33** |

| `r + (x @ w) * g`, weights 1,024 x 2,048, rows of `x` | 64 | 320 | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|---|
| the thread | 44 | 48 | **58** | **171** | **646** |
| torch's calls | **31** | 47 | 100 | 309 | 1,099 |

The thread is as fast as the class by hand or faster. Torch's calls win most gated products, since the gate is given
together with the product before it. How many calls are, depends on what the card has waiting: at 1,024 rows some runs
took 70 µs, at 64 some 40. One by one (`KOMOREBI_NN_HOLD=0`) they take 58, 82, 156, 451 and 1,581 µs for the first five
rows. The thread wins where both weights are [large](#sizes-that-are-not-whole-tiles), and the residual from 1,024 rows
on. So measure torch's calls first.

### Sizes that are not whole tiles

`x` may be `[.., n, c]` with any `n` and `c`, as torch's matmul takes it. Each matrix of a batch lies in tiles of its
own, one after another, and `i` goes over the rows of tiles of all of them. Two things are the class's to say: `K` counts
the tiles begun, `-(-c // 32)`, and the result's shape is the tensor's, not the tiles'.

What the last tiles hold past a tensor's edge is not defined, here as in the device's own kernels, and may be infinite.
It is kept out of the sum: the last tile of the weights gets zeros there after it is read. What would bring it in is
refused with its sizes: a `K` that leaves the last tile out, a residual with fewer rows than the result, weights with
leading dimensions (give `w` or `w[0]`, one matrix for all).

| the gated product, weights 3,072 x 8,192 | the thread | `(x @ w1) * F.silu(x @ w2)` |
|---|---|---|
| `x` of 2 x 4,384 x 3,072, whole tiles | **4,457** | 6,018 |
| `x` of 2 x 4,396 x 3,072 | **4,473** | 6,514 |
| `x` of 1 x 77 x 100, weights 100 x 50 | **16** | 23 |

A handler says itself which tiles it reads, so only one that is seen to go element by element takes any size: streams
over `self.partition(y.pages)` of tensors of one shape, and tile functions without a product, a sum or a `.row()`. Any
other is refused with the dimension and the line that stands against it.

What a thread cannot say is a sum along a row of its result, or anything kept from one call to the next. That is a handler.

## Dividing the work

With a handler you say what each core does. It is more to write, and everything is yours to decide. The gated product
again, `x` of `[n, 1024]` and both weights of `[1024, 2048]`: two divisions of the same arithmetic, and both give the
right numbers.

**The poor one.** A core makes one column of tiles of `y`. It keeps its column of `a` and `b` in its own memory, and
streams `x` past them. It is the first that comes to mind, short, and everything the core needs again is kept. Both
classes of this chapter are in [own_kernel_cut.py](../examples/own_kernel_cut.py):

```python
class ByColumn(km.Program):

    K = km.constant(32)  # the tiles in a row of x
    mine1: km.L1[km.bf16, K, 1, 32, 32]  # in the core's own memory
    mine2: km.L1[km.bf16, K, 1, 32, 32]

    @km.tile_function(fidelity="HiFi2")
    def times(x, w):
        return x @ w

    @km.handler
    def column(
        self,
        x: km.Tensor,
        w1: km.Tensor,
        w2: km.Tensor,
        y: km.Tensor,
        rows: int,
        columns: int,
    ):
        if self.rank < columns:
            j = self.rank
            self.mine1.fill(km.Stream(w1.tiles[0 : self.K, j : j + 1]))
            self.mine2.fill(km.Stream(w2.tiles[0 : self.K, j : j + 1]))
            for i in range(rows):
                a = km.tile.zeros(km.fp32)
                for xs in km.Stream(x.tiles[i : i + 1, 0 : self.K], block=4):
                    a += self.times(xs, self.mine1)
                b = km.tile.zeros(km.fp32)
                for xs in km.Stream(x.tiles[i : i + 1, 0 : self.K], block=4):
                    b += self.times(xs, self.mine2)
                y.tiles[i : i + 1, j : j + 1].write(gated(a, b))
```

| rows | 64 | 1,024 | 16,384 |
|---|---|---|---|
| a column a core | 71 | 698 | **10,667** |
| `(x @ w1) * F.silu(x @ w2)` | 54 | 140 | 771 |

Fourteen times slower than torch's calls, and no line of it looks wrong. Count what is read from the card's memory: 64
cores have a column, and each reads all of `x`, twice. At 16,384 rows `x` is 32 MiB, so 4 GiB are read, and in 10.7 ms
that is 403 GB a second. The memory gives 496 at most. The cores wait for it, and more cores would wait longer. The
other fault is smaller: 64 columns, so 56 cores do nothing.

**The good one.** `y` is divided both ways, a block for each core of the grid. All cores of one row of the grid need the
same rows of `x`, and all cores of one column the same columns of the weights. So one core of each row reads its part of
`x` and hands it along the row, one of each column does so with the weights, and a round reads nothing twice:

```python
class ByBlock(km.Program):

    K = km.constant(32)
    HIGH = km.constant(13)  # a block of y, in tiles
    WIDE = km.constant(6)
    STEP = km.constant(2)  # the tiles of k in one cast
    a: km.L1[km.fp32, HIGH, WIDE, 32, 32]
    b: km.L1[km.fp32, HIGH, WIDE, 32, 32]

    @km.tile_function(fidelity="HiFi2")
    def times(x, w):
        return x @ w

    @km.handler
    def block(
        self,
        x: km.Tensor,
        w1: km.Tensor,
        w2: km.Tensor,
        y: km.Tensor,
        rows: int,
        columns: int,
        rounds: int,
    ):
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
                if down.sender():
                    ws = down.cast(
                        w1.tiles[
                            k : k + self.STEP, j : min(j + self.WIDE, columns)
                        ].read()
                    )
                else:
                    ws = down.arrive()
                self.a += self.times(xs, ws)
                # w2 in the same way, into self.b
                if down.sender():
                    ws = down.cast(
                        w2.tiles[
                            k : k + self.STEP, j : min(j + self.WIDE, columns)
                        ].read()
                    )
                else:
                    ws = down.arrive()
                self.b += self.times(xs, ws)
            y.tiles[
                i : min(i + self.HIGH, rows), j : min(j + self.WIDE, columns)
            ].write(gated(self.a, self.b))


def up(a, b):
    return -(-a // b)


def cut(x, w1, w2):
    wide = up(w1.shape[1] // 32, 12)
    high = up(x.shape[0] // 32, 10)
    rounds = up(high * wide, 80)
    high = up(high, rounds)
    return high, wide, up(x.shape[0] // 32, 10 * high)


by_block = komorebi_nn.kernel(
    ByBlock,
    y=lambda x, w1, w2: (x.shape[0], w1.shape[1]),
    K=lambda x, w1, w2: x.shape[1] // 32,
    HIGH=lambda *given: cut(*given)[0],
    WIDE=lambda *given: cut(*given)[1],
    rounds=lambda *given: cut(*given)[2],
    rows=lambda x, w1, w2: x.shape[0] // 32,
    columns=lambda x, w1, w2: w1.shape[1] // 32,
)
```

| rows | 64 | 1,024 | 16,384 |
|---|---|---|---|
| a block a core | 107 | 134 | **1,045** |
| a column a core | 71 | 698 | 10,667 |
| `(x @ w1) * F.silu(x @ w2)` | 54 | 140 | 771 |

Ten times faster than the columns, by the division alone. It does not reach torch's calls. The device's own product
takes all of `k` in one step where this one takes 2 tiles of it at a time and keeps the sums in the core's memory
between; it keeps the weights from block to block where this one reads them in each of its 4 rounds; and it can run the
gate [while the matrix unit multiplies on](internals/kernels.md#a-product-that-ends-its-result), where this one runs it
after the sums. At 64 rows `x` is 2 rows of tiles, so 2 of the 10 rows of cores have work of their own. [The
thread](#products-said-as-a-thread) divides 64 rows better and is level with it at 16,384.

### What to ask before writing

1. **How often is each byte read from the card's memory?** Bytes read and written, by all cores together, over 496 GB/s
   is the least time the kernel can take. If an input is read once by every core, divide it another way or cast it.
2. **How many cores have work, and as much as the others?** The slowest core is the kernel's time. At the smallest size
   too.
3. **What does a core need again, and does it fit?** Of 850 KB, a `bfloat16` tile takes 2 KB, an fp32 one 4 KB.
4. **What does torch take for it?** If a call of torch's does most of the work, that call and a formula beside it are
   the first thing to try.

## What a refusal means

What cannot run right is refused when the class is built, before any of it is on the card, with the class, the line, the
reason and mostly what to write instead. The ones met first:

| it says | because | write |
|---|---|---|
| `acc += f(...) adds a product, and the tile function ... is neither return a @ b nor return b @ a` | `+=` over a stream is the matrix unit's, and that only adds products | the sum as a step: `acc = f(tile, acc)`, with `return s + ...` in `f` |
| `this loop adds a product with another field already` | a loop over a stream takes one field for its products | a second loop over the stream, as in `ByColumn`; or casts, as in `ByBlock` |
| `is filled under an if ... and taken outside it` | a core that skips the `if` would wait for tiles that no one brings | the lines that take it under the same `if` |
| `is not filled as often as it is freed on every path` | a core on one of the paths would be left with tiles, and the next kernel would wait for it | the line that fills it and those that take it under the same `if`, in the same loops |
| `the lines do not say which of them goes with a tile of the stream` | the field has several tiles and the stream is not as wide | a rectangle as wide as the field, or a field of one tile |
| `is a name of the function around ...` | a handler sees its module's names and its class's | the tile function in the class's body, called as `self.f(...)` |
| `its buffers take ... B, ... left` | the blocks and fields are more than a core's memory; the largest are named with their lines | a smaller `block=` or field; a row shared by several cores |
| `dim -2 is no multiple of 32. A handler takes such a size where it goes element by element` | a handler picks its tiles itself, and what is past the edge would be in the result | a thread, or a formula, which take any size; or a tensor padded to 32 |
| `turns leave out the last ... columns` | `K=c // 32` rounds down | the tiles begun, `-(-c // 32)` |

A class can be right in its lines and still wait for something for ever: a core that arrives at a cast nobody makes.
That is [given up after 20 s](running.md#a-kernel-that-does-not-end), with a line that says where its cores waited.

Build it off the card first, with the shapes it will have: `product.build(((1024, 1024), torch.bfloat16), ...)` in a
script under [`kmr prebuild`](running.md#building-before-a-card-is-taken) tells every refusal above and compiles the
rest. Then compare its numbers with torch's on the CPU, in `float64`, at a small size and at the size you want.
