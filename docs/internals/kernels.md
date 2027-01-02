---
title: The kernels
summary: How a call becomes commands - storages, views, the planners, the descriptor a command carries, and how the moves, maps, reductions and products run.
---

# The kernels

`src/komorebi_nn/kernels/` holds a folder a family. A family is a planner on the host,
handlers of the one class `Kernels`, in the runtime's form, and the C++ they run. Nothing is built for a
size, a rank, a stride or a dtype: they are words of a command's descriptor.

| Folder | What |
|---|---|
| `common/` | a storage and a loop (`nn_abi.h`), the walk over a view, the lists of copies it makes, the tokens the CPUs of a core pass |
| `plan/` | the planners: plain C++17 headers, no torch and no Komorebi types |
| `move/` | strided copies: views, writes through views, concat, gather, layout changes |
| `lookup/` | rows and elements that an index picks, into tiles |
| `map/` | programs of elementwise steps: arithmetic, functions, casts, comparisons, fills; `functions.hpp`: the rare ones |
| `contract/` | matrix products and convolutions |
| `attention/` | softmax(q k^T) v of many heads |
| `exchange/` | pages of a tensor on any card into this one's |
| `reduce/` | sums, means, products, extremes with their places, variances of a program's values |
| `nonzero/`, `nms/` | the places of what is not 0; which of many boxes stay |
| `local.py` | the class `Local`: the arena, the common tokens, the handlers of moves, maps and reductions |
| `kernels.py` | the class `Kernels`, which adds the others: the program the device loads |

## A core's memory

All handlers are one program because a core holds the code, buffers and tables of every
program of a load at once: as three programs, each with its own slots, they took 168 KB more.

- The code of the families that nearly every call uses is always there: maps, reductions
  of tiles, normalisations, products, attention, `blocks` and `send`. The others are written
  `@km.handler(overlay=True)`: they take turns in one place, as large in each CPU's part as the
  largest of them, and a core that does not hold the one a command names reads it from DRAM
  first. That costs 4 to 8 us on 32 to 120 cores; held, a call costs what it does with its code
  always there. A new family is an overlay unless a model's step changes to it at most of its
  calls.
- An overlay need not be a handler. The functions a map seldom calls (`rare_step`, `map/codes.h`:
  powers, inverse and hyperbolic trigonometry, `erf`, remainders, roundings, shifts, normal
  numbers) are math's part alone (`with_rare_steps`, `local.py`), 19.8 KB in the same place, and
  `erfinv`, `lgamma` and `digamma` (`special_step`) another such overlay, 7.2 KB. In one they were
  the largest part of math's, and cost every core 4 KB.
- On unpack the gradients of attention are the largest by far (the next, `softmax`, has 7.2 KB), so there what they
  do once a row or a turn is built for size (`NN_SELDOM`, `attention/pairs.hpp`) and only what runs for each pair of
  tiles for speed: 18.7 KB for 23.8, for 1 to 3 % of their time. All of it for size costs up to 28 %.
- One arena, `arena`, laid out by each command itself: 800 KB on one card, 784 KB on several
  (`arena_bytes`, `local.py`), where the runtime's own kernels take more of a core. A planner
  is told the size (`Card::arena`); a kernel counts on `kArenaLeast` alone. An exchange uses
  the arena too: no command runs beside another on a core, but beside a map (below).
- One set of tokens, declared once: a token has one CPU that gives and one that takes, for
  each keeps its own pointer into the buffer. A new handler takes those that fit, and adds one
  only for a new pair.
- A product takes several places of `results_a` and `results_b` in one reservation, and those must lie side by side.
  So whatever pushes to one of the two leaves it at its first place, with empty tokens up to a whole round; else a
  later product waits for ever, far from the command at fault. `poison` checks it before each command.
- A command ends on a core when nothing of it uses the arena any more. The runtime does not see
  to that: a CPU whose part returns begins the next command. So the last line of both movers'
  parts is `nn::leave` (`common/leave.hpp`), which joins them. Mover B writes compute's last
  pages, so compute is done by then.
- `map` does not join: mover A leaves once its last batch is given, and the next command begins
  while those pages are made and written. The planner says how much of the arena a map takes
  (`Command::room`; 0 where it holds an element or walks a view: all of it), the next map's
  pages lie beside them, and mover A keeps in a few words of its own what is still owed
  (`common/ahead.h`, which `tests/kernels/ahead.cpp` runs off the card). Every other handler
  settles that first: `nn::enter(core, command, left_a)`; on mover A the form without `left_a`
  does not compile.
- A command that waits for others (queue.md) waits as late as it can. Its block, its room in the
  arena, compute's set-up and the addresses it will read are the core's own, so mover A does
  those first and calls `nn::wait_before` in front of its first read of an operand: in `map`
  from inside `read_map`, elsewhere at the end of `nn::enter`, so that a handler may take
  `nn::alone`, prepare, and call `nn::wait_before` itself. Behind the wait stay the operands,
  everything written to another core or to DRAM, and every word that other cores write. Such a
  word is cleared at a command's end, not at its begin: the others may have counted by then.
  `ahead.cpp` runs this order too, with cores that write into one another's arena. A product's movers
  do so as well: both find their seat, their routes and their first chunk ahead of the wait, and
  `make_chunks` is told by its caller how to wait.
- One operand may be read sooner: the planner names it (`Command::early`), and `nn::wait_early` waits for its writers
  alone ([queue.md](queue.md)). Until `nn::wait_before` has come back only its pages are read, into the command's own
  room. `km::wait_left` looks whether every read of its NoC has landed, so the second wait ends no sooner than these.
- A program is loaded only when every buffer is even, so the handler `settle` comes before the
  load of a class of the user's own, the one place where a program changes in a session
  ([queue.md](queue.md)).
- Each handler's part of a mover is a function of its own that is not inlined: together their
  frames would not fit the CPU's stack.

## Storages and views

A page is 1,024 elements in both layouts, and page p of a storage is in DRAM bank p % banks at
bank address `address + p / banks * page_bytes`.

Each NoC keeps to its own endpoint of a bank; do not move them. `page_noc` takes tt-metal's table, where NoC 0 and NoC 1
reach a bank through different ones of its three endpoints: a Blackhole can hang when both send to one at a high rate
(SYS-1419 in tt-metal's `tests/tt_metal/tt_metal/api/test_dram.cpp`). NoC 0's is also the one that the card's firmware
reads through (`tt_metal/soc_descriptors/blackhole_140_arch.yaml`), and the host's DRAM barrier goes by NoC 0 through
endpoint 0 of every bank, also while kernels run: in banks 0 and 4 to 7 that is the third one.

- **tile**: the last two dimensions in 32 x 32 tiles, a page a tile, matrix after matrix. A tile
  is four 16 x 16 faces, row-major. A tensor of one dimension is one row. The padding of the
  last tiles has no defined value.
- **row**: dense. Element l of the row-major order is element l % 1024 of page l / 1024.

A new float or bool tensor of two dimensions and more lies in tiles (`layout_on_cards`), one of a single row too, for
products, attention and the norms read tiles; not where its last dimension is 1, nor where tiles would take more than
twice the pages and 64: 128 x 1 x 1,152 and a vocabulary's logits of one place are dense. 32-bit integers (an index is read by row) and vectors are dense.
A map's bytes are dense where all its operands of their shape are, and bytes that no operand gives a layout (from the
host, a fill) are dense below 32 rows, for attention reads a mask of keys by row: `read_by_row`.
A linear of one row of 1,024 takes 19 us in a row, 33 when it was copied into tiles and back; attention of one query
44 for 59. What makes dense pages of one row in tiles reads each tile's two half rows: a sum over the row 27 for 9.
The norms' statistics and gradients of one row stay dense, as their kernels write them.

A view is sizes, strides and an offset in elements of the storage's row-major order, whatever
its layout; strides may be 0 or negative. Elements are bf16 (2 bytes), fp32 and i32 (4) or u8 (1).

## Planning a call

```cpp
#include "plan/lookup.hpp"  // and with it move.hpp
#include "plan/reduce.hpp"  // and with it map.hpp and move.hpp

nn::plan::Card card{cores, banks, scratch};
std::vector<nn::plan::Command> commands;
nn::plan::plan_move(from.sizes, from, to, card, commands);   // out = view, or a write
nn::plan::plan_concat(inputs, dim, to, card, commands);
nn::plan::plan_lookup(from, dim, index, to, card, commands);  // or plan_gather: by the walk
nn::plan::plan_map(program, inputs, outputs, first, card, commands);
nn::plan::plan_reduce({op, dims, correction}, program, inputs, sizes, outputs, card, commands);
```

`from`, `to` and `index` are `View`s of `Store`s. A plan adds commands to the list. Each gives

- `kernel`: the handler to run (`Kernel::move_copy` is `copy`, `move_blocks` `blocks`,
  `move_uneven` `uneven_blocks`, `map` and `move_pages` `map`, `reduce` `reduce`, `contract_product` `product`, `attention`, `normalize`, `attention_backward`,
  `attention_long_backward`, `normalize_backward`, `normalize_groups`, `softmax`, `softmax_backward` and `recode` by their own names);
- `cores`: it runs on cores 0 to cores - 1;
- `block`: the descriptor, sent as the command's block;
- `reads` and `writes`: the bank addresses of the storages it reads and writes. A command runs
  after the earlier ones that write a storage it names, or read one it writes.

An empty list: the call has nothing to do. `card.scratch(pages, page_bytes)` is asked for a
storage when a call needs one between two of its commands. Every view is read as it lies.

Within a command a page is written by one core. A core that writes part of a page reads it
first and keeps the rest. One exception: a few pages of rows that an index fills are cut into
parts of 64 elements or more (`Move::cut`), and each core writes its parts and nothing else.

## The descriptor of a move

`nn::Move` is the two storages (`Side`) and at most 14 loops in the order of the target: first
those along its matrices, then its rows, then its columns (a row storage has columns alone: an
element's number). A loop has a size, a step in the source and a step along its axis of the
target. The planner drops sizes of 1, turns negative target steps around, joins loops that are
one run in both storages, and cuts a loop where it crosses a tiled storage's row or matrix.

Where a source's steps do not fall on rows and matrices (a reshape of 70 columns to 100), the
source is `divided`: a place is an element's number, and the core divides it by the shape.
Where a target's steps do not (a diagonal written in tiles), the write goes through a row
storage from `scratch`: the target there, the write, and back.

A core takes an even share of the target's pages, in order. The planner chooses how many
elements the core reads at once (`line`, 64 bytes to 8 pages) from how many of them its share
needs side by side.

## How a move runs

- Mover A walks the loops over its pages. It cuts the elements into blocks that lie in one line
  of the source and one face of a tile, or, in a row storage, one region of up to 32
  neighbouring pages; starts the read of each line it does not hold; and lists the blocks.
  After at most 32 pages it waits for the reads and passes the lists on. Two batches are in L1:
  one is read while the other is copied.
- The pack CPU copies the blocks with vector loads and stores into the pages.
- Mover B writes the whole pages and hands their room back.

Mover A's walk is what a move of small pieces waits for, about 560 cycles a piece. So equal runs
at equal distances in a face are taken across them when that leaves fewer (each of 8 rows twice:
2 pieces of 8 rows, not 8 of 2), and a page whose columns are a source tile's whole columns gets
the pieces of its neighbour in the tile row again, from one source page further. An image of
1 x 512 x 256 x 256 enlarged twice by nearest neighbours takes 1.7 ms; it took 3.7 ms.

That walk is for moves of small or odd pieces. Most permutes, transposes and changes of layout go
by blocks (`blocks`, `plan/blocks.hpp`). A block is the least set of source pages that makes whole
target pages and nothing else: 32 x 32 tiles' worth of a permute that brings two far dimensions
together, one tile of a transpose. It fits a core's L1, and no page's content goes between cores.
A block may take a half or a quarter of each source page instead: the pages are read in several
reads, but blocks are smaller, so more cores have work and a core waits less for its first. The
planner makes each candidate and keeps the one of the least estimated time (`BlockPlanner::time`);
under about 1 KB a read costs its bank as much as a longer one, which is what limits the cutting.

Every core has an even share of the blocks, side by side, from the plan alone (`BlockShare`), and
begins at another place of it, for cores that walk alike would meet in one bank. The cores far
from the memory take up to 1.4 times the mean, so until 2026-12 the last half of the blocks was
dealt while the command ran, by an atomic add whose old value was the number. That made large
moves up to 15 % faster and was wrong: the value an atomic returns can be lost or spoiled
(Komorebi's hazards.md), and then a block was not made. No kernel uses such a value.

- Mover A reads up to 15 blocks ahead, each under a transaction id of its own, and passes a
  block on when its reads are here and a place for what it makes is free.
- Compute makes the target's pages of them. Runs of neighbours are copied by the pack CPU's
  vectors: as loops of even steps the planner gives (`Nest`), or, where the steps are uneven, by
  tables of places made once a command (35 to 60 us). Where the neighbours of one side are the
  other's column, unpack, math and pack turn whole tiles first (`kTurnThenCopy`) or last
  (`kCopyThenTurn`): the unpacker transposes a tile in about 40 cycles, the CPU in 5,000.
- Mover B writes the block's pages.

The tables are an overlay of their own (`uneven_blocks`), for few moves need them and they are 4 KB
of the pack CPU's code. In turns with another overlay such a move costs 8 to 10 us more, at any size.

Whole pages that only change places (heads split, a slice, `split`, `cat`, `repeat` by whole tiles)
are no blocks: they are a way of the map's movers (`Kernel::move_pages`, `plan/pages.hpp`,
`PageMover` in `map/read.hpp`), with no compute between.

- The block is a list of parts, each a run of pages of one source and one target, and how both go
  through their storages (`Jumps`, as an input of a map that is read as it lies). Three steps beyond
  a run are what a kernel goes through; a move of more goes by blocks.
- A core has an even share of all parts' pages, in batches of 16 or 4 pages. Mover A starts a
  batch's reads under a transaction id of the batch and hands its places on at once; mover B waits
  for that id's reads itself, and writes.
- A page that a batch needs several times is read once: one tile repeated to 5,120 is about three
  reads a core of its bank.
- A part may be of a value, not of a source (`kValuePage`): mover A fills one page a batch, which
  is written wherever the part goes. A pad by whole tiles is so one command (`plan_pad`), 3.7 us for
  a tile where a fill and a move took 7.7.
- The next command begins while the last batches are still written, as a map's does (`Way`), so a
  small move in a row of others takes about 2.7 us.

A concat's inputs that are alike but for their place are parts of one command (`add_part`, and of
whole pages `join_pages`): six gradients of a chunk are one, not six.

Where no block fits a core, or there are fewer blocks than cores, two moves by blocks over tiles
between them often do better (`through_tiles`): an image of 320 x 104 x 152 back from channels last
is first cut into a matrix a line, 19 tiles making 20, then permuted; 190 us, by the walk 1,050.
The walk takes the rest, and it deals tiles, not blocks: where blocks are fewer than cores and each of
its tiles is of few pieces, it is the faster one (`walk_time`, which counts the pieces with the
kernel's own walk). The 16 patches of an image of 64 x 64 x 3 are one block, 72 us on one core, and 24
tiles, 20 us on 24.

A source may be read more than once: repeated elements (an image enlarged by nearest neighbours) and
windows that overlap are loops as any other. A convolution's kernels, [O, I, 3, 3] in rows, become
tiles [3, 3, I, O] by way of tiles [O, 9 I]. A reversed loop is taken where it only orders the
target's matrices (a kernel turned round).

Where the target's pages are not covered (an image laid into its padding, a gradient spread over a
stride), the core reads them too, under the same tag as the block's source, and copies onto them. A
copy has no short blocks, so this is done only where every block is full; a page that two blocks
would share is given to one.

`tests/kernels/movers.cpp` runs the movers' code of all cores of a move by blocks, or of several
moves of whole pages in a row, on the host, in
random order, and holds every read, write and add against the call's storages, the plan's places
in L1 and the shared word.

Where an index picks and the lookup below does not serve, the walk does. Whole rows (`kPickRows`)
and whole pages (`kPickPages`: images, latents) are read by the index alone, without the walk.

A gather's index is read by mover A in pieces of 128 elements. A value outside the dimension is
told to the queue's thread, and element 0 is taken in its place.

## A lookup

An index that picks rows or elements asks the walk for a read an element, or a read for every 32
elements of a row. A bank serves some 60 requests of 64 B in a microsecond and 55 of 576 B, so
the number of requests is what such a move costs. The lookup (`lookup/`, `plan/lookup.hpp`) reads
whole tiles, or pieces of them that lie side by side, once, and picks out of L1; of a source that
lies in rows it reads a row at once.

A unit is a piece of a line of the target's pages, and a core makes whole units. Five ways:

- `kRowsByTile`, whole rows (an embedding, `index_select` of rows). Mover A puts every row of the
  unit into the list of the source tile it is asked of, 16 bits a row, and reads each tile
  that has a list once, in the order they were first asked of. Pack copies the tile's rows to all
  places that ask for them.
- `kPickAcross`, elements along the last dim (`gather`, `index_select` of columns). The strip is a
  tile row of the source, or a band of 16, 8 or 4 of its rows where the row does not fit L1. Pack
  picks 16 elements at a time with an indexed vector load.
- `kPickDown`, elements along the dim before it. The strip is a tile column or half of one; one
  that does not fit L1 comes in parts, and the unit's index is gone through once a part.
- `kPickDeep`, elements along a dim before the last two (the classes of an image's loss). An
  element keeps its row and column, so the strip is the tiles at one place of every matrix along
  the dim, and the index names the tile.
- `kRowsOfRows`, whole rows of a source that lies in rows. A unit is up to a whole tile row of the
  target. Mover A reads its 32 rows, each in one request or one a page, for up to four units
  ahead; the index it reads up to 1,024 at once. Pack makes tiles of them, 128 bytes a load:
  0.5 us a page of bf16, 0.9 of float32, where lists of copies took 0.8 and 1.1.

A strip that the core's next unit needs too stays. An index outside the dim is told as the walk
tells it. The tables have elements of 2 or 4 bytes; large ones of a byte are looked up as bf16, which holds a byte
exactly (`taken`, `native/face/index.cpp`). By the walk int64 along dim 0 of 1,440 x 1,440 took 20.4 ms, and takes
0.45. Where the lookup can
read rows out of rows, it always does.

A call need not be in the form the kernel takes (`GatherPlan`). An index with stride 0 over a dim
is one list for all of it: `grid_sample` expands its places over the channels. A source or a
target that is not whole tiles in order, and an index that is not in rows, is laid anew first. One
list of columns for all rows of a matrix is a list of rows of the matrix turned. Each is done where
the moves and the lookup are estimated to take less than the walk.

The planner compares times (`LookupPlanner`). With R rows asked of a table of T tiles in a
column, a unit reads T (1 - (1 - 1/T)^R) of them, by chance, and the walk R pieces, so rows go by
tiles where

    T (1 - (1 - 1/T)^R) x t(tile)  <  R x t(32 elements)

t(b) being the time a bank takes for a request of b bytes, fitted to measured times: 18 ns for 32
elements of bf16, 54 ns for a tile of it that is read alone. In words: tiles read against rows
asked for. More rows in a unit make fewer tiles; more units make more cores work: each cut that
fits L1 is estimated, with the cores' own work, and the least time is taken.

Microseconds a call in a row on a P150A, bf16, random indices, by the walk before and now:

| Rows | Embedding, 1,000 x 1,024 | 32,000 x 1,024 | Gather, dim 1 of 1,280 | Gather, dim 0, as many rows |
|---|---|---|---|---|
| 32 | 15, 9 | 15, 12 | 405, 19 | 368, 12 |
| 512 | 53, 23 | 56, 56 | 1,970, 58 | 2,163, 61 |
| 4,096 | 299, 73 | 313, 254 | 12,972, 253 | 15,502, 734 |
| 16,384 | 1,154, 258 | 1,208, 627 | 51,397, 902 | 61,788, 3,543 |

A scattered row of tiles is a request for every 32 elements: 4,096 rows of 1,024 are 131,072 requests, which eight banks
serve in some 250 us whatever the cores do, and out of rows they are 4,096. So a table that is looked up again has a copy
that lies in rows ([bridge](bridge.md)). Out of 32,000 rows that lie so, bf16, before and now:

| Rows | 64 wide | 1,024 | 4,096 |
|---|---|---|---|
| 32 | 16, 7 | 16, 8 | 22, 10 |
| 512 | 16, 8 | 34, 12 | 50, 27 |
| 4,096 | 30, 16 | 88, 51 | 332, 189 |
| 16,384 | 69, 42 | 282, 167 | 1,201, 748 |

## A map

`nn::plan::Program` is a list of steps on eight registers, each holding the 1,024 elements of
one page: `{op, integer, dst, a, b, c}`. `integer` says whether the operands are 32-bit
integers or fp32. An operand from 0x80 on is a scalar of the program. `input` brings input
`a`, `index` the element's coordinate along dimension `a` of the whole output, counted from
`first`. Each output names a register or a scalar. At most 8 inputs, 4 outputs and as many
steps as fit the 1,024 bytes of a block (about 150 with one input).

- An input's dimension of size 1 is broadcast. A bf16 is an fp32 in a register and is rounded
  once, to nearest even, when it is written; a u8 is a 32-bit integer.
- Bytes pass unpack and pack as bytes. Pack makes 255 of what does not fit, so a u8 output that
  may be over 255 or negative gets a step `& 255`; a comparison's and a mask's needs none.
- Outputs have one shape. One that is not whole pages of its storage goes through a `scratch`
  storage and a write; the neighbours in its pages stay. An output may be the view of an input;
  a write that adds is such a map.
- At most eight values are held at once. Where a program needs more, an input is given up and read again before its next
  use (`Expr::lower`); one whose own values are more than eight is refused.
- `pow`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `erfinv`, `lgamma`, `digamma`, integer
  division and `gcd` need a register of their own: with eight values held the planner refuses.

- `silu_short`, `gelu_short`, `gelu_tanh_short` and the gradients `silu_grad_short`,
  `gelu_grad_short` and `gelu_tanh_grad_short` (a gradient times the derivative at a value) are
  right to 2^-11, for values that come from bf16 and go to bf16; the face takes them there and
  the full functions elsewhere, unless a compiled graph [tells
  it](graphs.md#maps-joined) that an fp32 result ends in a bf16. 2 x 1,024 x 5,120 elements on one card at HiFi2 take 0.12 ms for
  gelu, 0.11 for silu, 0.17 for gelu's backward and 0.15 for silu's (by the full functions 0.75
  for gelu by way of `erfc`, 0.72 and 1.2 for the two backwards). 128 x 256 x 1,024 elements of
  the tanh form take 0.37 ms, the time of a copy of them, and 0.55 for its backward (by the full
  functions 0.54 and 1.3). They are recorded in the replay buffer, an instruction a cycle, and
  round to bf16 themselves where their result is only an output, so no rounding step follows.
  At HiFi4 (`numerics(fidelity=)`) no call takes a short form; the norms and products that end
  with silu or gelu then make it as a map after them.
- `tanh_short`, `sigmoid_short` and `exp_short` are right to 2^-12 and one step is c f(b x), b a
  number and c a number or a register: the planner takes the products before and after into the
  step (`factors`). A product or a sum with a product, of a short form's result, writes its bf16
  itself (`halved`). tanh is t N(t^2) / D(t^2), t = |b x| no larger than 5, N and D of degree 2.
  exp is 2^n times a cubic, y = b x / log 2 cut at -127 and 128 where it is 0 and inf; sigmoid is
  1 / (1 + 2^-y) in the same code. A result below 2^-126 (1 + 2^-15) may be 0, which of tanh in
  bf16 is only the least normal number's: 1 / D comes out as 1 - 2^-16 for D = 1. Where f or b x
  is 0 for being that small, so is c f(b x). Softplus, mish, logsigmoid and glu and the gradients
  of all but mish are made of them: log1p(e) / e, e = exp(-|x|), is a polynomial of degree 4. The
  gradient of mish keeps the full functions: near its zero at -1.19 the short ones would be 7
  places off.
  A reduction's own program holds these three (`basic_step`), so compiled, a sum of them is one
  command.
  2 x 1,024 x 8,192 elements in bf16 on one card, microseconds, by the full functions and now:

  | | full | short | | full | short |
  |---|---|---|---|---|---|
  | tanh | 268 | 206 | glu | 577 | 318 |
  | sigmoid | 503 | 180 | softplus, backward | 791 | 320 |
  | exp | 260 | 202 | logsigmoid, backward | 632 | 319 |
  | softplus | 1168 | 506 | h tanh(g), a formula | 353 | 300 |
  | mish | 942 | 595 | h sigmoid(g), a formula | 577 | 318 |
  | logsigmoid | 828 | 507 | 4 tanh(g / 4) sigmoid(g) 25 tanh(h / 25) | 1091 | 441 |
- `gelu_short` is x/2 + |x|/2 - |x| 2^-p, p the polynomial of degree 8 in |x| that is -log2 of the
  normal distribution below -|x|: no reciprocal, no branch, two passes (the polynomial into a
  spare register, then the rest). `gelu_grad_short` is built the same way, with 1 - |x| / t0 as a
  factor of the derivative, t0 = 0.75179 where it is 0, so that it stays relatively right there.
  `silu_short`, `silu_grad_short` and the two of the tanh form take one exponential and one
  reciprocal. With t = |x| and e = exp(-t), `silu_grad_short` is e (1 - t + e) / (1 + e)^2, or 1
  less that; the tanh form is x/2 + |x|/2 - t e / (1 + e) with e = exp(-V), V = t (w0 + k3 t^2),
  and its derivative e (1 + e - 3 V + 2 w0 t) / (1 + e)^2, or 1 less that. The two gradients take
  e to 2^-18 so that the difference at their zero holds.

`turn_pairs` turns each pair of columns (re, im) of the last dim to (-im, re), the second half
of a rotary embedding over pairs: `x cos + turn_pairs(x) sin` is one command where diffusers'
`apply_rotary_emb` makes some eight. The vector unit holds the even and the odd columns of four
rows in vectors of their own, so a turn is two loads, a negation and two stores. The result lies
as its values do, so the program turns none of its operands' orders into it. Flux's query of one
image (1 x 4,608 x 24 x 128, bf16) takes 0.24 ms on one card, where the operators alone take 3.4.

`turn_halves` turns (a, b), the halves of the last dim, to (-b, a). In an expression it is no
operation of its own: the turn goes down to the inputs, each read a second time from the page half
a row away (`Step::b` of an input), and `neg_first` negates the first half (`Expr::swapped`). Unpack
finds both pages in the same batch, so nothing more is read from DRAM. For that a row's pages lie
side by side in one batch and in one core's share (`MapHead::row`), as they do for heads side by
side and apart; the result lies as its values do. It holds for halves of whole tiles in at most 16
pages a row (`halves_together`). Else the bridge exchanges the halves of what is turned by copies
first and finds the first half by its columns' numbers (`Bridge::map_halves_apart`): right for any
even width,
at some 16 times the time. A row is never split over cards. `x c + turned(x) s` for 2 x 4,396 x 24
heads of 128 in bf16, in microseconds on one card: 411 as halves with heads side by side, 666 with heads
apart, where no core meets a cosine twice, 355 as pairs, 6,489 for 32 heads of 96, and 7,779 for torch's
operators on the first.

One build runs every program: math reads the steps from the block, page by page. A step is a
loop over the 32 vectors of a tile, so reading it costs little beside running it. The code of a
rare step is in an overlay: the planner marks such a program (`kRareCode`), mover A loads the
overlay once compute has the block, and math calls it for that step alone, so a program may mix
rare steps with any others. Only those of the two overlays do not mix: the planner refuses such a
program, and maps that would be one are not joined. Which steps are rare was counted over some twenty models and training
steps; `erfc` (GELU in fp32), `expm1` (a fused AdamW), `tanh`, `sin` and `cos` are not. The
commonest ones (add, subtract, multiply, copy, the rounding to bf16) are recorded in the
vector unit's replay buffer, which takes them at an instruction a cycle.

A program may draw random numbers (`Draw`): an element's is Threefry-2x32 of its place in the
whole output, made in the vector unit, so a dropout is one command that reads its operand and
writes the result, and the mask where one is asked for. Which counter and which of its words an
element has is written at `Draw` (bridge/expr.hpp), and does not depend on where it lies or on
how many cards there are.

A dropout's draw gives each word to two elements (`Draw::shares`): element n of the output, its
last dim counted up to a multiple of 32, has the counter 8 (n >> 5) + (n >> 1 & 7) from the draw's
first and its word n & 1, the word's halves changing places where n & 16. It is kept where
(word >> 8) 2^-24 < 1 - p, 24 bits deciding. The first 8 bits that decide one element of a word
are the last 8 of the other's, so the two are as good as independent: over 1.2 x 10^8 pairs at
p = 0.001, 5 x 10^7 at 0.1 and 2.5 x 10^7 at 0.5 both are dropped as often as p^2 says, within
1.4 sigma. In a tile the two lie in its left and right half, so one counter serves four vectors.

- A uniform draw that only a comparison with a number reads is one step with it (`kDrawBelow`):
  the word's bits are compared as an integer. Nothing is NaN there, and no float is made.
- `where(draw < 1 - p, x s, 0)` over shared words is one step (`kDropout`), the rounding to bf16 in
  it: half a unit is added and the rest cut off, so a tie goes away from 0.
- What follows the words of a counter is recorded at the first and replayed. So are, but in a
  dropout, the four rounds that Threefry has twice: the replay buffer gives the vector unit its
  instructions faster than the CPU does (`uniform_` by a fifth).

A normal number is Box-Muller of a counter's two words. Where the two of a pair lie side by side,
the radius is made once. For a bf16 result (`Draw::halves`) the functions are shorter: -2 log u by
a polynomial of degree 3, its root by a guess from the bits and one step, sine and cosine by
polynomials of degree 2 with no case apart. Against float64, 5 x 10^7 numbers: at most 0.85 of a bf16's
last place (0.66 beyond |x| = 4; rounding alone is 0.5), 11 % differ from the exact number rounded,
the variance is 1.00004 and the fourth moment 2.9993 (of the exact numbers 0.9998 and 2.9983), and
beyond 3, 4 and 5 lie 131,386, 2,961 and 27 (131,691, 2,943 and 27). An fp32 result has the full functions.

Microseconds a call in a row on one card, 4,096 x 1,024 elements, before and now: dropout of bf16
152 and 57, of fp32 146 and 108, of a turned view of bf16 201 and 148; `bernoulli_` 128 and 75,
`uniform_` 74 and 60, `normal_` of bf16 195 and 89, of fp32 200 and 162.

How it runs: mover A reads the inputs of up to 16 pages. An input whose pages are the output's pages
is read as it lies, and any other view is composed by the walk of a move, copied by the pack CPU.
One element is read once, beside the first batch's pages; mover A leaves it in the block as the bits
a register has, and math loads it as it does a number of the program. Then unpack, math and pack
take the pages one by one while mover A reads the next batch, and mover B writes the last one.
Programs with more than four registers use the registers as one bank, others as two.

An input of the output's elements in the same order but in the other layout, as a mask in tiles made
into 32-bit integers, is first laid as the output by the blocks of a move (`laid_as`), unless it is
at most a page a core of wide tiles: there composing is quicker.

A batch is 4 pages where a core has at most 12 pages, and where a step is a function or a
quotient and it has at most 64: the first write then starts while the rest is read, and the
steps start sooner (1,024 x 1,280 gelu 26 to 20 us on one card, 4,096 x 1,280 77 to 61). With
many pages a core the batch stays 16: a column of cores whose writes are served slowly falls
behind with fewer under way (16,384 x 1,280 gelu 241 us with 16, 400 with 4).

A product of 64 x 256 rows by 256 is stored as 16,384 x 256 and seen as 64 x 256 x 256: where both heights are
multiples of 32 these are the same tiles in the same order, and count as such (`pages_from`),
also for what is made of them (`stored_as`).

An operand one page of which comes out of more source pages than a core holds (a dense integer matrix turned, beside
one that is not) is laid in order first, by blocks (`turned_as`): 6.2 ms before, 0.34 now.

A view whose tiles are whole pages of its storage, but not in a row, is read as it lies too,
with a jump at each row of tiles and each matrix (`Jumps`, map/map_abi.h): a half of a `chunk`, a
`narrow`, a `split` or a `select` that begins on a bound of 32 in the last two dimensions, a flat
tensor's rows taken as matrices, and a head split, turned or not, whose width is whole tiles.
Such a view does not turn the result after its own order, so the result lies in tiles. A matrix
that all matrices take is read so too, again for each, unless a core's part reads its pages more
than once: then they are composed once and kept. In microseconds on one card, before and now:
`gelu` of a half of 1 x 1024 x 10240 took 125 and takes 61, the dense one's time; `neg` of half
the heads of 2 x 8 x 1024 x 128 split from a projection, 160 and 20. A view that is written is
still made elsewhere and moved.

A map of one bf16 input runs at a copy's speed, the DRAM's, while its math takes some 55 cycles
a vector of 32 elements or less, about 40 recorded instructions: 128 x 256 x 1,024 elements copy
in 0.37 ms on one card, `gelu_short`'s 41 instructions take 0.36 and eight joined adds and
products (4.8 cycles each, the raise and the rounding beside them) 0.39.

A row that every line of a matrix takes (a bias, an image's shift for each of its tokens) is not
composed. Mover A keeps the pages it lies in, in the L1 the batches leave free, and says where the
32 elements of each output page begin; unpack brings them from there, and the vector unit spreads
them over the 32 lines (`map/spread.hpp`): it loads four lines into each of four of its registers and
transposes these, which makes four equal lines of one. This holds where a tile's 32 elements lie
together (`is_row`, plan/map.hpp): rows of a multiple of 32 elements, or a single one, in either
layout. In microseconds on one card, composed before and spread now: a [16, 1, 384] added to
[16, 64, 384] in bf16 27 and 14, a [4, 1, 5120] to [4, 1024, 5120] in bf16 391 and 260, in fp32 864
and 446; a single row added to 20,480 pages and more of fp32 takes 2 % longer than composed.

Another composed input whose pages come again (a weight for each row, a channel's statistic in
every line of an image) is composed once a core and kept in the same way, up to 256 pages. A kept
page is overwritten only when no batch under way reads it. A product and the sum that alone reads
it are one step, rounded once.

Pages may come again in several ways at once, a rotary embedding's cosines for each head and for
each batch. The planner keeps by the one that saves most of a core's own share (`repeat_of`,
plan/map.hpp): of 2 x 4,396 x 24 heads of 128 side by side a core then composes some 12 pages of
the cosines and not all its 220. In microseconds on one card, before and now: `x c` 446 and 363,
`x c + x s` as one formula 805 and 330, where `-x` takes 277.

A row that has to be composed has as many different pages as the output has tile columns, and a
core that takes whole tile rows would compose each of them for one use. So where it is quicker by
the same estimate as a reduction's, a core takes a band: some neighbouring tile columns of many
tile rows (`band_of`, plan/map.hpp).

### Where the results differ from float64

`python tests/kernels/test_map.py --ops` prints the largest error of each operation, in units
of 2^-24 of the result, on about 16,000 values an operand type that include the special ones.

| Operations | Bound | Largest seen |
|---|---:|---:|
| add, sub, mul | 2 | 1.0 |
| rem, fmod | 2 | 1.0 |
| div, sqrt, rsqrt, recip | 4 | 2.8 |
| exp, exp2, expm1, log, log2, log10, log1p | 16 | 2.3 |
| pow | 32 | 8.1 |
| atan2, sin, cos, tan, asin, acos, atan | 32 | 3.4 |
| sinh, cosh, tanh, asinh, acosh, atanh | 32 | 3.1 |
| erf, erfc, erfinv | 32 | 5.0 |
| lgamma, digamma (absolute below 1) | 64 | 28.5 |
| min, max, neg, abs, sign, floor, ceil, trunc, round, comparisons, all on integers | 0 | 0 |

- A subnormal operand or result may be taken as 0. A NaN has the sign and payload the hardware
  gives it. The product of 0 and a negative number is 0, not -0.
- `sin`, `cos` and `tan` hold the bound for |x| < 2^19. Up to 2^22 the absolute error of `sin`
  and `cos` is below 60 units; from there on all three give NaN.
- `rem` and `fmod` give 0 where the quotient is 2^34 or more.
- An integer divided by 0 has no defined value. A shift by less than 0 or more than 31 gives 0,
  to the right the sign's bits.

## A product

`nn::Product` (`contract/product.h`) is `out[i, j] = sum over k of a[i, k] b[k, j] + bias[j] +
plus[i, j]`, the last two where they are given. A convolution is the same product: k runs over
taps and channels, and a's rows for a tap are other rows of its storage, which the movers gather
by a table the planner made. No line of the kernels asks which of the two it runs. An operand the
movers cannot read this way is copied by a move first.

Many matrices of few rows would lie dense, and a product works in tiles. By one matrix b all their rows are one matrix:
the bridge gives the planner `[8 n, c]` for `[n, 8, c]` (`Bridge::folds`), the result is made so, in tiles, and seen as it
was asked for, and what reads it finds full tiles. x's gradient is such a product too, and the weight's one of all rows.
One card, bf16, us before and after: 8,192 x 8 x 1,280 to 320 4,826 and 1,505, 2,048 x 8 x 640 to 640 934 and 250,
512 x 7 x 7 x 64 to 64 187 and 47, 256 x 1 x 4,096 to 1,024 625 and 64. Where two cards part the rows each folds its own
and the result lies dense. Matrices with a b each stay as they are.

- Cores that need the same chunks of a or of b are a group: each chunk is read or made once and
  cast to the others. The planner cuts the work by an estimate of the time (`plan/contract.hpp`).
  Every cut of the cores has a floor, what no blocks of it are shorter than; the cuts are tried
  by it, so the best comes first and most are never opened. Inside a cut of the cores every cut into
  blocks meets one bound after another, each closer and dearer (`least_of`): of some 8,000 for a
  product about 240 are laid out in L1. A bound only leaves out what cannot win, so a closer one changes no plan: the
  last of them is the estimate itself with any places for chunks (`estimate`, `least`), and sizes of a chunk of which not
  even one line by one column fits are not tried at all. A new shape is planned once, and where its views begin is no part
  of the shape. A gathered bf16 operand is weighed in up to three forms: first the one where compute selects the rows,
  which is soon done and tells how short the other has to be. A convolution takes some 2 to 30 ms.
  ([A new shape](#a-new-shape-of-a-large-image) says what a large image takes.) For shapes a fit has not seen, the cut
  taken is about 4 % slower than the best of a dozen measured, half of them under 1.2 %.
- The estimate's prices (`Costs`) are fitted to the cards' own times of some 11,000 plans of 870 products, from 64 to
  8,192 rows, columns and channels. What they say of a product: a chunk begins with 1,170 cycles; where a block's side is
  odd, the subblocks have two shapes or four, and the units are set anew for each in every chunk, 170 cycles a time; cores
  that share sums stop for them between two blocks, and for longer the more they are; and a byte costs a fifth more
  where all cores read for themselves. A product with gathered rows keeps the prices that its form was fitted with
  (`Costs::gathering`): its makers wait where a product's movers do not.
- A product stands anywhere on the grid. Its plan is for a rectangle from core 0 on; the command's place, which
  the queue gives (queue.md), is where that rectangle begins, and a core does what the one of its number from
  there on would do (`from_place`). Only the addresses of other cores know the place, so a result has the same
  bits everywhere: `tests/queue/places_in_torch.py`. One whose operand is gathered stays at core 0.
- The planner takes a cut that leaves room for the same product beside it where that costs less than meeting the
  last command's cores again (`in_a_row`): 256 x 256 by 256 goes to 4 x 8 cores and not to 8 x 8. For a single call
  the larger rectangle would do; behind other calls it is the slower one. From some 18 us on it makes no difference.
- The tiles of a bias, one more channel times ones, are made in every core by mover B, or by mover A where B
  casts an operand there and A does not (`bias_by_a`): they take a mover 3 to 5 us, and all cores of a row waited so
  much longer for the weight. 2 x 1,024 x 1,280 to 1,280 went from 62.4 us to 57.7 with that.
- **A part is sent on where a column of DRAM parts a row** (`Product::relays`, `each_cast`). A broadcast covers one
  rectangle, so a row of 12 cores needs two, both from the caster at the row's end, on the links that also bring the
  DRAM's tiles to it. With a relay the caster sends to its own rectangle alone, and the core there that lies before the
  other one sends the part on, from where it arrived. The place of a part is told free only when it has left that core
  too (`Receiver::passed`). The relaying core's mover waits for nothing but the part and the NoC, so no circle closes: a
  part is sent only when every core has freed its place. 160 tiles are at all cores of ten rows after 14.8 us, not 27.5,
  by a program that does only this. In a product less is left of it: 2 x 1,024 x 1,280 to 1,280 went from 56.5 us to 54.0.
- The planner chooses the cut without it, then marks it where the casts take less time with it. A product
  with eight places for an operand is not marked: some of those took a tenth longer in a row of calls, though not alone;
  why is not known. Of 53 marked products drawn at random 27 were over 1 % faster, by up to 11 %, and 9 over 1 %
  slower, by up to 2.7 %. One that waits for the matrix unit gains nothing: 2 x 4,096 x 2,560 to 640 takes 161 us, not
  159. A product without a relay pays 0.1 to 0.3 us for the question whether it has one.
- Where a card's DRAM lies cuts a row's broadcast in two (`Product::panels`), and which columns those are
  differs from card to card: a plan made with other columns can lay a rectangle the other way round.
- Bands of columns begin with different blocks of the result (`Seat::first_block`): with blocks one tile
  wide all bands would write to the same bank at the same time.
- **Where a product has one row of tiles, a core's own b is read ahead** (`owns_b`, `Command::early`): both movers ask for
  it while the commands before go on, as much as its places hold. a is mostly the last result, b a weight that nobody
  writes. A product that nothing goes before must not do it: its a would wait behind all of b, and it took up to 17 %
  longer. So each mover looks once first (`nn::has_left`), and then asks for both in turns. For a b of under 256 tiles that
  look costs more than it saves: 32 x 256 by 256 took 0.8 us longer.
- **One row of tiles by a weight of over 1.2 MB is cut by a rule** (`cut_of_row`), not by the estimate, which does not
  know that b is there before the command begins. The cell is 6 x 10 cores, or 6 x 8 on a linked card, and the channels go
  in 1, 2 or half the cell's rows of parts, whichever is nearest to 2.5 sqrt(channels / columns). The constants are of 98
  timed products. With a map between every two products, 36 cases of 32 x 512 to 32 x 14,336 take 2.7 % less time than
  without the rule and the early read: 1,088 to 1,568 and back in bf16 37.4 us, not 44.7. Some lose, 1,888 to 4,384 and
  back in bfp8 the most: 79.4 us, not 75.2.
- Cores that share neither a's nor b's chunks begin at different channels (`Seat::first_group`).
  An image of 256 channels is eight tiles wide and the card has eight banks, so a channel's tiles
  all lie in one bank: 110 cores that go through the channels in step read one bank at a time.
  Groups of cores that each read b for themselves (`share_x` x `share_y`) take a 3 x 3 convolution
  of 256 to 128 channels at 1024 x 1024 from 21 ms to 9; the estimate counts the banks.
- bf16 is multiplied by the matrix unit at HiFi2, or as `numerics(fidelity=)` says; fp32 by the
  vector unit.
- The unit's phases (`phases_of`): the 1st takes 5 bits of the factor in SrcA, which is b, and 7 of that in SrcB; the
  2nd SrcA's low bits; the 3rd and 4th the same with SrcB's last. A bfp4 b has no low bits: it takes the 1st alone up to
  HiFi2, the 1st and 3rd above it, and the sums are the same to the bit. A column of ones, whose sums have all bits of a,
  takes these two at any fidelity. In a flipped product a bf16 a lies in SrcA: it keeps its phases.
  Only convolutions at HiFi2 are flipped, by how the weight's copy is laid (`weight_bits`) and never by an estimate. At
  LoFi b is always in SrcA.
- The unit is set up for two phases, and `set_phases` (`contract/phases.hpp`) then writes how often its loop goes round
  and, for the 1st and 3rd, how far the phase moves. One set-up in place of one for each fidelity: 2,304 bytes of L1.
- In one phase unpack decides: 16 cycles for each tile it brings. Each product of a subblock needs a new one of one
  operand, each line one of the other, so a 2 x 2 subblock takes 24 cycles a product, one of 1 x 4 takes 20, and two phases
  take 32 in any. The least for a subblock is 56 cycles, 70 in two phases (`plan::step_of`). Fitted to the times of
  138 plans at the clock measured beside them, where the estimate is then off by 7 % (rms), on average by nothing.
- A product waits until its cores are free (`KM_FLAG_EXCLUSIVE`): they write to one another.
- A convolution's weight is multiplied as tiles, a tap after the other. The bridge keeps that copy
  with the weight until the weight is written. The input's gradient takes the same tiles, each turned, for
  its channels are exchanged: a second kept copy, made of the first by one move of whole tiles. The taps are
  turned round by the view of it, whose steps go backwards.
- A grouped convolution with few channels a group takes several groups as one of whole tiles of channels
  (`Bridge::Joined`): 32 groups of a depthwise one. The kept copy of the weight has zeros between them, so the image is
  read where it lies; a group for itself needs its channels copied to a tile of their own. Where the tiles of zeros are
  many, the groups stay apart. In fp32 an inf or a NaN times those zeros is NaN in the other groups of its 32 channels;
  the matrix unit makes 0 of them. What lies beside the last channels in their tile may be a NaN too: where they end
  inside it (`Product::ends_at`, the last run alone), the vector unit makes those columns 0 before it multiplies.

  | Depthwise 3 x 3, bf16, one P150A, us a call | Each group for itself | 32 groups as one |
  |---|---|---|
  | 1 x 320 x 16 x 16 | 232 | 19 |
  | 1 x 320 x 64 x 64 | 1,422 | 53 |
  | 1 x 320 x 256 x 256 | 24,015 | 484 |
  | 1 x 1280 x 32 x 32 | 1,837 | 57 |
  | 16 x 64 x 64 x 64 | 4,239 | 97 |
- `clear` zeroes, after the load and behind a class that had their place, the words the cores write to one another.

Microseconds of a call in a chain of the same, bf16, HiFi2, with a bias, one P150A. "Products" is the time of the
tile products alone on 120 cores, "DRAM" that of every operand read once and the result written, at
495.6 GB/s; "before" is the kernel this one replaced, in which both operands were cast to whole rows and
columns of the grid. (`tests/kernels/contract_times.py` measures single plans.)

| Linear, batch x rows x inputs to outputs | Products | DRAM | Before | Now |
|---|---:|---:|---:|---:|
| 1 x 1,024 x 1,024 to 1,024 | 6 | 13 | 42 | 30 |
| 1 x 4,096 x 4,096 to 4,096 | 414 | 203 | 692 | 804 |
| 2 x 77 x 2,048 to 1,280 | 3 | 13 | 42 | 30 |
| 1 x 1,024 x 1,280 to 1,280 | 10 | 17 | - | 45 |
| 2 x 1,024 x 1,280 to 1,280 | 20 | 28 | 72 | 55 |
| 2 x 1,024 x 1,280 to 10,240 | 162 | 148 | 421 | 264 |
| 2 x 1,024 x 5,120 to 1,280 | 81 | 79 | 204 | 148 |
| 2 x 4,096 x 640 to 5,120 | 162 | 204 | 569 | 293 |
| 2 x 4,096 x 2,560 to 640 | 81 | 112 | 303 | 165 |

| Convolution, inputs to outputs, images | Products | DRAM | Before | Now |
|---|---:|---:|---:|---:|
| 1 x 1, 1,920 to 640, 2 of 64 x 64 | 61 | 90 | 229 | 146 |
| 3 x 3, 1,280 to 1,280, 2 of 32 x 32 | 182 | 81 | 405 | 353 |
| 3 x 3, 640 to 640, 2 of 64 x 64 | 182 | 57 | 387 | 356 |
| 3 x 3, 320 to 320, 2 of 128 x 128 | 182 | 88 | 341 | 395 |
| 3 x 3, 512 to 512, 1 of 128 x 128 | 233 | 77 | 495 | 567 |
| 3 x 3, 256 to 256, 1 of 512 x 512 | 932 | 544 | 2,824 | 2,964 |
| 3 x 3, 256 to 128, 1 of 1,024 x 1,024 | 1,864 | 1,626 | 8,938 | 9,129 |
| 3 x 3, 128 to 128, 1 of 1,024 x 1,024 | 932 | 1,084 | 3,807 | 4,930 |

Where the time goes (`docs/measure/cores.py`), as shares of the whole command, the mean of the cores for
the matrix unit, a core that ends in the middle for what its math CPU waits for:

| Shape | Matrix unit | Waits for a | Waits for b |
|---|---:|---:|---:|
| 2 x 1,024 x 1,280 to 10,240 | 0.61 | 0.10 | 0.02 |
| 2 x 4,096 x 640 to 5,120 | 0.58 | 0.22 | 0.03 |
| 3 x 3, 1,280 to 1,280, 32 x 32 | 0.56 | 0.13 | 0.18 |
| 3 x 3, 640 to 640, 64 x 64 | 0.49 | 0.25 | 0.07 |
| 3 x 3, 320 to 320, 128 x 128 | 0.43 | 0.32 | 0.06 |
| 3 x 3, 256 to 256, 512 x 512 | 0.35 | 0.16 | 0.27 |
| 3 x 3, 128 to 128, 1,024 x 1,024 | 0.28 | 0.11 | 0.39 |

The rest is a chunk's start, sums loaded and packed, the first chunk and the last page. The convolutions
of large images wait for the DRAM: a 3 x 3 convolution meets three lines of the image, a core's block of
9 to 15 tile rows is a part of one line, and so the lines above and below are read for it alone. The image is
read 3.1 to 3.5 times, and the weights once for every group of cores that share them.

### A new shape of a large image

The tile rows of an image's result are mostly alike: those of one line are as those some lines before, and those of an image
as the image's before, with source rows that lie some tiles on. `Copies` (`plan/source.hpp`) finds from the sizes alone for
which tile rows that is so (`find_lines`, `find_images`) and goes through the others only: one period of lines and what is
near an edge, 48 tile rows of 675,840 for ten images of 1,408 x 1,536. What the planner asks is then told of these:

- How many source rows the chunks of a block read on average (`read`), for all heights of a block at once: a source row
  that was met last g tile rows before is read anew by the min(g, height) blocks that begin in between (`count_reads`).
- The most of them that one chunk holds (`need`, `picks`), which the layout asks for: over the places of a block that differ.
- The table. Blocks that are alike have one part. Where a table is over 1 MB and that makes it less than half as long,
  each part is there once behind an index (`Product::indexed`): 8 bytes a block, the part's first page and how many tiles
  its source rows lie on. The mover reads the entry to where the part will lie, then the part, and adds the tiles to each
  row it reads (`Gather::read_row`). Compute reads only runs and patterns, which are the same. 675 MB became under 3.

An image whose lines do not fill whole tiles has a period of up to 32 lines, and with a dimension more one for each place in it:
4 x 2,048 x 2,048 to a transposed convolution's 2,047 a line are 9,216 tile rows of 64 taps and as many different parts, and
take about a second.

### Rows of an image that compute selects

A tile of a convolution's a is 32 rows, each of some tile of the image. Where the taps' rows lie apart, at a stride
above all, a mover makes it by up to 32 copies in L1 for each half of a line, and compute waits for it. The other way
(`Product::selects`, `Multiplier::select`) leaves that to the matrix unit: `T = sum of P_s X_s`, X_s a tile of
the image as it lies and P_s zeros and ones, a one where a row of T is a row of X_s.

- The movers bring whole tiles only, to each core for itself: no chunk of a is cast, and each core has the
  words of the table and the patterns P of its blocks (`Copies::parts_of_picks`). The patterns are bfp4 tiles of 576
  bytes; at a stride of 2 a few of them serve all tiles of a block.
- P goes in SrcB, whose phases take the fewer bits, and X in SrcA, so at HiFi2 every value of the image arrives as it is.
  The error against float64 is that of the other way.
- An inf or a NaN stays in its row, for the matrix unit makes 0 of 0 times either: no other pixel is touched. Seen on a
  card with products of bf16 at HiFi2, HiFi3 and HiFi4, the zeros in the first factor and in the second: rows of zeros
  times inf, -inf and NaN gave 0, and with a single one among the zeros they gave the number it meets, 2. One times inf
  is inf there, and one times NaN is inf too, not NaN.
- The planner estimates both ways and takes the shorter. Selecting costs compute's time, so wide images at a stride of 1,
  where compute is what is waited for, go the older way. It is for bf16 on the matrix unit and one matrix of b.
- Movers that make tiles of rows hold up b, which they bring too: at a stride of 2 the time is near the sum of their work
  and the DRAM's. So the estimate adds a share of the DRAM's time for every copy a tile takes (`Costs::behind`), fitted
  to which of its plans were the shortest for 68 convolutions.
- It is a part of the product and not one loaded when it is needed: with the product around it such a part would be larger
  than the largest there is, and take about 33 KB of every core for the 3 to 4 it takes so.

Microseconds of a call in a row, bf16, HiFi2, with a bias, one P150A:

| Convolution, images, side, inputs to outputs | Copies in L1 | As planned now |
|---|---:|---:|
| 3 x 3, stride 2, 16 of 64, 64 to 64 | 161 | 54 |
| 3 x 3, stride 2, 16 of 128, 64 to 64 | 466 | 169 |
| 3 x 3, stride 2, 1 of 64, 320 to 320 | 93 | 56 |
| 3 x 3, stride 2, 1 of 256, 320 to 320 | 956 | 307 |
| 3 x 3, stride 2, 2 of 128, 640 to 640 | 1,058 | 540 |
| 3 x 3, stride 2, 1 of 32, 1,280 to 1,280 (copies) | 186 | 163 |
| 3 x 3, stride 2, 1 of 64, 1,280 to 1,280 (copies) | 418 | 340 |
| 7 x 7, stride 2, 32 of 224, 3 to 64 | 8,149 | 1,819 |
| 3 x 3, stride 1, 16 of 64, 64 to 64 | 127 | 85 |
| 3 x 3, stride 1, 128 of 32, 64 to 64 | 174 | 127 |
| 3 x 3, stride 1, 1 of 64, 320 to 320 (copies) | 92 | 92 |

### The gradient of a convolution's weight

`nn::plan::plan_conv_weight_grad`: for each tap t the matrix `G^T X_t`, of the result's gradient G and the image X
shifted by the tap, summed over all pixels. It is one product: its rows are the outputs, its columns the taps of
each input channel side by side (`Product::fan`), and k runs over the pixels, 32 a tile. G lies in tiles as it
is and compute turns them. The tiles of X are b, and here b is the operand the movers gather.

- A core has some tiles of the outputs, some columns and a share of the pixels, and adds its sums up with the
  cores that have the other shares. The rows of X that two taps meet are mostly the same ones, and so
  are those of two chunks one below the other. So each mover that makes chunks walks down pixels of its own, side
  by side, and keeps the rows that its next chunk needs too (`walked`, `Copies::parts_of_walks`): the
  image is read about once for each band of columns.
- A run of rows may go on from one source tile row into the next. In a walk the next one need not lie behind it, for it
  takes the place of a row that is done with; the table then cuts the run.
- With a stride of 1 a side of a tile takes two or three copies in L1, with a stride of 2 one for each of its 32
  rows, and the makers are what the command waits for. So here too compute may select the rows
  ("Rows of an image that compute selects"): a tile of b is the tile that the forward's a has for that tap. Each core
  brings the source tiles of its chunk and, behind them in the same place of L1, the chunk's own part of the table, so no
  part is written over while math reads it. A chunk that serves all blocks is selected once.
- Images whose pixels do not fill their last tile leave anything in G's other rows. Where the movers make b, the caster
  makes those rows zero, about 800 cycles a tile, and all cores wait for it. Where compute selects, b's rows that would
  meet them are zeros, and the matrix unit makes 0 of zero times anything: G comes as it lies. For 128 images of 4 x 4
  and 512 channels that is 239 us and not 359.
- The estimates of the older way fall short by a third or so. Compute selects where its own is less than 1.25 times the
  other: over 84 shapes, 50 of them drawn at random, 1 % longer on average than the shorter of the two.
- The result is a matrix [O, C] for each tap, in tiles. Groups of few channels are computed as one, as in the forward
  (`groups_as_one`); of the result only each group's own part is taken, so this holds for fp32 too.
- `Gather::make_tiles` is compiled once for each operand. Its inner loop is most of a stride 2: one loop for both,
  with a step that is no constant, made the forward of 1 x 256 x 256 x 320 at stride 2 take 1,040 us for 960.

Microseconds among many in a row, one P150A, bf16, HiFi2 (`python docs/measure/conv_gradients.py`): the weight's
gradient alone, the same asked in float32 as under autocast, the gradients of image, weight and bias together, and
the forward. As many outputs as input channels. An image of 256 x 256 takes up to a tenth more or less by where it lies
in the DRAM.

| Images, side, channels, kernel, stride | Weight | In float32 | All three | Forward |
|---|---:|---:|---:|---:|
| 1, 16, 320, 3, 1 | 27 | 32 | 57 | 26 |
| 1, 64, 320, 3, 1 | 109 | 112 | 209 | 87 |
| 1, 256, 320, 3, 1 | 993 | 997 | 1,970 | 887 |
| 1, 8, 1280, 3, 1 | 102 | 197 | 206 | 102 |
| 1, 32, 1280, 3, 1 | 240 | 276 | 455 | 214 |
| 16, 16, 64, 3, 1 | 29 | 29 | 63 | 27 |
| 16, 64, 64, 3, 1 | 138 | 138 | 248 | 86 |
| 1, 64, 320, 3, 2 | 63 | 67 | 156 | 47 |
| 16, 64, 64, 3, 2 | 76 | 76 | 207 | 54 |
| 1, 64, 320, 1, 1 | 30 | 32 | 65 | 23 |
| 1, 8, 1280, 1, 1 | 29 | 29 | 57 | 19 |

### A product that adds a tensor

`out = a b + bias + plus` is one call: a residual's `x + h` costs neither the write of h nor the
two reads and the write of a map. `plus` has the result's shape and is bf16 or fp32.

- Mover B reads the tiles of `plus` that its core sums, while the block's chunks come: all but the last
  `Product::ahead` chunks have some. Asked for at once they hold up the chunks (up to 31 us a call);
  with `ahead` of 0, 1 or 2 the times are within 8 us of each other.
- Compute adds them to the finished sums in L1, in fp32, before the result is rounded. So the
  result is rounded once, where a product and a map round twice: at HiFi2 the error against float64
  is 0.0029 of the result for 0.0032, at HiFi4 0.0017 for 0.0022.
- `plus` has to lie as the result does. Where it does not, the planner copies it first. Of 198 sums that 51 models
  make behind a product or a convolution, 182 are sooner as one call, the permuted ones among them, by up to 6 times.
- The result may be written over `plus`: a page of it is read by the core that later writes it.
- A product without `plus` takes what it took before.

Microseconds of a call in a chain, bf16, HiFi2, one P150A at 1,350 MHz, two images or batches where no
other number is given. "Alone" is the product without the sum.

| Shape | Alone | Product, then a map | One call | Saved |
|---|---:|---:|---:|---:|
| 1,024 x 1,280 to 1,280 | 72 | 120 | 80 | 39 |
| 1,024 x 5,120 to 1,280 | 159 | 206 | 161 | 45 |
| 4,096 x 640 to 640 | 71 | 162 | 105 | 57 |
| 4,096 x 2,560 to 640 | 170 | 271 | 192 | 79 |
| 3 x 3, 1,280 to 1,280, 32 x 32 | 352 | 398 | 359 | 39 |
| 3 x 3, 640 to 640, 64 x 64 | 373 | 465 | 369 | 96 |
| 3 x 3, 320 to 320, 128 x 128 | 465 | 648 | 478 | 170 |
| 3 x 3, 512 to 512, 1 of 128 x 128 | 605 | 755 | 631 | 124 |
| 3 x 3, 512 to 512, 1 of 256 x 256 | 2,343 | 2,899 | 2,604 | 295 |

What the math CPU waits for (`docs/measure/cores.py`), the mean of the cores as shares of the command,
without and with `plus`; "tokens" has the wait for `plus`, for sums and for the bias:

| Shape | Tokens | a | b |
|---|---:|---:|---:|
| 1,024 x 1,280 to 1,280 | 0.00, 0.10 | 0.15, 0.04 | 0.04, 0.14 |
| 1,024 x 5,120 to 1,280 | 0.05, 0.05 | 0.08, 0.08 | 0.06, 0.06 |
| 4,096 x 640 to 640 | 0.00, 0.16 | 0.52, 0.12 | 0.00, 0.02 |
| 4,096 x 2,560 to 640 | 0.07, 0.07 | 0.08, 0.12 | 0.12, 0.13 |
| 3 x 3, 1,280 to 1,280, 32 x 32 | 0.02, 0.02 | 0.12, 0.13 | 0.13, 0.15 |
| 3 x 3, 640 to 640, 64 x 64 | 0.02, 0.03 | 0.23, 0.13 | 0.08, 0.08 |
| 3 x 3, 320 to 320, 128 x 128 | 0.01, 0.02 | 0.28, 0.25 | 0.04, 0.05 |
| 3 x 3, 512 to 512, 1 of 128 x 128 | 0.03, 0.03 | 0.22, 0.23 | 0.17, 0.21 |
| 3 x 3, 512 to 512, 1 of 256 x 256 | 0.01, 0.01 | 0.08, 0.09 | 0.06, 0.10 |

Small products wait for `plus` itself: they have few chunks to read it beside. The last shape ends late
in the grid's top rows, with `plus` or without: with it the median core is done after 0.73 of the time.

#### A gate before the sum

`out = (a b + bias) g + plus`, g a row of bf16 of the result's width for all matrices or for each (`Product::scaled`):
the residual of a diffusion transformer. The factor is one more pass over the finished sums, in place in L1 and in fp32,
between the other cores' shares and `plus` (`Multiplier::scale`).

- Mover B brings the 32 factors of each of the block's columns before the block's `plus`, for each matrix that the block
  touches, and lays them out as four equal rows of a tile, eight columns to a tile, behind the sums
  (`Added::lay_scales`). So a vector of factors serves four rows of the sums' tile.
- Compute copies up to three tiles of the sums into Dst beside the tile that has their factors, and pack's vector unit
  multiplies them (`times_columns`), as it does for a product that ends with a formula.
- g has to lie dense, each row from a multiple of 32 elements on and all evenly apart; the planner copies any other.
  One that lies in tiles is kept beside its tensor as rows.
- The result is rounded once, where a product and `addcmul` round twice. Against float64, HiFi2, a and the weight normal
  and g too: 0.0033 of the result for 0.0035, with a bias 0.0029 for 0.0032.
- Where the product and a map are sooner by the estimates, as for a few tiles, the bridge takes these (`ends_sooner`).
  A g made anew for each call in tiles is priced with its copy.

Microseconds of a call in a row, bf16, HiFi2, one P150A, 2 x 4,396 rows. "The sum" is the one call without a gate:

| Shape, the weight's type | Alone | Product, then `addcmul` | The sum | With the gate |
|---|---:|---:|---:|---:|
| 3,072 to 3,072, bf16 | 786 | 1,301 | 831 | 884 |
| 3,072 to 3,072, bfp8 | 803 | 1,313 | 861 | 916 |
| 8,192 to 3,072, bf16 | 1,890 | 2,399 | 1,884 | 1,939 |
| 8,192 to 3,072, bfp8 | 1,780 | 2,295 | 1,843 | 1,895 |

### A product that ends its result

`out = f(a b + bias)`, f a formula of a result's own sum, is one call: neither the sums are written nor read again.
Nobody asks for it. While a graph is recorded the device holds its products back as it does its
[maps](graphs.md#maps-joined) (`HeldProduct`, `native/bridge/joined.hpp`); the longest part of the maps behind one that
is made of products alone ends it. Eager calls never do it.

- **The formula lies behind the `Product` in the command** (`contract/ends.h`): its scalars, then a map's steps, once for
  each result that half of Dst holds, on the registers they work on. So what pack runs is a walk over them, and a product
  without a formula is the command that it was. The planner's `formula_of` (`plan/ends.hpp`) makes it of a map's program.
- **Pack runs it on the tiles math has handed over**, while the matrix unit multiplies into the other half of Dst. Where
  all of k is one chunk (`straight` in `plan/contract.hpp`) the sums never go to L1; else the formula follows the last sum,
  between two blocks. The planner spreads this work too, so such a product may be cut otherwise. In cycles a tile
  (`cycles_of`): c tanh(b x), c sigmoid(b x) and c exp(b x) 1,100, silu 1,300, gelu 1,500, a product, a sum or a relu 200.
- **What it may have**: sums, products, a b + c, relu and the functions that are right to a bf16
  ([when a formula has those](../own_kernels.md#what-it-costs)), on four registers with the sums in them. The result is
  bf16. Anything else is a product and a map, and so is a product that something else reads: in training that is each
  whose backward needs it.
- Where the estimate says that a product and a map are sooner done, the bridge calls those (`plan::ends_sooner`).

**Of two sums**, `out = f(a b + bias, a gate + gate_bias)`: the two halves of one weight, as in GEGLU, or the two tensors of
a SwiGLU. A gate is a matrix as b, of its dtype. Its columns lie between b's (`Product::pairs`):
column 2 j of the sums is of b, 2 j + 1 of the gate, whose pages have an address of their own (`Twin`), so
that both sums of a result are in Dst together and one result is written. Which half is the gate is no matter: the
formula is planned both ways round.

Microseconds of a call in a row, bf16, HiFi2, one P150A at 1,350 MHz. "Two calls" is the product and a
map of f; "one call" the product that ends itself. "Alone" is the product without f.

| Batch x rows x inputs to outputs | Alone | gelu, two calls | One | silu, two | One | relu, two | One |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 x 1,024 x 1,280 to 5,120 | 163 | 297 | 163 | 290 | 171 | 309 | 162 |
| 32 x 197 x 768 to 3,072 | 204 | 455 | 251 | 441 | 237 | 481 | 203 |
| 1 x 4,096 x 1,152 to 4,608 | 247 | 467 | 281 | 458 | 246 | 492 | 247 |
| 2 x 1,024 x 1,280 to 10,240 | 266 | 509 | 307 | 497 | 308 | 534 | 269 |

Of two sums, to so many outputs, of twice as many columns. "Product" is the one that makes both sums
of one weight, "and a map" that and the map of both; "two products" makes them of two weights.

| Batch x rows x inputs to outputs, f | Product | And a map | Two products and a map | One call |
|---|---:|---:|---:|---:|
| 2 x 1,024 x 1,280 to 5,120, gelu | 266 | 491 | 548 | 314 |
| 2 x 4,096 x 640 to 2,560, gelu | 293 | 676 | 726 | 295 |
| 1 x 512 x 1,024 to 2,816, silu | 62 | 109 | 118 | 67 |
| 1 x 512 x 4,096 to 11,008, silu | 635 | 768 | 855 | 610 |
| 1 x 2,048 x 2,048 to 5,632, silu | 463 | 694 | 724 | 578 |
| 1 x 2,048 x 4,096 to 11,008, silu | 1,872 | 2,263 | 2,229 | 2,011 |

The error against float64, of the result's root mean square: 0.0049 at HiFi2 for (a b1) gelu(a b2) of 1,024 x
1,280 to 5,120, 0.0056 by a product and a map; 0.0017 and 0.0034 at HiFi4.

Longer formulas, without a second weight 25 tanh(x / 25) sigmoid(x), with the halves h and g of one
4 tanh(g / 4) sigmoid(g) 25 tanh(h / 25), in microseconds by turns, "outputs" those of the weight:

| Batch x rows x inputs to outputs, the weight's type | Alone | One sum, two calls | One | Two sums, two calls | One |
|---|---:|---:|---:|---:|---:|
| 1 x 64 x 1,024 to 2,048, bf16 | 23 | 28 | 26 | 28 | 25 |
| 1 x 1,024 x 1,024 to 2,048, bf16 | 45 | 78 | 57 | 74 | 52 |
| 1 x 4,096 x 1,024 to 2,048, bf16 | 101 | 227 | 162 | 205 | 128 |
| 1 x 64 x 1,024 to 2,048, bfp8 | 17 | 22 | 21 | 22 | 20 |
| 1 x 1,024 x 1,024 to 2,048, bfp8 | 42 | 75 | 57 | 70 | 55 |
| 1 x 4,096 x 1,024 to 2,048, bfp8 | 94 | 220 | 160 | 198 | 128 |
| 2 x 1,024 x 3,072 to 16,384, bf16 | 1,086 | 1,597 | 1,488 | 1,536 | 1,300 |
| 2 x 1,024 x 3,072 to 16,384, bfp8 | 970 | 1,480 | 1,295 | 1,420 | 1,276 |
| 2 x 4,396 x 3,072 to 16,384, bf16 | 4,249 | 6,405 | 5,868 | 6,037 | 4,998 |
| 2 x 4,396 x 3,072 to 16,384, bfp8 | 3,747 | 5,842 | 5,430 | 5,536 | 5,052 |

### The gradients of a linear

The weight's gradient is G^T X, and the bias' the sums of G's columns: G^T times ones. So the product makes both: b
gets one more column, of ones (`Product::totals`), and nothing reads G a second time.

- **The ones are not read from the DRAM.** Each core that makes parts of b's last column writes one tile of them in its L1
  and copies it from there as often as the part has them (`Pager::begin_ones`), before the loop that asks for pages.
  Nothing for them is in that loop: a test for each page made products of 1,280 channels 2 to 7 % slower.
- **They are multiplied in one phase more** at HiFi2, where G is in SrcB: all of its eight bits count (below).
- **The result's last column is no column of `out`**: a tile of it has 32 sums in its column 0, which a mover lines up and
  writes as 32 elements of the bias' gradient, a dense line.
- For bf16 the sums are within 2^-10 of the sum of the sizes at a few rows, 2^-17 at 16,384: the matrix unit lines up
  the numbers it adds. A reduction's are exact to an fp32. The weight's gradient is 2^-7 to 2^-12 off at HiFi2.
- Where the estimate says that a reduction is sooner done (`plan::totals_sooner`), the sums are one: fp32 operands of few
  columns, whose products the vector unit makes.

Microseconds among many in a row, one P150A, bf16, HiFi2 (`python docs/measure/linear_gradients.py`): the weight's
gradient; the bias' with it; all three gradients; the forward. As a reduction of its own the bias' gradient made the
second 1.0 to 1.7 times as long and all three 1.0 to 1.3 times, when it was measured, in 2026.

| Rows, inputs to outputs | Weight | And bias | All three | Forward |
|---|---:|---:|---:|---:|
| 32, 320 to 320 | 16 | 17 | 20 | 9 |
| 64, 320 to 320 | 16 | 17 | 20 | 10 |
| 128, 320 to 320 | 16 | 17 | 21 | 10 |
| 256, 320 to 320 | 16 | 17 | 23 | 10 |
| 512, 320 to 320 | 16 | 17 | 26 | 13 |
| 1,024, 320 to 320 | 17 | 20 | 34 | 14 |
| 2,048, 320 to 320 | 22 | 25 | 42 | 19 |
| 4,096, 320 to 320 | 30 | 32 | 51 | 22 |
| 8,192, 320 to 320 | 49 | 52 | 87 | 35 |
| 16,384, 320 to 320 | 72 | 75 | 137 | 61 |
| 32, 1,280 to 1,280 | 18 | 19 | 40 | 17 |
| 64, 1,280 to 1,280 | 18 | 20 | 39 | 20 |
| 128, 1,280 to 1,280 | 20 | 21 | 44 | 21 |
| 256, 1,280 to 1,280 | 23 | 24 | 49 | 25 |
| 512, 1,280 to 1,280 | 30 | 33 | 65 | 34 |
| 1,024, 1,280 to 1,280 | 45 | 49 | 87 | 39 |
| 2,048, 1,280 to 1,280 | 75 | 76 | 134 | 60 |
| 4,096, 1,280 to 1,280 | 113 | 113 | 198 | 81 |
| 8,192, 1,280 to 1,280 | 181 | 193 | 329 | 143 |
| 16,384, 1,280 to 1,280 | 299 | 327 | 580 | 261 |
| 64 x 256, 256 to 256 | 76 | 76 | 128 | 53 |
| 64 x 256, 256 to 768 | 121 | 125 | 224 | 101 |
| 64 x 256, 256 to 1,024 | 135 | 155 | 277 | 117 |
| 64 x 256, 1,024 to 256 | 141 | 122 | 237 | 124 |

### A product of integers

It has no kernel: the matrix unit multiplies digits (`native/face/digits.cpp`). The unit keeps some ten bits below the
largest of the 16 products it adds at a time. Products of digits of six bits with a sign, -32 to 31 in bf16, are summed
without an error at every fidelity, up to 16,384 channels, where the sum reaches 2^24; digits of seven bits are not. So
LoFi is taken. 32 bits have six digits, 16 three, 8 two, and int64 has 32 bits on the card.

Place p of the result, 2^(6 p), is the sum over t of a's digit p - t times b's digit t. b's digits lie one below the
other; a's are turned, the last one first, and zeros follow. The channels of every place are then a run of that storage:
all places are one product whose a is an overlapping view, read as a convolution's rows are. Two products, of the upper
and the lower places, where there are over 5 x 10^7 pairs of elements: 27 products of digits and not 36. Maps make three
digits of a tile at once and add up the places; integers lie in rows, so their bits are moved to tiles first, and back.

Few elements, and vectors, are multiplied apart and summed as before (`parts_of`). More than 2,720 channels of 32 bits
go in pieces. Microseconds a call in a row, one P150A:

| | Apart | Of digits |
|---|---:|---:|
| int32, 64 x 64 by 64 | 66 | 95 |
| int32, 128 x 128 by 128 | 630 | 113 |
| int32, 256 x 256 by 256 | 4,375 | 180 |
| int32, 800 x 1,600 by 800 | 1.7 s | 1,157 |
| int32, 1,024 x 1,024 by 1,024 | - | 1,049 |
| int16, 1,024 x 1,024 by 1,024 | - | 543 |
| uint8, 1,024 x 1,024 by 1,024 | - | 312 |

### Which operand loses a bit at HiFi2

At HiFi2 the matrix unit reads all eight bits of a bf16 number in SrcA, and seven of one in SrcB; the
eighth is cut off, toward zero. That is no noise: each result comes out 0.25 to 0.3 % too small, while what is
random in the cut averages out over a result's thousands of products. A plain product has its input there.

A convolution's weight is a copy of our own, so at HiFi2 it is rounded to seven bits once, to the nearest, and
the product is made as its transpose, b^T a^T (`Product::flipped`): the weight lies in SrcB, the input whole
in SrcA. The unpacker turns the input's tiles, the copy holds the weight's turned, and math turns each
tile of the result once, at the end. The bias goes in as two channels, its first seven bits and the last, so
that it stays exact; whole numbers up to 127 stay so too. The lines of the copy are an odd number of tiles
wide, or cores that read a channel for different outputs would all wait for one bank.

Where an output has one term (a kernel of one tap from one channel, a depthwise one too), nothing averages the
weight's rounding out: the output is the image times the rounded weight, up to 0.8 % off, either way.

Errors of whole models against fp32, rms over that of the result, one P150A, bf16; the linears' inputs lose their
bit in the first two columns:

| | HiFi2, input cut | HiFi2, convolutions flipped | HiFi4 |
|---|---:|---:|---:|
| SDXL U-Net, a step at 1,024 x 1,024 | 0.0063 | 0.0029 | 0.0026 |
| SDXL VAE, a decode | 0.0323 | 0.0230 | 0.0199 |

It costs 2 ms of the step's 179, and 1 of the decode's 174. A linear reads the user's own weight, which cannot be
rounded; cutting that instead of the input is no better.

### Broadcasts that never meet

The chip's documentation (tt-isa-documentation, `BlackholeA0/NoC/MemoryMap.md`,
`NOC_CMD_PATH_RESERVE`) says of a broadcast that finds a router's channel held by another one,
two or more hops from where it began, that it "can lose a flit and hang the NoC". Short of that,
it is tried again after a random wait, which costs tens of microseconds. A broadcast that reserves
no path is safe from this, but may wait in a circle with others that cross it. So no broadcasts of
two cores that can be on their way together may pass one router of one NoC:

- **One caster for a group of cores on each NoC, the core where that NoC enters the group**
  (`Group::caster`): the first on NoC 0, which runs right and down, the last on NoC 1, which runs
  left and up. A NoC runs one way round: a caster inside its group would send round the whole
  row or column, through every other group there.
- **One operand to a NoC** where both are cast: a row's way and a column's cross.
- **No path is reserved** (`broadcast` of `contract/cells.hpp`), so none is refused. A core's own
  packets, to one rectangle or several, take one channel and queue behind one another: the word
  after a part arrives after it, and no packet waits in a circle. A part is sent only to places
  known to be free, so none waits for a receiver.

A core that sends a part on (`Product::relays`) begins where the broadcast that brought it ends, and sends away from
it: the two share no link.

The broadcasts of two calls cannot meet: only exclusive commands cast, and one begins when every
core has left all commands before it, its writes acknowledged (`leave`).

`tests/kernels/routes.hpp` follows the ways of broadcasts through the routers. `test_contract.py`
refuses a product's plan in which two casters' ways meet; `test_routes.py` looks at every strip an
attention or its gradients may have.

## An attention

`nn::Attention` (`attention/attention.h`) is `out = softmax(scale q k^T) v` for many heads, bf16, in one command. The
matrix of scores never leaves the registers.

**How it is dealt** (`attention/schedule.h`). Each head's tile rows are cut in *pieces*, and the pieces are dealt to
the *lines* of cores in rounds: one a line and round, a head's one behind the other.

- Each core of a line has a part of the keys: one core has all of them, or up to 64 share them. So one row of queries
  with many keys uses many cores too.
- A causal head's pieces are dealt alone, or in pairs (`pairs`): its first and last to one line, the second and the last
  but one to the next, a light one and then a heavy one, two *runs* of the core. Pairs even the work out where all lines
  are busy; alone, a head's pieces have twice the lines.
- The last heads may be cut finer, so that the last round has work for all lines.
- The lines that have pieces of one head in a round are beside one another. Up to `chain` of them read its keys
  together: each *step* of three key tiles is read by one line and handed on, as far as rows see it. Of a causal head the
  line whose rows see most reads them all; keys that no row of a core sees do not come to it. Of another head either the
  last line of the chain reads them all (`one_reads`), or the steps of a block are read all along it, each block's by
  other lines, and handed on to both sides.
- Which of the two is a matter of the NoC. One mover hands keys on, and its NoC runs one way round each row of the grid: to
  the line before a core it is one step, to the line after it the whole round, and all such passes of a row share its
  links. With three key tiles 512 wide (196 KB) a block took 9.8 us in a chain of 40 lines whose last line reads, which is
  its work, and 37 us where the middle or the first one does. Heads 64 wide have an eighth of the bytes: there
  the turns are cheaper, for the lines then also share the making of the keys' norms, 0.9 us a step. In pairs the light
  run goes the long way round and the heavy one the short.

**Why nobody waits in a circle** (`attention/flow.h`). A core holds two blocks of keys.

- All cores that share keys take the blocks in one order: run after run, and in a run from the first key on. A core
  counts those that its own rows see. A block lies in the place of the one two before it in that count, and the room
  that a core tells of is in its count too. Who hands a block on works out its number at the core beside
  (`FlowSteps::number_at`), from the deal, through all runs before, also those in which the two share nothing.
- So the first block in the common order that anybody still works at has a place at every core that needs it: all
  before it are done there. It is read, handed on and worked on without a step of any later block.
- A place is written again only when the core it lies at has told that its block two before is done with: used, and gone
  to both sides. At most two blocks of a core are not done with, in its two places.
- A block is asked for once all steps of the blocks before are there. That is a wait for earlier steps only. The cores
  share the memory: who asks for all it has a place for delays what others need first.
- To a side steps go in ascending order. The mover that hands them on stands at neither side: each time it does what
  can be done of either, and tells of the places that became free. If it waited at one side for a place, the other
  might be the one that everybody waits for.
- `tests/kernels/flow.cpp` runs whole grids by these rules, with a core that is slow, and without each rule in turn.

- A core ends with a *state* a row: v, the sums of P V, the sum of P. The cores of a line join their states up trees,
  row i's ending at core i, which divides and writes the result.
- No core waits for all others and none is asked for each piece: a core goes on when what it needs has come. What it
  waits for is counted in words of its own L1 (`FlowWord`), which other cores add to: steps that came from a side, blocks
  that have a place there, states that came, runs that can be taken. Each of eight commands in a row has words of its
  own (`KNQ_A_FLOW`), so a core may be in a later command than the one it hands a step to.
- Both movers prepare while the commands before still run: the core's place, its runs, where each walk begins. Mover A
  takes the arena first and gives compute its block. Then they wait (`nn::wait_before`). In `attention/flow_movers.hpp` a
  constructor does what needs no other core, `begin()` what must stand behind the wait: the first reads, room told to
  other cores, and every word of the command, which the one that had these words before may still use.
- A mover follows several counts of the same steps. They share what is worked out of a run (`FlowSights`): divisions
  are slow on these cores.
- A place is told of only to the side that the next step comes from, and only when that side does not know of it yet:
  one count a block at most.
- Data is told of once it has left (`wake_once_sent`, `common/wake.hpp`); room is told of at once, for nothing was
  written.

**How it is chosen** (`attention/schedule.h`). `nn_time` estimates a call alone from its shape, the pieces, the lines,
the cores of a line and the lines of a chain, and `nn_schedule` takes the least of the cuts that fit: the planner tells it
how many rows a core has room for by the rounds of its line's trees, whose states need room too. Of heads 512 wide a core
holds two rows, with three cores a line only one. A model's attention waits for the product that makes its
queries, so its cores begin at the same time and share the memory, as those of a call alone do. Independent calls in a
row overlap and would do better with shorter chains; they are not what is chosen for. The costs are ns of one core's
work, fitted to measured calls. It is plain C: the planner, the cores and the host's tests use the same file.

- Where a round ends within a head, its lines hand keys on to other lines each round, and a delay spreads through all of
  them: `NN_MIXED` of the work, more in causal calls, and nothing seen of it where the last line reads. Lines that are a multiple of a head's pieces keep their partners.
  Not where a run has one block of keys: the next run's then come while this one is worked on.
- What a line waits for is one walk of the fullest line through the blocks of its runs (`nn_go`): a block is asked for once
  the one before is there and its place is free, it is read, its steps pass over the lines of the chain one behind the
  other, and the line begins with it when its own work is done. What it stood idle is what the call loses. So a large
  block behind a small first one is dear: the small one hides little of its reading.
- A block is not there before its passes have gone over the links (`nn_round`): twelve cores' of a row the long way
  round, else those of a line's cores, whose neighbours are so many cores away. They take twice their bytes at 63 a ns.
  Where the last line of each chain reads, the next block is read while this one is worked on, and a far line is behind
  once a call. Chains then are long: few cores read, and their reads meet fewer passes (`NN_MEETS`).
- Of a causal chain the line with most work reads the keys and waits for nobody; those further on wait longer and have
  less to do. So a chain ends with its first line or its last, whichever is later.
- In a pair the line that has the keys of the first run last reads those of the second, for which the others then wait: the
  way along the chain is in both runs. A pair always begins with a block of one step: with a large one nothing is left
  to do while it comes.
- Where L1 has a place for one run's queries only, a run asks for nothing before the last has ended (`nn_late`).
- Where the lines are a multiple of a head's pieces, a line gets the same piece in every round, the largest too.
- Where no line hands on, all cores read the same banks at the same time, which takes longer (`NN_CROWD`).

- A causal row costs a pair of tiles for each key tile seen, and `NN_CAUSAL_END` for the last of them, seen in part. A
  causal line of several cores is seldom taken: its first rows see only the first core's keys.
- As many lines as make even rounds, or all of them, the last heads then cut finer.

**What a core computes** (`attention/attend.hpp`).

- A step is three key tiles and a row: scores in fp32 registers, then their powers of two in place, then P v and the
  sum of P added in fp32 in L1. Two rows take turns: math makes the scores of one while pack has the vector unit for
  the other's powers. The first step begins when its three tiles are there, not a whole block.
- A power is 2^(s - v), its mantissa c0 + m (c1 + c3 m^2), within 9.6e-5 of it. v is the row's largest score so far;
  it moves only when a power would pass 2^16, and what was summed is then rescaled.
- *The short form.* While f |q| |k| <= 64 (f the scale times log2 e) for a core's rows of a head and a block of keys,
  |f s| <= 64 by Cauchy-Schwarz, every power is in fp32 and v is 0: the block is summed with no maxima and no v. |q|^2
  and |k|^2 are the largest elements of each row tile times itself turned, at HiFi2; the upper bits of the two are
  added, which bound log2 of their product from above. An inf or a NaN in them fails the test. From the first block
  that fails on, the run goes on in the full form, with v. With fewer than 16 key tiles it is always the full form:
  the norms would cost as much as they save.
- *A step's norm goes with it.* The core that reads a step makes the |k|^2 of its keys and mover B hands it on behind
  them (`NormPlace`), so a chain makes it once and not once a core. Mover A tells compute of each step it has read
  itself (`OwnStep`); compute makes the norms of the next block after its first two rows of this one, early enough
  that the cores beside do not wait. A step goes on only when its norm's place bears the block's number. A core that
  has left the short form still answers, with `kNotMade`: whoever needs the norm then makes it. Not for a causal head,
  whose rows see parts of a step, nor for a core of one or two rows, which would be waited for (`hands_norms`).
- In the short form two rows that see the same keys share one pass for the sums of P, where P v leaves Dst no room for
  them, and pack tells of a row once a block, not once a step: nobody waits for a step of it.
- The short form's first score waits for all keys of its block, and all cores ask for a whole block at once. So a piece
  may begin with a block of one step (`first_keys`); the planner chooses between that and a whole one.
- States whose v never moved are joined by adding their sums; others are first brought to the smaller power.
- Only the rows of a tile that hold a query are worked on, in fours: one query costs an eighth of a tile's vector
  work, but where the logarithms are kept, which the gradients read for all rows.
- The matrix unit's products take the phases `numerics(fidelity=)` says; the rest is fp32 whatever it says.
  A product is one recorded image, run once a phase, and set up alike for any number of them (`attention/matrix.hpp`).
  Cycles for a pair of tiles, 2 x 24 heads of 4,396 x 128, one P150A: LoFi 602, HiFi2 616, HiFi3 682, HiFi4 763. LoFi
  gains 14 where a phase is 128: up to HiFi2 a pair waits for more than its products. Its error is eight times HiFi2's.

**The logarithm that is kept.** Where a gradient may be asked, the second result of
`_scaled_dot_product_fused_attention_overrideable` is one fp32 a query: the logarithm of the row's sum of
exponentials. With a mask that is added it is that of `scale q k^T + mask - m`, m the row's largest value of the mask:
the kernel adds the mask less m, which changes no weight and keeps the digits of the scores. Add m for the logarithm
of the sum as the formula has it. In a query that sees no key it is 1e30.

**Heads, masks, dropout.**

- Heads split from [B, S, H D] are read in place, and the result lies the same way: joining the heads is a view.
- Heads that do not begin and end with tiles, those of 40 or 80 split from [B, S, H D], are copied before and after.
  Every tile is cleared past its operand's end: its padding may be infinite.
- Causal: a row's keys end at its diagonal tile, whose later keys get -1e30. The rest is not
  computed.
- A mask is added less each row's largest value and over the scale; -1e30 where a key is hidden (1e28 below the
  largest too). One that several heads or batches share, or a bool, is laid so in tiles first: bf16 of a bool one, fp32
  of one that is added. One that has a value for every score is read once, so nothing is laid: the kernel reads the
  mask's own tiles, and the negative of each row's largest value, made before (`HeadPages::rise`), and the vector unit
  puts them together (`vec::lay_mask`). Where such a mask does not lie in whole tiles it is copied into them. A mask's
  tiles lie in the registers before the products are added to them. A query that sees no key gives
  0 and no gradient, as torch's CPU does (2.15, with a bool and with a -inf mask); one whose keys all have the same finite value, however low, gives their softmax.
- A mask alike for all queries ([B or 1, H or 1, 1, K]: padding) is read by the movers, a row a head of
  a batch, and no mask tiles are made of it. Padding is one value over one run of keys, the others False,
  -inf, or -5000 and less beside a 0. It is kept as the run: keys outside it are not computed, and the
  tiles at its ends take one of
  eight tiles of 0 and -1e30. A row of any other values becomes one tile a tile of keys, made by the
  movers. A bool mask reaches the kernel as bool. The gradients read it the same way, and both allow
  `is_causal` beside it.
- A mask that learns: its gradient is that of the scores, which both forms of the backward hold in L1, over the scale.
  Where it is asked for (`PairWork::learns`) the command writes those tiles too, bf16 [B, H, Sq, Sk], in the long form
  the one that goes by keys; the bridge sums them over what the mask was broadcast over. Nobody else pays for it. The
  sum of a row's gradients is 0, so the gradient of a mask with one value a row is rounding alone.
- `tests/kernels/test_backward.py` runs the gradients' own code, planner, movers and compute, for random calls on a whole
  grid of cores on the host; `test_grid.py` the same of the output.
- Dropout: the row's tile of weights is drawn again for each tile (`Weights` in attention.h,
  `vec::drop`), 16 bits of a Threefry word a weight (`common/threefry.hpp`), and set to 0 where
  they say so before it meets v. The sum of P is taken before. The backward draws the same tile
  again. Which weights a seed drops is not what the composed form or the host drops for it: they
  keep numbers of their own, at the same rate. `python docs/measure/dropout.py` reads the mask of
  many calls and tells its rate and whether neighbours go together.
- Fewer heads of k and v than of q (`enable_gqa`): each head of q reads the keys of its own.
- fp32, a mask of a row a query beside causal, a scale below 0.01 and heads too wide for a core (1,024 columns;
  512 run) are composed of matmul and softmax by the face (`Device::attends`).

`python docs/measure/attention.py` on one P150A, bf16, HiFi2, heads 64 wide; the time by the host's clock of a call that
is waited for, of one among 24 that need nothing of one another, and of one of 24 whose queries are the output before,
as a model's calls wait for one another:

| Heads x queries x keys | waited for, us | in a row, us | each after the one before, us |
|---|---:|---:|---:|
| 10 x 1 x 128 | 24.5 | 12.2 | 12.3 |
| 10 x 1 x 1024 | 35.0 | 19.8 | 20.5 |
| 10 x 1 x 4096 | 56.7 | 28.2 | 42.6 |
| 10 x 128 x 128 | 26.9 | 13.3 | 13.4 |
| 10 x 256 x 256 | 36.0 | 20.5 | 21.6 |
| 20 x 256 x 256 | 38.7 | 24.5 | 26.1 |
| 10 x 512 x 512 | 50.5 | 31.5 | 35.9 |
| 10 x 1024 x 77 | 34.0 | 18.8 | 20.5 |
| 10 x 4096 x 77 | 63.7 | 45.3 | 51.2 |
| 20 x 4096 x 77 | 105.1 | 77.6 | 91.2 |
| 10 x 1024 x 1024 | 85.6 | 68.8 | 73.3 |
| 10 x 4096 x 4096 | 586.1 | 558.7 | 571.9 |
| 8 x 512 x 512, causal | 46.4 | 33.3 | 33.3 |
| 12 x 1024 x 1024, causal | 85.0 | 73.1 | 73.1 |
| 96 x 1024 x 1024, causal | 348.6 | 326.2 | 335.1 |
| 16 x 2048 x 2048, causal | 212.4 | 190.3 | 199.1 |

The rms error over the rms of the float64 result, normal inputs, is 5e-3 to 6e-3.

Few wide heads, as an image decoder's one head of 512 over all its pixels; us a call in a row that need nothing of one
another, by the card's clock, queries and keys of one length:

| Heads x wide | 1,024 | 4,096 | 16,384 | 16,384, causal |
|---|---:|---:|---:|---:|
| 1 x 128 | 34 | 122 | 1,207 | 995 |
| 1 x 256 | 47 | 274 | 2,389 | 2,053 |
| 1 x 512 | 99 | 448 | 5,060 | 3,345 |
| 4 x 256 | 79 | 635 | 7,547 | 4,777 |
| 4 x 512 | 144 | 1,504 | 15,500 | 10,225 |

Heads of more than 640 do not fit a core and are composed of matmul and softmax (`Composed`, `face/attention.cpp`). The
scores are fp32, but what a product of bf16 takes, the weights and the gradient's D, is made bf16 first: with one fp32
operand a product is the vector unit's. A row of D sums to 0 only until it is rounded, so dq = D (k - the keys' mean), and
what is left of the sum does not meet what all keys share. One head over 4,096 queries and keys, one P150A, us a call in
a row, the gradients, and the rms errors at 1,024 rows of the output and of dq, dk, dv:

| Wide | forward | gradients | errors |
|---|---:|---:|---|
| 640, the kernel | 1,038 | 5,604 | 6.2e-3, 8.3e-3, 8.5e-3, 6.1e-3 |
| 672 | 1,719 | 4,280 | 7.7e-3, 1.0e-2, 1.0e-2, 7.8e-3 |
| 1,024 | 1,763 | 4,553 | 7.8e-3, 1.0e-2, 1.0e-2, 7.8e-3 |
| 1,536 | 1,856 | 4,957 | - |

**Its gradients.** The three, for g, are one command (`nn::AttentionBackward`, `attention/backward.h`), or two for
long keys (`nn::LongBackward`, `attention/long.h`). The planner estimates both and takes the cheaper.

- The forward keeps each row's l, the logarithm of its sum of exponentials, when a gradient may be
  asked. So P = exp(scale q k^T - l) is made a tile at a time, without a second pass over the keys.
- With m = g . out of each row, D = scale P (g v^T - m); dq = D k, dk = D^T q, dv = P^T g. P and D
  are kept in L1 for a block of pairs of tiles, bf16; the three sums are fp32 (`PairUnit`, `attention/pairs.hpp`).
- Each row of D sums to 0 by mathematics, and what is left of one goes into dq along what the keys
  share. Two things keep it: HiFi2 takes 7 significant bits of a matmul's left operand, cut toward
  0, so g is cut so where it lies and m and g v^T are of one g; and `out` is rounded. So each row of D is centred,
  D - r P with r its sum. On a ViT-H/16's blocks 5, 16 and 31 at its third step, dq against float64 is 0.20, 0.98, 2.4
  without these, 0.011, 0.025, 0.039 with them (the CPU in bf16: 0.013, 0.047, 0.092).
- With dropout g v^T is taken over the kept weights, and dv = P^T g too; m needs nothing, as `out`
  holds it.
- Where both directions are asked and only one of them can be the kernel's, a call with dropout is
  composed in both: the two number the weights of shared heads differently.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/attention-backward-dark.svg">
  <img src="../images/attention-backward-light.svg" width="100%" alt="The backward pass: a block of pairs of query and key tiles that gives the gradients of queries, keys and values, with its formulas, the kernel's lines and a core's memory to scale.">
</picture>

In one command:

- Heads are dealt to strips of cores of a grid column (one core where there are as many heads as
  cores). A core of a strip takes a band of a head's query rows; the head's keys are read by one
  of them, cast to all and stay for all turns. D is centred before D k and D^T q.
- At a head's end each core of the strip is sent the others' parts of
  the tiles of dk and dv it owns, four at a time, adds them to its own and writes them: nothing
  of dk and dv goes through DRAM twice.
- Where heads of q share a head of k, a strip takes them all in turn: their dk and dv are one sum.
- All keys of a head and their sums must fit a core: some 600 keys of heads 64 wide.

In two, whatever the number of keys, because a core holds sums of its own rows alone:

- By queries, their tile rows are dealt to strips of cores, and blocks of keys are cast to them. A core
  adds D k, P k and r of its rows over all blocks, D without the scale. At the end dq = scale (D k - r P k): the same as
  D centred, without D being kept. Each row's l and m + r, the mean of g v^T under this P, go to scratch as a
  tile of the vector unit's own state.
- By keys, their tile rows are dealt to all cores, and blocks of queries are cast to them with their g and those tiles.
  P and D are made again, and a core adds dk = D^T q and dv = P^T g of its keys.
- P is made twice. In return no sums go from core to core, and no command waits for the slowest of a few heads. One
  head of 4,096 queries and keys, 64 wide, uses 72 cores.

`python docs/measure/attention.py` on one P150A, bf16, HiFi2:

| Batch x heads x queries x keys x width | commands | gradients, us | composed, us |
|---|---:|---:|---:|
| 128 x 4 x 256 x 256 x 64 | 1 | 554 | 2,068 |
| 2 x 20 x 1024 x 1024 x 64 | 2 | 781 | 2,383 |
| 2 x 10 x 4096 x 77 x 64 | 1 | 240 | 572 |
| 2 x 10 x 4096 x 4096 x 64 | 2 | 5,013 | 17,416 |

The rms error over the rms of the float64 result, normal inputs, is 8.7e-3 for dq and dk and 6.4e-3 for dv at HiFi2, at
256 to 16,384 keys. Where all tokens are much alike, dq's is 2.7e-2 in one command and 1.0e-2 in two.

## A reduction

`plan_reduce` gathers the values of a program (a map's, with one output) over the dimensions
in `dims`. `sum(x * y)` or `mean(|x - m|)` is one command, not two. `outputs[0]` is the result;
`outputs[1]`, if given, is the place of a `max` or `min`, or the mean of a `var`. A place counts
the reduced elements in row-major order, and is the first of equal ones.

The usual calls, a sum or a mean of a tiled tensor itself, are `reduce_tiles` (below). `reduce`
does the rest. It is an overlay, so its math part has a copy of the steps it runs, and only of the
basic ones (`basic_step`, map/codes.h): sums, products, quotients, comparisons, `where`, casts,
roots, `exp` and `log`. A program with another step, or more than six registers, is a map first, whose values stay as the registers had
them, fp32 or i32, in a tensor of scratch; that is then reduced, as tiles where its operands are.

The dimensions are taken as the first operand's storage has them (`as_stored`): the outermost first,
those of its height one, those of its width one. An image of a convolution has its channels last and
its rows and columns as the height, so its mean over them is a sum of tile columns.

The values are made in pages, and each page belongs to one group: one page of the result, or
one value. The planner picks the pages that are the quickest to read:

| Pages | A page folds to | Chosen for |
|---|---|---|
| the tiles of an operand as they lie | a value a column, a row, or one | tiled operands |
| 1,024 kept elements side by side | itself | few reduced elements, many kept |
| tiles of kept rows, reduced columns | a value a row | middle sizes |
| dense runs of reduced elements | one value | a row storage's last dimensions |
| dense pages as they lie, by where they begin in the kept inner dimensions | the kept elements inside a page | an image's channels, or groups of them, in rows |
| the tiles of an operand as they lie, one tile column after another | the kept elements inside a row | the same in tiles |

How it runs: math gathers up to 16 pages in a register, element by element. Pack writes that
register to L1, folds it with its vector instructions and joins it to the group's totals. Only
the elements that exist count: the padding of an edge tile is left out there.

The pages, group after group, are cut over the cores: between groups where that is even enough,
else page by page, so that a group may begin on one core and end on another. Such a group's
results are dealt, a line of 32 at a time, to the cores that
hold a piece of it. Each of them sends every owner its part of the owner's lines, straight into
the owner's L1 at a place of the sender's own, and then adds one to a word there. An owner waits
until that word says that all parts are in, adds them in the order of the cores and writes the
lines to the output. The order is fixed, so the bits are the same from run to run. Nobody asks
before writing, so such a command begins when every core has left those before it (`command.exclusive`).

Groups of fewer than 32 results are bundled until they fill a line. The results go to their
places in the output where its layout takes whole lines (`FoldHome`); else they go to scratch
pages and a move follows.

`plan_tensors` takes the squares, the sizes or the largest size of up to 72 whole tensors in one
command: each tensor is a group, and a table in the command says where its pages lie. The norms
of a model's gradients (`clip_grad_norm_`) are that and one map for the roots.

The pages and the number of cores are chosen by an estimate of the busiest core's time, in pages
read as they lie (`cost_of` and `share`, plan/space.hpp). A composed page costs more the shorter
the runs it is made of and the more pages of the source it needs; pages that come again are
composed once. A group on several cores costs a wait for each that sends a part, so the counts
between one core and all are weighed too: a row of 128 tiles is quickest on 16 or 32. Dense pages
whose kept elements lie inside them begin at several phases, and a CPU folds the pages of each phase
apart: 13 us a phase for a variance, 1 to 11 for a sum, the more the shorter the step.

- A sum in registers is 16 steps long at most, and the totals keep what each addition loses, so
  the error hardly grows with the count.
- A variance is one pass: mean and squared distance are updated value by value.
- Largest and smallest order NaN above all numbers.
- A reduced program has no `index` leaves and draws nothing: it is refused.

### Tiles as they lie

A sum, a mean, `amax` or `amin` of a tiled bf16 or fp32 tensor itself, with no program before it, is
the command `reduce_tiles` (`reduce/tiles.h`, planned by `plan/reduce_tiles.hpp`, which `plan_reduce`
asks first). Its groups are tile rows, tile columns, matrices, or tiles over leading dimensions.

- Mover A brings a group's tiles by four, a transaction id a batch, and hands on each batch as it
  lands. The vector unit adds them, element by element, to one tile of sums that stays in the
  registers. At the group's end it folds that tile down, across, both or not at all; only then pack
  writes 32 values, or a page, and mover B sends them to the output.
- Four batches are added plainly, then their sum goes into the group's with what that addition
  loses kept in a register of its own. A group of up to 16 tiles needs no such register.
- A core has whole groups, or whole groups and a part of one more that it shares with its
  neighbours. Those send their 32 values into the rows of one tile in the last one's memory, which
  adds that tile down like any other. The shared part comes first, so parts travel meanwhile.
- Cores with an even number of own groups do not all begin with the first of them. A column of 8,
  16 .. tiles a row lies in one bank, the next column in the next one: with 8 groups a core all
  would read one bank at a time. [128, 256, 256] over its rows in fp32 takes 94 us so instead of
  115. 20 of them are compute's: long sums wait for DRAM, which gives them 350 to 400 GB/s.
- Sharing makes a command wait until all cores have left the one before it. `team_of` estimates a
  call for each number of cores a unit, from times measured on one card in a row and alone, and
  takes the quickest: long groups that are few are shared. It is seldom all 120 cores: a sum of
  1,024 x 1,024 takes 12.8 us on 32 and 13.2 on 120, whose parts and waits at DRAM cost more.
- The 32 sums of a line leave the vector unit as fp32; pack's processor makes the output's type of
  them, 16 at a time.

The rest is `reduce`'s: programs, products, variances, places, integers, dense inputs, views that
are not whole tiles in order, and more than one run of reduced matrices.

### Where the results differ from float64

`python tests/kernels/test_reduce.py --cases 1500 --card` compares with float64; n is the count of
elements reduced to one, u is 2^-24.

| Operation | Bound | Largest part of it seen |
|---|---|---:|
| sum, mean | (log2 n + 8) u times the sum of magnitudes | 0.71 |
| prod | n u: roundings of equal factors all go one way | 0.53 |
| var | 2^-18, and 4 u times mean / deviation | 0.68 |
| max, min, argmax, argmin, all on integers | exact | 0 |

A variance loses as many digits as the mean has more than the deviation: with a mean of 100
and a deviation of 0.001 three digits are left. To keep them, subtract the mean first, in the
program of a second reduction.

## A normalisation of rows

A layer or RMS norm over the last dimension of tiles is one command, `normalize` (norm/, planned
by plan/row_norm.hpp). A core holds whole tile rows. Math adds up each row's distances from a
pivot, the mean of 8 of its elements, and their squares, in 8 columns side by side; it folds the 8
by turning the vector, and leaves `times` and `plus` of y = x times + plus in a register that no
other page replaces. Then it brings the row again from L1, four tiles at a time with one page of
the weight's and the bias' values for them, which the vector unit spreads over the page's rows by
its 4 x 4 transpose, and pack writes y over x. x is read from DRAM once and nothing but y and the
statistics is written.

Mover A reads x before the weight and the bias, two batches of four tiles at a time: with eight under
way the last core has its tiles 3 us later. The rows are dealt by `common/place.h`: every core the same
number, and one more on the cores that DRAM serves first, which are the grid's last line and then
upwards. So the plan knows which core makes a row: `dealt(rows, rank, cores)`.

One P150A, bf16, HiFi2, weight and bias, microseconds of one command alone (`docs/measure/cores.py`
has the cases); the floor is x read and y written at 495.6 GB/s:

| Shape | Floor | Now |
|---|---:|---:|
| 1 x 1,024 x 1,280 | 10.6 | 23.2 |
| 2 x 1,024 x 1,280 | 21.2 | 33.8 |
| 1 x 4,096 x 640 | 21.2 | 34.2 |
| 2 x 4,096 x 640 | 42.3 | 62.5 |

**A row dealt over cores.** Of a row a core makes a tile in 0.45 us, 250 cycles to add it up and 350 for y, and with
one core a row 32 rows took as long as 1,024. So where there are cores to spare each row is dealt over up to 16 of them
(`share_rows`), by four tiles, as they are written. The row's cores take their pivot from the same tile of it, another
one in each row, so that not all read the same bank; their sums then simply add up. Since these cores write into one
another's memory the command is `exclusive`. The row's first core writes the statistics.

What a core tells is two values for each of 32 rows, its part of the row. The vector unit gathers them from the state
register into two vectors, one band of a tile, which pack leaves in L1: 256 bytes. Mover A writes them into the core's
place in one page of every core of the row, its own too, so 16 parts are one tile. When all are here that tile is brought
once; the vector unit adds the parts, on every core in the same order, so that all have the same bits, and spreads the
sums back over the state register (`gather`, `join`, `spread` in norm/vector.hpp). The exchange takes about 1.2 us, nearly
the same for 2 cores as for 16.

A core with no more than four tiles of a row keeps them in the registers from the sums to y, and neither unpacks nor
packs them twice (`RowNorm::stays`). The vector unit passes over the bands of a tile that hold no row of the tensor
(`RowNorm::bands`): one row costs an eighth of 32. Mover A asks for the first tiles before it wakes compute, which gains
up to 0.1 us; the weight and the bias are waited for only when the sums are made.

`share_rows` estimates each number of cores a row: 0.45 us a tile of the longest share, 1.2 and 0.1 a core for the
exchange, 0.055 for each core above 32, since more of them wait for DRAM's banks, and never less than DRAM takes. A
weight and a bias are the same pages for all cores: each adds 0.16 us for every core above 96. So 1,920 rows of 1,024
keep a core a row in a layer norm, 30.1 us for 31.3, and have two without weight and bias, 23.7 for 28.6. In all 14 shapes
measured of 1 to 1,024 rows the choice is at most 0.3 us from the best number.

One P150A, bf16, HiFi2, weight and bias, microseconds of a call in a chain, one core a row and dealt:

| Rows | 512 columns | 1,024 | 2,048 | 4,096 |
|---:|---:|---:|---:|---:|
| 1 | | 15.2, 8.8 | | 62.2, 11.8 |
| 32 | 12.9, 9.9 | 19.7, 10.3 | 33.4, 11.3 | 62.7, 13.3 |
| 256 | 13.1, 10.2 | 19.9, 12.1 | 33.6, 14.5 | |
| 512 | | 20.0, 14.0 | | |
| 1,024 | | 21.9, 18.8 | | |

**Heads side by side.** Queries and keys that a model norms before its attention are heads of a projection:
`x.view(B, S, 3, H, D).permute(2, 0, 3, 1, 4).unbind(0)`, or `x.view(B, S, H, D)`. Their tile rows are whole tiles, `x_beside`
of them in each tile row of the projection, and mover A finds row r at `x_page_of(r)`: one step from head to head, and one
more from line to line. So they are read where they lie, whatever S is, and y lies as they did, [B, S, H D] with the heads side
by side (`heads_as`, plan/row_norm.hpp; `Rows`, face/contract.cpp). The maps behind it read whole tiles then, and so does the
attention. Brought into one matrix [B H S, D] first, as other views still are, each head after the first would begin inside a
tile where S is no multiple of 32, and all that follow would put their tiles together from pieces. The kept statistics are
laid heads first, a head's rows side by side; the lines of 32 that the kernel makes are moved there, those of the last tile row
apart. The gradient copies x and y's gradient into a matrix as before. One P150A, bf16, HiFi2, 2 x 24 x 4,396 x 128 split from
a projection of q, k and v, milliseconds, before and now: the RMS norm 0.87 and 0.34, with its deviations kept 0.76 and 0.35;
a rotary embedding as a formula of two halves behind it 1.31 and 0.71; the attention's copy of q or of k 0.52 and none.

**A softmax's row dealt over cores.** The same, with one exchange. A core that waited for the row's greatest value and
then for its sum would wait twice, so each scales by the greatest of its own tiles and tells that with its sum. When all
are here a core knows the row's greatest g; core i's sum counts exp(g_i - g) times, and the core's own exponentials are
multiplied by that factor over the row's sum. A share that is all -inf scales by the lowest finite number: its powers
are 0 and it is nothing against the others'. The planner reckons 0.9 us a tile of the longest share, 1.3 in fp32 and for
a logarithm, and the rest as for a norm. One P150A, bf16, microseconds of a call in a chain, one core a row and dealt:

| Rows | 512 columns | 1,024 | 2,048 | 4,096 |
|---:|---:|---:|---:|---:|
| 1 | | 17.7, 8.4 | | |
| 32 | 18.5, 10.9 | 31.2, 11.5 | 58.3, 12.6 | |
| 256 | 18.7, 11.0 | 31.4, 12.4 | 58.5, 17.5 | |
| 512 | | 31.5, 16.8 | | |
| 1,024 | | 31.6, 22.8 | | |

One dense row is taken as it lies: 1 x 1,280 16 for 46, 1 x 32,000 75 for 127 as reductions and maps. Several dense rows,
such as 8 x 32,000, and one of 128,256 stay reductions and maps.

**A step that the compiler does not see.** A raw `TTI_INCRWC` moves the place that the vector library's loads read, and
the compiler does not know: it left out a load that looked the same as the one before, and a band got the factor of the
band above it. `each_band` therefore steps by `sfpi::dst_reg +=`. Raw loads and stores are never left out.

**One dense row.** A tensor [.., 1, W] that lies side by side, as a view of a vector, has a y that does. `RowNorm::dense` lets
the kernel take and give it so: mover A reads 64 bytes a tile, in bf16 those of both upper faces, and moves the second
half to the second face; the other 31 rows of the tile mean nothing. The writers put each tile's two half rows back side
by side (`Slot::half`). One command on the row's cores instead of four or five on one, microseconds in bf16: 1 x 1 x
2,048 17 for 34 as an RMS norm, 18 for 52 as a layer norm; 4,096 21 for 35 and 21 for 53. transformers' Llama writes
its norm out by hand, which in eager stays the steps it is written in; `torch.compile` finds the formula.

In a chain, with an earlier cut:

| bf16, one card | Reductions and maps | `normalize` |
|---|---:|---:|
| 4 x 1,024 x 1,280, weight and bias | 306 us | 82 us |
| 2 x 4,096 x 1,536, weight and bias | 515 us | 158 us |
| 2 x 24 x 4,096 x 64, RMS, weight | 1,265 us | 197 us |

It is not taken (`plan_rows` says no, and the next section's commands run) for rows under 32
elements, a tile row that does not fit the arena, operands that are not whole pages, and few rows
so long that even dealt they are slower than all cores on pieces of them.

y may be bf16 of an fp32 x: the vector unit rounds it, and its pages, half as long, lie in L1 behind those of x that are
read again. The weight and the bias may have a row for each matrix, or for several: mover A then reads them for each tile row
it holds, from any place that begins on 32 elements, and `kOnes` adds 1 to the weight. One in tiles, a row for all too or a
slice, as a diffusion transformer cuts six of one product, is read from a copy of that tensor in rows, made once and kept beside it
(`Bridge::kInRows`). Where x lies with its first dims exchanged such rows are no longer a matrix', and x is brought into
order first.

One P150A, HiFi2, y = norm(x) (1 + scale) + shift in bf16, microseconds of the card, in eager and as one call:

| x | dtype of x | in order | first dims exchanged |
|---|---|---:|---:|
| 128 x 256 x 256 | fp32 | 651, 137 | 789, 378 |
| 128 x 256 x 256 | bf16 | 299, 94 | 512, 229 |
| 2 x 4,096 x 1,152 | fp32 | 732, 154 | 1,019, 429 |
| 2 x 4,096 x 1,152 | bf16 | 347, 112 | 519, 246 |

The rows' mean and rstd are kept 32 to a line of 128 bytes, a matrix' first row at a line's beginning:
torch sees them through a view where a matrix has another number of rows.

### Its gradients

`normalize_backward` (`norm/row_grad.h`, planned by `plan/row_grad.hpp`) makes dx, dweight and dbias in one
command, under the same conditions but the last: few long rows are quicker so too, up to the longest
that fit the arena (one tile row of 128 tiles in bf16, weight and bias: 147 us, and 181 in pieces; an RMS norm of at most
four such rows is quicker in pieces, one in 101 us). A core holds a tile row of g and x with the forward's statistics.
Math adds up g weight and g weight (x - mean) along each row, and g (x - mean) rstd and g down each
column, a pair of tile columns at a time as they land; then it makes dx of the same pages. The columns' sums
stay in L1 from row to row, a strip for each pair, the upper half of a page of fp32; the vector unit spreads the
weight beside them from its own page each time, and at a core's last row adds up the strips' four rows into pages of
sums. Kept in the strip, the weight took as much again, and a row of 4,096 columns did not fit. Of a matrix'
last tile row with 16 rows or fewer only the upper half of a page crosses.

These sums leave the core before it makes dx (`norm/sums.h`). A group is a column of the grid: each core sends
the four of its group that DRAM serves first a part, and these send each other group's core of their number a
piece of what they have added up. With fewer rows than cores these four have none, else they are done with
theirs first, so that nobody waits for a core that still makes dx. Parts are added in the order of their
senders, so the bits are the same every time.

One P150A, bf16, HiFi2, with weight and bias, microseconds of one command alone; the floor is x and g read
and dx written at 495.6 GB/s:

| Shape | Floor | Now |
|---|---:|---:|
| 2 x 1,024 x 1,280 | 31.7 | 63 |
| 2 x 4,096 x 640 | 63.5 | 107 |
| 1 x 2,048 x 4,096 | 101.5 | 182 |

Of a row of 1,280 columns the vector unit takes about 13 us for dx, unpack 7 and pack 5, one after the other.

`aten::rms_norm` is torch's `_fused_rms_norm` here, whose gradient is this kernel without a mean.

**A norm that no gradient follows.** Torch makes a layer norm by `native_layer_norm`, whose mean and deviation only a
gradient reads, and gives autograd that call. `aten::layer_norm` and `aten::rms_norm` have entries of their own for
gradients too (`KNN_COMPOSED`): where none of x, weight and bias needs one, has a tangent, or is a trace's, and no dispatch
mode is on (`alone`), the entry makes y itself, below autograd, and no statistics are made or written (`keep` in
`Bridge::normalize`). Anything else goes torch's way. The host's part of a one-tile call, in us, before and now:
`F.layer_norm` 6.9 and 5.1, `nn.LayerNorm` 11.0 and 7.2, `nn.RMSNorm` 9.4 and 5.7.

In a chain, with an earlier cut; before, the gradients were reductions and maps of several commands:

| Shape | dtype | forward | gradients |
|---|---|---:|---:|
| 128 x 65 x 256 | fp32 | 76 | 127 |
| 128 x 65 x 256 | bf16 | 40 | 88 |
| 4 x 1,024 x 1,280 | bf16 | 63 | 191 |

Against float64 on random inputs in fp32, the error's rms over the result's is at most 7.4e-08 for dx and 1.3e-07 for
dweight and dbias; in bf16 the results are within one rounding.

A core holds a whole tile row of x and g, so the arena bounds the width; past it reductions and maps make the gradients,
those of 1 x 2,048 x 4,096 in fp32 in 1,590 us. On a grid of 12 x 10 cores the widest rows are, in columns:

| Gradients of | bf16 | fp32 |
|---|---:|---:|
| weight and bias | 4,096 | 2,464 |
| weight alone | 4,480 | 2,624 |
| neither | 6,112 | 3,072 |

### Rows that lie otherwise

Rows that are not whole tile rows of matrices are brought into one matrix `[rows, W]` first (`Rows`,
`face/contract.cpp`; `Bridge::rows`), and a gradient that lies otherwise than x is brought to lie as x does: a read and
a write, where the reductions and maps took ten times as long and more. The gradient does need this move: with batch and
sequence exchanged, the 32 rows of one of its tiles belong to 32 tiles of x, so no other order of reading whole tiles
brings the two together. Other addresses would do only where the exchanged dims are whole tiles apart, and so x with two
dims exchanged is taken as it lies if its matrices are whole tiles. This is not rare: in `nn.TransformerEncoderLayer` with `norm_first=True` attention works
with the sequence first, and the first norm's gradient comes with batch and sequence exchanged. Under autocast these
norms are fp32, x and result, as torch has it for CUDA.

One P150A, HiFi2, weight and bias, microseconds of the card, before and now:

| Rows | dtype | x and g in order | g exchanged |
|---|---|---:|---:|
| 32 x 256 x 512 | fp32 | 148, 147 | 3,958, 270 |
| 32 x 256 x 512 | bf16 | 92, 91 | 3,802, 158 |
| 4 x 1,024 x 768 | fp32 | 113, 116 | 1,797, 201 |

A training step of four such layers, 512 wide, on 32 x 256 tokens: 73.8 ms before, 55.4 now.

### Over several dimensions

A layer norm over [C, H, W], or over [H, W], has a weight for each element, so no kernel makes all of it. The groups'
kernel (next section) makes the statistics and dx, a map the rest, reductions the weights' gradients (`Planes`,
`face/contract.cpp`). Whichever dimension lies innermost is taken as the kernel's columns, one group over the others, so
x stays where it is: from the host that is the width, from a convolution the channels. The weight is brought to lie as
one image of x does. Where that dimension has fewer than 16 elements all is reductions and maps. In bf16 the weighted
gradient goes to the kernel in fp32: rounded, it made dx's error 2.3e-3 instead of 1.7e-3.

One P150A, bf16, HiFi2, weight and bias, microseconds of the card, before and now:

| Image | Over | Forward, host | Forward, convolution | Gradients, host | Gradients, convolution |
|---|---|---:|---:|---:|---:|
| 8 x 96 x 56 x 56 | [C, H, W] | 266, 217 | 1,299, 268 | 800, 561 | 6,074, 862 |
| | [H, W] | 358, 184 | 348, 243 | 908, 533 | 2,686, 640 |
| 2 x 320 x 64 x 64 | [C, H, W] | 228, 181 | 1,282, 218 | 719, 656 | 4,447, 838 |

### Over groups of columns

`normalize_groups` (`norm/group_norm.h`, planned by `plan/group_norm.hpp`) is `torch.nn.GroupNorm` on images
whose channels are the tiles' columns, as a convolution leaves them. The smallest piece is a cell: the
fewest tile columns that hold whole groups. The cells of all images come in up to four turns: y of one
turn is written while the next is read. A core has at least 30 tiles of each turn, and a turn's tile columns
lie in all banks: of an image 16 tiles wide each is in one bank, and turns of four columns would read from
half the DRAM. The tiles of a turn are shared out evenly, each core's below one another in a tile column,
and a core reads its tiles once and keeps them. Mover A schedules the core: it reads, tells compute what has
landed, sends and hears the statistics, and says what to make next, so compute never waits for another core.
In a turn:

1. The vector unit adds up four tiles at a time as they land, by column: distances from a value near the
   column's, and their squares. Pack joins the columns of a group: elements, mean, squared distances.
2. Cores that share a cell send each other these three (`common/team.h`): each to its line of the team,
   then each line's sum to the other lines. All join them in the same order and get the same bits.
3. Pack makes one factor and one addend a column of the statistics, the weight and the bias, and the vector
   unit makes y of the tiles in L1. Of a run that does not fit, the rest is read a second time.

With nothing left to read mover A writes three of eight batches of y, which mover B alone would write at
313 GB/s. It does not where tiles are read twice: its writes are on the NoC of cores that still read, and a
cell that waits for these had its statistics 400 us after the others. Nor where a cell lies in one or two
banks and cores have many tiles (`choose_writers`). That is measured and not understood: 1 x 512 x 256 x 256
takes 362 us with mover A's writes and 310 without them, 1 x 512 x 128 x 128 99 and 82, while others gain up
to 14 % by them.

DRAM serves the grid's lines one after the other. A team's cores stand below one another in the grid, so
that no cell waits for the last line alone. With one turn that stays in L1 they stand along a line, so that
the lines served first write while the others read, but only if a line's tiles lie in all banks: 1 x 256 x 256
x 256 has a tile column a bank and takes 342 us so, 165 down the grid. The gradients (`norm/group_grad.h`) read
two tensors and have two turns at most.

The statistics lie dense, an image's from a multiple of four on. The planner gives dense rows, images of one row and
channels-first tensors to reductions and maps, but few of these come to it:

**An image that lies otherwise** is brought into a matrix with a row a pixel first (`Images`, `face/contract.cpp`;
`Bridge::pixels`): one from the host, a pixel shuffle's result, a slice. y lies so too, as after a convolution. The copy
is one read and one write, where the reductions and maps took ten times the kernel's time or more. Pixels may come in
any order, so an image with height and width exchanged is not copied. Three more forms lead to the same kernel:

- A batch norm is a group norm of one image, all images' pixels below one another, with a channel a group. Not on two
  cards that have half the images each: these combine their statistics.
- An instance norm without kept statistics is a group norm with a channel a group.
- Fewer than 16 channels leave tiles almost empty. Several such images are one image of all their channels, side by
  side, with as many times the groups; weight and bias are repeated and their gradients summed over the images.

**Halves.** Both kernels can stop early (`kNoResult`): mover A has nothing more made once the statistics, or the
gradients' sums, are whole. Without y the first gives the mean and the variance (`Device::statistics`), what a batch norm
over cards combines, and what `batch_norm_update_stats` asks for; without dx the second gives dweight and dbias, all that a
first layer needs. With a channel a group the other halves are maps, for each constant is one value a column: with r =
rstd, w the weight, S and B the sums dweight and dbias and n the pixels, y = x (r w) + (bias - mean r w) and dx = g (r w) -
x (r r w S / n) + r w (mean r S / n - B / n).

| Batch norm, bf16, us of the card | Whole | Statistics | Gradients | Their sums alone |
|---|---:|---:|---:|---:|
| 2 x 320 x 128 x 128 | 120 | 74 | 183 | 135 |
| 8 x 64 x 112 x 112 | 107 | 65 | 161 | 112 |
| 16 x 128 x 28 x 28 | 40 | 29 | 60 | 47 |

As reductions the sums of the first took 1,108. A batch norm with kept statistics is a map; of more than a million
elements its factor and addend are made once a channel by a small map before it: the first in 167 us, 302 before.

One P150A, bf16, HiFi2, microseconds of the card, weight and bias, before and now; "convolution" is an image as one
leaves it, "host" one that lies as torch has it on the host:

| Image | Norm | Forward, convolution | Forward, host | Gradients, convolution | Gradients, host |
|---|---|---:|---:|---:|---:|
| 2 x 320 x 128 x 128 | group | 112, 111 | 2,774, 280 | 174, 173 | 6,549, 346 |
| | batch | 275, 130 | 292, 299 | 991, 177 | 1,173, 348 |
| | instance | 320, 111 | 322, 282 | 1,073, 169 | 1,075, 339 |
| 16 x 16 x 112 x 112 | group | 71, 71 | 664, 194 | 111, 110 | 1,894, 234 |
| 16 x 3 x 224 x 224 | group | 904, 126 | 603, 119 | 2,599, 200 | 1,971, 198 |

What is left of the difference is the copy, 168 us of the first image's 280. Slower than before are two
forwards, whose gradients are faster: a batch or instance norm of a host image, a tenth in bf16 and a fifth in fp32 (2 x
320 x 128 x 128: 437, now 533), and a 3-D signal of few channels from the host (16 x 8 x 12,544: 164, now 341).

One P150A, bf16, HiFi2, 32 groups, weight and bias, microseconds of one command alone:

| Shape | Floor | Now |
|---|---:|---:|
| 2 x 320 x 128 x 128 | 84.6 | 108.8 |
| 2 x 1,280 x 32 x 32 | 21.2 | 31.6 |

One P150A, bf16, microseconds a call in a chain, on images as a convolution leaves them; before, in one turn:

| Shape | Before | Now |
|---|---:|---:|
| 1 x 512 x 128 x 128 | 129 | 109 |
| 1 x 512 x 256 x 256 | 455 | 392 |
| 1 x 256 x 512 x 512, tiles read twice | 777 | 743 |
| 1 x 128 x 1,024 x 1,024, tiles read twice | 1,971 | 1,915 |
| 2 x 640 x 64 x 64 | 81 | 70 |
| 2 x 1,280 x 64 x 64 | 140 | 121 |

In a chain, with the earlier cut; before it, four commands or more:

| Shape | bf16 before | bf16 | fp32 before | fp32 |
|---|---:|---:|---:|---:|
| 1 x 320 x 128 x 128 | 260 | 86 | 316 | 147 |
| 1 x 640 x 64 x 64 | 201 | 52 | 228 | 83 |
| 1 x 1,280 x 32 x 32 | 150 | 31 | 172 | 47 |
| 1 x 960 x 128 x 128 | 484 | 216 | 690 | 387 |
| 1 x 512 x 128 x 128 | 334 | 128 | 417 | 237 |
| 1 x 128 x 512 x 512 | 807 | 463 | 1,374 | 983 |

y is as near to float64 as the CPU's own, to one rounding in bf16; the statistics are fp32's whatever
x is.

**With a tail.** Between a group norm and a convolution often stands a silu that alone reads y. Where the caller says so
(`Bridge::normalize`'s last argument, `Tail` in `common/tail.h`; `_C.group_norm` from Python; eager calls never do) the
vector unit makes it of y before pack has it, by the map's own `silu_short` or `gelu_short`, and y itself is not
written. y goes into it as the fp32 it is, so the error is less than that of two calls: 1.7e-03 against 2.6e-03. relu,
an fp32 result, a layer norm, and a normalisation made of reductions and maps take the tail as a map or a map's step.

One P150A, bf16, HiFi2, microseconds of the card, silu:

| Image | Group norm alone | Group norm, then silu | One call |
|---|---:|---:|---:|
| 1 x 512 x 128 x 128 | 85 | 192 | 139 |
| 1 x 512 x 256 x 256 | 309 | 656 | 504 |
| 1 x 256 x 512 x 512 | 746 | 1,412 | 994 |
| 1 x 256 x 1,024 x 1,024 | 3,621 | 6,196 | 3,923 |
| 1 x 128 x 1,024 x 1,024 | 1,903 | 3,206 | 2,116 |
| 2 x 320 x 128 x 128 | 111 | 239 | 175 |
| 2 x 1,280 x 32 x 32 | 43 | 87 | 57 |

What is added to the norm is the vector unit's time, about 0.8 us a tile of a core for silu; where the tiles are read
twice much of it falls into the wait for DRAM.

## A scatter

`plan_scatter` (`plan/scatter.hpp`) writes updates to the places an index names: put, add,
multiply, larger, smaller. The index and the source become dense rows where they are not.
The target stays where it lies, whatever the dim: an element's place is computed from the
index's entry (`PlaceSteps`), and whole matrices of tiles by one index are runs of pages. As in
a gather, an index with stride 0 over a dim is one for all of it.

Two cases turn the target and back, where the moves are estimated to take less than they save.
One list of columns for all rows of a matrix becomes a list of rows. Updates as many as the
target's elements are turned to run along the last dim, for a block of them then lies in few
pages and its sender can sum it.

The data go from where the index lies to the core that owns their place in the target. The target is cut into groups
that are read and written together, a page, or for a matrix in tiles a section of a tile row, and a group belongs to
one core, so no two cores write one page. A section is 32 tiles side by side, or fewer where that spreads the groups
over more cores (`section_of`): of the widths with which an owner has at most two groups, the one with the fewest
tiles for the busiest owner, but none under 3 tiles, as each section of an update is work for its sender. 1,024 rows
of 8 tiles are 32 groups when whole, and 96 in sections of 3, 3 and 2 tiles. Every core takes an even share of the
updates, in blocks of at most 4,096: mover A reads a block's index and, for single elements, its source, sorts the
updates by owner and tells every owner with a write of 16 bytes. An owner takes its part of every block out of the
sender's L1, in the blocks' order, so the updates of a place are applied in the order of the index: the last of
several puts wins, and a sum's bits are the same every run. Then it reads the groups that have updates, pack adds in
32 bits, and mover B writes them. A row of a matrix is read from the source by its owner, so it crosses the network
once. A block of sums, largest or smallest whose elements crowd at most 8 pages is summed by its sender into pages of
sums, which cross instead of the updates; so are the rows that most of a block's updates reach, at most 8 of them, or
64 sections.

Where an owner's groups fit its L1 and its updates come in several rounds, the groups stay there until the end, and pack
adds the first updates while the next blocks come: an owner reads the rows of one piece, at most 32 KB, while pack adds
the piece before. A sum of bf16 is so rounded once. For fp32 this is done with at most four groups an owner.

A sender waits only for its two blocks to be taken, and an owner whose memory is full applies what it holds, which needs
no other core, so nothing waits in a ring. A core leaves once every owner has taken its blocks. A place outside the
target ends the command with an error; the other updates land.

One P150A, microseconds a call (`python tests/queue/scatters_in_torch.py`, in place), and what the time goes to, by
counters in the kernels:

| call | us | what limits it |
|---|---|---|
| an embedding's gradient, 4,096 rows of 1,024 bf16 into 32,000 | 610 | pack's adds into the rows, then the reads of their groups |
| 2^20 numbers into 2^24 places | 1,360 | the per-update work: senders sort, owners chain and apply; DRAM carries 134 MB and is not full |
| 32,768 rows of 256 bf16 into 1,024 | 830 | 120 to lay the source in rows, 180 until the first updates are with their owners, then pack's adds |
| 2^20 numbers into one page of them | 1,080 | the senders' partial sums, then the one owner that adds them |
| 4,096 rows into 65 of the 32,000 | 7,140 | the vector unit of the few cores that own them, about 4 cycles an element added |

Microseconds a call in a row, bf16 in tiles, in groups of 32 tiles whose owner read and added in turns, and now:

| updates | 128 | 1,024 | 4,096 | 8,192 | 32,768 |
|---|---|---|---|---|---|
| into 1,024 x 256 | 52, 46 | 127, 89 | 272, 154 | | 1,390, 842 |
| into 512 x 512 | | | | 1,233, 420 | |
| into 1,024 x 1,024 | | | | 1,403, 614 | |
| into 256 x 4,096 | | | 2,438, 965 | | |

An owner reads and writes a page by the lines its entries are in where they are fewer than 8, else
whole (4 and 14 were slower for the classes of an image). Where the updates are at least 4 an element, or 1 for a target of at most 8 pages, no
update crosses: each core adds into its own image of the target and the images are summed, for
20 us and 12 a page.

Microseconds a call in a row by the dim, fp32, before the target stayed in place and now:

| call | along the first dim | a middle one | the last |
|---|---|---|---|
| gather, all of 64 along the dim, 2^22 elements | 30,570, 670 | 372, 369 | 187, 188 |
| gather, 8 along it, 2^19 elements | 4,244, 134 | 1,789, 114 | 1,449, 110 |
| gather, one of 150 classes at 2^19 places | | 5,833, 1,290 | 1,591, 1,120 |
| put, one of 150 classes at 2^19 places | | 28,943, 2,030 | 3,209, 3,210 |
| add, all of 64 along the dim, 2^22 elements | 3,574, 3,415 | 3,124, 3,156 | 2,819, 2,823 |
| add, 8 along it, 2^19 elements | 1,604, 930 | 1,210, 951 | 957, 957 |
`tests/queue/scatters_in_torch.py` compares torch's gathers, scatters, index writes and the
gradient of the cross entropy with the CPU's, and prints what they cost.

Bags of many indices (`embedding_bag`, sum and mean, bf16, at most 8 places of bags x rows an index) are no scatter of
rows: the scatter makes how often each bag holds each row, and a product with the table ends it, as does its
transpose the gradient (`bag_counts`). A row that is not finite is taken out of that product and told to the bags that
hold it by two small ones (`bags_times`): 0 x inf would reach them all.

## A sort

`plan_sort` (`plan/sort.hpp`) sorts along one dimension; a topk is a sort that keeps the
first elements. The dimension becomes the last of dense rows, and a value a 32-bit key whose
order as an unsigned number is the order asked for: descending turns every bit, -0 is 0, NaN
is the largest. A key travels with its element's place.

A core sorts a run of a line, at most 24576 elements, on its pack CPU, digit by digit of 8
bits from the lowest: four passes for 32 bits, two for a bf16, one for a u8. Up to 24 elements
a pass are quicker sorted by their ranks: vectors count how many keys go before each. Short lines go
several to a core. A line of several runs goes by an exchange (below). A topk that keeps less than a quarter of
such a line, and a line that the cores cannot hold at once, have their runs merged, two and two a command: each
core makes a range of output pages, finds where the range begins in both runs by a search
through their banks, and then for each page a search in L1 says how many keys come from
which. Every run and every merge is cut at the elements asked for. Equal keys keep their
order throughout: digits are placed in order, and a merge takes the first run's first.

### A long line by one exchange

`sort_exchange` (`sort/exchange.h`) reads a line from DRAM once and writes it once. Its cores are a team, and each of a
core's three compute CPUs has a run and a range of its own:

1. Every CPU sorts its run in L1. A core merges samples of its three runs.
2. Every core takes all samples, and each CPU picks the first element of its range among them: a splitter, sent to all.
3. Every CPU halves its run for where each range begins.
4. Every core takes its ranges of all runs out of the other cores' L1, in the runs' order, and each CPU sorts one by the
   bits in which its keys still differ. Mover B writes them, to pages that begin and end anywhere.

Elements are compared by (key, run, place in the run), so equal keys are divided like any others and keep their order. A
splitter misses its rank by less than one step between samples in every run, so a core's share is at most
n / cores x (1 + cores / samples): the planner takes from 32 to 128 samples a run, the fewest with which that fits L1
(`most_taken`). On 120 cores a line of 2.8 M elements fits; a longer one is cut into such units, which are then merged.
Runs are sampled at different parts of a step, since runs that are all alike would else give the same few values.

No core waits for one that waits for it. There are four phases (runs sorted, splitters here, runs cut, ranges taken), and a
core waits only for what all others did in the phase before; nothing they do there needs a later one. What a core reads
stays as it is until every core has said that it took its ranges. The words that say so hold the command's number and the
unit's, so none is cleared and one of a later command is not taken for this one's.

How many cores a line gets is reckoned (`teams_of`): about 17 cycles an element and digit, 28 an element, and 3,200 for each
core of the team. 32 K elements are quickest on some 30 cores. Several long lines share the cores.

What the time goes to was not what it seemed. A load from L1 takes a CPU 6 cycles a word when four go together and 13 alone,
a store to a random place 8 to 10, and a count in a table in L1 16, but 4 on the stack, which is the CPU's own memory. The
tables lie there, and a digit is counted while the one before it is dealt.

| One P150A, us of a sort in a row, random values, by merges / by one exchange | 32 K | 256 K | 2 M | 16 M |
|---|---:|---:|---:|---:|
| bf16 | 309 / 160 | 1,015 / 410 | 5,154 / 1,401 | 48,684 / 20,695 |
| fp32 | 389 / 197 | 1,252 / 492 | 6,559 / 1,836 | 62,444 / 26,615 |
| int32 | 388 / 186 | 1,252 / 491 | 6,577 / 1,698 | 62,386 / 25,434 |

A topk leaves most elements out before it sorts. Of a run of 256 elements or more, and about five times
those asked for, the pack CPU takes the best of each of 64 groups (more for more than 51 elements), the elements
dealt to them in turn, and of these the k-th best: k elements reach that bound. A pass over the run
keeps what is better than it, and apart from these the places of the first k that equal it, which are in
order already. For the best 50 about 90 elements are left to sort, whether of 1,024 or of 11,264; 49 of a
line that ascends; up to 300 where the best all lie in one group. The runs are then merged as those of a sort, a round of 9 us at k
= 50. One core that takes the best k of all runs instead is quicker below k = 20 only.

A topk of up to 64 of bf16 rows in whole tiles, 4,064 elements long at most, stays in tiles
(`topk_tiles`: `sort/best_tiles.h`, planned by `plan/topk_tiles.hpp`), and the vector unit sorts. The
unpacker turns each tile, so that a column of Dst is a row of the input and 32 rows are sorted at once, by the
same comparisons whatever the values. A word is an integer: the value's 16 bits above, the place below, so equal
values are taken in the order of their places. Dst keeps the best 32 or 64 of each row, sorted. A new tile's 32
are sorted the other way round, the better of each pair stays, and merges put these in order. After a line's
last tile the vector unit parts values from places and turns them back; the values are packed as tiles where the
result lies in tiles, and the pack CPU lays the places out as dense rows. A line of tiles is one core's: few long
lines are quicker the way above, and the plan compares the two times. NaNs of different bits come in the order
of their bits.

The times of the next two tables are `python docs/measure/operators.py --set orders`'s, both of a call in a row: ours
called from Python, TT-NN's with its tensors in DRAM called from Python or as a trace of 32 calls, whichever is less.

| One P150A, us of a topk 50 of bf16 rows, ours / TT-NN's | x 320 | x 1,280 |
|---|---:|---:|
| 32 rows | 23 / 79 | 62 / 334 |
| 512 rows | 23 / 81 | 62 / 333 |
| 2,048 rows | 24 / 82 | 63 / 337 |
| 16,384 rows | 83 / 394 | 283 / 1,660 |

What a sampler asks for, on the lines of a vocabulary's logits (`cumsum` over dense rows):

| One P150A, us of a call in a row, ours / TT-NN's | 1 x 32,000 | 1 x 151,936 | 8 x 32,000 | 8 x 151,936 |
|---|---:|---:|---:|---:|
| topk 50, bf16 | 88 / 165 | 110 / 698 | 110 / 178 | 195 / 715 |
| topk 50, fp32 | 98 / 9,191 | 119 / 43,562 | 118 / 9,196 | 194 / 43,556 |
| sort, descending, bf16 | 307 / 3,155 | 735 / 64,093 | 779 / 3,157 | 2,143 / 64,097 |
| sort, descending, fp32 | 375 / 7,705 | 878 / 71,893 | 920 / 7,706 | 2,837 / 71,887 |
| cumsum, bf16 | 35 / 410 | 72 / 1,936 | 85 / 411 | 260 / 1,938 |
| cumsum, fp32 | 29 / 30,476 | 62 / 144,454 | 69 / 30,934 | 214 / 146,854 |

`tests/queue/sorts_in_torch.py` compares sorts and topks with the CPU's and prints what they
cost.

## A search

`plan_search` (`plan/search.hpp`, `search/`) tells for each element how many of a sorted line lie before it
(`searchsorted`, `bucketize`), or whether it is there (`isin`). Of a matrix each line has its own elements. Lines and
elements become the 32-bit keys of a sort; a NaN that is sought lies behind all, as in torch, and NaNs in a line are its
largest. An element stays with the core that read it, so no values make one core slower than another.

Where the line's keys lie is chosen by what each way is reckoned to take:

| the line | what a core does |
|---|---|
| held whole, at most 131,072 keys | reads it, makes the keys itself or reads them from a first command that made them once for all, and halves over them in L1. Short lines are held many at once and their elements share batches |
| longer | a first command writes its keys and every 16th of them (or 32nd, to 1,024th) as samples. A core holds the samples; halving over them names a block, which is read from DRAM and halved too |
| long, and few elements | halves over the line where it lies, one read an element and step |

All three compute CPUs halve, each over its part of a batch of at most 1,024 elements. Unpack and math take four elements
side by side, so that four loads are under way together, and keep 256 keys of a long line on their stacks, which are their
own memory. Pack loads from as many places as a vector has lanes, and has nearly half of the elements. Both movers read
blocks, each for half a batch, while compute halves for the next batch: three are under way.

No core writes to another or waits for one, so there is no ring between cores. Within a core mover A gives compute its jobs
in one order and compute does them in it; mover A waits only for what a job given before makes, and before it puts other
keys in a slot it gives the jobs that end every batch begun. Before it leaves it takes every word mover B sends: one left
in the ring would be the next command's. Samples lie in L1 as they will in DRAM, modulo 16: with a wide step a page has
fewer than four.

| One P150A, us of a call in a row, 2^21 fp32 in a line of | 128 | 4,096 | 65,536 | 2^19 | 2^21 | 2^24 |
|---|---:|---:|---:|---:|---:|---:|
| searchsorted, before / now | 4,130 / 519 | 4,134 / 546 | 4,237 / 776 | 5,088 / 2,450 | 8,496 / 2,806 | 43,104 / 3,772 |
| bucketize, before / now | 4,103 / 519 | 4,104 / 545 | 4,184 / 776 | 5,052 / 2,434 | 8,448 / 2,799 | 43,081 / 3,789 |
| isin, before / now | 5,963 / 648 | 9,297 / 721 | 10,092 / 1,066 | 11,593 / 3,012 | 16,156 / 4,487 | 63,140 / 17,814 |

Before is one sort of both together and a running sum. `isin` sorts its tests first, which is most of it in the long lines;
where tests x elements are at most 2^20 each test is held against every element instead. Beyond 131,072 keys most of the
time goes with the blocks, a read of DRAM for each element.

Others, before / now: 1,024 in 1024, 1,046 / 15; 1,024 in 65536, 1,242 / 24; 1,024 in 2097152, 1,260 / 95; 1024 lines of 2048, 8,552 / 960; 8 lines of 262144, 102,608 / 2,630; 65536 lines of 32, 3,700 / 670.

`tests/queue/searches_in_torch.py` compares searches with the CPU's, beside every limit above, and prints what they cost.

## A running sum

`plan_scan` (`plan/scan.hpp`) gives the running sum, product, maximum or minimum along one
dimension, which becomes the last of dense rows. A core makes a range of the result's pages
on its pack CPU, one element after the other in 32 bits, and rounds what it writes once. The
range may begin inside a line, so a core first needs what the line comes to before it. Where
a line is no longer than a range, the core reads the line from its start and writes only its
own part. Where it is longer, a command before makes every core run over its range and leave
what its last line comes to there, 64 bytes a core; each core then joins those of the cores
before it, back to the line's start. Of equal maxima the last one's place counts, and a NaN
stays.

A sum or a product of bf16 or fp32 along one of the last two dimensions, from whole tiles into
whole tiles, does not leave them: `scan_tiles` (`scan/tiles.h`, planned by `plan/scan_tiles.hpp`,
which `plan_scan` asks first).

- A line of tiles, down a matrix or across it, is one core's. Mover A brings its tiles by four, and
  what the line came to so far stays in the vector unit's registers from tile to tile.
- The vector unit takes four rows of all 32 columns, turns the four vectors so that each is one row,
  adds each row to the one before it, and turns them back. Every sum is made in fp32; a bf16 result
  is rounded once, to nearest even. Along the rows a tile is turned before that and after it: a bf16
  by the unpacker on its way in, everything else inside Dst.
- As few cores work as the busiest one's share allows: 128 lines go to 64 cores by two, since of 120
  cores the 8 with a second line would end alone.
- A line is not dealt over cores. A tile takes 0.29 us down, and across 0.32 in bf16 and 0.46 in
  fp32; over dense rows all cores share a line, and a call takes 50 us and 0.2 for each tile of the
  tensor. The planner takes the quicker, the latter only for one or two lines of hundreds of tiles.

One P150A, microseconds of a call in a row, bf16 and fp32:

| Shape | Dim 0, bf16 | Dim 0, fp32 | Dim 1, bf16 | Dim 1, fp32 | Over dense rows, bf16, dim 0 and 1 |
|---|---:|---:|---:|---:|---:|
| 32 x 1,280 | 4.7 | 4.5 | 17.4 | 23.0 | 33, 80 |
| 1,024 x 1,280 | 14.6 | 26.7 | 17.5 | 25.6 | 221, 237 |
| 4,096 x 1,280 | 51.9 | 106.6 | 59.4 | 114.4 | |
| 16,384 x 1,280 | 225.6 | 427.5 | 216.7 | 439.1 | 2,978, 2,746 |
| 16,384 x 320 | 154.9 | 143.0 | 56.3 | 109.9 | 852, 725 |

Along a dim before the last whose lines do not lie so (dense rows, or a dim before the last two), everything behind
the dim is taken as one row of a matrix in tiles first (`scan_by_columns`): a sum goes down it as above, an extreme's
turn to rows goes by blocks. 205 x 8 x 1,280 along dim 0, bf16: a sum 6.7 ms before, 0.11 now; `cummax` 13.1, 1.8.
Lines of fewer than 8 elements do not pay for it: 2 x 1,024 x 1,024 along dim 0 still takes 0.9 ms.

`tests/queue/scans_in_torch.py` compares them all with float64 on the CPU, samples tokens from a
distribution, and prints what they cost.

## A triangular solve

`plan_solve` (`plan/solve.hpp`) gives X of A X = B for a triangular A of at most 64 rows; the face
solves more rows in halves with a matmul between (face/linear.cpp). A and B are read in fp32 tiles,
moved into such tiles first where they lie otherwise. A part is up to four columns of tiles of one
matrix of B, the eight tiles that Dst holds in fp32; a core makes whole parts, and no part waits for
another (`solve/solve.h`).

- Mover A brings a part and, once for a matrix, its factors; mover B writes the result.
- The vector unit turns every band of four rows, so that a vector is a row of a tile, and takes the
  rows already solved off the row at hand, one after the other.
- Math's CPU reads each factor in L1 and gives it to the vector unit as an immediate. The multiples
  are added up from 0 and B comes last, which loses fewer bits.
- A diagonal's reciprocal is a long division on math's CPU, the nearest fp32. A subnormal counts
  as 0, as an input and as a result.

`tests/queue/solves_in_torch.py` compares the operators made of it with the CPU's.

## The places of what is not 0

`plan_nonzero` (`plan/nonzero.hpp`) takes two rounds, since the size of the result is a value.
A command counts what each page of the source has; the sum of the counts is the one number
the host waits for. It makes the result, dense rows of 32-bit places, and a second command
gives each core a range of its pages: the core adds up the counts until it meets its first
place, reads only the source's pages that hold its own, lists the elements found in vectors
and writes their places along each dimension. `scans_in_torch.py` compares this too.

## Which boxes stay

`plan_nms` (`plan/nms.hpp`) answers torchvision's `nms` for up to 32,768 boxes that are sorted already, in two commands
of `nonzero`'s handler. First each core takes pages of boxes and writes for every box a bit for each earlier one: whether
the two overlap too much. Then one core goes through the bits in order; a box stays when none of the earlier ones that
stay has a bit, and its flag is written. The face sorts before and lets `nonzero` list the flags after; of more boxes it
takes those that stay and the next ones, again.

The answer is the CPU's, ties included. torchvision compares inter / all, rounded to fp32, with the threshold t. That is
over t where the quotient is over the middle between a, the least fp32 over t, and the fp32 before it. Pack computes
inter - a all in one rounding, which is exact where the two are that near, and compares it with -(half a step) all: no
division, and no case by itself.

| boxes | stay | us on a P150A | the overlaps | the walk | a CPU, us |
|---|---|---|---|---|---|
| 600 | 508 | 421 | 130 | 52 | 1,670 |
| 4,500 | 2,650 | 2,042 | 683 | 929 | 90,900 |
| 9,000 | 4,370 | 6,100 | 2,430 | 3,144 | 233,000 |
| 25,000 | 9,177 | 40,300 | 17,975 | 21,487 | 1,280,000 |

## Block floats

`recode` writes a storage of tiles to another of the same shape, one of the two in bfp8 or bfp4 (plan/recode.hpp). A page
is a page there: mover A reads eight, pack changes them, mover B writes them, in two halves of the arena. Pack goes
element by element in whole numbers, by the code that the host has for its own pages (recode/block_float.h), so both make
the same bits. The packer's own conversion is not used: it rounds ties away from zero, makes a bfp4 out of a bfp8, and
takes an fp32 through bf16. A tile's places past the tensor's rows and columns hold anything, and here they are made
zero; so a product by such a weight has nothing to clear in it. 4,096 x 4,096 elements take 5 ms on 120 cores.

A product takes a block float for `b`, in SrcA, turned or not. A tile of it is 1,088 or 576 bytes, both multiples of 64,
so tiles lie side by side in L1 and in a bank as others do; the planner prices its casts by those bytes.

## Windows of an image

An image is tiles of 32 pixels in a row by 32 channels, and what a pooling does to one channel it does to all. So a
tile row of the result is made of whole tile rows of the image, and one core makes it for many channels:

- **Weighed** (an average): the sum of M x over the image's tile rows x, a product of the matrix unit. M, 32 by 32,
  holds the taps' weights, and its zeros are what no tap takes. A weight in SrcB has seven bits at HiFi2, so one that
  does not fit is split in two tiles.
- **Moved** (the largest, a nearest resizing): a tap's pixels are moved to their places a row at a time, and the vector
  unit keeps the larger, a tap after the other. The moves are recorded once a call, eight pixels with one step in the
  image and one in the result; a run of pixels is then an address and a replay. The maker tries steps and takes those
  with the fewest runs: an image made twice as wide shows each pixel in two places side by side, so with steps of 1
  and 2 a tile takes 4 to 7 runs, and by 1.5, 1.25 or 2.3 it takes 9 to 11. The rows go from SrcB (`MOVB2D`): `MOVA2D` loses half of them.
  With the places asked for, the low half of a register holds which tap it was, so that the first of equal values
  wins, and of NaN the last, as in torch; without them there is half the work.

`WindowMaker` (`plan/window.hpp`) makes the table: for each tile row of a result its pattern, M or the runs, and the
first of the image's tile rows it takes. Rows often have the same pattern, so few are kept; the table stays in the
card's DRAM for the next call of that shape. Mover A keeps a ring of the image's tile rows in L1, mover B brings the
patterns and writes the results, and it orders a row only when its results have room.

An image made twice as high and wide is four pages written for one read. All of them by mover B's NoC, the median
core of 1 x 320 x 256 x 256 ended after 454 us and the last after 750, still writing. So where more goes out than
in, mover A writes a part of the results, as much as makes both NoCs carry the same: 3 groups in 8 here. Pack and both
movers count the groups alike (`WindowTurns`), A writes only while it waits for something else, and tells B by a word in
L1 how many it has sent, for a row's place is free when both have written. In a row of calls: 630 us to 580. A core with fewer than four tiles
leaves them all to B, since the tokens would cost more. Pack's tokens for A are the product's, `results_a`,
which the command leaves at its first place.

A resizing, its gradient, an average or a maximum is a list of taps a dimension (`Weighing` of the bridge), made once for
its sizes; without weights the largest is kept, and of one tap the pixel is moved as it is.

**All dims at once, or one after the other** (`face/pooling.cpp`). A table of an image has a row for each 32 pixels of the
result, and an image of 4 channels fills an eighth of its tiles. But a plane [H, W] as it lies in tiles is an image of H
pixels with W channels. So a pool over H is this kernel's case of one dimension, on whole tiles where they lie, with a row
for each tile row of the result: 22 for 1,408 to 704. Then the plane is turned, and W goes the same way. What is taken
at once: 16 channels and more, taps whose product is at most three times their sum (3 x 3, 2 x 2, 4 x 4), and a table of
few rows that differ (`kMostRows`, `kMostRead`). A dimension that is no side of the tiles, a depth, is picked in whole tiles.

- Rows of a table are numbered by what they take, counted from the first place of the image they take
  (`WindowMaker::part_of`), so a pattern is made once however large the image is.
- **Long windows.** A maximum of k taps that overlap is two levels: of m places side by side, then of those m apart. `cut_of`
  counts the taps and picks m. More than 255 taps are levels too. A window as large as the dimension is a reduction.
- **Places, one dimension at a time.** The kernel tells the place in its own dimension. The place in the dims behind it is
  that of the row it names: each of the window's rows is picked and the one whose number it is stays (`followed`), which
  for 2 x 4 x 704 x 704 takes less than a gather of as many; where little is left it is one gather.
- **fp32** has no such kernel. Up to four taps are rows picked, and a map of them; more are products with the weights, for
  a part of the result at a time with what that part takes. Few taps of an image with whole tiles of channels go at once:
  a maximum by the kernel below, an average as a convolution with ones. That is for whole tiles alone: a depthwise product
  of 4 x 112 x 224 x 224 took 99.6 ms, of 128 channels 2.6.

us in a row on one card, before and after:

| | bf16 | fp32 |
| --- | --- | --- |
| max_pool2d, 3 x 3 at stride 2, 2 x 4 x 1408 x 1408 | 2,601 -> 418 | 7,153 -> 2,145 |
| the same, with places | 3,229 -> 2,031 | 7,153 -> 3,797 |
| avg_pool2d, 3 x 3 at stride 2, 2 x 4 x 1408 x 1408 | 2,145 -> 376 | 75,209 -> 2,076 |
| bilinear by 0.6, 1 x 64 x 2047 x 2047 | 531,161 -> 5,993 | 595,997 -> 28,993 |
| adaptive_max_pool2d to 1 x 1, 2 x 64 x 224 x 224 | 30,026 -> 235 | 18,867 -> 297 |

**An image of several.** A transposed convolution at stride s, and the gradient of a convolution's input, is a
convolution at stride 1 to s x s images side by side in the channels, and these shuffled into one: pixel (y, x) of the
result is pixel (y / s, x / s) of image (y % s, x % s). Phase p of a weight, its taps p, p + s, .., makes image p, with
the taps turned round (`Phases` of the bridge). The bias is in that product, once a phase, so the result is rounded
once. The shuffle is a table of moves as any other. `WindowPlanes` counts the tile rows of all the images as one
image's, a line of pixels at a time, so ring, patterns and compute know nothing of them; only the movers turn a row's
number into a page. An axis with `out_planes` goes the other way, from one image to several. A result's tile row that
takes nothing, where no tap reaches, waits for no row of the image.

Whole tiles are moved, so an image's channels must be whole tiles; the phases of a depthwise convolution are, once 32
of its groups are taken as one with zeros between them. Other channel counts, fp32, and a stride that meets a dilation
go the older way (`composed_input_grad`). The phases' weight is a kept copy, and with one group in each it is made of
the one that a forward pass has laid, by moves of whole tiles: 30 to 55 us for the 3 x 3 weights of ResNet-18, at each
training step.

`pixel_shuffle` has its s x s images one channel apart, not side by side. A 1 x 1 convolution in groups of 32 s x s
channels puts them in order, s x s products a tile (`Bridge::dealt`), then the same shuffle follows; `pixel_unshuffle`
is both the other way round.

us in a row on one card, before and after:

| | 1 x 320 x 64 x 64 | 16 x 64 x 64 x 64 |
| --- | --- | --- |
| conv_transpose2d, 2 x 2 at stride 2, a bias | 2,021 -> 126 | 6,007 -> 324 |
| the same, 3 x 3 | 518 -> 206 | 1,008 -> 423 |
| the same, 4 x 4 | 600 -> 212 | 1,267 -> 419 |
| pixel_shuffle by 2 | 1,737 -> 146 | 5,323 -> 411 |
| the input's gradient of a 3 x 3 at stride 2 | 124 -> 81 | 189 -> 120 |

## Max pooling of rows

`plan_pool` (`plan/pool.hpp`) takes one to three dimensions, the image and the results in
dense rows with the channels last. A core makes a range of the results' pages: mover A brings
the rows of the source under a piece of a row of the result, and the pack CPU goes through
each window with a vector of channels at a time. It compares integers in the order of the
floats, so that the first of equal values gives the place, and a NaN, the last one, wins as in
torch. A piece whose rows do not fit L1 is folded in several tasks, a row too wide in parts.

The gradient is a scatter of the result's gradient to the places. The result's pages bound the
cores at work, so it takes few taps of a window or windows side by side, whose lines one core holds.
It is fp32's and the integers' alone.
`tests/queue/pools_in_torch.py` compares values, places and gradients with the CPU's, those of averages and
resizings too, trains a small network on both and prints what a pooling costs.

## Softmax and the normalisations

`plan/norm.hpp` plans them as reductions and maps of one call. A normalisation is one reduction
that gives the mean and the variance (of the squares alone where the mean is taken as 0), a map
of these alone that makes the factors of `y = x times + plus`, and the map to the result;
a softmax over the last dimension of tiles is a command of its own (below), any other the largest
value, the sum of the exponentials from it, its reciprocal and the map; the gradient of a normalisation is two means over the normalised dimensions, a map, and a sum for
each of the weight and the bias. A result lies as `x` does, in tiles or in rows. Statistics are fp32. `tests/queue/norms_in_torch.py`
runs them from torch at a model's shapes: largest error over largest value at most 4.1e-07 in fp32,
gradients included. In bf16 a normalisation, its gradients and a softmax are within 3.6e-03, one
rounding; the gradient of softmax over channels is within 5.4e-03 and of log_softmax 8.3e-03, for
it starts from a rounded result.

### A softmax over rows

`softmax` (`norm/softmax.hpp`, planned by `plan_softmax_rows`) takes `log_softmax` too. Its movers and its
block are the row normalisation's: a core holds a whole tile row in L1, reads it once and writes y over it.
Compute brings the row into the registers three times:

1. each row's largest value m, by lanes as the tiles land, then of the lanes;
2. exp(x - m), kept in L1 as fp32, and their sum;
3. each of them times 1 / sum, rounded once. A logarithm keeps no exponentials: it brings x again and takes
   off m, then the sum's logarithm.

The exponential for a bf16 softmax is attention's, within 1e-4; a logarithm and fp32 take one within 2e-7 near m, for
a logarithm near 0 shows the sum's error. Elements behind the last column count as -infinity. A row whose
largest value is not finite is NaN, as in torch.

One P150A, microseconds of the card for one call (error: the difference's norm over the result's, against float64,
the same in both forms):

| | Reductions and maps | `softmax` | error |
|---|---:|---:|---:|
| softmax, 8 x 1,024 x 1,024, bf16 | 537 | 97 | 1.7e-03 |
| its logarithm | 449 | 114 | 1.6e-03 |
| softmax, 8 x 1,024 x 1,024, fp32 | 568 | 169 | 1e-07 |
| softmax, 2 x 8 x 1,024 x 1,024, bf16 | 961 | 185 | 1.7e-03 |
| softmax, 1 x 1,024 x 1,024, bf16 | 201 | 37 | 1.7e-03 |
| logarithm, 16,384 x 65, fp32 | 245 | 52 | 4e-08 |

Of the first line's time (`docs/measure/cores.py softmax`) the last core to end, with two tile rows, spends 52 us with
the units and about 36 waiting for its tiles from DRAM; entering and leaving take 3.

Reductions and maps are taken where a tile row does not fit the arena (with its exponentials in fp32: from about 130
tiles in bf16, 4,200 columns; a logarithm from about 400 tiles), and for few rows so long that all cores on
pieces of them are quicker.

`softmax_backward` (`norm/softmax_grad.hpp`) makes the gradients from g and the result y: y (g - sum(g y)), and of a
logarithm g - exp(y) sum(g). A core holds a tile row of g and behind it one of y; the sum is added up as the tiles
land, then both come again and the result replaces g. In microseconds of the card, reductions and maps before:

| | Reductions and maps | `softmax_backward` |
|---|---:|---:|
| softmax, 8 x 1,024 x 1,024, bf16 | 470 | 134 |
| its logarithm | 328 | 147 |
| softmax, 8 x 1,024 x 1,024, fp32 | 616 | 258 |
| logarithm, 16,384 x 65, fp32 | 131 | 58 |

A row of about 200 tiles in bf16, of 100 in fp32, no longer fits and takes a reduction and a map.

## Tests

`tests/kernels/test_move.py` draws random views, writes, concats and gathers of rank 0 to 6, and
larger moves between views as products, splits and permutes leave them, and compares them with
numpy, bit for bit. Without `--card` the reader's own code runs on the host.
With it, the cases run in one card job, which `NN_ON_CARD` may start (a queue's command) and
which holds the card only to send, run and fetch. The image is made for the bank address a
session gives the arena, asked of a card once and kept in the tests' folder (`NN_TEST_BASE` says
it without asking).

`tests/kernels/test_contract.py` draws products and convolutions, compared with float64.
That check runs a core's movers one after the other, so it cannot see one write where another reads.
`tests/kernels/in_a_row.py` can: on a card, small products, convolutions and attentions straight after other
commands, every result bit for bit the one of an idle card (24,000 calls in 50 seconds).
`tests/kernels/test_threads.py` runs the product's compute code as it is, a thread for each of a core's three CPUs, each
late now and then at random, for convolutions and their weights' gradients, and compares what unpack sends with what math
takes: on a card a difference is a hang.
`tests/kernels/test_flow.py` runs the waits of `attention/flow.h` for whole grids and several commands in a row, with
writes and wakes that land late: how an attention's rows and keys are dealt to cores, and whom each wakes. The deal is
that of `attention/schedule.h`, worked out from measured costs.
`tests/kernels/test_cuts.py` holds the cut that is picked against every cut that fits, for 1 to 10 heads, 64 to 640 wide.
`tests/kernels/test_grid.py` runs the attention kernel's own code for whole grids, a thread for each CPU of each core,
with reads, writes and wakes that land late, and compares the results with float64. The grid is that of a second card,
where a core's rank among all cards is not its rank on its own. Its second part takes waits out of the code one at a
time, and each must show.

**At most 255 reads under way of one transaction id.** The hardware's counter of an id goes round to 0 at 256, and
then says that all have landed. A product of an input whose rows lie turned asked for a thousand under one id, and some
of its calls were made of what the core's memory held before, without an error. What asks for more than that takes its
reads from a `ReadRoom` (`contract/pages.hpp`), which waits where there is no room; the tests' host card counts the
reads of each id and stops at the 256th.

`tests/kernels/test_map.py` does the same for maps: without an option the inputs' way to the
outputs, on the host; with `--card` the same on a card; with `--steps` random programs of
integer steps, bit for bit; with `--ops` each operation against float64. `bench_move.py` and
`bench_map.py` print times. `test_reduce.py` plans random reductions, and with `--card` runs and
judges them; `bench_reduce.py` prints their times.

`tests/queue/poisoned.py` finds what reads memory nothing has written: every family at drawn
shapes, with the cards' working memory as it is, filled with NaN and filled with 1e30, all three bit
for bit the same (3,900 cases in 50 seconds). `--run nan SCRIPT` runs any script so.
It is `komorebi_nn.poison(value)`: from then on a command fills the arena of the cores the next one
takes, and a call's scratch storages are filled when they are made. `poison(value, only=n)` fills the arena
before one command alone, which tells which one is at fault; where none is, it is the scratch.

`tests/kernels/test_rare_steps.py` sees that each step of a map has its code in one place, always in
memory or in the overlay: a step in neither would do nothing, and say nothing.

`tests/kernels/test_kept_pages.py` looks at the plans of reductions element by element, on the host in
eight seconds: pages kept for their next use must hold what each page they stand for holds, and every core that
shares a group must have a page of it. What it finds can be a plain wrong value, which no filling shows.

```sh
export PYTHONPATH=src
python tests/kernels/test_move.py --cases 3000
python tests/kernels/test_move.py --cases 3000 --card
python tests/kernels/test_map.py --steps --cases 1000
python tests/kernels/test_map.py --ops
python tests/kernels/test_reduce.py --cases 1500 --card
```
