---
title: The kernels
summary: How a call becomes commands - storages, views, the planners, the descriptor a command carries, and how the moves run.
---

# The kernels

`src/komorebi_nn/kernels/` holds a folder a family. A family is a planner on the host, one
Komorebi class in the runtime's form, and the C++ its handlers run. Nothing is built for a
size, a rank, a stride or a dtype: they are words of a command's descriptor.

| Folder | What |
|---|---|
| `common/` | the descriptors (`nn_abi.h`), the walk over a view, the tokens the CPUs of a core pass |
| `plan/` | the planners: plain C++17 headers, no torch and no Komorebi types |
| `move/` | strided copies: views, writes through views, concat, gather, layout changes |

## Storages and views

A page is 1,024 elements in both layouts, and page p of a storage is in DRAM bank p % banks at
bank address `address + p / banks * page_bytes`.

- **tile**: the last two dimensions in 32 x 32 tiles, a page a tile, matrix after matrix. A tile
  is four 16 x 16 faces, row-major. A tensor of one dimension is one row. The padding of the
  last tiles has no defined value.
- **row**: dense. Element l of the row-major order is element l % 1024 of page l / 1024.

A view is sizes, strides and an offset in elements of the storage's row-major order, whatever
its layout; strides may be 0 or negative. Elements are bf16 (2 bytes), fp32 and i32 (4) or u8 (1).

## Planning a call

```cpp
#include "plan/move.hpp"

nn::plan::Card card{cores, banks, scratch};
std::vector<nn::plan::Command> commands;
nn::plan::plan_move(from.sizes, from, to, card, commands);   // out = view, or a write
nn::plan::plan_concat(inputs, dim, to, card, commands);
nn::plan::plan_gather(from, dim, index, to, card, commands);
```

`from`, `to` and `index` are `View`s of `Store`s. A plan adds commands to the list. Each gives

- `kernel`: the handler to run (`Kernel::move_copy` is `Move.copy`, `move_pages` `Move.pages`);
- `cores`: it runs on cores 0 to cores - 1;
- `block`: the descriptor, sent as the command's block;
- `reads` and `writes`: the bank addresses of the storages it reads and writes. A command runs
  after the earlier ones that write a storage it names, or read one it writes.

An empty list: the call has nothing to do. `card.scratch(pages, page_bytes)` is asked for a
storage when a call needs one between two of its commands. `takes(use, view)` says whether a
call reads a view as it lies.

Within a command a page is written by one core. A core that writes part of a page reads it
first and keeps the rest.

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

When every target page is one page of the source (`Move.pages`), mover A reads it into the slot
and mover B writes it; compute has no part.

A gather's index is read by mover A in pieces of 128 elements. A value outside the dimension
ends the command as given up.

## Tests

`tests/kernels/test_move.py` draws random views, writes, concats and gathers of rank 0 to 6 and
compares them with numpy, bit for bit. Without `--card` the reader's own code runs on the host.
With it, the cases run in one card job, which `NN_ON_CARD` may start (a queue's command) and
which holds the card only to send, run and fetch. The image is made for the bank address in
`NN_TEST_BASE`; the job stops and says the right one when the card gives another.

```sh
export PYTHONPATH=src
python tests/kernels/test_move.py --cases 3000
python tests/kernels/test_move.py --cases 3000 --card
```
