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
(`--cards 0` or `--cards 0,1` for one of these). Where that is done already it says so in a few seconds. `kmr prebuild
--cards 0 your_script.py` on a script that uses Komorebi-NN builds the same at the script's first use of a card and
ends the script there.

A kernel of your own (`komorebi_nn.kernel`) is built at its first call, about 4 s of compiling. `build` takes that
ahead, and under `kmr prebuild` off the card, when it stands before the script's first tensor on `tt`:

```python
matmul = komorebi_nn.kernel(MatMul, y=lambda x, w: (x.shape[0], w.shape[1]), K=lambda x, w: x.shape[1] // 32)
matmul.build(((1024, 512), torch.bfloat16), ((512, 640), torch.bfloat16))
```

A class with a thread is built for each set of shapes, one with a handler for the types alone (and for a tensor's width,
where it reads rows of tiles). Some 45 of them are held at once, in 4 MiB of each of a card's DRAM banks; of threads over
large tensors fewer, since their tables lie in the cores' memory. The next one takes the place of the one not used for
longest; when that is called again it is put back in 0.2 s, on two cards 0.5 s, and nothing is compiled. On several
cards each card computes the whole result from whole inputs, wherever those were.

## Where it is kept

What is built is kept in two folders, and a later run finds it when it looks in the same ones:

- Komorebi's cache: `KMR_CACHE`; unset, `build/komorebi` in a Komorebi clone installed with `-e`, else
  `~/.cache/komorebi`;
- tt-metal's cache: `~/.cache/tt-metal-cache`, or under `TT_METAL_CACHE`.

With neither variable set, a prebuild and a run use the same folders. When a job queue or a wrapper sets one for the
run, set it for the prebuild too.

## Logs

What the build and tt-metal report, the kernel and L1 tables and tt-metal's log lines, goes to
`komorebi-nn-card<N>.log` in Komorebi's cache, written anew by each process; a card that does not open prints the file's
path. Komorebi's own examples print their report; Komorebi-NN keeps it in that file. When `TT_LOGGER_FILE` is set,
tt-metal's lines go there instead.

## Environment variables

| Variable | What |
|---|---|
| `KOMOREBI_NN_DEVICE` | `host` runs the calls on the CPU, without a card |
| `KOMOREBI_NN_CARDS` | how many cards the first use opens |
| `KOMOREBI_NN_CPU_FALLBACK` | `1` runs an operator without a kernel on the CPU |
| `KOMOREBI_NN_FIDELITY` | how many phases multiply two bf16 where no `numerics()` says it: `LoFi`, `HiFi2`, `HiFi3` or `HiFi4`; unset, `HiFi2` |
| `KOMOREBI_NN_MEMORY` | bytes to use of each card; unset, all |
| `KOMOREBI_NN_SPLIT_FROM` | the size from which a tensor is split over two cards |

`komorebi_nn.fallback_counts()` says what ran on the CPU, and `komorebi_nn.counters()` what the cards ran and exchanged.

## Tests

`pytest -n 8` opens no card. The tests of the queue build against tt-metal's headers: `komorebi-runtime`, or a source
tree named by `TT_METAL_HOME`.

`tests/face` compares every operator in torch's own operator database, small networks and their training with the CPU, on
one pretended card and on two. `KNN_ALL_SAMPLES=1` runs all of torch's samples.

Before a release every sample runs on the cards themselves, on one and on two: `tests/face/operators_on_cards.py` says
how, in parts of under two minutes, and lists what is wrong, what a card refuses and what ran on the CPU instead.
