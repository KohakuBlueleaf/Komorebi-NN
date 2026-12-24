# Komorebi-NN

A PyTorch device for Tenstorrent cards, its kernels and execution written with
[Komorebi](https://github.com/KohakuBlueleaf/Komorebi).

**Early development.** The torch side runs, by default on a reference implementation of the device that computes on the
CPU. It defines the results; it is not fast. With `KOMOREBI_NN_DEVICE=cards` the cards run it, one or two: so far moves
(views, slices, `cat`, `gather`, assignment), elementwise operators, `@`, `linear` and `conv1d` to `conv3d`; any other
raises and names itself. `examples/conv_block.py` is a block of them beside its answer on the CPU.

```python
import torch
import komorebi_nn

x = torch.randn(4, 8, device="tt")
model = torch.nn.Linear(8, 3).to("tt")
loss = model(x).square().mean()
loss.backward()
print(loss, model.weight.grad.norm())
```

`tt` is used as any torch device: `.to("tt")`, autograd, `torch.optim` (also `fused=True`), `torch.autocast("tt")`,
`torch.save` and `torch.load`, `torch.compile`, and `torch.tt` as the counterpart of `torch.cuda`.

## Install

A C++20 compiler, PyTorch and Komorebi are needed; for the cards also a tt-metal tree, as Komorebi asks:

```
pip install torch
pip install --no-build-isolation .
```

It has been built and tested with PyTorch 2.15 and Python 3.13.

## Several cards

The cards in use are one device, `tt:0`. The first use opens one; choose more before it:

```python
komorebi_nn.mesh([0, 1])
```

or set `KOMOREBI_NN_CARDS=2`. Large tensors are split over the cards and parameters kept on each. `shard`, `replicate`,
`colwise` and `rowwise` place tensors by hand, `placement(x)` tells where one is, and `counters()` what was exchanged.

## What is different from the CPU

float16 is held as bfloat16, float64 as float32, and int64 as int32 (a value that does not fit raises). An operator
without a kernel raises and names itself; `KOMOREBI_NN_CPU_FALLBACK=1` runs such operators on the CPU instead. The full
list, and what changed from Kohaku-TT: [changes](docs/internals/changes.md).

## Tests

```
pip install pytest pytest-xdist expecttest hypothesis
pytest -n 8
```

They compare every operator in torch's own operator database, small networks and their training with the CPU, on one
pretended card and on two. `KNN_ALL_SAMPLES=1` runs all of torch's samples.

Inside: [the bridge](docs/internals/bridge.md) between the torch side and a device.
