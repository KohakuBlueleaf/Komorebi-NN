# Komorebi-NN

A PyTorch device for Tenstorrent cards, its kernels and execution written with
[Komorebi](https://github.com/KohakuBlueleaf/Komorebi).

**Early development.** `tt` is the machine's Tenstorrent card, or two of them: the first use opens it. An operator with no
kernel yet raises and names itself. Without a card, `KOMOREBI_NN_DEVICE=host` runs the same calls on the CPU: right, but
slow, for trying code. `examples/conv_block.py` is a block beside its answer on the CPU.
`examples/diffusion.py` trains a small diffusion transformer on CIFAR-10 and draws its classes, in about two minutes.

```python
import torch

x = torch.randn(4, 8, device="tt")
model = torch.nn.Linear(8, 3).to("tt")
loss = model(x).square().mean()
loss.backward()
print(loss, model.weight.grad.norm())
```

`import torch` loads the installed package. `tt` is used as any torch device: `.to("tt")`, autograd, `torch.optim`
(also `fused=True`), `torch.autocast("tt")`, `torch.save` and `torch.load`, `torch.compile`, and `torch.tt` as the counterpart of `torch.cuda`.

## Install

A C++20 compiler, PyTorch and Komorebi are needed; for the cards also a tt-metal tree, as Komorebi asks:

```
pip install torch komorebi-tt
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

float16 is held as bfloat16 and float64 as float32. int64 stays int64 in torch but is held as 32 bits: a scalar or an
upload outside -2147483648 to 2147483647 raises and names the value (so `torch.iinfo(torch.int64).min` cannot be a
mask's fill; use int32's), and arithmetic wraps at 32 bits. An operator
without a kernel raises and names itself; `KOMOREBI_NN_CPU_FALLBACK=1` runs such operators on the CPU instead. The full
list, and what changed from Kohaku-TT: [changes](docs/internals/changes.md).

## Tests

```
pip install pytest pytest-xdist expecttest hypothesis
pytest -n 8
```

The tests of the queue build against tt-metal's headers: `komorebi-runtime`, or a source tree named by
`TT_METAL_HOME`. No test opens a card by itself.

`tests/face` compares every operator in torch's own operator database, small networks and their training with the CPU, on one
pretended card and on two. `KNN_ALL_SAMPLES=1` runs all of torch's samples.

Inside: [the bridge](docs/internals/bridge.md) between the torch side and a device.
