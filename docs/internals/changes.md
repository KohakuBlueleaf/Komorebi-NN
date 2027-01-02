# Changes from Kohaku-TT

Komorebi-NN is written anew after Kohaku-TT. This page lists what was dropped because it worked around something, and
what became better for a user. It is about the torch side; the kernels have their own pages.

## A script moves by its import

`import komorebi_nn as kohakutt` runs a script written for Kohaku-TT that uses tensors, modules, optimizers and the
calls below.

| Call | Now |
|---|---|
| `torch.compile(backend="ktt_tt")`, `"ktt_tt_aot"`, `"ktt_fuse"` | the one backend there is, which `torch.compile(model)` takes by itself for a model on tt ([graphs](graphs.md)) |
| `capture` | accepted; the function runs as it is, on any shape. It does not run its `warmup` calls: a captured training step used to be taken that many times first |
| `numerics(fidelity=)`, `numerics_for`, `current_numerics` | as before, and at HiFi4 functions for bf16 are the full ones: HiFi2 without a word, each thread its own scopes, `backward()` with the scope around it. `"LoFi"` is one phase in products, convolutions and attention ([what it costs](../running.md#products-in-one-phase)); `approx` is accepted, `strict` also lifts the `min_fidelity=` of a `kernel()` |
| `sdpa_kernel` | accepted; there is one attention kernel |
| `mesh([0, 1])`, `shard`, `replicate`, `colwise`, `rowwise`, `place`, `placement` | as before |
| `block_float_`, `block_float_linears`, `DecodeLoop`, `greedy_decode`, `sdpa`, `sdpa_varlen` | as before |
| `KTT_*` environment variables | not read |

Kernels as torch ops are written with `komorebi_nn.kernel` now ([kernels of your own](../own_kernels.md)). Not carried
over: the tinygrad device, the command line tools.

## Dropped

- **Capture and replay by hand.** Traces made a repeated step fast because each call was slow to start. They needed
  fixed shapes, fixed gradient buffers and memory for every intermediate.
- **Fusion passes.** They depended on capture.
- **Layouts a user could see.** No tile padding of small or 1-D tensors and no format to choose. A convolution's
  result lies channels last on the cards; torch sees the strides it has on the CPU, so `view` works where it works
  there, and `memory_format=torch.channels_last` is never needed for speed.
- **Switches between kernels** (about 90 environment variables). Nine are left: `KOMOREBI_NN_DEVICE`, `KOMOREBI_NN_FIDELITY`,
  `KOMOREBI_NN_CARDS`, `KOMOREBI_NN_SPLIT_FROM`, `KOMOREBI_NN_MEMORY`, `KOMOREBI_NN_CPU_FALLBACK`,
  `KOMOREBI_NN_LOOKUP_COPIES`, `KOMOREBI_NN_HOST_CLOCK`, `KOMOREBI_NN_HOLD`.
- **Gathering a strided view through an index made on the host.** Views reach a kernel as sizes and strides.
- **Limits on `gather`.** Any dim, any size; an index out of range raises.

## Better for a user

- The device opens by itself: `import torch; torch.randn(3, 4, device="tt")`, since torch loads an installed
  komorebi_nn. That adds about 0.2 s to torch's own import.
- All integer dtypes and bool keep their dtype and wrap at their own width. int64 is int64 in torch and 32 bits on the
  cards: a scalar or an upload that does not fit raises and names the value, and arithmetic wraps at 32 bits.
- float64 and float16 are accepted, with one warning that says what is held.
- An operator without a kernel raises, names itself and says what to do. A call that fails raises with the operator
  and the shapes, and the device goes on.
- Whole copies (`clone`, `deepcopy`, `x.copy_(y)`, a `reshape` that must copy) cost nothing until one side is written.
- Plain `torch.compile(model)` works, in training too: a graph's calls are kept as a list and given again, and
  maps that follow one another are one call ([graphs](graphs.md)).
- Two cards: parameters stay on both, a tensor sent to the other card is kept there until it is written, and work is
  split where that takes less time. Random numbers are made on the cards and do not depend on how many there are.
  Between versions a seed's numbers stay, but for dropout's: these changed once, when each word came to serve two
  elements. A normal number of bf16 may differ in its last place, its functions being shorter now.
- An embedding used for inference is read out of a copy of its weight in rows, made at its second lookup: 512 tokens of
  32,000 x 1,024 take 12 us and not 52. The copy takes the weight's size again: 64 MB for 32,000 x 1,024 in bf16, 311 MB
  for the 151,936 x 1,024 of Qwen3-0.6B. It goes when the weight is written, and first of all when a card has no room.
  A step of training makes none. `KOMOREBI_NN_LOOKUP_COPIES=0` switches it off.
- `x.data = y` works between the CPU and tt, so `module.to()` keeps its parameters the same objects and the offloading
  of diffusers and accelerate runs; `torch.accelerator` works on tt.
- `torch.linalg.solve` runs on the device, some calls a column: for the small systems of samplers.
- `torch.linalg.solve_triangular` has a kernel, with gradients, and with it `torch.triangular_solve` and
  `torch.cholesky_solve` run: what the gated delta layers of Qwen 3-Next, Qwen 3.5 and OLMo hybrid stop on without it. It
  also takes bf16, which torch's CPU refuses: the system is solved in fp32 and the result rounded. complex64 is refused.
- Comparisons and clamps with an integer beyond 32 bits are right, as in `x.clamp(max=torch.iinfo(x.dtype).max)`.
- `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` computes attention as matmul and softmax in fp32; any other backend
  is the device's attention kernel. A call the kernel does not take (on the cards: a mask of a row a query beside
  causal, heads wider than 640, fp32) is made of matmul and softmax, and takes the queries in slices when the scores do
  not fit in memory. Of bf16 it rounds the weights to bf16 before they meet the values, so its error is near the
  kernel's, 8e-3 of the result at HiFi2, and not 2e-3 as with weights in fp32, which took 13 times as long.
- `safetensors` loads onto `device="tt"`.
- `Adam`, `AdamW` and `SGD` write a parameter and its state in one call without `fused=True`; `foreach` gives the same.
  After its first step a convolution's weight lies on the card as its gradient does, which no script sees.
- `DataLoader(pin_memory=True)`, `nn.LSTM`, `nn.GRU` and `nn.TransformerEncoder` with a padding mask run unchanged.
- **Products of integer matrices.** They are made by the matrix unit, of digits that it sums exactly
  ([how](kernels.md#a-product-of-integers)): 800 x 1,600 by 800 takes 1.2 ms on one card and took 1.7 s. They wrap as before.
- **`linear_cross_entropy` in chunks.** `batch_chunk_size` bounds its memory; on tt a chunk has at least the rows whose
  logits fill 64 MB, or all. 1,536 rows asked for two at a time were 16,079 commands.

## Wrong gradients in earlier builds

These builds gave wrong gradients without an error. If a training of yours used one of these cases, update and train again.

- Before 2026-12-25: layer, group and batch norm at some shapes, such as the weight's gradient of a layer norm at
  `[7, 1, 300]` and the input's of a batch norm on large images.
- Before 2026-12-25: attention with dropout, once more than 16 million random numbers had been drawn. The gradient dropped
  other weights than the output.
- Before 2026-12-26: attention's gradients for queries and keys where tokens are much alike. In the third step of a
  ViT-H/16 from random weights the last block's queries' gradient was 240 % off; now it is 4 %, and 9 % on the CPU in
  bfloat16.

## Different from the CPU, on purpose

- float16 is held as bfloat16 and float64 as float32.
- The gradient of `ctc_loss` with respect to its input is the plain one. The CPU gives it as it is behind a
  `log_softmax`; behind one, both agree.
- Resized uint8 images are rounded from float32. The CPU's own integer path differs from that by up to 26.
- A number that a small integer type lacks is compared by its value: `x > -3` is true for every uint8. The CPU takes it
  modulo 256 first, so that nothing is.
- `pow` and `addcmul` of small integers into a wider integer `out=` are computed in 32 bits. The CPU's wrap in the
  type of the inputs first; without `out=` both agree.
- A `scale_factor` that leaves a dimension's size as it was changes nothing in it for the linear, the antialiased and
  the two-dimensional nearest resizings, and does for the others, as on the CPU; a doubled size is just doubled by the
  two-dimensional nearest one. The gradient here is that of this
  forward; for the antialiased and some nearest ones the CPU's own (torch 2.15) is then not that of its forward.
- The mean and deviation that `native_layer_norm` and its like return beside the result are float32 for bfloat16 too.
- Equal values may come in another order from `topk`, `kthvalue`, `mode` and an unstable `sort`.
- A running sum adds in fp32, where the CPU's adds in float64: that of 151,936 probabilities, which ends at 1, is up
  to 2.4e-4 away from the exact one, and the CPU's 6e-8.
- NaN and inf in a bf16 matmul, convolution or attention: the matrix unit has neither and takes
  them for numbers near 2^128. Of the elements torch has as NaN or inf about half come out as inf
  and the others as finite numbers, mostly above 1e37; in attention, with a NaN among the keys, half
  of them look like any other result. In fp32, and in every other family (sums, norms, softmax,
  element-wise), they are where torch has them.
- A bf16 average pool is such a product too, and so are the bf16 resizings but the nearest, and the gradients of all.
- A bf16 average or resizing of images of fewer than 16 channels and more than 1,024 pixels is taken one dimension after
  the other, and rounded after each.
- `pixel_shuffle` and `pixel_unshuffle` of bf16 images with whole tiles of channels are one as well: an inf stays, a NaN
  comes out as inf or a large number, -0 and subnormals as 0. Every other value is as it was.
- In a grouped convolution of fp32, a NaN or an inf in one channel may make NaN in the others of its 32. Finite values
  are as exact as ever.
- Of several NaN under a window as large as the image the first one's place is given, not the last one's.
- bf16 subnormals come out of a max pool and of a nearest resizing as 0. NaN, inf and -0 stay, but where the places are asked for -0 is 0.

`torch.fft.ihfft2` and `ihfftn` over one dimension leave their `out=` as it was, here as on the CPU: torch 2.15 gives
the inner call its two tensors the wrong way round.

## Not there

[operators.md](operators.md) lists what raises `NotImplementedError`, written by a script that tries torch's own table of
operators: matrix decompositions and solvers but `torch.linalg.solve` (without a gradient) and the triangular ones, most special polynomials and many operators
on complex64. `KOMOREBI_NN_CPU_FALLBACK=1` runs a missing operator on the CPU and `fallback_counts()` says which; on the
host device it counts what a card would lack. Sparse, quantized and nested tensors and the float8 dtypes are not held,
also not with the fallback.

Of torchvision's own operators `nms`, `roi_align` and its gradient are there, and the box functions written in torch;
`roi_pool`, `ps_roi_align`, `ps_roi_pool` and `deform_conv2d` raise. They are registered by name: torchvision need not
be installed, and is never imported.

`nonzero`, and what is made of it (`masked_select`, `x[mask]`, one-argument `where`), waits for the card: the number of
results is a value.
