---
title: Measured
summary: Whole models, single operators, where a step's time goes, the batch size and the memory, measured on one card, on two and on a V100, with the command and the conditions of each table.
---

# Measured

The [README](../README.md#results) shows the main numbers. This page has all of them, with what each was measured with.

Unless a section says otherwise:

- **The card** is one Blackhole P150A, 120 cores, in bfloat16, a product at HiFi2. Its clock was 1,350 MHz in
  nearly every reading while it worked. Heavy work lowers it after a quarter of a
  second: to 1,131 in the SDXL steps and pictures, and to 800 in one large product over and over.
- **The V100** has 32 GB. It is measured in float16, its fastest format that gives right answers. It has no bfloat16 of
  its own and emulates it: a training step of the diffusion transformer takes 227 ms (7.4 M parameters) and 665 ms
  (32.6 M)
  that way, against 61 and 178 in float16.
- **Both run the same script.** A time is a median after a warm-up, by the host's clock, and the device has finished its
  work before the clock is read. On the card's side Python runs under `uclampset -m 1024`, which asks Linux for a CPU's
  full clock; TT-NN too.
- **Versions**: Komorebi 3988cad8a, tt-metal v0.81.1, PyTorch 2.15.0 for the card and
  2.14.1 with CUDA 12.6 for the V100, Linux 7.0.0-56, Tenstorrent's driver 2.13.0, NVIDIA's driver 580.196.
- **The day** is 2027-01-02, the build commit 29c9604. Of 2027-01-01 and commit b65ac39 are the operators after three
  seconds of work and all columns of TT-NN; the V100's columns are of 2026-12-25. The machine has 96 CPUs and other work
  on it: its load was 1 to 51 while the card was timed.
- **Since the tables of 2026-12-25** a product takes two phases and not three: HiFi2 is the default now, as TT-NN's
  times
  here have it. Part of what products, convolutions and attention gained is that, and it costs them accuracy: a
  product's
  error is 4.4e-3 where it was 1.7e-3, the same as TT-NN's. `numerics(fidelity="HiFi3")` brings the third back.

A number in bold is the fastest of its row. "Not measured yet" stands where a number is missing.

## Models

```
python docs/measure/models.py --device tt unet vae --steps 40
python docs/measure/models.py --device tt --compile unet --steps 40
python docs/measure/models.py --device tt dit dit-large classifier resnet language vit32 vit1 --steps 100
python docs/measure/models.py --device cuda --dtype float16 ...
python docs/measure/models.py --device tt --cards 2 dit dit-large classifier language --steps 100
python docs/measure/models.py --device tt --cards 2 --batches 32,512 dit
```

Milliseconds a step.

| Program | Batch | One card | Two cards | V100, fp16 | Card / V100 | TT-NN | tt-xla |
|---|---|---:|---:|---:|---:|---:|---:|
| SDXL U-Net, a step with guidance | 2 latents | **179.1** | not measured yet | 298.9 | 0.60 | not measured yet | not measured yet |
| SDXL U-Net, its blocks compiled | 2 latents | **155.6** | not measured yet | not measured yet | - | not measured yet | not measured yet |
| SDXL VAE, decoding | 1 latent | **173.4** | not measured yet | 262.3 | 0.66 | not measured yet | not measured yet |
| ViT-B/16, 32 images | 32 images | **19.0** | not measured yet | 24.6 | 0.77 | not measured yet | see below |
| ViT-B/16, one image | 1 image | **2.4** | not measured yet | 8.5 | 0.28 | not measured yet | see below |
| Diffusion transformer, 7.4 M | 128 images | 65.6 | **40.7** | 60.8 | 1.08 | not measured yet | not measured yet |
| Diffusion transformer, 32.6 M | 128 images | 184.2 | **109.2** | 178.3 | 1.03 | not measured yet | not measured yet |
| Vision transformer, 4.8 M | 256 images | 25.7 | **17.9** | 26.0 | 0.99 | not measured yet | not measured yet |
| Language model, 4.8 M | 64 x 256 characters | 27.7 | **18.5** | 26.1 | 1.06 | not measured yet | not measured yet |
| ResNet-18, 11.2 M | 128 images | 19.5 | not measured yet | **18.9** | 1.03 | not measured yet | not measured yet |

- The SDXL model is Kohaku-XL Zeta at 1024 x 1024. A step with guidance runs two latents at once. The U-Net's and the
  VAE's inputs are random numbers here; the pictures below are real ones.
- **Its blocks compiled** is `unet.compile_repeated_blocks()` of diffusers; the first step, 1.7 s, holds the tracing.
  The V100 has not run it so: 153 ms against its 299 compares a compiled step with one that is not. In most runs one
  of the first 50 steps takes 0.4 to 0.5 s: Python's garbage collector then goes through all objects once, which the
  compiling left due.
- ViT-B/16 is `transformers`' model at 224 x 224, with weights drawn at random.
- The trainings are those of [examples](../examples) on random data: forward, backward, the clipping of the gradients
  and
  AdamW, under `torch.autocast`. In float16 the V100 also runs the loss scaler, as a script has to. ResNet-18 is the
  usual
  one for images of 32 x 32, with batch norm.
- **Two cards** are measured as one is, and each time is the median of three runs: of the diffusion transformer of 7.4 M
  from 40.6 to 40.7, of 32.6 M from 109.0 to 109.2, of the vision transformer from 17.5 to 17.9, of the language model
  from 18.3 to 18.5.
- **Does float16 learn as well?** The 7.4 M diffusion transformer trained 600 steps on a V100, the batches of
  `docs/measure/losses.py` in both formats: the loss
  on held-out images, 0.1661, is the same within 0.0001, and no step was skipped.

A whole picture: the prompt, 28 steps with guidance 5, the decoding and the way to the host. The second picture of a
run.
"Pixels apart" is the mean distance of a pixel from the V100's picture in float32, of 255, from the same noise. In
bf16 the V100's is 3.0 apart, and the card's was 3.1 when a product took three passes; with two it is further off.

```
python docs/measure/picture.py --device tt --out card.png --against float32.png
KOMOREBI_NN_FIDELITY=HiFi3 python docs/measure/picture.py ...
```

| Device | Picture, s | A step, ms | Decoding, ms | Pixels apart |
|---|---:|---:|---:|---:|
| one card, bf16 | 5.23 | 183.3 | 192 | 4.69 |
| V100, fp16 | 9.08 | 300.4 | 622 | 0.83 |
| one card, bf16, HiFi3 | 5.96 | 213.3 | 202 | 3.33 |

### ViT-B/16 beside tt-xla

tt-xla is Tenstorrent's compiler for PyTorch. Both get `ViTForImageClassification(ViTConfig(num_labels=1000))` with the
same random weights in bfloat16, on the same P150A, one after the other.

```
python docs/measure/vit.py --device tt
python docs/measure/vit.py --device xla --level 0
```

A batch is on the card; the time is from the call until its logits are on the host, the median of 30 after three. This
was on 2027-01-02 with the machine's load under 10. "Error" is the distance of the logits from the CPU's in float32,
over their size.

| Batch | On the card | ms | Images a second | Error |
|---:|---|---:|---:|---:|
| 1 | Komorebi-NN | 2.45 | 407 | 1.6e-2 |
| 1 | Komorebi-NN, compiled | 2.47 | 404 | 1.6e-2 |
| 1 | tt-xla | 28.5 | 35 | 1.6e-2 |
| 10 | Komorebi-NN | 7.22 | 1,384 | 1.5e-2 |
| 10 | Komorebi-NN, compiled | 6.27 | 1,596 | 1.5e-2 |
| 10 | tt-xla | 64.8 | 154 | 1.8e-2 |
| 32 | Komorebi-NN | 18.8 | 1,704 | 1.6e-2 |
| 32 | Komorebi-NN, compiled | 14.9 | 2,144 | 1.5e-2 |
| 32 | tt-xla | 174 | 184 | 1.8e-2 |

- tt-xla is 1.5.0.dev20260831000501 at optimization level 0, its default. Level 1 did not compile this model, and level 2
  crashed while compiling.
- The first call of a batch took tt-xla 8 to 9.4 s. Ours took 0.01 to 0.02 s in eager and up to 2.6 s compiled.
- Tenstorrent publishes 3,700 images a second at a batch of 10 for its own ViT on TT-NN on this card (tt-metal v0.81.1,
  `models/README.md`): a program written for this one model, in bfp8. It is not measured here.
- The rows of ViT in the table above are of another run, in which the device was waited for and nothing was brought to
  the host.

## Operators

```
python docs/measure/operators.py --device tt --out times
python docs/measure/operators.py --device ttnn --out times
python docs/measure/operators.py --device cuda --dtype float16 --out times
python docs/measure/operators.py --check --out times
```

Microseconds a call: 32 calls and one synchronize, over 32, the median of ten such loops; then the median of
at least three runs. Ours is called from Python, so Python's own time is in it, reads its operands from DRAM and writes
the
result there. The 32 calls need nothing of one another; [by size](#by-size) has what a chain of them takes.

- **The least** is what this card could do at best: the products at the matrix units' speed (120 cores, 32 cycles for a
  product of two tiles at HiFi2), or the operands and the result at 495.6 GB/s, the fastest DRAM read measured in
  Komorebi;
  whichever is longer. **Share** is the least over our time.
- **TT-NN**, Tenstorrent's library, was measured on the same card in the same job, the two in turns, both at HiFi2, by
  the ways its documentation gives (`docs/measure/ttnn_ways.py`): "in DRAM" is its fastest with all tensors in DRAM, as
  ours are; "fastest" may keep them in the cores' L1, split over the cores as one shape needs it. Either may be called
  from
  Python or be a recorded trace of 32 calls, which runs without Python; its result was erased before and was there
  after.
  Before 2027 the trace held one call, whose start added some 7 µs to each. Each time is
  the median of three runs or more.
- **This table is of a card that was not busy before**: each row is over within a quarter of a second, as the V100's
  are. Under heavy work the clock falls after that; [after three seconds](#after-three-seconds) has the rows it
  changes. For the product of 4096 cubed both sides began on a card idle for 6 s (`--rest 6`).
- A difference under 3 % is no difference here: runs differ by as much.
- Images are given to a convolution as a convolution before it leaves them, and to the V100 in its faster layout.
- **Furthest from the least** is attention, at 13 to 22 % of it; the convolutions are at 25 to 46 %.
- The embedding's table is looked up again and again, as a model's is, and then has a copy in rows. The first lookups of
  a table, and those after it was written, take about 250 µs.

| Operator | Komorebi-NN | The least | Share | TT-NN, in DRAM | TT-NN, fastest | V100, fp16 |
|---|---:|---:|---:|---:|---:|---:|
| matmul 128 x 896 x 128 | **10.3** | 1.0 | 10 % | 12.4 | 12.4 | 24.5 |
| matmul 32 x 4096 x 4096 | 84.0 | 68.8 | 82 % | **82.1** | **82.1** | 88.2 |
| matmul 1024 x 1024 x 1024 | 31.0 | 12.7 | 41 % | 30.1 | **18.9** | 42.1 |
| matmul 2048 x 2048 x 2048 | **111.8** | 51.8 | 46 % | 112.1 | 112.1 | 246.1 |
| matmul 4096 x 4096 x 4096 | **674.4** | 414.3 | 61 % | 777.4 | 777.4 | 1,747 |
| conv2d 3x3, 320 ch, 64 x 64 | 90.4 | 22.8 | 25 % | 88.0 | **70.1** | 202.9 |
| conv2d 3x3, 512 ch, 64 x 64 | 172.7 | 58.3 | 34 % | 147.2 | **122.8** | 283.1 |
| conv2d 3x3, 1280 ch, 32 x 32 | 202.1 | 91.0 | 45 % | 191.4 | **173.0** | 605.8 |
| conv2d 3x3, 320 ch, 128 x 128 | 241.6 | 91.0 | 38 % | 276.3 | **214.4** | 544.1 |
| attention 1 x 8 x 1024 x 64 | **62.6** | 8.5 | 14 % | 202.4 | 202.4 | 114.0 |
| attention 1 x 8 x 4096 x 64 | **463.7** | 103.6 | 22 % | 2,230 | 2,230 | 1,374 |
| attention 1 x 8 x 1024 x 64, causal | **65.8** | 8.5 | 13 % | 166.9 | 166.9 | 101.8 |
| layer norm 4 x 1024 x 1280 | 65.8 | 42.3 | 64 % | 98.2 | **29.6** | 37.8 |
| group norm 1 x 320 x 128 x 128 | **71.2** | 42.3 | 59 % | 1,385 | 203.3 | 182.6 |
| softmax 8 x 1024 x 1024 | 90.4 | 67.7 | 75 % | 163.6 | 136.4 | **51.2** |
| gelu 2 x 1024 x 5120 | 110.2 | 84.6 | 77 % | 175.8 | 175.4 | **46.1** |
| add 2 x 1024 x 5120 | 146.3 | 126.9 | 87 % | 142.0 | **6.0** | 65.0 |
| sum 8 x 1024 x 1024 over dim 1 | 48.6 | 33.9 | 70 % | 61.0 | 39.7 | **29.0** |
| concat two 1 x 320 x 128 x 128, dim 1 | 98.2 | 84.6 | 86 % | 110.7 | **33.5** | 45.9 |
| permute 2 x 320 x 128 x 128 to 0231 | 171.0 | 84.6 | 49 % | 838.0 | **145.0** | 194.2 |
| transpose 4096 x 4096 | 171.0 | 135.4 | 79 % | 173.8 | **52.5** | 319.2 |
| embedding 8 x 512 of 32000 x 1024 | 53.5 | 33.9 | 63 % | 42.5 | 38.8 | **24.0** |
| gather 1024 of 8 x 32000, dim 1 | 55.6 | - | - | 340.8 | 179.6 | **14.0** |
| sort 8 x 32000 | 777.9 | - | - | 3,156 | 2,830 | **109.6** |
| topk 50 of 8 x 32000 | 110.2 | - | - | 177.9 | 173.6 | **104.9** |

How far each answer is from float64 (the rms of the difference over the rms of the answer; bfloat16's own rounding is
1.7e-03), and the setting TT-NN's fastest time needs:

| Operator | TT-NN's fastest setting | Error: Komorebi-NN | TT-NN | V100, fp16 |
|---|---|---:|---:|---:|
| matmul 128 x 896 x 128 | program config, DRAM, HiFi2 fp32, traced | 4.4e-03 | 4.4e-03 | 3.0e-04 |
| matmul 32 x 4096 x 4096 | automatic, DRAM, HiFi2 fp32, traced | 4.4e-03 | 4.4e-03 | 2.5e-04 |
| matmul 1024 x 1024 x 1024 | program config, L1, HiFi2 fp32, traced | 4.4e-03 | 4.4e-03 | 2.1e-04 |
| matmul 2048 x 2048 x 2048 | program config, DRAM, HiFi2 fp32, traced | 4.4e-03 | 4.4e-03 | 2.1e-04 |
| matmul 4096 x 4096 x 4096 | minimal_matmul, DRAM, HiFi2 fp32 | 4.4e-03 | 4.4e-03 | 2.1e-04 |
| conv2d 3x3, 320 ch, 64 x 64 | block sharded, L1 as its output, HiFi2, traced | 3.2e-03 | 6.4e-03 | 2.7e-04 |
| conv2d 3x3, 512 ch, 64 x 64 | block sharded, L1 as its output, HiFi2, traced | 3.3e-03 | 7.3e-03 | 2.7e-04 |
| conv2d 3x3, 1280 ch, 32 x 32 | block sharded, L1 as its output, HiFi2 fp32, traced | 3.3e-03 | 3.3e-03 | 2.7e-04 |
| conv2d 3x3, 320 ch, 128 x 128 | block sharded, L1 as its output, HiFi2, traced | 3.4e-03 | 6.8e-03 | 2.7e-04 |
| attention 1 x 8 x 1024 x 64 | chunks 128 x 256, exact exp, HiFi2 fp32 | 6.3e-03 | 1.1e-02 | 2.8e-04 |
| attention 1 x 8 x 4096 x 64 | chunks 128 x 256, exact exp, HiFi2 fp32 | 6.3e-03 | 1.1e-02 | 2.8e-04 |
| attention 1 x 8 x 1024 x 64, causal | chunks 64 x 64, exact exp, HiFi2 fp32, traced | 5.3e-03 | 9.9e-03 | 2.5e-04 |
| layer norm 4 x 1024 x 1280 | L1 blocks, HiFi2, traced | 1.7e-03 | 5.8e-03 | 2.1e-04 |
| group norm 1 x 320 x 128 x 128 | L1 blocks, HiFi2 fp32 | 1.7e-03 | 9.8e-03 | 2.1e-04 |
| softmax 8 x 1024 x 1024 | L1, HiFi2 fp32, traced | 1.7e-03 | 3.9e-03 | 2.1e-04 |
| gelu 2 x 1024 x 5120 | L1, exact, traced | 1.7e-03 | 1.7e-03 | 2.1e-04 |
| add 2 x 1024 x 5120 | L1 blocks, traced | 1.8e-03 | 1.8e-03 | 2.3e-04 |
| sum 8 x 1024 x 1024 over dim 1 | L1, HiFi2 fp32, traced | 1.6e-03 | 1.6e-03 | 2.1e-04 |
| concat two 1 x 320 x 128 x 128, dim 1 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| permute 2 x 320 x 128 x 128 to 0231 | L1, rows, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| transpose 4096 x 4096 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| embedding 8 x 512 of 32000 x 1024 | L1, rows, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| gather 1024 of 8 x 32000, dim 1 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| sort 8 x 32000 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| topk 50 of 8 x 32000 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |

A way of TT-NN's whose answer is further off than 1e-2, or 1.5e-2 for an attention, does not count above. These would be
faster than ours, with the sums held in bf16 or the function approximated:

| Operator | Komorebi-NN | Error | TT-NN | Error | Its setting |
|---|---:|---:|---:|---:|---|
| matmul 2048 x 2048 x 2048 | 111.8 | 4.4e-03 | 110.4 | 1.1e-02 | program config, DRAM, HiFi2, traced |
| attention 1 x 8 x 1024 x 64 | 62.6 | 6.3e-03 | 44.8 | 2.4e-02 | chunks 128 x 256, approximate exp, HiFi2, traced |
| attention 1 x 8 x 4096 x 64 | 463.7 | 6.3e-03 | 390.1 | 2.4e-02 | chunks 128 x 256, exact exp, HiFi2, traced |
| attention 1 x 8 x 1024 x 64, causal | 65.8 | 5.3e-03 | 58.5 | 2.2e-02 | chunks 128 x 128, approximate exp, HiFi2, traced |
| softmax 8 x 1024 x 1024 | 90.4 | 1.7e-03 | 72.2 | 1.4e-02 | L1, HiFi2, traced |
| gelu 2 x 1024 x 5120 | 110.2 | 1.7e-03 | 26.1 | 1.7e-02 | L1 blocks, approximate, traced |

### After three seconds

The supply of the cores is limited. Heavy work runs at 1,350 MHz for about a quarter of a second, then the card lowers
its clock for some two seconds and stays there. So the calls were given for three seconds before the timing, on both
sides. These rows take longer then; all others keep their clock and their time. The ratio is ours over TT-NN's in
DRAM.

```
python docs/measure/operators.py --device tt --after 3 --out times
python docs/measure/operators.py --device ttnn --best --after 3 --out times
```

| Operator, after 3 s | Komorebi-NN | MHz | TT-NN, in DRAM | MHz | TT-NN, fastest | MHz | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| matmul 1024 x 1024 x 1024 | 31.4 | 1331 | 32.2 | 1262 | 23.1 | 1118 | even |
| matmul 2048 x 2048 x 2048 | 156.2 | 968 | 170.3 | 893 | 170.3 | 893 | 0.92 |
| matmul 4096 x 4096 x 4096 | 1,110 | 800 | 1,269 | 837 | 1,269 | 837 | 0.87 |
| conv2d 3x3, 320 ch, 64 x 64 | 100.2 | 1206 | 96.8 | 1225 | 85.5 | 1112 | 1.04 |
| conv2d 3x3, 512 ch, 64 x 64 | 215.4 | 1087 | 187.8 | 1056 | 169.1 | 975 | 1.15 |
| conv2d 3x3, 1280 ch, 32 x 32 | 277.5 | 950 | 268.6 | 962 | 257.7 | 900 | 1.03 |
| conv2d 3x3, 320 ch, 128 x 128 | 337.2 | 937 | 340.9 | 1087 | 294.1 | 975 | even |
| attention 1 x 8 x 4096 x 64 | 545.9 | 1143 | 2,230 | 1350 | 2,230 | 1350 | 0.24 |

One call over and over is the worst case. The steps of a model mix heavy calls with light ones and are timed for as
long as a model runs ([Models](#models)): the U-Net's rise from 164 ms to about 180 in two seconds and stay. TT-NN's
product of 4096 cubed went up to some 2,200 µs in two of six runs, at about 990 MHz; we do not know why, and the
median is given. Cards differ: of our two, one settles at 800 MHz in that product and the other at 862, and a step of
the U-Net takes 179 and 172 ms on them. The U-Net's rows are of the slower one, and so were both runs in which TT-NN's
went up.

### By size

How the two compare changes with the size, so here are a few operators from 32 rows to 16,384, 1,280 wide.
"In a chain", each call takes what the one before made, as calls in a model do: then ours cannot begin before the last
one has ended. TT-NN's commands run one after another either way. The ratio is ours, in a chain where there is one, over
TT-NN's with its tensors in DRAM: under 1 we are faster, and up to 3 % apart is called even.

```
python docs/measure/operators.py --device tt --set sizes --out times
python docs/measure/operators.py --device ttnn --set sizes --out times
```

| Operator | Rows | Komorebi-NN | In a chain | TT-NN, in DRAM | Ratio |
|---|---:|---:|---:|---:|---:|
| linear | 32 | 18.7 | 18.7 | 11.4 | 1.64 |
| linear | 256 | 24.3 | 24.2 | 22.0 | 1.10 |
| linear | 1,024 | 39.2 | 39.2 | 39.7 | even |
| linear | 4,096 | 78.2 | 78.6 | 112.7 | 0.70 |
| linear | 16,384 | 251.8 | 251.6 | 374.1 | 0.67 |
| gelu | 32 | 4.2 | 5.0 | 5.9 | 0.85 |
| gelu | 256 | 5.8 | 9.1 | 8.5 | 1.07 |
| gelu | 1,024 | 15.1 | 20.2 | 26.1 | 0.78 |
| gelu | 4,096 | 58.2 | 62.0 | 89.5 | 0.69 |
| gelu | 16,384 | 218.7 | 241.8 | 347.2 | 0.70 |
| add | 32 | 4.3 | 4.6 | 6.0 | 0.77 |
| add | 256 | 5.7 | 9.0 | 6.7 | 1.35 |
| add | 1,024 | 19.2 | 24.6 | 23.8 | 1.03 |
| add | 4,096 | 78.1 | 93.7 | 72.5 | 1.29 |
| add | 16,384 | 307.6 | 340.5 | 281.4 | 1.21 |
| sum | 32 | 6.4 | - | 11.1 | 0.58 |
| sum | 256 | 7.8 | - | 12.2 | 0.64 |
| sum | 1,024 | 8.1 | - | 15.4 | 0.53 |
| sum | 4,096 | 32.5 | - | 40.0 | 0.81 |
| sum | 16,384 | 113.5 | - | 127.4 | 0.89 |
| layer norm | 32 | 10.4 | 10.4 | 16.4 | 0.63 |
| layer norm | 256 | 12.5 | 12.5 | 16.6 | 0.75 |
| layer norm | 1,024 | 20.9 | 20.9 | 26.9 | 0.77 |
| layer norm | 4,096 | 65.7 | 65.8 | 98.2 | 0.67 |
| layer norm | 16,384 | 217.1 | 217.1 | 240.0 | 0.90 |
| softmax | 32 | 11.8 | 11.8 | 59.3 | 0.20 |
| softmax | 256 | 13.1 | 13.1 | 59.8 | 0.22 |
| softmax | 1,024 | 26.8 | 26.8 | 64.6 | 0.41 |
| softmax | 4,096 | 73.1 | 74.8 | 139.2 | 0.54 |
| softmax | 16,384 | 220.8 | 222.1 | 323.0 | 0.69 |
| concat two | 32 | 4.9 | - | 3.8 | 1.27 |
| concat two | 256 | 7.0 | - | 8.6 | 0.81 |
| concat two | 1,024 | 24.9 | - | 28.7 | 0.87 |
| concat two | 4,096 | 97.0 | - | 107.2 | 0.90 |
| concat two | 16,384 | 381.3 | - | 421.9 | 0.90 |
| transpose | 32 | 5.7 | - | 3.3 | 1.69 |
| transpose | 256 | 8.7 | - | 5.9 | 1.47 |
| transpose | 1,024 | 18.7 | - | 14.6 | 1.28 |
| transpose | 4,096 | 65.8 | - | 56.9 | 1.16 |
| transpose | 16,384 | 223.8 | - | 217.4 | even |
| attention | 32 | 9.8 | 9.8 | 6.0 | 1.62 |
| attention | 256 | 24.2 | 27.4 | 38.8 | 0.71 |
| attention | 1,024 | 95.5 | 108.5 | 384.8 | 0.28 |
| attention | 4,096 | 1,099 | 1,125 | 4,441 | 0.25 |

The layout of an image. "As made" is torch's own order, channels first. The first convolution of a network meets it
once;
what comes out of a convolution is already laid out for the next one.

| Operator | Komorebi-NN, as made | channels_last | V100, fp16, as made | channels_last |
|---|---:|---:|---:|---:|
| conv2d 3x3, 320 ch, 64 x 64 | 118.4 | 90.4 | 218.5 | 202.9 |
| conv2d 3x3, 512 ch, 64 x 64 | 226.8 | 172.7 | 312.1 | 283.1 |
| conv2d 3x3, 1280 ch, 32 x 32 | 227.0 | 202.1 | 605.8 | 661.4 |
| conv2d 3x3, 320 ch, 128 x 128 | 331.9 | 241.6 | 586.1 | 544.1 |
| group norm 1 x 320 x 128 x 128 | 164.6 | 71.2 | 182.6 | 290.1 |

## Where a step's time goes

```
python docs/measure/timeline.py prepare FOLDER
python docs/measure/where.py FOLDER unet vae vit32 dit
```

The card's own clock at the end of every command and where it began, which is when the last of its cores was free, in
one step on one card, in milliseconds. While commands
run beside each other, each gets an equal share of the time, so a row adds up to its step. "Nothing runs": no command
is on
the cores.

| Program | Step | Commands | product | map | attention | normalize | reduce | move | scatter | nothing runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SDXL U-Net | 163.1 | 1681 | 77.8 | 44.3 | 28.8 | 11.9 | 0 | 0.3 | 0 | 0.1 |
| SDXL VAE | 163.7 | 122 | 101.7 | 29.9 | 4.9 | 23.8 | 0 | 3.4 | 0 | 0 |
| ViT-B/16, 32 images | 18.5 | 153 | 8.2 | 5.4 | 2.1 | 1.7 | 0 | 1.1 | 0 | 0 |
| diffusion, training | 65.5 | 892 | 15.3 | 31.5 | 4.5 | 3.8 | 7.8 | 2.6 | 0.1 | 0.0 |

The ten calls that take most, by operator and shapes. A call can be several commands.

SDXL U-Net, a step with guidance:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 16.0 | 60 | product | linear 2 x 1024 x 1280, 10240 x 1280, 10240 |
| 14.2 | 10 | attention | scaled_dot_product_fused_attention 2 x 10 x 4096 x 64, 2 x 10 x 4096 x 64, 2 x 10 x 4096 x 64 |
| 13.0 | 240 | product | linear 2 x 1024 x 1280, 1280 x 1280 |
| 10.7 | 60 | attention | scaled_dot_product_fused_attention 2 x 20 x 1024 x 64, 2 x 20 x 1024 x 64, 2 x 20 x 1024 x 64 |
| 10.6 | 60 | map | mul 2 x 1024 x 5120, 2 x 1024 x 5120 |
| 9.1 | 60 | product | linear 2 x 1024 x 5120, 1280 x 5120, 1280 |
| 8.5 | 180 | map | add 2 x 1024 x 1280, 2 x 1024 x 1280 |
| 8.0 | 60 | map | gelu 2 x 1024 x 5120 |
| 7.4 | 132 | product | linear 2 x 1024 x 1280, 1280 x 1280, 1280 |
| 6.4 | 180 | normalize | layer_norm 2 x 1024 x 1280, 1280, 1280 |

SDXL VAE, decoding:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 22.7 | 5 | product | convolution 1 x 128 x 1024 x 1024, 128 x 128 x 3 x 3, 128 |
| 16.0 | 7 | product | convolution 1 x 512 x 256 x 256, 512 x 512 x 3 x 3, 512 |
| 14.9 | 5 | product | convolution 1 x 256 x 512 x 512, 256 x 256 x 3 x 3, 256 |
| 12.3 | 1 | product | convolution 1 x 256 x 1024 x 1024, 256 x 256 x 3 x 3, 256 |
| 11.5 | 6 | normalize | group_norm 1 x 128 x 1024 x 1024, 128, 128 |
| 9.2 | 1 | product | convolution 1 x 256 x 1024 x 1024, 128 x 256 x 3 x 3, 128 |
| 8.5 | 1 | product | convolution 1 x 512 x 512 x 512, 512 x 512 x 3 x 3, 512 |
| 7.9 | 6 | map | silu 1 x 128 x 1024 x 1024 |
| 6.1 | 3 | map | add 1 x 128 x 1024 x 1024, 1 x 128 x 1024 x 1024 |
| 5.5 | 1 | product | convolution 1 x 512 x 512 x 512, 256 x 512 x 3 x 3, 256 |

ViT-B/16, 32 images:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 3.6 | 48 | product | linear 32 x 197 x 768, 768 x 768, 768 |
| 3.0 | 12 | map | gelu 32 x 197 x 3072 |
| 2.3 | 24 | map | add 32 x 197 x 768, 32 x 197 x 768 |
| 2.3 | 12 | product | linear 32 x 197 x 3072, 768 x 3072, 768 |
| 2.2 | 12 | product | linear 32 x 197 x 768, 3072 x 768, 3072 |
| 2.1 | 12 | attention | scaled_dot_product_fused_attention 32 x 12 x 197 x 64, 32 x 12 x 197 x 64, 32 x 12 x 197 x 64 |
| 1.7 | 25 | normalize | layer_norm 32 x 197 x 768, 768, 768 |
| 1.1 | 3 | move | convolution 32 x 3 x 224 x 224, 768 x 3 x 16 x 16, 768 |
| 0.1 | 2 | move | cat  |
| 0.1 | 1 | map | add 32 x 197 x 768, 1 x 197 x 768 |

Diffusion transformer, 7.4 M parameters, a training step of 128 images:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 7.5 | 39 | reduce | sum 128 x 256 x 256 |
| 5.3 | 24 | map | add 128 x 256 x 256, 128 x 256 x 256 |
| 4.3 | 38 | map | mul 128 x 256 x 256, 128 x 1 x 256 |
| 4.2 | 39 | map | to_copy 128 x 256 x 256 |
| 3.8 | 18 | product | linear_backward 128 x 256 x 256, 128 x 256 x 768, 768 x 256 |
| 3.5 | 6 | map | gelu_backward 128 x 256 x 1024, 128 x 256 x 1024 |
| 3.1 | 12 | product | linear_backward 128 x 256 x 256, 128 x 256 x 1024, 1024 x 256 |
| 2.9 | 6 | attention | scaled_dot_product_fused_attention_overrideable_backward 128 x 4 x 256 x 64, 128 x 4 x 256 x 64, 128 x 4 x 256 x 64, 128 x 4 x 256 x 64, 128 x 4 x 256 x 64, 128 x 4 x 256 x 1, 0, 0, 0, 0 |
| 2.7 | 12 | product | linear_backward 128 x 256 x 1024, 128 x 256 x 256, 256 x 1024 |
| 2.4 | 25 | map | mul 128 x 256 x 256, 128 x 256 x 256 |

## Batch size

```
python docs/measure/models.py --device tt --steps 6 --batches 16,32,64,128,256,512,1024 dit classifier
```

Milliseconds a training step.

| Program | Batch | One card | V100, fp16 | Card / V100 |
|---|---:|---:|---:|---:|
| Diffusion transformer, 7.4 M | 16 | 13.1 | 21.4 | 0.61 |
| Diffusion transformer, 7.4 M | 32 | 21.6 | 22.2 | 0.97 |
| Diffusion transformer, 7.4 M | 64 | 36.7 | 34.6 | 1.06 |
| Diffusion transformer, 7.4 M | 128 | 65.6 | 59.6 | 1.10 |
| Diffusion transformer, 7.4 M | 256 | 123.5 | 107.0 | 1.15 |
| Diffusion transformer, 7.4 M | 512 | 238.8 | 205.4 | 1.16 |
| Diffusion transformer, 7.4 M | 1024 | 468.1 | 400.6 | 1.17 |
| Vision transformer, 4.8 M | 16 | 7.4 | 18.6 | 0.40 |
| Vision transformer, 4.8 M | 32 | 7.6 | 17.9 | 0.42 |
| Vision transformer, 4.8 M | 64 | 9.0 | 20.4 | 0.44 |
| Vision transformer, 4.8 M | 128 | 14.9 | 20.1 | 0.74 |
| Vision transformer, 4.8 M | 256 | 25.7 | 25.4 | 1.01 |
| Vision transformer, 4.8 M | 512 | 48.4 | 44.5 | 1.09 |
| Vision transformer, 4.8 M | 1024 | 92.2 | 80.3 | 1.15 |

## Memory

The most memory held by tensors during the steps of [Models](#models), from `max_memory_allocated()`.

| Program | Batch | One card, MiB | V100, fp16, MiB |
|---|---|---:|---:|
| SDXL U-Net, a step with guidance | 2 latents | 5,882 | 5,221 |
| SDXL U-Net, its blocks compiled | 2 latents | 5,847 | not measured yet |
| SDXL VAE, decoding | 1 latent | 1,902 | 2,607 |
| ViT-B/16, 32 images | 32 images | 332 | 293 |
| ViT-B/16, one image | 1 image | 202 | 177 |
| Diffusion transformer, 7.4 M | 128 images | 2,610 | 2,624 |
| Diffusion transformer, 32.6 M | 128 images | 7,750 | 7,758 |
| Vision transformer, 4.8 M | 256 images | 999 | 1,084 |
| Language model, 4.8 M | 64 x 256 characters | 1,023 | 1,084 |
| ResNet-18, 11.2 M | 128 images | 530 | 470 |
