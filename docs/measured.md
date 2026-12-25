---
title: Measured
summary: Whole models, single operators, where a step's time goes, the batch size and the memory, measured on one card, on two and on a V100, with the command and the conditions of each table.
---

# Measured

The [README](../README.md#results) shows the main numbers. This page has all of them, with what each was measured with.

Unless a section says otherwise:

- **The card** is one Blackhole P150A, 120 cores, in bfloat16. Its clock, read once a second, was 1,350 MHz in
  nearly every reading while it worked, 1,218 at the lowest, and 1,281 to 1,350 during the SDXL pictures.
- **The V100** has 32 GB. It is measured in float16, its fastest format that gives right answers. It has no bfloat16 of
  its own and emulates it: a training step of the diffusion transformer takes 227 ms (7.4 M parameters) and 665 ms (32.6 M)
  that way, against 61 and 178 in float16.
- **Both run the same script.** A time is a median after a warm-up, by the host's clock, and the device has finished its
  work before the clock is read.
- **Versions**: Komorebi 5dc3084b5 (e05760a0a for the older tables), tt-metal v0.81.1, PyTorch 2.15.0 for the card and
  2.14.1 with CUDA 12.6 for the V100, Linux 7.0.0-56, Tenstorrent's driver 2.13.0, NVIDIA's driver 580.196.
- **The day** is 2026-12-25, the build commit 0b483c1. Older, of builds earlier that day: the operators but attention,
  layer norm and group norm; the SDXL picture; the first three rows of [where a step's time goes](#where-a-steps-time-goes).
  The machine has 96 CPUs and other work on it: its load was 50 to 125 while these tables were made.

A number in bold is the fastest of its row. "Not measured yet" stands where a number is missing.

## Models

```
python docs/measure/models.py --device tt unet vae vit1 vit32 --steps 10
python docs/measure/models.py --device tt dit dit-large classifier resnet language
python docs/measure/models.py --device cuda --dtype float16 ...
python docs/measure/models.py --device tt --cards 2 dit dit-large classifier language
python docs/measure/models.py --device tt --cards 2 --batches 32,512 dit
```

Milliseconds a step.

| Program | Batch | One card | Two cards | V100, fp16 | Card / V100 | TT-NN | tt-xla |
|---|---|---:|---:|---:|---:|---:|---:|
| SDXL U-Net, a step with guidance | 2 latents | **279.3** | not measured yet | 298.9 | 0.93 | not measured yet | not measured yet |
| SDXL VAE, decoding | 1 latent | **199.6** | not measured yet | 262.3 | 0.76 | not measured yet | not measured yet |
| ViT-B/16, 32 images | 32 images | 35.1 | not measured yet | **24.6** | 1.43 | not measured yet | not measured yet |
| ViT-B/16, one image | 1 image | **5.4** | not measured yet | 8.5 | 0.64 | not measured yet | not measured yet |
| Diffusion transformer, 7.4 M | 128 images | 92.4 | **60.4** | 60.8 | 1.52 | not measured yet | not measured yet |
| Diffusion transformer, 32.6 M | 128 images | 263.6 | **175.2** | 178.3 | 1.48 | not measured yet | not measured yet |
| Vision transformer, 4.8 M | 256 images | 67.8 | 43.5 | **26.0** | 2.61 | not measured yet | not measured yet |
| Language model, 4.8 M | 64 x 256 characters | 55.0 | 36.4 | **26.1** | 2.11 | not measured yet | not measured yet |
| ResNet-18, 11.2 M | 128 images | 183.9 | not measured yet | **18.9** | 9.73 | not measured yet | not measured yet |

- The SDXL model is Kohaku-XL Zeta at 1024 x 1024. A step with guidance runs two latents at once. The U-Net's and the VAE's
  inputs are random numbers here; the pictures below are real ones.
- ViT-B/16 is `transformers`' model at 224 x 224, with weights drawn at random.
- The trainings are those of [examples](../examples) on random data: forward, backward, the clipping of the gradients and
  AdamW, under `torch.autocast`. In float16 the V100 also runs the loss scaler, as a script has to. ResNet-18 is the usual
  one for images of 32 x 32, with batch norm.
- **Two cards** are measured as one is, and each time is the median of three runs: of the diffusion transformer of 7.4 M
  from 58.6 to 60.6, of 32.6 M from 172.4 to 177.1, of the vision transformer from 43.4 to 43.5, of the language model
  from 36.4 to 37.0.
- **Does float16 learn as well?** The 7.4 M diffusion transformer trained 600 steps on a V100, the batches of
  `docs/measure/losses.py` in both formats: the loss
  on held-out images, 0.1661, is the same within 0.0001, and no step was skipped.

A whole picture: the prompt, 28 steps with guidance 5, the decoding and the way to the host. The second picture of a run.
"Pixels apart" is the mean distance of a pixel from the V100's picture in float32, of 255, from the same noise.

```
python docs/measure/picture.py --device tt --out card.png --against float32.png
```

| Device | Picture, s | A step, ms | Decoding, ms | Pixels apart |
|---|---:|---:|---:|---:|
| one card, bf16 | 8.23 | 284.7 | 220 | 3.14 |
| V100, fp16 | 9.08 | 300.4 | 622 | 0.83 |

## Operators

```
python docs/measure/operators.py --device tt --out times
python docs/measure/operators.py --device cuda --dtype float16 --out times
python docs/measure/operators.py --check --out times
```

Microseconds a call: 32 calls and one synchronize, over 32, the median of ten such loops; then the median of
three runs. Called from Python, so Python's
own time is in it. Komorebi-NN reads its operands from DRAM and writes the result there.

- **The least** is what this card could do at best: the products at the matrix units' speed (120 cores, 48 cycles for a
  product of two tiles at HiFi3), or the operands and the result at 495.6 GB/s, the fastest DRAM read measured in Komorebi;
  whichever is longer. **Share** is the least over our time.
- **TT-NN**, Tenstorrent's library, was measured on the same machine on the same day, by the ways its documentation gives:
  "in DRAM" is its fastest with all tensors in DRAM, as ours are; "fastest" may keep them in the cores' L1, split over the
  cores as one shape needs it, and may replay a recorded trace.
- Images are given to a convolution as a convolution before it leaves them, and to the V100 in its faster layout.
- **What costs us most today**: an embedding, a permute and a softmax are far above the least.

| Operator | Komorebi-NN | The least | Share | TT-NN, in DRAM | TT-NN, fastest | V100, fp16 |
|---|---:|---:|---:|---:|---:|---:|
| matmul 128 x 896 x 128 | 19.7 | 1.0 | 5 % | 18.7 | **17.7** | 24.5 |
| matmul 32 x 4096 x 4096 | 96.1 | 68.8 | 72 % | **84.2** | **84.2** | 88.2 |
| matmul 1024 x 1024 x 1024 | 43.3 | 12.7 | 29 % | 42.8 | **31.0** | 42.1 |
| matmul 2048 x 2048 x 2048 | **145.0** | 77.7 | 54 % | not measured yet | not measured yet | 246.1 |
| matmul 4096 x 4096 x 4096 | 882.9 | 621.4 | 70 % | **830.1** | **830.1** | 1,747 |
| conv2d 3x3, 320 ch, 64 x 64 | 168.7 | 34.1 | 20 % | 99.3 | **79.8** | 202.9 |
| conv2d 3x3, 512 ch, 64 x 64 | 229.6 | 87.4 | 38 % | 152.7 | **131.7** | 283.1 |
| conv2d 3x3, 1280 ch, 32 x 32 | 253.4 | 136.5 | 54 % | 199.8 | **180.0** | 605.8 |
| conv2d 3x3, 320 ch, 128 x 128 | 326.0 | 136.5 | 42 % | 282.5 | **249.5** | 544.1 |
| attention 1 x 8 x 1024 x 64 | 118.2 | 9.7 | 8 % | 202.9 | 202.9 | **114.0** |
| attention 1 x 8 x 4096 x 64 | **1,047** | 155.3 | 15 % | 2,230 | 2,230 | 1,374 |
| attention 1 x 8 x 1024 x 64, causal | **99.5** | 8.5 | 9 % | 170.8 | 170.8 | 101.8 |
| layer norm 4 x 1024 x 1280 | 89.1 | 42.3 | 47 % | 100.5 | 39.3 | **37.8** |
| group norm 1 x 320 x 128 x 128 | 294.8 | 42.3 | 14 % | 1,393 | 230.6 | **182.6** |
| softmax 8 x 1024 x 1024 | 598.7 | 67.7 | 11 % | 168.1 | 141.2 | **51.2** |
| gelu 2 x 1024 x 5120 | 197.5 | 84.6 | 43 % | 184.7 | 183.1 | **46.1** |
| add 2 x 1024 x 5120 | 149.3 | 126.9 | 85 % | 150.6 | **11.4** | 65.0 |
| sum 8 x 1024 x 1024 over dim 1 | 110.7 | 33.9 | 31 % | 73.3 | 51.2 | **29.0** |
| concat two 1 x 320 x 128 x 128, dim 1 | 120.6 | 84.6 | 70 % | 114.5 | **40.5** | 45.9 |
| permute 2 x 320 x 128 x 128 to 0231 | 2,238 | 84.6 | 4 % | 848.1 | **149.9** | 194.2 |
| transpose 4096 x 4096 | 478.4 | 135.4 | 28 % | **178.6** | **178.6** | 319.2 |
| embedding 8 x 512 of 32000 x 1024 | 980.6 | 33.9 | 3 % | 53.9 | 50.3 | **24.0** |
| gather 1024 of 8 x 32000, dim 1 | 116.7 | - | - | 348.2 | 188.1 | **14.0** |
| sort 8 x 32000 | 748.8 | - | - | 3,163 | 2,837 | **109.6** |
| topk 50 of 8 x 32000 | 335.9 | - | - | 184.0 | 179.1 | **104.9** |

How far each answer is from float64 (the rms of the difference over the rms of the answer; bfloat16's own rounding is
1.7e-03), and the setting TT-NN's fastest time needs:

| Operator | TT-NN's fastest setting | Error: Komorebi-NN | TT-NN | V100, fp16 |
|---|---|---:|---:|---:|
| matmul 128 x 896 x 128 | program config, L1, HiFi2 fp32, traced | 1.7e-03 | 4.4e-03 | 3.0e-04 |
| matmul 32 x 4096 x 4096 | automatic, DRAM, HiFi2 fp32 | 1.7e-03 | 4.4e-03 | 2.5e-04 |
| matmul 1024 x 1024 x 1024 | program config, L1, HiFi2 fp32, traced | 1.7e-03 | 4.4e-03 | 2.1e-04 |
| matmul 2048 x 2048 x 2048 | not measured yet | 1.7e-03 | - | 2.1e-04 |
| matmul 4096 x 4096 x 4096 | minimal_matmul, DRAM, HiFi2 fp32 | 1.7e-03 | 4.4e-03 | 2.1e-04 |
| conv2d 3x3, 320 ch, 64 x 64 | block sharded, L1 as its output, HiFi2, traced | 1.7e-03 | 6.4e-03 | 2.7e-04 |
| conv2d 3x3, 512 ch, 64 x 64 | block sharded, L1 as its output, HiFi2 fp32, traced | 1.7e-03 | 3.3e-03 | 2.7e-04 |
| conv2d 3x3, 1280 ch, 32 x 32 | block sharded, L1 as its output, HiFi2 fp32, traced | 1.7e-03 | 3.3e-03 | 2.7e-04 |
| conv2d 3x3, 320 ch, 128 x 128 | block sharded, DRAM to L1, HiFi2, traced | 1.7e-03 | 6.8e-03 | 2.7e-04 |
| attention 1 x 8 x 1024 x 64 | chunks 128 x 256, exact exp, HiFi2 fp32, traced | 2.4e-03 | 1.1e-02 | 2.8e-04 |
| attention 1 x 8 x 4096 x 64 | chunks 128 x 256, exact exp, HiFi2 fp32, traced | 2.4e-03 | 1.1e-02 | 2.8e-04 |
| attention 1 x 8 x 1024 x 64, causal | chunks 64 x 64, exact exp, HiFi2 fp32, traced | 2.1e-03 | 9.9e-03 | 2.5e-04 |
| layer norm 4 x 1024 x 1280 | L1 blocks, HiFi2, traced | 1.7e-03 | 5.8e-03 | 2.1e-04 |
| group norm 1 x 320 x 128 x 128 | L1 blocks, HiFi2 fp32 | 1.7e-03 | 9.8e-03 | 2.1e-04 |
| softmax 8 x 1024 x 1024 | L1, HiFi2 fp32 | 1.7e-03 | 3.9e-03 | 2.1e-04 |
| gelu 2 x 1024 x 5120 | L1, exact, traced | 1.7e-03 | 1.7e-03 | 2.1e-04 |
| add 2 x 1024 x 5120 | L1 blocks, traced | 1.8e-03 | 1.8e-03 | 2.3e-04 |
| sum 8 x 1024 x 1024 over dim 1 | L1, HiFi2 fp32, traced | 1.6e-03 | 1.6e-03 | 2.1e-04 |
| concat two 1 x 320 x 128 x 128, dim 1 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| permute 2 x 320 x 128 x 128 to 0231 | L1, rows | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| transpose 4096 x 4096 | DRAM, tiles | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| embedding 8 x 512 of 32000 x 1024 | L1, rows, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| gather 1024 of 8 x 32000, dim 1 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| sort 8 x 32000 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| topk 50 of 8 x 32000 | L1, tiles, traced | 0.0e+00 | 0.0e+00 | 0.0e+00 |

The layout of an image. "As made" is torch's own order, channels first. The first convolution of a network meets it once;
what comes out of a convolution is already laid out for the next one.

| Operator | Komorebi-NN, as made | channels_last | V100, fp16, as made | channels_last |
|---|---:|---:|---:|---:|
| conv2d 3x3, 320 ch, 64 x 64 | 592.8 | 168.7 | 218.5 | 202.9 |
| conv2d 3x3, 512 ch, 64 x 64 | 906.1 | 229.6 | 312.1 | 283.1 |
| conv2d 3x3, 1280 ch, 32 x 32 | 589.8 | 253.4 | 605.8 | 661.4 |
| conv2d 3x3, 320 ch, 128 x 128 | 1,651 | 326.0 | 586.1 | 544.1 |
| group norm 1 x 320 x 128 x 128 | 1,138 | 294.8 | 182.6 | 290.1 |

## Where a step's time goes

```
python docs/measure/timeline.py prepare FOLDER
python docs/measure/where.py FOLDER unet vae vit32 dit
```

The card's own clock at the begin and the end of every command, in one step on one card, in milliseconds. While commands
run beside each other, each gets an equal share of the time, so a row adds up to its step. "Nothing runs": no command is on
the cores.

| Program | Step | Commands | product | map | attention | normalize | reduce | move | scatter | nothing runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SDXL U-Net | 271.8 | 1879 | 121.3 | 68.3 | 51.4 | 11.2 | 6.4 | 2.3 | 0 | 11.0 |
| SDXL VAE | 197.9 | 243 | 103.8 | 59.6 | 9.7 | 0 | 17.6 | 6.7 | 0 | 0.4 |
| ViT-B/16, 32 images | 35.2 | 202 | 20.3 | 7.6 | 3.0 | 1.9 | 0 | 1.9 | 0 | 0.5 |
| diffusion, training | 92.7 | 1412 | 10.8 | 44.4 | 5.0 | 3.2 | 12.4 | 14.6 | 0.0 | 2.3 |

The ten calls that take most, by operator and shapes. A call can be several commands.

SDXL U-Net, a step with guidance:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 28.9 | 60 | product | linear 2 x 1024 x 1280, 10240 x 1280, 10240 |
| 23.2 | 60 | attention | attention 2 x 20 x 1024 x 64, 2 x 20 x 1024 x 64, 2 x 20 x 1024 x 64 |
| 22.7 | 10 | attention | attention 2 x 10 x 4096 x 64, 2 x 10 x 4096 x 64, 2 x 10 x 4096 x 64 |
| 19.4 | 240 | product | linear 2 x 1024 x 1280, 1280 x 1280 |
| 17.9 | 60 | map | gelu 2 x 1024 x 5120 |
| 13.5 | 60 | product | linear 2 x 1024 x 5120, 1280 x 5120, 1280 |
| 11.4 | 60 | map | mul 2 x 1024 x 5120, 2 x 1024 x 5120 |
| 10.5 | 132 | product | linear 2 x 1024 x 1280, 1280 x 1280, 1280 |
| 9.2 | 180 | map | add 2 x 1024 x 1280, 2 x 1024 x 1280 |
| 8.8 | 180 | normalize | layer_norm 2 x 1024 x 1280, 1280, 1280 |

SDXL VAE, decoding:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 20.0 | 5 | product | conv 1 x 128 x 1024 x 1024, 128 x 128 x 3 x 3, 128 |
| 18.1 | 30 | map | group_norm 1 x 128 x 1024 x 1024, 128, 128 |
| 15.6 | 7 | product | conv 1 x 512 x 256 x 256, 512 x 512 x 3 x 3, 512 |
| 15.4 | 5 | product | conv 1 x 256 x 512 x 512, 256 x 256 x 3 x 3, 256 |
| 13.7 | 1 | product | conv 1 x 256 x 1024 x 1024, 256 x 256 x 3 x 3, 256 |
| 10.9 | 1 | product | conv 1 x 256 x 1024 x 1024, 128 x 256 x 3 x 3, 128 |
| 9.7 | 1 | attention | attention 1 x 1 x 16384 x 512, 1 x 1 x 16384 x 512, 1 x 1 x 16384 x 512 |
| 9.0 | 6 | map | silu 1 x 128 x 1024 x 1024 |
| 8.9 | 1 | product | conv 1 x 512 x 512 x 512, 512 x 512 x 3 x 3, 512 |
| 8.2 | 25 | map | group_norm 1 x 256 x 512 x 512, 256, 256 |

ViT-B/16, 32 images:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 7.3 | 3 | product | conv 32 x 3 x 224 x 224, 768 x 3 x 16 x 16, 768 |
| 5.9 | 48 | product | linear 32 x 197 x 768, 768 x 768, 768 |
| 5.0 | 12 | map | gelu 32 x 197 x 3072 |
| 4.5 | 12 | product | linear 32 x 197 x 768, 3072 x 768, 3072 |
| 3.6 | 12 | product | linear 32 x 197 x 3072, 768 x 3072, 768 |
| 3.0 | 12 | attention | attention 32 x 12 x 197 x 64, 32 x 12 x 197 x 64, 32 x 12 x 197 x 64 |
| 2.6 | 75 | normalize | layer_norm 32 x 197 x 768, 768, 768 |
| 2.4 | 24 | map | add 32 x 197 x 768, 32 x 197 x 768 |
| 0.2 | 2 | move | cat |
| 0.1 | 1 | map | add 32 x 197 x 768, 1 x 197 x 768 |

Diffusion transformer, 7.4 M parameters, a training step of 128 images:

| ms | Commands | Family | Call |
|---:|---:|---|---|
| 7.0 | 36 | move | linear_backward 128 x 256 x 256, 128 x 256 x 768, 768 x 256 |
| 6.7 | 6 | map | gelu_backward 128 x 256 x 1024, 128 x 256 x 1024 |
| 6.2 | 77 | reduce | sum 128 x 256 x 256 |
| 5.1 | 38 | map | mul 128 x 256 x 256, 128 x 1 x 256 |
| 4.8 | 30 | reduce | linear_backward 128 x 256 x 256, 128 x 256 x 1024, 1024 x 256 |
| 4.3 | 24 | map | add 128 x 256 x 256, 128 x 256 x 256 |
| 3.6 | 30 | product | linear_backward 128 x 256 x 1024, 128 x 256 x 256, 256 x 1024 |
| 3.5 | 39 | map | to_copy 128 x 256 x 256 |
| 3.2 | 6 | map | gelu 128 x 256 x 1024 |
| 3.2 | 25 | map | mul 128 x 256 x 256, 128 x 256 x 256 |

## Batch size

```
python docs/measure/models.py --device tt --steps 6 --batches 16,32,64,128,256,512,1024 dit classifier
```

Milliseconds a training step.

| Program | Batch | One card | V100, fp16 | Card / V100 |
|---|---:|---:|---:|---:|
| Diffusion transformer, 7.4 M | 16 | 31.5 | 21.4 | 1.47 |
| Diffusion transformer, 7.4 M | 32 | 38.0 | 22.2 | 1.71 |
| Diffusion transformer, 7.4 M | 64 | 55.7 | 34.6 | 1.61 |
| Diffusion transformer, 7.4 M | 128 | 92.4 | 59.6 | 1.55 |
| Diffusion transformer, 7.4 M | 256 | 164.8 | 107.0 | 1.54 |
| Diffusion transformer, 7.4 M | 512 | 309.2 | 205.4 | 1.51 |
| Diffusion transformer, 7.4 M | 1024 | 597.3 | 400.6 | 1.49 |
| Vision transformer, 4.8 M | 16 | 19.7 | 18.6 | 1.06 |
| Vision transformer, 4.8 M | 32 | 22.1 | 17.9 | 1.23 |
| Vision transformer, 4.8 M | 64 | 28.7 | 20.4 | 1.41 |
| Vision transformer, 4.8 M | 128 | 41.9 | 20.1 | 2.08 |
| Vision transformer, 4.8 M | 256 | 67.8 | 25.4 | 2.67 |
| Vision transformer, 4.8 M | 512 | 119.1 | 44.5 | 2.68 |
| Vision transformer, 4.8 M | 1024 | 224.2 | 80.3 | 2.79 |

## Memory

The most memory held by tensors during the steps of [Models](#models), from `max_memory_allocated()`.

| Program | Batch | One card, MiB | V100, fp16, MiB |
|---|---|---:|---:|
| SDXL U-Net, a step with guidance | 2 latents | 5,864 | 5,221 |
| SDXL VAE, decoding | 1 latent | 1,823 | 2,607 |
| ViT-B/16, 32 images | 32 images | 312 | 293 |
| ViT-B/16, one image | 1 image | 193 | 177 |
| Diffusion transformer, 7.4 M | 128 images | 2,616 | 2,624 |
| Diffusion transformer, 32.6 M | 128 images | 7,757 | 7,758 |
| Vision transformer, 4.8 M | 256 images | 999 | 1,084 |
| Language model, 4.8 M | 64 x 256 characters | 1,002 | 1,084 |
| ResNet-18, 11.2 M | 128 images | 653 | 470 |
