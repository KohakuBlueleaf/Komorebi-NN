"""One SDXL picture of 1024 x 1024 from noise drawn on the CPU, so that every device
starts from the same numbers; with --against, how far its pixels are from another's.

    python docs/measure/picture.py --device cuda --dtype float32 --out float32.png
    python docs/measure/picture.py --device tt --out card.png --against float32.png

Needs `pip install diffusers transformers accelerate`. The first picture's time holds
the first calls; the second one's is the time the README gives."""

import argparse
import time

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image

PROMPT = (
    "no humans, scenery, mountain lake, small wooden shrine on an island, red torii, "
    "autumn leaves, reflection on the water, evening sky, lanterns, a quiet landscape "
    "at dusk, masterpiece, best quality, newest, safe"
)
NEGATIVE = "low quality, worst quality, old, early, text, watermark, blurry"
SEED, STEPS, GUIDANCE, SIZE = 20261225, 28, 5.0, 1024


def main():
    """Draws the picture twice; prints the times and the distance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--model", default="KBlueLeaf/Kohaku-XL-Zeta")
    parser.add_argument("--out", default="picture.png")
    parser.add_argument("--against", help="a picture to compare with")
    args = parser.parse_args()
    if args.device == "tt":
        import komorebi_nn  # noqa: F401, PLC0415

    dtype = getattr(torch, args.dtype)
    pipe = StableDiffusionXLPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(args.device)
    drawn = torch.Generator().manual_seed(SEED)
    noise = torch.randn(1, 4, SIZE // 8, SIZE // 8, generator=drawn).to(dtype)
    for turn in ("first", "second"):
        ends = []

        def ended(pipe, step, at, kept, ends=ends):
            getattr(torch, args.device).synchronize()
            ends.append(time.perf_counter())
            return kept

        start = time.perf_counter()
        picture = pipe(
            PROMPT,
            negative_prompt=NEGATIVE,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            height=SIZE,
            width=SIZE,
            latents=noise.clone(),
            callback_on_step_end=ended,
        ).images[0]
        end = time.perf_counter()
        step = np.median(np.diff(ends))
        print(
            f"{turn} picture {end - start:.2f} s; a step {step * 1e3:.1f} ms; "
            "decoding, "
            f"with its way to the host, {(end - ends[-1]) * 1e3:.0f} ms",
            flush=True,
        )
    picture.save(args.out)
    if args.against:
        mine, other = (
            np.asarray(p.convert("RGB")).astype(float)
            for p in (picture, Image.open(args.against))
        )
        print(f"{abs(mine - other).mean():.2f} of 255 from {args.against}, a pixel")


if __name__ == "__main__":
    main()
