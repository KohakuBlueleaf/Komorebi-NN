"""Draws a picture with SDXL through diffusers: python examples/sdxl.py "a red gate in a
lake" [--compile] [--device cuda]. It needs diffusers, transformers and accelerate, and
downloads the model the first time."""

import argparse
import time

import torch
from diffusers import StableDiffusionXLPipeline


def main():
    """Loads the model, draws two pictures and saves them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="a red gate in an autumn lake")
    parser.add_argument("--device", default="tt")
    parser.add_argument("--model", default="KBlueLeaf/Kohaku-XL-Zeta")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument(
        "--compile", action="store_true", help="torch.compile the U-Net's blocks"
    )
    args = parser.parse_args()

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, dtype=torch.bfloat16
    ).to(args.device)
    if args.compile:
        pipe.unet.compile_repeated_blocks()  # traced once a kind, not once a block

    for seed in range(2):
        began = time.perf_counter()
        noise = torch.Generator(args.device).manual_seed(seed)
        image = pipe(
            args.prompt, num_inference_steps=args.steps, generator=noise
        ).images[0]
        image.save(f"sdxl-{seed}.png")
        print(f"sdxl-{seed}.png: {time.perf_counter() - began:.1f} s")


if __name__ == "__main__":
    main()
