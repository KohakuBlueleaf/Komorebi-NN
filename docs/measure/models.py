"""The time of whole models, the same script on every device:

    python docs/measure/models.py --device tt unet vae vit32
    python docs/measure/models.py --device tt --cards 2 dit dit-large
    python docs/measure/models.py --device cuda --dtype float16 unet
    python docs/measure/models.py --device tt --batches 16,64,256 dit
    python docs/measure/models.py --device tt --compile unet

A step is waited for. The time is the median of --steps of them after a warm-up; the
first step's time and the peak of the device's memory stand beside it. A model in
training runs forward, backward, the clipping of the gradients and AdamW, under
torch.autocast. --compile: the U-Net's blocks are compiled, each kind traced once, in
the first step. The SDXL models need `pip install diffusers transformers accelerate`."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import classifier  # noqa: E402
import diffusion  # noqa: E402
import language  # noqa: E402

SDXL = "KBlueLeaf/Kohaku-XL-Zeta"


class Residual(nn.Module):
    """Two convolutions and what they are added to."""

    def __init__(self, before, after, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(before, after, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(after)
        self.conv2 = nn.Conv2d(after, after, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(after)
        self.short = nn.Identity()
        if stride > 1 or before != after:
            short = nn.Conv2d(before, after, 1, stride, bias=False)
            self.short = nn.Sequential(short, nn.BatchNorm2d(after))

    def forward(self, x):
        """`x` after the block."""
        y = self.norm2(self.conv2(self.norm1(self.conv1(x)).relu()))
        return (y + self.short(x)).relu()


def resnet18():
    """ResNet-18 as it is used on images of 32 x 32: no pooling at its start."""
    layers = [nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU()]
    before = 64
    for width in (64, 128, 256, 512):
        layers.append(Residual(before, width, 1 if width == 64 else 2))
        layers.append(Residual(width, width, 1))
        before = width
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 10)
    )


def training(model, batch, loss_of, after=None):
    """A step of `model` on `batch`, which is on the CPU, made ready for args.device."""

    def ready(args, dtype):
        model.to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        # float16 needs its losses scaled, as a script that trains in it does
        scaler = torch.amp.GradScaler(args.device, enabled=dtype == torch.float16)

        def step():
            there = [x.to(args.device) for x in batch]
            with torch.autocast(args.device, dtype=dtype, enabled=dtype.itemsize == 2):
                loss = loss_of(model, *there)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if after:
                after(model)
            return loss.detach()

        return step

    return ready


def dit(width, depth):
    """examples/diffusion.py's step, with its averaged weights."""

    def make(batch):
        images = torch.rand(batch, 3, 32, 32).mul(2).sub(1)
        labels = torch.randint(0, diffusion.CLASSES, (batch,))
        model = diffusion.DiT(width, depth, width // 64)
        averaged = []

        def after(model):
            if not averaged:
                copied = diffusion.DiT(width, depth, width // 64)
                averaged.append(copied.to(images_on(model)).requires_grad_(False))
            diffusion.update(averaged[0], model, 0.999)

        return training(model, [images, labels], diffusion.flow_loss, after)

    return make


def images_on(model):
    """The device of a model."""
    return next(model.parameters()).device


def vision(batch):
    """examples/classifier.py's step."""
    images = torch.rand(batch, 3, 32, 32).mul(2).sub(1)
    labels = torch.randint(0, 10, (batch,))
    model = classifier.ViT(256, 6, 0.1)

    def loss(model, images, labels):
        return F.cross_entropy(model(images).float(), labels, label_smoothing=0.1)

    return training(model, [images, labels], loss)


def convolutional(batch):
    """A step of ResNet-18 on images of 32 x 32."""
    images = torch.rand(batch, 3, 32, 32).mul(2).sub(1)
    labels = torch.randint(0, 10, (batch,))

    def loss(model, images, labels):
        return F.cross_entropy(model(images).float(), labels)

    return training(resnet18(), [images, labels], loss)


def letters(batch):
    """examples/language.py's step, on characters drawn at random."""
    text = torch.randint(0, 118, (batch, 257))
    model = language.Language(118, 256, 256, 6, 0.1)

    def loss(model, text):
        scores = model(text[:, :-1]).float()
        return F.cross_entropy(scores.flatten(0, 1), text[:, 1:].flatten())

    return training(model, [text], loss)


def vit_b16(batch):
    """ViT-B/16 forward, with weights drawn at random."""

    def ready(args, dtype):
        from transformers import (  # noqa: PLC0415
            ViTConfig,
            ViTForImageClassification,
        )

        config = ViTConfig(num_labels=1000)
        model = ViTForImageClassification(config).to(args.device, dtype).eval()
        images = torch.randn(batch, 3, 224, 224).to(args.device, dtype)
        return lambda: model(images).logits

    return ready


def unet(batch):
    """A step of SDXL's U-Net: `batch` latents of 128 x 128, 77 tokens."""

    def ready(args, dtype):
        from diffusers import UNet2DConditionModel  # noqa: PLC0415

        model = UNet2DConditionModel.from_pretrained(
            args.sdxl, subfolder="unet", torch_dtype=dtype
        )
        model.to(args.device).eval()
        if args.compile:
            model.compile_repeated_blocks()
        there = {"device": args.device, "dtype": dtype}
        x = torch.randn(batch, 4, 128, 128).to(**there)
        text = torch.randn(batch, 77, 2048).to(**there)
        more = {
            "text_embeds": torch.randn(batch, 1280).to(**there),
            "time_ids": torch.tensor([[1024.0, 1024, 0, 0, 1024, 1024]] * batch).to(
                **there
            ),
        }
        t = torch.tensor(999.0).to(args.device)
        return lambda: (
            model(x, t, encoder_hidden_states=text, added_cond_kwargs=more).sample
        )

    return ready


def vae(batch):
    """SDXL's VAE decodes `batch` latents of 128 x 128 to pictures of 1024 x 1024."""

    def ready(args, dtype):
        from diffusers import AutoencoderKL  # noqa: PLC0415

        model = AutoencoderKL.from_pretrained(
            args.sdxl, subfolder="vae", torch_dtype=dtype
        )
        model.to(args.device).eval()
        x = torch.randn(batch, 4, 128, 128).to(args.device, dtype)
        return lambda: model.decode(x).sample

    return ready


# name: (what makes it from a batch, the batch, whether it trains)
MODELS = {
    "unet": (unet, 2, False),
    "vae": (vae, 1, False),
    "vit1": (vit_b16, 1, False),
    "vit32": (vit_b16, 32, False),
    "dit": (dit(256, 6), 128, True),
    "dit-large": (dit(384, 12), 128, True),
    "classifier": (vision, 256, True),
    "resnet": (convolutional, 128, True),
    "language": (letters, 64, True),
}


def measure(name, batch, args):
    """Prints one model's line."""
    make, _, trains = MODELS[name]
    side = getattr(torch, args.device)
    torch.manual_seed(0)
    step = make(batch)(args, getattr(torch, args.dtype))
    side.synchronize()
    side.reset_peak_memory_stats()
    each = []
    with torch.set_grad_enabled(trains):
        for _ in range(1 + args.warm + args.steps):
            began = time.perf_counter()
            out = step()
            side.synchronize()
            each.append(time.perf_counter() - began)
    kept = [t * 1e3 for t in each[1 + args.warm :]]
    finite = "finite" if out.float().isfinite().all().item() else "NOT FINITE"
    said = f"{name}-compiled" if args.compile else name
    print(
        f"{said}\t{args.device}\t{args.cards}\t{args.dtype}\t{batch}"
        f"\t{statistics.median(kept):.2f}\t{min(kept):.2f}\t{max(kept):.2f}"
        f"\t{each[0]:.2f}\t{side.max_memory_allocated() / 2**20:.0f}\t{finite}",
        flush=True,
    )


def main():
    """A line for each model and batch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=MODELS)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--batches", help="16,32: instead of the model's own")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--sdxl", default=SDXL, help="the model's name or its folder")
    parser.add_argument("--compile", action="store_true", help="unet alone")
    args = parser.parse_args()
    if args.compile and args.names != ["unet"]:
        parser.error("--compile goes with unet alone")
    if args.device == "tt":
        import komorebi_nn  # noqa: PLC0415

        if args.cards > 1:
            komorebi_nn.mesh(range(args.cards))
    print(
        "model\tdevice\tcards\tdtype\tbatch\tmedian ms\tleast\tmost\tfirst s\tpeak MiB"
    )
    for name in args.names:
        own = [MODELS[name][1]]
        for batch in map(int, args.batches.split(",")) if args.batches else own:
            try:
                measure(name, batch, args)
            except RuntimeError as error:  # out of memory: the next one may fit
                print(
                    f"{name}\t{args.device}\t{args.cards}\t{args.dtype}\t{batch}",
                    end="",
                )
                print(f"\t{str(error).splitlines()[0][:160]}", flush=True)
            getattr(torch, args.device).empty_cache()


if __name__ == "__main__":
    main()
