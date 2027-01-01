"""ViT-B/16 of transformers from a batch on the host to its logits on the host, on the
device tt and with tt-xla: images a second, and how far the logits are from the CPU's.

    python docs/measure/vit.py --device tt
    python docs/measure/vit.py --device xla --level 0

tt-xla needs an environment of its own, with pjrt-plugin-tt and its torch-xla. Both
get the same model with the same random weights and the same batches, in bfloat16."""

import argparse
import statistics
import time

import torch
from transformers import ViTConfig, ViTForImageClassification

BATCHES, WARM, RUNS = (1, 10, 32), 3, 30


def ways(name, level, model):
    """(the device, {what it is called: the model there})."""
    model = model.to(torch.bfloat16)
    if name == "tt":
        import komorebi_nn  # noqa: F401, PLC0415

        model = model.to("tt")
        return "tt", {"eager": model, "compiled": torch.compile(model)}
    import torch_xla  # noqa: PLC0415
    import torch_xla.runtime  # noqa: PLC0415

    torch_xla.runtime.set_device_type("TT")
    torch_xla.set_custom_compile_options({"optimization_level": level})
    model.compile(backend="tt")
    device = torch_xla.device()
    return device, {f"level {level}": model.to(device)}


@torch.no_grad()
def main():
    """Prints a line for each way and batch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("tt", "xla"), default="tt")
    parser.add_argument("--level", type=int, default=0, help="tt-xla's optimization")
    args = parser.parse_args()
    torch.manual_seed(0)
    model = ViTForImageClassification(ViTConfig(num_labels=1000)).eval()
    batches = {n: torch.randn(n, 3, 224, 224) for n in BATCHES}
    right = {n: model(x).logits for n, x in batches.items()}
    device, models = ways(args.device, args.level, model)
    for way, there in models.items():
        for n, x in batches.items():
            images, times = x.to(torch.bfloat16).to(device), []
            for _ in range(WARM + RUNS):
                start = time.perf_counter()
                logits = there(images).logits.cpu()
                times.append((time.perf_counter() - start) * 1e3)
            ms = statistics.median(times[WARM:])
            error = (logits.float() - right[n]).norm() / right[n].norm()
            said = f"{args.device} {way}\tbatch {n}\t{ms:.2f} ms"
            said += f"\t{n / ms * 1e3:.0f} a second\tfirst {times[0] / 1e3:.2f} s"
            print(f"{said}\terror {error:.1e}", flush=True)


if __name__ == "__main__":
    main()
