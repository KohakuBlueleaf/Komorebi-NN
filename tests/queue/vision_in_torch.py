"""torchvision's nms and roi_align from torch on the cards: which boxes stay, exactly as
on the CPU, and the samples of boxes with their gradient, and what they cost."""

import argparse
import sys
import time

import torch
import torchvision.ops as ops

import komorebi_nn

COUNTS = (0, 1, 2, 16, 31, 33, 200, 512, 513, 1000, 1025, 3000, 9000)
THRESHOLDS = (0.0, 0.3, 1 / 3, 0.5, 0.7, 0.99, 1.0)


def boxes_of(rng, n, whole, size=200.0):
    """[n, 4], of whole numbers where ties between overlaps are asked for."""
    low = torch.rand(n, 2, generator=rng) * size
    long = torch.rand(n, 2, generator=rng) * size / 4 + 1
    if whole:
        low, long = (low / 8).floor(), (long / 8).ceil()
    return torch.cat([low, low + long], 1)


def kept(rng):
    """What is wrong with the boxes that stay."""

    def number(high):
        return int(torch.randint(0, high, (), generator=rng))

    n, threshold = COUNTS[number(len(COUNTS))], THRESHOLDS[number(len(THRESHOLDS))]
    boxes, scores = boxes_of(rng, n, number(2)), torch.rand(n, generator=rng)
    if number(2):
        scores = (scores * 8).round() / 8
    told = f"{n} boxes at {threshold:.3f}"
    if number(3) == 0:
        kinds = torch.randint(0, 5, (n,), generator=rng)
        call = boxes, scores, kinds, threshold
        # by the device torchvision goes another way for many boxes: its own here
        right = ops.boxes._batched_nms_coordinate_trick(*call)
        got = ops.batched_nms(
            boxes.to("tt"), scores.to("tt"), kinds.to("tt"), threshold
        )
        told = f"batched_nms of {told}"
    else:
        right = ops.nms(boxes, scores, threshold)
        got = ops.nms(boxes.to("tt"), scores.to("tt"), threshold)
        told = f"nms of {told}"
    if got.dtype != torch.int64 or not torch.equal(got.cpu(), right):
        return f"{told}: {got.numel()} stay, {right.numel()} on the CPU"


def sampled(rng):
    """What is wrong with a roi_align or its gradient."""

    def one(*values):
        return values[int(torch.randint(0, len(values), (), generator=rng))]

    shape = one(1, 2, 3), one(1, 3, 32, 64), one(1, 7, 32, 50), one(1, 20, 64)
    n, out, samples = one(0, 1, 7, 40), one(1, 2, 7, (3, 5)), one(-1, 1, 2, 3)
    dtype, scale, aligned = (
        one(torch.float32, torch.bfloat16),
        one(1.0, 0.25),
        one(0, 1),
    )
    boxes = boxes_of(rng, n, one(0, 1), size=max(shape[2:]) / scale)
    batch = torch.randint(0, shape[0], (n, 1), generator=rng)
    # no sample on the border, where a rounding takes it or leaves it out
    rois = torch.cat([batch.float(), boxes - one(0, 3) + 0.0137], 1)
    x = torch.randn(shape, generator=rng).to(dtype)
    told = f"roi_align {shape} {n} {out} {samples} {scale} {aligned} {str(dtype)[6:]}"
    how = {"spatial_scale": scale, "sampling_ratio": samples, "aligned": bool(aligned)}
    results, weight = [], None
    for device, kind in (("cpu", torch.float64), ("tt", dtype)):
        a = x.to(kind).to(device).requires_grad_()
        r = rois.to(kind if device == "cpu" else torch.float32).to(device)
        y = ops.roi_align(a, r, out, **how)
        weight = torch.randn(y.shape, generator=rng) if weight is None else weight
        (y * weight.to(kind).to(device)).sum().backward()
        results.append((y.detach().cpu().double(), a.grad.cpu().double()))
    bound = 1e-4 if dtype == torch.float32 else 2e-2
    for name, right, got in zip(("", "its gradient, "), *results, strict=True):
        if got.shape != right.shape:
            return f"{told}: {name}{tuple(got.shape)}"
        most = right.abs().max().clamp_min(1e-3) if right.numel() else 1
        off = float((got - right).abs().max() / most) if right.numel() else 0.0
        if not off <= bound:
            return f"{told}: {name}off by {off:.1e}"


def times():
    rng = torch.Generator().manual_seed(0)
    listed = {}
    for n in (1000, 4500, 9000, 25000):
        boxes, scores = boxes_of(rng, n, False, 1000.0), torch.rand(n, generator=rng)
        a, b = boxes.to("tt"), scores.to("tt")
        stay = ops.nms(boxes, scores, 0.7).numel()
        listed[f"nms of {n} boxes, {stay} stay"] = lambda a=a, b=b: ops.nms(a, b, 0.7)
    x = torch.randn(2, 256, 64, 64)
    boxes = boxes_of(rng, 1024, False, 800.0)
    rois = torch.cat([(torch.arange(1024) % 2)[:, None].float(), boxes], 1).to("tt")
    for dtype in (torch.float32, torch.bfloat16):
        a = x.to("tt", dtype).requires_grad_()
        y = ops.roi_align(a, rois, 7, 1 / 16, 2)
        g, told = (
            torch.ones_like(y),
            f"1024 boxes of 2 x 256 x 64 x 64, {str(dtype)[6:]}",
        )
        listed[f"roi_align, {told}"] = lambda a=a: ops.roi_align(a, rois, 7, 1 / 16, 2)
        listed[f"its gradient, {told}"] = lambda a=a, y=y, g=g: torch.autograd.grad(
            y, a, g, retain_graph=True
        )
    for name, run in listed.items():
        best = float("inf")
        for _ in range(4):
            start = time.perf_counter()
            run()
            komorebi_nn.synchronize()
            best = min(best, time.perf_counter() - start)
        print(f"{name}: {best * 1e6:.0f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards", type=int, default=1)
    parser.add_argument("--cases", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-times", action="store_true")
    args = parser.parse_args()
    komorebi_nn.mesh(range(args.cards), split_from=16)
    wrong = 0
    for k in range(args.cases):
        rng = torch.Generator().manual_seed(args.seed * 100000 + k)
        try:
            said = (kept, sampled)[k % 2](rng)
        except Exception as error:
            said = str(error)[:300]
        if said:
            wrong += 1
            print(f"case {k}: {said}", flush=True)
    print(f"ran {args.cases} cases, wrong {wrong}", flush=True)
    if not args.no_times:
        times()
    komorebi_nn.close()
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
