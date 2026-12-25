"""Attention with causal, a mask and dropout, forward and backward, by the device's kernel
against the face's composed form, which a call with both a mask and causal gets: the same
weights dropped, element for element. KOMOREBI_NN_DEVICE=cards, through the card queue.
"""

import argparse
import itertools

import torch

import komorebi_nn

# batch, heads, queries, keys, columns of q and k, of v
SHAPES = [
    (1, 1, 32, 32, 32, 32),
    (2, 3, 65, 65, 64, 64),
    (1, 2, 40, 70, 64, 96),
    (2, 2, 70, 40, 33, 50),
    (1, 2, 300, 300, 64, 64),
    (3, 2, 1, 37, 64, 64),
    (2, 4, 128, 512, 64, 32),
    (1, 1, 512, 128, 64, 64),
]
MASKS = ["causal", "padding", "bool", "float", "low", "infinite"]
MOST = 1.5e-2  # rms of the difference over that of the result; bf16 against fp32


def mask_of(kind, shape, dice):
    """A mask that is added or says which keys are seen; causal: of every key."""
    batch, heads, rows, keys = shape[:4]
    if kind == "padding":  # on the left, as of prompts of several lengths
        most = max(1, keys - 1)
        begin = torch.randint(0, most, (batch, 1), generator=dice)
        seen = (torch.arange(keys)[None] >= begin).reshape(batch, 1, 1, keys)
        return seen.expand(batch, 1, rows, keys)
    if kind == "bool":  # some queries see nothing
        some = torch.rand(rows, keys, generator=dice) < 0.6
        return some & (torch.rand(rows, 1, generator=dice) < 0.9)
    if kind == "float":
        return 3 * torch.randn(batch, 1, rows, keys, generator=dice)
    if kind == "low":  # some queries see nothing but -1e9, the keys' softmax still
        hidden = torch.rand(batch, 1, rows, keys, generator=dice) < 0.3
        hidden |= torch.rand(batch, 1, rows, 1, generator=dice) < 0.2
        return torch.zeros(hidden.shape).masked_fill(hidden, -1e9)
    if kind == "infinite":
        hidden = torch.rand(batch, heads, rows, keys, generator=dice) < 0.3
        return torch.zeros(hidden.shape).masked_fill(hidden, -torch.inf)
    return torch.ones(rows, keys, dtype=torch.bool)


def with_causal(mask):
    """The mask that hides what `mask` and causal do, on the device."""
    rows, keys = mask.shape[-2:]
    seen = torch.ones(max(rows, 1), keys, dtype=torch.bool).tril()
    if mask.dtype == torch.bool:
        return (mask & seen).to("tt")
    return mask.masked_fill(~seen, -torch.inf).to("tt")


def less_largest(mask):
    """The same mask with each row's largest value at 0: fp32 scores keep their digits."""
    if mask.dtype == torch.bool:
        return mask
    most = mask.amax(-1, keepdim=True).clamp(min=torch.finfo(torch.float32).min)
    return mask - most


def run(qkv, grad, mask, causal, dropout, seed):
    """The output and the gradients of q, k and v."""
    qkv = [x.detach().requires_grad_() for x in qkv]
    torch.manual_seed(seed)
    out = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
        *qkv, mask, dropout, causal
    )[0]
    return [out.detach(), *torch.autograd.grad(out, qkv, grad)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dropouts", nargs="+", type=float, default=[0.0, 0.1, 0.5])
    args = p.parse_args()
    wrong, count = 0, 0
    for shape, kind, share in itertools.product(SHAPES, MASKS, args.dropouts):
        batch, heads, rows, keys, deep, value = shape
        dice = torch.Generator().manual_seed(count)
        sizes = [(rows, deep), (keys, deep), (keys, value), (rows, value)]
        q, k, v, grad = (
            torch.randn(batch, heads, *s, generator=dice).bfloat16() for s in sizes
        )
        if keys <= 128:  # the output is the weights that v meets
            v = torch.eye(keys).bfloat16().expand(batch, heads, keys, keys)
            grad = torch.randn(batch, heads, rows, keys, generator=dice).bfloat16()
        q, k, v, grad = (x.contiguous().to("tt") for x in (q, k, v, grad))
        mask = mask_of(kind, shape, dice)
        both = less_largest(with_causal(mask).cpu()).to("tt")
        want = run((q, k, v), grad, both, True, share, count)
        if kind == "causal":
            made = run((q, k, v), grad, None, True, share, count)
        else:
            made = run((q, k, v), grad, with_causal(mask), False, share, count)
        want = [x.cpu().float() for x in want]
        far = [
            float((a.cpu().float() - b).norm() / b.norm().clamp(min=1))  # 0: one key
            for a, b in zip(made, want, strict=True)
        ]
        off = 0
        if keys <= 128:
            off = int(((made[0].cpu() != 0) != (want[0].bfloat16() != 0)).sum())
        count += 1
        if off or not max(far) < MOST:
            wrong += 1
            print(f"{shape} {kind} {share}: away {far}, weights not alike {off}")
    print(
        f"{count} cases, {wrong} wrong; {komorebi_nn.fallback_counts() or 'no fallback'}"
    )
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
