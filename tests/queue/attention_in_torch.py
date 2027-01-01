"""Attention with causal, a mask and dropout, forward and backward, by the device's
kernel: without dropout against the face's composed form, which a call with both a mask
and causal gets; with it against float64 over the weights the kernel is seen to keep,
whose numbers are its own. KOMOREBI_NN_DEVICE=cards, through the card queue.
"""

import argparse
import itertools

import torch

import komorebi_nn

# batch, heads, queries, keys, columns of q and k, of v, and where fewer the heads of k
SHAPES = [
    (1, 1, 32, 32, 32, 32),
    (2, 3, 65, 65, 64, 64),
    (1, 2, 40, 70, 64, 96),
    (2, 2, 70, 40, 33, 50),
    (1, 2, 300, 300, 64, 64),
    (3, 2, 1, 37, 64, 64),
    (2, 4, 128, 512, 64, 32),
    (1, 1, 512, 128, 64, 64),
    (1, 1, 1500, 1500, 64, 64),  # keys of several commands' gradients
    (2, 8, 70, 70, 64, 64, 2),
]
MASKS = ["causal", "padding", "bool", "float", "low", "infinite", "own", "learned"]
# The most rms of the difference over that of the result, bf16 against fp32. The matrix
# unit cuts a factor's low bits: in one phase (LoFi) most of them, in two (HiFi2) enough
# to leave a gradient that nearly cancels about 1.7e-2 off. LoFi's bound is what its cut
# gives: with each product's left factor cut to 7 bits and its right one to 5, float64
# has dq of tokens that share a part up to 9.8e-2 off, the card within 3e-3 of that.
MOST = {"LoFi": 1e-1, "HiFi2": 2e-2, "HiFi3": 1.5e-2, "HiFi4": 1.5e-2}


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
    if kind == "own":  # a value for every score
        return torch.randn(batch, heads, rows, keys, generator=dice).bfloat16()
    if kind == "learned":  # its gradient is asked for: a sum over the batch
        return torch.randn(1, heads, rows, keys, generator=dice)
    return torch.ones(rows, keys, dtype=torch.bool)


def with_causal(mask):
    """The mask that hides what `mask` and causal do, on the device."""
    rows, keys = mask.shape[-2:]
    seen = torch.ones(max(rows, 1), keys, dtype=torch.bool).tril()
    if mask.dtype == torch.bool:
        return (mask & seen).to("tt")
    return mask.masked_fill(~seen, -torch.inf).to("tt")


def less_largest(mask):
    """The mask with each row's largest value at 0: fp32 scores keep their digits."""
    if mask.dtype == torch.bool:
        return mask
    mask = mask.float()
    most = mask.amax(-1, keepdim=True).clamp(min=torch.finfo(torch.float32).min)
    return mask - most


def run(qkv, grad, mask, causal, dropout, seed, learns=False):
    """The output and the gradients of q, k and v, and of the mask where it learns."""
    qkv = [x.detach().requires_grad_() for x in qkv]
    asked = qkv
    if learns:
        mask = mask.detach().requires_grad_()
        asked = [*qkv, mask]
    torch.manual_seed(seed)
    out = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
        *qkv, mask, dropout, causal
    )[0]
    return [out.detach(), *torch.autograd.grad(out, asked, grad)]


def kept_weights(shape, share, seed):
    """Which weights a call of these sizes keeps, [batch, heads, rows, keys]: with q
    zero all are alike, and with v the identity the output shows each."""
    batch, heads, rows, keys, deep = shape[:5]
    shared = shape[6] if len(shape) > 6 else heads
    q = torch.zeros(batch, heads, rows, deep, dtype=torch.bfloat16, device="tt")
    k = torch.zeros(batch, shared, keys, deep, dtype=torch.bfloat16, device="tt")
    eye = torch.eye(keys, dtype=torch.bfloat16).expand(batch, shared, keys, keys)
    kept = []
    for v in eye.split(512, -1):  # v as wide as the kernel takes it
        torch.manual_seed(seed)
        out = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
            q, k, v.contiguous().to("tt"), None, share, False
        )[0]
        kept.append(out.cpu() != 0)
    return torch.cat(kept, -1)


def reference(qkv, grad, mask, kept, share, learns):
    """The output and the gradients in float64, over the weights `kept`; `mask` hides
    keys or is added."""
    q, k, v = (x.double().requires_grad_() for x in qkv)
    asked = [q, k, v]
    if learns:
        mask = mask.double().requires_grad_()
        asked.append(mask)
    heads = q.shape[1] // k.shape[1]
    scores = q @ k.repeat_interleave(heads, 1).mT / q.shape[-1] ** 0.5
    if mask.dtype == torch.bool:
        scores = scores.masked_fill(~mask, -torch.inf)
    else:
        scores = scores + mask
    # a row that sees no key has weights of 0
    seen = (scores > -torch.inf).any(-1, keepdim=True)
    weights = scores.masked_fill(~seen, 0).softmax(-1) * seen
    out = weights * kept / (1 - share) @ v.repeat_interleave(heads, 1)
    return [out.detach(), *torch.autograd.grad(out, asked, grad.double())]


def drops_alike(mask):
    """Whether a gradient drops the weights its output dropped, far into the generator's
    numbers. With v and its gradient the identity both show which weights were kept."""
    state = (0).to_bytes(8, "little") + (2**33 + 1000).to_bytes(8, "little")
    torch.tt.set_rng_state(torch.tensor(list(state), dtype=torch.uint8))
    q = torch.zeros(1, 1, 64, 64, dtype=torch.bfloat16, device="tt")
    eye = torch.eye(64, dtype=torch.bfloat16).expand(1, 1, 64, 64).contiguous()
    v = eye.to("tt").requires_grad_()
    out = torch.ops.aten._scaled_dot_product_fused_attention_overrideable(
        q, q, v, mask, 0.1, True
    )[0]
    out.backward(eye.to("tt"))
    seen = torch.ones(64, 64, dtype=torch.bool).tril()
    return torch.equal((out.cpu() != 0) & seen, (v.grad.cpu().mT != 0) & seen)


# (batch, heads, queries, keys), then what: tokens that share a part, as features do
# as a training starts, a first key of its own, padding on the left, one key seen
SHARED = [
    ((4, 8, 256, 256), "causal"),
    ((4, 8, 256, 256), "causal, a sink key"),
    ((2, 4, 300, 231), "every key"),
    ((2, 4, 300, 231), "left padding"),
    ((2, 4, 77, 64), "one key"),
    # keys past one block and one command, whose rows' means a pass makes
    ((1, 4, 1536, 1536), "causal"),
    ((1, 2, 128, 1500), "every key"),
    ((2, 4, 300, 1100), "left padding"),
]


def shared_part(shape, kind, dice):
    """The differences of the output and the gradients from float64, as in main(): where
    m = g . out is of another g than g v^T, D's rows do not sum to 0 and what is left
    goes into dq along the keys' common part."""
    batch, heads, rows, keys = shape

    def part(n):  # the tokens' own, and what all of a head's share
        common = torch.randn(1, heads, 1, 64, generator=dice)
        return torch.randn(batch, heads, n, 64, generator=dice) + common

    q, k, v, grad = part(rows), part(keys), part(keys), part(rows) * 1e-3
    if "sink" in kind:
        k[:, :, 0] = 6 * torch.randn(batch, heads, 64, generator=dice)
    q, k, v, grad = (x.bfloat16() for x in (q, k, v, grad))
    seen = torch.ones(batch, 1, 1, keys, dtype=torch.bool)
    if kind == "left padding":
        seen[1:, :, :, : keys // 3] = False
    if kind == "one key":
        seen[0, :, :, 1:] = False
    causal = "causal" in kind
    alike = kind in ("left padding", "one key")
    mask = seen if alike else None
    held = seen if alike else torch.ones(rows, keys, dtype=torch.bool)
    if causal:
        held = held & torch.ones(rows, keys, dtype=torch.bool).tril()
    host = [x.double().requires_grad_() for x in (q, k, v)]
    scores = host[0] @ host[1].mT / 8
    out = scores.masked_fill(~held, -torch.inf).softmax(-1) @ host[2]
    want = [out.detach(), *torch.autograd.grad(out, host, grad.double())]
    q, k, v, grad = (x.contiguous().to("tt") for x in (q, k, v, grad))
    on = None if mask is None else mask.to("tt")
    made = run((q, k, v), grad, on, causal, 0.0, 0)
    return [
        float((a.cpu().double() - b).norm() / b.norm().clamp(min=1e-30))
        for a, b in zip(made, want, strict=True)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dropouts", nargs="+", type=float, default=[0.0, 0.1, 0.5])
    p.add_argument("--cards", type=int, default=1)
    p.add_argument("--part", default="1/1", help="I/N: every Nth case from the Ith on")
    args = p.parse_args()
    first, step = (int(n) for n in args.part.split("/"))
    if args.cards > 1:  # one card is the first that the process sees
        komorebi_nn.mesh(range(args.cards), split_from=16)
    wrong, cases = 0, 0
    most = MOST[komorebi_nn.current_numerics().fidelity]
    # by the kernel, and composed, which a mask with causal gets
    for mask in (None, torch.ones(64, 64, dtype=torch.bool, device="tt")):
        if not drops_alike(mask):
            wrong += 1
            print(f"mask {mask is not None}: the gradient drops other weights")
    drawn = itertools.product(SHAPES, MASKS, args.dropouts)
    for count, (shape, kind, share) in enumerate(drawn):
        if count % step != first - 1:
            continue
        cases += 1
        batch, heads, rows, keys, deep, value = shape[:6]
        shared = shape[6] if len(shape) > 6 else heads
        dice = torch.Generator().manual_seed(count)
        sizes = [(rows, deep), (keys, deep), (keys, value), (rows, value)]
        q, k, v, grad = (
            torch.randn(batch, n, *s, generator=dice).bfloat16()
            for n, s in zip((heads, shared, shared, heads), sizes, strict=True)
        )
        if keys <= 128:  # the output is the weights that v meets
            v = torch.eye(keys).bfloat16().expand(batch, shared, keys, keys)
            grad = torch.randn(batch, heads, rows, keys, generator=dice).bfloat16()
        q, k, v, grad = (x.contiguous().to("tt") for x in (q, k, v, grad))
        mask, learns = mask_of(kind, shape, dice), kind == "learned"
        if share == 0:
            both = less_largest(with_causal(mask).cpu()).to("tt")
            want = run((q, k, v), grad, both, True, share, count, learns)
        else:
            host = [x.cpu() for x in (q, k, v)]
            want = reference(
                host,
                grad.cpu(),
                less_largest(with_causal(mask).cpu()),
                kept_weights(shape, share, count),
                share,
                learns,
            )
        if kind == "causal":
            made = run((q, k, v), grad, None, True, share, count, learns)
        else:
            hides = with_causal(mask)
            made = run((q, k, v), grad, hides, False, share, count, learns)
        want = [x.cpu().float() for x in want]
        far = [
            float((a.cpu().float() - b).norm() / b.norm().clamp(min=1))  # 0: one key
            for a, b in zip(made, want, strict=True)
        ]
        off = 0
        if keys <= 128:
            off = int(((made[0].cpu() != 0) != (want[0].bfloat16() != 0)).sum())
        if off or not max(far) < most:
            wrong += 1
            print(f"{shape} {kind} {share}: away {far}, weights not alike {off}")
    for count, (shape, kind) in enumerate(SHARED):
        if count % step != first - 1:
            continue
        far = shared_part(shape, kind, torch.Generator().manual_seed(count))
        cases += 1
        if not max(far) < most:
            wrong += 1
            print(f"shared part {shape} {kind}: away {far}")
    fallbacks = komorebi_nn.fallback_counts() or "no fallback"
    print(f"{cases + 2} cases, {wrong} wrong; {fallbacks}")
    komorebi_nn.close()
    raise SystemExit(bool(wrong))


if __name__ == "__main__":
    main()
