"""Attention with key lengths, and over sequences packed back to back."""

import torch
import torch.nn.functional as F

from komorebi_nn import _C


def sdpa(q, k, v, key_lengths=None, is_causal=False, scale=None):
    """F.scaled_dot_product_attention of q [B, H, Sq, D], k and v [B, Hk, Sk, D], where
    row b sees its first key_lengths[b] keys (a list or an int tensor of B)."""
    mask = None
    if key_lengths is not None:
        lengths = torch.as_tensor(key_lengths, device=q.device).view(-1, 1, 1, 1)
        mask = torch.arange(k.size(-2), device=q.device) < lengths
        if is_causal:
            ones = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=q.device)
            mask, is_causal = mask & ones.tril(), False
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=q.size(1) != k.size(1),
    )


def _offsets(cu_seq):
    """Sequence offsets [0, .., total] as a list of ints."""
    return cu_seq.tolist() if isinstance(cu_seq, torch.Tensor) else list(cu_seq)


class _Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, at_q, at_k, causal, scale):
        out, lse = _C.packed_attention(q, k, v, mask, at_q, at_k, causal, scale)
        ctx.save_for_backward(q, k, v, out, lse, mask)
        ctx.how = (at_q, at_k, causal, scale)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, mask = ctx.saved_tensors
        grads = _C.packed_attention_backward(grad, q, k, v, out, lse, mask, *ctx.how)
        return (*grads, None, None, None, None, None)


def sdpa_varlen(
    q,
    k,
    v,
    cu_seq_q,
    cu_seq_k=None,
    max_q=None,
    max_k=None,
    is_causal=False,
    scale=None,
    attn_mask=None,
):
    """Attention over sequences packed back to back: q [Tq, H, D], k and v [Tk, Hk, D]
    give [Tq, H, D]. cu_seq_q and cu_seq_k (default: the same) are the offsets [0, ..,
    total] of the sequences; a query sees the keys of its own. attn_mask [Tk]: bool, the
    keys to keep, or float, added to their scores. max_q and max_k are not needed."""
    at_q = _offsets(cu_seq_q)
    at_k = at_q if cu_seq_k is None else _offsets(cu_seq_k)
    scale = q.size(-1) ** -0.5 if scale is None else float(scale)
    mask = None if attn_mask is None else attn_mask.to(q.device)
    return _Packed.apply(q, k, v, mask, at_q, at_k, bool(is_causal), scale)
