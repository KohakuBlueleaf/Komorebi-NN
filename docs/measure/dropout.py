"""The weights an attention's dropout keeps, over many calls: their rate, and whether
neighbours along the calls, the batch, the heads, the rows and the keys go together,
each in sigma of what independent draws would give. One card:

    python docs/measure/dropout.py"""

import math

import torch
import torch.nn.functional as F

import komorebi_nn

BATCH, HEADS, ROWS, KEYS, CALLS = 2, 4, 256, 256, 16
LAGS = {  # of the draws [calls, batch, heads, rows, keys]
    "call": (0, (1, 2)),
    "batch": (1, (1,)),
    "head": (2, (1,)),
    "row": (3, (1, 16, 32)),
    "key": (4, (1, 2, 16, 17, 32)),
}


def drawn(share):
    """Which weights one call keeps: with q zero all are alike, and with v the identity
    the output shows each."""
    shape = (BATCH, HEADS, ROWS, 64)
    q = torch.zeros(shape, dtype=torch.bfloat16, device="tt")
    k = torch.zeros(BATCH, HEADS, KEYS, 64, dtype=torch.bfloat16, device="tt")
    eye = torch.eye(KEYS, dtype=torch.bfloat16).expand(BATCH, HEADS, KEYS, KEYS)
    v = eye.contiguous().to("tt")
    return F.scaled_dot_product_attention(q, k, v, None, share).cpu() != 0


def main():
    """Prints a line a share of dropout."""
    komorebi_nn._C.set_fast(True)
    for share in (0.01, 0.1, 0.5, 0.999):
        torch.manual_seed(7)
        kept = torch.stack([drawn(share) for _ in range(CALLS)]).float()
        rate = kept.mean().item()
        sigma = math.sqrt(share * (1 - share) / kept.numel())
        x = kept - rate
        spread = (x * x).mean().item()
        lags = []
        for name, (dim, steps) in LAGS.items():
            for step in steps:
                a = x.narrow(dim, 0, x.shape[dim] - step)
                b = x.narrow(dim, step, x.shape[dim] - step)
                together = (a * b).mean().item() / spread * math.sqrt(a.numel())
                lags.append(f"{name}+{step} {together:+.1f}")
        off = (rate - (1 - share)) / sigma
        print(
            f"dropout {share}: kept {rate:.6f} ({off:+.1f} sigma of {kept.numel()} "
            f"weights); neighbours, in sigma: {' '.join(lags)}",
            flush=True,
        )
    komorebi_nn.close()


if __name__ == "__main__":
    main()
