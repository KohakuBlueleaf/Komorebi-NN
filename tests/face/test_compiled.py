"""torch.compile against eager for sizes that change from call to call, which torch then
has as symbols; what the lists of calls do is in compiled_on_cards.py."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

SIZES = ((2, 16), (3, 16), (5, 24), (2, 16), (1, 8))  # of a batch and of its rows


def new(x, *shape):
    return torch.ones(shape, device=x.device)


def picks(x):
    return x[:, torch.tensor([0, 2], device=x.device)] + x[:, :2].cumsum(1)


def classes(x):
    return (x[..., 0] > 0).long()


CALLS = {
    "dropout in eval": lambda x: F.dropout(x * 2, 0.1, False),
    "dropout of nothing": lambda x: F.dropout(x * 2, 0.0, True),
    "dropout": lambda x: F.dropout(x * 2, 0.5, True) * 0 + x,
    "attention": lambda x: F.scaled_dot_product_attention(
        x[:, None], x[:, None], x[:, None], is_causal=True
    ),
    "attention with dropout": lambda x: (
        F.scaled_dot_product_attention(x, x, x, dropout_p=0.5) * 0 + x
    ),
    "nearest": lambda x: F.interpolate(x[:, None], scale_factor=2),
    "bilinear": lambda x: F.interpolate(x[:, None], size=(32, 32), mode="bilinear"),
    "layer and group norm": lambda x: F.layer_norm(x, (64,)) + F.group_norm(x.mT, 8).mT,
    "batch norm": lambda x: F.batch_norm(x.mT, new(x, 64) * 0, new(x, 64)).mT,
    "instance norm": lambda x: F.instance_norm(x.mT).mT,
    "softmax": lambda x: x.softmax(-1).log_softmax(1),
    "cross entropy": lambda x: F.cross_entropy(
        x.flatten(0, 1), x.flatten(0, 1).argmax(-1)
    ),
    "linear": lambda x: F.linear(x, new(x, 64, 64), new(x, 64)) + x,
    "convolution": lambda x: F.conv1d(x.mT, new(x, 64, 64, 3), padding=1).mT + x,
    "pooling": lambda x: F.max_pool1d(x, 2) + F.avg_pool1d(x, 2),
    "adaptive pooling": lambda x: F.adaptive_avg_pool2d(x[:, None], 1),
    "rms norm": lambda x: F.rms_norm(x, (64,)),
    "a product added": lambda x: torch.baddbmm(x, x @ x.mT, x),
    "embedding": lambda x: F.embedding(classes(x), new(x, 2, 8)) * x[..., :8],
    "rows picked": picks,
    "sorted": lambda x: x.sort(-1)[0] + x.topk(64)[0],
    "a gate": lambda x: F.gelu(x[..., :32]) * x[..., 32:],
    "a norm and its end": lambda x: F.silu(F.group_norm(x.mT, 8)),
    "a mean of rows": lambda x: x.reshape(-1, x.shape[-1]).mean(0),
    "one_hot": lambda x: F.one_hot(classes(x), 2) * x[..., :2],
}


class Layers(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.line = nn.LayerNorm(64), nn.Linear(64, 64)
        self.dropout = nn.Dropout(0.1)
        self.block = nn.TransformerEncoderLayer(64, 2, 128, 0.1, batch_first=True)

    def forward(self, x):
        return self.dropout(self.line(self.norm(x))) + x + self.block(x)


def alike(call, trains):
    torch._dynamo.reset()
    compiled = torch.compile(call)
    for batch, rows in SIZES:
        x = torch.randn(batch, rows, 64, device="tt", requires_grad=trains)
        for a, b in zip(
            *(
                (y, *(torch.autograd.grad(y.square().sum(), x) if trains else ()))
                for y in (call(x), compiled(x))
            ),
            strict=True,
        ):
            assert a.shape == b.shape
            assert torch.allclose(a, b, atol=1e-2 if trains else 2e-3, rtol=1e-2)


@pytest.mark.parametrize("trains", [False, True], ids=["", "gradient"])
@pytest.mark.parametrize("name", CALLS)
def test_other_sizes(name, trains):
    alike(CALLS[name], trains)


@pytest.mark.parametrize("trains", [False, True], ids=["", "gradient"])
def test_a_model_in_eval_with_other_sizes(trains):
    alike(Layers().to("tt").eval(), trains)
