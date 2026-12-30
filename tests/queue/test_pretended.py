"""Calls that a real card alone would plan, over one that computes nothing."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

GRADIENT_OF_ROWS_APART = """
    base = torch.zeros(1, 1024, 48, device="tt", dtype=torch.bfloat16)
    x = torch.zeros(1, 64, 32, device="tt", dtype=torch.bfloat16)
    w = torch.zeros(48, 32, device="tt", dtype=torch.bfloat16)
    every = [True, True, True]
    torch.ops.aten.linear_backward(x, base[:, ::16], w, every)
"""
TRAINING = """
    from torch import nn
    layer = nn.TransformerEncoderLayer(1024, 16, 4096, batch_first=True).to("tt")
    optimizer = torch.optim.AdamW(layer.parameters())
    with torch.autocast("tt", dtype=torch.bfloat16):
        y = layer(torch.zeros(8, 1024, 1024, device="tt"))
    y[:, ::16].sum().backward()
    optimizer.step()
"""
GIVEN_UP = """
    from pretended import LATE, SAID
    from torch import nn
    layer, other = (nn.Linear(64, 64, device="tt") for _ in range(2))
    optimizer = torch.optim.{}(layer.parameters(), lr=0.1)
    x = torch.zeros(32, 64, device="tt")
    for step in range(4):
        layer(x).sum().backward()
        if step == 2:  # the next call writes a gradient in place
            LATE.add(calls[-1] + 1)
            layer.weight.grad.mul_(2)
        try:
            optimizer.step()
            optimizer.zero_grad()
        except RuntimeError as error:
            assert step == 2 and "given up" in str(error), error
            break
        assert step < 3, "the step after it went on"
        if step == 2:
            break
    x + 1  # any call: no read, no wait
    assert len(SAID) == 1 and "mul" in SAID[0] and "in 20 s and was given up" in SAID[0]
    x + 1
    for use in (lambda: layer(x), lambda: layer.weight + 1, layer.weight.cpu):
        try:
            use()
        except RuntimeError as error:
            assert "given up" in str(error), error
        else:
            raise AssertionError("a weight made of it was used")
    other(x), layer.bias + 1  # not made of it
    try:
        torch.tt.synchronize()
    except RuntimeError as error:
        assert "given up" in str(error)
    else:
        raise AssertionError("synchronize() was quiet")
"""
ONE_ROW = """
    import torch.nn.functional as F
    def of(*shape):
        return torch.zeros(*shape, device="tt", dtype=torch.bfloat16) + 0
    x, w, q, keys = of(1, 1, 1024), of(512, 1024), of(1, 8, 1, 128), of(1, 8, 512, 128)
    for call in (
        lambda: F.linear(x, w),
        lambda: F.scaled_dot_product_attention(q, keys, keys),
        lambda: F.softmax(x, -1),
        lambda: F.layer_norm(x, (1024,)),
        lambda: x * x,
    ):
        torch.tt.synchronize()
        before = len(calls)
        call()
        torch.tt.synchronize()
        assert len(calls) == before + 1, len(calls) - before
"""

# ---- the models of the README and of examples/, at their sizes, without weights

MODELS = """
    from torch import nn
    def made(make, dtype=torch.bfloat16):
        with torch.device("meta"):
            model = make()
        return model.to(dtype).to_empty(device="tt")
    def of(*shape, dtype=torch.bfloat16):
        return torch.zeros(*shape, device="tt", dtype=dtype)
    class Adapted(nn.Module):  # a frozen linear layer with a LoRA of rank 16
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.down = nn.Linear(base.in_features, 16, bias=False, device="tt")
            self.up = nn.Linear(16, base.out_features, bias=False, device="tt")
        def forward(self, x):
            return self.base(x) + self.up(self.down(x))
"""
SDXL = """
    from diffusers import UNet2DConditionModel
    model = made(lambda: UNet2DConditionModel(
        sample_size=128,
        down_block_types=("DownBlock2D", *["CrossAttnDownBlock2D"] * 2),
        up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
        block_out_channels=(320, 640, 1280),
        transformer_layers_per_block=(1, 2, 10),
        attention_head_dim=(5, 10, 20),
        cross_attention_dim=2048,
        use_linear_projection=True,
        addition_embed_type="text_time",
        addition_time_embed_dim=256,
        projection_class_embeddings_input_dim=2816,
    ))
    more = {"text_embeds": of(2, 1280), "time_ids": of(2, 6)}
    given = of(2, 4, 128, 128), of(2), of(2, 77, 2048)
    with torch.no_grad():
        model(*given, added_cond_kwargs=more)
    model.enable_gradient_checkpointing()
    model(*given, added_cond_kwargs=more).sample.float().square().mean().backward()
"""
FLUX = """
    from diffusers import FluxTransformer2DModel
    model = made(lambda: FluxTransformer2DModel(guidance_embeds=True))
    def given(side):
        ids = of(side * side, 3), of(512, 3)
        names = "img_ids", "txt_ids", "hidden_states", "encoder_hidden_states"
        sizes = of(1, side * side, 64), of(1, 512, 4096)
        more = {"pooled_projections": of(1, 768), "timestep": of(1), "guidance": of(1)}
        return dict(zip(names, (*ids, *sizes))) | more
    with torch.no_grad():
        model(**given(64))
    model.requires_grad_(False)
    for block in [*model.transformer_blocks, *model.single_transformer_blocks]:
        for name in ("to_q", "to_k", "to_v"):
            setattr(block.attn, name, Adapted(getattr(block.attn, name)))
    model.enable_gradient_checkpointing()
    with torch.autocast("tt", dtype=torch.bfloat16):
        model(**given(32)).sample.float().square().mean().backward()
"""
QWEN = """
    from transformers import Qwen3Config, Qwen3ForCausalLM
    model = made(lambda: Qwen3ForCausalLM(Qwen3Config(
        vocab_size=151936, hidden_size=1024, intermediate_size=3072, head_dim=128,
        num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
    )), torch.float32)
    tokens = of(2, 1024, dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters())
    with torch.autocast("tt", dtype=torch.bfloat16):
        with torch.no_grad():
            kept = model(tokens[:, :7], use_cache=True).past_key_values
            for _ in range(3):
                kept = model(tokens[:, :1], past_key_values=kept).past_key_values
        loss = model(tokens, labels=tokens).loss
    loss.backward()
    optimizer.step()
"""
VIT_HUGE = """
    from transformers import ViTConfig, ViTForImageClassification
    model = made(lambda: ViTForImageClassification(ViTConfig(
        hidden_size=1280, num_hidden_layers=32, num_attention_heads=16,
        intermediate_size=5120, patch_size=14,
    )), torch.float32)
    optimizer = torch.optim.AdamW(model.parameters())
    images = of(16, 3, 224, 224, dtype=torch.float32)
    with torch.autocast("tt", dtype=torch.bfloat16):
        with torch.no_grad():
            model(images)
        model(images, labels=of(16, dtype=torch.long)).loss.backward()
    optimizer.step()
"""
NEEDS = {SDXL: "diffusers", FLUX: "diffusers", QWEN: "transformers"}
NEEDS[VIT_HUGE] = "transformers"


def planned(script):
    """In a process of its own: what goes wrong here may end it."""
    lines = ["import torch", "from pretended import open_pretended"]
    lines += ["calls = open_pretended()", textwrap.dedent(script)]
    lines += ["torch.tt.synchronize()", "assert calls, 'none was given'"]
    lines += ["import komorebi_nn", "assert not komorebi_nn.fallback_counts()"]
    ran = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", "\n".join(lines)],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert ran.returncode == 0, f"{ran.returncode}: {ran.stderr[-2000:]}"


@pytest.mark.parametrize("script", [GRADIENT_OF_ROWS_APART, TRAINING, ONE_ROW])
def test_a_script_is_planned(script):
    planned(script)


def test_a_close_lets_go_of_the_session():
    """What the queue asks holds the session: kept to the process's end, by a tensor
    that stays, it would be reported as leaked."""
    planned("""
        import gc, weakref
        import pretended
        from komorebi_nn import _C
        kept = torch.zeros(32, 32, device="tt") + 1
        torch.tt.synchronize()
        held = weakref.ref(pretended.ASKED.pop())
        assert held() is not None
        _C.close()
        gc.collect()
        assert held() is None
        open_pretended()
        torch.zeros(32, 32, device="tt") + 1
    """)


@pytest.mark.parametrize("optimizer", ["SGD", "AdamW"])
def test_a_step_given_up_fails_its_weights(optimizer):
    """A gradient given up: its weights fail, written in place as they are; no more."""
    planned(GIVEN_UP.format(optimizer))


@pytest.mark.parametrize("name", ["SDXL", "FLUX", "QWEN", "VIT_HUGE"])
def test_a_model_is_planned(name):
    script = globals()[name]
    pytest.importorskip(NEEDS[script])
    planned(textwrap.dedent(MODELS) + textwrap.dedent(script))
