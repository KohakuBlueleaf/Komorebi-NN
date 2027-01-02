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
# A convolution's weight lies by its taps from its first step on, until a view cannot be
# taken of it so: the step then has one call more, the view's, and each later one none.
WEIGHT_BY_TAPS = """
    conv = torch.nn.Conv2d(64, 64, 3, device="tt", dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(conv.parameters())
    x = torch.zeros(2, 64, 16, 16, device="tt", dtype=torch.bfloat16)
    def given(call):
        torch.tt.synchronize()
        before = len(calls)
        call()
        torch.tt.synchronize()
        return len(calls) - before
    def step():
        optimizer.zero_grad()
        conv(x).float().sum().backward()
        optimizer.step()
    def rows():
        with torch.no_grad():
            conv.weight.view(64, -1) + 0
    assert given(rows) == 1  # it lies in rows
    step()
    laid = given(rows)
    assert laid > 1, laid
    step()
    assert given(rows) == 1  # and does for good
"""
# The weight of a convolution over patches lies by those from its first forward on, and
# its optimizer's state with it: each later step has as many calls as the one before.
WEIGHT_BY_PATCHES = """
    conv = torch.nn.Conv2d(3, 64, 16, 16, device="tt", dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(conv.parameters())
    x = torch.zeros(2, 3, 64, 64, device="tt", dtype=torch.bfloat16)
    def step():
        torch.tt.synchronize()
        before = len(calls)
        optimizer.zero_grad()
        conv(x).float().sum().backward()
        optimizer.step()
        torch.tt.synchronize()
        return len(calls) - before
    steps = [step() for _ in range(4)]
    assert steps[0] > steps[1] == steps[2] == steps[3], steps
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


def planned(script, opened=""):
    """In a process of its own: what goes wrong here may end it."""
    lines = ["import torch", "from pretended import open_pretended"]
    lines += [f"calls = open_pretended({opened})", textwrap.dedent(script)]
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


def test_more_random_numbers_than_a_draw_has():
    """A draw has 2^33: a tensor of more, with room on a card, is drawn in parts."""
    planned("""
        torch.randn(3, 1 << 32, device="tt", dtype=torch.bfloat16)
        torch.empty(1 << 34, device="tt", dtype=torch.bool).bernoulli_(0.5)
        """)


def test_more_elements_than_a_card_counts():
    """Past 2^31 elements to one result a reduction goes dim by dim. What cannot be
    counted says so: none of these may end the process or plan for ever."""
    planned("""
        x = torch.ones(1 << 16, 1 << 16, device="tt", dtype=torch.bfloat16)
        for made in (x.sum(), x.mean(), x.amax(), x.norm(), (x > 0).any()):
            assert made.shape == ()
        assert x[None].sum((1, 2), keepdim=True).shape == (1, 1, 1)
        half = x[: 1 << 15].clone()
        few = torch.ones(8, device="tt")
        for refused in (
            x.argmax,
            x.view(-1).sum,
            lambda: half.sort(1),
            lambda: few.repeat(1 << 28),
        ):
            try:
                refused()
            except RuntimeError as e:
                assert "2^31" in str(e), e
            else:
                raise AssertionError("it was made")
        """)


# A load of a program gives up where a buffer still holds a token of a map before it, so
# a command that takes them goes before each. Loads come of a class of the user's own
# alone, also in a compiled graph; a formula and a map with rare functions have none.
LOADS = """
    import komorebi_nn
    from komorebi_nn import _C
    from pretended import GIVEN
    LOAD, SETTLE, CLEAR, OWN = 240, 101, 102, 103  # handlers; program 5 is the user's
    def own(x, program=5, clear=0):
        words = ((program, 64, OWN, 4), (0, 128, clear, SETTLE), [-1, -2])
        return _C.own(_C.OwnCall("own", [list(x.shape)], x.dtype, [words]), [x])[0]
    def given(call):  # a map behind it: the device's program is back at the end
        torch.tt.synchronize()
        GIVEN.clear()
        call() + 1
        torch.tt.synchronize()
        return list(GIVEN)
    def loads_in(call):
        turn = given(call)
        at = [i for i, (handler, _) in enumerate(turn) if handler == LOAD]
        for one, back in zip(at[::2], at[1::2], strict=True):
            assert turn[one - 1 : back + 1] == [*TURN, (LOAD, 0)], turn
        return len(at)
    TURN = [(SETTLE, 0), (LOAD, 5), (OWN, 5)]
    x = torch.zeros(64, 64, device="tt", dtype=torch.bfloat16) + 0
    assert loads_in(lambda: own(-x) + 1) == 2
    twice = given(lambda: own(own(x)))
    assert twice[:5] == [*TURN, (OWN, 5), (LOAD, 0)], twice  # loaded once
    two = given(lambda: own(own(x, clear=CLEAR), 6))
    back = [(LOAD, 6), (OWN, 6), (LOAD, 0), (CLEAR, 0)]
    assert two[:7] == [*TURN, *back], two  # one's words are cleared behind the other
    graph = torch.compile(lambda x: own((x * 2).tanh() + x) * x + 1, backend="tt")
    for _ in range(3):  # traced, recorded, given again
        assert loads_in(lambda: graph(x)) == 2
    maps = torch.compile(lambda x: (x * 2).tanh().erfinv() * x + 1, backend="tt")
    for _ in range(3):
        assert loads_in(lambda: maps(x)) == 0
    assert loads_in(lambda: x.erfinv().lgamma()) == 0
"""


# What a step gives lies as the step before it did, and its numbers are others.
STEADY = """
    from torch import nn
    import komorebi_nn
    from komorebi_nn import _C
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.image = nn.Sequential(*[
                nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32))
                for _ in range(8)
            ])
            self.last = nn.Linear(32, 5)
        def forward(self, x):
            return self.last(self.image(x).mean((2, 3)))
    net = Net().to("tt")
    optimizer = torch.optim.{}
    rates = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.9)
    def step():
        with torch.autocast("tt", dtype=torch.bfloat16):
            loss = net(torch.zeros(4, 32, 16, 16, device="tt") + 1).sum()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        rates.step()
    for _ in range(8):  # the first step of an optimizer is another one
        step()
    planned = ("map", "reduce", "write", "move", "kept_plans", "calls")
    before = [komorebi_nn.counters().get(name, 0) for name in planned]
    step()
    after = [komorebi_nn.counters().get(name, 0) for name in planned]
    assert before == after, (before, after)
"""


@pytest.mark.parametrize(
    "optimizer",
    ["AdamW(net.parameters(), 0.1)", "SGD(net.parameters(), 0.1, momentum=0.1)"],
)
def test_a_step_like_the_last_is_not_planned(optimizer):
    planned(STEADY.format(optimizer))


# The step's numbers go as two pairs of fp32: here (0.5, 0) twice, by a second beta that
# leaves nothing of its correction, and then two others.
ALIKE = """
    import pretended
    from komorebi_nn import _C
    one = torch.tensor(1.0)
    p, g, m, v = (torch.zeros(32, 32, device="tt") + 1 for _ in range(4))
    def blocks(mode):
        _C.keep_calls(mode)
        pretended.BLOCKS = []
        for rate in (0.5, 0.5, 0.5, 0.25, 0.125):
            torch._fused_adamw_(
                [p], [g], [m], [v], [], [one], lr=rate, beta1=0.0, beta2=-1e100,
                weight_decay=1.0, eps=1e-8, amsgrad=False, maximize=False,
            )
        torch.tt.synchronize()
        return pretended.BLOCKS
    blocks("off")  # the programs are loaded
    right, seen = blocks("off"), blocks("on")
    assert len(right) == 5 and len({tuple(b) for b in right}) == 3, right
    assert seen == right, [(a, b) for a, b in zip(right, seen) if a != b][0]
"""


def test_numbers_that_are_equal_once_are_not_taken_for_one():
    planned(ALIKE)


def test_every_load_comes_after_what_is_owed():
    planned(LOADS)


# A norm whose gradient nobody asks for is one call, kept, also of a module whose
# weights learn; under a mode it is not given from there but made for the mode to see.
NORMS_ALONE = """
    from torch.nn import functional as F
    from torch.utils._python_dispatch import TorchDispatchMode
    from komorebi_nn import _C
    class Seen(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            ops.append(op.overloadpacket.__name__)
            return op(*args, **(kwargs or {}))
    def given():
        return dict(_C.kept_calls())["given"]
    x = torch.zeros(64, 64, device="tt", dtype=torch.bfloat16)
    w = torch.zeros(64, device="tt", dtype=torch.bfloat16)
    layer = torch.nn.LayerNorm(64, device="tt", dtype=torch.bfloat16)
    still = torch.nn.LayerNorm(64, device="tt", dtype=torch.bfloat16)
    still.requires_grad_(False)
    norms = (
        ("native_layer_norm", False, lambda: F.layer_norm(x, (64,), w, w)),
        ("_fused_rms_norm", False, lambda: F.rms_norm(x, (64,), w)),
        ("native_layer_norm", True, lambda: layer(x)),
        ("native_layer_norm", False, lambda: still(x)),
    )
    for name, learns, norm in norms:
        with torch.set_grad_enabled(not learns):
            for _ in range(3):
                norm()
            before = given()
            for _ in range(5):
                assert not norm().requires_grad
            assert given() == before + 5, (name, learns, given() - before)
            ops = []
            with Seen():
                norm()
            assert name in ops, ops
        assert norm().requires_grad == learns
"""


INTERRUPTED = """
    import signal, threading, time
    import torch.nn.functional as F

    image = torch.zeros(1, 128, 2048, 2048, device="tt", dtype=torch.bfloat16) + 1
    small = torch.zeros(64, 64, device="tt", dtype=torch.bfloat16) + 1
    small @ small
    torch.tt.synchronize()
    asked, going = [], True

    def interrupt(*_):
        asked.append(time.perf_counter())
        raise KeyboardInterrupt

    def products():  # of other threads, which wait for the same plans
        size = 64
        while going:
            size = size % 2048 + 32
            wide = torch.zeros(64, size, device="tt", dtype=torch.bfloat16)
            small @ wide
            time.sleep(0.001)

    other = threading.Thread(target=products)
    other.start()
    signal.signal(signal.SIGALRM, interrupt)
    for turn in range(3):
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        try:
            F.pixel_shuffle(image, 2)  # a table of 16 million places
        except KeyboardInterrupt:
            took = time.perf_counter() - asked[-1]
            assert took < 0.1, f"the interrupt was heard after {took:.2f} s"
        else:
            raise AssertionError("planned within 0.2 s: nothing to interrupt")
    going = False
    other.join(20)
    assert not other.is_alive(), "the other thread waits for ever"
    # what was broken off is planned anew, and right
    torch.tt.synchronize()
    calls.clear()
    F.max_pool2d(image[:, :64, :224, :224], 3, 2, 1)
    torch.tt.synchronize()
    given = len(calls)
    assert given > 0
    F.pixel_shuffle(image[..., :64, :64], 2)
    torch.tt.synchronize()
    assert len(calls) > given
"""


def test_an_interrupt_ends_a_long_plan():
    planned(INTERRUPTED)


def test_a_norm_alone_is_one_kept_call():
    planned(NORMS_ALONE)


# Heads as a projection leaves them, side by side, whose rows do not fill their last
# tile: a norm reads them there, and the attention what a map made of it, with no copy.
# With a gradient the norm's statistic is laid as torch sees it: two moves, of rows and
# the rest.
HEADS = """
    import torch.nn.functional as F
    from pretended import GIVEN
    WALK, MAP, ATTENTION, NORM = 1, 3, 6, 7  # handlers
    def of(*shape):
        return torch.zeros(*shape, device="tt", dtype=torch.bfloat16) + 0
    def given(call):
        torch.tt.synchronize()
        GIVEN.clear()
        made = call()
        torch.tt.synchronize()
        return made, [handler for handler, _ in GIVEN]
    qkv, weight = of(2, 300, 3 * 512), of(64)
    q, k, v = qkv.view(2, 300, 3, 8, 64).permute(2, 0, 3, 1, 4).unbind(0)
    own = of(2, 300, 512).view(2, 300, 8, 64)
    norm = lambda x: F.rms_norm(x, (64,), weight, 1e-6)
    for x in (q, own):
        y, kinds = given(lambda: norm(x))
        assert kinds == [NORM], kinds
        assert y.stride(-2) in (64, 512), y.stride()  # as the heads lay
    y, kinds = given(lambda: norm(q) * of(1, 1, 300, 64))
    assert kinds.count(WALK) == 0, kinds
    _, kinds = given(lambda: F.scaled_dot_product_attention(y, norm(k), v))
    assert kinds == [NORM, ATTENTION], kinds
    weight.requires_grad_()
    _, kinds = given(lambda: norm(q))
    assert kinds[0] == NORM and len(kinds) == 3, kinds
"""


# Halves of a row turned: one map where they are whole tiles, heads side by side and
# apart, its batches whole rows; in parts of tiles they are exchanged first.
HALVES = """
    import komorebi as km
    import pretended
    from pretended import BLOCKS, GIVEN
    from komorebi_nn import kernel, turn_halves
    MAP = 3  # the handler
    @kernel
    @km.tile_function
    def turned(x, c, s):
        return x * c + turn_halves(x) * s
    def of(*shape):
        return torch.zeros(*shape, device="tt", dtype=torch.bfloat16) + 0
    def given(call):
        torch.tt.synchronize()
        GIVEN.clear()
        pretended.BLOCKS = []
        call()
        torch.tt.synchronize()
        heads = [(b[1] & 0xFF00) >> 8 for b in pretended.BLOCKS]
        rows = [b[1] >> 24 for b in pretended.BLOCKS]
        return [handler for handler, _ in GIVEN], heads, rows
    for width in (64, 128, 256):
        x = of(2, 300, 8 * width).view(2, 300, 8, width)
        c, s = of(300, 1, width), of(300, 1, width)
        for q in (x, x.transpose(1, 2).contiguous()):
            c, s = (t.view(300, 1, width) for t in (c, s))
            if q.shape[1] == 8:
                c, s = c.transpose(0, 1), s.transpose(0, 1)
            kinds, batch, rows = given(lambda: turned(q, c, s))
            assert kinds == [MAP] and rows == [width // 32], (width, kinds, rows)
            assert batch[0] % rows[0] == 0, batch
    # so many operands that a batch has no room for the row: maps apart, not copies
    x, c, *more = (of(300, 512) for _ in range(7))
    call = torch.compile(
        lambda x, c, a, b, d, e, f: a + b + d + e + f + turned(x, c, c)
    )
    call(x, c, *more)
    kinds, *_ = given(lambda: call(x, c, *more))
    assert set(kinds) == {MAP} and len(kinds) > 1, kinds
    kinds, *_ = given(lambda: turned(of(2, 300, 8, 96), of(300, 1, 96), of(300, 1, 96)))
    assert kinds.count(MAP) >= 1 and len(kinds) > 1, kinds
"""


# What a compiled graph makes of plain torch: a rotary embedding of heads side by side
# is one map, a norm with a weight and a shift one command, a gate no more than
# products.
ENDS = """
    import torch.nn.functional as F
    from pretended import GIVEN
    MAP, PRODUCT, NORM = 3, 5, 7  # handlers
    def of(*shape):
        return torch.zeros(*shape, device="tt", dtype=torch.bfloat16) + 0
    def given(call, *tensors):
        ours = torch.compile(call)
        for _ in range(2):
            ours(*tensors)
        torch.tt.synchronize()
        GIVEN.clear()
        ours(*tensors)
        torch.tt.synchronize()
        return [handler for handler, _ in GIVEN][::cards]
    cards = 1
    cards = len(given(torch.neg, of(2, 64)))  # each is given its own
    def rotated(x, c, s):
        a, b = x.chunk(2, -1)
        return x * c + torch.cat((-b, a), -1) * s
    for images in (1, 2):  # the stride of one image says nothing
        q, c = of(images, 300, 512).view(images, 300, 8, 64), of(1, 300, 1, 64)
        kinds = given(lambda q, c, s: rotated(q, c, s).transpose(1, 2), q, c, c)
        assert kinds == [MAP], (images, kinds)
        kinds = given(rotated, q.transpose(1, 2), c.transpose(1, 2), c.transpose(1, 2))
        assert kinds == [MAP], (images, kinds)
    w, half = of(64), of(512)
    for rows in (256, 300):
        x, shift = of(2, rows, 512), of(1, 512)
        q = x.view(2, rows, 8, 64).transpose(1, 2)
        kinds = given(rotated, q, of(1, 1, rows, 64), of(1, 1, rows, 64))
        assert kinds == [MAP], (rows, kinds)
        kinds = given(lambda q: F.rms_norm(q, (64,), w, 1e-6), q)
        assert kinds == [NORM], (rows, kinds)
        kinds = given(lambda x, b: F.rms_norm(x, (512,), half, 1e-6) + b, x, shift)
        assert kinds == [NORM], (rows, kinds)
    for first in (0, 1):
        def gate(x, w):
            parts = F.linear(x, w).chunk(2, -1)
            return parts[first] * F.gelu(parts[1 - first])
        for size, more in ((1024, 4096), (32, 64)):
            kinds = given(gate, of(2, size, size), of(2 * more, size))
            assert len(kinds) == len(set(kinds)) and set(kinds) <= {PRODUCT, MAP}, kinds
    def residual(x, y, w, g):
        return x + F.linear(y, w) * g
    for rows, size, wide in ((1, 64, 64), (4096, 512, 1024)):
        x, y, w = of(2, rows, wide), of(2, rows, size), of(wide, size)
        for gate in (of(wide), of(2, 1, wide)):
            kinds = given(residual, x, y, w, gate)
            # by a map where it is sooner, or two cards part the gate's rows
            alone = rows > 1 and (cards == 1 or gate.dim() == 1)
            assert kinds.count(PRODUCT) == 1 and (MAP in kinds) != alone, (rows, kinds)
"""


# Matrices of few rows lie dense: by one weight they are one matrix, here of 128 tile
# rows, and not 512 of a tile each.
SHORT = """
    import pretended
    import torch.nn.functional as F
    PRODUCT = 5
    def block(call, *tensors):
        for _ in range(2):
            torch.tt.synchronize()
            pretended.GIVEN.clear()
            pretended.BLOCKS = []
            call(*tensors)
            torch.tt.synchronize()
        kinds = [handler for handler, _ in pretended.GIVEN]
        assert kinds.count(PRODUCT) == 1, kinds
        return pretended.BLOCKS[kinds.index(PRODUCT)]
    of = lambda *shape: torch.zeros(*shape, device="tt", dtype=torch.bfloat16) + 0
    w, b = of(96, 64), of(96)
    for lead in ((512, 8), (64, 8, 8), (8, 64, 8)):
        x = of(*lead, 64)
        plain, short = block(F.linear, of(4096, 64), w, b), block(F.linear, x, w, b)
        turned = block(F.linear, x.transpose(0, 1).contiguous().transpose(0, 1), w, b)
        for other in (short, turned):  # all but where its operands lie
            assert len(other) == len(plain), lead
            assert sum(p != q for p, q in zip(plain, other)) <= 4, lead
"""


# The pixels of a video's frames follow one another in whole tiles: seen as one image
# they are read where they lie.
FRAMES = """
    import torch.nn.functional as F
    from pretended import GIVEN
    of = lambda *shape: torch.zeros(*shape, device="tt", dtype=torch.bfloat16)
    w, along = of(64, 64, 1, 1), of(64, 64, 3, 1, 1)
    images = F.conv2d(of(16, 64, 16, 16), w)
    for call in (
        lambda video: F.conv3d(video, along, padding=(1, 0, 0)),
        torch.compile(lambda video: video + F.conv3d(video, along, padding=(1, 0, 0))),
    ):
        for _ in range(3):
            torch.tt.synchronize()
            GIVEN.clear()
            call(images.view(2, 8, 64, 16, 16).transpose(1, 2))
            torch.tt.synchronize()
        assert [handler for handler, _ in GIVEN] == [5], GIVEN
"""


SCRIPTS = [
    SHORT,
    FRAMES,
    HALVES,
    ENDS,
    HEADS,
    GRADIENT_OF_ROWS_APART,
    TRAINING,
    ONE_ROW,
    WEIGHT_BY_TAPS,
    WEIGHT_BY_PATCHES,
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_script_is_planned(script):
    planned(script)


def test_what_a_graph_ends_is_planned_on_two_cards():
    planned(ENDS, "cards=2")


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


# The core that ends a command is late in the next: a product goes where the one before,
# planned or given from a kept list, has no core, or it would be late again each time.
PLACES = """
    from pretended import STANDS
    from komorebi_nn import _C
    x = torch.zeros(128, 128, device="tt", dtype=torch.bfloat16)
    few = x[:32, :32]
    def stood(call):
        torch.tt.synchronize()
        STANDS.clear()
        for _ in range(6):
            call()
        torch.tt.synchronize()
        return [(cores, place & 255, place >> 8) for _, cores, place in STANDS]
    for mode in ("on", "off"):
        _C.keep_calls(mode)
        ends = stood(lambda: x @ x)
        assert len(ends) == 6, ends
        assert all(a[1:] != b[1:] for a, b in zip(ends, ends[1:])), ends
        for other in (lambda: few + 1, lambda: x + 1):
            both = stood(lambda: (other(), x @ x))
            for (cores, *_), (_, left, above) in zip(both[::2], both[1::2]):
                assert above * 12 >= cores or left >= cores, both
"""


def test_a_product_stands_clear_of_the_command_before_it():
    planned(PLACES)


# Small commands take turns over the grid, clear of the last one: at core 0 they would
# wait there for one another. What must not move stays: one that waits for the last, one
# on an idle card, one of more than half the cores, a kernel that does not say it may.
SMALL = """
    import komorebi_nn
    komorebi_nn.hold_calls(False)  # each map is a command of its own
    from pretended import HOLD, STANDS
    from komorebi_nn import _C
    def of(pages):
        return torch.zeros(32, 32 * pages, device="tt", dtype=torch.bfloat16)
    one, some, half, more, all = of(1), of(7), of(60), of(61), of(400)
    def stood(call, times=9):
        torch.tt.synchronize()
        STANDS.clear()
        HOLD.append(1)
        kept = [call() for _ in range(times)]  # else a call waits for the last's memory
        HOLD.clear()
        call()  # its number says that all are done
        torch.tt.synchronize()
        return [(first, first + cores) for first, cores, _ in STANDS[:-1]]
    for mode in ("on", "off"):
        _C.keep_calls(mode)
        for x in (one, some, half):
            on = stood(lambda: x + 1)
            assert len(on) == 9 and on[0][0] == 0, on
            for (a, b), (c, d) in zip(on, on[1:]):
                assert (d <= a or b <= c) and d <= 120, on
        assert len(set(stood(lambda: some + 1, 17))) == 17
        turns = stood(lambda: (all + 1, one + 1))
        assert len(set(turns[1::2])) == 9 and set(turns[::2]) == {(0, 120)}, turns
        def chain():
            global last
            last = last + 1
            return last
        last = one
        assert stood(chain) == [(0, 1)] * 9
        assert stood(lambda: more + 1) == [(0, 61)] * 9
        rows = torch.zeros(64, 320, device="tt", dtype=torch.bfloat16)
        on = stood(lambda: torch.softmax(rows, -1))
        assert {first for first, _ in on} == {0}, on
"""


def test_small_commands_take_turns_over_the_grid():
    planned(SMALL)


# Of several cards each has 118 cores, no whole rows, and the last is for the links. A
# command that goes past them is refused.
LINKS = """
    import itertools
    from pretended import HOLD, STANDS
    pages = (1, 2, 7, 16, 23, 40, 59, 60)
    maps = [torch.zeros(32, 32 * n, device="tt", dtype=torch.bfloat16) for n in pages]
    square = torch.zeros(128, 128, device="tt", dtype=torch.bfloat16)
    turns = [lambda x=x: x + 1 for x in maps] + [lambda: square @ square] * 3
    pairs = [call for pair in itertools.permutations(turns, 2) for call in pair]
    given = turns * 11 + pairs
    for at in range(0, len(given), 60):
        HOLD.append(1)
        kept = [call() for call in given[at : at + 60]]
        HOLD.clear()
        kept += [maps[0] + 1]  # its number says that all are done
        torch.tt.synchronize()
    on = [(first, cores) for first, cores, _ in STANDS if cores]
    past = [(first, cores) for first, cores in on if first % 118 + cores > 117]
    assert not past, past
    assert len(on) > 400 and len({first for first, _ in on}) > 100, len(on)
"""


def test_no_command_stands_on_the_core_of_the_links():
    planned(LINKS, "cards=2")


# What a giving thread asks of the kernel for its CPU's clock: (policy, whether it is
# reset in children, nice, least utilization) of the calling thread. A thread or process
# it starts has asked for nothing.
CLOCK = """
    import ctypes, os, struct, sys, threading
    libc = ctypes.CDLL(None)
    numbers = {{"x86_64": 315, "aarch64": 275}}
    def mine():
        room = ctypes.create_string_buffer(56)
        assert libc.syscall(numbers[os.uname().machine], 0, room, 56, 0) == 0
        _, policy, flags, nice, _, _, _, _, least, _ = struct.unpack(
            "<IIQiIQQQII", room.raw
        )
        return policy, flags & 1, nice, least
    def in_thread(call):
        out = []
        thread = threading.Thread(target=lambda: out.append(call()))
        thread.start()
        thread.join()
        return out[0]
    before = mine()
    x = torch.zeros(32, 32, device="tt", dtype=torch.bfloat16)
    x + 1
    after = mine()
    {}
"""
ASKED = """
    def more():  # one that has asked for more itself keeps that, and its children too
        room = struct.pack("<IIQiIQQQII", 56, 0, 0x38, 0, 0, 0, 0, 0, 1000, 0)
        number = {"x86_64": 314, "aarch64": 274}[os.uname().machine]
        if libc.syscall(number, 0, room, 0) != 0:
            return None  # a kernel that clamps no utilization
        x + 1
        return mine()
    if in_thread(more) is None:
        torch.tt.synchronize()
        sys.exit()
    assert in_thread(more)[1::2] == (0, 1000)
    assert before[3] == 0 and after == (before[0], 1, before[2], 768), (before, after)
    assert in_thread(mine)[3] == 0
    child = os.fork()
    if child == 0:
        os._exit(mine()[3] != 0)
    assert os.waitpid(child, 0)[1] == 0
    nice = min(os.getpriority(os.PRIO_PROCESS, 0) + 7, 19)  # never a lower one
    def other():
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)
        os.sched_setscheduler(0, os.SCHED_BATCH, os.sched_param(0))
        x + 1
        return mine()
    assert in_thread(other) == (os.SCHED_BATCH, 1, nice, 768)
"""
UNASKED = "assert after == before"


@pytest.mark.parametrize(
    ("least", "then"),
    [(768, ASKED), (0, UNASKED), (5000, UNASKED)],
    ids=["asked", "off", "refused"],
)
def test_a_giving_thread_asks_for_its_clock(least, then):
    planned(CLOCK.format(then.strip("\n").strip()), f"host_clock={least}")
