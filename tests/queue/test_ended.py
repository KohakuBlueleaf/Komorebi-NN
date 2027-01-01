"""Which products of a compiled graph end with the formula behind them, on a card that
computes nothing: one command there, else the product's and a map's."""

import pytest
from test_pretended import planned

# given(call): the steps behind each product of a run, and how many commands it has.
GIVEN = """
    import komorebi as km
    import pretended
    import torch.nn.functional as F
    from komorebi_nn import kernel
    HALF, PRODUCT = torch.bfloat16, 126  # a product's words
    def of(*shape, dtype=HALF):
        return torch.zeros(*shape, device="tt", dtype=dtype) + 0
    x, bias = of(2, 1024, 1024), of(2048)
    w, v = of(2048, 1024), of(2048, 1024)
    situ = lambda h, g: (
        4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(h / 25))
    )
    own = kernel(km.tile_function(lambda p: 25 * km.tanh(p * 0.04) * km.sigmoid(p)))
    pair = kernel(km.tile_function(lambda a, b: 0.5 * a * km.silu(b)))
    exact = kernel(km.tile_function(lambda p: km.silu(p) + 0.5 * p))
    halves = lambda y: y.chunk(2, -1)
    def given(call, *more):
        run = torch.compile(call, backend="tt")
        for _ in range(3):
            torch.tt.synchronize()
            pretended.BLOCKS, before = [], len(calls)
            run(x, w, *more)
            torch.tt.synchronize()
        found = [b for b in pretended.BLOCKS if PRODUCT <= len(b) < PRODUCT + 100]
        steps = [b[PRODUCT] & 255 if len(b) > PRODUCT else 0 for b in found]
        return steps, len(calls) - before
"""
ONE = {
    "silu": "F.silu(F.linear(x, w))",
    "gelu": "F.gelu(F.linear(x, w))",
    "relu": "F.relu(F.linear(x, w))",
    "a bias": "F.silu(F.linear(x, w, bias))",
    "a formula of one's own": "own(F.linear(x, w))",
    "in plain torch": "F.silu(F.linear(x, w)) * 2 + 1",
    "a formula of both halves": "pair(*halves(F.linear(x, w)))",
    "both halves in torch": "situ(*halves(F.linear(x, w)))",
    "and a bias": "situ(*halves(F.linear(x, w, bias)))",
    "the halves turned": "situ(*halves(F.linear(x, w))[::-1])",
    "slices": "(y := F.linear(x, w))[..., :1024] * F.gelu(y[..., 1024:])",
    "two layers of one x": "F.silu(F.linear(x, w)) * F.linear(x, v)",
}
TWO = {
    "the product is read again": "(y := F.linear(x, w), F.silu(y))",
    "a half is read again": "((h := halves(F.linear(x, w)))[0] * F.silu(h[1]), h[1])",
    "a function that pack has not": "torch.erf(F.linear(x, w))",
    "a silu that a sum follows": "exact(F.linear(x, w))",
    "rows, not columns": "situ(*F.linear(x, w).chunk(2, 1))",
    "uneven parts": "(y := F.linear(x, w))[..., :1] * F.gelu(y[..., 1:])",
    "a sum with another tensor": "F.linear(x, w) * bias.view(1, -1) * bias",
}


def holds(cases, claim):
    lines = [f"    cases = {cases!r}", "    for name, text in cases.items():"]
    lines += [
        "        call = eval('lambda x, w: ' + text)",
        "        found = given(call)",
    ]
    planned("\n".join([GIVEN, *lines, f"        assert {claim}, (name, found)"]))


def test_a_formula_ends_its_product():
    holds(ONE, "len(found[0]) == 1 == found[1] and found[0][0] > 0")


def test_what_stays_two_commands():
    holds(TWO, "found[0] == [0] and found[1] >= 2")


def test_a_product_that_cannot_end_does_not_wait():
    planned(
        GIVEN
        + """
    v = [of(2048, 1024) for _ in range(3)]
    tensor = of(2, 1024, 2048)
    for of_sum in (torch.erf, lambda y: y * tensor):
        given(lambda x, w: [of_sum(F.linear(x, u)) for u in v])
        products = [len(block) == PRODUCT for block in pretended.BLOCKS]
        assert products == [True] * 3 + [False] * 3, products
"""
    )


def test_each_of_two_inputs_ends_apart():
    text = "F.silu(F.linear(x, w)) * F.gelu(F.linear(x + 1, v))"
    holds({"two inputs": text}, "sorted(found[0]) == [1, 1] and found[1] == 4")


def test_eager_and_joined_apart_stay_two():
    planned(
        GIVEN
        + """
    torch.tt.synchronize()
    before = len(calls)
    F.silu(F.linear(x, w))
    torch.tt.synchronize()
    assert len(calls) == before + 2
"""
    )


# A layer's result is held until the next product reads it, whose planning locks what
# the held one's needs too. It must be given before.
@pytest.mark.parametrize("last", ["x + F.linear(h, v.t()[:, :1024])", "wide(h)"])
def test_a_held_product_that_the_next_call_reads(last):
    planned(
        GIVEN
        + f"""
    v = of(2048, 1024)
    def wide(h):
        return F.interpolate(h.view(2, 1, 1024, 1024), scale_factor=2, mode="bilinear")
    def call(x, w):
        h = situ(*halves(F.linear(x, w)))
        return {last}
    steps, count = given(call)
    assert steps[0] > 0, steps
"""
    )


# Two maps that are not one wait for a product: the second must not be given before it.
def test_a_held_product_that_two_maps_read_is_given_first():
    planned(
        GIVEN
        + """
    a, b = of(2, 1024, 2048), of(2, 2048, 1024)
    def call(x, w):
        h = F.linear(x, w)
        return h * a.cos(), h.view(2, 2048, 1024) * b.sin()
    given(call)
    sizes = [len(block) for block in pretended.BLOCKS]
    assert sizes.count(PRODUCT) == 1 and sizes[-3] == PRODUCT, sizes
"""
    )


def test_a_product_that_the_backward_reads_stays():
    planned(
        GIVEN
        + """
    w = w.requires_grad_()
    run = torch.compile(lambda x, w: F.silu(F.linear(x, w)), backend="tt")
    for _ in range(3):
        torch.tt.synchronize()
        pretended.BLOCKS = []
        run(x, w).float().sum().backward()
        torch.tt.synchronize()
    assert not any(PRODUCT < len(b) < PRODUCT + 100 for b in pretended.BLOCKS)
"""
    )
