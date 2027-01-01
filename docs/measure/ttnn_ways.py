"""The ways operators.py calls TT-NN, Tenstorrent's library: what its documentation and
its models set, all at HiFi2. WAYS[first word of a case's name](device, *inputs) gives
(name, call[, back]): call() runs it on the operands that are there, call(x) on `x` in
the first one's place; back lays an answer as torch has it."""

import itertools
import statistics
import time
from functools import partial

import torch
import ttnn

DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
ROWS, TILES = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
TILE = 32
SUMS = {"HiFi2": False, "HiFi2 fp32": True}  # what the sums are held in
SHARDS = ttnn.TensorMemoryLayout


def compute(device, name):
    """The compute config of a name of SUMS."""
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=SUMS[name],
        packer_l1_acc=True,
    )


def sent(device, x, memory=DRAM, layout=TILES):
    """A torch tensor on the card: bf16, fp32 or uint32."""
    real = x.is_floating_point()
    kinds = {torch.float32: ttnn.float32, torch.bfloat16: ttnn.bfloat16}
    return ttnn.from_torch(
        x if real else x.int(),
        dtype=kinds.get(x.dtype, ttnn.uint32),
        layout=layout,
        device=device,
        memory_config=memory,
    )


def taking(given, call, **how):
    """`call` on `given`, or on another tensor in its place."""
    return lambda x=None: call(given if x is None else x, **how)


def divisor(n, most):
    """The largest divisor of n that is at most `most`."""
    return next(d for d in range(min(n, most), 0, -1) if n % d == 0)


def blocks(device, x):
    """An L1 block sharding of x over as many cores as divide its tiles."""
    height, width = x.shape[:-1].numel(), x.shape[-1]
    grid = device.compute_with_storage_grid_size()
    rows, columns = divisor(height // TILE, grid.y), divisor(width // TILE, grid.x)
    return ttnn.create_sharded_memory_config(
        (height // rows, width // columns),
        ttnn.CoreGrid(y=rows, x=columns),
        ttnn.ShardStrategy.BLOCK,
        use_height_and_width_as_shard_shape=True,
    )


def places(device, x):
    """(name, memory) for DRAM, L1, and L1 as blocks on the cores."""
    return ("DRAM", DRAM), ("L1", L1), ("L1 blocks", blocks(device, x))


def product_program(device, m, k, n, fp32):
    """The program config of TT-NN's model configs, sizes in tiles: 1D for a few tile
    rows, else 2D over the whole grid in blocks of at most 8 x 8 tiles."""
    grid, most = device.compute_with_storage_grid_size(), 4 if fp32 else 8
    if m <= 4:
        per_n = -(-n // (grid.x * grid.y))
        width = divisor(per_n, most)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=divisor(k, 8),
            out_subblock_h=divisor(m, most // width),
            out_subblock_w=width,
            per_core_M=m,
            per_core_N=per_n,
            fuse_batch=True,
            mcast_in0=True,
        )
    per_m, per_n = -(-m // grid.y), -(-n // grid.x)
    block_h, block_w = divisor(per_m, 8), divisor(per_n, 8)
    width = divisor(block_w, most)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=divisor(k, 4),
        out_subblock_h=divisor(block_h, most // width),
        out_subblock_w=width,
        out_block_h=block_h,
        out_block_w=block_w,
        per_core_M=per_m,
        per_core_N=per_n,
        transpose_mcast=False,
    )


def matmul(device, a, b):
    """TT-NN's own choice, the program config above, and minimal_matmul."""
    m, k, n = a.shape[0] // TILE, a.shape[1] // TILE, b.shape[1] // TILE
    bytes_ = 2 * (a.numel() + b.numel() + a.shape[0] * b.shape[1])
    for place, memory in (("DRAM", DRAM), ("L1", L1))[: 2 if bytes_ < 24 << 20 else 1]:
        x, w = sent(device, a, memory), sent(device, b, memory)
        for name, fp32 in SUMS.items():
            how = {
                "compute_kernel_config": compute(device, name),
                "memory_config": memory,
            }
            program = product_program(device, m, k, n, fp32)
            for kind, call, more in (
                ("automatic", ttnn.matmul, {}),
                ("program config", ttnn.matmul, {"program_config": program}),
                ("minimal_matmul", ttnn.experimental.minimal_matmul, {}),
            ):
                yield (
                    f"{kind}, {place}, {name}",
                    lambda x=x, call=call, w=w, how=how | more: call(x, w, **how),
                )


def linear(device, x, weight):
    """The product with the weight as torch's linear has it, turned beforehand."""
    return matmul(device, x, weight.T.contiguous())


class Conv:
    """A 3 x 3 convolution whose weights its first call prepares on the card, as
    TT-NN's models keep them. `place`: DRAM, or L1 sharded as its own output is."""

    def __init__(self, given, weight, bias, place, whole, how):
        device = how["device"]
        self.how = how | (
            {"slice_config": ttnn.Conv2dL1FullSliceConfig} if whole else {}
        )
        self.kept = [
            ttnn.from_torch(weight, dtype=ttnn.bfloat16),
            ttnn.from_torch(bias.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16),
        ]
        self.given = sent(device, given)
        if place != DRAM:
            self.given = sent(device, given, self().memory_config())

    def __call__(self, x=None):
        """Runs it; the weights it returns serve the next call."""
        result, self.kept = ttnn.conv2d(
            input_tensor=self.given if x is None else x,
            weight_tensor=self.kept[0],
            bias_tensor=self.kept[1],
            return_weights_and_bias=True,
            **self.how,
        )
        return result


def image(x):
    """(x as pixels by channels, what lays an answer as torch has it)."""
    batch, channels, height, width = x.shape
    pixels = x.permute(0, 2, 3, 1).reshape(1, 1, batch * height * width, channels)

    def back(y):
        return ttnn.to_torch(y).reshape(batch, height, width, -1).permute(0, 3, 1, 2)

    return pixels, back


def conv(device, x, weight, bias):
    """Every sharding, the blocks of rows a core takes, and where the image lies. Here a
    call is made by another call: its weights take room."""
    pixels, back = image(x)
    layouts = {
        "automatic": None,
        "height sharded": SHARDS.HEIGHT_SHARDED,
        "block sharded": SHARDS.BLOCK_SHARDED,
        "width sharded": SHARDS.WIDTH_SHARDED,
    }
    for name, (layout, shards), rows in itertools.product(
        SUMS, layouts.items(), (0, 64)
    ):
        if rows and not shards:
            continue
        how = {
            "in_channels": x.shape[1],
            "out_channels": weight.shape[0],
            "device": device,
            "kernel_size": (3, 3),
            "stride": (1, 1),
            "padding": (1, 1),
            "batch_size": x.shape[0],
            "input_height": x.shape[2],
            "input_width": x.shape[3],
            "dtype": ttnn.bfloat16,
            "compute_config": compute(device, name),
            "conv_config": ttnn.Conv2dConfig(
                weights_dtype=ttnn.bfloat16,
                shard_layout=shards,
                act_block_h_override=rows,
                enable_act_double_buffer=True,
                enable_weights_double_buffer=True,
                reshard_if_not_optimal=True,
            ),
        }
        name = f"{f'blocks of {rows} rows, ' if rows else ''}{name}"
        make = partial(Conv, pixels, weight, bias, how=how)
        yield f"{layout}, DRAM, {name}", partial(make, DRAM, False), back
        yield f"{layout}, DRAM to L1, {name}", partial(make, DRAM, True), back
        if shards:
            yield f"{layout}, L1 as its output, {name}", partial(make, L1, True), back


def attention(device, q, k, v, causal=False):
    """The operator's own chunks, and TT-NN's models': squares of 32 to 256 rows."""
    grid = device.compute_with_storage_grid_size()
    q, k, v = (sent(device, x) for x in (q, k, v))
    call = ttnn.transformer.scaled_dot_product_attention
    for name in SUMS:
        how = {
            "is_causal": causal,
            "compute_kernel_config": compute(device, name),
            "memory_config": DRAM,
        }
        yield (
            f"automatic, {name}",
            lambda q=q, how=how: call(q, k, v, **how),
        )
        for (rows, columns), exact in itertools.product(
            ((32, 32), (64, 64), (128, 128), (256, 256), (128, 256)), (True, False)
        ):
            program = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=(grid.x, grid.y),
                q_chunk_size=rows,
                k_chunk_size=columns,
                exp_approx_mode=not exact,
            )
            kind = "exact" if exact else "approximate"
            yield (
                f"chunks {rows} x {columns}, {kind} exp, {name}",
                lambda q=q, how=how | {"program_config": program}: call(q, k, v, **how),
            )


def layer_norm(device, x, weight, bias):
    """In the three places; the blocks with the sharded program config."""
    weight, bias = (sent(device, t.reshape(1, 1, 1, -1)) for t in (weight, bias))
    for place, memory in places(device, x):
        program, given = None, sent(device, x, memory)
        if place == "L1 blocks":
            rows, columns = (n // TILE for n in memory.shard_spec.shape)
            program = ttnn.LayerNormShardedMultiCoreProgramConfig(
                compute_with_storage_grid_size=(
                    memory.shard_spec.grid.bounding_box().grid_size()
                ),
                subblock_w=divisor(columns, 4),
                block_h=rows,
                block_w=columns,
                inplace=False,
            )
        for name in SUMS:
            yield (
                f"{place}, {name}",
                taking(
                    given,
                    ttnn.layer_norm,
                    epsilon=1e-5,
                    weight=weight,
                    bias=bias,
                    memory_config=memory,
                    program_config=program,
                    compute_kernel_config=compute(device, name),
                ),
            )


def group_norm(device, x, weight, bias):
    """Interleaved in DRAM and as L1 blocks, on the 8 x 8 cores of TT-NN's SDXL."""
    channels, grid = x.shape[1], ttnn.CoreGrid(y=8, x=8)
    pixels, back = image(x)
    pixels = pixels.reshape(x.shape[0], 1, -1, channels)
    how = {"num_groups": 32, "epsilon": 1e-5, "core_grid": grid, "inplace": False}
    (w, b), mask = ttnn.dram_group_norm_params_from_torch(
        [weight, bias], channels, 32, device, core_grid=grid, return_mask=True
    )
    in_dram = how | {
        "input_mask": mask,
        "weight": w,
        "bias": b,
        "memory_config": DRAM,
        "num_out_blocks": 1,
    }
    shards = ttnn.create_sharded_memory_config(
        pixels.shape, grid, ttnn.ShardStrategy.BLOCK, ttnn.ShardOrientation.ROW_MAJOR
    )
    w, b = (
        sent(
            device,
            ttnn.create_group_norm_weight_bias_rm(t.float(), channels, grid.x)
            .to(torch.bfloat16),
            layout=ROWS,
        )
        for t in (weight, bias)
    )  # fmt: skip
    mask = ttnn.create_group_norm_input_mask(channels, 32, grid.x, ttnn.bfloat8_b)
    in_l1 = how | {
        "input_mask": ttnn.to_device(mask, device),
        "weight": w,
        "bias": b,
        "memory_config": shards,
    }
    given = sent(device, pixels)
    sharded = ttnn.to_memory_config(sent(device, pixels, layout=ROWS), shards)
    for name in SUMS:
        for place, there, more in (
            ("DRAM", given, in_dram),
            ("L1 blocks", sharded, in_l1),
        ):
            more = more | {"compute_kernel_config": compute(device, name)}
            yield f"{place}, {name}", taking(there, ttnn.group_norm, **more), back


def along(call, dim):
    """The ways of an operator along a dim: DRAM and L1, each compute config."""

    def ways(device, x):
        for place, memory in places(device, x)[:2]:
            given = sent(device, x, memory)
            for name in SUMS:
                how = {"dim": dim, "memory_config": memory}
                how["compute_kernel_config"] = compute(device, name)
                yield f"{place}, {name}", taking(given, call, **how)

    return ways


def gelu(device, x):
    """The exact function and TT-NN's approximation of it, in the three places."""
    for place, memory in places(device, x):
        given = sent(device, x, memory)
        for fast in (True, False):
            how = {"fast_and_approximate_mode": fast, "memory_config": memory}
            kind = "approximate" if fast else "exact"
            yield f"{place}, {kind}", taking(given, ttnn.gelu, **how)
        del given


def add(device, x, y):
    """In the three places."""
    for place, memory in places(device, x):
        there = [sent(device, t, memory) for t in (x, y)]
        call = partial(
            lambda x, other, **how: ttnn.add(x, other, **how),
            other=there[1],
            memory_config=memory,
        )
        yield place, taking(there[0], call)
        del there, call  # L1 has no room for two places at once


def moved(call, layouts=(TILES, ROWS)):
    """The ways of an operator that moves data: DRAM and L1, in tiles and in rows."""

    def ways(device, *inputs):
        for layout, (place, memory) in itertools.product(
            layouts, (("DRAM", DRAM), ("L1", L1))
        ):
            given = [sent(device, x, memory, layout) for x in inputs]
            kind = "tiles" if layout == TILES else "rows"
            yield (
                f"{place}, {kind}",
                lambda x=None, given=given, memory=memory: call(
                    given if x is None else [x, *given[1:]], memory_config=memory
                ),
            )

    return ways


def cumsum(device, x):
    """The running sum along the rows, its result in the operand's dtype."""
    yield "DRAM, tiles", taking(sent(device, x), ttnn.cumsum, dim=-1)


WAYS = {
    "matmul": matmul,
    "linear": linear,
    "conv2d": conv,
    "attention": attention,
    "layer": layer_norm,
    "group": group_norm,
    "softmax": along(ttnn.softmax, -1),
    "sum": along(ttnn.sum, 1),
    "gelu": gelu,
    "add": add,
    # the operand torch writes into is not one of TT-NN's
    "permute": moved(lambda x, **to: ttnn.permute(x[0], (0, 2, 3, 1), **to)),
    "transpose": moved(lambda x, **to: ttnn.transpose(x[0], 0, 1, **to)),
    "concat": moved(lambda x, **to: ttnn.concat(x, 1, **to)),
    "embedding": moved(
        lambda x, **to: ttnn.embedding(x[1], x[0], layout=TILES, **to), (ROWS,)
    ),
    "gather": moved(lambda x, **to: ttnn.gather(x[0], 1, index=x[1], **to), (TILES,)),
    "topk": moved(lambda x, **to: ttnn.topk(x[0], 50, dim=-1, **to)[0], (TILES,)),
    "cumsum": cumsum,
}


def ways_of(device, name, inputs):
    """The ways of a case of operators.py."""
    word, more = name.split()[0], {}
    if word == "attention":
        more["causal"] = name.endswith("causal")
    if word in ("permute", "transpose"):
        inputs = inputs[:1]
    if word == "sort":  # on both sides as the name says
        down = "descending" in name
        ways = moved(
            lambda x, **to: ttnn.sort(x[0], -1, descending=down, **to)[0], (TILES,)
        )
        return ways(device, *inputs)
    return WAYS[word](device, *inputs, **more)


def loops(play, sync, calls, after=0.0):
    """Microseconds a call of `play`, which makes `calls` of them: the median of ten
    loops, each waited for, or of as many as a second takes, three at least. They begin
    once `play` has run for `after` s."""
    until = time.perf_counter() + after
    while time.perf_counter() < until:
        play()
        sync()
    times = []
    while len(times) < 3 or (len(times) < 10 and sum(times) < 1):
        began = time.perf_counter()
        play()
        sync()
        times.append(time.perf_counter() - began)
    return statistics.median(times) / calls * 1e6


class Row:
    """`calls` calls recorded as one trace, which runs without Python: each on the
    operands that are there or, as a chain, on what the one before made."""

    def __init__(self, device, call, calls, chain):
        self.device = device
        self.trace, self.y = ttnn.begin_trace_capture(device, cq_id=0), None
        try:
            for _ in range(calls):
                if not chain:
                    self.y = None  # L1 may have no room for two
                self.y = call() if self.y is None else call(self.y)
        except RuntimeError:
            ttnn.end_trace_capture(device, self.trace, cq_id=0)
            self.release()
            raise
        ttnn.end_trace_capture(device, self.trace, cq_id=0)

    def play(self):
        """Runs them."""
        ttnn.execute_trace(self.device, self.trace, cq_id=0, blocking=False)

    def proven(self, back):
        """(whether the last result, overwritten with zeros, comes back with the same
        bits when the trace runs again; that result)."""
        self.play()
        before = back(self.y)
        dtype = before.dtype if before.is_floating_point() else torch.int32
        nothing = torch.zeros(tuple(self.y.shape), dtype=dtype)
        nothing = ttnn.from_torch(nothing, spec=self.y.spec)
        ttnn.copy_host_to_device_tensor(nothing, self.y)
        wiped = not back(self.y).any()
        self.play()
        after = back(self.y)
        return wiped and bool(after.any()) and torch.equal(before, after), after

    def release(self):
        """Gives the trace's room back."""
        self.y = None
        ttnn.release_trace(self.device, self.trace)


def run(cases, wanted, chained, clock, rest=0.0, after=0.0):
    """(case, way, microseconds a call: called from Python, in a trace of `calls`
    calls, in a trace where each takes the result before; how many calls; whether the
    trace's result came back; the clock in MHz; the answer) of each way; of one that
    fails its message instead of the times. The card is idle for `rest` s before
    each."""
    device = ttnn.open_device(
        device_id=0, l1_small_size=32768, trace_region_size=128 << 20
    )
    sync = partial(ttnn.synchronize_device, device)
    try:
        for name, inputs in cases:
            device.clear_program_cache()  # it holds L1 a later case needs
            for way, call, *back in ways_of(device, name, inputs):
                if wanted(name, way):
                    time.sleep(rest)
                    back = back[0] if back else ttnn.to_torch
                    yield (
                        name,
                        way,
                        *timed(
                            device, sync, name, call, back, clock, chained(name), after
                        ),
                    )
                call = None  # its operands take room
    finally:
        ttnn.close_device(device)


def timed(device, sync, name, call, back, clock, chain, after=0.0):
    """The rest of a line of run()."""
    row = None
    try:
        call = call() if name.startswith("conv2d") else call
        for _ in range(3):
            call()
        sync()
        began = time.perf_counter()
        call()
        sync()
        calls = 32 if time.perf_counter() - began < 5e-3 else 4

        def called():
            for _ in range(calls):
                call()

        times = [loops(called, sync, calls, after)]
        row = Row(device, call, calls, False)
        row.play()
        times.append(loops(row.play, sync, calls, after))
        row.play()
        mhz = clock()
        sync()
        whole, answer = row.proven(back)
        row.release()
        row = None
        times.append(None)
        if chain and call().memory_config() == DRAM:
            row = Row(device, call, calls, True)
            row.play()
            times[-1] = loops(row.play, sync, calls, after)
        return *times, calls, whole, mhz, answer
    except (RuntimeError, ValueError, TypeError) as problem:
        lines = [line for line in str(problem).splitlines() if line.strip()]
        return None, None, None, 0, False, None, " ".join(lines[:3])[:300]
    finally:
        if row is not None:
            row.release()
