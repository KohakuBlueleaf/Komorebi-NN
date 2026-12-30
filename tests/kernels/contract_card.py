"""What the product's tests share: card.py's memory with the product's planners, cases
of matmul and convolution drawn at random, and their check against float64."""

import ctypes
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import card
import numpy as np
import torch

BASE = card.BASE
HERE = Path(__file__).resolve().parent
PRODUCT = 4  # plan.hpp's Kernel


def library():
    """The planners' library with the host card, built when a source is newer."""
    card.FOLDER.mkdir(parents=True, exist_ok=True)
    built = card.FOLDER / "nn_contract.so"
    sources = [*HERE.glob("*.cpp"), *card.KERNELS.rglob("*.h*")]
    newest = max(source.stat().st_mtime for source in sources)
    if not built.exists() or built.stat().st_mtime < newest:
        command = ["g++", "-std=c++20", "-O2", "-shared", "-fPIC", "-fpermissive", "-w"]
        fresh = card.FOLDER / f"nn_contract.{os.getpid()}.so"
        units = [str(HERE / "contract_api.cpp"), str(HERE / "movers.cpp")]
        subprocess.run([*command, *units, "-o", str(fresh)], check=True)
        fresh.replace(built)
    lib = ctypes.CDLL(str(built))
    lib.nn_message.restype = ctypes.c_char_p
    lib.nn_pages.restype = ctypes.c_int64
    lib.nn_run_blocks.restype = ctypes.c_char_p
    return lib


class Memory(card.Memory):
    """card.Memory whose commands are (kernel, cores, block, exclusive)."""

    def __init__(self, megabytes, base=0, cores=card.CORES, banks=card.BANKS):
        self.lib, self.base = library(), base
        self.cores, self.banks = cores, banks
        self.image = np.zeros((megabytes * 256 // banks * banks, 1024), np.uint32)
        self.next = 0
        self.areas, self.asked = {}, np.zeros(7, np.uint64)

    def take(self, pages, page_bytes):
        return super().take(max(pages, 1), page_bytes)

    def plan(self, name, words, *more):
        self.use()
        start = -(-self.next // 4096) * 4096
        scratch = ctypes.c_uint32(self.base + start)
        count = getattr(self.lib, name)(self.words(words), *more, self.cores, scratch)
        if count < 0:
            raise ValueError(self.lib.nn_message().decode())
        out, block = (ctypes.c_uint32 * 3)(), (ctypes.c_uint8 * 1024)()
        commands, end = [], self.base + start
        for i in range(count):
            size = self.lib.nn_command(i, out, block)
            command, end = [out[0], out[1], bytes(block[:size])], out[2]
            if (end - self.base) * self.banks > self.image.nbytes:
                raise MemoryError("the test's memory is full")
            commands.append((*command, self.lib.nn_exclusive(i)))
        self.next = end - self.base
        return commands

    def estimate(self):
        """Microseconds the last plan expects: whole, compute, DRAM, movers."""
        out = (ctypes.c_double * 4)()
        self.lib.nn_estimate(out)
        return [cycles / 1350 for cycles in out]

    def run_on_host(self, commands):
        self.use()
        for kernel, cores, block, _ in commands:
            if kernel == card.BLOCKS:
                self.run_blocks(cores, block)
                continue
            if kernel == PRODUCT and (
                core := self.lib.nn_broadcasts_meet(cores, block)
            ):
                raise RuntimeError(f"core {core - 1}'s broadcast meets another's")
            failed = (
                self.lib.nn_host_product(cores, block)
                if kernel == PRODUCT
                else self.lib.nn_host_run(kernel, cores, block, len(block))
            )
            if failed:
                raise RuntimeError(f"kernel {kernel}, core {failed - 1} went wrong")

    def run_on_card(self, calls, name, repeat=1, card_index=0):
        """card.Memory.run_on_card through contract_on_card.py: (times, failures,
        what the job said)."""
        folder = card.FOLDER / name
        folder.mkdir(parents=True, exist_ok=True)
        used = -(-self.next // 4096) * self.banks
        np.save(folder / "before.npy", self.image[: max(used, self.banks)])
        flat = [command for call in calls for command in call]
        blocks = np.zeros((len(flat), 1024), np.uint8)
        for row, command in zip(blocks, flat, strict=True):
            row[: len(command[2])] = np.frombuffer(command[2], np.uint8)
        call = np.repeat(np.arange(len(calls)), [len(c) for c in calls])
        sizes = [[k, n, len(b), alone] for k, n, b, alone in flat]
        np.savez(folder / "commands.npz", call=call, sizes=sizes, blocks=blocks)
        job = [sys.executable, str(HERE / "contract_on_card.py"), str(folder)]
        job += [hex(self.base), str(repeat)]
        start = shlex.split(os.environ.get("NN_ON_CARD", ""))
        with open(folder / "log.txt", "w") as log:
            ended = subprocess.run([*start, *job], stdout=log, stderr=log, cwd=folder)
        if ended.returncode:
            tail = (folder / "log.txt").read_text()[-3000:]
            raise SystemExit(f"the card job ended {ended.returncode}:\n{tail}")
        after = np.load(folder / "after.npy", mmap_mode="r")
        self.image[: len(after)] = after
        said = json.loads((folder / "said.json").read_text())
        times = [[] for _ in calls]
        for i, us in zip(call, said["us"], strict=True):
            times[i].append(us)
        return times, {int(i): error for i, error in said["failed"].items()}, said


def as_words(values, dtype):
    return card.to_bf16(values) if dtype == "bf16" else np.float32(values)


def as_floats(words, dtype):
    return np.float64(card.from_bf16(words) if dtype == "bf16" else words)


def garbage(memory, tensor, rng):
    """Random numbers in every page of a tensor, so in its padding too; with $NN_TEST_BITS
    random bits, infinities and NaNs among them."""
    pages = memory.lib.nn_pages(memory.words(tensor.words()))
    item = card.WORDS[tensor.dtype]().itemsize
    if os.environ.get("NN_TEST_BITS"):
        noise = np.frombuffer(rng.bytes(pages * 1024 * item), np.uint8)
    else:
        noise = rng.standard_normal(pages * 1024).astype(np.float32) * 100
        noise = as_words(noise, tensor.dtype).view(np.uint8)
    at, flat = tensor.address - memory.base, memory.image.reshape(-1).view(np.uint8)
    for page in range(pages):
        bank, place = page % memory.banks, at + page // memory.banks * 1024 * item
        start = (place // 4096 * memory.banks + bank) * 4096 + place % 4096
        flat[start : start + 1024 * item] = noise[page * 1024 * item :][: 1024 * item]
    return tensor


def strides_of(shape):
    return [int(np.prod(shape[i + 1 :], dtype=np.int64)) for i in range(len(shape))]


def seen(values, sizes, strides, offset):
    """numpy's view of a flat array, strides in elements."""
    item = values.itemsize
    flat = values.reshape(-1)[offset:]
    steps = [s * item for s in strides]
    return np.lib.stride_tricks.as_strided(flat, sizes, steps)


class Case:
    """One call: its operands' views, its result, and what float64 gives."""

    def __init__(self, memory, rng, said):
        self.memory, self.rng, self.said = memory, rng, said
        self.commands, self.error = [], None
        self.total = None  # where the sums of a's rows go too

    def tensor(self, dtype, shape, tiles=True):
        made = card.Tensor(self.memory, dtype, shape, tiles)
        garbage(self.memory, made, self.rng)
        values = self.rng.standard_normal(shape) * 2.0 ** self.rng.integers(-3, 4)
        words = as_words(values.astype(np.float32), dtype)
        made.store(words)
        return made, as_floats(words, dtype)


TAILS = {  # by common/tail.h's Tail
    0: lambda x: x,
    1: lambda x: x / (1 + np.exp(np.clip(-x, None, 700))),
    2: lambda x: torch.nn.functional.gelu(torch.from_numpy(np.array(x))).numpy(),
    3: lambda x: np.maximum(x, 0),
}


def added(case, sizes, stored_as):
    """(the words, the values) of what a product adds: of its result's `sizes`, in a
    storage of the shape `stored_as` or another, bf16 or fp32."""
    rng = case.rng
    shape = list(stored_as or sizes)
    if rng.random() < 0.2:  # not as the result lies: a copy
        shape = list(sizes)
    dtype = "fp32" if rng.random() < 0.3 else "bf16"
    base, values = case.tensor(dtype, shape, tiles=rng.random() < 0.8)
    case.said["plus"] = [dtype, shape, base.tiles]
    return base, values.reshape(sizes)


def draw_matmul(memory, rng, most=100, dtype=None, phases=None):
    """A matmul of random rank, sizes, views and dtypes."""
    size = lambda: int(rng.choice([1, 32, 64, *rng.integers(1, most, 6)]))
    m, k, n = size(), size(), size()
    batch = [int(rng.integers(1, 5)) for _ in range(rng.integers(0, 4))]
    if rng.random() < 0.2:  # a large side: bands of unequal parts on many cores
        large = int(rng.integers(100, 2500))
        m, k, n = [(large, k, n), (m, large, n), (m, k, large)][rng.integers(3)]
        batch = batch[:1]
    own = lambda: [b if rng.random() < 0.75 else 1 for b in batch]
    left, right = own(), own() if rng.random() < 0.5 else []
    out_batch = [max(a, b) for a, b in zip(left, right or [1] * len(left), strict=True)]
    summed = rng.random() < 0.2  # over one batch dimension
    if summed:
        left = right = [int(rng.choice([1, 2, 7, 40, 128]))]
        m, k, n, out_batch = min(m, 300), min(k, 100), min(n, 300), []
    dtype = dtype or ("fp32" if rng.random() < 0.3 else "bf16")
    said = {"matmul": [left, right, m, k, n], "dtype": dtype}
    case = Case(memory, rng, said)

    def operand(batch, rows, columns, name):
        """A tensor and a view of [*batch, rows, columns] in it."""
        turned = rng.random() < 0.25
        cut = [int(rng.choice([0, 0, 0, 32, 5])), int(rng.choice([0, 0, 0, 32, 3]))]
        held = [rows + cut[0], columns + cut[1]]
        shape = [*batch, *(held[::-1] if turned else held)]
        joined = shape[-2] % 2 == 0 and rng.random() < 0.2  # two matrices seen as one
        lies = [*shape[:-2], 2, shape[-2] // 2, shape[-1]] if joined else shape
        base, values = case.tensor(dtype, lies, tiles=rng.random() < 0.9)
        strides = strides_of(shape)
        if turned:
            strides[-1], strides[-2] = strides[-2], strides[-1]
        offset = cut[0] * strides[-2] + cut[1] * strides[-1]
        view = [*batch, rows, columns], strides, offset
        said[name] = {"turned": turned, "cut": cut, "tiles": base.tiles}
        said[name]["joined"] = joined
        return base.words(*view), seen(values, *view)

    a_words, a = operand(left, m, k, "a")
    # A second weight: a tensor of its own, or the other half of the first.
    gate_kind = rng.choice(3, p=[0.6, 0.2, 0.2]) if not right and not summed else 0
    line, halves = [n], gate_kind == 2
    if halves:
        base, values = case.tensor(dtype, [2 * n, k], tiles=rng.random() < 0.9)
        line = [2 * n]
        b_words, gate_words = (base.words([k, n], [1, k], i * n * k) for i in (0, 1))
        b, gate = values[:n].T, values[n:].T
    else:
        b_words, b = operand(right, k, n, "b")
        if gate_kind:
            gate_words, gate = operand(right, k, n, "gate")
    said["gate"] = int(gate_kind)
    words, bias, gate_bias, more_bias = [], 0, 0, []
    out_type = "fp32" if dtype == "fp32" or rng.random() < 0.2 else "bf16"
    out = card.Tensor(memory, out_type, [*out_batch, m, n], rng.random() < 0.9)
    if rng.random() < 0.4:
        held, bias = case.tensor(dtype, line)
        words = held.words([n], [1], 0)
        if halves:
            bias, gate_bias = bias[:n], bias[n:]
            more_bias = held.words([n], [1], n)
        elif gate_kind:
            held, gate_bias = case.tensor(dtype, [n], tiles=rng.random() < 0.5)
            more_bias = held.words()
    said["out"] = out_type
    more_words, more = [], 0
    if not gate_kind and rng.random() < 0.4:
        base, more = added(case, [*out_batch, m, n], None)
        more_words = base.words()
    case.out, case.view = out, None
    case.want, case.scale = a @ b, np.abs(a) @ np.abs(b)
    if summed:
        said["summed"] = True
        case.want, case.scale = case.want.sum(0), case.scale.sum(0)
    case.want = case.want + bias + more
    case.scale = case.scale + np.abs(bias) + np.abs(more)
    # A silu and a gelu as exact as a bf16: the bridge asks for no others.
    tail = int(rng.choice([0, 0, 1, 2, 3] if out_type == "bf16" else [0, 3]))
    if gate_kind:
        first, second = case.want, a @ gate + gate_bias
        case.want = first * TAILS[tail](second)
        much = np.abs(a) @ np.abs(gate) + np.abs(gate_bias)
        case.scale = case.scale * (np.abs(second) + 1) + np.abs(first) * much
        more_words = [*gate_words, *more_bias]
    else:
        case.want = TAILS[tail](case.want)
    said["tail"] = tail
    phases = int(rng.choice(3)) if phases is None else phases
    said["phases"] = phases + 2
    # The sums of a's rows beside a plain product of one matrix.
    total_words = []
    alone = not (words or more_words or gate_kind or tail or out_batch or right)
    if (alone or (summed and not (words or more_words or tail))) and rng.random() < 0.6:
        case.total = card.Tensor(memory, out_type, [m], False)
        case.sums, case.sums_of = a.sum(-1), np.abs(a).sum(-1)
        if summed:
            case.sums, case.sums_of = case.sums.sum(0), case.sums_of.sum(0)
        total_words = case.total.words()
        said["total"] = True
    case.commands = memory.plan(
        "nn_plan_matmul",
        [*a_words, *b_words, *out.words(), *words, *more_words, *total_words],
        int(bool(words)),
        int(bool(more_words) and not gate_kind),
        tail,
        int(bool(gate_kind)),
        int(bool(total_words)),
        phases,
    )
    case.estimate = memory.estimate()
    return case


def correlate(x, w, stride, before, dilation, sizes):
    """A convolution in float64: x [N, C, ..], w [O, C, ..] to [N, O, ..], by taps."""
    spatial = x.shape[2:]
    out = np.zeros((x.shape[0], w.shape[0], *sizes))
    for tap in np.ndindex(*w.shape[2:]):
        to, of = [slice(None)] * 2, [slice(None)] * 2
        for d, t in enumerate(tap):
            at = np.arange(sizes[d]) * stride[d] + t * dilation[d] - before[d]
            inside = np.flatnonzero((at >= 0) & (at < spatial[d]))
            if len(inside) == 0:
                break
            to.append(slice(inside[0], inside[-1] + 1))
            of.append(slice(at[inside[0]], at[inside[-1]] + 1, stride[d]))
        else:
            some = np.moveaxis(x[tuple(of)], 1, -1) @ w[(..., *tap)].T
            out[tuple(to)] += np.moveaxis(some, -1, 1)
    return out


def stored(shape, layout):
    """The storage of an image [N, .., C]: its lines, its pixels or all as a matrix."""
    batch, *size, channels = shape
    pixels = int(np.prod(size))
    return {
        "lines": shape,
        "images": [batch, pixels, channels],
        "pixels": [batch * pixels, channels],
    }[layout]


def draw_window(rng, dims, most):
    """A window over an image of up to `most` a side, each dimension's drawn alone: the
    sizes before and after, kernel, stride, dilation, padding. One in three is wide."""
    wide = rng.random() < 1 / 3
    draw = lambda low, high: [int(v) for v in rng.integers(low, high, dims)]
    kernel = draw(1, {1: 12, 2: 8, 3: 5}[dims] if wide else 4)
    stride, dilation = draw(1, 6 if wide else 4), draw(1, 6 if wide else 3)
    before = draw(0, 6 if wide else 3)
    size = [
        max(int(s), (t - 1) * d + 1 - 2 * p)
        for s, t, d, p in zip(draw(1, most), kernel, dilation, before, strict=True)
    ]
    out_size = [
        (n + 2 * p - (t - 1) * d - 1) // s + 1
        for n, t, s, d, p in zip(size, kernel, stride, dilation, before, strict=True)
    ]
    return size, out_size, kernel, stride, dilation, before


def draw_conv(memory, rng, dims=None, dtype=None, most=None, phases=None):
    """A convolution of 1 to 3 dimensions with a random window, layout and groups."""
    dims = dims or int(rng.integers(1, 4))
    most = most or {1: 200, 2: 40, 3: 14}[dims]
    dtype = dtype or ("fp32" if rng.random() < 0.3 else "bf16")
    size, out_size, kernel, stride, dilation, before = draw_window(rng, dims, most)
    groups = int(rng.choice([1, 1, 1, 2, 3, 8, 40]))
    each, wide = (
        int(rng.choice([1, 3, 32, 64, *rng.integers(1, 70, 4)])) for _ in "co"
    )
    batch = int(rng.integers(1, 4))
    channels, outputs = each * groups, wide * groups
    said = {
        "conv": [batch, channels, outputs, groups], "size": size, "kernel": kernel,
        "stride": stride, "dilation": dilation, "before": before, "dtype": dtype,
    }  # fmt: skip
    case = Case(memory, rng, said)
    # x lies channels last as pixels, an image's together or all, or by its last
    # dimension's lines, or as torch's.
    layout = rng.choice(["images", "pixels", "lines", "first"])
    said["layout"] = str(layout)
    if layout == "first":
        shape = [batch, channels, *size]
        held, values = case.tensor(dtype, shape, tiles=dims == 2 and rng.random() < 0.5)
        view, x = (shape, strides_of(shape), 0), values
    else:
        last = [batch, *size, channels]
        shape = stored(last, layout)
        held, values = case.tensor(dtype, shape)
        steps = strides_of(last)
        view = ([batch, channels, *size], [steps[0], 1, *steps[1:-1]], 0)
        x = np.moveaxis(values.reshape(last), -1, 1)
    x_words = held.words(*view)
    # The weights lie as torch's, or as the bridge keeps them: outputs by channels.
    w_shape, w_view = [outputs, each, *kernel], ()
    if rng.random() < 0.5:
        w_held, values = case.tensor(dtype, [*kernel, outputs, each])
        w = np.moveaxis(values, (-2, -1), (0, 1))
        steps = strides_of([*kernel, outputs, each])
        w_view = (w_shape, [*steps[-2:], *steps[:-2]], 0)
    else:
        tiles = outputs * each * kernel[0] < 2000 and rng.random() < 0.5
        w_held, w = case.tensor(dtype, w_shape, tiles)
    said["kept"] = bool(w_view)
    out_type = "fp32" if dtype == "fp32" or rng.random() < 0.2 else "bf16"
    out_layout = str(rng.choice(["images", "images", "pixels", "lines"]))
    out_shape = stored([batch, *out_size, outputs], out_layout)
    out = card.Tensor(memory, out_type, out_shape, True)
    words, bias = [], None
    if rng.random() < 0.4:
        b_held, bias = case.tensor(dtype, [outputs])
        words = b_held.words()
    said["out"] = [out_type, out_layout, bias is not None]
    more_words, more = [], None
    if rng.random() < 0.4:
        last = [batch, *out_size, outputs]
        base, more = added(case, last, out_shape)
        steps = strides_of(last)
        view = [batch, outputs, *out_size], [steps[0], 1, *steps[1:-1]], 0
        more_words = base.words(*view)
    window = [batch, outputs, *out_size, *stride, *before, *dilation]
    phases = int(rng.choice(3)) if phases is None else phases
    said["phases"] = phases + 2
    want, scale = [], []
    for g in range(groups):
        some = x[:, g * each : (g + 1) * each], w[g * wide : (g + 1) * wide]
        how = stride, before, dilation, out_size
        want.append(correlate(*some, *how))
        scale.append(correlate(*map(np.abs, some), *how))
    case.want = np.moveaxis(np.concatenate(want, 1), 1, -1)
    case.scale = np.moveaxis(np.concatenate(scale, 1), 1, -1)
    if bias is not None:
        case.want, case.scale = case.want + bias, case.scale + np.abs(bias)
    if more is not None:
        case.want, case.scale = case.want + more, case.scale + np.abs(more)
    case.out, case.view = out, [batch, *out_size, outputs]
    case.commands = memory.plan(
        "nn_plan_conv",
        [
            *x_words,
            *w_held.words(*w_view),
            *out.words(),
            *words,
            *more_words,
        ],
        memory.words(window),
        int(bool(words)),
        int(bool(more_words)),
        phases,
    )
    case.estimate = memory.estimate()
    return case


def draw_conv_weight_grad(memory, rng, dims=None, dtype=None, most=None, phases=None):
    """The weight's gradient of a convolution with a random window, layout and groups."""
    dims = dims or int(rng.integers(1, 4))
    most = most or {1: 200, 2: 40, 3: 14}[dims]
    dtype = dtype or ("fp32" if rng.random() < 0.3 else "bf16")
    size, out_size, kernel, stride, dilation, before = draw_window(rng, dims, most)
    groups = int(rng.choice([1, 1, 1, 2, 3, 32, 70]))
    widest = 70 if groups < 32 else 3
    each, wide = (
        int(rng.choice([1, min(32, widest), widest, *rng.integers(1, widest + 1, 3)]))
        for _ in "co"
    )
    batch = int(rng.integers(1, 4))
    channels, outputs = each * groups, wide * groups
    said = {
        "weight_grad": [batch, channels, outputs, groups], "size": size,
        "kernel": kernel, "stride": stride, "dilation": dilation, "before": before,
        "dtype": dtype,
    }  # fmt: skip
    case = Case(memory, rng, said)

    def image(wide, sizes, name):
        layout = str(rng.choice(["images", "pixels", "lines", "first"]))
        said[name] = layout
        last = [batch, *sizes, wide]
        if layout == "first":
            shape = [batch, wide, *sizes]
            held, values = case.tensor(dtype, shape, tiles=rng.random() < 0.5)
            return held.words(shape, strides_of(shape), 0), values
        held, values = case.tensor(dtype, stored(last, layout))
        steps = strides_of(last)
        view = [batch, wide, *sizes], [steps[0], 1, *steps[1:-1]], 0
        return held.words(*view), np.moveaxis(values.reshape(last), -1, 1)

    x_words, x = image(channels, size, "x")
    g_words, grad = image(outputs, out_size, "grad")
    out_type = "fp32" if dtype == "fp32" or rng.random() < 0.3 else "bf16"
    # The gradient lies by its taps, as the product makes it, or as torch's.
    shape, by_taps = [outputs, each, *kernel], bool(rng.random() < 0.6)
    said["out"] = [out_type, by_taps]
    out = card.Tensor(
        memory, out_type, [*kernel, outputs, each] if by_taps else shape, True
    )
    out_words = out.words()
    if by_taps:
        steps = strides_of([*kernel, outputs, each])
        out_words = out.words(shape, [*steps[-2:], *steps[:-2]], 0)
    phases = int(rng.choice(3)) if phases is None else phases
    said["phases"] = phases + 2
    want, scale = np.zeros(shape), np.zeros(shape)
    how = stride, before, dilation, out_size
    for g in range(groups):
        mine = slice(g * wide, (g + 1) * wide)
        some = x[:, g * each : (g + 1) * each], grad[:, mine]
        want[mine] = weight_gradient(*some, kernel, *how)
        scale[mine] = weight_gradient(*map(np.abs, some), kernel, *how)
    if by_taps:
        want, scale = (np.moveaxis(v, (0, 1), (-2, -1)) for v in (want, scale))
    case.want, case.scale, case.out = want, scale, out
    case.commands = memory.plan(
        "nn_plan_conv_weight_grad",
        [*g_words, *x_words, *out_words],
        memory.words([*stride, *before, *dilation]),
        phases,
    )
    case.estimate = memory.estimate()
    return case


def weight_gradient(x, grad, kernel, stride, before, dilation, sizes):
    """[O, C, *kernel] in float64: the sums over the pixels of grad times x at each tap."""
    dims = len(kernel)
    out = np.zeros([grad.shape[1], x.shape[1], *kernel])
    for tap in np.ndindex(*kernel):
        some, kept = x, grad
        for d in range(dims):
            at = np.arange(sizes[d]) * stride[d] + tap[d] * dilation[d] - before[d]
            inside = np.flatnonzero((at >= 0) & (at < x.shape[d + 2]))
            some = np.take(some, at[inside], axis=d + 2)
            kept = np.take(kept, inside, axis=d + 2)
        flat = [np.moveaxis(v, 1, -1).reshape(-1, v.shape[1]) for v in (kept, some)]
        out[(..., *tap)] = flat[0].T @ flat[1]
    return out


def errors(case):
    """The result's errors beyond half a unit of its last place, over the sum of the
    products' magnitudes: the largest and the rms."""
    got = as_floats(case.out.load(), case.out.dtype).reshape(case.want.shape)
    unit = 2.0**-9 if case.out.dtype == "bf16" else 2.0**-24
    miss = np.abs(got - case.want)
    room = np.abs(case.want) * unit * 2 if case.out.dtype == "bf16" else 0
    over = np.maximum(miss - room, 0) / np.maximum(case.scale, 1e-30)
    over = np.where(np.isfinite(got), over, np.inf)
    if case.total is not None:  # as near whatever the products' phases are
        got = as_floats(case.total.load(), case.total.dtype)
        miss = np.abs(got - case.sums)
        bf16 = case.total.dtype == "bf16"
        near = 2.0**-10 if case.said["dtype"] == "bf16" else 2.0**-16
        allowed = np.abs(case.sums) * 2.0**-8 * bf16 + case.sums_of * near
        if not (miss <= allowed).all():
            print("sums of a's rows are off by", miss.max(), "of", case.sums_of.max())
            return float("inf"), float("inf")
    return float(over.max(initial=0)), float(np.sqrt(np.mean(over**2)))
