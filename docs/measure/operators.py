"""The time of single operators, called from Python as anyone calls them, and of the
same work in TT-NN:

    python docs/measure/operators.py --device tt --out times
    python docs/measure/operators.py --device ttnn --out times
    python docs/measure/operators.py --device cuda --dtype float16 --out times
    python docs/measure/operators.py --check --out times      (no card)
    python docs/measure/operators.py --device ttnn --best --tag=-2 --out times

A time is 32 calls and one synchronize, over 32: the median of ten such loops after a
warm-up, by the host's clock. An image for a convolution or a group norm is given as
torch makes it and sent as channels_last, as a convolution leaves one. "in a chain":
each call takes what the one before made, as in a model.

--set sizes: a few operators from 32 to 16,384 rows; --set orders: topk, sort and cumsum
over the lines of docs/internals/kernels.md. ttnn runs in the environment of a tt-metal
build, every way of ttnn_ways.py: called, and as a trace of 32 calls that runs without
Python. Ways that --check finds too far off do not count; --best, after a --check, runs
again the fastest only. After a quarter of a second of heavy work the card lowers its
clock, for some two seconds: --after 3 keeps it busy with the same calls for so long
before the timing; --rest 10 leaves it idle instead.

Writes OUT/<device>-<dtype><tag>.txt, a line for each: operator, layout, time, first
call, the least a P150A could take, in us, and its clock in MHz; for ttnn operator, way,
time called, in a trace, in a trace as a chain, calls a trace, whether the trace's
result was proven, clock. And the answers beside it, which --check holds against float64
on the CPU, into OUT/errors.txt."""

import argparse
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

CALLS, LOOPS = 32, 10
# What a P150A could do at most: a tile product takes the matrix unit 16 cycles for each
# phase of its fidelity, two at HiFi2; DRAM gives what Komorebi measured.
TILE_PRODUCTS = 120 * 1.35e9 / 32  # a second
DRAM = 495.6e9  # bytes a second


def normal(*shape, scale=1.0):
    """A tensor of normal numbers."""
    return torch.randn(shape) * scale


def clock():
    """The card's clock now in MHz, or 0."""
    card = os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]
    path = Path(f"/sys/class/tenstorrent/tenstorrent!{card}/tt_aiclk")
    return int(path.read_text().split()[0]) if path.exists() else 0


def matmul(m, k, n):
    """(inputs, call, tile products) of a product."""
    count = math.ceil(m / 32) * math.ceil(k / 32) * math.ceil(n / 32)
    return lambda: [normal(m, k), normal(k, n)], torch.matmul, count


def conv(channels, size):
    """(inputs, call, tile products) of a 3 x 3 convolution."""

    def inputs():
        weight = normal(channels, channels, 3, 3, scale=1 / math.sqrt(9 * channels))
        return [normal(1, channels, size, size), weight, normal(channels)]

    count = size * size / 32 * (9 * channels / 32) * (channels / 32)
    return inputs, lambda x, w, b: F.conv2d(x, w, b, padding=1), count


def attention(tokens, causal=False, heads=8):
    """(inputs, call, tile products) of heads of 64."""

    def call(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    count = 2 * heads * (tokens / 32) ** 2 * (1 if causal else 2)
    return lambda: [normal(1, heads, tokens, 64) for _ in range(3)], call, count


def of(call, *shapes):
    """The same of a call without products."""
    return lambda: [normal(*shape) for shape in shapes], call, 0


CASES = {
    "matmul 128 x 896 x 128": matmul(128, 896, 128),
    "matmul 32 x 4096 x 4096": matmul(32, 4096, 4096),
    "matmul 1024 x 1024 x 1024": matmul(1024, 1024, 1024),
    "matmul 2048 x 2048 x 2048": matmul(2048, 2048, 2048),
    "matmul 4096 x 4096 x 4096": matmul(4096, 4096, 4096),
    "conv2d 3x3, 320 ch, 64 x 64": conv(320, 64),
    "conv2d 3x3, 512 ch, 64 x 64": conv(512, 64),
    "conv2d 3x3, 1280 ch, 32 x 32": conv(1280, 32),
    "conv2d 3x3, 320 ch, 128 x 128": conv(320, 128),
    "attention 1 x 8 x 1024 x 64": attention(1024),
    "attention 1 x 8 x 4096 x 64": attention(4096),
    "attention 1 x 8 x 1024 x 64, causal": attention(1024, causal=True),
    "layer norm 4 x 1024 x 1280": of(
        lambda x, w, b: F.layer_norm(x, (1280,), w, b),
        (4, 1024, 1280),
        (1280,),
        (1280,),
    ),
    "group norm 1 x 320 x 128 x 128": of(
        lambda x, w, b: F.group_norm(x, 32, w, b), (1, 320, 128, 128), (320,), (320,)
    ),
    "softmax 8 x 1024 x 1024": of(lambda x: x.softmax(-1), (8, 1024, 1024)),
    "gelu 2 x 1024 x 5120": of(F.gelu, (2, 1024, 5120)),
    "add 2 x 1024 x 5120": of(torch.add, (2, 1024, 5120), (2, 1024, 5120)),
    "sum 8 x 1024 x 1024 over dim 1": of(lambda x: x.sum(1), (8, 1024, 1024)),
    "concat two 1 x 320 x 128 x 128, dim 1": of(
        lambda a, b: torch.cat([a, b], 1), (1, 320, 128, 128), (1, 320, 128, 128)
    ),
    # into a tensor that is there: a view alone moves nothing
    "permute 2 x 320 x 128 x 128 to 0231": of(
        lambda x, to: to.copy_(x.permute(0, 2, 3, 1)),
        (2, 320, 128, 128),
        (2, 128, 128, 320),
    ),
    "transpose 4096 x 4096": of(
        lambda x, to: to.copy_(x.t()), (4096, 4096), (4096, 4096)
    ),
    "embedding 8 x 512 of 32000 x 1024": (
        lambda: [normal(32000, 1024), torch.randint(0, 32000, (8, 512))],
        lambda table, at: F.embedding(at, table),
        0,
    ),
    "gather 1024 of 8 x 32000, dim 1": (
        lambda: [normal(8, 32000), torch.randint(0, 32000, (8, 1024))],
        lambda x, at: x.gather(1, at),
        0,
    ),
    "sort 8 x 32000": of(lambda x: x.sort(-1)[0], (8, 32000)),
    "topk 50 of 8 x 32000": of(lambda x: x.topk(50)[0], (8, 32000)),
}


def linear(rows):
    """(inputs, call, tile products) of a linear of 1,280 to 1,280."""
    count = math.ceil(rows / 32) * 40 * 40
    return lambda: [normal(rows, 1280), normal(1280, 1280, scale=0.03)], F.linear, count


SIZES = {}
for rows in (32, 256, 1024, 4096, 16384):
    shape = (rows, 1280)
    SIZES |= {
        f"linear {rows} x 1280 to 1280": linear(rows),
        f"gelu {rows} x 1280": of(F.gelu, shape),
        f"add {rows} x 1280": of(torch.add, shape, shape),
        f"sum {rows} x 1280 over dim 1": of(lambda x: x.sum(1), shape),
        f"layer norm {rows} x 1280": of(
            lambda x, w, b: F.layer_norm(x, (1280,), w, b), shape, (1280,), (1280,)
        ),
        f"softmax {rows} x 1280": of(lambda x: x.softmax(-1), shape),
        f"concat two {rows} x 1280, dim 1": of(
            lambda a, b: torch.cat([a, b], 1), shape, shape
        ),
        f"transpose {rows} x 1280": of(
            lambda x, to: to.copy_(x.t()), shape, shape[::-1]
        ),
    }
    if rows <= 4096:
        SIZES[f"attention 1 x 20 x {rows} x 64"] = attention(rows, heads=20)

# a topk of 50 of the rows of a matrix; then what a sampler asks of a vocabulary's
# logits, in bf16 and, as the name says, in fp32
ORDERS = {
    f"topk 50 of {rows} x {wide}": of(lambda x: x.topk(50)[0], (rows, wide))
    for wide in (320, 1280)
    for rows in (32, 512, 2048, 16384)
}
for rows in (1, 8):
    for wide in (32000, 151936):
        for end in ("", ", fp32"):
            lines = f"{rows} x {wide}"
            ORDERS |= {
                f"topk 50 of {lines}{end}": of(lambda x: x.topk(50)[0], (rows, wide)),
                f"sort {lines}, descending{end}": of(
                    lambda x: x.sort(-1, descending=True)[0], (rows, wide)
                ),
                f"cumsum {lines}{end}": of(lambda x: x.cumsum(-1), (rows, wide)),
            }
SETS = {"operators": CASES, "sizes": SIZES, "orders": ORDERS}
ALL = CASES | SIZES | ORDERS
# The cases whose result can be the next call's first operand.
CHAINS = (
    "matmul 32 x",
    "matmul 1024",
    "matmul 2048",
    "matmul 4096",
    "linear",
    "conv2d",
    "attention",
    "layer norm",
    "group norm",
    "softmax",
    "gelu",
    "add",
)


def chained(name):
    """Whether a case can be a chain."""
    return name.startswith(CHAINS)


def given(name, dtype):
    """A case's inputs, the same on every device."""
    torch.manual_seed(0)
    dtype = torch.float32 if name.endswith("fp32") else dtype
    return [x.to(dtype) if x.is_floating_point() else x for x in ALL[name][0]()]


def most(name):
    """The error up to which an answer of TT-NN counts."""
    exact = ("permute", "transpose", "concat", "embedding", "gather", "sort", "topk")
    return 0 if name.startswith(exact) else 1.5e-2 if "attention" in name else 1e-2


def bound(name, inputs, answer):
    """The least microseconds a P150A could take: its products, or its DRAM."""
    moved = sum(x.numel() * x.element_size() for x in [*inputs, answer])
    if name.startswith(("embedding", "gather")):  # only what is asked for is read
        moved = 2 * answer.numel() * answer.element_size()
    elif name.startswith(("permute", "transpose")):
        moved = 2 * answer.numel() * answer.element_size()
    return max(ALL[name][2] / TILE_PRODUCTS, moved / DRAM) * 1e6


def timed(call, inputs, wait, chain=False, after=0.0):
    """(the first call, a call in a row: microseconds; the answer; the clock in MHz
    while it ran). The timing begins once the calls have run for `after` s."""

    def loop():
        answer = inputs[0]
        for _ in range(CALLS):
            answer = call(answer if chain else inputs[0], *inputs[1:])
        return answer

    wait()
    with torch.no_grad():
        began = time.perf_counter()
        answer = call(*inputs)
        wait()
        first = time.perf_counter() - began
        for _ in range(3):
            call(*inputs)
        wait()
        until = time.perf_counter() + after
        while time.perf_counter() < until:
            answer = loop()
            wait()
        times = []
        for _ in range(LOOPS):
            wait()
            began = time.perf_counter()
            answer = loop()
            wait()
            times.append((time.perf_counter() - began) / CALLS)
        answer = loop()
        mhz = clock()
        wait()
    return first * 1e6, statistics.median(times) * 1e6, answer, mhz


def measure(args):
    """Times every case and keeps the answers."""
    device, dtype = args.device, getattr(torch, args.dtype)
    if device == "tt":
        import komorebi_nn  # noqa: F401, PLC0415
    wait = getattr(torch, device).synchronize
    lines, answers = [], {}
    for name in chosen(args):
        inputs = given(name, dtype)
        layouts = ["as made"]
        if name.startswith(("conv2d", "group norm")):
            layouts.append("channels_last")
        if chained(name) and not args.after:
            layouts.append("in a chain")
        for layout in layouts:
            there = [x.to(device) for x in inputs]
            if "channels_last" in layouts and layout != "as made":
                there[0] = inputs[0].to(device, memory_format=torch.channels_last)
            chain = layout == "in a chain"
            time.sleep(args.rest)
            first, us, answer, mhz = timed(ALL[name][1], there, wait, chain, args.after)
            mhz = mhz if device == "tt" else 0
            if not chain:
                answers[name, layout] = answer.cpu()
            least = bound(name, inputs, answer)
            lines.append(f"{name}\t{layout}\t{us:.1f}\t{first:.0f}\t{least:.1f}\t{mhz}")
            print(lines[-1], flush=True)
    keep(args, lines, answers)


def chosen(args):
    """The names of the cases that were asked for."""
    wanted = args.only.split("|")
    return [name for name in SETS[args.set] if any(part in name for part in wanted)]


def keep(args, lines, answers):
    """Writes the lines and the answers of a run."""
    args.out.mkdir(parents=True, exist_ok=True)
    long = "-long" if args.after else "-rested" if args.rest else ""
    stem = f"{args.device}-{args.dtype}{long}{args.tag}"
    (args.out / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    torch.save(answers, args.out / f"{stem}.pt")


def measure_ttnn(args):
    """Times every way of TT-NN's, or the fastest again, and keeps the answers."""
    from ttnn_ways import run  # noqa: PLC0415  (its environment's)

    known = fastest(args.out) if args.best else None

    def wanted(name, way):
        if args.set != "operators" and "L1" in way:  # those tables are of DRAM alone
            return False
        return args.way in way and (known is None or way in known.get(name, ()))

    cases = ((name, given(name, torch.bfloat16)) for name in chosen(args))
    lines, answers = [], {}
    for name, way, *times, calls, proven, mhz, answer in run(
        cases,
        wanted,
        (lambda name: chained(name) and not args.after),
        clock,
        args.rest,
        args.after,
    ):
        if times[1] is None:
            print(f"failed\t{name}\t{way}\t{answer}", flush=True)
            continue
        answers[name, way] = answer
        said = "\t".join("-" if us is None else f"{us:.1f}" for us in times)
        kept = "proven" if proven else "not proven"
        lines.append(f"{name}\t{way}\t{said}\t{calls}\t{kept}\t{mhz}")
        print(lines[-1], flush=True)
    keep(args, lines, answers)


def read(folder, side, long=False):
    """The words of each line of `side`'s runs: those with --after if `long`, else the
    others, and of an operator that was run with --rest those alone."""
    lines, rested = [], set()
    for file in sorted(folder.glob(f"{side}-bfloat16*.txt")):
        rest = "-rested" in file.stem
        if ("-long" in file.stem) != long:
            continue
        for line in file.read_text().splitlines():
            words = line.split("\t")
            lines.append((rest, words))
            if rest:
                rested.add(words[0])
    return [words for rest, words in lines if rest or words[0] not in rested]


def clocks(folder, side):
    """{(name, layout or way): MHz} of the runs with --after, the median."""
    found = {}
    for file in folder.glob(f"{side}-bfloat16-long*.txt"):
        for line in file.read_text().splitlines():
            name, way, *_, mhz = line.split("\t")
            found.setdefault((name, way), []).append(int(mhz))
    return {key: statistics.median(each) for key, each in found.items()}


def read_ttnn(folder, long=False):
    """{name: {way: [(us called, in a trace, in a chain), one a run]}} of what was
    proven, and {(name, way): error}."""
    times, errors = {}, {}
    for name, way, *each, _, proven, _ in read(folder, "ttnn", long):
        if proven == "proven":
            row = [None if us == "-" else float(us) for us in each]
            times.setdefault(name, {}).setdefault(way, []).append(row)
    for line in (folder / "errors.txt").read_text().splitlines():
        side, name, way, error = line.split("\t")
        if side == "ttnn":
            errors[name, way] = max(float(error), errors.get((name, way), 0.0))
    return times, errors


def fastest(folder):
    """{name: the ways to run again}: the two fastest in DRAM and the two fastest of
    all, of those right enough, and the fastest of all there are."""
    times, errors = read_ttnn(folder)
    out = {}
    for name, ways in times.items():
        order = sorted(ways, key=lambda way: min(min(run[:2]) for run in ways[way]))
        right = [way for way in order if errors[name, way] <= most(name)]
        in_dram = [way for way in right if "L1" not in way]
        out[name] = {*right[:2], *in_dram[:2], *order[:1]}
    return out


def check(folder):
    """Writes each kept answer's rms error over the right answer's rms."""
    kept = {file.stem: torch.load(file) for file in sorted(folder.glob("*.pt"))}
    lines = []
    for name in ALL:
        mine = [(stem, way) for stem in kept for (n, way) in kept[stem] if n == name]
        if not mine:
            continue
        rights = {}
        for stem, way in mine:
            dtype = torch.float16 if "-float16" in stem else torch.bfloat16
            if dtype not in rights:
                exact = given(name, dtype)
                exact = [x.double() if x.is_floating_point() else x for x in exact]
                rights[dtype] = ALL[name][1](*exact)
            right = rights[dtype]
            answer = kept[stem][name, way].double().reshape(right.shape)
            miss = (answer - right).square().mean().sqrt()
            error = (miss / right.square().mean().sqrt()).item()
            lines.append(f"{stem.split('-')[0]}\t{name}\t{way}\t{error:.3e}")
            print(lines[-1], flush=True)
    (folder / "errors.txt").write_text("\n".join(lines) + "\n")


def main():
    """Times the operators, or checks what was kept."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--set", default="operators", choices=SETS)
    parser.add_argument("--only", default="", help='parts of names: "gelu|sum"')
    parser.add_argument("--way", default="", help="ttnn: a part of the ways' names")
    parser.add_argument("--best", action="store_true", help="ttnn: the fastest again")
    parser.add_argument("--rest", type=float, default=0.0, help="idle before each, s")
    parser.add_argument("--after", type=float, default=0.0, help="busy before it, s")
    parser.add_argument("--tag", default="", help="added to the files' names")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(args.out)
    elif args.device == "ttnn":
        measure_ttnn(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()
