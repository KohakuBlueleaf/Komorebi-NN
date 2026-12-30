"""The gradients of attentions of the shapes models run, at every strip height the
planner may take, beside its own choice: the card's microseconds a call, each waiting for the one before,
at HiFi2, and what the choice loses to the best. Cards through the queue:
NN_ON_CARD="kq ... --".

    python attention_times.py [--cases NAME..] [--jobs N] [--out FILE]
"""

import argparse
import ctypes
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import card
import numpy as np

HERE = Path(__file__).resolve().parent
STRIPS = range(1, 11)  # the rows of the grid

# name: batch, heads, queries, keys, columns of a head, causal
CASES = {
    "sd self 1024 h8 d80": (2, 8, 1024, 1024, 80, False),
    "sd cross 1024 x 77 d80": (2, 8, 1024, 77, 80, False),
    "sdxl self 1024 h20": (2, 20, 1024, 1024, 64, False),
    "sdxl cross 1024 x 77": (2, 20, 1024, 77, 64, False),
    "dit xl 256 b8": (8, 16, 256, 256, 64, False),
    "language 256 b64": (64, 4, 256, 256, 64, True),
    "causal 512 b8": (8, 8, 512, 512, 64, True),
    "llm 4096 h32 d128": (1, 32, 4096, 4096, 128, True),
    "vit b 197 b8": (8, 12, 197, 197, 64, False),
    "vit h 577 d80": (1, 16, 577, 577, 80, False),
    "cross 2048 x 512": (1, 12, 2048, 512, 64, False),
    "narrow 256 b8 d32": (8, 8, 256, 256, 32, False),
    "self 1024 h12 b4": (4, 12, 1024, 1024, 64, False),
}


def library():
    """The planners' library with the attention's, built when a source is newer."""
    card.FOLDER.mkdir(parents=True, exist_ok=True)
    built = card.FOLDER / "nn_attention.so"
    units = [HERE / "attention_api.cpp", HERE / "movers.cpp"]
    sources = [*units, HERE / "api.cpp", *card.KERNELS.rglob("*.h*")]
    newest = max(source.stat().st_mtime for source in sources)
    if not built.exists() or built.stat().st_mtime < newest:
        command = ["g++", "-std=c++20", "-O2", "-shared", "-fPIC", "-fpermissive", "-w"]
        fresh = card.FOLDER / f"nn_attention.{os.getpid()}.so"
        subprocess.run([*command, *map(str, units), "-o", str(fresh)], check=True)
        fresh.replace(built)
    lib = ctypes.CDLL(str(built))
    lib.nn_message.restype = ctypes.c_char_p
    lib.nn_pages.restype = ctypes.c_int64
    lib.nn_estimate.restype = ctypes.c_double
    return lib


class Memory(card.Memory):
    """card.Memory whose commands are (kernel, cores, block, exclusive)."""

    def __init__(self, megabytes, base):
        self.lib, self.base = library(), base
        self.cores, self.banks = card.CORES, card.BANKS
        self.image = np.zeros((megabytes * 256 // 8 * 8, card.PAGE), np.uint32)
        self.next = 0
        self.areas, self.asked = {}, np.zeros(7, np.uint64)

    def plan(self, name, words, *more):
        """(commands, the planner's microseconds, the first command's strip height),
        or None where a strip height does not fit."""
        self.use()
        start = -(-self.next // 4096) * 4096
        scratch = ctypes.c_uint32(self.base + start)
        more = (*more, self.cores, scratch)
        count = getattr(self.lib, name)(self.words(words), *more)
        if count < 0:
            return None
        out, block = (ctypes.c_uint32 * 3)(), (ctypes.c_uint8 * 1024)()
        commands, strip, end = [], 0, self.base + start
        for i in range(count):
            size = self.lib.nn_command(i, out, block)
            commands.append(
                (out[0], out[1], bytes(block[:size]), self.lib.nn_exclusive(i))
            )
            strip, end = strip or self.lib.nn_strip(i), out[2]
        if (end - self.base) * self.banks > self.image.nbytes:
            raise MemoryError("the test's memory is full")
        self.next = end - self.base
        return commands, self.lib.nn_estimate() / 1350, strip


def split(memory, rng, shape, scale, dtype="bf16"):
    """[B, S, H D] random, as the store of the heads [B, H, S, D] read in it: the
    planners' words of that view."""
    batch, heads, rows, deep = shape
    tensor = card.Tensor(memory, dtype, (batch, rows, heads * deep), True)
    values = rng.standard_normal(tensor.shape).astype(np.float32) * scale
    tensor.store(card.to_bf16(values) if dtype == "bf16" else values)
    sizes = [batch, heads, rows, deep]
    strides = [rows * heads * deep, deep, heads * deep, 1]
    return tensor.words(sizes, strides)


def case_of(memory, rng, case):
    """A case's operands as words: the attention's, and its gradients'."""
    batch, heads, rows, keys, deep, _ = CASES[case]
    of_rows, of_keys = (batch, heads, rows, deep), (batch, heads, keys, deep)
    q = split(memory, rng, of_rows, 1)
    k = split(memory, rng, of_keys, 1)
    v = split(memory, rng, of_keys, 1)
    out = split(memory, rng, of_rows, 1)
    lines = card.Tensor(memory, "fp32", (batch, heads, rows, 1), True)
    forward = [*q, *k, *v, *out, *lines.words()]
    g = split(memory, rng, of_rows, 1 / 16)
    dq = split(memory, rng, of_rows, 1)
    dk, dv = (split(memory, rng, of_keys, 1) for _ in range(2))
    return forward, [*g, *q, *k, *v, *out, *lines.words(), *dq, *dk, *dv]


def plans_of(memory, case, forward, backward):
    """{name, setup commands, variants by strip height: commands, us}."""
    *_, deep, causal = CASES[case]
    scale = ctypes.c_double(1 / math.sqrt(deep))
    # its attention once, with the rows' logarithms
    setup = memory.plan("nn_plan_attention", forward, int(causal), scale)[0]
    # the plans run one after the other: they may share what each takes to work in
    mark = peak = memory.next
    chosen, variants = None, {}
    for strip in (0, *STRIPS):
        memory.next = mark
        planned = memory.plan(
            "nn_plan_attention_backward", backward, int(causal), scale, strip
        )
        peak = max(peak, memory.next)
        if strip == 0:
            chosen = planned
        elif planned is not None and planned[2] == strip:
            variants[strip] = planned[:2]
    memory.next = peak
    return {"name": case, "setup": setup, "chosen": chosen[2], "variants": variants}


def run_job(memory, made, name):
    """Times every variant of `made` in one card job: {name: {strip: us}}."""
    folder = card.FOLDER / name
    folder.mkdir(parents=True, exist_ok=True)
    blocks, sizes, cases = [], [], []

    def add(commands):
        first = len(sizes)
        for kernel, cores, block, alone in commands:
            row = np.zeros(1024, np.uint8)
            row[: len(block)] = np.frombuffer(block, np.uint8)
            blocks.append(row)
            sizes.append([kernel, cores, len(block), alone])
        return [first, len(commands)]

    for one in made:
        variants = {
            strip: {
                "commands": add(commands),
                "calls": int(min(9, max(3, 6000 // max(estimate, 1)))),
            }
            for strip, (commands, estimate) in one["variants"].items()
        }
        cases.append(
            {"name": one["name"], "setup": add(one["setup"]), "variants": variants}
        )
    used = -(-memory.next // 4096) * memory.banks
    np.save(folder / "before.npy", memory.image[:used])
    np.savez(folder / "commands.npz", sizes=sizes, blocks=np.stack(blocks))
    (folder / "cases.json").write_text(json.dumps(cases))
    start = shlex.split(os.environ.get("NN_ON_CARD", ""))
    job = [*start, sys.executable, str(HERE / "attention_on_card.py"), str(folder)]
    job.append(hex(memory.base))
    with open(folder / "log.txt", "w") as log:
        ended = subprocess.run(job, check=False, stdout=log, stderr=log)
    if ended.returncode:
        tail = (folder / "log.txt").read_text()[-3000:]
        raise SystemExit(f"the card job ended {ended.returncode}:\n{tail}")
    return json.loads((folder / "said.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", default=str(card.FOLDER / "attention_times.json"))
    args = parser.parse_args()
    base = card.card_base()
    results = {}
    for job in range(args.jobs):
        names = args.cases[job :: args.jobs]
        rng, memory = np.random.default_rng(job), Memory(2000, base)
        made = []
        for case in names:
            forward, backward = case_of(memory, rng, case)
            made.append(plans_of(memory, case, forward, backward))
        said = run_job(memory, made, f"attention_times_{job}")
        for one in made:
            results[one["name"]] = {
                "chosen": one["chosen"],
                "us": said[one["name"]],
                "estimate": {s: e for s, (_, e) in one["variants"].items()},
            }
        Path(args.out).write_text(json.dumps(results, indent=1))
    tell(results)


def tell(results):
    """The table of regret."""
    total_chosen = total_best = 0.0
    print(f"{'case':34} chosen {'us':>8}  best {'us':>8}  lost")
    for name, one in results.items():
        us = {int(s): t for s, t in one["us"].items()}
        best = min(us, key=us.get)
        chosen = one["chosen"]
        total_chosen += us[chosen]
        total_best += us[best]
        print(
            f"{name:34} {chosen:6} {us[chosen]:8.0f}  {best:4} {us[best]:8.0f}  "
            f"{us[chosen] / us[best] - 1:5.1%}"
        )
    print(f"sum: chosen {total_chosen:.0f}, best {total_best:.0f} us")


if __name__ == "__main__":
    main()
