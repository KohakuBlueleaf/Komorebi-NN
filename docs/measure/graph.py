"""One block of examples/diffusion.py's DiT, forward, 128 images, no gradient, on one
card: every command of it in eager and under torch.compile, when each ran, what each
node of the graph became, and what a call costs the host in both.

    python docs/measure/graph.py OUT.json          (one card)
    python docs/measure/graph.py OUT.json write    (into docs/images/measured.py)
"""

import gc
import json
import re
import sys
import time
from pathlib import Path

import torch

import komorebi_nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))

from diffusion import DiT  # noqa: E402

from komorebi_nn import compiled  # noqa: E402

STEPS, TIMES = 9, 300
FAMILY = {"matmul": "product", "write": "move"}  # a kernel's, where not its own name

# The command of the list that does what each of eager's does, by the operators and the
# shapes of the graph's nodes: for another build look at both again.
INTO = [0, 2, 1, 0, 3, 5, 5, 5, 5, 7, 6, 5, 8, 9, 11, 10, 12, 13, 13]
INTO += [14, 14, 14, 14, 16, 15, 14, 17, 18, 20, 19, 21, 22, 22]


def profiled(call):
    """The commands of the median of some runs: [operator, kernel, cores, when it ran
    and ended, us]."""
    runs = []
    for _ in range(STEPS):
        with komorebi_nn.profile() as p:
            call()
        rows = sorted(p.commands, key=lambda c: c.call)
        zero = min(c.ran for c in rows)
        times = [((c.ran - zero) * 1e6, (c.ended - zero) * 1e6) for c in rows]
        runs.append(
            [
                [c.operator, c.kernel, c.cores, round(a, 1), round(b, 1)]
                for c, (a, b) in zip(rows, times, strict=True)
            ]
        )
    runs.sort(key=lambda rows: max(row[4] for row in rows))
    return runs[STEPS // 2]


def host_us(call):
    """The least and the median time in which Python gives it, the card idle before."""
    spent = []
    for _ in range(TIMES):
        komorebi_nn.synchronize()
        began = time.perf_counter()
        out = call()
        spent.append((time.perf_counter() - began) * 1e6)
        del out
    spent.sort()
    return [round(spent[0], 2), round(spent[TIMES // 2], 2)]


def main(out):
    """Runs the block both ways and writes what was found."""
    torch.manual_seed(0)
    model, seen = DiT().to("tt").requires_grad_(False), []
    block = model.blocks[2]
    hook = block.register_forward_pre_hook(lambda _, args: seen.append(args))
    images = torch.rand(128, 3, 32, 32).to("tt")
    when, labels = torch.rand(128).to("tt"), torch.randint(0, 10, (128,)).to("tt")
    with torch.no_grad(), torch.autocast("tt", dtype=torch.bfloat16):
        model(images, when, labels)
        hook.remove()
        x, c = (v.clone() for v in seen[0])
        given = []
        fast = torch.compile(block)
        for _ in range(4):
            block(x, c)
            fast(x, c)
        found = {
            "inputs": [[str(v.dtype), list(v.shape)] for v in (x, c)],
            "eager": profiled(lambda: block(x, c)),
            "compiled": profiled(lambda: fast(x, c)),
        }
        runs = [r for r in gc.get_objects() if type(r) is compiled.Run]
        found["nodes"] = [
            [
                [str(m.node.target), m.commands, [str(s) for s in m.operands]]
                for s in run.stretches
                for m in s.made
            ]
            for run in runs
        ]
        found["host eager us"] = host_us(lambda: block(x, c))
        found["host compiled us"] = host_us(lambda: fast(x, c))
        owner = next(  # the graph, which keeps its runs
            o
            for o in gc.get_objects()
            if type(o).__module__ == compiled.__name__ and "runs" in vars(o)
        )
        give = type(owner)._give

        def timed(self, *args):
            began = time.perf_counter()
            done = give(self, *args)
            given.append((time.perf_counter() - began) * 1e6)
            return done

        type(owner)._give = timed
        host_us(lambda: fast(x, c))
        type(owner)._give = give
        given.sort()
        found["host list us"] = [round(given[0], 2), round(given[len(given) // 2], 2)]
        w = block.qkv.weight.bfloat16()
        y = x.bfloat16()
        torch.nn.functional.linear(y, w)
        found["host linear us"] = host_us(lambda: torch.nn.functional.linear(y, w))
    Path(out).write_text(json.dumps(found, indent=1))
    for name in ("eager", "compiled"):
        rows = found[name]
        print(name, len(rows), "commands", max(r[4] for r in rows), "us")
        for i, row in enumerate(rows):
            print(" ", i, *row)
    for run in found["nodes"]:
        print("a run")
        for row in run:
            print("  ", *row)
    for name, value in found.items():
        if name.startswith("host"):
            print(name, value)
    print("load", Path("/proc/loadavg").read_text().split()[0])
    komorebi_nn.close()


def write(out):
    """BLOCK and HOST_US of docs/images/measured.py."""
    found = json.loads(Path(out).read_text())
    if len(INTO) != len(found["eager"]) or max(INTO) + 1 != len(found["compiled"]):
        raise SystemExit("other commands than INTO was made for")
    text = "BLOCK = {\n"
    for name in ("eager", "compiled"):
        text += f'    "{name}": [\n'
        for i, (_, kernel, cores, ran, ended) in enumerate(found[name]):
            into = f", {INTO[i]}" if name == "eager" else ""
            family = FAMILY.get(kernel, kernel)
            text += f'        ("{family}", {cores}, {ran}, {ended}{into}),\n'
        text += "    ],\n"
    middle = {k: found[f"host {k} us"][1] for k in ("eager", "compiled", "list")}
    middle["linear"] = found["host linear us"][1]
    text += "}\nHOST_US = {\n"
    text += "".join(f'    "{k}": {v},\n' for k, v in middle.items()) + "}\n"
    page = REPO / "docs/images/measured.py"
    old = r"(?<=# graph begins\n).*?(?=# graph ends\n)"
    page.write_text(re.sub(old, lambda _: text, page.read_text(), flags=re.S))


if __name__ == "__main__":
    (write if sys.argv[2:] == ["write"] else main)(sys.argv[1])
