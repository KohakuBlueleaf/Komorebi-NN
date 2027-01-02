"""What becomes of calls that are held (docs/internals/queue.md, "Calls held") when a
script ends, raises, is interrupted, waits or closes the cards: each in a process of its
own, whose calls are all held.

    python tests/queue/held_ends.py [--only idle]

Exits 1 where one hangs, ends otherwise than it should or finds a wrong value."""

import argparse
import subprocess
import sys
import textwrap
import time

BEGIN = """
import itertools, os, signal, sys, threading, time
import torch, torch.nn.functional as F, komorebi_nn
from komorebi_nn import _C
card = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
komorebi_nn.mesh([card])
_C.hold_behind(0, 0)
make = torch.Generator().manual_seed(0)
x0 = torch.randn(8, 256, 256, generator=make)
w0 = torch.randn(256, 256, generator=make) / 16
def steps(x, w, count=12):
    made = []
    for _ in range(count):
        x = F.gelu(F.linear(x, w)) + x * 0.5
        made.append(x)
    return made
right = steps(x0, w0)
x, w = x0.to("tt"), w0.to("tt")
for _ in range(4):
    last = steps(x, w)
def held():
    return dict(_C.kept_calls())["held"]
def holds(made):
    for got, true in zip(made, right):
        assert float((got.cpu() - true).abs().max() / true.abs().max()) < 0.02
holds(last)
assert held() > 50, "nothing is held"
last = steps(x, w)
"""

# name: (the script behind BEGIN, the code it ends with, what it says at last)
ENDS = {
    "ends": ("", 0, ""),
    "exits": ("sys.exit(3)", 3, ""),
    "raises": ("raise ValueError('mine')", 1, "ValueError: mine"),
    "raises on the cards": ("x + torch.zeros(7, 3, device='tt')", 1, "RuntimeError"),
    "drops": ("del last, x, w", 0, ""),
    "idle": ("time.sleep(3); holds(last)", 0, ""),
    "idle and ends": ("time.sleep(3)", 0, ""),
    "a child ends first": (
        """
        if (child := os.fork()) == 0:
            os._exit(0)
        assert os.waitpid(child, 0)[1] == 0
        holds(last)
        """,
        0,
        "",
    ),
    "closes": (
        """
        komorebi_nn.close()
        komorebi_nn.mesh([card])
        x, w = x0.to("tt"), w0.to("tt")
        for _ in range(4):
            holds(steps(x, w))
        """,
        0,
        "",
    ),
    "a thread ends": (
        """
        made = []
        one = threading.Thread(target=lambda: made.extend(steps(x, w)))
        one.start(), one.join()
        holds(last), holds(made)
        """,
        0,
        "",
    ),
    "a daemon thread is left": (
        """
        def run():
            while True:
                steps(x, w)
        threading.Thread(target=run, daemon=True).start()
        time.sleep(0.5)
        """,
        0,
        "",
    ),
    "interrupted": (
        """
        def run():
            for _ in itertools.count():
                steps(x, w)
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        run()
        """,
        -2,
        "KeyboardInterrupt",
    ),
    # what was made before the interrupt is right, and so is what comes after it
    "interrupted often": (
        """
        big, caught = x0.repeat(8, 1, 1).to("tt"), 0
        def run(made, turn):
            y = x
            signal.setitimer(signal.ITIMER_REAL, 2e-5 * (turn % 60 + 1))
            for _ in range(12):
                F.linear(big, w)
                y = F.gelu(F.linear(y, w)) + y * 0.5
                made.append(y)
                if turn % 3 == 0:
                    made[-1].sum().item()
            time.sleep(2e-3)
        for turn in range(300):
            made = []
            try:  # around a call: a loop's own jump back is in no try of Python 3.13
                run(made, turn)
            except KeyboardInterrupt:
                caught += 1
            holds(made)
        assert caught == 300, caught
        """,
        0,
        "",
    ),
}
# An alarm is as a Ctrl-C, and may come at any time.
ALARM = "signal.signal(signal.SIGALRM, signal.default_int_handler)\n"


def ended(name, seconds=100):
    """What is wrong with this end; None: nothing."""
    script, code, said = ENDS[name]
    begun = time.monotonic()
    try:
        run = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", BEGIN + ALARM + textwrap.dedent(script)],
            capture_output=True,
            text=True,
            timeout=seconds,
        )
    except subprocess.TimeoutExpired as late:
        return f"hangs: {(late.stderr or b'').decode()[-600:]}"
    last = [line for line in run.stderr.splitlines() if line.strip()][-12:]
    print(f"{name}: {run.returncode} after {time.monotonic() - begun:.0f} s", flush=True)
    codes = (code, 130) if code == -2 else (code,)
    if run.returncode not in codes or said not in run.stderr:
        return f"ended {run.returncode}, not {code}:\n    " + "\n    ".join(last)
    return None


def main():
    ask = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ask.add_argument("--only", default="", help="the ends whose names have this")
    ask.add_argument("--part", default="1/1", help="K/N: every N-th end")
    asked = ask.parse_args()
    wrong, (part, parts) = 0, (int(n) for n in asked.part.split("/"))
    for name in list(ENDS)[part - 1 :: parts]:
        if asked.only in name and (problem := ended(name)):
            print(f"WRONG {name}: {problem}")
            wrong += 1
    print(f"{wrong} of {len(ENDS)} ends wrong")
    return wrong != 0


if __name__ == "__main__":
    sys.exit(main())
