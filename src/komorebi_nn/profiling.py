"""Where the cards' time goes: komorebi_nn.profile()."""

import json
import re
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from torch.nn.modules.module import (
    register_module_forward_hook,
    register_module_forward_pre_hook,
)

from komorebi_nn import _C

WHERE = {"operator": 0, "kernel": 1}


class Command(NamedTuple):
    """What a card ran for a call, in seconds from the profile's first one: when the
    card had it, when it could start, when it ran and when it was done."""

    operator: str
    kernel: str
    call: int
    card: int
    first_core: int
    cores: int
    came: float
    started: float
    ran: float
    ended: float


class Crossing(NamedTuple):
    """A tensor that crossed between the cards. `kind`: a weight or a value was gathered
    on every card, or moved to another split, or values were summed, a term a card.
    `bytes`: over the links, both ways. `seconds`: of its exchange, by its bytes where
    several crossed in one; 0 on the host device."""

    module: str
    operator: str
    kind: str
    bytes: int
    seconds: float


class _Modules:
    """Tells the library which module runs, while it is entered."""

    def __init__(self):
        self.names, self.numbers, self.before = [], {}, threading.local()

    def _number(self, module):
        if (
            id(module) not in self.numbers
        ):  # an outermost one: all it holds by its names
            for name, inner in module.named_modules():
                if id(inner) not in self.numbers:
                    self.numbers[id(inner)] = len(self.names)
                    self.names.append(name or type(inner).__name__)
        return self.numbers[id(module)]

    def __enter__(self):
        def enter(module, _):
            if not hasattr(self.before, "all"):
                self.before.all = []
            self.before.all.append(_C.enter_module(self._number(module)))

        def leave(*_):
            if getattr(self.before, "all", None):
                _C.enter_module(self.before.all.pop())

        self.hooks = [
            register_module_forward_pre_hook(enter),
            register_module_forward_hook(leave, always_call=True),
        ]
        return self

    def __exit__(self, *_):
        for hook in self.hooks:
            hook.remove()


class Profile:
    """What the cards did while it was entered. `commands` holds every command of every
    card, `seconds` the time from the first call to the end of the last, `crossed` every
    tensor that crossed between the cards."""

    def __init__(self, steps=1):
        self.steps, self.commands, self.seconds = steps, [], 0.0
        self.crossed, self._modules = [], None

    def __enter__(self):
        _C.synchronize()
        self._timed = _C.kind() != "host" or _C.cards() < 2
        if self._timed:  # the host device counts what crosses, and has no times
            _C.time(True)
        if _C.cards() > 1:
            _C.note_crossings(True)
            self._modules = _Modules().__enter__()
        self._began = time.perf_counter()
        return self

    def __exit__(self, *_):
        _C.synchronize()
        self.seconds = time.perf_counter() - self._began
        rows = _C.time(False) if self._timed else []
        if self._modules is not None:
            self._modules.__exit__()
            self._read_crossings(_C.note_crossings(False), rows)
        rows = [row[:9] for row in rows]
        origins = {}  # each card has a clock of its own
        for *_, card, _, _, came, _, _ in rows:
            origins[card] = min(came, origins.get(card, came))
        free = {card: np.zeros(256) for card in origins}  # when each core is
        for row in sorted(rows, key=lambda row: row[7]):
            operator, kernel, call, card, first, cores = row[:6]
            came, started, ended = (at - origins[card] for at in row[6:])
            mine = free[card][first : first + cores]
            ran = min(max(started, float(mine.max())), ended)  # after those before it
            mine[:] = ended
            operator = (operator or kernel).split(".")[0]
            place = (call, card, first, cores)
            self.commands.append(
                Command(operator, kernel, *place, came, started, ran, ended)
            )

    def _read_crossings(self, crossings, rows):
        spans, whole = {}, {}
        for *_, card, _, _, _, started, ended, exchange in rows:
            if exchange:
                first, last = spans.get((exchange, card), (started, ended))
                spans[exchange, card] = min(first, started), max(last, ended)
        seconds = {}
        for (exchange, _), (first, last) in spans.items():
            seconds[exchange] = max(seconds.get(exchange, 0.0), last - first)
        for exchange, *_, size in crossings:
            whole[exchange] = whole.get(exchange, 0) + size
        for exchange, operator, kind, weight, module, size in crossings:
            name = self._modules.names[module] if module >= 0 else "outside all modules"
            spent = seconds.get(exchange, 0.0) * size / max(whole[exchange], 1)
            kind = f"weight {kind}" if weight and kind != "summed" else kind
            self.crossed.append(Crossing(name, operator or "", kind, size, spent))

    def crossings(self, rows=20, fold=False):
        """What crossed between the cards, by module and kind, the most bytes first, for
        a step. `fold`: the modules whose names differ only in numbers as one. `rows`:
        how many lines before the rest is summed up."""
        if not self.crossed:
            return "nothing crossed between the cards"
        sums = {}
        for c in self.crossed:
            module = re.sub(r"\d+", "*", c.module) if fold else c.module
            row = sums.setdefault((module, c.operator, c.kind), [0, 0, 0.0])
            for k, n in enumerate((1, c.bytes, c.seconds)):
                row[k] += n / self.steps
        order = sorted(sums, key=lambda key: -sums[key][1])
        lines = [(*key, *sums[key]) for key in order[:rows]]
        if rest := order[rows:]:
            total = (sum(sums[key][k] for key in rest) for k in range(3))
            lines.append((f"{len(rest)} others", "", "", *total))
        total = [sum(row[k] for row in sums.values()) for k in range(3)]
        heads = "module", "operator", "what"
        wide = [max(len(line[k]) for line in [heads, *lines]) + 2 for k in range(3)]
        text = [
            f"{total[1] / 1e6:.4g} MB crossed between the cards"
            f"{' a step' if self.steps > 1 else ''}, in {1e3 * total[2]:.2f} ms"
        ]
        head = "".join(f"{name:<{n}}" for name, n in zip(heads, wide, strict=True))
        text.append(f"{head}{'times':>7}{'MB':>10}{'ms':>9}")
        for *names, count, size, spent in lines:
            row = "".join(f"{name:<{n}}" for name, n in zip(names, wide, strict=True))
            text.append(f"{row}{count:7.4g}{size / 1e6:10.3f}{1e3 * spent:9.3f}")
        return "\n".join(text)

    def cards(self):
        """The cards that ran something."""
        return sorted({command.card for command in self.commands})

    def shares(self, card):
        """(commands of `card`, the seconds of each, idle for the program, idle between
        calls). Where several run at once each has an equal part of the time, so that
        all of it adds up to the time from the first to the last."""
        mine = [c for c in self.commands if c.card == card]
        came, ran, ended = (
            np.array([getattr(c, name) for c in mine])
            for name in ("came", "ran", "ended")
        )
        edges = np.unique(np.concatenate([[0.0], ran, ended]))
        first, last = np.searchsorted(edges, ran), np.searchsorted(edges, ended)
        running = np.zeros(len(edges), np.int64)
        np.add.at(running, first, 1)
        np.add.at(running, last, -1)
        running = np.cumsum(running)[:-1]
        spans = np.diff(edges)
        each = np.where(running > 0, spans / np.maximum(running, 1), 0.0)
        until = np.concatenate([[0.0], np.cumsum(each)])
        # an idle span ends where a command starts: did the card have it before?
        have = np.full(len(edges), np.inf)
        np.minimum.at(have, first, came)
        late = np.clip(have[1:] - edges[:-1], 0.0, spans)
        idle = running == 0
        return (
            mine,
            until[last] - until[first],
            float(late[idle].sum()),
            float((spans - late)[idle].sum()),
        )

    def table(self, by="operator", rows=20):
        """The time of each card by `by`, "operator" or "kernel", the largest first, in
        ms a step. `rows`: how many lines before the rest is summed up."""
        if by not in WHERE:
            raise ValueError(f"by is {by!r}: write operator or kernel")
        cards = self.cards()
        if not cards:
            return "the cards ran nothing"
        scale, sums, counts = 1e3 / self.steps, {}, {}
        ends = {"idle: no call given yet": [], "idle: between calls": []}
        for at, card in enumerate(cards):
            mine, seconds, late, between = self.shares(card)
            for command, spent in zip(mine, seconds, strict=True):
                name = command[WHERE[by]]
                sums.setdefault(name, [0.0] * len(cards))[at] += spent * scale
                counts[name] = counts.get(name, 0) + 1 / self.steps / len(cards)
            for name, idle in zip(ends, (late, between), strict=True):
                ends[name].append(idle * scale)
        wall = self.seconds * scale
        order = sorted(sums, key=lambda name: -max(sums[name]))
        lines = [(name, counts[name], sums[name]) for name in order[:rows]]
        if rest := order[rows:]:
            total = [sum(sums[name][i] for name in rest) for i in range(len(cards))]
            count = sum(counts[name] for name in rest)
            lines.append((f"{len(rest)} others", count, total))
        lines += [(name, None, idle) for name, idle in ends.items()]
        wide = max(len(name) for name, *_ in lines)
        steps = f", a step of {self.steps}" if self.steps > 1 else ""
        text = [f"{wall:.2f} ms{steps}, on {len(cards)} card{'s'[: len(cards) - 1]}"]
        head = "".join(f"{f'card {card}, ms':>13}{'%':>6}" for card in cards)
        text.append(f"{by:<{wide}}{'commands':>10}{head}")
        for name, count, spent in lines:
            number = "" if count is None else f"{count:.4g}"
            cells = "".join(f"{ms:13.2f}{100 * ms / wall:6.1f}" for ms in spent)
            text.append(f"{name:<{wide}}{number:>10}{cells}")
        return "\n".join(text)

    def __str__(self):
        return self.table()

    def save(self, path):
        """Writes every command as a trace that ui.perfetto.dev and chrome://tracing
        draw: a process for each card, a row for each first core."""
        events = [
            {
                "name": c.operator,
                "cat": c.kernel,
                "ph": "X",
                "pid": c.card,
                "tid": c.first_core,
                "ts": c.ran * 1e6,
                "dur": (c.ended - c.ran) * 1e6,
                "args": {"call": c.call, "kernel": c.kernel, "cores": c.cores},
            }
            for c in self.commands
        ]
        events += [
            {"name": "process_name", "ph": "M", "pid": c, "args": {"name": f"card {c}"}}
            for c in self.cards()
        ]
        Path(path).write_text(json.dumps({"traceEvents": events}))


def profile(steps=1):
    """What the cards do inside `with komorebi_nn.profile() as p:`; print(p) shows the
    time by operator, p.table("kernel") by kernel, p.save("trace.json") writes a trace,
    and on several cards p.crossings() what crossed between them, by module.
    `steps`: how many the block runs, for the table's times to be one step's."""
    return Profile(steps)
