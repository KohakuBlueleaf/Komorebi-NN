"""Where the cards' time goes: komorebi_nn.profile()."""

import json
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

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


class Profile:
    """What the cards did while it was entered. `commands` holds every command of every
    card, `seconds` the time from the first call to the end of the last."""

    def __init__(self, steps=1):
        self.steps, self.commands, self.seconds = steps, [], 0.0

    def __enter__(self):
        _C.synchronize()
        _C.time(True)
        self._began = time.perf_counter()
        return self

    def __exit__(self, *_):
        _C.synchronize()
        self.seconds = time.perf_counter() - self._began
        rows = _C.time(False)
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
    time by operator, p.table("kernel") by kernel, p.save("trace.json") writes a trace.
    `steps`: how many the block runs, for the table's times to be one step's."""
    return Profile(steps)
