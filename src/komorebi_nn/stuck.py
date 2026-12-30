"""Where the cores of a command that did not end wait, as words for its error."""

import re
import time

from komorebi.errors import KomorebiError, describe_core
from komorebi.session import state

ROLES = ("reader", "writer", "compute")
MOST = 4  # the different waits an error names
ENDED = "KMD_STATE_DONE"  # from this state on the dispatcher takes no command


def ranges(cores):
    """[0, 1, 2, 5] as `cores 0-2, 5`."""
    spans = []
    for core in sorted(cores):
        if spans and core == spans[-1][1] + 1:
            spans[-1][1] = core
        else:
            spans.append([core, core])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)
    return f"core{'s' if len(cores) > 1 else ''} {text}"


def waiting(core):
    """`core` with its live waits as give-ups, which a build names lines by."""
    live = core.get("live") or {}
    out = dict(core)
    for role in ROLES:
        now = live.get(role) or {}
        at_work = role != "compute" or now.get("sequence")  # else it waits for one
        if not out.get(role) and now.get("where") and at_work:
            out[role] = {"code": "deadline", "where": now["where"]}
    return out


def _grouped(texts):
    """`cores 0-7: what` of (core, what), the same `what` once, MOST at the most."""
    by = {}
    for core, text in texts:
        by.setdefault(text, []).append(core)
    named = [f"{ranges(cores)}: {text}" for text, cores in by.items()]
    more = [f"and {len(named) - MOST} other waits"] if len(named) > MOST else []
    return "; ".join(named[:MOST] + more)


def uneven(cores, built):
    """Which buffer of a class still held pages when its place was to be taken."""
    told = []
    for core in cores:
        for role in ROLES:
            gave = core.get(role) or {}
            if gave.get("where") != "programswitch" or gave.get("buffer") is None:
                continue
            number = gave["buffer"]
            line = next(
                (
                    line.strip()
                    for line in built.report
                    if (at := re.search(r"\(\w+, buffers ([\d, ]+)\)", line))
                    and str(number) in at[1].split(", ")
                ),
                f"buffer {number}",
            )
            told.append((core["core"], f"filled more often than freed: {line}"))
    return _grouped(told)


def told(cores, built=None):
    """What `cores` (state.inspect's or state.not_reported's) waited for; `built`: the
    build of their class, whose lines are named."""
    cores = [core for core in cores if core.get("read", True)]
    named = [(core, waiting(core)) for core in cores]
    named = [(core, said) for core, said in named if any(said[role] for role in ROLES)]
    known = [said for _, said in named]
    parts = []
    if known:
        texts = ((c["core"], describe_core(c).split(" ", 2)[2]) for c, _ in named)
        parts.append(_grouped(texts))
    if built is not None and known:
        lines = {}  # `core N CPU: handler, line L: waiting in TEXT`
        for core in known:
            for line in built.lines([core]):
                lines.setdefault(line.split(" ", 2)[2], []).append(core["core"])
        found = _grouped((core, text) for text, at in lines.items() for core in at)
        if found:
            parts.append(f"in the class: {found}")
        if found := uneven(known, built):
            parts.append(found)
    at = {core["core"] for core in known}
    if silent := [core["core"] for core in cores if core["core"] not in at]:
        parts.append(
            f"{ranges(silent)}: no wait of Komorebi's: the kernel runs on, or waits "
            "by itself"
        )
    return "; ".join(parts)


def late(run):
    """The cores of the last command `run` (one card's) gave up at a deadline that had
    not ended it, as its dispatcher read them then; None: it read none."""
    tag = getattr(run.port, "tag", None)
    seen = state.inspect(run.backend.inspect(run.cores)["block"], run.h, tag)
    if not seen["complete"] or seen["kind"] != "timeout":
        return None
    slot, sequence = seen["slot"], seen["sequence"]
    left = [
        core
        for core in seen["cores"]
        if not core.get("read", True) or core["reported"][slot] != sequence
    ]
    return sequence, left


def ending(run, seconds=2.0):
    """Waits until the dispatcher of `run` has ended, which tells its last command late
    just before."""
    until = time.monotonic() + seconds
    while not failed(run) and time.monotonic() < until:
        time.sleep(0.01)


def failed(run):
    """Whether the dispatcher of `run` (one card's) has ended by itself."""
    return not run.stopped and run.port.wait_ready(0.0) >= run.h[ENDED]


def after_stop(run, seen, built=None):
    """Why `run`, stopped since, had ended: its result, and where the cores waited that
    had not done its command: as read at the deadline (`seen`, late()'s), else as they
    left it."""
    try:
        result = run.result()
    except KomorebiError:  # the stop itself failed, before it read them
        result = None
    if result is None:
        return "a command was not done, and what its cores left could not be read"
    if result["error"] != run.h["KMD_ERROR_DEADLINE"]:
        return f"{result['error_name']} in {result['where_name']}"
    slot, sequence = result["slot"], result["sequence"]
    if seen is not None and seen[0] == sequence:
        cores = seen[1]
    else:
        cores = [
            core
            for core in run.state()
            if core["reported"][slot] != sequence
            and any(
                core[role]["sequence"] == sequence and core[role]["where"] != "next"
                for role in ROLES
                if core[role]  # `next`: it waited for a command
            )
        ]
    named = told(cores, built)
    return "a command was not done by its deadline and its cores did not leave it" + (
        f": {named}" if named else ""
    )
