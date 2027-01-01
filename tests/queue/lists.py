"""Whether the lists that compiled graphs keep are in order, asked of every list that is
recorded once watch() was called, as open_pretended() does. It knows whole tensors: that
only a part of one was written it does not see."""

from komorebi_nn import compiled

WINDOW = 32  # calls that are under way at once: queue/abi.h's KNQ_WINDOW
SEEN = {"lists": 0, "calls": 0}
LAST = []  # the graph and the stretch of it that the last list is of


def _waits(calls):
    """For each call, which of those before it are over when it begins: bit n - 1 for
    the n-th before it."""
    over = []
    for i, (*_, after) in enumerate(calls):
        bits = 0
        for n in after:
            bits |= 1 << (n - 1) | over[i - n] << n
        over.append(bits & ((1 << WINDOW) - 1))
    return lambda first, then: (
        then - first >= WINDOW or over[then] >> (then - first - 1) & 1
    )


def faults(listed):
    """What is out of order in a list, a line each. A call reads what the list is given
    or a call before it has written. Of two that touch one value, or one place, and one
    writes, the later waits; a place has a second value when the first is done with."""
    calls, values = listed.calls, listed.values
    found, waits = [], _waits(calls)
    told = [f"call {i} ({op})" for i, (op, *_) in enumerate(calls)]
    reads, writes = ([[] for _ in values] for _ in range(2))  # the calls, by value
    for i, (_, read, written, named, _) in enumerate(calls):
        for v in sorted(set(named) - {*read, *written}):
            found.append(f"{told[i]} has the address of {v} and does not say so")
        for v in sorted(set(read)):
            if not values[v][0] and not writes[v]:
                later = [told[k] for k in range(i, len(calls)) if v in calls[k][2]]
                makes = f"{later[0]} writes after it" if later else "no call writes"
                found.append(f"{told[i]} reads {v}, which {makes}")
            early = [k for k in writes[v][-WINDOW:] if not waits(k, i)]
            found += [f"{told[i]} reads {v} while {told[k]} writes" for k in early]
        for v in sorted(set(written)):
            before = {*reads[v][-WINDOW:], *writes[v][-WINDOW:]}
            early = [k for k in sorted(before) if not waits(k, i)]
            found += [f"{told[i]} writes {v} while {told[k]} runs" for k in early]
        for v in set(read):
            reads[v].append(i)
        for v in set(written):
            writes[v].append(i)
    touched = [sorted({*a, *b}) for a, b in zip(reads, writes, strict=True)]
    for card in range(max((len(at) for _, at in values), default=0)):
        lying = [
            (*at[card], v)
            for v, (_, at) in enumerate(values)
            if at and touched[v] and at[card][0] < at[card][1]
        ]
        lying.sort()
        for k, (_, end, v) in enumerate(lying):
            for begin, _, w in lying[k + 1 :]:
                if begin >= end:
                    break
                one, two = sorted((v, w), key=lambda u: touched[u][0])
                last, then = touched[one][-1], touched[two][0]
                open_ = [k for k in touched[one][-WINDOW:] if k < then]
                open_ = [k for k in open_ if not waits(k, then)]
                if last >= then:
                    found.append(
                        f"{told[then]} writes {two} over {one}, which {told[last]} "
                        "still reads"
                    )
                elif open_:
                    found.append(
                        f"{told[then]} writes {two} over {one} while {told[open_[-1]]} "
                        "runs"
                    )
    return found


def _written(graph, i):
    """The node whose value node `i` writes into, or None."""
    node = graph.nodes[i]
    schema = getattr(node.target, "_schema", None)
    if i in graph.dies or (schema is not None and schema.is_mutable):
        return graph.root[graph.place[node.args[0]]]
    return None


def turned_round(graph, stretch):
    """The calls of nodes that read a value before or after another writes into it, and
    come on the other side of that."""
    found, first, ops = [], stretch.nodes.start, [op for op, *_ in stretch.listed.calls]
    calls = {made.place: made.commands for made in stretch.made if made.commands}
    for i in stretch.nodes:
        into = _written(graph, i) if graph.nodes[i].op == "call_function" else None
        if into is None or i not in calls:
            continue
        for k in calls:
            reads = {graph.root[graph.place[n]] for n in graph.nodes[k].all_input_nodes}
            if k == i or k < first or into not in reads:
                continue
            read, written = max(calls[k]), max(calls[i])
            if (k < i and read > written) or (k > i and read < written):
                side = "older" if k < i else "newer"
                found.append(
                    f"call {read} ({ops[read]}) reads the {side} value of what call "
                    f"{written} ({ops[written]}) writes, on the wrong side of it"
                )
    return found


def watch():
    """Has every list be asked as it is made: one out of order is an AssertionError."""
    record = compiled.Graph._record
    if hasattr(record, "watched"):
        return

    def watched(graph, stretch, values):
        whole = record(graph, stretch, values)
        if stretch.listed is not None:
            SEEN["lists"] += 1
            SEEN["calls"] += stretch.listed.steps
            LAST[:] = graph, stretch
            found = faults(stretch.listed) + turned_round(graph, stretch)
            assert not found, "a list is out of order:\n" + "\n".join(found[:20])
        return whole

    watched.watched = True
    compiled.Graph._record = watched
