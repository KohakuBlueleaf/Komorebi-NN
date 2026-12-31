"""Whether two trees give a card the same commands for whole models: a change that
should leave the plans alone is seen here without a card, in every kernel they use.

    PYTHONPATH=OLD/src python tests/queue/same_commands.py record old.pkl
    PYTHONPATH=NEW/src python tests/queue/same_commands.py record new.pkl
    python tests/queue/same_commands.py compare old.pkl new.pkl

The models of models_in_torch.py, forward and backward, on one pretended card, each word
of each command but its running number. Ends with 1 when one differs. It does not see
the tables that a plan keeps in the card's memory (a convolution's rows), nor what the
kernels do."""

import argparse
import collections
import pickle
import sys
from pathlib import Path

LINE = 16  # words of a line of the queue; the first of every four is its number
NUMBER, WAITS = 1, 14  # of a command's words: how many commands came before it


def record(names, file):
    """Writes the models' commands, by model: the kernel and the words of each."""
    import models_in_torch as models  # noqa: PLC0415
    import pretended  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from komorebi_nn import session  # noqa: PLC0415

    lines, real = [], pretended.STORE

    def spy(store):
        def seen(window, first, words, count):
            lines.extend(words[LINE * i : LINE * (i + 1)] for i in range(count))
            store(window, first, words, count)

        return real(seen)

    pretended.STORE = spy
    pretended.open_pretended()
    batch, found = models.batches(), {}
    for name in names or models.MODELS:
        lines.clear()
        models.backward(name, batch)
        torch.tt.synchronize()
        found[name] = commands(lines, session.KERNELS)
        print(f"{name}: {len(found[name])} commands", flush=True)
    Path(file).write_bytes(pickle.dumps(found))


def commands(lines, kernels):
    """The lines as (kernel, words) of each command."""
    made, at = [], 0
    while at < len(lines):
        many = max(lines[at][1] >> 8 & 0xFF, 1)
        words = [w for line in lines[at : at + many] for w in line]
        number = words[6] & 0xFF
        known = 0 < number <= len(kernels)
        kernel = str(kernels[number - 1]) if known else f"handler {number}"
        made.append((kernel, [w for i, w in enumerate(words) if i % 4]))
        at += many
    return made


def unnumbered(command):
    """The command without its number, and the one that it waits for as told from it."""
    kernel, words = command
    number, waits = words[NUMBER], words[WAITS]
    words = list(words)
    words[NUMBER], words[WAITS] = 0, waits and waits - number
    return kernel, words


def compare(old, new, most):
    """Prints the commands that differ, `most` of each model; returns how many do."""
    a, b = (pickle.loads(Path(file).read_bytes()) for file in (old, new))
    if a.keys() != b.keys():
        sys.exit(f"not the same models: {list(a)} and {list(b)}")
    wrong = 0
    for name in a:
        ours, theirs = (map(unnumbered, found[name]) for found in (a, b))
        pairs = list(zip(ours, theirs, strict=False))
        other = [i for i, (x, y) in enumerate(pairs) if x != y]
        more = abs(len(a[name]) - len(b[name]))
        kinds = dict(collections.Counter(pairs[i][0][0] for i in other))
        print(f"{name}: {len(other)} of {len(pairs)} commands differ {kinds or ''}")
        if more:
            print(f"  {len(a[name])} commands and {len(b[name])}")
        for i in other[:most]:
            (kind, x), (now, y) = pairs[i]
            words = [
                f"{k}: {p:#x} {q:#x}"
                for k, (p, q) in enumerate(zip(x, y, strict=False))
                if p != q
            ]
            to = f" > {now}" if now != kind else ""
            size = f", {len(x)} and {len(y)} words" if len(x) != len(y) else ""
            print(f"  {i} {kind}{to}{size}; " + ", ".join(words[:8]))
        wrong += len(other) + more
    return wrong


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    does = parser.add_subparsers(dest="does", required=True)
    one = does.add_parser("record")
    one.add_argument("file")
    one.add_argument("--models", nargs="*", help="all of models_in_torch.py")
    two = does.add_parser("compare")
    two.add_argument("old")
    two.add_argument("new")
    two.add_argument("--most", type=int, default=8, help="listed of each model")
    args = parser.parse_args()
    if args.does == "record":
        record(args.models, args.file)
    else:
        sys.exit(compare(args.old, args.new, args.most) != 0)


if __name__ == "__main__":
    main()
