"""Random moves for the tests: views, writes through views, concats and gathers of any
rank, layout and dtype, with what numpy says they give."""

import numpy as np
from card import DTYPES, WORDS, Tensor

SIZES = [0, 1, 1, 2, 3, 5, 7, 16, 17, 31, 32, 33, 40, 64, 70, 100]


def shape_of(rng, rank, most):
    """A shape of `rank` sizes, small and odd ones often, of at most `most` elements and
    most / 64 matrices (each a tile or more)."""
    while True:
        shape = [
            int(rng.choice(SIZES[1:] if rng.random() < 0.97 else SIZES))
            for _ in range(rank)
        ]
        sizes = np.maximum(shape, 1)
        if np.prod(sizes) <= most and np.prod(sizes[:-2]) <= most // 64:
            return shape


def values_of(rng, dtype, shape):
    info = np.dtype(WORDS[dtype])
    raw = rng.integers(0, 256, int(np.prod(shape)) * info.itemsize, np.uint8)
    return raw.view(info).reshape(shape)


def view_of(rng, shape):
    """A random chain of slices, flips, transposes, splits of a size, expands, reshapes,
    diagonals and windows."""
    base = np.arange(int(np.prod(shape, dtype=np.int64)), dtype=np.int64).reshape(shape)
    view = base
    for _ in range(rng.integers(0, 4)):
        kind = rng.integers(0, 8)
        rank = view.ndim
        if kind == 0 and rank:  # a slice with a step of either sign
            d = rng.integers(rank)
            n = view.shape[d]
            a, b = sorted(rng.integers(0, n + 1, 2).tolist())
            if a == b and n:
                a, b = 0, n
            step = int(rng.choice([1, 1, 1, 2, 3, 16, 32]))
            cut = [slice(None)] * rank
            cut[d] = slice(a, b, step)
            view = view[tuple(cut)]
            if rng.random() < 0.3:
                view = np.flip(view, d)
        elif kind == 1 and rank > 1:
            view = view.transpose(rng.permutation(rank))
        elif kind == 2 and rank and rank < 6:  # a size split in two
            d = rng.integers(rank)
            n = view.shape[d]
            parts = [k for k in (2, 4, 8, 32) if n and n % k == 0]
            if parts:
                k = int(rng.choice(parts))
                step = view.strides[d]
                view = np.lib.stride_tricks.as_strided(
                    view,
                    (*view.shape[:d], k, n // k, *view.shape[d + 1 :]),
                    (*view.strides[:d], step * (n // k), step, *view.strides[d + 1 :]),
                )
        elif kind == 3 and rank < 6:  # a new dim, one element read many times
            d = rng.integers(rank + 1)
            view = np.expand_dims(view, d)
            sizes = list(view.shape)
            sizes[d] = int(rng.choice([1, 2, 5, 33]))
            if np.prod(sizes, dtype=np.int64) < 60000:
                view = np.broadcast_to(view, sizes)
        elif kind == 4 and rank > 1:  # one index of a dim
            d = rng.integers(rank)
            if view.shape[d]:
                view = view[(slice(None),) * d + (int(rng.integers(view.shape[d])),)]
        elif kind == 5 and rank and view.flags.c_contiguous and view.size:
            view = view.reshape(factors(rng, view.size))
        elif kind == 6 and rank > 1:
            a, b = rng.choice(rank, 2, replace=False)
            view = np.diagonal(view, int(rng.integers(-3, 4)), int(a), int(b))
        elif kind == 7 and 0 < rank < 6 and view.size:
            d = int(rng.integers(rank))
            size = int(rng.integers(1, min(view.shape[d], 5) + 1))
            if view.size * size < 60000:
                view = np.lib.stride_tricks.sliding_window_view(view, size, d)
    offset = int(view.flat[0]) if view.size else 0
    return base, view, [s // 8 for s in view.strides], offset


def factors(rng, count):
    """A random shape of `count` elements."""
    shape = []
    while count > 1 and len(shape) < 5:
        parts = [k for k in range(2, min(count, 100) + 1) if count % k == 0]
        if not parts:
            break
        shape.append(int(rng.choice(parts)))
        count //= shape[-1]
    shape.append(count)
    return [shape[i] for i in rng.permutation(len(shape))]


def once(view):
    """Whether no element is in the view twice."""
    flat = view.reshape(-1)
    return np.unique(flat).size == flat.size


class Case:
    """A call's words, the tensor it writes and the values that should hold."""

    def __init__(self, plan, words, more, out, want, told):
        self.plan, self.words, self.more = plan, words, more
        self.out, self.want, self.told = out, want, told


def tensor(rng, memory, dtype, shape):
    return Tensor(memory, dtype, shape, bool(rng.integers(2)))


def case_of(rng, memory, most=60000):
    """A random case; None: its tensors do not fit what is left of the memory."""
    try:
        return drawn(rng, memory, most)
    except MemoryError:
        return None


def pieces_of(rng, memory, dtype):
    """A concat of large pieces, each beginning anywhere in a page: of matrices laid
    flat, or along the rows or the columns of matrices."""
    sides = [1, 5, 31, 32, 40, 46, 64, 96, 100]
    flat, count = rng.random() < 0.5, int(rng.integers(2, 5))
    dim = 0 if flat else int(rng.integers(1, 3))
    shape = [int(rng.integers(1, 4)), *map(int, rng.choice(sides, 2))]
    words, parts = [], []
    for _ in range(count):
        shape[dim if dim else 1] = int(rng.choice(sides))
        values = values_of(rng, dtype, shape)
        part = values.reshape(-1) if flat else values
        source = tensor(rng, memory, dtype, shape).store(values)
        strides = [int(np.prod(part.shape[i + 1 :])) for i in range(part.ndim)]
        words += source.words(part.shape, strides, 0)
        parts.append(part)
    want = np.concatenate(parts, dim)
    out = tensor(rng, memory, dtype, want.shape)
    told = f"pieces {dtype} {out.tiles:d} dim {dim} {[p.shape for p in parts]}"
    return Case("nn_plan_concat", words + out.words(), (count, dim), out, want, told)


LAID = [2, 3, 5, 7, 8, 9, 14, 16, 17, 20, 25, 32, 33, 46, 50, 64, 77]


def laid(rng, sizes):
    """How a tensor of `sizes` lies as products, splits and permutes leave it: its dims
    in any order, neighbours as one matrix' rows or columns, the storage all of it or
    more. The storage's shape, the view's strides and offset."""
    rank = len(sizes)
    order = [int(d) for d in rng.permutation(rank)]
    stored, offset = list(sizes), 0
    if rng.random() < 0.3:
        d = int(rng.integers(rank))
        pieces = int(rng.integers(2, 4))
        stored[d] *= pieces
        offset = int(rng.integers(pieces)) * sizes[d]
    strides, step = [0] * rank, 1
    for at in reversed(order):
        strides[at], step = step, step * stored[at]
    offset *= strides[d] if stored != list(sizes) else 0
    rows, columns = sorted(rng.choice(range(rank), 2, replace=False).tolist())
    parts = order[:rows], order[rows:columns], order[columns:]
    shape = [int(np.prod([stored[d] for d in part])) for part in parts]
    return shape, strides, offset


def moved(rng, memory, dtype, tiles, sizes, source, target):
    """The move of `sizes` from one view as `laid` gives it to another."""
    (stored, strides, offset), (shape, steps, begin) = source, target
    values, old = values_of(rng, dtype, stored), values_of(rng, dtype, shape)
    a = Tensor(memory, dtype, stored, bool(tiles[0])).store(values)
    b = Tensor(memory, dtype, shape, bool(tiles[1])).store(old)
    index = np.indices(sizes).reshape(len(sizes), -1)
    want = old.copy().reshape(-1)
    want[begin + np.array(steps) @ index] = values.reshape(-1)[
        offset + np.array(strides) @ index
    ]
    words = a.words(sizes, strides, offset) + b.words(sizes, steps, begin)
    told = f"laid {dtype} {a.tiles:d}{b.tiles:d} {sizes} {source} -> {target}"
    return Case("nn_plan_move", words, (), b, want.reshape(shape), told)


def laid_out(rng, memory, dtype):
    """A move between two such views, of a size that about fills the kernel's tables."""
    while True:
        sizes = [int(n) for n in rng.choice(LAID, int(rng.integers(3, 6)))]
        if 10000 <= np.prod(sizes) <= 30000:
            break
    tiles = rng.random(2) < 0.85
    return moved(rng, memory, dtype, tiles, sizes, laid(rng, sizes), laid(rng, sizes))


def whole_pages(rng, memory, dtype):
    """A move whose pages are pages of its source: dims of whole tiles in another order,
    cut, repeated, or side by side with others of other sizes, the last ones cut short.
    """
    tiles, rank = bool(rng.random() < 0.8), int(rng.integers(2, 5))
    unit = [1] * (rank - 2) + ([32, 32] if tiles else [1, 1024])
    counts = [int(rng.integers(1, 6)) for _ in range(rank)]
    shape = [n * u for n, u in zip(counts, unit, strict=True)]
    dim, kind = (
        int(rng.integers(rank)),
        str(rng.choice(["cat", "cut", "again", "turn", "pad"])),
    )
    if kind == "cat":
        parts, words = [], []
        for i in range(count := int(rng.integers(1, 18))):
            shape[dim] = int(rng.integers(1, 4)) * unit[dim]
            if i == count - 1 and tiles and rng.random() < 0.5:
                shape[dim] = max(1, shape[dim] - int(rng.integers(32)) % unit[dim])
            parts.append(values_of(rng, dtype, shape))
            words += Tensor(memory, dtype, shape, tiles).store(parts[-1]).words()
        want = np.concatenate(parts, dim)
        out = Tensor(memory, dtype, want.shape, tiles)
        told = f"whole {dtype} {tiles:d} cat {dim} of {[p.shape for p in parts]}"
        return Case(
            "nn_plan_concat", words + out.words(), (count, dim), out, want, told
        )
    values = values_of(rng, dtype, shape)
    source = Tensor(memory, dtype, shape, tiles).store(values)
    if kind == "pad" and tiles:
        before, behind = rng.integers(0, 3, (2, rank)) * unit * (rng.random(rank) < 0.6)
        value = values_of(rng, dtype, [1])
        want = np.full(before + shape + behind, value[0])
        want[tuple(map(slice, before, before + shape))] = values
        out = Tensor(memory, dtype, want.shape, tiles)
        words = source.words() + out.words() + [int(n) for n in before]
        word = int(np.resize(value, 4 // value.itemsize).view(np.uint32)[0])
        told = f"whole {dtype} {tiles:d} pad {shape} by {before} and {behind}"
        return Case("nn_plan_pad", words, (word,), out, want, told)
    places = np.arange(values.size, dtype=np.int64).reshape(shape)
    if kind == "cut":
        for d in range(rank):
            first = int(rng.integers(counts[d]))
            last = int(rng.integers(first, counts[d])) + 1
            cut = [slice(None)] * rank
            cut[d] = slice(first * unit[d], last * unit[d])
            places = places[tuple(cut)]
    elif kind in ("again", "pad"):
        places = np.expand_dims(places, dim)
        times = [1] * (rank + 1)
        times[dim] = int(rng.choice([2, 3, 4, 40]))
        places = np.broadcast_to(places, np.maximum(places.shape, times))
    else:  # a dim of tiles split into tiles' groups, and those in any order
        at = rank - 2
        groups = places.reshape(
            [*counts[:-2], counts[-2], unit[-2], counts[-1], unit[-1]]
        )
        order = [int(d) for d in rng.permutation([*range(at), at, at + 2])]
        places = groups.transpose([*order, at + 1, at + 3])
    want = values.reshape(-1)[places]
    if rng.random() < 0.5 and kind != "again":  # through a view of a larger target
        old = values_of(rng, dtype, [2, *places.shape])
        out = Tensor(memory, dtype, old.shape, tiles).store(old)
        steps = [int(np.prod(places.shape[i + 1 :])) for i in range(places.ndim)]
        to, full = out.words(places.shape, steps, places.size), old.copy()
        full[1] = want
    else:
        shapes = [places.shape]
        if kind == "again":  # as torch's repeat, one dim of two
            joined = list(places.shape)
            joined[dim : dim + 2] = [joined[dim] * joined[dim + 1]]
            shapes.append(joined)
        out = Tensor(memory, dtype, shapes[-1], tiles)
        steps = [int(np.prod(places.shape[i + 1 :])) for i in range(places.ndim)]
        to, full = out.words(places.shape, steps, 0), want.reshape(shapes[-1])
    strides = [s // 8 for s in places.strides]
    words = source.words(places.shape, strides, int(places.flat[0])) + to
    told = f"whole {dtype} {tiles:d} {kind} {shape} -> {places.shape} {strides}"
    return Case("nn_plan_move", words, (), out, full, told)


def image_of_a_product(memory):
    """Two images of 32 channels, 7 x 46, stored as a product's rows, channels last:
    2,239 runs, more than the kernel's table holds."""
    rng, sizes = np.random.default_rng(0), [2, 7, 46, 32]
    source = [448, 46], [224 * 46, 46, 1, 7 * 46], 0
    target = [2, 322, 32], [322 * 32, 46 * 32, 32, 1], 0
    return moved(rng, memory, "bf16", (True, True), sizes, source, target)


def drawn(rng, memory, most):
    dtype = str(rng.choice(list(DTYPES)))
    kinds = ["move", "move", "write", "concat", "pieces", "gather", "laid", "whole"]
    kind = str(rng.choice(kinds))
    if kind == "pieces":
        return pieces_of(rng, memory, dtype)
    if kind == "laid":
        return laid_out(rng, memory, dtype)
    if kind == "whole":
        return whole_pages(rng, memory, dtype)
    rank = int(rng.integers(0, 7))
    shape = shape_of(rng, rank, most)
    values = values_of(rng, dtype, shape)
    if kind == "move":
        source = tensor(rng, memory, dtype, shape).store(values)
        _, view, strides, offset = view_of(rng, shape)
        out = tensor(rng, memory, dtype, view.shape)
        words = source.words(view.shape, strides, offset) + out.words()
        want = values.reshape(-1)[view]
        told = f"{shape} -> {view.shape} {strides} {offset}"
        layouts = f"{source.tiles:d}{out.tiles:d}"
        return Case(
            "nn_plan_move", words, (), out, want, f"move {dtype} {layouts} {told}"
        )
    if kind == "write":
        target = tensor(rng, memory, dtype, shape).store(values)
        _, view, strides, offset = view_of(rng, shape)
        if not once(view):
            return drawn(rng, memory, most)
        new = values_of(rng, dtype, view.shape)
        source = tensor(rng, memory, dtype, view.shape).store(new)
        words = source.words() + target.words(view.shape, strides, offset)
        want = values.copy().reshape(-1)
        want[view] = new
        told = f"{view.shape} {strides} {offset} of {shape}"
        layouts = f"{source.tiles:d}{target.tiles:d}"
        want = want.reshape(shape)
        return Case(
            "nn_plan_move", words, (), target, want, f"write {dtype} {layouts} {told}"
        )
    rank = max(rank, 1)
    shape = shape_of(rng, rank, most // 8)
    dim = int(rng.integers(rank))
    if kind == "concat":
        words, parts = [], []
        for _ in range(rng.integers(1, 5)):
            sizes = list(shape)
            sizes[dim] = int(rng.choice(SIZES[:12]))
            part = values_of(rng, dtype, sizes)
            words += tensor(rng, memory, dtype, sizes).store(part).words()
            parts.append(part)
        want = np.concatenate(parts, dim)
        out = tensor(rng, memory, dtype, want.shape)
        told = f"concat {dtype} dim {dim} {[p.shape for p in parts]}"
        return Case(
            "nn_plan_concat", words + out.words(), (len(parts), dim), out, want, told
        )
    if shape[dim] == 0:
        shape[dim] = 3
    values = values_of(rng, dtype, shape)
    source = tensor(rng, memory, dtype, shape).store(values)
    sizes = list(shape)
    sizes[dim] = int(rng.choice(SIZES[1:12]))
    held = [n if rng.integers(2) or d == dim else 1 for d, n in enumerate(sizes)]
    index = rng.integers(0, shape[dim], held).astype(np.int32)
    picks = tensor(rng, memory, "i32", held).store(index)
    out = tensor(rng, memory, dtype, sizes)
    want = np.take_along_axis(
        values, np.broadcast_to(index, sizes).astype(np.int64), dim
    )
    layouts = f"{source.tiles:d}{picks.tiles:d}{out.tiles:d}"
    told = f"gather {dtype} {layouts} dim {dim} {shape} by {held}"
    words = source.words() + picks.words() + out.words()
    return Case("nn_plan_gather", words, (dim,), out, want, told)
