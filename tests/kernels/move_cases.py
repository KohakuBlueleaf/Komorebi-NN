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
    """A concat of large pieces, each beginning anywhere in a page: of matrices laid flat,
    or along the rows or the columns of matrices."""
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


def drawn(rng, memory, most):
    dtype = str(rng.choice(list(DTYPES)))
    kind = str(rng.choice(["move", "move", "write", "concat", "pieces", "gather"]))
    if kind == "pieces":
        return pieces_of(rng, memory, dtype)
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
