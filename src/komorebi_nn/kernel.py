"""A class of your own in Komorebi as an operation on tensors of the device.

    class MatMul(km.Program):
        K = km.constant()
        x: km.Tensor
        w: km.Tensor
        y: km.Tensor

        @km.thread
        def tile(self, i, j):
            total = km.Held[km.fp32, 32, 32]()
            for k in range(self.K):
                total += self.x.tiles[i, k] @ self.w.tiles[k, j]
            self.y.tiles[i, j] = total

    matmul = komorebi_nn.kernel(
        MatMul,
        y=lambda x, w: (x.shape[0], w.shape[1]),
        K=lambda x, w: x.shape[1] // 32,
    )
    y = matmul(x, w)
"""

import threading

import komorebi as km
import torch
from komorebi.device.tensor import Tensor as Described

from komorebi_nn import _C

DTYPES = {torch.bfloat16: "bfloat16", torch.float32: "float32"}


class Example(km.Program):
    """Loaded with the device's kernels and never run: what it needs of them, a
    rectangle and casts, is what a class added later may need."""

    x: km.Tensor
    w: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        """A product of two tiles."""
        total = km.Held[km.fp32, 32, 32]()
        for k in range(2):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = total


def made(cls, session, own, **given):
    """`cls` made on `session` to take the place of the program `own` on its cores."""
    each = ("math_fidelity", "unpack_to_dest_mode")  # a class's own
    options = {k: v for k, v in own.compute.items() if k not in each}
    return cls(session, form="runtime", compute=options, **given)


def example(session, own):
    """The program of Example."""
    x, w, y = (session.empty((64, 64), "bfloat16", layout="tile") for _ in range(3))
    return made(Example, session, own, x=x, w=w, y=y).lowered


class _Pages:
    """The buffer of a tensor in the queue's memory: a class is planned for its shape,
    and given its address with every command."""

    address = 0

    def __init__(self, like, tiles):
        self.page_size, self.num_pages = like.page_size, tiles
        self.aligned_page_size = like.aligned_page_size
        self.size = tiles * like.page_size
        self.accessor_args = like.accessor_args


class _Planned:
    """A kernel's class made for some shapes: a program of the open run."""

    def __init__(self, cards, cls, tensors, constants, fidelity):
        session, run, own = cards.session, cards.run, cards.programs[0]
        described = {}
        for name, (shape, dtype) in tensors.items():
            tiles = shape.numel() // 1024
            like = cards.page_like(DTYPES[dtype])
            pages = _Pages(like, tiles)
            described[name] = Described(pages, shape, DTYPES[dtype], "tile")
        options = {} if fidelity is None else {"fidelity": fidelity}
        self.made = made(cls, session, own, **options, **described, **constants)
        run.addon(self.made.lowered)
        one = run.island(0) if hasattr(run, "island") else run
        everywhere = (0, session.graph.ranks)
        field, _, _, record = one._load_words(self.made.lowered, everywhere)
        back, _, _, own_record = one._load_words(own, everywhere)
        places = {id(tensor): -1 - i for i, tensor in enumerate(described.values())}
        given = [places.get(id(word), word) for word in self.made.arguments]
        handler, group, *_ = one._submit_words(
            self.made.handler,
            self.made.group,
            self.made.arguments,
            exclusive=False,
            result=False,
            queued=False,
            cluster=None,
            block=None,
            part=False,
        )
        self.own = (field, record, handler, group[1])
        self.device = (back, own_record, own.handlers["clear"])
        self.arguments = given


class Kernel:
    """What kernel() returns: call it with the class's tensors, in their order."""

    def __init__(self, cls, result, shape, dtype, fidelity, grad, constants):
        names = [n for n, t in cls.__annotations__.items() if t in (km.Tensor, "km.Tensor")]
        if result not in names:
            raise TypeError(f"{cls.__name__} has no tensor {result!r}, but {names}")
        self.cls, self.result, self.shape, self.dtype = cls, result, shape, dtype
        self.fidelity, self.grad, self.constants = fidelity, grad, constants
        self.names = [name for name in names if name != result]
        self._planned, self._cards = {}, None
        self._lock = threading.Lock()

    def __repr__(self):
        return f"kernel({self.cls.__name__}: {', '.join(self.names)} -> {self.result})"

    def __call__(self, *tensors):
        if len(tensors) != len(self.names):
            raise TypeError(f"{self!r} takes {len(self.names)} tensors")
        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            if self.grad is None:
                raise RuntimeError(
                    f"{self!r} has no gradient: give kernel(..., grad=function of the "
                    "result's gradient and the inputs), or call it in torch.no_grad()"
                )
            return _Differentiable.apply(self, *tensors)
        return self._run(tensors)

    def planned(self, *tensors):
        """The class made for tensors of these shapes; its .made.report() says how."""
        return self._plan(tensors)[0]

    def _plan(self, tensors):
        from komorebi_nn import device  # noqa: PLC0415

        dtype = self.dtype or tensors[0].dtype
        shape = torch.Size(self.shape(*tensors))
        constants = {
            name: value(*tensors) if callable(value) else value
            for name, value in self.constants.items()
        }
        sides = {n: (t.shape, t.dtype) for n, t in zip(self.names, tensors)}
        sides[self.result] = (shape, dtype)
        key = (tuple(sides.values()), tuple(constants.items()))
        with self._lock:
            if self._cards is not device._open:  # closed since: its programs are gone
                self._planned, self._cards = {}, device._open
            if key not in self._planned:
                self._check(sides)
                _C.synchronize()
                self._planned[key] = _Planned(
                    self._cards, self.cls, sides, constants, self.fidelity
                )
            return self._planned[key], shape, dtype

    def _check(self, sides):
        if self._cards is None:
            raise RuntimeError(f"{self!r} runs on a card: komorebi_nn has none open")
        if len(self._cards.session.cards) > 1:
            raise NotImplementedError(f"{self!r}: one card only for now")
        for name, (shape, dtype) in sides.items():
            if dtype not in DTYPES:
                raise TypeError(f"{self!r}: {name} is {dtype}; bfloat16 or float32")
            if len(shape) < 2 or shape[-1] % 32 or shape[-2] % 32:
                raise ValueError(
                    f"{self!r}: {name} is {list(shape)}: its last two dims are whole "
                    "tiles, multiples of 32"
                )

    def _run(self, tensors):
        planned, shape, dtype = self._plan(tensors)
        return _C.own(
            list(tensors),
            list(shape),
            dtype,
            planned.own,
            planned.device,
            planned.arguments,
        )


class _Differentiable(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, *tensors):
        ctx.op = op
        ctx.save_for_backward(*tensors)
        return op._run(tensors)

    @staticmethod
    def backward(ctx, gradient):
        grads = ctx.op.grad(gradient, *ctx.saved_tensors)
        return None, *(grads if isinstance(grads, tuple) else (grads,))


def kernel(cls, *, dtype=None, fidelity=None, grad=None, **given):
    """The class `cls`, a km.Program with a thread over tensors, as an operation.

    The one tensor named in `given` is the result, by a function of the inputs that
    gives its shape; the others are the inputs, in the class's order. The class's
    constants come by name too, as values or as functions of the inputs. `dtype`: the
    result's, the first input's when not given. `grad`: a function of the result's
    gradient and the inputs that gives each input's gradient (or None), in order.

    It is compiled at its first call with new shapes (seconds), and runs in the queue
    with every other operation of the device."""
    named = cls.__annotations__
    results = [name for name in given if name in named]
    if len(results) != 1 or not callable(given[results[0]]):
        raise TypeError(
            f"kernel({cls.__name__}): name its result once, by a function of the inputs "
            "that gives its shape: y=lambda x, w: (x.shape[0], w.shape[1])"
        )
    shape = given.pop(results[0])
    return Kernel(cls, results[0], shape, dtype, fidelity, grad, given)
