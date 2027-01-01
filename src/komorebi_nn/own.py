"""A class of your own in Komorebi as an operation on tensors of the device.

A thread says what one tile of the result is:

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
        K=lambda x, w: -(-x.shape[1] // 32),
    )
    y = matmul(x, w)

The tensors are of any size: K counts the tiles begun, and what the last ones hold past
the tensor's edge is kept out of the sum. A batch's matrices lie one after another, each
in tiles of its own, and i goes over the rows of tiles of all of them.

A handler says what each core does, by the tensors it is given: one build serves every
size. An int it takes is given by name, as K is above, and may differ at every call:

    class Gate(km.Program):
        @km.handler
        def gate(self, h: km.Tensor, g: km.Tensor, y: km.Tensor):
            mine = self.partition(y.pages)
            out = km.Stream(y[mine], write=True, block=4)
            for a, b in zip(km.Stream(h[mine], block=4), km.Stream(g[mine], block=4)):
                out.push(km.silu(a) * b)

    gate = komorebi_nn.kernel(Gate, y=lambda h, g: h.shape)
"""

import contextlib
import copy
import functools
import importlib
import inspect
import sys
import threading
from collections import OrderedDict

import komorebi as km
import torch
from komorebi.device import mock
from komorebi.dsl.compiler import handler_methods
from komorebi.dsl.front.front import TileFunction, constants_of
from komorebi.dsl.threads.regular.reader import tensors_of
from komorebi.program import several
from komorebi.program.addon.code import RoomError

from komorebi_nn import _C, own_refusals, own_sizes
from komorebi_nn.formula import Formula
from komorebi_nn.plain import FIDELITIES, current_numerics

DTYPES = {torch.bfloat16: "bfloat16", torch.float32: "float32"}
# Bytes of every bank for the programs of kernels: a Product's parts are 41 KB, and the
# commands' words name 42 programs beside the device's own (62 less its overlays' last).
RESERVE = 4 << 20
CALLS = 4096  # the shapes whose words a kernel keeps
# The device's fields in which one command leaves words for the next (Local).
LASTING = ("kFieldCells", "kFieldMail", "kFieldFlow", "kFieldLeftA")


class Example(km.Program):
    """Loaded with the device's kernels and never run: what it needs of them, a
    rectangle, casts and room for its code, is what a class added later may need. So it
    has some of all that a thread may have."""

    x: km.Tensor
    w: km.Tensor
    v: km.Tensor
    r: km.Tensor
    g: km.Tensor
    y: km.Tensor
    z: km.Tensor
    s: km.Tensor

    @km.thread
    def tile(self, i, j):
        """A tile of three results of two products."""
        up = km.Held[km.fp32, 32, 32]()
        gate = km.Held[km.fp32, 32, 32]()
        for k in range(2):
            up += self.x.tiles[i, k] @ self.w.tiles[k, j]
            gate += self.x.tiles[i, k] @ self.v.tiles[k, j]
        r = self.r.tiles[i, j]
        self.y.tiles[i, j] = r + up * km.silu(gate) * self.g.tiles[0, j].row()
        self.z.tiles[i, j] = km.sigmoid(gate) * up - r + self.x.tiles[i, 0].col()
        self.s.tiles[i, j] = up


def options(own):
    """The compute options a class takes from the program `own` of its cores."""
    each = ("math_fidelity", "unpack_to_dest_mode")  # a class's own
    return {k: v for k, v in own.compute.items() if k not in each}


def example(cards, own):
    """The program of Example, made on the first card."""
    tensors = {n: cards.described((64, 64), "bfloat16") for n in tensors_of(Example)}
    session = cards.session.island(0)
    made = Example(session, form="runtime", compute=options(own), **tensors)
    # now, not when Python collects it: a load wants the memory of all cards alike
    made.free()
    return made.lowered


def free_bytes(own):
    """The bytes that a class may take of a core's memory, where the fields of the
    device's program `own` lie, before the first of LASTING."""
    fields = sorted(own.buffers, key=lambda field: field.index)
    placed, _ = several.buffer_layout(several.program_cbs(fields), 0)
    return min(placed[field.index][0] for field in fields if field.name in LASTING)


class Threads:
    """A class with one thread over tensors: made for the shapes it is called with."""

    #: The names of ints given at each call; None: every name goes to the make.
    sizes = ()
    #: What says why a size is refused: nothing here, a thread takes any.
    any_size = None

    def __init__(self, cls):
        self.cls = cls
        self.tensors = tensors_of(cls)

    def fixed(self, sides):
        """What of the tensors' shapes a make is for."""
        return tuple(shape for shape, _ in sides.values())

    def make(self, session, cores, own, fidelity, tensors, constants):
        """The class on a card's `session`, on some of its first `cores` cores, in the
        place of the program `own`."""
        made = self.cls(
            session,
            form="runtime",
            compute=options(own),
            fidelity=fidelity,
            ranks=cores,
            **tensors,
            **constants,
        )
        places = {id(tensor): -1 - i for i, tensor in enumerate(tensors.values())}
        words = [places.get(id(word), word) for word in made.arguments]
        return Made(made.lowered, made.handler, None, lambda *_: words, made)


class Handler:
    """A class with one handler: made once for its tensors' types, and where it reads
    rows of tiles for their width; its ints are given at each call."""

    KINDS = ("tensor", "pages", "int", "float", "pattern")

    def __init__(self, cls, method):
        self.cls, self.name = cls, method.name
        parameters = inspect.signature(method.function).parameters
        kinds = {name: p.annotation for name, p in list(parameters.items())[1:]}
        self.tensors = [n for n, t in kinds.items() if t in (km.Tensor, "km.Tensor")]
        self.sizes = tuple(name for name in kinds if name not in self.tensors)
        self.wide = None  # the tensors made for one width: known once it is made
        self.any_size = functools.partial(own_sizes.of_handler, method)

    def fixed(self, sides):
        """What of the tensors' shapes a make is for."""
        if self.wide is None:
            return None
        return tuple(sides[name][0][-1] for name in self.wide)

    def make(self, session, cores, own, fidelity, tensors, constants):
        """The class on a card's `session`, on some of its first `cores` cores, in the
        place of the program `own`."""
        compute = options(own) | ({"math_fidelity": fidelity} if fidelity else {})
        program = self.cls(
            session=session,
            form="runtime",
            compute=compute,
            log=lambda line: None,
            **tensors,
            **constants,
        )
        # as this make left it: the class keeps one, of its last make
        method = copy.copy(getattr(self.cls, self.name))
        self.wide = tuple(method.widths)
        other = [name for name, kind in method.words if kind not in self.KINDS]
        if other:
            raise TypeError(
                f"{self.cls.__name__}.{self.name}: {', '.join(other)}: a kernel's "
                "handler takes tensors, numbers and a pattern"
            )
        places = {name: -1 - i for i, name in enumerate(tensors)}

        def words(tensors, sizes):
            """A call's words, -1 - k for the address of tensor k."""
            given = method.args(**tensors, **sizes)
            return [
                places[name] if kind == "tensor" else word
                for (name, kind), word in zip(method.words, given, strict=True)
            ]

        return Made(program, getattr(program, self.name), (0, cores), words, None)


class Made:
    """A class made for one card: its `program`, the `handler` that `group` runs (None:
    the cores the `thread` was laid on, known once it is added), and `words(tensors,
    sizes)`, a call's: -1 - k for the address of tensor k."""

    def __init__(self, program, handler, group, words, thread):
        self.program, self.handler, self._group = program, handler, group
        self.words, self.thread = words, thread

    @property
    def group(self):
        """(its first core, how many)"""
        return self._group or self.thread.group

    def report(self):
        """How the class was laid on the cores."""
        if self.thread is not None:
            return self.thread.report()
        return f"{self.program.name}: its handler on each of {self.group[1]} cores"

    def free(self):
        """Gives back what the make took of the cores' memory."""
        if self.thread is not None:
            self.thread.free()


def form_of(cls):
    """What says how `cls` is made and called: Threads or Handler."""
    methods = handler_methods(cls)
    if len(methods) > 1:
        names = ", ".join(method.name for method in methods)
        raise TypeError(f"{cls.__name__}: a kernel is one handler, not {names}")
    return Handler(cls, methods[0]) if methods else Threads(cls)


class Kept:
    """The programs of kernels in the open run, the least recently used first: when one
    more finds no room, they are taken out from that end."""

    def __init__(self):
        self.lock = threading.RLock()  # from a program's look-up to its call's queueing
        self.programs = OrderedDict()

    def used(self, planned):
        """`planned` is the last to go."""
        self.programs.move_to_end(id(planned))

    def fitted(self, run, step):
        """What `step` gives: a make, whose tables lie in the cores' memory, or an add,
        whose parts lie in the card's. The run's commands have all ended."""
        while True:
            try:
                return step()
            except (RoomError, km.L1RoomError) as error:
                if not self.programs:
                    raise RuntimeError(
                        "this kernel's program does not fit the memory kept for the "
                        "programs of kernels, with no other in it: use fewer or "
                        "simpler steps in its class, or close the device and open it "
                        f"again ({error})"
                    ) from error
            self._take_out(run, next(iter(self.programs.values())))

    def _take_out(self, run, planned):
        run.remove([made.program for made in planned.made])
        for made in planned.made:
            made.free()
        planned.live = False
        del self.programs[id(planned)]
        planned.kernel.pop(planned.key, None)


class _Planned:
    """A kernel's class made for some tensors, a program of the open run while `live`:
    number `key` in `kernel`, the kernel's own programs."""

    def __init__(self, cards, form, tensors, constants, fidelity, kernel):
        self.cards, self.kernel, self.key, self.live = cards, kernel, None, True
        run, own, graph = cards.run, cards.programs[0], cards.session.graph
        described = self.described(tensors)
        given = (own, fidelity, described, constants)
        self.made = []  # one a card: its own cores and tables, and all of the result
        try:
            for i, one in enumerate(cards.session.sessions):
                make = functools.partial(form.make, one, cards.workers(i), *given)
                self.made.append(cards.kept.fitted(run, make))
            programs = [made.program for made in self.made]
            cards.kept.fitted(run, functools.partial(run.addon, programs))
        except BaseException:
            for made in self.made:
                made.free()
            raise
        cards.kept.programs[id(self)] = self
        # what the queue sends a card, as numbers: the class's load, its command, the
        # device's load back, the command behind that where the class takes the place
        # of what it clears (0: none), and the one before the class's load
        self.commands, free = [], free_bytes(own)
        for i, made in enumerate(self.made):
            first, (at, cores) = graph.first(i), made.group
            card, everywhere = run.island(i), (first, cards.workers(i))
            load = card.command(made.program, everywhere, part=True)
            back = card.command(own, everywhere, part=True)
            clear = own.handlers["clear"] if made.program.added_bytes > free else 0
            self.commands.append(
                (
                    (load.program, load.words[0], int(made.handler), at + cores),
                    (back.program, back.words[0], clear, own.handlers["settle"]),
                )
            )

    def described(self, tensors):
        """The tensors as Komorebi's, of the memory the queue keeps."""
        return {
            name: self.cards.described(shape, DTYPES[dtype])
            for name, (shape, dtype) in tensors.items()
        }

    def call(self, tensors, sizes):
        """A call's commands a card, with their words for these shapes and sizes."""
        given = self.described(tensors)
        return [
            (*commands, made.words(given, sizes))
            for commands, made in zip(self.commands, self.made, strict=True)
        ]


@contextlib.contextmanager
def _held():
    """Every call done and those of other threads waiting: a program is added, and taken
    out, by commands of the session's own, which may not come between the queue's."""
    if mock.active():  # a prebuild has no queue
        yield
        return
    _C.hold(True)
    try:
        yield
    finally:
        _C.hold(False)


class Kernel:
    """What kernel() returns: call it with the class's inputs, in their order."""

    def __init__(self, form, shapes, dtype, fidelity, least, grad, given):
        self.form, self.shapes, self.dtype = form, shapes, dtype  # {result: its shape}
        self.fidelity, self.least, self.grad = fidelity, least, grad
        self.given = given  # the constants, and a handler's ints: form.sizes
        self.names = [name for name in form.tensors if name not in shapes]
        self._planned, self._calls, self._cards = {}, {}, None
        self._first = {}  # {a program's key: the tensors it was first made for}

    def __repr__(self):
        named = self.form.cls.__name__
        made = ", ".join(self.shapes)
        return f"kernel({named}: {', '.join(self.names)} -> {made})"

    def __call__(self, *tensors):
        """The kernel on these tensors, of the shapes it was made for."""
        if len(tensors) != len(self.names):
            raise TypeError(f"{self!r} takes {len(self.names)} tensors")
        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            if self.grad is None:
                raise RuntimeError(
                    f"{self!r} has no gradient: give kernel(..., grad=function of the "
                    "results' gradients and the inputs), or call it in torch.no_grad()"
                )
            return _Differentiable.apply(self, *tensors)
        return self._run(tensors)

    def build(self, *inputs):
        """Builds the class for inputs of these kinds, each a tensor or (shape, dtype),
        before it is called with such: seconds that a first call then does not take.
        Under `kmr prebuild`, before the script's first tensor on tt, off the card.

        What cannot be built is said before anything is opened. With
        KOMOREBI_NN_DEVICE=host that is all it does."""
        tensors = [
            (
                t
                if isinstance(t, torch.Tensor)
                else torch.empty(t[0], dtype=t[1], device="meta")
            )
            for t in inputs
        ]
        if len(tensors) != len(self.names):
            raise TypeError(f"{self!r} takes {len(self.names)} tensors")
        device = importlib.import_module("komorebi_nn.device")  # not the function
        if device._open is None and device._pretended is None:
            self._look(tensors)
        if mock.active():
            self._cards = device.pretended()
        elif not _C.cards():
            device.open_default()
        if mock.active() or device._open is not None:
            self.planned(*tensors)
        return self

    def _look(self, tensors):
        """Refuses what cannot be built for `tensors`, with nothing open."""
        given = {n: v(*tensors) if callable(v) else v for n, v in self.given.items()}
        constants = {n: v for n, v in given.items() if n not in self.form.sizes}
        sides = self._sides(tensors, [each(*tensors) for each in self.shapes.values()])
        self._check(sides)
        named = {
            n: (tuple(shape), DTYPES[dtype]) for n, (shape, dtype) in sides.items()
        }
        own_refusals.look(self.form, named, constants, self._phases())

    def _sides(self, tensors, shapes):
        """{name: (shape, dtype)} of the inputs, then the results, as the queue has
        them."""
        dtype = self.dtype or tensors[0].dtype
        sides = {
            n: (t.shape, t.dtype) for n, t in zip(self.names, tensors, strict=True)
        }
        return sides | {n: (s, dtype) for n, s in zip(self.shapes, shapes, strict=True)}

    def planned(self, *tensors):
        """The class made for tensors of these shapes, for each card: .made[0].report()
        says how."""
        with self._open().kept.lock:
            return self._plan(tensors)[0]

    def _open(self):
        """The open cards; the programs made for cards closed since are gone."""
        device = sys.modules["komorebi_nn.device"]  # not the function
        if device._open is not None and self._cards is device._open:
            return self._cards
        if mock.active() and self._cards is not None:
            return self._cards
        if device._open is None:
            raise RuntimeError(
                f"{self!r} runs on a card: komorebi_nn has none open. Without one, "
                "`kmr prebuild --cards 0 SCRIPT` compiles it where its build() stands "
                "before the first tensor on tt, and says what cannot run with its "
                "line; numbers come of its element by element functions alone, each "
                "as kernel(function)"
            )
        self._planned, self._calls, self._cards = {}, {}, device._open
        return self._cards

    def _phases(self):
        """The fidelity of a make: the kernel's own, else a thread's by numerics()."""
        if self.fidelity or isinstance(self.form, Handler):
            return self.fidelity
        now = current_numerics()
        if self.least is None or now.strict:
            return now.fidelity
        return max(now.fidelity, self.least, key=FIDELITIES.index)

    def _plan(self, tensors):
        """(their program, their call as _C.own takes it)"""
        shapes = tuple(torch.Size(each(*tensors)) for each in self.shapes.values())
        given = [v(*tensors) if callable(v) else v for v in self.given.values()]
        fidelity = self._phases()
        key = (*[(t.shape, t.dtype) for t in tensors], shapes, *given, fidelity)
        planned, call = self._calls.get(key, (None, None))
        if planned is None or not planned.live:
            named = dict(zip(self.given, given, strict=True))
            planned, call = self._made(tensors, shapes, named, fidelity)
            if len(self._calls) >= CALLS:
                self._calls.clear()
            self._calls[key] = planned, call
        self._cards.kept.used(planned)
        return planned, call

    def _made(self, tensors, shapes, given, fidelity):
        """_plan's for tensors and `given` numbers that are new, or whose program was
        taken out."""
        sizes = {n: v for n, v in given.items() if n in self.form.sizes}
        constants = {n: v for n, v in given.items() if n not in sizes}
        dtype = self.dtype or tensors[0].dtype
        sides = self._sides(tensors, shapes)

        def key():
            kinds = tuple(dtype for _, dtype in sides.values())
            return (kinds, self.form.fixed(sides), tuple(constants.items()), fidelity)

        self._check(sides)
        planned = self._planned.get(key())
        if planned is None:
            # a handler's sources hold the sizes of its make: one put back is made as
            # it was, whatever it is called with now, and nothing is compiled
            first = self._first.get(key(), sides)
            with _held():
                planned = _Planned(
                    self._cards, self.form, first, constants, fidelity, self._planned
                )
            planned.key = key()  # a handler's widths are known now
            self._first.setdefault(planned.key, first)
            self._planned[planned.key] = planned
        name = f"kernel({self.form.cls.__name__})"  # what an error calls it
        commands = planned.call(sides, sizes)
        return planned, _C.OwnCall(name, list(map(list, shapes)), dtype, commands)

    def _check(self, sides):
        for name, (_, dtype) in sides.items():
            if dtype not in DTYPES:
                raise TypeError(f"{self!r}: {name} is {dtype}; bfloat16 or float32")
        own_sizes.check(self, self.form, sides)

    def _run(self, tensors):
        with self._open().kept.lock:
            made = _C.own(self._plan(tensors)[1], tensors)
        return tuple(made) if len(made) > 1 else made[0]


class _Differentiable(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, *tensors):
        ctx.op = op
        ctx.save_for_backward(*tensors)
        return op._run(tensors)

    @staticmethod
    def backward(ctx, *gradients):
        grads = ctx.op.grad(*gradients, *ctx.saved_tensors)
        return None, *(grads if isinstance(grads, tuple) else (grads,))


def kernel(cls, *, dtype=None, fidelity=None, min_fidelity=None, grad=None, **given):
    """`cls` as an operation: a km.tile_function, a formula of elements, on tensors of
    any shape (formula.py; it takes `dtype` and `grad` alone, and `grad` may be a
    formula too: of the results' gradients and then the inputs); or a class, a
    km.Program with a thread over tensors or with one handler. Of a class:

    The tensors named in `given` are the results, each by a function of the inputs that
    gives its shape: of several a call gives a tuple, in the order they are named. The
    others are the inputs, in the class's order. The class's
    constants, and a handler's ints, come by name too, as values or as functions of the
    inputs. `dtype`: the results', the first input's when not given. `grad`: a function
    of the results' gradients and the inputs that gives each input's gradient (or None),
    in order. `fidelity`: its products' phases; not given, a thread's are those of
    numerics() at the call, and a handler's what its tile functions say.
    `min_fidelity`: a thread's least, where numerics() asks fewer and is not strict.

    It is compiled at its first call with new shapes, a handler with new types: seconds,
    which build() takes ahead. Then it runs in the queue with every other operation, on
    several cards whole on each. Some 45 such programs are kept at once; the one not
    used for longest makes room for the next, and comes back without compiling."""
    if isinstance(cls, TileFunction):
        return _formula(cls, dtype, grad, fidelity or min_fidelity, given)
    form = form_of(cls)
    shapes = {name: given.pop(name) for name in list(given) if name in form.tensors}
    inputs = len(form.tensors) - len(shapes)
    if not shapes or not inputs or not all(map(callable, shapes.values())):
        raise TypeError(
            f"kernel({cls.__name__}): name each result, by a function of the inputs "
            f"that gives its shape, of {', '.join(form.tensors)}: "
            "y=lambda x, w: (x.shape[0], w.shape[1])"
        )
    known = {*form.sizes, *constants_of(cls)}
    if other := [n for n in given if n not in known]:
        raise TypeError(
            f"kernel({cls.__name__}): it has no {', '.join(other)}"
            + (f", but {', '.join(sorted(known))}" if known else "")
        )
    if missing := [name for name in form.sizes if name not in given]:
        raise TypeError(
            f"kernel({cls.__name__}): give {', '.join(missing)}, as a value or as a "
            "function of the inputs"
        )
    for one in (fidelity, min_fidelity):
        if one not in (None, *FIDELITIES):
            raise ValueError(f"fidelity is one of {FIDELITIES}, got {one!r}")
    if min_fidelity and isinstance(form, Handler):
        raise TypeError(
            f"kernel({cls.__name__}): a handler's products say their own fidelity "
            "(km.tile_function(fidelity=...)), or give fidelity="
        )
    return Kernel(form, shapes, dtype, fidelity, min_fidelity, grad, given)


def _formula(function, dtype, grad, fidelity, given):
    if fidelity or given:
        named = ["fidelity"] if fidelity else list(given)
        raise TypeError(
            f"kernel({function.name}): a formula takes dtype= and grad= alone, not "
            f"{', '.join(named)}=: the results have the shape of the inputs"
        )
    return Formula(function, dtype, grad)
