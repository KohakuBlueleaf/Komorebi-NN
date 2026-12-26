"""Calls that scripts written for Kohaku-TT make and that need nothing special here:
they are accepted and run the ordinary way.
"""

import contextlib
import functools
from dataclasses import dataclass, replace

from komorebi_nn import _C


class Captured:
    """fn, called as it is: nothing has to be captured for speed."""

    def __init__(self, fn, *unused, **more):
        self.fn = fn

    def __call__(self, *inputs):
        """fn(*inputs)."""
        return self.fn(*inputs)

    def release(self):
        """Does nothing."""


def capture(fn, *example_inputs, warmup=3, copy_outputs=True, **more):
    """A callable that runs fn on whatever inputs, of whatever shapes, it is given."""
    return Captured(fn)


FIDELITIES = ("LoFi", "HiFi2", "HiFi3", "HiFi4")


@dataclass(frozen=True)
class Numerics:
    """The settings a call is made with. `fidelity`: how many phases multiply two bf16;
    HiFi2 leaves out the last bit of one factor. `strict`: also below the min_fidelity
    of a kernel(). `approx` is kept for scripts that set it: no kernel here has a
    rougher form."""

    fidelity: str = "HiFi2"
    approx: bool = False
    strict: bool = False


def current_numerics():
    """The calling thread's settings."""
    fidelity, approx, strict = _C.numerics()
    return Numerics(FIDELITIES[fidelity], approx, strict)


class numerics(contextlib.ContextDecorator):
    """A scope, with or as a decorator, whose calls are made with these settings; what
    is left out stays as it is around it. Each thread has its own scopes, and backward()
    inside one makes its gradients with it."""

    def __init__(self, fidelity=None, approx=None, strict=None, attention=None):
        if fidelity not in (None, *FIDELITIES):
            raise ValueError(f"fidelity is one of {FIDELITIES}, got {fidelity!r}")
        given = {"fidelity": fidelity, "approx": approx, "strict": strict}
        self.given = {name: value for name, value in given.items() if value is not None}

    def __enter__(self):
        now = replace(current_numerics(), **self.given)
        _C.numerics_push(FIDELITIES.index(now.fidelity), now.approx, now.strict)
        return now

    def __exit__(self, *error):
        _C.numerics_pop()


def numerics_for(module, **settings):
    """Runs `module`'s forward under numerics(**settings); returns a function that
    undoes it."""
    forward = module.forward

    @functools.wraps(forward)
    def scoped(*args, **kwargs):
        with numerics(**settings):
            return forward(*args, **kwargs)

    module.forward = scoped
    return lambda: module.__dict__.pop("forward", None)


class sdpa_kernel(contextlib.ContextDecorator):
    """Accepted: there is one attention kernel."""

    def __init__(self, *kernels):
        self.kernels = kernels

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return None


def as_it_is(graph, example_inputs, **options):
    """The torch.compile backend "tt": runs the traced module as it is."""
    return graph


def loaded():
    """What torch calls once it has imported this package for its device."""
