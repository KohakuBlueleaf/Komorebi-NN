"""Calls that scripts written for Kohaku-TT make and that need nothing special here:
they are accepted and run the ordinary way.
"""

import contextlib
import functools
from dataclasses import dataclass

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


@dataclass(frozen=True)
class Numerics:
    """The settings of the products: "LoFi" is the fast one, the others are exact."""

    fidelity: str = "HiFi4"
    approx: bool = False


def current_numerics():
    """The settings in force."""
    return Numerics("LoFi", True) if _C.fast() else Numerics()


class numerics(contextlib.ContextDecorator):
    """A scope whose products are cheaper and less exact with fidelity="LoFi" or
    approx=True, and full precision otherwise. It holds for the whole process."""

    def __init__(self, fidelity=None, approx=None, strict=None, attention=None):
        if fidelity not in (None, "LoFi", "HiFi2", "HiFi3", "HiFi4"):
            raise ValueError(
                f"fidelity is LoFi, HiFi2, HiFi3 or HiFi4, got {fidelity!r}"
            )
        self.fast = None
        if fidelity is not None or approx is not None:
            self.fast = fidelity == "LoFi" or (fidelity is None and bool(approx))
        self.before = []

    def __enter__(self):
        self.before.append(_C.fast())
        if self.fast is not None:
            _C.set_fast(self.fast)
        return current_numerics()

    def __exit__(self, *error):
        _C.set_fast(self.before.pop())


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
