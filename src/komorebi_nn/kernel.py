"""A class of your own in Komorebi as an operation on tensors of the device."""

import komorebi as km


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
