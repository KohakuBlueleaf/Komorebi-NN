"""What of a class of your own cannot be built (own.py), said before a card is opened,
a pretended one too: the class is lowered to its sources for a card that is described
here. Nothing is compiled, and it takes a second where an opening takes ten."""

import math
from types import SimpleNamespace

from komorebi import formats, layout
from komorebi.device.tensor import Tensor
from komorebi.dsl.compile.records import Refused, Unfit

GRID = (12, 10)  # a P150A's cores
# Of a core's L1, more than any session leaves: a class that is too large is refused
# where its room is known.
ROOM = 1400 << 10
PAGE = {"bfloat16": 2048, "float32": 4096}


def _nocs():
    words = [x + 1 | y + 2 << 16 for x, y in layout.core_order(GRID)]
    return layout.nocs(GRID, words, words, True)


class Described:
    """What a thread's make asks of a session."""

    run = island = device = graph = None
    grid, ranks = GRID, math.prod(GRID)
    nocs = staticmethod(_nocs)

    def l1(self):
        """(kernel buffer, bytes left for buffers) of a core."""
        return 0, ROOM

    def l1_rows(self, program, trace=0):
        """Nothing of the L1 is taken."""
        return []

    def l1_held(self):
        """Nothing of it is held."""
        return []

    def tensor(self, data, dtype, **given):
        """A table in the cores' memory."""
        return SimpleNamespace(address=0, free=lambda: None)


def _tensor(shape, dtype):
    padded = formats.padded_shape(shape, "tile")
    pages = math.prod(padded) // 1024
    buffer = SimpleNamespace(
        page_size=PAGE[dtype],
        aligned_page_size=PAGE[dtype],
        num_pages=pages,
        address=0,
        accessor_args=lambda: [2, PAGE[dtype]],
    )
    made = Tensor(buffer, padded, dtype, "tile")
    logical = formats.logical_shape(shape, "tile")
    if logical != padded:
        made.logical, made.padding, made.padding_by = logical, "dirty", "its maker"
    return made


def look(form, sides, constants, fidelity):
    """Raises Refused where `form`'s class cannot be built for the tensors `sides`
    {name: (shape, the name of its type)}. Whatever else goes wrong is not the class's:
    it is left to the build on the cards."""
    tensors = {name: _tensor(shape, dtype) for name, (shape, dtype) in sides.items()}
    given = {"form": "runtime", "log": lambda line: None, **tensors, **constants}
    try:
        if form.sizes or form.any_size is not None:  # a handler
            form.cls(nocs=_nocs(), l1=ROOM, **given)
        else:
            form.cls(Described(), fidelity=fidelity, ranks=Described.ranks, **given)
    except Unfit:
        return
    except Refused:
        raise
    except Exception:  # noqa: BLE001
        return
