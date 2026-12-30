"""What each core's five CPUs and two units do in one command: the share of its time the
matrix and the vector unit work, and what each CPU waits for. One card:

    python docs/measure/cores.py CASE..     (names of CASES; none: all)

The kernels are built with NN_WATCH (src/komorebi_nn/kernels/common/watch.hpp), of which
the ordinary build has nothing; `kmr prebuild --cards 0` before it builds them off the
card. Printed for a core that ends in the middle and for the last one to end, as shares
of the command's time; a mover's parts wait side by side, so each has its own list.

This shows one command by itself. A core has one set of counters, so here math begins no
command before mover B has ended the last, and between calls in a row is time that the
ordinary build does not take. What calls do to one another stands.py shows: it logs when
each CPU works and waits, has no counters, and lets commands overlap as they do
unwatched."""

import sys

import numpy as np
import torch
import torch.nn.functional as F

import komorebi_nn
from komorebi_nn import session
from komorebi_nn.kernels.kernels import Kernels

MAILBOX, MAILBOX_WORDS = 96, 3360  # tt-metal's words of a Blackhole core
MARK, WORDS, MHZ = 0x4E4E5700, 512, 1350  # watch.hpp's
CPUS = ["mover A", "mover B", "unpack", "math", "pack"]
SLOTS = {
    4: "token",
    5: "room",
    6: "reads",
    7: "writes",
    8: "a",
    9: "b",
    10: "units",
    11: "before",
}
WHY = ["done", "compute", "arrival", "place", "turn", "dram", "sends"]


class Watched(
    Kernels,
    compute={"enable_trisc2_rvv": "if_present", "fp32_dest_acc_en": True},
    defines={"NN_WATCH": 1},
):
    """Kernels, each core noting what it does."""


def tensor(*shape, scale=1.0):
    """Random bf16 on the card."""
    return (torch.randn(*shape, dtype=torch.bfloat16) * scale).to("tt")


def linear(rows, channels, outputs, bias=True):
    """A linear of 2 x rows x channels."""
    x = tensor(2, rows, channels)
    w, b = tensor(outputs, channels, scale=channels**-0.5), tensor(outputs)
    return lambda: F.linear(x, w, b if bias else None)


def attention(heads, rows, keys):
    """An attention of 2 x heads, 64 wide."""
    q, k, v = (tensor(2, n, heads * 64) for n in (rows, keys, keys))
    q, k, v = (x.view(2, -1, heads, 64).transpose(1, 2) for x in (q, k, v))
    return lambda: F.scaled_dot_product_attention(q, k, v)


def attention_backward(batch, heads, tokens, causal=False, dropout=0.0):
    """The gradients of an attention of batch x heads over tokens x 64."""
    q, k, v = (
        tensor(batch, tokens, heads * 64)
        .view(batch, tokens, heads, 64)
        .transpose(1, 2)
        .detach()
        .requires_grad_()
        for _ in range(3)
    )
    with torch.enable_grad():
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, dropout_p=dropout
        )
    g = tensor(*out.shape, scale=tokens**-0.5)

    def call():
        with torch.enable_grad():
            return torch.autograd.grad(out, (q, k, v), g, retain_graph=True)

    return call


def embedding(count, columns, rows=32000):
    """`count` rows looked up in a table."""
    table, at = tensor(rows, columns), torch.randint(0, rows, (count,)).to("tt")
    return lambda: F.embedding(at, table)


def gather(rows, columns, dim):
    """An element of its own for every place, along a dim of a matrix."""
    x = tensor(rows, columns)
    at = torch.randint(0, x.shape[dim], (rows, columns)).to("tt")
    return lambda: x.gather(dim, at)


def convolution(channels, outputs, size):
    """A 3 x 3 convolution of 2 images, channels last."""
    image = tensor(2, 4, size, size).to(memory_format=torch.channels_last)
    x = F.conv2d(image, tensor(channels, 4, 3, 3), padding=1)
    w = tensor(outputs, channels, 3, 3, scale=(9 * channels) ** -0.5)
    b = tensor(outputs)
    return lambda: F.conv2d(x, w, b, padding=1)


def pooling(size, side, step, average=False):
    """A pooling of 320 x size x size, side x side at each step."""
    x = torch.randn(1, 320, size, size, dtype=torch.bfloat16)
    x = x.to("tt", memory_format=torch.channels_last)
    pool = F.avg_pool2d if average else F.max_pool2d
    return lambda: pool(x, side, step, side // 3)


def resizing(size, mode):
    """320 x size x size made twice as high and wide."""
    x = torch.randn(1, 320, size, size, dtype=torch.bfloat16)
    x = x.to("tt", memory_format=torch.channels_last)
    return lambda: F.interpolate(x, scale_factor=2, mode=mode)


def elementwise(function, rows, channels):
    """A function of two tensors of 2 x rows x channels."""
    x, y = tensor(2, rows, channels), tensor(2, rows, channels)
    return lambda: function(x, y)


def norm(rows, channels):
    """A layer norm of 2 x rows x channels."""
    x, w, b = tensor(2, rows, channels), tensor(channels), tensor(channels)
    return lambda: F.layer_norm(x, (channels,), w, b)


def softmax(rows, columns, dtype=torch.bfloat16):
    """A softmax of 8 matrices over their columns."""
    x = torch.randn(8, rows, columns, device="tt", dtype=dtype)
    return lambda: x.softmax(-1)


def norm_backward(rows, channels):
    """The gradients of `norm`: x's, the weight's and the bias'."""
    x, w, b = tensor(2, rows, channels), tensor(channels), tensor(channels)
    g = tensor(2, rows, channels)
    _, mean, rstd = torch.native_layer_norm(x, (channels,), w, b, 1e-5)
    return lambda: torch.ops.aten.native_layer_norm_backward(
        g, x, (channels,), mean, rstd, w, b, (True, True, True)
    )


def groups(channels, size):
    """A group norm of 2 images, as a convolution leaves them."""
    x = tensor(2, size * size, channels).transpose(1, 2)
    x = x.reshape(2, channels, size, size)
    w, b = tensor(channels), tensor(channels)
    return lambda: F.group_norm(x, 32, w, b)


CASES = {  # an SDXL U-Net's commonest commands at 1024 x 1024
    "up-1280": lambda: linear(1024, 1280, 10240),
    "down-1280": lambda: linear(1024, 5120, 1280),
    "square-1280": lambda: linear(1024, 1280, 1280, bias=False),
    "up-640": lambda: linear(4096, 640, 5120),
    "down-640": lambda: linear(4096, 2560, 640),
    "square-640": lambda: linear(4096, 640, 640, bias=False),
    "text-1280": lambda: linear(77, 2048, 1280, bias=False),
    "attention-1024": lambda: attention(20, 1024, 1024),
    "attention-4096": lambda: attention(10, 4096, 4096),
    "attention-text": lambda: attention(20, 1024, 77),
    "backward-256": lambda: attention_backward(2, 8, 256),
    "backward-language": lambda: attention_backward(64, 4, 256, True, 0.1),
    "backward-diffusion": lambda: attention_backward(128, 4, 256),
    "gelu": lambda: elementwise(lambda x, _: F.gelu(x), 1024, 5120),
    "silu": lambda: elementwise(lambda x, _: F.silu(x), 1024, 5120),
    "gelu-backward": lambda: elementwise(torch.ops.aten.gelu_backward, 1024, 5120),
    "silu-backward": lambda: elementwise(torch.ops.aten.silu_backward, 1024, 5120),
    "mul": lambda: elementwise(torch.mul, 1024, 5120),
    "add": lambda: elementwise(torch.add, 1024, 1280),
    "norm": lambda: norm(1024, 1280),
    "norm-640": lambda: norm(4096, 640),
    "softmax": lambda: softmax(1024, 1024),
    "norm-backward": lambda: norm_backward(1024, 1280),
    "norm-backward-640": lambda: norm_backward(4096, 640),
    "groups-320": lambda: groups(320, 128),
    "groups-1280": lambda: groups(1280, 32),
    "embedding": lambda: embedding(4096, 1024),
    "gather-rows": lambda: gather(2048, 1280, 1),
    "gather-columns": lambda: gather(2048, 1280, 0),
    "conv-1280": lambda: convolution(1280, 1280, 32),
    "conv-640": lambda: convolution(640, 640, 64),
    "conv-320": lambda: convolution(320, 320, 128),
    "largest-2": lambda: pooling(256, 2, 2),
    "largest-3": lambda: pooling(256, 3, 2),
    "average-2": lambda: pooling(256, 2, 2, average=True),
    "nearest-2": lambda: resizing(256, "nearest"),
    "bilinear-2": lambda: resizing(256, "bilinear"),
}


class Notes:
    """Reads every core's notes from its L1."""

    def __init__(self, opened):
        """`opened`: the session.Cards of the device."""
        card = opened.run.island(0).backend.card
        self.read = lambda *args: np.asarray(
            card.module.read_l1(card.device, *args), np.uint32
        )
        self.write = lambda *args: card.module.write_l1(card.device, *args)
        self.columns, self.rows = opened.session.island(0).nocs().grid
        self.at = None

    def find(self):
        """Where the notes begin: the last word of a CPU's is its mark."""
        if self.at is None:
            words = self.read(0, 0, MAILBOX, MAILBOX_WORDS)
            last = int(np.flatnonzero(words == MARK)[0])
            self.at = MAILBOX + 4 * (last + 1 - WORDS)

    def clear(self):
        """Forgets when every CPU began and ended, once a command has run: the notes
        hold the clock's low word, which goes round every 3 s, so an old command's can
        look later than the last one's."""
        self.find()
        for y in range(self.rows):
            for x in range(self.columns):
                for cpu in range(5):
                    self.write(x, y, self.at + 4 * WORDS * cpu, [0, 0])

    def __call__(self):
        """The words [core][CPU][word]."""
        self.find()
        cores = [
            self.read(x, y, self.at, 5 * WORDS).reshape(5, WORDS)
            for y in range(self.rows)
            for x in range(self.columns)
        ]
        return np.stack(cores).astype(np.int64)


def shares(words, whole):
    """The shares of `words`, by name, that are at least a hundredth."""
    return " ".join(f"{n} {c / whole:.2f}" for n, c in words if c > 0.01 * whole)


def tell(name, notes):
    """Prints a command's shares."""
    # the cores of the last command: the others' notes are of one before it
    last = notes[:, 1, 1] >= notes[:, 1, 0].max()
    begun = notes[last][:, :, 0].min()
    whole = notes[:, :, 1].max() - begun
    working = last & (notes[:, 1, 1] - notes[:, 1, 0] > 0.05 * whole)
    if not working.any():
        print(f"{name}: its kernels keep no notes")
        return
    cores, notes = np.flatnonzero(working), notes[working]
    ends = notes[:, 1, 1] - begun
    order = np.argsort(ends)
    matrix, vector = (notes[:, 1, 64 + i].mean() / whole for i in range(2))
    least, middle, most = (e / MHZ for e in (ends.min(), np.median(ends), ends.max()))
    print(
        f"{name}: {whole / MHZ:.1f} us on {len(cores)} cores, which end at {least:.1f} "
        f"to {most:.1f} (median {middle:.1f}); matrix unit {matrix:.2f}, vector unit "
        f"{vector:.2f} of the time"
    )
    for which, i in (("middle", order[len(order) // 2]), ("last", order[-1])):
        units = notes[i, 1, 64:]
        print(
            f"  {which} core {cores[i]}: matrix unit {units[0] / whole:.2f}, "
            f"vector unit {units[1] / whole:.2f}"
        )
        for cpu, words in zip(CPUS, notes[i], strict=True):
            line = shares([(n, words[s]) for s, n in SLOTS.items()], whole)
            for part in range(4):
                waits = words[16 + 8 * part :][:8]
                if waits.any():
                    line += " | " + shares(zip(WHY, waits, strict=False), whole)
            print(f"    {cpu:8} {(words[1] - words[0]) / whole:.2f}  {line}")


def main():
    """Runs the cases named."""
    session.kernels_for = lambda cards: Watched  # what session.families(opened) makes
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    torch.zeros(1, device="tt")  # opens the card
    notes = Notes(sys.modules["komorebi_nn.device"]._open)
    names = [a for a in sys.argv[1:] if a != "--fast"]
    for name in names or CASES:
        call = CASES[name]()
        for turn in range(3):
            komorebi_nn.synchronize()
            if turn == 2:
                notes.clear()
            out = call()
            komorebi_nn.synchronize()
            del out
        tell(name, notes())
    komorebi_nn.close()


if __name__ == "__main__":
    main()
