"""Every number the figures show. Each names its row in docs/measured.md."""

# The command for `self.qkv(x)` in examples/diffusion.py as the planner gives it for 128
# and for 160 images, printed by docs/measure/words.cpp: its words, which of them
# differ, and the two plans: tile rows and columns of the result, the cells the cores
# are cut in and each one's cores (across, down), a core's block (tile rows, tile
# columns, channel tiles at a time), blocks down, chunks of a and of b held; where each
# lies in the arena, bytes; the first DRAM bank of each cell's chunks in turn.
# PLANNING_US: what the plan takes the host the first time and when it is asked again.
WORDS = 106
WORDS_THAT_DIFFER = [
    5,
    23,
    36,
    47,
    73,
    81,
    83,
    84,
    86,
    90,
    91,
    93,
    94,
    95,
    96,
    98,
    99,
    100,
    101,
    102,
]
PLANS = [
    {
        "rows": 1024,
        "columns": 24,
        "cells": 4,
        "cell": (3, 10),
        "block": (9, 8, 2),
        "down": 3,
        "slots": (3, 3),
        "memory": [
            ("sums", 0),
            ("out", 294912),
            ("bias", 442368),
            ("stage a", 458752),
            ("stage b", 532480),
            ("a", 598016),
            ("b", 708608),
            ("end", 806912),
        ],
        "banks": [
            (
                0,
                2,
                4,
                6,
            ),
            (
                2,
                4,
                6,
                0,
            ),
            (
                4,
                6,
                0,
                2,
            ),
            (
                6,
                0,
                2,
                4,
            ),
        ],
    },
    {
        "rows": 1280,
        "columns": 24,
        "cells": 3,
        "cell": (4, 10),
        "block": (11, 6, 2),
        "down": 4,
        "slots": (4, 4),
        "memory": [
            ("sums", 0),
            ("out", 270336),
            ("bias", 405504),
            ("stage a", 417792),
            ("stage b", 507904),
            ("a", 532480),
            ("b", 712704),
            ("end", 811008),
        ],
        "banks": [
            (
                0,
                2,
                4,
                6,
            ),
            (
                2,
                4,
                6,
                0,
            ),
            (
                4,
                6,
                0,
                2,
            ),
        ],
    },
]
PLANNING_US = (4451, 0.9)
# The same call in the recorded step (timeline.py), medians of 36, us: from the call
# before it to this one on the host; its kernel, 128 images.
CALL_US = (20.3, 248)
# One call that does nothing, on one core (docs/internals/queue.md), us: a line of the
# list, the thread from an event to its next submit, the submit, the launch, the end.
QUEUE_US = {"line": 0.25, "next": 0.74, "submit": 0.52, "launch": 1.45, "end": 1.46}
# A core's memory in bytes, from the report of a build: all of it, what is left for
# buffers, the buffers, and of them the arena each command lays out itself.
CORE_MEMORY = (1572864, 1400864, 853856, 819200)

# One training step of examples/diffusion.py (7.4 M parameters, 128 images) on one card,
# written by docs/measure/timeline.py. STEP: the step in 180 equal times, the kernel
# family that worked most in each (m map, r reduce, v move, p product, a attention, n
# normalize, s scatter). STAGES: (name, Python begins, ends, the card begins, ends), ms.
# LIST_LINES, LIST_CALLS: the most lines the queue held, and the calls Python is ahead
# when it is full. CLOSER: 31 calls in a row, (operator, family, given, begun, ended),
# in us.
# timeline begins
STEP_MS = 97.7
STEP = (
    "vmvmmmmmmmmmmammmmmmmmmmmmmmammmmmmmmmmmmmmammpmmmvvmmvmmmmm"
    "rmmrmmpvvrmmvmmpmmmrmmvmravvrmrmmvrrrrmmrmmpavrrmvmmpmmmmmrm"
    "mravrmmvmmpmmmrmmrmravvrmrmmrpmmrmmrmmavvrmrmvvrmmmmmmvvmmmm"
)
STAGES = [
    ("forward", 0.0, 8.8, 0.5, 28.2),
    ("backward", 8.8, 67.3, 24.9, 91.7),
    ("clip", 67.3, 92.1, 91.6, 96.3),
    ("update", 92.1, 96.2, 96.2, 97.7),
]
STEP_CALLS = 1464
LIST_LINES = 2041
LIST_CALLS = 284
WAITED_FOR_PYTHON_MS = 0.53
CLOSER = [
    ("linear", "p", 0, 2856, 3120),
    ("mul", "m", 39, 3126, 3244),
    ("add", "m", 68, 3253, 3459),
    ("silu", "m", 103, 108, 169),
    ("_to_copy", "m", 127, 133, 176),
    ("_to_copy", "m", 144, 150, 182),
    ("_to_copy", "m", 159, 171, 194),
    ("linear", "p", 183, 3466, 3553),
    ("native_layer_norm", "n", 259, 3467, 3658),
    ("add", "m", 307, 3559, 3686),
    ("mul", "m", 357, 3688, 3891),
    ("add", "m", 389, 3897, 4102),
    ("_to_copy", "m", 425, 772, 903),
    ("_to_copy", "m", 443, 773, 910),
    ("_to_copy", "m", 459, 4108, 4237),
    ("linear", "p", 484, 4242, 4475),
    ("_scaled_dot_product_fused_attention_overrideable", "a", 555, 4480, 4823),
    ("_to_copy", "m", 619, 899, 1017),
    ("_to_copy", "m", 638, 900, 1023),
    ("linear", "p", 662, 4831, 4949),
    ("mul", "m", 703, 4954, 5069),
    ("add", "m", 731, 5077, 5286),
    ("native_layer_norm", "n", 769, 5293, 5479),
    ("add", "m", 811, 3667, 3697),
    ("mul", "m", 844, 5485, 5689),
    ("add", "m", 872, 5695, 5900),
    ("_to_copy", "m", 907, 1978, 2305),
    ("_to_copy", "m", 925, 1979, 2312),
    ("_to_copy", "m", 939, 5907, 6034),
    ("linear", "p", 965, 6040, 6358),
    ("gelu", "m", 994, 6363, 6912),
]
# timeline ends

# A training step of examples/diffusion.py with 32.6 M parameters, seconds.
TRAINING = [("one card", 0.276), ("two cards", 0.1804), ("V100", 0.665)]

# Kohaku-XL Zeta, 1024 x 1024, 28 steps, bf16, one card.
PICTURE_SECONDS = 9.3
# True while a number here has no row in docs/measured.md: the figures then say so.
DRAFT = True
# (what, how, on the card, beside it); open: not measured yet.
CARDS = [
    ("diffusion step, 7.4 M", "128 images, one card", "98 ms", "V100 227 ms"),
    ("diffusion step, 32.6 M", "128 images, two cards", "180 ms", "V100 665 ms"),
    ("matrix product", "1024 cubed", "40.6 µs", "TT-NN: open"),
    ("3 x 3 convolution", "320 channels, 64 x 64", "88 µs", "TT-NN: open"),
    (
        "attention's gradients",
        "2 x 10 x 4096 x 4096",
        "2.26 ms",
        "composed 52.7 ms",
    ),
    ("SDXL picture", "1024 x 1024, 28 steps", "9.3 s", "V100: open"),
]


# One script from its start, seconds: the SDXL VAE decodes ten latents at 1024 px, then
# ten at 512 px. Spans are (what, seconds): "wait" for the start and the first call,
# "work" for the calls after it. None: not measured.
SCRIPT = [
    ("tt-xla", [("wait", 99.0), ("work", 31.1), ("wait", 37.0), ("work", 9.7)]),
    ("Komorebi-NN", [("wait", 7.4), ("work", 2.0), ("wait", None), ("work", None)]),
]

# Operators of torch's own table by the kernel family each one needs, written by
# docs/images/count_families.py. "view": runs nothing; "missing": raises on a card.
FAMILIES = {
    "map": 204,
    "missing": 101,
    "move": 38,
    "normalize": 16,
    "product": 59,
    "random": 18,
    "reduce": 96,
    "scatter": 27,
    "sort": 11,
    "view": 93,
}

# A training step of examples/diffusion.py: (model, ms on one card, ms on two, MB that
# cross the links a step).
STEP_ON_CARDS = [("7.4 M", 97.8, 65.6, 25.9), ("32.6 M", 275.6, 180.5, 151.4)]

# Torch's own samples of every operator on one card: run, refused by name, differing by
# bf16's rounding in sums that cancel, wrong.
SAMPLES = (38738, 22081, 17, 0)
# The mean loss of every 50 steps of docs/measure/losses.py, and the held-out loss at
# the end: card, V100.
LOSS_CARD = [0.3, 0.2, 0.17]
LOSS_V100 = [0.3, 0.2, 0.17]
HELD_OUT = (0.1507, 0.1504)
# Mean distance of a picture's pixels from the V100's in float32, of 255, both in bf16:
# the card's, the V100's.
PIXELS_APART = (5.6, 5.1)
# Products and convolutions in bf16 on one card (docs/internals/kernels.md): (size,
# what, multiplications, us). MATRIX_UNITS: multiplications a microsecond that 120
# cores' matrix units do at 1,350 MHz with three passes for each: 2,048 a cycle and
# pass.
PRODUCT_TIMES = [
    ("1024 x 1024 x 1024", "", 1024**3, 40.6),
    ("4096 x 4096 x 4096", "", 4096**3, 893),
    ("320 to 320, 64 x 64", "3 x 3 convolution", 9 * 320**2 * 64**2, 88),
    ("512 to 512, 64 x 64", "3 x 3 convolution", 9 * 512**2 * 64**2, 234),
    ("256 to 256, 8 x 60 x 90", "3 x 3 x 3 convolution", 27 * 256**2 * 43200, 1132),
]
MATRIX_UNITS = 2048 / 3 * 120 * 1350
# The V100's loss over 3,000 steps of docs/measure/losses.py, the mean of every 50; the
# card's is not measured yet.
# fmt: off
TEASER_LOSS = [
    1.209, 0.625, 0.309, 0.239, 0.213, 0.197, 0.186, 0.178, 0.175, 0.174, 0.17, 0.168,
    0.166, 0.164, 0.165, 0.165, 0.163, 0.162, 0.161, 0.16, 0.16, 0.16, 0.158, 0.158,
    0.158, 0.159, 0.158, 0.158, 0.157, 0.156, 0.156, 0.157, 0.156, 0.157, 0.156, 0.155,
    0.155, 0.155, 0.155, 0.154, 0.153, 0.154, 0.156, 0.155, 0.154, 0.153, 0.153, 0.153,
    0.153, 0.152, 0.154, 0.153, 0.153, 0.152, 0.153, 0.152, 0.152, 0.152, 0.153, 0.153,
]
# fmt: on
