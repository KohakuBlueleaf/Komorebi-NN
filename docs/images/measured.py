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
# docs/measure/shapes.py, 160 images after 128. The layer, us: its first call, waited
# for, in two runs, and such a call among many. The whole model forward, ms: the first
# time, the second.
NEW_SHAPE_US = (4750, 6620, 307)
NEW_SHAPE_MODEL_MS = (46.7, 32.5)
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
STEP_MS = 97.6
STEP = (
    "vmmmmmmmmmmmmammmmmmmmmmmmmmammmmmmmmmmmmmmammpmmmvvmmvmmmmm"
    "rmmrmmpavrmmvmmpmmmrmmmmravvrmrmmmrrrrmmrmmavvrvmvmrmmmmmmrm"
    "mpavrmmvmrpmmmrmmmmravvmmvmmmpmmrmmrmmavvrmrmvvrmmmmmmvvmmmm"
)
STAGES = [
    ("forward", 0.0, 7.5, 0.4, 28.2),
    ("backward", 7.5, 67.2, 24.9, 91.6),
    ("clip", 67.2, 91.9, 91.5, 96.2),
    ("update", 91.9, 95.9, 96.1, 97.6),
]
STEP_CALLS = 1464
LIST_LINES = 2038
LIST_CALLS = 284
WAITED_FOR_PYTHON_MS = 0.55
CLOSER = [
    ("linear", "p", 0, 3050, 3310),
    ("mul", "m", 38, 3316, 3438),
    ("add", "m", 62, 3446, 3655),
    ("silu", "m", 92, 95, 238),
    ("_to_copy", "m", 113, 136, 284),
    ("_to_copy", "m", 128, 137, 291),
    ("_to_copy", "m", 139, 241, 302),
    ("linear", "p", 160, 3661, 3758),
    ("native_layer_norm", "n", 220, 3662, 3855),
    ("add", "m", 261, 3764, 3884),
    ("mul", "m", 294, 3885, 4088),
    ("add", "m", 320, 4094, 4297),
    ("_to_copy", "m", 349, 560, 973),
    ("_to_copy", "m", 364, 561, 984),
    ("_to_copy", "m", 377, 4304, 4432),
    ("linear", "p", 399, 4437, 4700),
    ("_scaled_dot_product_fused_attention_overrideable", "a", 475, 4706, 5045),
    ("_to_copy", "m", 527, 982, 1093),
    ("_to_copy", "m", 541, 1090, 1214),
    ("linear", "p", 561, 5053, 5172),
    ("mul", "m", 599, 5178, 5283),
    ("add", "m", 625, 5292, 5501),
    ("native_layer_norm", "n", 662, 5508, 5694),
    ("add", "m", 701, 3865, 3894),
    ("mul", "m", 727, 5700, 5903),
    ("add", "m", 754, 5909, 6111),
    ("_to_copy", "m", 784, 2171, 2500),
    ("_to_copy", "m", 796, 2172, 2506),
    ("_to_copy", "m", 806, 6118, 6246),
    ("linear", "p", 828, 6252, 6573),
    ("gelu", "m", 856, 6578, 7125),
]
WAITS = [
    (74, 3, 1, []),
    (75, 3, 120, []),
    (76, 3, 120, [3, 4]),
    (77, 11, 120, [1, 2, 3]),
    (78, 10, 120, [1, 5, 6]),
    (79, 3, 1, []),
    (80, 3, 64, []),
    (81, 11, 120, [1, 2, 3, 5, 8]),
    (82, 6, 120, [1, 6, 9, 13]),
    (83, 4, 120, [1, 19]),
]
AHEAD = [
    0,
    1,
    6,
    16,
    34,
    54,
    82,
    109,
    128,
    153,
    156,
    171,
    209,
    225,
    251,
    282,
    302,
    301,
    293,
    290,
    291,
    292,
    291,
    282,
    280,
    277,
    275,
    273,
    273,
    273,
    273,
    273,
    273,
    277,
    272,
    274,
    271,
    276,
    268,
    265,
    264,
    261,
    264,
    269,
    268,
    272,
    275,
    275,
    273,
    270,
    266,
    266,
    266,
    265,
    265,
    268,
    271,
    272,
    275,
    274,
    271,
    273,
    270,
    268,
    267,
    265,
    265,
    268,
    272,
    267,
    275,
    274,
    265,
    271,
    271,
    262,
    260,
    259,
    262,
    268,
    273,
    267,
    276,
    276,
    287,
    291,
    310,
    301,
    336,
    336,
    337,
    342,
    358,
    358,
    371,
    378,
    382,
    390,
    399,
    391,
    392,
    392,
    391,
    386,
    383,
    381,
    377,
    378,
    375,
    371,
    370,
    364,
    355,
    370,
    306,
    268,
    235,
    185,
    173,
    98,
    0,
]
TAKEN_MB = [
    126,
    129,
    166,
    554,
    809,
    1182,
    1572,
    1928,
    2318,
    2690,
    2658,
    2704,
    2486,
    2419,
    2201,
    2069,
    1984,
    1967,
    1984,
    1950,
    1900,
    1967,
    1900,
    1900,
    1800,
    1800,
    1800,
    1800,
    1800,
    1850,
    1867,
    1734,
    1734,
    1734,
    1667,
    1582,
    1582,
    1565,
    1498,
    1498,
    1465,
    1398,
    1398,
    1465,
    1332,
    1298,
    1265,
    1197,
    1164,
    1147,
    1097,
    997,
    997,
    997,
    997,
    1064,
    930,
    897,
    863,
    863,
    813,
    778,
    711,
    594,
    594,
    594,
    594,
    645,
    645,
    528,
    461,
    461,
    461,
    376,
    293,
    293,
    259,
    193,
    193,
    176,
    158,
    158,
    158,
    158,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    161,
    158,
    158,
    158,
    158,
    158,
    127,
    127,
    127,
    127,
]
SPENT = [
    ("map", 48.0, 829),
    ("move", 15.3, 255),
    ("reduce", 14.8, 251),
    ("product", 10.8, 103),
    ("attention", 4.8, 12),
    ("normalize", 1.5, 13),
    ("scatter", 0.0, 1),
]
NOTHING_RAN_MS = 1.8
# timeline ends

# A training step of examples/diffusion.py with 32.6 M parameters, 128 images, ms
# (docs/measure/steps.py): the cards in bf16, the V100 in fp16.
TRAINING = [("one card", 275), ("two cards", 176), ("V100, fp16", 178)]

# The teaser's cards: what, how, on one card, its best rival, whether the card is the
# faster (docs/measure/models.py, operators.py; the picture: picture.py).
CARDS = [
    ("SDXL U-Net step", "1024 x 1024, guidance", "272 ms", "V100 299 ms", True),
    ("SDXL VAE", "decodes 1024 x 1024", "196 ms", "V100 262 ms", True),
    ("SDXL picture", "28 steps", "8.2 s", "V100 9.1 s", True),
    ("attention", "8 heads, 4096 x 4096", "1.02 ms", "V100 1.37 ms", True),
    ("matrix product", "4096 cubed", "883 µs", "TT-NN 830 µs", False),
    ("training step", "7.4 M parameters", "98 ms", "V100 61 ms", False),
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
# Products and convolutions in bf16 on one card, called from torch, the image as a
# convolution leaves it (docs/measure/operators.py): (size, what, multiplications, us).
# MATRIX_UNITS: multiplications a microsecond that 120 cores' matrix units do at 1,350
# MHz with three passes for each: 2,048 a cycle and pass.
PRODUCT_TIMES = [
    ("1024 x 1024 x 1024", "", 1024**3, 43.3),
    ("4096 x 4096 x 4096", "", 4096**3, 883),
    ("320 to 320, 64 x 64", "3 x 3 convolution", 9 * 320**2 * 64**2, 169),
    ("512 to 512, 64 x 64", "3 x 3 convolution", 9 * 512**2 * 64**2, 230),
    ("1280 to 1280, 32 x 32", "3 x 3 convolution", 9 * 1280**2 * 32**2, 253),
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
# The plans of docs/measure/plans.cpp for examples/diffusion.py, 128 images. Rows and
# keys are tiles of a head; a strip is two cores, one under the other. SPOTS: where a
# core of the gradient keeps what, bytes from the arena's start.
ATTENTION = {"heads": 512, "rows": 8, "keys": 8, "strips": 60, "strip": 2, "words": 94}
BACKWARD = {"cores": 120, "block": (6, 8)}
SPOTS = [
    ("p", 276480), ("d", 374784), ("dq", 473088), ("sums", 522240), ("keys", 653312),
    ("out", 784384),
]  # fmt: skip
# docs/measure/attention.py on one card, bf16: (batch x heads x queries x keys x width,
# forward in one kernel, composed, the gradients in one kernel, composed), us. For 4,096
# keys the gradients' kernel does not fit: composed in fp32 they take ATTENTION_FP32_US.
ATTENTION_FP32_US = 169900
ATTENTION_US = [
    ("128 x 4 x 256 x 256 x 64", 359, 3173, 523, 3396),
    ("2 x 20 x 1024 x 1024 x 64", 397, 3298, 2259, 3881),
    ("2 x 10 x 4096 x 77 x 64", 130, 1236, 259, 1093),
    ("2 x 10 x 4096 x 4096 x 64", 2422, 23965, None, 28569),
]
# docs/measure/families.py on one card, and an exchange (docs/internals/bridge.md), us.
FAMILY_US = {
    "map": 121, "reduce": 120, "normalize": 107, "move": 288, "scatter": 842,
    "sort": 3435, "exchange": 73.7,
}  # fmt: skip
# docs/measure/exchanges.py, a step of 7.4 M parameters on two cards: (stage, operator,
# what crosses, exchanges, MB in all).
EXCHANGED = [
    ("backward", "_to_copy", "weights' gradients, summed", 27, 19.23),
    ("backward", "linear_backward", "of small layers, gathered", 10, 3.41),
    ("backward", "convolution_backward", "the images, gathered", 1, 0.79),
    ("backward", "embedding_dense_backward", "of the labels, gathered", 1, 0.13),
    ("forward", "mse_loss", "pictures, gathered", 1, 1.57),
    ("forward", "_to_copy", "images, gathered", 1, 0.79),
]
# docs/measure/steps.py --steps 6, on two cards --steps 10 or more: (model, [(images, ms
# on one card, on two)]).
GAIN = [
    (
        "7.4 M",
        [
            (32, 40.7, 43.0),
            (64, 60.7, 47.2),
            (128, 97.7, 65.6),
            (256, 174.2, 102.5),
            (512, 329.2, 181.6),
        ],
    ),
    (
        "32.6 M",
        [
            (32, 97.6, 88.9),
            (64, 158.2, 119.6),
            (128, 273.9, 176.3),
            (256, 511.2, 291.1),
            (512, 967.0, 528.2),
        ],
    ),
    (
        "76.7 M",
        [
            (32, 170.4, 140.7),
            (64, 276.9, 195.3),
            (128, 493.4, 301.1),
            (256, 907.9, 519.3),
        ],
    ),
]
# docs/measure/steps.py: the parts of a step, each waited for, ms: (part, one card,
# two).
PARTS = [
    (
        "7.4 M",
        [
            ("forward", 27.5, 16.0),
            ("backward", 65.1, 41.8),
            ("clip", 5.7, 5.8),
            ("update", 4.4, 3.6),
        ],
    ),
    (
        "32.6 M",
        [
            ("forward", 76.6, 46.4),
            ("backward", 183.7, 111.3),
            ("clip", 10.6, 15.6),
            ("update", 7.7, 9.7),
        ],
    ),
]
# examples/diffusion.py --every 100 on one card: (step, the mean loss of the last 100,
# the loss on held-out images), and the run's parts in order, seconds.
FIRST_RUN = [
    (0, None, None),
    (100, 0.5027, 0.2157),
    (200, 0.1923, 0.1687),
    (400, 0.1670, 0.1569),
]
FIRST_SPANS = [("start", 3.6)] + [
    span
    for steps in (9.9, 9.8, 9.7, 9.9)
    for span in (("steps", steps), ("held-out images", 2.2), ("pictures", 2.1))
]
# docs/measure/operators.py, one call, us: (what, sizes, family, one card in bf16, a
# V100 in fp16).
ONE_CALL = [
    ("add", "2 x 1024 x 5120", "map", 149, 65),
    ("gelu", "2 x 1024 x 5120", "map", 198, 46.1),
    ("sum", "8 x 1024 x 1024", "reduce", 111, 29),
    ("transpose", "4096 x 4096", "move", 478, 319),
    ("product", "4096 cubed", "product", 883, 1747),
    ("attention", "8 x 4096 x 4096", "attention", 1022, 1374),
]
