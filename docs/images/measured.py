"""Every number the figures show. Each names its row in docs/measured.md."""

# docs/measure/fill.py writes what stands between these two lines.
# filled begins
# One card, two, a V100 in fp16: ms a step.
MODELS_MS = {
    "SDXL U-Net, a step with guidance": (279.3, None, 298.9),
    "SDXL VAE, decoding": (199.6, None, 262.3),
    "ViT-B/16, 32 images": (35.1, None, 24.6),
    "ViT-B/16, one image": (5.4, None, 8.5),
    "Diffusion transformer, 7.4 M": (92.4, 60.4, 60.8),
    "Diffusion transformer, 32.6 M": (263.6, 175.2, 178.3),
    "Vision transformer, 4.8 M": (67.8, 43.5, 26.0),
    "Language model, 4.8 M": (55.0, 36.4, 26.1),
    "ResNet-18, 11.2 M": (183.9, None, 18.9),
}
# Ours, TT-NN's fastest, a V100 in fp16: us a call.
OPERATORS_US = {
    "matmul 128 x 896 x 128": (19.7, 17.7, 24.5),
    "matmul 32 x 4096 x 4096": (96.1, 84.2, 88.2),
    "matmul 1024 x 1024 x 1024": (43.3, 31.0, 42.1),
    "matmul 2048 x 2048 x 2048": (145.0, None, 246.1),
    "matmul 4096 x 4096 x 4096": (882.9, 830.1, 1747.0),
    "conv2d 3x3, 320 ch, 64 x 64": (168.7, 79.8, 202.9),
    "conv2d 3x3, 512 ch, 64 x 64": (229.6, 131.7, 283.1),
    "conv2d 3x3, 1280 ch, 32 x 32": (253.4, 180.0, 605.8),
    "conv2d 3x3, 320 ch, 128 x 128": (326.0, 249.5, 544.1),
    "attention 1 x 8 x 1024 x 64": (118.2, 202.9, 114.0),
    "attention 1 x 8 x 4096 x 64": (1047.0, 2230.0, 1374.0),
    "attention 1 x 8 x 1024 x 64, causal": (99.5, 170.8, 101.8),
    "layer norm 4 x 1024 x 1280": (89.1, 39.3, 37.8),
    "group norm 1 x 320 x 128 x 128": (294.8, 230.6, 182.6),
    "softmax 8 x 1024 x 1024": (598.7, 141.2, 51.2),
    "gelu 2 x 1024 x 5120": (197.5, 183.1, 46.1),
    "add 2 x 1024 x 5120": (149.3, 11.4, 65.0),
    "sum 8 x 1024 x 1024 over dim 1": (110.7, 51.2, 29.0),
    "concat two 1 x 320 x 128 x 128, dim 1": (120.6, 40.5, 45.9),
    "permute 2 x 320 x 128 x 128 to 0231": (2238.0, 149.9, 194.2),
    "transpose 4096 x 4096": (478.4, 178.6, 319.2),
    "embedding 8 x 512 of 32000 x 1024": (980.6, 50.3, 24.0),
    "gather 1024 of 8 x 32000, dim 1": (116.7, 188.1, 14.0),
    "sort 8 x 32000": (748.8, 2837.0, 109.6),
    "topk 50 of 8 x 32000": (335.9, 179.1, 104.9),
}
# A step's ms on one card and on two: (images, each the work on the images,
# the norm of the gradients with AdamW and the average, the exchanges, the
# wait for Python, the rest); then 4 images on two cards.
SHARED_OUT = [
    (128, (85.9, 4.4, 0.0, 0.1, 1.3), (50.6, 4.9, 0.8, 2.6, 2.0)),
    (512, (302.6, 4.5, 0.0, 0.0, 2.1), (158.9, 4.6, 1.0, 1.4, 2.5)),
]
FOUR_IMAGES = (14.4, 5.2, 0.8, 24.3, 4.9)
# (program, images or texts, ms on one card, on two); runs with 32 images on
# two cards: how many, the least, the most.
GAIN = [
    ("diffusion.py", "512 images", 309.2, 169.0),
    ("classifier.py", "256 images", 67.8, 43.5),
    ("diffusion.py", "128 images", 92.4, 60.4),
    ("language.py", "64 texts", 55.0, 36.4),
    ("diffusion.py", "32 images", 38.0, 40.2),
]
SMALL_SPREAD = (3, 30, 45)
# filled ends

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
STEP_MS = 92.5
STEP = (
    "vvvmmmmmmmmmmmammmmmmmammmmmmmammmmmmmmmmmmmmmammmmmmvvmmmvm"
    "mmmmmmmmpavrmmmmmpmmmrmmmravvrmmmmmmmmrrmnmravvrmmmvrmvmrmmm"
    "mpavrmmvmmpmmmrmmmravvrmmmvvrvvmrmmmravvrmmvvrrmmmmmmvvmmmmm"
)
STAGES = [
    ("forward", 0.0, 8.1, 0.5, 28.2),
    ("backward", 8.1, 58.5, 25.0, 86.0),
    ("clip", 58.5, 87.1, 86.0, 90.9),
    ("update", 87.1, 92.5, 90.8, 92.5),
]
STEP_CALLS = 1412
LIST_LINES = 2048
LIST_CALLS = 307
WAITED_FOR_PYTHON_MS = 0.05
CLOSER = [
    ("linear", "p", 0, 2965, 3221),
    ("mul", "m", 37, 3227, 3334),
    ("add", "m", 62, 3343, 3551),
    ("silu", "m", 96, 133, 241),
    ("_to_copy", "m", 120, 156, 249),
    ("_to_copy", "m", 135, 170, 256),
    ("_to_copy", "m", 148, 245, 263),
    ("linear", "p", 169, 3558, 3640),
    ("native_layer_norm", "n", 242, 3559, 3754),
    ("add", "m", 285, 3646, 3782),
    ("mul", "m", 321, 3784, 3990),
    ("add", "m", 349, 3996, 4200),
    ("_to_copy", "m", 380, 516, 889),
    ("_to_copy", "m", 396, 517, 900),
    ("_to_copy", "m", 410, 4207, 4333),
    ("linear", "p", 433, 4339, 4584),
    ("_scaled_dot_product_fused_attention_overrideable", "a", 499, 4589, 4977),
    ("_to_copy", "m", 559, 898, 1010),
    ("_to_copy", "m", 575, 1006, 1124),
    ("linear", "p", 599, 4986, 5103),
    ("mul", "m", 637, 5109, 5220),
    ("add", "m", 664, 5229, 5434),
    ("native_layer_norm", "n", 701, 5441, 5629),
    ("add", "m", 741, 3763, 3793),
    ("mul", "m", 773, 5635, 5840),
    ("add", "m", 811, 5846, 6049),
    ("_to_copy", "m", 846, 2082, 2413),
    ("_to_copy", "m", 862, 2083, 2419),
    ("_to_copy", "m", 876, 6056, 6183),
    ("linear", "p", 901, 6189, 6507),
    ("gelu", "m", 931, 6513, 7061),
]
WAITS = [
    (74, 3, 1, []),
    (75, 3, 120, []),
    (76, 3, 120, [3, 4]),
    (77, 11, 120, [1, 2, 3]),
    (78, 9, 120, [1, 5, 6]),
    (79, 3, 1, []),
    (80, 3, 64, []),
    (81, 11, 120, [1, 2, 3, 5, 8]),
    (82, 6, 120, [1, 6, 9, 13]),
    (83, 4, 120, [1, 19]),
]
AHEAD = [
    0,
    1,
    2,
    9,
    23,
    42,
    64,
    84,
    105,
    122,
    144,
    153,
    180,
    218,
    248,
    287,
    316,
    315,
    313,
    304,
    301,
    305,
    308,
    306,
    305,
    300,
    301,
    300,
    300,
    299,
    295,
    293,
    292,
    291,
    290,
    295,
    290,
    288,
    296,
    293,
    289,
    289,
    287,
    294,
    291,
    288,
    290,
    292,
    292,
    289,
    285,
    287,
    292,
    295,
    296,
    293,
    290,
    288,
    290,
    292,
    291,
    287,
    292,
    288,
    295,
    295,
    295,
    293,
    290,
    286,
    290,
    292,
    289,
    287,
    290,
    286,
    294,
    297,
    300,
    306,
    310,
    314,
    326,
    333,
    336,
    345,
    349,
    359,
    378,
    378,
    379,
    384,
    390,
    395,
    406,
    411,
    411,
    408,
    402,
    394,
    393,
    392,
    391,
    386,
    382,
    378,
    378,
    378,
    374,
    369,
    361,
    351,
    324,
    311,
    251,
    197,
    173,
    142,
    64,
    29,
    0,
]
TAKEN_MB = [
    126,
    129,
    147,
    368,
    724,
    1013,
    1401,
    1622,
    1945,
    2334,
    2639,
    2656,
    2603,
    2420,
    2202,
    2068,
    1866,
    1800,
    1800,
    1800,
    1800,
    1800,
    1850,
    1850,
    1784,
    1734,
    1667,
    1734,
    1582,
    1616,
    1566,
    1582,
    1549,
    1549,
    1549,
    1532,
    1398,
    1398,
    1448,
    1465,
    1382,
    1382,
    1281,
    1164,
    1180,
    1147,
    1164,
    996,
    996,
    997,
    997,
    930,
    812,
    779,
    779,
    762,
    778,
    745,
    762,
    594,
    594,
    595,
    595,
    662,
    377,
    377,
    377,
    360,
    343,
    309,
    360,
    193,
    193,
    193,
    193,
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
    158,
    158,
    127,
    127,
]
SPENT = [
    ("map", 43.4, 816),
    ("move", 15.3, 229),
    ("reduce", 12.5, 225),
    ("product", 10.4, 103),
    ("attention", 5.1, 12),
    ("normalize", 3.3, 26),
    ("scatter", 0.0, 1),
]
NOTHING_RAN_MS = 2.0
# timeline ends

# A training step of examples/diffusion.py, 7.4 M parameters, 128 images, ms: the cards
# in bf16, the V100 in fp16.
TRAINING = list(
    zip(
        ("one card", "two cards", "V100, fp16"),
        MODELS_MS["Diffusion transformer, 7.4 M"],
        strict=True,
    )
)


def model(name):
    """What the teaser says of a model: one card, the V100, is the card ahead."""
    ours, _, theirs = MODELS_MS[name]
    return f"{ours:.0f} ms", f"V100 {theirs:.0f} ms", ours < theirs


def operator(name, rival, of=1):
    """The same of an operator, against TT-NN or the V100; `of`: us in the unit."""
    ours, theirs = OPERATORS_US[name][0], OPERATORS_US[name][1 + (rival == "V100")]
    form, unit = ("{:.0f}", "µs") if of == 1 else ("{:.2f}", "ms")
    a, b = (f"{form.format(us / of)} {unit}" for us in (ours, theirs))
    return a, f"{rival} {b}", ours < theirs


# The teaser's cards: what, how, on one card, its best rival, whether the card is the
# faster (docs/measure/models.py, operators.py; the picture: picture.py).
CARDS = [
    ("SDXL U-Net step", "1024 x 1024, guidance")
    + model("SDXL U-Net, a step with guidance"),
    ("SDXL VAE", "decodes 1024 x 1024", *model("SDXL VAE, decoding")),
    ("SDXL picture", "28 steps", "8.2 s", "V100 9.1 s", True),
    ("attention", "8 heads, 4096 x 4096")
    + operator("attention 1 x 8 x 4096 x 64", "V100", 1000),
    ("matrix product", "4096 cubed", *operator("matmul 4096 x 4096 x 4096", "TT-NN")),
    ("training step", "7.4 M parameters", *model("Diffusion transformer, 7.4 M")),
]


# Operators of torch's own table by the kernel family each one needs, written by
# docs/images/count_families.py. "view": runs nothing; "missing": raises on a card.
FAMILIES = {
    "map": 204,
    "missing": 83,
    "move": 38,
    "normalize": 16,
    "product": 59,
    "random": 18,
    "reduce": 96,
    "scan": 16,
    "scatter": 27,
    "sort": 13,
    "view": 93,
}

# Products and convolutions in bf16 on one card, called from torch, the image as a
# convolution leaves it (docs/measure/operators.py): (size, what, multiplications, us).
# MATRIX_UNITS: multiplications a microsecond that 120 cores' matrix units do at 1,350
# MHz with three passes for each: 2,048 a cycle and pass.
PRODUCT_TIMES = [
    ("1024 x 1024 x 1024", "", 1024**3, OPERATORS_US["matmul 1024 x 1024 x 1024"][0]),
    ("4096 x 4096 x 4096", "", 4096**3, OPERATORS_US["matmul 4096 x 4096 x 4096"][0]),
    (
        "320 to 320, 64 x 64",
        "3 x 3 convolution",
        9 * 320**2 * 64**2,
        OPERATORS_US["conv2d 3x3, 320 ch, 64 x 64"][0],
    ),
    (
        "512 to 512, 64 x 64",
        "3 x 3 convolution",
        9 * 512**2 * 64**2,
        OPERATORS_US["conv2d 3x3, 512 ch, 64 x 64"][0],
    ),
    (
        "1280 to 1280, 32 x 32",
        "3 x 3 convolution",
        9 * 1280**2 * 32**2,
        OPERATORS_US["conv2d 3x3, 1280 ch, 32 x 32"][0],
    ),
]
MATRIX_UNITS = 2048 / 3 * 120 * 1350
# examples/classifier.py, both in bfloat16: right answers in % after each epoch.
RIGHT_CARD = [41.9, 51.3, 57.6, 61.4, 62.8]
RIGHT_V100 = [41.0, 52.3, 58.1, 61.3, 62.9]
# The same with two cards and with a V100 in float16: (name, colour, dash, right
# answers, the loss on the held-out images at the end).
CLASSIFIER = [
    ("one card, bf16", "a", None, RIGHT_CARD, 1.0595),
    ("two cards, bf16", "p", None, [40.6, 52.0, 58.0, 60.8, 62.0], 1.0683),
    ("V100, bf16", "g", None, RIGHT_V100, 1.0588),
    ("V100, fp16", "g", "4 3", [43.7, 53.1, 57.8, 60.6, 62.7], 1.0555),
]
# Torch's own samples of every operator (tests/face/operators_on_cards.py): run on the
# cards, refused by name, run with only bf16's rounding left of a sum that cancels.
SAMPLES = (38738, 22081, 17)
# The operators of docs/measured.md whose error is shown; bf16's own rounding, its rms.
ERRORS_SHOWN = (
    "matmul 1024",
    "conv2d 3x3, 512",
    "attention 1 x 8 x 4096",
    "layer norm",
    "group norm",
    "softmax",
    "gelu",
    "sum",
)
BF16_ROUNDING = 1.7e-3
# Mean distance of a pixel from the V100's picture in float32, of 255
# (docs/measure/picture.py): the card's in bf16, the V100's in bf16, in fp16.
PIXELS_APART = (3.1, 3.0, 0.8)
# The plans of docs/measure/plans.cpp for examples/diffusion.py, 128 images. Rows and
# keys are tiles of a head; a strip is two cores, one under the other. SPOTS: where a
# core of the gradient keeps what, bytes from the arena's start.
ATTENTION = {"heads": 512, "rows": 8, "keys": 8, "strips": 60, "strip": 2, "words": 81}
BACKWARD = {"cores": 120, "block": (6, 8)}
SPOTS = [
    ("p", 276480), ("d", 374784), ("dq", 473088), ("sums", 522240), ("keys", 653312),
    ("out", 784384),
]  # fmt: skip
# docs/measure/attention.py on one card, bf16: (batch x heads x queries x keys x width,
# forward in one kernel, composed, the gradients in one kernel, composed), us. None: not
# measured since 4,096 keys have a kernel.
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
# A step of 7.4 M parameters and 128 images on two cards, docs/measure/exchanges.py:
# (stage, operator, what crosses, exchanges, MB in all).
EXCHANGED = [
    ("clip", "_foreach_norm", "all weights' gradients, summed", 1, 19.23),
    ("backward", "linear_backward", "of small layers, gathered", 10, 3.41),
    ("backward", "convolution_backward", "the images, gathered", 1, 0.79),
    ("backward", "embedding_dense_backward", "of the labels, gathered", 1, 0.13),
    ("forward", "mse_loss", "pictures, gathered", 1, 1.57),
    ("forward", "_to_copy", "images, gathered", 1, 0.79),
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
# One call: (what, sizes, family, its name in OPERATORS_US).
ONE_CALL = [
    ("add", "2 x 1024 x 5120", "map", "add 2 x 1024 x 5120"),
    ("gelu", "2 x 1024 x 5120", "map", "gelu 2 x 1024 x 5120"),
    ("sum", "8 x 1024 x 1024", "reduce", "sum 8 x 1024 x 1024 over dim 1"),
    ("transpose", "4096 x 4096", "move", "transpose 4096 x 4096"),
    ("product", "4096 cubed", "product", "matmul 4096 x 4096 x 4096"),
    ("attention", "8 x 4096 x 4096", "attention", "attention 1 x 8 x 4096 x 64"),
]
