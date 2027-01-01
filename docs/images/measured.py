"""Every number the figures show. Each names its row in docs/measured.md."""

# docs/measure/fill.py writes what stands between these two lines.
# filled begins
# One card, two, a V100 in fp16: ms a step.
MODELS_MS = {
    "SDXL U-Net, a step with guidance": (180.8, None, 298.9),
    "SDXL U-Net, its blocks compiled": (153.1, None, None),
    "SDXL VAE, decoding": (174.2, None, 262.3),
    "ViT-B/16, 32 images": (19.0, None, 24.6),
    "ViT-B/16, one image": (2.4, None, 8.5),
    "Diffusion transformer, 7.4 M": (65.8, 40.8, 60.8),
    "Diffusion transformer, 32.6 M": (184.5, 109.3, 178.3),
    "Vision transformer, 4.8 M": (25.7, 17.8, 26.0),
    "Language model, 4.8 M": (27.7, 18.5, 26.1),
    "ResNet-18, 11.2 M": (19.5, None, 18.9),
}
# Ours, TT-NN's fastest, a V100 in fp16: us a call.
OPERATORS_US = {
    "matmul 128 x 896 x 128": (10.4, 12.4, 24.5),
    "matmul 32 x 4096 x 4096": (97.4, 82.1, 88.2),
    "matmul 1024 x 1024 x 1024": (31.0, 18.9, 42.1),
    "matmul 2048 x 2048 x 2048": (111.8, 112.1, 246.1),
    "matmul 4096 x 4096 x 4096": (673.0, 777.4, 1747.0),
    "conv2d 3x3, 320 ch, 64 x 64": (90.4, 70.1, 202.9),
    "conv2d 3x3, 512 ch, 64 x 64": (172.7, 122.8, 283.1),
    "conv2d 3x3, 1280 ch, 32 x 32": (199.7, 173.0, 605.8),
    "conv2d 3x3, 320 ch, 128 x 128": (241.7, 214.4, 544.1),
    "attention 1 x 8 x 1024 x 64": (62.4, 202.4, 114.0),
    "attention 1 x 8 x 4096 x 64": (460.6, 2230.0, 1374.0),
    "attention 1 x 8 x 1024 x 64, causal": (65.9, 166.9, 101.8),
    "layer norm 4 x 1024 x 1280": (65.8, 29.6, 37.8),
    "group norm 1 x 320 x 128 x 128": (70.8, 203.3, 182.6),
    "softmax 8 x 1024 x 1024": (90.4, 136.4, 51.2),
    "gelu 2 x 1024 x 5120": (110.2, 175.4, 46.1),
    "add 2 x 1024 x 5120": (146.3, 6.0, 65.0),
    "sum 8 x 1024 x 1024 over dim 1": (48.3, 39.7, 29.0),
    "concat two 1 x 320 x 128 x 128, dim 1": (97.9, 33.5, 45.9),
    "permute 2 x 320 x 128 x 128 to 0231": (171.4, 145.0, 194.2),
    "transpose 4096 x 4096": (171.0, 52.5, 319.2),
    "embedding 8 x 512 of 32000 x 1024": (53.5, 38.8, 24.0),
    "gather 1024 of 8 x 32000, dim 1": (55.6, 179.6, 14.0),
    "sort 8 x 32000": (778.3, 2830.0, 109.6),
    "topk 50 of 8 x 32000": (108.5, 173.6, 104.9),
}
# A step's ms on one card and on two: (images, each the work on the images,
# the norm of the gradients with AdamW and the average, the exchanges, the
# wait for Python, the rest); then 4 images on two cards.
SHARED_OUT = [
    (128, (64.2, 1.0, 0.0, 0.0, 0.0), (37.0, 1.1, 0.7, 0.0, 2.4)),
    (512, (236.3, 1.1, 0.0, 0.0, 0.2), (123.8, 1.2, 0.7, 0.1, 3.2)),
]
FOUR_IMAGES = (9.6, 1.9, 0.0, 6.3, 1.1)
# (program, images or texts, ms on one card, on two); runs with 32 images on
# two cards: how many, the least, the most.
GAIN = [
    ("diffusion.py", "512 images", 239.0, 129.5),
    ("diffusion.py", "128 images", 65.8, 40.8),
    ("language.py", "64 texts", 27.7, 18.5),
    ("classifier.py", "256 images", 25.7, 17.8),
    ("diffusion.py", "32 images", 21.8, 20.3),
]
SMALL_SPREAD = (3, 20, 21)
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
PLANNING_US = (16123, 0.9)
# The same call in the recorded step (timeline.py), medians of 36, us: from the call
# before it to this one on the host; its kernel, 128 images.
CALL_US = (6.6, 176)
# docs/measure/shapes.py, 160 images after 128. The layer, us: its first call, waited
# for, in two runs, and such a call among many. The whole model forward, ms: the first
# time, the second.
NEW_SHAPE_US = (17620, 17710, 218)
NEW_SHAPE_MODEL_MS = (90.6, 26.6)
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
STEP_MS = 65.5
STEP = (
    "vpmmmmmmmmpmmmmmmmmmmmmmmmmmmmmmpmmmpmmmmmmmmpmpmmmmmmmmpmmm"
    "vvmrnmppmpprrmmpampprnmmppmpprmmmpampprrmmppmpprrmmmampprnmm"
    "ppmpprrnmpammprmmmmpmmprrrmpammprrmmmpmmprrrmpaamprrnmvvrmmm"
)
STAGES = [
    ("forward", 0.0, 2.8, 0.2, 21.9),
    ("backward", 2.8, 32.7, 21.9, 64.3),
    ("clip", 32.7, 37.8, 64.3, 64.7),
    ("update", 37.8, 52.9, 64.7, 65.5),
]
STEP_CALLS = 892
LIST_LINES = 2036
LIST_CALLS = 311
WAITED_FOR_PYTHON_MS = 0.02
CLOSER = [
    ("_to_copy", "m", 0, 2531, 2912),
    ("_to_copy", "m", 7, 2913, 2917),
    ("linear", "p", 14, 2917, 3155),
    ("mul", "m", 22, 3155, 3263),
    ("add", "m", 28, 3458, 3472),
    ("silu", "m", 40, 3263, 3454),
    ("_to_copy", "m", 48, 3263, 3393),
    ("_to_copy", "m", 54, 3472, 3475),
    ("_to_copy", "m", 58, 3263, 3458),
    ("linear", "p", 65, 3475, 3588),
    ("native_layer_norm", "n", 103, 3632, 3652),
    ("add", "m", 114, 3588, 3632),
    ("mul", "m", 121, 3652, 3829),
    ("add", "m", 126, 3982, 4006),
    ("_to_copy", "m", 140, 3829, 3982),
    ("_to_copy", "m", 145, 4006, 4011),
    ("_to_copy", "m", 150, 4011, 4130),
    ("linear", "p", 158, 4130, 4306),
    ("_scaled_dot_product_fused_attention_overrideable", "a", 190, 4555, 4576),
    ("_to_copy", "m", 226, 4306, 4555),
    ("_to_copy", "m", 232, 4576, 4580),
    ("linear", "p", 239, 4580, 4681),
    ("mul", "m", 246, 4681, 4784),
    ("add", "m", 253, 4784, 4990),
    ("native_layer_norm", "n", 269, 4990, 5170),
    ("add", "m", 280, 5170, 5173),
    ("mul", "m", 286, 5173, 5348),
    ("add", "m", 292, 5498, 5523),
    ("_to_copy", "m", 304, 5348, 5498),
    ("_to_copy", "m", 309, 5523, 5526),
    ("_to_copy", "m", 314, 5526, 5645),
]
WAITS = [
    (74, 8, 120, [1, 2]),
    (75, 8, 120, [1, 4]),
    (76, 4, 1, []),
    (77, 4, 120, []),
    (78, 4, 120, [3, 4]),
    (79, 12, 120, [1, 2, 3]),
    (80, 12, 120, [1, 5, 6]),
    (81, 4, 1, []),
    (82, 4, 64, []),
    (83, 12, 96, [1, 2, 3, 5, 8]),
]
AHEAD = [
    0,
    6,
    44,
    93,
    138,
    191,
    219,
    260,
    300,
    302,
    302,
    304,
    302,
    303,
    301,
    302,
    302,
    305,
    305,
    306,
    304,
    306,
    305,
    304,
    303,
    305,
    304,
    305,
    306,
    307,
    306,
    305,
    306,
    307,
    305,
    306,
    308,
    307,
    305,
    308,
    308,
    308,
    313,
    310,
    313,
    311,
    313,
    314,
    314,
    312,
    310,
    310,
    313,
    315,
    313,
    312,
    312,
    313,
    312,
    313,
    312,
    309,
    310,
    314,
    317,
    319,
    321,
    323,
    336,
    339,
    337,
    339,
    338,
    336,
    334,
    334,
    334,
    334,
    332,
    331,
    329,
    328,
    328,
    328,
    327,
    324,
    323,
    322,
    323,
    323,
    324,
    326,
    339,
    342,
    344,
    346,
    348,
    348,
    344,
    338,
    337,
    334,
    330,
    324,
    307,
    302,
    299,
    297,
    293,
    289,
    284,
    277,
    276,
    273,
    269,
    263,
    248,
    244,
    225,
    112,
    0,
]
TAKEN_MB = [
    127,
    165,
    692,
    1386,
    2030,
    2691,
    2602,
    2335,
    1966,
    1899,
    1933,
    1799,
    1799,
    1799,
    1799,
    1850,
    1666,
    1632,
    1581,
    1615,
    1548,
    1498,
    1397,
    1397,
    1397,
    1431,
    1465,
    1264,
    1230,
    1180,
    1179,
    1146,
    1129,
    995,
    996,
    995,
    1063,
    1046,
    929,
    778,
    761,
    694,
    593,
    594,
    527,
    527,
    461,
    528,
    410,
    376,
    410,
    342,
    292,
    292,
    192,
    192,
    158,
    158,
    158,
    158,
    157,
    158,
    158,
    158,
    158,
    158,
    158,
    158,
    158,
    158,
    158,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    157,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
    127,
]
SPENT = [
    ("map", 34.0, 638),
    ("product", 14.7, 103),
    ("reduce", 7.5, 44),
    ("normalize", 3.5, 26),
    ("attention", 3.0, 12),
    ("move", 2.5, 67),
    ("scatter", 0.1, 2),
]
NOTHING_RAN_MS = 0.0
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
# MHz with two passes for each: 2,048 a cycle and pass.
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
MATRIX_UNITS = 2048 / 2 * 120 * 1350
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
PIXELS_APART = (4.7, 3.0, 0.8)
# The plans of docs/measure/plans.cpp for examples/diffusion.py, 128 images. Rows and
# keys are tiles of a head; a strip is two cores, one under the other. SPOTS: where a
# core of the gradient keeps what, bytes from the arena's start.
ATTENTION = {"heads": 512, "rows": 8, "keys": 8, "strips": 60, "strip": 2, "words": 81}
BACKWARD = {"cores": 120, "block": (5, 8)}
SPOTS = [
    ("rows", 74240), ("keys", 197120), ("p", 328192), ("d", 410112), ("turned", 492032),
    ("dq", 532992), ("sums", 594432), ("out", 725504),
]  # fmt: skip
# docs/measure/attention.py on one card, bf16: (batch x heads x queries x keys x width,
# forward in one kernel, composed, the gradients in one kernel or two, composed), us.
ATTENTION_US = [
    ("128 x 4 x 256 x 256 x 64", 247, 1509, 551, 2063),
    ("2 x 20 x 1024 x 1024 x 64", 189, 1675, 782, 2383),
    ("2 x 10 x 4096 x 77 x 64", 90, 392, 240, 567),
    ("2 x 10 x 4096 x 4096 x 64", 1243, 13468, 5014, 17396),
]
# docs/measure/families.py on one card, and an exchange (docs/internals/bridge.md), us.
FAMILY_US = {
    "map": 126, "reduce": 53, "normalize": 86, "move": 95, "scatter": 1413,
    "sort": 3391, "exchange": 73.7,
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

# deals.cpp: how attentions are dealt to the cores of one card. `runs`: for each line of
# `across` cores its runs, (head, first row, rows, the lines [low, high) of its chain),
# in tiles; of the causal one the lines of head 0 alone.
DEALS = {
    "plain": {
        "heads": 8,
        "rows": 32,
        "keys": 32,
        "full": 8,
        "pieces": 7,
        "others": 7,
        "lines": 56,
        "across": 2,
        "chain": 3,
        "block": (5, 6),
        "pairs": 0,
        "one_reads": 0,
        "words": 100,
        "runs": [
            [(0, 0, 4, 0, 2)],
            [(0, 4, 5, 0, 2)],
            [(0, 9, 4, 2, 4)],
            [(0, 13, 5, 2, 4)],
            [(0, 18, 4, 4, 7)],
            [(0, 22, 5, 4, 7)],
            [(0, 27, 5, 4, 7)],
            [(1, 0, 4, 7, 9)],
            [(1, 4, 5, 7, 9)],
            [(1, 9, 4, 9, 11)],
            [(1, 13, 5, 9, 11)],
            [(1, 18, 4, 11, 14)],
            [(1, 22, 5, 11, 14)],
            [(1, 27, 5, 11, 14)],
            [(2, 0, 4, 14, 16)],
            [(2, 4, 5, 14, 16)],
            [(2, 9, 4, 16, 18)],
            [(2, 13, 5, 16, 18)],
            [(2, 18, 4, 18, 21)],
            [(2, 22, 5, 18, 21)],
            [(2, 27, 5, 18, 21)],
            [(3, 0, 4, 21, 23)],
            [(3, 4, 5, 21, 23)],
            [(3, 9, 4, 23, 25)],
            [(3, 13, 5, 23, 25)],
            [(3, 18, 4, 25, 28)],
            [(3, 22, 5, 25, 28)],
            [(3, 27, 5, 25, 28)],
            [(4, 0, 4, 28, 30)],
            [(4, 4, 5, 28, 30)],
            [(4, 9, 4, 30, 32)],
            [(4, 13, 5, 30, 32)],
            [(4, 18, 4, 32, 35)],
            [(4, 22, 5, 32, 35)],
            [(4, 27, 5, 32, 35)],
            [(5, 0, 4, 35, 37)],
            [(5, 4, 5, 35, 37)],
            [(5, 9, 4, 37, 39)],
            [(5, 13, 5, 37, 39)],
            [(5, 18, 4, 39, 42)],
            [(5, 22, 5, 39, 42)],
            [(5, 27, 5, 39, 42)],
            [(6, 0, 4, 42, 44)],
            [(6, 4, 5, 42, 44)],
            [(6, 9, 4, 44, 46)],
            [(6, 13, 5, 44, 46)],
            [(6, 18, 4, 46, 49)],
            [(6, 22, 5, 46, 49)],
            [(6, 27, 5, 46, 49)],
            [(7, 0, 4, 49, 51)],
            [(7, 4, 5, 49, 51)],
            [(7, 9, 4, 51, 53)],
            [(7, 13, 5, 51, 53)],
            [(7, 18, 4, 53, 56)],
            [(7, 22, 5, 53, 56)],
            [(7, 27, 5, 53, 56)],
        ],
    },
    "causal": {
        "heads": 32,
        "rows": 32,
        "keys": 32,
        "full": 32,
        "pieces": 6,
        "others": 6,
        "lines": 96,
        "across": 1,
        "chain": 3,
        "block": (6, 9),
        "pairs": 1,
        "one_reads": 0,
        "words": 100,
        "runs": [
            [(0, 10, 6, 0, 3), (0, 16, 5, 0, 3)],
            [(0, 5, 5, 0, 3), (0, 21, 5, 0, 3)],
            [(0, 0, 5, 0, 3), (0, 26, 6, 0, 3)],
        ],
    },
}
