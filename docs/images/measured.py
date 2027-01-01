"""Every number the figures show. Each names its row in docs/measured.md."""

# docs/measure/fill.py writes what stands between these two lines.
# filled begins
# One card, two, a V100 in fp16: ms a step.
MODELS_MS = {
    "SDXL U-Net, a step with guidance": (179.1, None, 298.9),
    "SDXL U-Net, its blocks compiled": (155.6, None, None),
    "SDXL VAE, decoding": (173.4, None, 262.3),
    "ViT-B/16, 32 images": (19.0, None, 24.6),
    "ViT-B/16, one image": (2.4, None, 8.5),
    "Diffusion transformer, 7.4 M": (65.6, 40.7, 60.8),
    "Diffusion transformer, 32.6 M": (184.2, 109.2, 178.3),
    "Vision transformer, 4.8 M": (25.7, 17.9, 26.0),
    "Language model, 4.8 M": (27.7, 18.5, 26.1),
    "ResNet-18, 11.2 M": (19.5, None, 18.9),
}
# Ours, TT-NN's fastest, a V100 in fp16: us a call.
OPERATORS_US = {
    "matmul 128 x 896 x 128": (10.3, 12.4, 24.5),
    "matmul 32 x 4096 x 4096": (84.0, 82.1, 88.2),
    "matmul 1024 x 1024 x 1024": (31.0, 18.9, 42.1),
    "matmul 2048 x 2048 x 2048": (111.8, 112.1, 246.1),
    "matmul 4096 x 4096 x 4096": (674.4, 777.4, 1747.0),
    "conv2d 3x3, 320 ch, 64 x 64": (90.4, 70.1, 202.9),
    "conv2d 3x3, 512 ch, 64 x 64": (172.7, 122.8, 283.1),
    "conv2d 3x3, 1280 ch, 32 x 32": (202.1, 173.0, 605.8),
    "conv2d 3x3, 320 ch, 128 x 128": (241.6, 214.4, 544.1),
    "attention 1 x 8 x 1024 x 64": (62.6, 202.4, 114.0),
    "attention 1 x 8 x 4096 x 64": (463.7, 2230.0, 1374.0),
    "attention 1 x 8 x 1024 x 64, causal": (65.8, 166.9, 101.8),
    "layer norm 4 x 1024 x 1280": (65.8, 29.6, 37.8),
    "group norm 1 x 320 x 128 x 128": (71.2, 203.3, 182.6),
    "softmax 8 x 1024 x 1024": (90.4, 136.4, 51.2),
    "gelu 2 x 1024 x 5120": (110.2, 175.4, 46.1),
    "add 2 x 1024 x 5120": (146.3, 6.0, 65.0),
    "sum 8 x 1024 x 1024 over dim 1": (48.6, 39.7, 29.0),
    "concat two 1 x 320 x 128 x 128, dim 1": (98.2, 33.5, 45.9),
    "permute 2 x 320 x 128 x 128 to 0231": (171.0, 145.0, 194.2),
    "transpose 4096 x 4096": (171.0, 52.5, 319.2),
    "embedding 8 x 512 of 32000 x 1024": (53.5, 38.8, 24.0),
    "gather 1024 of 8 x 32000, dim 1": (55.6, 179.6, 14.0),
    "sort 8 x 32000": (777.9, 2830.0, 109.6),
    "topk 50 of 8 x 32000": (110.2, 173.6, 104.9),
}
# A step's ms on one card and on two: (images, each the work on the images,
# the norm of the gradients with AdamW and the average, the exchanges, the
# wait for Python, the rest); then 4 images on two cards.
SHARED_OUT = [
    (128, (64.2, 1.0, 0.0, 0.0, 0.0), (37.0, 1.1, 0.7, 0.0, 2.4)),
    (512, (236.4, 1.1, 0.0, 0.0, 0.3), (123.8, 1.2, 0.7, 0.1, 3.2)),
]
FOUR_IMAGES = (9.8, 2.0, 0.0, 7.1, 1.1)
# (program, images or texts, ms on one card, on two); runs with 32 images on
# two cards: how many, the least, the most.
GAIN = [
    ("diffusion.py", "512 images", 238.8, 129.5),
    ("diffusion.py", "128 images", 65.6, 40.7),
    ("language.py", "64 texts", 27.7, 18.5),
    ("classifier.py", "256 images", 25.7, 17.9),
    ("diffusion.py", "32 images", 21.6, 20.5),
]
SMALL_SPREAD = (3, 20, 25)
# filled ends

# The command for `self.qkv(x)` in examples/diffusion.py as the planner gives it for
# 128 and for 160 images, printed by docs/measure/words.cpp (2027-01-02): its words,
# which of them differ, and the two plans: tile rows and columns of the result, the
# cells the cores are cut in and each one's cores (across, down), the cores of a cell
# that have the same rows, a core's block (tile rows, tile columns, channel tiles at a
# time), blocks down, chunks of a and of b held; where each lies in the arena, bytes.
WORDS = 126
WORDS_THAT_DIFFER = [
    5,
    23,
    36,
    47,
    83,
    98,
]
PLANS = [
    {
        "rows": 1024,
        "columns": 24,
        "cells": 1,
        "cell": (12, 10),
        "rect": (1, 5),
        "block": (2, 5, 8),
        "down": 22,
        "slots": (8, 1),
        "memory": [
            ("sums", 0),
            ("out", 0),
            ("bias", 61440),
            ("stage a", 74368),
            ("stage b", 74368),
            ("a", 74368),
            ("b", 336512),
            ("end", 418432),
        ],
    },
    {
        "rows": 1280,
        "columns": 24,
        "cells": 1,
        "cell": (12, 10),
        "rect": (1, 5),
        "block": (2, 5, 8),
        "down": 27,
        "slots": (8, 1),
        "memory": [
            ("sums", 0),
            ("out", 0),
            ("bias", 61440),
            ("stage a", 74368),
            ("stage b", 74368),
            ("a", 74368),
            ("b", 336512),
            ("end", 418432),
        ],
    },
]
# PLANNING_US: what the plan takes the host the first time and when it is asked again,
# printed by words.cpp (2027-01-02).
PLANNING_US = (16181, 1.0)
# The same call in the recorded step (timeline.py), medians of 36, us: from the call
# before it to this one on the host; its kernel, 128 images.
CALL_US = (6.3, 176)
# docs/measure/shapes.py, 160 images after 128. The layer, us: its first call, waited
# for, in two runs, and such a call among many. The whole model forward, ms: the first
# time, the second.
NEW_SHAPE_US = (17420, 17130, 218)
NEW_SHAPE_MODEL_MS = (91.0, 26.8)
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
# when it is full. CLOSER: 31 calls in a row, (operator, family, given, begun, ended,
# given to the dispatcher), in us. WAITS: ten of them, (number, lines, first core,
# cores, how many calls before it those are that it waits for). These two are of the
# build of 2027-01-02, by `timeline.py stretch`.
# timeline begins
STEP_MS = 65.5
STEP = (
    "mpmmpammmmpmmmammmmpmmmammmpmmmmammmpmmmmpmmmpmpmmpammpmpmmm"
    "vvrrnmpmmpprrmmpampmrnmmppmpprnmmpampprrmmppmpprrmmmampprnmm"
    "ppmpprmmmpammprmmmmpmmprrrmpammprrmmmpmmprrrmpaamprrnmvvrmmm"
)
STAGES = [
    ("forward", 0.0, 2.7, 0.1, 21.9),
    ("backward", 2.7, 33.1, 21.9, 64.3),
    ("clip", 33.1, 37.7, 64.3, 64.7),
    ("update", 37.7, 53.0, 64.7, 65.5),
]
STEP_CALLS = 892
LIST_LINES = 2040
LIST_CALLS = 308
WAITED_FOR_PYTHON_MS = 0.01
CLOSER = [
    ("_to_copy", "m", 0, 2936, 2936, 2),
    ("_to_copy", "m", 6, 2938, 2942, 8),
    ("linear", "p", 12, 2942, 3181, 157),
    ("mul", "m", 20, 3181, 3289, 159),
    ("add", "m", 26, 3289, 3499, 161),
    ("silu", "m", 37, 3476, 3476, 163),
    ("_to_copy", "m", 45, 3423, 3423, 164),
    ("_to_copy", "m", 51, 3499, 3503, 181),
    ("_to_copy", "m", 55, 3480, 3480, 347),
    ("linear", "p", 62, 3503, 3616, 357),
    ("native_layer_norm", "n", 99, 3616, 3677, 534),
    ("add", "m", 112, 3658, 3658, 708),
    ("mul", "m", 118, 3677, 3852, 710),
    ("add", "m", 124, 3852, 4033, 712),
    ("_to_copy", "m", 135, 4008, 4008, 829),
    ("_to_copy", "m", 141, 4033, 4038, 1006),
    ("_to_copy", "m", 146, 4038, 4157, 1272),
    ("linear", "p", 152, 4157, 4336, 1275),
    ("_scaled_dot_product_fused_attention_overrideable", "a", 185, 4336, 4604, 1279),
    ("_to_copy", "m", 220, 4585, 4585, 1378),
    ("_to_copy", "m", 225, 4604, 4608, 1486),
    ("linear", "p", 230, 4608, 4709, 1688),
    ("mul", "m", 238, 4709, 4812, 1864),
    ("add", "m", 244, 4812, 5015, 1866),
    ("native_layer_norm", "n", 258, 5015, 5194, 2042),
    ("add", "m", 269, 5194, 5197, 2220),
    ("mul", "m", 275, 5197, 5374, 2223),
    ("add", "m", 281, 5374, 5548, 2226),
    ("_to_copy", "m", 292, 5526, 5526, 2345),
    ("_to_copy", "m", 297, 5548, 5552, 2555),
    ("_to_copy", "m", 301, 5552, 5674, 2938),
]
WAITS = [
    (78, 4, 0, 120, [3, 4]),
    (79, 12, 0, 120, [1, 2, 3]),
    (80, 12, 0, 120, [1, 5, 6]),
    (81, 4, 33, 1, []),
    (82, 4, 0, 64, []),
    (83, 12, 0, 96, [1, 2, 3, 5, 8]),
    (84, 8, 0, 120, [1, 6, 9, 13]),
    (85, 4, 0, 120, [1, 19]),
    (86, 8, 0, 120, [1]),
    (87, 8, 34, 32, [16]),
]
AHEAD = [
    0,
    7,
    53,
    101,
    153,
    197,
    233,
    281,
    302,
    304,
    305,
    305,
    303,
    303,
    302,
    302,
    302,
    307,
    306,
    306,
    305,
    305,
    306,
    305,
    305,
    306,
    305,
    306,
    307,
    306,
    306,
    305,
    307,
    307,
    305,
    306,
    307,
    307,
    305,
    308,
    307,
    305,
    311,
    308,
    309,
    309,
    308,
    312,
    310,
    311,
    308,
    308,
    308,
    312,
    310,
    309,
    308,
    310,
    310,
    310,
    308,
    305,
    305,
    309,
    313,
    315,
    317,
    319,
    333,
    335,
    337,
    337,
    335,
    334,
    332,
    332,
    333,
    333,
    331,
    329,
    327,
    327,
    326,
    326,
    325,
    323,
    322,
    321,
    322,
    322,
    322,
    324,
    337,
    340,
    342,
    344,
    346,
    347,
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
    166,
    810,
    1539,
    2200,
    2656,
    2470,
    2251,
    1983,
    1933,
    1799,
    1799,
    1799,
    1799,
    1849,
    1733,
    1666,
    1598,
    1565,
    1615,
    1548,
    1498,
    1397,
    1397,
    1397,
    1447,
    1381,
    1298,
    1180,
    1180,
    1146,
    1146,
    1163,
    995,
    996,
    995,
    1063,
    1046,
    929,
    778,
    761,
    744,
    593,
    594,
    661,
    527,
    527,
    528,
    460,
    376,
    359,
    342,
    342,
    359,
    192,
    192,
    175,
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
    ("map", 31.5, 638),
    ("product", 15.2, 103),
    ("reduce", 7.6, 44),
    ("attention", 4.5, 12),
    ("normalize", 3.9, 26),
    ("move", 2.5, 67),
    ("scatter", 0.1, 2),
]
NOTHING_RAN_MS = 0.0
# timeline ends

# What Tenstorrent publishes of its own programs for a P150, ms on the card: in tt-metal
# v0.81.1, models/demos/stable_diffusion_xl_base/tests/test_sdxl_perf.py,
# DEVICE_PERF_EXPECTATIONS. Its U-Net runs one latent, a step with guidance two.
PUBLISHED_MS = {
    "SDXL U-Net, a step with guidance": 2 * 70.724,
    "SDXL VAE, decoding": 254.384,
}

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
RIGHT_CUDA = [41.0, 52.3, 58.1, 61.3, 62.9]
# The same with two cards and with PyTorch on CUDA: (name, colour, dash, right
# answers, the loss on the held-out images at the end).
CLASSIFIER = [
    ("one card, bf16", "a", None, RIGHT_CARD, 1.0595),
    ("two cards, bf16", "p", None, [40.6, 52.0, 58.0, 60.8, 62.0], 1.0683),
    ("CUDA, bf16", "g", None, RIGHT_CUDA, 1.0588),
    ("CUDA, fp16", "g", "4 3", [43.7, 53.1, 57.8, 60.6, 62.7], 1.0555),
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
    (100, 0.5039, 0.2162),
    (200, 0.1918, 0.1685),
    (400, 0.1668, 0.1569),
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

# A product of 2 x 1,024 x 1,280 to 5,120 in bf16 alone, with a silu as a second call,
# and as one call that ends its result (docs/internals/kernels.md), us.
ENDS_US = {"product": 163, "two": 290, "one": 171}

# One block of examples/diffusion.py's DiT, forward, 128 images, written by
# docs/measure/graph.py. BLOCK: its commands in eager and compiled, (family, cores, ran,
# ended[, the command of the compiled list that does it]), us. HOST_US: medians of 300,
# the time Python needs to give the block both ways, what of it the list takes, and a
# linear that was seen before.
# graph begins
BLOCK = {
    "eager": [
        ("map", 32, 0.0, 11.3, 0),
        ("map", 2, 8.8, 17.6, 2),
        ("map", 120, 17.6, 26.1, 1),
        ("map", 32, 26.1, 29.1, 0),
        ("product", 120, 29.1, 45.7, 3),
        ("normalize", 120, 56.3, 239.8, 5),
        ("map", 32, 239.8, 248.3, 5),
        ("map", 120, 248.3, 424.1, 5),
        ("map", 120, 424.1, 600.8, 5),
        ("map", 1, 510.2, 510.2, 7),
        ("map", 120, 600.8, 604.2, 6),
        ("map", 120, 604.2, 727.3, 5),
        ("product", 120, 727.3, 903.1, 8),
        ("attention", 120, 903.1, 1156.4, 9),
        ("map", 1, 1114.4, 1114.4, 11),
        ("map", 64, 1156.4, 1160.6, 10),
        ("product", 96, 1160.6, 1260.4, 12),
        ("map", 120, 1260.4, 1364.7, 13),
        ("map", 120, 1364.7, 1564.8, 13),
        ("normalize", 120, 1564.8, 1744.4, 14),
        ("map", 32, 1720.9, 1720.9, 14),
        ("map", 120, 1744.4, 1916.3, 14),
        ("map", 120, 1916.3, 2094.5, 14),
        ("map", 1, 2068.0, 2068.0, 16),
        ("map", 120, 2094.5, 2097.8, 15),
        ("map", 120, 2097.8, 2218.9, 14),
        ("product", 96, 2218.9, 2435.6, 17),
        ("map", 120, 2435.6, 2819.1, 18),
        ("map", 1, 2816.1, 2816.1, 20),
        ("map", 120, 2819.1, 2822.4, 19),
        ("product", 108, 2822.4, 3059.8, 21),
        ("map", 120, 3059.8, 3167.1, 22),
        ("map", 120, 3167.1, 3370.3, 22),
    ],
    "compiled": [
        ("map", 32, 0.0, 14.3),
        ("map", 120, 14.3, 17.6),
        ("map", 2, 17.6, 20.8),
        ("product", 120, 20.8, 32.4),
        ("move", 16, 32.4, 49.5),
        ("normalize", 120, 49.5, 187.0),
        ("map", 120, 187.0, 192.0),
        ("map", 1, 175.6, 175.6),
        ("product", 120, 192.0, 370.9),
        ("attention", 120, 370.9, 623.1),
        ("map", 64, 623.1, 627.6),
        ("map", 1, 600.9, 600.9),
        ("product", 96, 627.6, 726.9),
        ("map", 120, 726.9, 951.3),
        ("normalize", 120, 951.3, 1088.8),
        ("map", 120, 1088.8, 1095.5),
        ("map", 1, 1095.5, 1096.8),
        ("product", 96, 1096.8, 1308.9),
        ("map", 120, 1308.9, 1695.0),
        ("map", 120, 1695.0, 1698.1),
        ("map", 1, 1689.2, 1689.2),
        ("product", 108, 1698.1, 1935.0),
        ("map", 120, 1935.0, 2158.0),
    ],
}
HOST_US = {
    "eager": 228.35,
    "compiled": 90.53,
    "list": 39.9,
    "linear": 3.79,
}
# graph ends

# docs/measure/deals.cpp, 2027-01-02: how products are cut, in tiles and cores. The
# cores of a `rect` have the same rows of a, each other columns; a `share` of rects
# side by side has the same columns of b; `split`: the parts of k, summed at the end;
# `block`: rows, columns and channels (of `block_t` taps) at a time; `cores`: those
# with a part.
CUTS = {
    "128 x 896 x 128": {
        "rows": 4,
        "columns": 4,
        "channels": 28,
        "taps": 1,
        "cells": 1,
        "cells_x": 1,
        "cell": (4, 8),
        "rect": (1, 4),
        "split": (1, 2),
        "share": (4, 1),
        "block": (1, 1, 14),
        "block_t": 1,
        "down": 1,
        "across": 1,
        "slots": (1, 1),
        "held": (0, 0),
        "lanes": (1, 1),
        "stages": (0, 0),
        "swapped": 0,
        "gather": 0,
        "cores": 32,
        "words": 126,
    },
    "32 x 4096 x 4096": {
        "rows": 1,
        "columns": 128,
        "channels": 128,
        "taps": 1,
        "cells": 1,
        "cells_x": 1,
        "cell": (6, 10),
        "rect": (6, 5),
        "split": (1, 2),
        "share": (1, 1),
        "block": (1, 5, 8),
        "block_t": 1,
        "down": 1,
        "across": 1,
        "slots": (6, 6),
        "held": (0, 0),
        "lanes": (1, 2),
        "stages": (0, 0),
        "swapped": 1,
        "gather": 0,
        "cores": 60,
        "words": 126,
    },
    "1024 x 1024 x 1024": {
        "rows": 32,
        "columns": 32,
        "channels": 32,
        "taps": 1,
        "cells": 1,
        "cells_x": 1,
        "cell": (11, 8),
        "rect": (1, 8),
        "split": (1, 1),
        "share": (11, 1),
        "block": (3, 1, 32),
        "block_t": 1,
        "down": 1,
        "across": 4,
        "slots": (1, 4),
        "held": (1, 0),
        "lanes": (1, 1),
        "stages": (0, 0),
        "swapped": 0,
        "gather": 0,
        "cores": 88,
        "words": 126,
    },
    "4096 x 4096 x 4096": {
        "rows": 128,
        "columns": 128,
        "channels": 128,
        "taps": 1,
        "cells": 1,
        "cells_x": 1,
        "cell": (12, 10),
        "rect": (1, 10),
        "split": (1, 1),
        "share": (12, 1),
        "block": (6, 7, 8),
        "block_t": 1,
        "down": 2,
        "across": 2,
        "slots": (2, 2),
        "held": (0, 0),
        "lanes": (1, 1),
        "stages": (0, 0),
        "swapped": 0,
        "gather": 0,
        "cores": 120,
        "words": 126,
    },
    "128 x 256 x 256 to 768": {
        "rows": 1024,
        "columns": 24,
        "channels": 8,
        "taps": 1,
        "cells": 1,
        "cells_x": 1,
        "cell": (12, 10),
        "rect": (1, 5),
        "split": (1, 1),
        "share": (12, 1),
        "block": (2, 5, 8),
        "block_t": 1,
        "down": 22,
        "across": 1,
        "slots": (8, 1),
        "held": (0, 1),
        "lanes": (1, 1),
        "stages": (0, 0),
        "swapped": 0,
        "gather": 0,
        "cores": 120,
        "words": 126,
    },
    "3 x 3, 320 to 320, 64 x 64": {
        "rows": 128,
        "columns": 10,
        "channels": 10,
        "taps": 9,
        "cells": 1,
        "cells_x": 1,
        "cell": (11, 10),
        "rect": (1, 5),
        "split": (1, 1),
        "share": (11, 1),
        "block": (6, 2, 1),
        "block_t": 9,
        "down": 1,
        "across": 1,
        "slots": (3, 3),
        "held": (0, 0),
        "lanes": (1, 1),
        "stages": (1, 0),
        "swapped": 0,
        "gather": 1,
        "cores": 110,
        "words": 126,
    },
}

# docs/measure/lies.py on one card, 2027-01-02: (line, the result's shape, commands).
LIES = {
    "heads": [
        ("F.linear(x, w)", (1, 1024, 512), 1),
        (".view(b, n, h, d)", (1, 1024, 8, 64), 0),
        (".transpose(1, 2)", (1, 8, 1024, 64), 0),
        ("attention", (1, 8, 1024, 64), 1),
        (".transpose(1, 2).reshape(b, n, c)", (1, 1024, 512), 0),
        ("F.linear(y, w)", (1, 1024, 512), 1),
    ],
    "image": [
        ("F.conv2d(x, w)", (1, 320, 64, 64), 1),
        ("F.group_norm(y, 32)", (1, 320, 64, 64), 1),
        (".flatten(2).transpose(1, 2)", (1, 4096, 320), 0),
        ("attention", (1, 4096, 320), 1),
    ],
}
