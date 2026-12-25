"""Every number the figures show. Each names its row in docs/measured.md."""

# The words of the command for `self.qkv(x)` in examples/diffusion.py, as the planner
# gives them for 128 and for 160 images: how many, and which of them differ
# (docs/measure/words.cpp prints this and PRODUCT_ROWS).
WORDS = 106
# fmt: off
WORDS_THAT_DIFFER = [
    5, 23, 36, 47, 73, 81, 83, 84, 86, 90, 91, 93, 94, 95, 96, 98, 99, 100, 101, 102,
]
# fmt: on

# One training step of examples/diffusion.py (7.4 M parameters, 128 images) on one card,
# written by docs/measure/timeline.py. STEP: the step in 180 equal times, the kernel
# family that worked most in each (m map, r reduce, v move, p product, a attention, n
# normalize, s scatter). STAGES: (name, Python begins, ends, the card begins, ends), ms.
# LIST_LINES, LIST_CALLS: the most lines the queue held, and the calls Python is ahead
# when it is full. CLOSER: 31 calls in a row, (operator, family, given, begun, ended),
# in us.
# timeline begins
STEP_MS = 98.3
STEP = (
    "vmmmmmmmmmmmmammmmmmmmmmmmmmammmmmmmmmmmmmmammpmmmvvmrmrmmmm"
    "rmmrmmavvrmrvmrmmmmrmrmmpavrmmvmrmmmmrmmmmravvrmrmvmmmmmmmrm"
    "mavvrmmvmrpmmmrmrmmpavrrmrvmmmmmrmmrmravvrmrmmmmmmmmmmvvmmmm"
)
STAGES = [
    ("forward", 0.0, 6.8, 0.5, 28.2),
    ("backward", 6.8, 67.4, 24.9, 92.3),
    ("clip", 67.4, 92.7, 92.0, 96.7),
    ("update", 92.7, 95.8, 96.6, 98.3),
]
STEP_CALLS = 1468
LIST_LINES = 2041
LIST_CALLS = 272
WAITED_FOR_PYTHON_MS = 0.37
CLOSER = [
    ("linear", "p", 0, 2368, 2689),
    ("gelu", "m", 28, 2695, 3242),
    ("_to_copy", "m", 52, 66, 193),
    ("_to_copy", "m", 65, 173, 397),
    ("linear", "p", 83, 3250, 3516),
    ("mul", "m", 115, 3522, 3627),
    ("add", "m", 138, 3637, 3844),
    ("silu", "m", 167, 185, 404),
    ("_to_copy", "m", 187, 202, 413),
    ("_to_copy", "m", 198, 389, 538),
    ("_to_copy", "m", 210, 408, 545),
    ("linear", "p", 228, 3850, 3967),
    ("native_layer_norm", "n", 286, 3852, 4048),
    ("add", "m", 323, 3974, 4080),
    ("mul", "m", 347, 4082, 4287),
    ("add", "m", 364, 4294, 4496),
    ("_to_copy", "m", 404, 423, 556),
    ("_to_copy", "m", 419, 536, 562),
    ("_to_copy", "m", 431, 4503, 4631),
    ("linear", "p", 447, 4636, 4883),
    ("_scaled_dot_product_fused_attention_overrideable", "a", 501, 4889, 5243),
    ("_to_copy", "m", 556, 1292, 1414),
    ("_to_copy", "m", 571, 1294, 1420),
    ("linear", "p", 590, 5251, 5370),
    ("mul", "m", 622, 5376, 5487),
    ("add", "m", 646, 5496, 5705),
    ("native_layer_norm", "n", 678, 5711, 5899),
    ("add", "m", 712, 4059, 4092),
    ("mul", "m", 738, 5905, 6109),
    ("add", "m", 758, 6115, 6319),
    ("_to_copy", "m", 781, 2374, 2703),
]
# timeline ends

# A training step of examples/diffusion.py with 32.6 M parameters, seconds.
TRAINING = [("one card", 0.467), ("two cards", 0.31), ("V100", 0.70)]

# Kohaku-XL Zeta, 1024 x 1024, 28 steps, bf16, one card.
PICTURE_SECONDS = 9.3
# True while a number here has no row in docs/measured.md: the figures then say so.
DRAFT = True
# (what, on the card, beside it)
CARDS = [
    ("matrix product, 1024³", "41 µs", "TT-NN 92 µs"),
    ("SDXL U-Net, a step", "275 ms", "TT-NN: open"),
    ("SDXL VAE", "198 ms", "tt-xla: not finite"),
    ("held-out loss", "0.1507", "V100 0.1504"),
]

# Tile rows of the whole and of a core's block, for the two commands of WORDS.
PRODUCT_ROWS = [
    (1024, 9),
    (1280, 11),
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
STEP_ON_CARDS = [("7.4 M", 234, 162, 0), ("32.6 M", 467, 310, 0)]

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
