"""Every number the figures show. Each names its row in docs/measured.md."""

# The words of the command for `self.qkv(x)` in examples/diffusion.py, as the planner
# gives them for 128 and for 160 images: how many, and which of them differ.
WORDS = 106
WORDS_THAT_DIFFER = [5, 23, 36, 47, 73, 83, 86, 91, 93, 94, 95, 96, 99, 100, 101, 102]

# One training step on one card, cut into 180 equal times: the kernel family that worked
# most in each (m map, r reduce, v move, p product, a attention, n normalize).
STEP_NAME = "a vision transformer's"
STEP_MS = 59.2
STEP = (
    "vvvmmvammmmammmammmmmmmmammmammmmmmmrrvrmmmmprrrmmvmvrrrrrmr"
    "mmmrprrrrmvmvrrrrvrpmmmrrrrrmvmvrrrvrrrmmmrmrrrmmvvvrrrvvmpm"
    "mmrmrvrmvvvrrrrvmrmmmrprrrrmvavrrrrmmrrrmmmmmmmmmmvvvvmmmmmm"
)
STEP_PARTS = {"forward": 0.3, "backward": 10.6, "update": 52.3}  # begin, ms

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
PRODUCT_ROWS = [(1024, 13), (1280, 11)]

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
    "map": 206,
    "missing": 113,
    "move": 38,
    "normalize": 16,
    "product": 59,
    "random": 17,
    "reduce": 94,
    "scatter": 27,
    "view": 93,
}

# A training step of examples/diffusion.py: (model, ms on one card, ms on two, MB that
# cross the links a step).
STEP_ON_CARDS = [("7.4 M", 234, 162, 0), ("32.6 M", 467, 310, 0)]
