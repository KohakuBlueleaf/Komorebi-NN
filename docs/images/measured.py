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
# (what, on the card, beside it)
CARDS = [
    ("U-Net step", "275 ms", "Kohaku-TT 334 ms"),
    ("VAE decode", "198 ms", "Kohaku-TT 665 ms"),
    ("held-out loss", "0.1507", "V100 0.1504"),
    ("torch's samples", "38,738 run", "0 wrong"),
]

# Tile rows of the whole and of a core's block, for the two commands of WORDS.
PRODUCT_ROWS = [(1024, 13), (1280, 11)]
