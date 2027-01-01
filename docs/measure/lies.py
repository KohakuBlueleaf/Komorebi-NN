"""How many commands each line makes that only looks at a result another way, and how
many the calls between them (docs/images/lies.py), on one card:

    python docs/measure/lies.py
"""

import torch
import torch.nn.functional as F

import komorebi_nn

BATCH, TOKENS, HEADS, WIDE = 1, 1024, 8, 64
CHANNELS, SIDE = 320, 64


def heads(x, w):
    """A projection, its heads, an attention, the heads joined: (line, result)."""
    b, n, h, d, c = BATCH, TOKENS, HEADS, WIDE, HEADS * WIDE
    y = F.linear(x, w)
    yield "F.linear(x, w)", y
    y = y.view(b, n, h, d)
    yield ".view(b, n, h, d)", y
    y = y.transpose(1, 2)
    yield ".transpose(1, 2)", y
    y = F.scaled_dot_product_attention(y, y, y)
    yield "attention", y
    y = y.transpose(1, 2).reshape(b, n, c)
    yield ".transpose(1, 2).reshape(b, n, c)", y
    yield "F.linear(y, w)", F.linear(y, w)


def image(x, w, scale):
    """A convolution's image, a norm, its pixels as the tokens of an attention."""
    y = F.conv2d(x, w, padding=1)
    yield "F.conv2d(x, w)", y
    y = F.group_norm(y, 32, scale, scale)
    yield "F.group_norm(y, 32)", y
    y = y.flatten(2).transpose(1, 2)
    yield ".flatten(2).transpose(1, 2)", y
    yield "attention", F.scaled_dot_product_attention(y, y, y)


def commands(lines):
    """Each line with the commands the card ran for it, and its result's shape."""
    out = []
    while True:
        with komorebi_nn.profile() as p:
            found = next(lines, None)
        if found is None:
            return out
        line, y = found
        ran = [(c.kernel, c.cores) for c in p.commands]
        out.append((line, tuple(y.shape), len(ran), ran))


def main():
    """Runs both twice, for what is made once, and prints the second."""

    def made(*shape):
        return torch.randn(shape).to("tt", torch.bfloat16)

    wide = HEADS * WIDE
    x, w = made(BATCH, TOKENS, wide), made(wide, wide)
    kernel, scale = made(CHANNELS, CHANNELS, 3, 3), made(CHANNELS)
    picture = made(1, CHANNELS, SIDE, SIDE).to(memory_format=torch.channels_last)
    picture = F.conv2d(picture, kernel, padding=1)  # lies as a convolution leaves it
    with torch.no_grad():
        for _ in range(2):
            found = commands(heads(x, w)), commands(image(picture, kernel, scale))
    for rows in found:
        for row in rows:
            print(row)


if __name__ == "__main__":
    main()
