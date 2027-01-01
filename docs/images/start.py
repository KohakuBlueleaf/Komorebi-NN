"""docs/images/start-pictures-{light,dark}.svg: what examples/diffusion.py draws
while it learns. python docs/images/start.py"""

import measured
from card import (
    BOX_X,
    RIGHT,
    panel_frame,
    write_panels,
)
from draw import picture

LEFT = BOX_X + 14
END = RIGHT - 14
HUE = "a"


def panel_pictures(s, y):
    """The same four classes while the network learns."""
    c, shown = s.c, measured.FIRST_RUN
    side = (END - LEFT - 3 * 14) / 4
    height = 40 + side + 66
    panel_frame(
        s, y, height, "noise becomes planes, cars, horses and ships", "one card", HUE
    )
    s.add(
        f'<svg x="{LEFT}" y="{y + 36}" width="{END - LEFT}" height="{side:.1f}" '
        f'viewBox="0 0 {END - LEFT} {side:.1f}">'
    )
    for k in range(4):  # the file holds the four side by side
        x = k * (side + 14)
        s.add(
            f'<svg x="{x:.1f}" y="0" width="{side:.1f}" height="{side:.1f}" '
            f'viewBox="{128 * k} 0 128 128"><image width="512" height="128" '
            f'href="{picture("first.png")}"/></svg>'
        )
    s.add("</svg>")
    for k, (step, loss, held) in enumerate(shown):
        x, ty = LEFT + k * (side + 14), y + 36 + side + 18
        s.text(x, ty, f"step {step}", 12.5, None, True)
        if loss:
            s.text(x + side, ty, f"loss {loss:.4f}", 12, c[HUE][0], anchor="end")
            s.text(x, ty + 17, f"held-out images {held:.4f}", 12, c["mute"])
        else:
            s.text(x, ty + 17, "nothing learned: its noise", 12, c["mute"])
    return height


FIGURES = {
    "start-pictures": (
        panel_pictures,
        "Noise becomes pictures over 400 steps of training",
        (),
    ),
}


if __name__ == "__main__":
    write_panels(FIGURES)
