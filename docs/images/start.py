"""docs/images/start-{light,dark}.svg: examples/diffusion.py from its start: the lines
that name the device, the pictures it draws while it learns, where its time goes.
python docs/images/start.py"""

import measured
from card import (
    BOX_X,
    RIGHT,
    code_rows,
    lines,
    panel_frame,
    width,
    write_panels,
)
from draw import picture

LEFT = BOX_X + 14
END = RIGHT - 14
HUE = "a"


def panel_lines(s, y):
    """What makes it run on the card."""
    height = 164
    said = "an ordinary PyTorch script; the device has a name"
    panel_frame(s, y, height, said, "examples/diffusion.py", HUE)
    rows = lines(
        "examples/diffusion.py",
        (
            'parser.add_argument("--device", default="tt")',
            True,
            "tt",
            "or cuda, or cpu",
        ),
        None,
        ("model = DiT(args.width, args.depth, args.width // 64).to(device)", False),
        None,
        (
            "with torch.autocast(device, dtype=torch.bfloat16):",
            True,
            "bf16",
            "the matrix unit's format",
        ),
        ("    loss = flow_loss(model, batch, labels)", False),
    )
    code_rows(s, LEFT + 10, y + 36, HUE, rows, limit=END)
    return height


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


def panel_time(s, y):
    """The run's own time, from the command to its end."""
    c, spans = s.c, measured.FIRST_SPANS
    height = 118
    whole = sum(seconds for _, seconds in spans)
    said = f"the whole run: {whole:.0f} seconds"
    panel_frame(s, y, height, said, "400 steps of 128 images", HUE)
    hues = {
        "start": ("g", 0),
        "steps": (HUE, 0),
        "held-out images": ("w", 0),
        "pictures": ("m", 0),
    }
    x, scale = LEFT, (END - LEFT) / whole
    total = {}
    for name, seconds in spans:
        hue, shade = hues[name]
        s.rect(x, y + 38, max(seconds * scale - 1, 1), 30, c[hue][shade], rx=0)
        x += seconds * scale
        total[name] = total.get(name, 0) + seconds
    x = LEFT
    for name, seconds in total.items():
        s.rect(x, y + 84, 12, 12, c[hues[name][0]][0], rx=2)
        said = f"{name} {seconds:.0f} s"
        s.text(x + 18, y + 94, said, 12)
        x += 44 + width(said)
    return height


FIGURES = {
    "start-lines": (
        panel_lines,
        "The lines of examples/diffusion.py that name the device",
        (),
    ),
    "start-pictures": (
        panel_pictures,
        "Noise becomes pictures over 400 steps of training",
        (),
    ),
    "start-time": (
        panel_time,
        "The whole run of examples/diffusion.py in one minute",
        (),
    ),
}


if __name__ == "__main__":
    write_panels(FIGURES)
