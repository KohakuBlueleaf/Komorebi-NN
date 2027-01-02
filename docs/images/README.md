# The figures

A figure is made by its script, in light and in dark: `python docs/images/call.py` writes every `call-*.svg` here.
Colours, families and letters are in [draw.py](draw.py); the card, panels, arrows and keys in [card.py](card.py); the
numbers in [measured.py](measured.py), which [the measuring scripts](../measure) fill.

The scripts need `pip install fonttools` and two fonts, both under the SIL Open Font License:
[Inter](https://github.com/rsms/inter) (`Inter-Medium.otf`, `Inter-Bold.otf`) and
[JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) (`JetBrainsMono-Regular.ttf`, `JetBrainsMono-Bold.ttf`).
They are looked for in the system's font folders and in those of `FIGURE_FONTS`. Letters are drawn as outlines, so a
reader needs neither.

[whole.py](whole.py) draws what the README opens with, [own_cut.py](own_cut.py) two cuts of one
kernel's tiles for the cores, [usability.py](usability.py) a formula as a kernel and the call
closer up, [mark.py](mark.py) the mark. `<name>-tall-*.svg` is a
figure's form for narrow screens.

[flow.py](flow.py) draws the whole way of a call, [goes_on.py](goes_on.py) a core between two kernels,
[units.py](units.py) the processors inside one, [graphs.py](graphs.py) a block in eager and compiled, [cuts.py](cuts.py) how
products are cut for the cores, [lies.py](lies.py) a storage and the views of it.
