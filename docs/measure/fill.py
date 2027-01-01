"""Writes what the scripts of this folder measured into the README, docs/measured.md,
docs/internals/kernels.md and docs/images/measured.py:

    python docs/measure/fill.py RECORDS

RECORDS holds what they printed, on one build. What is not there stays as it is:

    models-*.txt    models.py; of several runs of a model, a sweep's too, the median
    sweep-*.txt     models.py --steps 6 --batches 16,32,64,128,256,512,1024 dit
    ops/            operators.py --out RECORDS/ops --tag=-1, and so on, its three sets,
                    with --device tt and ttnn: the median; then with --check
    attention*.txt  attention.py, conv_gradients.py and linear_gradients.py, each some
    conv_gradients*.txt  linear_gradients*.txt                 times: the median
    where-*.txt     where.py
    shares-*.txt    steps.py --width 256 --depth 6 --shares, on one card and on two
    profile.txt     steps.py --width 256 --depth 6 --profile

timeline.py writes its own part of measured.py: run that before. Afterwards draw the
figures. A number inside a sentence is found by the sentence, in SENTENCES: one that was
changed since stops the script. It prints the sentences whose numbers moved, for the
words around a number ("half", "nearly") are a person's to judge."""

import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
README, PAGE = REPO / "README.md", REPO / "docs/measured.md"
NUMBERS = REPO / "docs/images/measured.py"
KERNELS = REPO / "docs/internals/kernels.md"
sys.path[:0] = [str(Path(__file__).parent), str(NUMBERS.parent)]

# models.py's name: the row's name in the tables, and in the README's first one.
MODELS = {
    "unet": (
        "SDXL U-Net, a step with guidance",
        "SDXL U-Net, a step with guidance, 1024 x 1024",
    ),
    "unet-compiled": (
        "SDXL U-Net, its blocks compiled",
        "The same with its blocks compiled",
    ),
    "vae": ("SDXL VAE, decoding", "SDXL VAE, decoding 1024 x 1024"),
    "vit32": ("ViT-B/16, 32 images", None),
    "vit1": ("ViT-B/16, one image", None),
    "dit": (
        "Diffusion transformer, 7.4 M",
        "Training a diffusion transformer, 7.4 M parameters, a step of 128 images",
    ),
    "dit-large": ("Diffusion transformer, 32.6 M", "The same with 32.6 M parameters"),
    "classifier": ("Vision transformer, 4.8 M", None),
    "language": ("Language model, 4.8 M", None),
    "resnet": ("ResNet-18, 11.2 M", None),
}
OWN_BATCH = {
    "unet": 2, "unet-compiled": 2, "vae": 1,
    "vit32": 32, "vit1": 1, "dit": 128, "dit-large": 128,
    "classifier": 256, "language": 64, "resnet": 128,
}  # fmt: skip
WHERE = {
    "unet": "SDXL U-Net",
    "vae": "SDXL VAE",
    "vit32": "ViT-B/16, 32 images",
    "dit": "diffusion, training",
}
PRODUCTS = (  # the rows of docs/images/measured.py's PRODUCT_TIMES
    "matmul 1024 x 1024 x 1024",
    "matmul 4096 x 4096 x 4096",
    "conv2d 3x3, 320 ch, 64 x 64",
    "conv2d 3x3, 512 ch, 64 x 64",
    "conv2d 3x3, 1280 ch, 32 x 32",
)
NONE = ("", "-", "–", "not measured yet")


def said(value):
    """A time as the tables have it."""
    return f"{value:,.1f}" if value < 1000 else f"{value:,.0f}"


def number(cell):
    """A cell's number, or None."""
    cell = cell.replace("**", "").replace("&nbsp;", " ").replace(",", "")
    cell = re.sub(r" (ms|s|%)$", "", cell.strip())
    return None if cell in NONE else float(cell)


class Page:
    """A text whose tables and sentences are filled."""

    def __init__(self, path):
        self.path, self.text = path, path.read_text()

    def rows(self, header):
        """(the line's place, its cells) of each row under the line `header` begins."""
        lines = self.text.split("\n")
        found = [i for i, line in enumerate(lines) if line.startswith(header)]
        if len(found) != 1:
            raise SystemExit(f"{self.path.name}: {len(found)} tables begin {header!r}")
        at, names = found[0], [c.strip() for c in lines[found[0]].split("|")[1:-1]]
        out = []
        for i in range(at + 2, len(lines)):
            if not lines[i].startswith("|"):
                break
            cells = [c.strip() for c in lines[i].split("|")[1:-1]]
            out.append((i, dict(zip(names, cells, strict=True))))
        return out

    def line(self, place, text):
        """Puts `text` in the line `place`."""
        lines = self.text.split("\n")
        lines[place] = text
        self.text = "\n".join(lines)

    def put(self, header, key, new, fastest=()):
        """Puts `new` into the row whose first cells are `key`; the least of the
        columns `fastest` is bold."""
        mine = [
            (i, row)
            for i, row in self.rows(header)
            if tuple(row.values())[: len(key)] == key
        ]
        if len(mine) != 1:
            raise SystemExit(f"{self.path.name}, {header!r}: {len(mine)} rows of {key}")
        at, row = mine[0]
        row.update(new)
        times = [number(row[c]) for c in fastest]
        for column, value in zip(fastest, times, strict=True):
            if value is not None:
                cell = row[column].replace("**", "")
                best = value == min(t for t in times if t is not None)
                row[column] = f"**{cell}**" if best else cell
        lines = self.text.split("\n")
        lines[at] = "| " + " | ".join(row.values()) + " |"
        self.text = "\n".join(re.sub(r"\|  (?=\|)", "| ", line) for line in lines)
        return row

    def fill(self, sentence, values):
        """Puts `values` into the text's one place that reads as `sentence`."""
        parts = re.split(r"\{(\w+)(?::([^}]*))?\}", sentence)
        pattern = ""
        for i, part in enumerate(parts):
            if i % 3 == 0:
                pattern += r"\s+".join(map(re.escape, re.split(r"\s+", part)))
            elif i % 3 == 1:
                pattern += r"([\d.,]*\d)"
        found = list(re.finditer(pattern, self.text))
        if len(found) != 1:
            raise SystemExit(f"{self.path.name}: {len(found)} times: {sentence}")
        if any(name not in values for name in parts[1::3]):
            return
        whole, out, at = found[0], "", found[0].start()
        for i, (name, form) in enumerate(zip(parts[1::3], parts[2::3], strict=True)):
            out += self.text[at : whole.start(i + 1)] + format(values[name], form or "")
            at = whole.end(i + 1)
        out += self.text[at : whole.end()]
        if out != whole.group():
            print(f"{self.path.name}: {' '.join(out.split())}")
        self.text = self.text[: whole.start()] + out + self.text[whole.end() :]


def read_models(folder, pattern):
    """{(model, cards, batch): (the runs' medians, the most memory in MiB)}."""
    runs = {}
    for file in sorted(folder.glob(pattern)):
        for line in file.read_text().splitlines():
            cells = line.split("\t")
            if len(cells) == 11 and cells[1] == "tt":
                if cells[10] != "finite":
                    raise SystemExit(f"{file.name}: {line}")
                key = cells[0], int(cells[2]), int(cells[4])
                times, memory = runs.setdefault(key, ([], []))
                times.append(float(cells[5]))
                memory.append(int(cells[9]))
    return {key: (times, max(memory)) for key, (times, memory) in runs.items()}


def fill_models(readme, page, folder):
    """The tables of whole models, of memory and of batches; {(model, cards, batch):
    ms}."""
    runs, sweeps = (read_models(folder, f"{of}-*.txt") for of in ("models", "sweep"))
    for key in runs.keys() & sweeps.keys():  # one time for one thing
        runs[key][0].extend(sweeps[key][0])
        sweeps[key] = runs[key]
    for name, (row, first) in MODELS.items():
        new = {}
        for cards, column in ((1, "One card"), (2, "Two cards")):
            if (name, cards, OWN_BATCH[name]) in runs:
                times, memory = runs[name, cards, OWN_BATCH[name]]
                new[column] = statistics.median(times)
                if cards == 1:
                    cell = {"One card, MiB": f"{memory:,}"}
                    page.put("| Program | Batch | One card, MiB", (row,), cell)
        if not new:
            continue
        cells = {column: said(ms) for column, ms in new.items()}
        for doc, header, v100 in (
            (readme, "| Program, ms a step |", "V100"),
            (page, "| Program | Batch | One card | Two cards |", "V100, fp16"),
        ):
            there = doc.put(header, (row,), cells, ("One card", "Two cards", v100))
            if number(there[v100]):
                share = number(there["One card"]) / number(there[v100])
                doc.put(header, (row,), {"Card / V100": f"{share:.2f}"})
        if first:
            cells = {c: f"{number(ms):.0f}&nbsp;ms" for c, ms in cells.items()}
            times = ("One card", "Two cards", "V100")
            readme.put("| Program | One card |", (first,), cells, times)
    header = "| Program | Batch | One card | V100, fp16 | Card / V100 |"
    for (name, _, size), (times, _) in sweeps.items():
        key, ms = (MODELS[name][0], str(size)), statistics.median(times)
        mine = [r for _, r in page.rows(header) if tuple(r.values())[:2] == key]
        share = round(ms, 1) / number(mine[0]["V100, fp16"])
        cells = {"One card": said(ms), "Card / V100": f"{share:.2f}"}
        page.put(header, key, cells)
    return {key: times for key, (times, _) in runs.items()}


def read_operators(folder, long=False):
    """{name: {layout: microseconds, the median of the runs}} of ours and {name: the
    least}; {name: [(us, way, error)]} of TT-NN's ways, the fastest first."""
    from operators import most, read, read_ttnn  # noqa: PLC0415

    times, least, ttnn = {}, {}, {}
    for name, layout, us, _, bound, _ in read(folder, "tt", long):
        times.setdefault(name, {}).setdefault(layout, []).append(float(us))
        least[name] = float(bound)
    times = {
        name: {layout: statistics.median(runs) for layout, runs in layouts.items()}
        for name, layouts in times.items()
    }
    others, errors = read_ttnn(folder, long)
    for name, ways in others.items():
        for way, runs in ways.items():
            called, traced = (
                statistics.median(each) for each in list(zip(*runs, strict=True))[:2]
            )
            said = way + (", traced" if traced < called else "")
            row = min(called, traced), said, errors[name, way]
            ttnn.setdefault(name, []).append(row)
        # the fastest first, those that are too far off behind them
        ttnn[name].sort(key=lambda row, name=name: (row[2] > most(name), row[0]))
    return times, least, ttnn


def in_dram(ways):
    """The fastest way that keeps its tensors in DRAM."""
    return next(row for row in ways if "L1" not in row[1])


def fill_operators(readme, page, kernels, folder):
    """The tables of single operators; the numbers of the sentences beside them."""
    from operators import CASES  # noqa: PLC0415

    times, least, ttnn = read_operators(folder / "ops")
    for name in CASES:
        if name not in times:
            continue
        each = {k: us for k, us in times[name].items() if k != "in a chain"}
        us = min(each.values())
        part = 100 * least[name] / us
        cells = {"Komorebi-NN": said(us)}
        if name in ttnn:
            cells["TT-NN, in DRAM"] = said(in_dram(ttnn[name])[0])
            cells["TT-NN, fastest"] = said(ttnn[name][0][0])
            cell = {
                "TT-NN's fastest setting": ttnn[name][0][1],
                "TT-NN": f"{ttnn[name][0][2]:.1e}",
            }
            page.put("| Operator | TT-NN's fastest", (name,), cell)
        rivals = ("Komorebi-NN", "TT-NN, in DRAM", "TT-NN, fastest")
        readme.put("| Operator, µs", (name,), cells, (*rivals, "V100, fp16"))
        if not name.startswith(("gather", "sort", "topk")):  # more than their bytes
            cells["The least"] = said(least[name])
            cells["Share"] = f"{part:.0f} %"
        header = "| Operator | Komorebi-NN | The least"
        page.put(header, (name,), cells, (*rivals, "V100, fp16"))
        if "channels_last" in each:
            cells = {
                "Komorebi-NN, as made": said(each["as made"]),
                "channels_last": said(each["channels_last"]),
            }
            fill_layout(page, name, cells)
    errors = {}
    for line in (folder / "ops/errors.txt").read_text().splitlines():
        side, name, _, error = line.split("\t")
        if side == "tt":
            errors[name] = max(float(error), errors.get(name, 0.0))
    for name in CASES:
        if name in errors:
            cell = {"Error: Komorebi-NN": f"{errors[name]:.1e}"}
            page.put("| Operator | TT-NN's fastest", (name,), cell)
    fill_long(page, folder / "ops", times, ttnn)
    fill_loose(page, times, ttnn, errors)
    fill_sizes(page, times, ttnn)
    fill_orders(kernels, times, ttnn)


def fill_long(page, folder, times, ttnn):
    """The table of the operators that take longer once the card has lowered its
    clock."""
    from operators import CASES, clocks  # noqa: PLC0415

    after, _, theirs = read_operators(folder, long=True)
    ours_at, theirs_at = clocks(folder, "tt"), clocks(folder, "ttnn")
    lines = []
    for name in CASES:
        if name not in after or name not in theirs:
            continue
        layouts = after[name]
        best = min(layouts, key=layouts.get)
        fresh = min(us for k, us in times[name].items() if k != "in a chain")
        dram, fast = in_dram(theirs[name]), theirs[name][0]
        before = in_dram(ttnn[name])[0], ttnn[name][0][0]
        pairs = (layouts[best], fresh), (dram[0], before[0]), (fast[0], before[1])
        if all(us / was < 1.05 for us, was in pairs):
            continue
        cells = [said(layouts[best]), f"{ours_at[name, best]:.0f}"]
        for us, way, _ in (dram, fast):
            cells += [said(us), f"{theirs_at[name, way.removesuffix(', traced')]:.0f}"]
        share = layouts[best] / dram[0]
        cells.append("even" if abs(share - 1) < 0.03 else f"{share:.2f}")
        lines.append(f"| {name} | {' | '.join(cells)} |")
    if lines:
        replace_rows(page, "| Operator, after 3 s |", lines)


def fill_loose(page, times, ttnn, errors):
    """The table of what TT-NN does faster than we do, but too far off to count."""
    from operators import CASES, most  # noqa: PLC0415

    lines = []
    for name in CASES:
        if name not in times or name not in ttnn:
            continue
        ours = min(us for k, us in times[name].items() if k != "in a chain")
        us, way, error = min(ttnn[name])
        if error > most(name) and us < ours < ttnn[name][0][0]:
            cells = f"{said(ours)} | {errors[name]:.1e} | {said(us)} | {error:.1e}"
            lines.append(f"| {name} | {cells} | {way} |")
    replace_rows(page, "| Operator | Komorebi-NN | Error | TT-NN | Error |", lines)


def fill_picture(readme, page, folder):
    """The table of one SDXL picture: the median of the runs' second pictures."""
    for row, files in (
        ("one card, bf16", "picture[0-9].txt"),
        ("one card, bf16, HiFi3", "picture-hifi3*.txt"),
    ):
        runs = []
        for file in folder.glob(files):
            text = re.sub(r"(?m)^clock.*\n", "", file.read_text())
            if found := re.search(
                r"second picture ([\d.]+) s; a step ([\d.]+) ms; decoding, with its way"
                r" to the host, (\d+) ms\n([\d.]+) of 255",
                text,
            ):
                runs.append([float(x) for x in found.groups()])
        if not runs:
            continue
        whole, step, last, apart = (
            statistics.median(x) for x in zip(*runs, strict=True)
        )
        cells = {
            "Picture, s": f"{whole:.2f}",
            "A step, ms": f"{step:.1f}",
            "Decoding, ms": f"{last:.0f}",
            "Pixels apart": f"{apart:.2f}",
        }
        for doc in (readme, page):
            doc.put("| Device | Picture, s |", (row,), cells)


def fill_sizes(page, times, ttnn):
    """The table of a few operators from few rows to many."""
    from operators import SIZES  # noqa: PLC0415

    rows = {}
    for name in SIZES:
        if name not in times or name not in ttnn:
            return
        what, size = re.match(r"(.*?) ((?:1 x 20 x )?\d+) x", name).groups()
        rows.setdefault(what, []).append((int(size.split()[-1]), name))
    lines = []
    for what, sizes in rows.items():
        for count, name in sizes:
            one, chain = times[name]["as made"], times[name].get("in a chain")
            other = in_dram(ttnn[name])[0]
            cells = (said(one), said(chain) if chain else "-", said(other))
            share = (chain or one) / other
            ratio = "even" if abs(share - 1) < 0.03 else f"{share:.2f}"
            lines.append(f"| {what} | {count:,} | {' | '.join(cells)} | {ratio} |")
    replace_rows(page, "| Operator | Rows | Komorebi-NN | In a chain", lines)


def fill_orders(kernels, times, ttnn):
    """The kernels' page's tables of topk, sort and the running sum."""

    def cell(name):
        one = times[name]["as made"]
        return f"{one:,.0f} / {in_dram(ttnn[name])[0]:,.0f}"

    if "topk 50 of 32 x 320" not in times or "topk 50 of 32 x 320" not in ttnn:
        return
    lines = [
        f"| {rows:,} rows | " + " | ".join(
            cell(f"topk 50 of {rows} x {wide}") for wide in (320, 1280)
        ) + " |"
        for rows in (32, 512, 2048, 16384)
    ]  # fmt: skip
    replace_rows(kernels, "| One P150A, us of a topk 50 of bf16 rows", lines)
    shapes = [f"{rows} x {wide}" for rows in (1, 8) for wide in (32000, 151936)]
    lines = []
    for what, name in (
        ("topk 50", "topk 50 of {}"),
        ("sort, descending", "sort {}, descending"),
        ("cumsum", "cumsum {}"),
    ):
        for dtype, end in (("bf16", ""), ("fp32", ", fp32")):
            cells = " | ".join(cell(name.format(shape) + end) for shape in shapes)
            lines.append(f"| {what}, {dtype} | {cells} |")
    replace_rows(kernels, "| One P150A, us of a call in a row, ours / TT-NN's", lines)


def fill_kernels(kernels, folder):
    """The kernels' page's tables of attention and of the gradients of products."""
    forward, heads = {}, {}
    for file in folder.glob("attention*.txt"):
        for line in file.read_text().splitlines():
            if found := re.match(r"(.*?): waited for (.*)", line):
                name = found[1].replace(" causal", ", causal")
                times = re.findall(r"([\d.]+) us", found[2])
                forward.setdefault(name, []).append([float(us) for us in times])
            elif found := re.match(r"(.*?) (one kernel|composed) .* us (.*) us", line):
                both = heads.setdefault(found[1], {}).setdefault(found[2], [])
                both.append(float(found[3].replace(",", "")))

    def middle(runs):
        return [statistics.median(each) for each in zip(*runs, strict=True)]

    for i, row in kernels.rows("| Heads x queries x keys |") if forward else ():
        name = row["Heads x queries x keys"]
        cells = " | ".join(said(us) for us in middle(forward[name]))
        kernels.line(i, f"| {name} | {cells} |")
    header = "| Batch x heads x queries x keys x width |"
    for i, row in kernels.rows(header) if heads else ():
        name, commands = list(row.values())[:2]
        times = (heads[name][way] for way in ("one kernel", "composed"))
        cells = " | ".join(f"{statistics.median(runs):,.0f}" for runs in times)
        kernels.line(i, f"| {name} | {commands} | {cells} |")
    for stem, header in (
        ("conv_gradients", "| Images, side, channels, kernel, stride | Weight |"),
        ("linear_gradients", "| Rows, inputs to outputs | Weight |"),
    ):
        rows = {}
        for file in folder.glob(f"{stem}*.txt"):
            for line in file.read_text().splitlines():
                name, *cells = [cell.strip() for cell in line.split("|")[1:-1]] or [""]
                if cells and re.match(r"[\d,.]+$", cells[0]):
                    rows.setdefault(name, []).append([number(cell) for cell in cells])
        if rows:
            lines = [
                f"| {name} | {' | '.join(f'{us:,.0f}' for us in middle(runs))} |"
                for name, runs in rows.items()
            ]
            replace_rows(kernels, header, lines)


def replace_rows(page, header, lines):
    """Puts `lines` in the place of all rows of a table."""
    text = page.text.split("\n")
    found = [i for i, line in enumerate(text) if line.startswith(header)]
    if len(found) != 1:
        raise SystemExit(f"{page.path.name}: {len(found)} tables begin {header!r}")
    begin = end = found[0] + 2
    while text[end].startswith("|"):
        end += 1
    text[begin:end] = lines
    page.text = "\n".join(text)


def fill_layout(page, name, cells):
    """The row of an image's two layouts; both devices' columns are named alike."""
    lines = page.text.split("\n")
    at = lines.index(
        "| Operator | Komorebi-NN, as made | channels_last | V100, fp16, as made |"
        " channels_last |"
    )
    row = next(i for i in range(at, len(lines)) if lines[i].startswith(f"| {name} |"))
    old = lines[row].split(" | ")
    lines[row] = " | ".join([old[0], *cells.values(), *old[3:]])
    page.text = "\n".join(lines)


def fill_where(readme, page, folder):
    """A step's time by family, and its longest calls."""
    for name, row in WHERE.items():
        if not (folder / f"where-{name}.txt").exists():
            continue
        text = (folder / f"where-{name}.txt").read_text()
        top, calls = (part.splitlines() for part in text.strip().split("\n\n"))
        found = {line.split("\t")[0]: line.split("\t")[1:] for line in top}
        step, commands = found.pop("step")
        cells = {"Step": f"{float(step):.1f}", "Commands": commands}
        columns = page.rows("| Program | Step | Commands |")[0][1]
        for family in list(columns)[3:]:
            ms = float(found.pop(family, ["0"])[0])
            cells[family] = f"{ms:.1f}" if ms else "0"
        if found:
            raise SystemExit(f"where-{name}.txt: no column for {list(found)}")
        page.put("| Program | Step | Commands |", (row,), cells)
        cells.pop("scatter")
        readme.put("| ms | Step |", (row,), cells)
        rows = []
        for line in calls[:10]:
            ms, often, family, call = line.split("\t")
            rows.append(f"| {float(ms):.1f} | {often} | {family} | {call} |")
        place = list(WHERE).index(name)
        header = "| ms | Commands | Family | Call |\n|---:|---:|---|---|\n"
        begins = [m.end() for m in re.finditer(re.escape(header), page.text)]
        end = re.compile(r"(\|.*\n)*").match(page.text, begins[place]).end()
        rows = "\n".join(rows) + "\n"
        page.text = page.text[: begins[place]] + rows + page.text[end:]


def fill_profile(readme, folder):
    """The README's lines of a printed profile: the first five, and the two of idle."""
    if not (folder / "profile.txt").exists():
        return
    lines = (folder / "profile.txt").read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if ", a step of 20, on 1 card" in line)
    whole = lines[at:]
    ends = [line for line in whole if line.startswith("idle")]
    shown = "\n".join([*whole[:7], "...", *ends])
    readme.text, count = re.subn(
        r"(?<=```\n)[\d.]+ ms, a step of 20, on 1 card\n.*?(?=\n```)",
        lambda _: shown,
        readme.text,
        flags=re.S,
    )
    if count != 1:
        raise SystemExit(f"README.md shows {count} profiles")


def read_shares(folder):
    """{(cards, images): (on the images, on the parameters, exchanges, Python, rest)}"""
    out = {}
    for file in folder.glob("shares-*.txt"):
        for line in file.read_text().splitlines():
            if line.startswith("shares\t"):
                _, images, cards, *parts = line.split("\t")
                times = tuple(float(part.split()[1]) for part in parts)
                out[int(cards), int(images)] = times
    return out


def write_numbers(page, runs, shares):
    """The part of docs/images/measured.py that this script writes; its values."""
    import measured  # noqa: PLC0415

    models = {
        row["Program"]: tuple(
            number(row[c]) for c in ("One card", "Two cards", "V100, fp16")
        )
        for _, row in page.rows("| Program | Batch | One card | Two cards |")
    }
    operators = {
        row["Operator"]: tuple(
            number(row[c]) for c in ("Komorebi-NN", "TT-NN, fastest", "V100, fp16")
        )
        for _, row in page.rows("| Operator | Komorebi-NN | The least")
    }
    gain, spread = measured.GAIN, measured.SMALL_SPREAD
    if ("dit", 2, 32) in runs:
        sweep = {
            int(row["Batch"]): number(row["One card"])
            for _, row in page.rows("| Program | Batch | One card | V100, fp16 | Card")
            if row["Program"] == MODELS["dit"][0]
        }
        gain = [
            ("language.py", "64 texts", *models[MODELS["language"][0]][:2]),
            ("classifier.py", "256 images", *models[MODELS["classifier"][0]][:2]),
            ("diffusion.py", "128 images", *models[MODELS["dit"][0]][:2]),
        ]
        for images in (32, 512):
            two = round(statistics.median(runs["dit", 2, images]), 1)
            gain.append(("diffusion.py", f"{images} images", sweep[images], two))
        gain.sort(key=lambda row: row[3] / row[2])
        small = runs["dit", 2, 32]
        spread = len(small), round(min(small)), round(max(small))
    split, four = measured.SHARED_OUT, measured.FOUR_IMAGES
    if shares:
        split = [(n, shares[1, n], shares[2, n]) for n in (128, 512)]
        four = shares[2, 4]
    text = "# One card, two, a V100 in fp16: ms a step.\nMODELS_MS = {\n"
    text += "".join(f'    "{name}": {times},\n' for name, times in models.items())
    text += "}\n# Ours, TT-NN's fastest, a V100 in fp16: us a call.\nOPERATORS_US = {\n"
    text += "".join(f'    "{name}": {times},\n' for name, times in operators.items())
    text += (
        "}\n# A step's ms on one card and on two: (images, each the work on the images,"
    )
    text += (
        "\n# the norm of the gradients with AdamW and the average, the exchanges, the"
    )
    text += (
        "\n# wait for Python, the rest); then 4 images on two cards.\nSHARED_OUT = [\n"
    )
    text += "".join(f"    {row},\n" for row in split)
    text += f"]\nFOUR_IMAGES = {four}\n"
    text += (
        "# (program, images or texts, ms on one card, on two); runs with 32 images on\n"
    )
    text += "# two cards: how many, the least, the most.\nGAIN = [\n"
    text += "".join(f"    {row},\n" for row in gain).replace("'", '"')
    text += f"]\nSMALL_SPREAD = {spread}\n"
    whole = NUMBERS.read_text()
    whole, count = re.subn(
        r"(?<=# filled begins\n).*?(?=# filled ends\n)",
        lambda _: text,
        whole,
        flags=re.S,
    )
    if count != 1:
        raise SystemExit("docs/images/measured.py has no place for them")
    NUMBERS.write_text(whole)
    return models, operators, gain, split, four


# Pieces of the README's text, each there once, with the names of their numbers.
SENTENCES = (
    # the teaser
    "Below, one training step of {step:.0f} ms on three lines",
    "on a V100 in float16: {dit1:.0f}, {dit2:.0f} and {dit0:.0f} ms.",
    # what happens to a line
    "A step of that training makes {calls:,} calls to the device",
    "of the {step:.0f} ms of a step, the card waits for Python less than one.",
    "but of the step's {calls:,} calls only about a hundred are products.",
    "alone could do: between {rate_least:.0f} and {rate_most:.0f} percent of it.",
    "a large product, 4096 cubed, reaches {rate_4096:.0f} % of that; a small one, 1024"
    " cubed, is over in {small:.0f} µs and reaches {rate_1024:.0f} %. The 3 x 3"
    " convolutions here reach {rate_conv_least:.0f} to {rate_conv_most:.0f} %,",
    # Python runs ahead
    "A step strings {calls:,} such calls together,",
    "one training step of {calls:,} calls over {step:.0f} milliseconds on four lines:"
    " Python, which gives the forward pass in {forward:.1f} milliseconds;",
    "stays full with about {ahead} calls;",
    "which end the forward pass after {forward_ran:.0f} milliseconds; and the memory,"
    " at most {peak:.1f} gigabytes,",
    "the same step by family, maps {map:.0f} milliseconds, moves {move:.0f},"
    " reductions {reduce:.0f}, products {product:.0f}, attention {attention:.0f},"
    " norms {normalize:.1f};",
    "which is {add:.1f} times as fast at an addition, {gelu:.1f} at gelu, {sum:.1f} at"
    " a sum and {transpose:.1f} at a transpose,",
    "times as fast at a large product and {attends:.1f} at an attention.",
    "31 calls of the forward pass, given within {gave:.1f} milliseconds and run over"
    " {closer:.0f};",
    "in all the cores wait {late:.2f} ms for Python.",
    # two cards
    "with 512 images the work on the images falls from {work512_1:.0f} to"
    " {work512_2:.0f} milliseconds, with 128 from {work128_1:.0f} to {work128_2:.0f},",
    "a step of 4 images on two cards takes {four:.0f} milliseconds, of which the cards"
    " wait {four_late:.0f} for Python.",
    "two cards against one: {gain512:.2f} times as fast with 512 images, {gain_c:.2f}"
    " for the classifier, {gain128:.2f} with 128 images, {gain_l:.2f} for the language"
    " model, {gain32:.2f} with 32.",
    "A large batch is {gain512:.2f} times as fast on two cards;",
    "With 512 of them a step falls from {ms512_1:.0f} to {ms512_2:.0f} ms,"
    " {gain512:.2f} times as fast:",
    "a step of 4 images took {four:.0f} ms on two cards, and for {four_late:.0f} of"
    " them the cards waited",
    "With 32 images one card needs {ms32_1:.0f} ms, and three runs on two cards took"
    " {ms32_least} to {ms32_most},",
    "With 128 images it is {dit1:.0f} against {dit2:.0f} ms.",
    # results
    "the SDXL U-Net takes {unet1:.0f} ms on one card and {unet0:.0f} on a V100, the"
    " VAE {vae1:.0f} and {vae0:.0f}, ViT-B/16 on 32 images {vit321:.1f} and"
    " {vit320:.1f}, on one image {vit11:.1f} and {vit10:.1f}.",
    "7.4 M parameters {dit1:.1f} ms on one card, {dit2:.1f} on two, {dit0:.1f} on the"
    " V100; of 32.6 M {dit_large1:.0f}, {dit_large2:.0f} and {dit_large0:.0f}; a vision"
    " transformer {classifier1:.1f}, {classifier2:.1f} and {classifier0:.1f}, a"
    " language model {language1:.1f}, {language2:.1f} and {language0:.1f}, ResNet-18"
    " {resnet1:.0f} and {resnet0:.1f}.",
    "such as {square1:.0f} against {square0:,.0f} microseconds for a product of 4096",
    "ahead in attention, {long1:,.0f} against {long2:,.0f} for 4,096 tokens and"
    " {causal1:.0f} against {causal2:.0f} for 1,024 with a causal mask,",
    "A training step of the diffusion transformer, {where:.1f} ms: maps {w_map:.0f},"
    " moves {w_move:.0f}, reductions {w_reduce:.0f}, products {w_product:.0f},"
    " attention {w_attention:.1f}, norms {w_normalize:.1f}.",
    "7.4 M parameters: one card from {dit_16:,.0f} to {dit_1024:,.0f}, the V100",
    "of 4.8 M: one card from {classifier_16:,.0f} to {classifier_1024:,.0f}, the V100",
)
PAGE_SENTENCES = (
    "that way, against {dit0:.0f} and {dit_large0:.0f} in float16.",
    "of the diffusion transformer of 7.4 M from {dit_least:.1f} to {dit_most:.1f}, of"
    " 32.6 M from {dit_large_least:.1f} to {dit_large_most:.1f}, of the vision"
    " transformer from {classifier_least:.1f} to {classifier_most:.1f}, of the language"
    " model from {language_least:.1f} to {language_most:.1f}.",
)


def values_of(page, runs, shares, filled):
    """Every number the sentences name."""
    import measured  # noqa: PLC0415

    models, operators, gain, split, four = filled
    out = {
        "step": measured.STEP_MS,
        "calls": measured.STEP_CALLS,
        "forward": measured.STAGES[0][2] - measured.STAGES[0][1],
        "forward_ran": measured.STAGES[0][4] - measured.STAGES[0][3],
        "ahead": measured.LIST_CALLS,
        "peak": max(measured.TAKEN_MB) / 1e3,
        "late": measured.WAITED_FOR_PYTHON_MS,
        "gave": measured.CLOSER[-1][2] / 1e3,
        "closer": max(call[4] for call in measured.CLOSER) / 1e3,
        "four": sum(four),
        "four_late": four[3],
    }
    out |= {family: ms for family, ms, _ in measured.SPENT}
    for name, _, _, row in measured.ONE_CALL:
        ours, _, v100 = operators[row]
        key = "attends" if name == "attention" else name
        if key != "product":
            out[key] = max(ours / v100, v100 / ours)
    for name, (row, _) in MODELS.items():
        key = name.replace("-", "_")
        one, two, v100 = models[row]
        out |= {f"{key}1": one, f"{key}0": v100}
        if two is not None:
            out[f"{key}2"] = two
            times = runs.get((name, 2, OWN_BATCH[name]))
            if times:
                out |= {f"{key}_least": min(times), f"{key}_most": max(times)}
    for key, row in (
        ("square", "matmul 4096 x 4096 x 4096"),
        ("long", "attention 1 x 8 x 4096 x 64"),
        ("causal", "attention 1 x 8 x 1024 x 64, causal"),
    ):
        ours, ttnn, v100 = operators[row]
        out |= {f"{key}1": ours, f"{key}2": ttnn, f"{key}0": v100}
    rates = {
        size: 100 * work / measured.MATRIX_UNITS / operators[row][0]
        for (size, _, work, _), row in zip(
            measured.PRODUCT_TIMES, PRODUCTS, strict=True
        )
    }
    convolutions = [rate for size, rate in rates.items() if " to " in size]
    out |= {
        "small": operators["matmul 1024 x 1024 x 1024"][0],
        "rate_1024": rates["1024 x 1024 x 1024"],
        "rate_4096": rates["4096 x 4096 x 4096"],
        "rate_conv_least": min(convolutions),
        "rate_conv_most": max(convolutions),
        "rate_least": min(rates.values()),
        "rate_most": max(rates.values()),
    }
    for images, one, two in split:
        out |= {f"work{images}_1": one[0], f"work{images}_2": two[0]}
    for program, size, one, two in gain:
        images = size.split()[0]
        key = images if program == "diffusion.py" else f"_{program[0]}"
        out[f"gain{key}"] = one / two
        if program == "diffusion.py":
            out |= {f"ms{images}_1": one, f"ms{images}_2": two}
    if ("dit", 2, 32) in runs:
        small = runs["dit", 2, 32]
        out |= {"ms32_least": round(min(small)), "ms32_most": round(max(small))}
    for _, row in page.rows("| Program | Step | Commands |"):
        if row["Program"] == WHERE["dit"]:
            out |= {f"w_{f}": number(ms) for f, ms in list(row.items())[3:]}
            out["where"] = number(row["Step"])
    header = "| Program | Batch | One card | V100, fp16 | Card / V100 |"
    for _, row in page.rows(header):
        name = next(n for n, (long, _) in MODELS.items() if long == row["Program"])
        size = int(row["Batch"])
        out[f"{name}_{size}"] = size / number(row["One card"]) * 1e3
    return out


def main():
    """Fills in what RECORDS holds."""
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    readme, page, kernels = Page(README), Page(PAGE), Page(KERNELS)
    runs = fill_models(readme, page, folder)
    if (folder / "ops").exists():
        fill_operators(readme, page, kernels, folder)
    fill_picture(readme, page, folder)
    fill_kernels(kernels, folder)
    fill_where(readme, page, folder)
    fill_profile(readme, folder)
    shares = read_shares(folder)
    filled = write_numbers(page, runs, shares)
    values = values_of(page, runs, shares, filled)
    for doc, sentences in ((readme, SENTENCES), (page, PAGE_SENTENCES)):
        for sentence in sentences:
            doc.fill(sentence, values)
    for doc in (readme, page, kernels):
        doc.path.write_text(doc.text)
        for i, line in enumerate(doc.text.split("\n"), 1):
            if (
                doc is not kernels
                and len(line) > 120
                and not re.match(r"\||  <img", line)
            ):
                print(f"{doc.path.name}:{i} has {len(line)} characters")


if __name__ == "__main__":
    main()
