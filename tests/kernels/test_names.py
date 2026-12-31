"""Names that hide another without a word from the compiler. No constant of the
planners (namespace nn::plan) has the name of one of the kernels (nn): inside plan/ a
planner that means the kernel's number would take the other. And no field of a struct
has the name of one that it inherits: who means the base's would write the other."""

import re

from card import KERNELS


def constants(files):
    """The constants of a namespace's own level, enumerators too, with their files."""
    found = {}
    for file in files:
        text = re.sub(r"//.*", "", file.read_text())
        names = re.findall(
            r"^ {4}(?:inline )?const(?:expr)? [^=;(]*?\b(k\w+)", text, re.M
        )
        for body in re.findall(r"^ {4}enum \w*[^{;]*\{(.*?)\}", text, re.M | re.S):
            names += re.findall(r"\bk\w+", re.sub(r"=[^,]*", "", body))
        for name in names:
            found.setdefault(name, set()).add(str(file.relative_to(KERNELS)))
    return found


def bodies(text):
    """(its head, what is inside, what follows) of each struct and class."""
    for head in re.finditer(r"\b(?:struct|class)\b[^;{}()]*\{", text):
        depth, end = 1, head.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        yield head[0][:-1], text[head.end() : end - 1], text[end:]


def fields(body):
    """The names of a struct's own fields, not those of what is defined inside it."""
    inner = re.compile(r"\{[^{}]*\}")
    while inner.search(body):
        body = inner.sub("\0", body)
    # a function's body ends it, a field's first value does not
    body = re.sub(r"\)[^;\0]*\0", ");", body).replace("\0", " ")
    names = set()
    for line in re.sub(r"\b(public|private|protected):", "", body).split(";"):
        line = re.sub(
            r"=.*?(?=,|$)", "", re.sub(r"\[[^]]*\]|:\s*\d+", "", line), flags=re.S
        )
        while "<" in line and ">" in line:
            line, before = re.sub(r"<[^<>]*>", "", line), line
            if line == before:
                break
        if "(" in line or re.match(
            r"\s*(using|typedef|friend|template|(struct|class)\s+\w+\s*$)", line
        ):
            continue
        names |= set(re.findall(r"(?<=[\s*&])(\w+)\s*(?=,|$)", line))
    return names


def hidden_fields(texts):
    """(struct, field, base) of each struct's field that hides one of a base's. Not of
    classes: their members are for their own code, which may want its own."""
    own, bases, alias, structs = {}, {}, {}, set()
    for text in texts:
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
        alias |= dict(re.findall(r"\busing (\w+) = (?:\w+::)*(\w+)\s*[;<]", text))
        for head, body, after in bodies(text):
            head, _, above = head.partition(":")
            words = re.findall(r"\w+", re.sub(r"\bfinal\b", "", head))[1:]
            # typedef struct {..} name;
            name = words[-1] if words else re.match(r"\s*(\w*)", after)[1]
            structs |= {name} if head.startswith("struct") else set()
            own.setdefault(name, set()).update(fields(body))
            above = re.sub(r"<.*", "", re.sub(r"<[^<>]*>", "", above))
            above = re.sub(r"\b(public|protected|private|virtual)\b", "", above)
            bases.setdefault(name, set()).update(
                part.split("::")[-1].strip()
                for part in above.split(",")
                if part.strip()
            )
    found = set()
    for name in structs:
        ways, seen = list(bases[name]), set()
        while ways:
            base = ways.pop()
            base = base if base in own else alias.get(base, base)
            if base in own and base not in seen | {name}:
                seen.add(base)
                found |= {(name, field, base) for field in own[name] & own[base]}
                ways += bases[base]
    return found


def test_no_constant_of_a_planner_hides_a_kernel_s():
    files = [*KERNELS.rglob("*.h"), *KERNELS.rglob("*.hpp")]
    planners = constants(f for f in files if f.parent.name == "plan")
    kernels = constants(f for f in files if f.parent.name != "plan")
    assert {"kMostPieces", "kOfA"} <= set(kernels)
    hidden = {n: (planners[n], kernels[n]) for n in planners.keys() & kernels.keys()}
    assert not hidden


def test_no_field_hides_one_that_is_inherited():
    files = [*KERNELS.rglob("*.h"), *KERNELS.rglob("*.hpp")]
    texts = {str(f.relative_to(KERNELS)): f.read_text() for f in files}
    assert hidden_fields(texts.values()) == set()
    # a deal's pieces of the last heads were once `rest`, as an attention's last keys
    schedule = texts["attention/schedule.h"]
    assert "uint16_t pieces, others;" in schedule
    texts["attention/schedule.h"] = re.sub(r"\bothers\b", "rest", schedule)
    assert hidden_fields(texts.values()) == {("Attention", "rest", "nn_flow")}
