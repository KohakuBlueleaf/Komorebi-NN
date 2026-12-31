"""Whether the library and the kernels are of the same headers. The library (_C) keeps a
digest of each header they share; the kernels are built from the files that are there
when the cards open. setup.py runs this file by itself: it imports nothing of ours."""

import hashlib
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMENT = r"//[^\n]*|/\*.*?\*/"
STRING = r'"(?:\\.|[^"\\\n])*"'
WORD = re.compile(rf"(?:{COMMENT}|\\\n)|({STRING}|\w+|\n\s*#|\n|[^\w\s])", re.S)
# shared, of the folders that are the library's own: the queue's words, which its thread
# in the card reads, and the order of the kernels, which session.KERNELS has too
WITH_THEM = {"native/queue/abi.h", "kernels/plan/plan.hpp"}


def meaning(text):
    """The words of a source: neither its comments nor its spacing."""
    words, directive = [], False
    for word in WORD.findall(f"\n{text}\n"):
        if word.endswith("#") and word.startswith("\n"):
            directive = True
            words.append("\n#")
        elif word != "\n":
            words.append(word)
        elif directive:  # it ends with its line
            directive = False
            words.append("\n")
    return " ".join(word for word in words if word)


def digest(path):
    """A short digest of what a header says."""
    return hashlib.sha256(meaning(path.read_text()).encode()).hexdigest()[:16]


def shared(commands, compiler):
    """{name: digest} of the headers that the library includes, as `compiler` says, and
    the kernels are built from; `commands`: the folder of Komorebi's own."""
    commands = commands.resolve()
    native = HERE / "native"
    sources = [f for f in native.rglob("*.cpp") if f.parent.name != "cards"]
    # -MG: torch's headers need not be found
    asked = [*compiler, "-std=c++20", "-MM", "-MG", f"-I{native}", f"-I{HERE}"]
    asked += [f"-I{commands}", *map(str, sources)]
    said = subprocess.run(asked, check=True, capture_output=True, text=True).stdout
    names = {}
    for path in {Path(word).resolve() for word in said.split() if word.startswith("/")}:
        if path.is_relative_to(HERE):
            name = path.relative_to(HERE).as_posix()
            if name.startswith(("native/", "kernels/plan/")) and name not in WITH_THEM:
                continue
        elif path.is_relative_to(commands):
            name = path.relative_to(commands).as_posix()
        else:
            continue
        names[name] = digest(path)
    return dict(sorted(names.items()))


def changed(built, commands):
    """The headers of `built` ({name: digest}, the library's) that say something else
    now. One that is not there is passed over: a package may come without them."""
    found = []
    for name, was in built.items():
        path = (commands if name.startswith("komorebi/") else HERE) / name
        if path.is_file() and digest(path) != was:
            found.append(name)
    return found
