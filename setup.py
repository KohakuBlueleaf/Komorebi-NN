"""Builds komorebi_nn._C, the native half: it needs a C++20 compiler, torch and
Komorebi. What needs tt-metal (native/cards) is built when the cards are first opened."""

from pathlib import Path

import komorebi
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

PACKAGE = Path("src/komorebi_nn")
NATIVE = PACKAGE / "native"
COMMANDS = Path(komorebi.__file__).parents[1] / "komorebi_native" / "include"

setup(
    ext_modules=[
        CppExtension(
            "komorebi_nn._C",
            sorted(str(p) for p in NATIVE.rglob("*.cpp") if p.parent.name != "cards"),
            include_dirs=[str(p.resolve()) for p in (NATIVE, PACKAGE, COMMANDS)],
            depends=sorted(str(p) for p in PACKAGE.rglob("*.h*")),
            extra_compile_args=["-std=c++20", "-O2", "-g0", "-fvisibility=hidden"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
