"""Builds komorebi_nn._C, the native half: it needs a C++20 compiler and torch."""

from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

NATIVE = Path("src/komorebi_nn/native")

setup(
    ext_modules=[
        CppExtension(
            "komorebi_nn._C",
            sorted(str(p) for p in NATIVE.rglob("*.cpp")),
            include_dirs=[str(NATIVE.resolve())],
            depends=sorted(str(p) for p in NATIVE.rglob("*.hpp")),
            extra_compile_args=["-std=c++20", "-O2", "-g0", "-fvisibility=hidden"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
