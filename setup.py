"""Builds komorebi_nn._C, the native half: it needs a C++20 compiler, torch and
Komorebi. What needs tt-metal (native/cards) is built when cards are first opened."""

import os
import runpy
from pathlib import Path

import komorebi
from setuptools import setup

# torch would load this very package, whose native half is yet to be built
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
from torch.utils.cpp_extension import BuildExtension, CppExtension  # noqa: E402

PACKAGE = Path("src/komorebi_nn")
NATIVE = PACKAGE / "native"
COMMANDS = Path(komorebi.__file__).parents[1] / "komorebi_native" / "include"


class Build(BuildExtension):
    """Writes the digests of the headers shared with the kernels (matched.py) into a
    header of the build's own folder, where it says anything new."""

    def build_extensions(self):
        """The digests first, then torch's own build."""
        matched = runpy.run_path(str(PACKAGE / "matched.py"))
        headers = matched["shared"](COMMANDS, self.compiler.compiler_cxx[:1])
        lines = "".join(
            f'{{"{name}", "{digest}"}},\n' for name, digest in headers.items()
        )
        written = Path(self.build_temp).resolve() / "matched" / "matched_headers.inc"
        written.parent.mkdir(parents=True, exist_ok=True)
        if not written.is_file() or written.read_text() != lines:
            written.write_text(lines)
        for extension in self.extensions:
            extension.include_dirs.append(str(written.parent))
        super().build_extensions()


setup(
    ext_modules=[
        CppExtension(
            "komorebi_nn._C",
            sorted(str(p) for p in NATIVE.rglob("*.cpp") if p.parent.name != "cards"),
            include_dirs=[str(p.resolve()) for p in (NATIVE, PACKAGE, COMMANDS)],
            depends=sorted(
                str(p) for d in (PACKAGE, COMMANDS) for p in d.rglob("*.h*")
            ),
            extra_compile_args=["-std=c++20", "-O2", "-g0", "-fvisibility=hidden"],
        )
    ],
    cmdclass={"build_ext": Build},
)
