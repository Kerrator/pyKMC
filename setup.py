"""Build the optional Rust EAM force library, only when asked.

With ``PYKMC_BUILD_RUST_EAM=1`` in the environment, ``pip install .`` (or
``pip install -e .``) runs Cargo on ``native/fixed-background-eam`` and puts the
shared library into the ``pykmc`` package, where
``pykmc.engine.rust_eam`` loads it with ctypes. Without the variable no Cargo
runs and pyKMC installs as pure Python. Everything else about the package is in
``pyproject.toml``.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

CRATE = Path(__file__).resolve().parent / "native" / "fixed-background-eam"
# Must match pykmc.engine.rust_eam.LIBRARY_NAMES.
LIBRARY = {
    "darwin": "libfixed_background_eam.dylib",
    "win32": "fixed_background_eam.dll",
}.get(sys.platform, "libfixed_background_eam.so")


class BuildRustEAM(build_ext):
    """Build the crate with Cargo; the library is loaded through ctypes, not imported."""

    def get_ext_filename(self, fullname: str) -> str:
        """Place the library in the package directory under its Cargo name."""
        return os.path.join(*fullname.split(".")[:-1], LIBRARY)

    def build_extension(self, ext: Extension) -> None:
        """Run ``cargo build --release`` and copy the library next to the package."""
        cargo = shutil.which("cargo")
        if cargo is None:
            raise RuntimeError(
                "PYKMC_BUILD_RUST_EAM=1 builds the Rust EAM library with Cargo, and "
                "no 'cargo' is on PATH. Install Rust (1.90 or later), or unset "
                "PYKMC_BUILD_RUST_EAM to install pyKMC without it."
            )
        target = Path(self.build_temp).resolve() / "cargo"
        subprocess.run(
            [
                cargo,
                "build",
                "--release",
                "--locked",
                "--offline",
                "--manifest-path",
                str(CRATE / "Cargo.toml"),
                "--target-dir",
                str(target),
            ],
            check=True,
        )
        destination = Path(self.get_ext_fullpath(ext.name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target / "release" / LIBRARY, destination)


setup(
    ext_modules=(
        [Extension("pykmc.fixed_background_eam", sources=[])]
        if os.environ.get("PYKMC_BUILD_RUST_EAM") == "1"
        else []
    ),
    cmdclass={"build_ext": BuildRustEAM},
)
