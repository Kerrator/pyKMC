"""Build the optional Rust libraries, only when asked.

With ``PYKMC_BUILD_RUST_EAM=1`` in the environment, ``pip install .`` (or
``pip install -e .``) runs Cargo on ``native/fixed-background-eam`` and puts the
shared library into the ``pykmc`` package, where
``pykmc.engine.rust_eam`` loads it with ctypes. With ``PYKMC_BUILD_CHEMGP=1``
it builds ``native/chemgp-predictor`` the same way, for
``pykmc.force_predictor``; that crate depends on ChemGP, pinned in its
``Cargo.lock``, so Cargo downloads its packages unless they are in its cache
(``CARGO_NET_OFFLINE=true`` builds from the cache only). Without either
variable no Cargo runs and pyKMC installs as pure Python. Everything else about
the package is in ``pyproject.toml``.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

NATIVE = Path(__file__).resolve().parent / "native"


def _library(stem: str) -> str:
    return {"darwin": f"lib{stem}.dylib", "win32": f"{stem}.dll"}.get(
        sys.platform, f"lib{stem}.so"
    )


# Extension name: crate, library file, the variable that asks for it, and
# Cargo's extra flags. The library names must match
# pykmc.engine.rust_eam.LIBRARY_NAMES and pykmc.force_predictor.LIBRARY_NAMES.
CRATES = {
    "pykmc.fixed_background_eam": (
        NATIVE / "fixed-background-eam",
        _library("fixed_background_eam"),
        "PYKMC_BUILD_RUST_EAM",
        ["--offline"],
    ),
    "pykmc.pykmc_chemgp_predictor": (
        NATIVE / "chemgp-predictor",
        _library("pykmc_chemgp_predictor"),
        "PYKMC_BUILD_CHEMGP",
        [],
    ),
}


class BuildRustEAM(build_ext):
    """Build each requested crate with Cargo; ctypes loads the library, not import."""

    def get_ext_filename(self, fullname: str) -> str:
        """Place the library in the package directory under its Cargo name.

        build_ext passes the full extension name or only its last part
        (get_ext_fullpath), so the crate is found by the last part.
        """
        *package, name = fullname.split(".")
        (library,) = [
            library
            for key, (_, library, _, _) in CRATES.items()
            if key.split(".")[-1] == name
        ]
        return os.path.join(*package, library)

    def build_extension(self, ext: Extension) -> None:
        """Run ``cargo build --release`` and copy the library next to the package."""
        crate, library, variable, flags = CRATES[ext.name]
        cargo = shutil.which("cargo")
        if cargo is None:
            raise RuntimeError(
                f"{variable}=1 builds a Rust library with Cargo, and no 'cargo' is "
                f"on PATH. Install Rust (1.90 or later), or unset {variable} to "
                "install pyKMC without it."
            )
        target = Path(self.build_temp).resolve() / "cargo"
        subprocess.run(
            [
                cargo,
                "build",
                "--release",
                "--locked",
                *flags,
                "--manifest-path",
                str(crate / "Cargo.toml"),
                "--target-dir",
                str(target),
            ],
            check=True,
        )
        destination = Path(self.get_ext_fullpath(ext.name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target / "release" / library, destination)


setup(
    ext_modules=[
        Extension(name, sources=[])
        for name, (_, _, variable, _) in CRATES.items()
        if os.environ.get(variable) == "1"
    ],
    cmdclass={"build_ext": BuildRustEAM},
)
