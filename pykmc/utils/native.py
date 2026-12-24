"""Name the native libraries that this process has loaded, and their wrappers.

A guess from the place of a Python module can name another file than the loader
took. Each library is therefore asked for the address of one of its functions, and
the loader for the file that holds it.
"""

import ctypes
import hashlib
import inspect
from pathlib import Path
from types import ModuleType
from typing import Any


class _DlInfo(ctypes.Structure):
    """The answer of ``dladdr``."""

    _fields_ = [
        ("fname", ctypes.c_char_p),
        ("fbase", ctypes.c_void_p),
        ("sname", ctypes.c_char_p),
        ("saddr", ctypes.c_void_p),
    ]


def loaded_file(library: Any, function: str) -> Path | None:
    """Return the file from which ``library.function`` was loaded, if known."""
    try:
        address = ctypes.cast(getattr(library, function), ctypes.c_void_p)
        dladdr = ctypes.CDLL(None).dladdr
    except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
        return None
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if not dladdr(address, ctypes.byref(info)) or not info.fname:
        return None
    path = Path(info.fname.decode())
    return path.resolve() if path.is_file() else None


def wrapper_digest(module: ModuleType) -> str | None:
    """Return a SHA-256 of a wrapper: all sources of a package, or the one module."""
    try:
        source = inspect.getsourcefile(module)
    except TypeError:
        return None
    if source is None:
        return None
    file = Path(source).resolve()
    root = file.parent
    files = sorted(root.rglob("*.py")) if hasattr(module, "__path__") else [file]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def identity(library: Any, function: str, module: ModuleType) -> dict | None:
    """Return the path and digest of a loaded library and the digest of its wrapper."""
    path, wrapper = loaded_file(library, function), wrapper_digest(module)
    if path is None or wrapper is None:
        return None
    return dict(
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        wrapper_sha256=wrapper,
    )


def lammps_library(lmp: Any) -> dict | None:
    """Name the library behind a LAMMPS instance."""
    import lammps

    return identity(getattr(lmp, "lib", None), "lammps_version", lammps)


def partn_library() -> dict | None:
    """Name the pARTn library, which LAMMPS then loads as its plugin."""
    try:
        import pypARTn

        artn = pypARTn.artn(engine="lmp")
    except Exception:  # not installed, or its library does not load
        return None
    try:
        return identity(artn.lib, "artn_create", pypARTn)
    finally:
        artn.destroy()  # each search makes its own


def ira_library() -> dict | None:
    """Name the IRA library."""
    try:
        import ira_mod

        library = ira_mod.IRA().lib
    except Exception:  # not installed, or its library does not load
        return None
    return identity(library, "libira_get_version", ira_mod)


def agreed(processes: list[dict]) -> dict[str, dict | None]:
    """Return what all processes loaded. None marks an unknown or a mixed library."""
    found: dict[str, dict | None] = {}
    for name in ("lammps", "partn"):
        seen = [process.get(name) for process in processes]
        digests = {(q["sha256"], q["wrapper_sha256"]) if q else None for q in seen}
        found[name] = seen[0] if len(digests) == 1 else None
    return found
