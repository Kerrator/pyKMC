"""Python ARTn forces from the optional Rust EAM library.

``[EventSearch] py_artn_force_backend = rust`` takes Python ARTn's forces from
:class:`FixedBackgroundEAM` instead of LAMMPS: the crate
``native/fixed-background-eam``, built into the ``pykmc`` package with
``PYKMC_BUILD_RUST_EAM=1`` and called through ctypes. It evaluates an
``eam/alloy`` (setfl) potential, or an ``eam/fs`` one with one element mapped,
on a fully periodic orthorhombic cell (user guide, "Python ARTn forces from Rust").
"""

from __future__ import annotations

import ctypes as ct
import math
import os
import re
import sys
from collections.abc import Callable, Iterator
from operator import index
from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple, Optional

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "ABI_VERSION",
    "BUILD_VARIABLE",
    "COORDINATE_BOUND",
    "EamFile",
    "FixedBackgroundEAM",
    "LAYOUTS",
    "MAX_THREADS",
    "PAIR_STYLE_LAYOUTS",
    "SKIN",
    "THREADS_VARIABLE",
    "check_force_backend",
    "check_fs_elements",
    "library_path",
    "missing_library_message",
    "potential_file_path",
    "read_eam_file",
    "read_setfl",
    "threads_from_environment",
]

#: Verlet skin of the evaluator's neighbour list, Å.
SKIN = 0.5
#: Farthest a coordinate may lie from the origin, in box lengths along its axis
#: (the crate's COORDINATE_BOUND). Beyond it a step's minimum image can lose whole
#: box lengths, so such a geometry has no finite answer, like a NaN position.
COORDINATE_BOUND = 1e6
#: Environment variable that builds the library at install time.
BUILD_VARIABLE = "PYKMC_BUILD_RUST_EAM"
#: Environment variable that sets the evaluator's force workers (default 1).
THREADS_VARIABLE = "PYKMC_RUST_EAM_THREADS"
#: Most force workers PYKMC_RUST_EAM_THREADS may ask for, the same on every machine.
MAX_THREADS = 1024
# Must match setup.py's LIBRARY.
LIBRARY_NAMES = {
    "darwin": "libfixed_background_eam.dylib",
    "win32": "fixed_background_eam.dll",
}
#: What the library's eam_abi_version must return (the crate's ABI_VERSION):
#: a library built from a revision with other signatures is refused.
ABI_VERSION = 2
_NEEDS_REBUILD = 1
# eam_eval's status for misuse: a null or misaligned pointer, a panic, a lost worker.
_INVALID = 2
# eam_eval's status for a geometry with no finite answer: a non-finite position,
# two atoms at one point, a non-finite energy or force.
_NON_FINITE = 3
_BACKEND = "[EventSearch] py_artn_force_backend = rust"


def library_path() -> Path:
    """Return where the built library sits: in the ``pykmc`` package directory."""
    name = LIBRARY_NAMES.get(sys.platform, "libfixed_background_eam.so")
    return Path(__file__).resolve().parents[1] / name


#: The functions the adapter calls; a library without them is not this one.
REQUIRED_SYMBOLS = (
    "eam_create",
    "eam_eval",
    "eam_destroy",
    "eam_set_threads",
    "eam_worker_pairs",
    "eam_refresh_mobile",
    "eam_abi_version",
)


def missing_library_message() -> Optional[str]:
    """Return why the Rust EAM library cannot be used, or None if it loads.

    It must load and export :data:`REQUIRED_SYMBOLS`, with :data:`ABI_VERSION`.
    """
    path = library_path()
    problem = None
    if not path.is_file():
        problem = "which is not built in this pyKMC install"
    else:
        try:
            lib = ct.CDLL(str(path.resolve()))
        except OSError as err:
            problem = f"which does not load ({err})"
        else:
            problem = _interface_problem(lib)
    return None if problem is None else _refusal(path, problem)


def _interface_problem(lib: Any) -> Optional[str]:
    """Return why a loaded library lacks a required symbol or ABI_VERSION, or None."""
    absent = [name for name in REQUIRED_SYMBOLS if not hasattr(lib, name)]
    if absent:
        return f"which does not export {', '.join(absent)}"
    lib.eam_abi_version.argtypes = []
    lib.eam_abi_version.restype = ct.c_uint32
    version = lib.eam_abi_version()
    if version != ABI_VERSION:
        return (
            f"which has ABI version {version}, not {ABI_VERSION}: it was built "
            "from another pyKMC revision"
        )
    return None


def _refusal(path: Path, problem: str) -> str:
    """Return the start-up refusal of the library at ``path``, for ``problem``."""
    return (
        f"{_BACKEND} needs the Rust EAM library {path.name}, {problem} "
        f"({path.parent}). Install pyKMC with {BUILD_VARIABLE}=1 and Rust's cargo "
        f"on PATH, e.g. `{BUILD_VARIABLE}=1 pip install -e .` in the pyKMC "
        "checkout (user guide, 'Python ARTn forces from Rust')."
    )


def threads_from_environment() -> int:
    """Return the force workers ``PYKMC_RUST_EAM_THREADS`` asks for: 1 if it is unset.

    Set, it must be decimal digits, surrounding whitespace allowed, for 1 to
    :data:`MAX_THREADS`; anything else, an empty value included, raises ValueError.
    """
    value = os.environ.get(THREADS_VARIABLE)
    if value is None:
        return 1
    shown = (
        repr(value)
        if len(value) <= 32
        else f"{value[:16]!r}... ({len(value)} characters)"
    )
    digits = value.strip()
    significant = digits.lstrip("0")
    if re.fullmatch(r"[0-9]+", digits, flags=re.ASCII) is None or not significant:
        raise ValueError(
            f"{THREADS_VARIABLE} must be a positive integer (the Rust EAM "
            f"evaluator's force workers), not {shown}; unset it for one worker"
        )
    # Compare lengths first: int() of a very long string would raise its own error.
    if len(significant) > len(str(MAX_THREADS)) or int(significant) > MAX_THREADS:
        raise ValueError(
            f"{THREADS_VARIABLE} = {shown} asks for more than {MAX_THREADS} force "
            "workers, the most the Rust EAM evaluator takes"
        )
    return int(significant)


def _bind(path: Path) -> ct.CDLL:
    """Load the library at ``path``, declare its signatures; RuntimeError if stale."""
    path = Path(path).resolve()
    lib = ct.CDLL(str(path))
    problem = _interface_problem(lib)
    if problem is not None:
        raise RuntimeError(_refusal(path, problem))
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.eam_create.argtypes = [
        ct.c_size_t,  # n
        f64,  # xyz (n, 3)
        f64,  # box lengths (3,)
        u8,  # movable mask (n,)
        i32,  # atom types (n,), zero-based
        ct.c_size_t,  # ntypes
        ct.c_size_t,  # npairs
        i32,  # pairs (npairs, 2)
        ct.c_size_t,  # nrho
        ct.c_double,  # drho
        f64,  # embedding F_t(rho), (ntypes, nrho)
        ct.c_size_t,  # nr
        ct.c_double,  # dr
        f64,  # density rho_t(r), (ntypes, nr)
        f64,  # r * phi_ab(r), (ntypes * (ntypes + 1) / 2, nr), a >= b
        ct.c_double,  # cutoff
        ct.c_double,  # skin
    ]
    lib.eam_create.restype = ct.c_void_p
    lib.eam_eval.argtypes = [ct.c_void_p, f64, ct.POINTER(ct.c_double), f64]
    lib.eam_eval.restype = ct.c_int
    lib.eam_destroy.argtypes = [ct.c_void_p]
    lib.eam_destroy.restype = None
    lib.eam_set_threads.argtypes = [ct.c_void_p, ct.c_size_t]
    lib.eam_set_threads.restype = ct.c_int
    lib.eam_worker_pairs.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_size_t),
        ct.c_size_t,
    ]
    lib.eam_worker_pairs.restype = ct.c_size_t
    lib.eam_refresh_mobile.argtypes = [ct.c_void_p, f64, ct.c_size_t, i32]
    lib.eam_refresh_mobile.restype = ct.c_int
    return lib


#: Density tables per element block, given the element count, of each file layout
#: :func:`read_eam_file` parses: one in setfl, one per element in eam/fs.
LAYOUTS: dict[str, Callable[[int], int]] = {"setfl": lambda n: 1, "fs": lambda n: n}
#: The file layout each pair style reads.
PAIR_STYLE_LAYOUTS = {"eam/alloy": "setfl", "eam/fs": "fs"}


class EamFile(NamedTuple):
    """A multi-element EAM potential file, read as LAMMPS reads it.

    Embedding tables are on rho = 0, drho, ..., (nrho - 1) drho, and density
    and r*phi tables on r = 0, dr, ..., (nr - 1) dr; all arrays are float64.
    """

    path: Path
    layout: str  # a key of LAYOUTS: "setfl" is eam/alloy's file, "fs" eam/fs's
    elements: list[str]
    nrho: int
    drho: float
    nr: int
    dr: float
    cutoff: float  # Å
    masses: list[float]  # amu, one per element; empty with header_only
    embedding: list[np.ndarray]  # [a]: F_a(rho), eV
    # [a][b]: rho(r) an element-a atom gives an element-b atom. In setfl every
    # b shares element a's one table; in eam/fs each b has its own.
    density: list[list[np.ndarray]]
    rphi: list[list[np.ndarray]]  # [a][b], the same array as [b][a]: r*phi_ab, eV Å

    def type_elements(self, symbols: Any) -> list[int]:
        """Return each type's element index, as ``pair_coeff * * file symbols`` maps it.

        Type ``k`` (from 1) takes ``symbols[k - 1]``. A symbol the file lacks raises
        ValueError, as does ``NULL``, which plain ``eam/alloy`` or ``eam/fs`` stops on.
        """
        indices = []
        for k, symbol in enumerate(symbols, start=1):
            if symbol == "NULL":
                raise ValueError(
                    f"{_BACKEND}: pair_coeff maps type {k} to NULL, which leaves it "
                    "to another pair style; eam/alloy or eam/fs alone stops on it"
                )
            if symbol not in self.elements:
                raise ValueError(
                    f"{_BACKEND}: pair_coeff maps type {k} to {symbol}, and "
                    f"{self.path} holds {' '.join(self.elements)}"
                )
            indices.append(self.elements.index(symbol))
        return indices


#: Units the evaluator works in: pyKMC runs LAMMPS with ``units metal``.
UNITS = "metal"
# Fewest knots a table can have: the cubic interpolation needs four.
_MIN_POINTS = 4


def _declared_units(comments: list[str]) -> list[str]:
    """Return the units every ``UNITS:`` tag in the setfl comment lines declares."""
    declared = []
    for line in comments:
        words = line.split()
        declared += [words[i + 1] for i, w in enumerate(words[:-1]) if w == "UNITS:"]
    return declared


# LAMMPS's platform::filepathsep: the characters that separate path parts.
_PATH_SEPARATORS = "\\/" if sys.platform == "win32" else "/"


def _readable(path: str) -> bool:
    """Return whether ``path`` opens for reading, as LAMMPS's ``fopen(path, "r")``."""
    try:
        os.close(os.open(path, os.O_RDONLY))
    except (OSError, ValueError):
        return False
    return True


def _path_join(a: str, b: str) -> str:
    """Join two path parts as LAMMPS's ``platform::path_join``."""
    if not a:
        return b
    if not b:
        return a
    return a.rstrip(_PATH_SEPARATORS) + _PATH_SEPARATORS[0] + b.lstrip(_PATH_SEPARATORS)


def potential_file_path(path: str | Path) -> Path:
    """Return the file LAMMPS's ``utils::get_potential_file_path`` opens for ``path``.

    ``path`` if it opens, else its basename joined to each ``$LAMMPS_POTENTIALS``
    entry in turn (an empty entry is the current directory), the first that opens;
    else ``path`` unchanged.
    """
    given = os.fspath(path)
    if _readable(given):
        return Path(given)
    directories = os.environ.get("LAMMPS_POTENTIALS")
    if directories is not None:
        basename = given[max(given.rfind(c) for c in _PATH_SEPARATORS) + 1 :]
        for directory in directories.split(os.pathsep):
            candidate = _path_join(directory, basename)
            if _readable(candidate):
                return Path(candidate)
    return Path(given)


def _setfl_lines(source: Any) -> Iterator[list[str]]:
    """Yield each non-blank line's words, cut at its first ``#``, as LAMMPS reads."""
    for line in source:
        words = line.split("#", 1)[0].split()
        if words:
            yield words


def _next_values(lines: Iterator[list[str]], count: int) -> list[str]:
    """Return whole lines' words until there are ``count``, as LAMMPS's next_values."""
    words: list[str] = []
    for line in lines:
        words += line
        if len(words) >= count:
            break
    return words


def _next_table(
    lines: Iterator[list[str]], count: int, path: Path, name: str
) -> np.ndarray:
    """Return the next ``count`` finite values, to a line end, as next_dvector does."""
    words = _next_values(lines, count)
    if len(words) != count:
        raise ValueError(
            f"{path}: {name} has "
            + (
                f"{len(words)} of its {count} values before the file ends"
                if len(words) < count
                else f"{len(words) - count} more value(s) on its last line than its "
                f"{count}, which LAMMPS would drop"
            )
        )
    try:
        values = np.array(words, dtype=np.float64)
    except ValueError:
        values = np.array([np.nan])
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: {name} holds a value that is not a finite number")
    return values


def read_eam_file(
    path: str | Path, layout: str = "setfl", header_only: bool = False
) -> EamFile:
    """Read a multi-element EAM potential file as LAMMPS reads it.

    The file is found by :func:`potential_file_path`. After three comment lines,
    text from a ``#`` is ignored, blank lines are skipped and a record may span
    lines; each table starts and ends with a line, and nothing follows the last.
    The header needs at least four points per table, positive finite spacings and
    cutoff (whose square must not underflow), and no ``UNITS:`` tag but ``metal``:
    nothing is converted. ``layout`` is a key of :data:`LAYOUTS`; ``header_only``
    reads only the elements, grid and cutoff. ValueError names what is wrong.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"EAM file layout {layout!r} is not one of {tuple(LAYOUTS)}")
    path = potential_file_path(path)
    with path.open() as source:
        read, lines = _read_header(source, path, layout)
        if header_only:
            return read
        _read_tables(read, lines)
        rest = sum(len(line) for line in lines)
    if rest:
        raise ValueError(f"{path}: {rest} value(s) follow the last r*phi table")
    return read


def _read_header(
    source: Any, path: Path, layout: str
) -> tuple[EamFile, Iterator[list[str]]]:
    """Return the checked header as an EamFile without tables, and the lines after."""
    comments = [source.readline() for _ in range(3)]
    lines = _setfl_lines(source)
    words = _next_values(lines, 1)
    grid = _next_values(lines, 5)
    try:
        count = int(words[0])
        nrho, drho = int(grid[0]), float(grid[1])
        nr, dr, cutoff = int(grid[2]), float(grid[3]), float(grid[4])
    except (IndexError, ValueError):
        count = -1
    if count < 1 or len(words) != count + 1 or len(grid) != 5:
        raise ValueError(f"{path} is not a {layout} file")
    declared = _declared_units(comments)
    if any(units != UNITS for units in declared):
        raise ValueError(
            f"{_BACKEND} reads potentials in {UNITS} units, as pyKMC runs "
            f"LAMMPS; {path} declares UNITS: {', '.join(declared)}"
        )
    for name, points in (("nrho", nrho), ("nr", nr)):
        if points < _MIN_POINTS:
            raise ValueError(
                f"{path}: {name} = {points}; a table needs at least "
                f"{_MIN_POINTS} points"
            )
    for name, value in (("drho", drho), ("dr", dr), ("cutoff", cutoff)):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(
                f"{path}: {name} = {value}; it must be positive and finite"
            )
    if not cutoff * cutoff > 0:  # the evaluator compares squared distances
        raise ValueError(f"{path}: cutoff = {cutoff}; its square underflows to 0")
    elements = words[1:]
    header = EamFile(path, layout, elements, nrho, drho, nr, dr, cutoff, [], [], [], [])
    return header, lines


def _read_tables(read: EamFile, lines: Iterator[list[str]]) -> None:
    """Fill ``read``'s masses and tables from the element blocks and r*phi tables."""
    path, elements = read.path, read.elements
    per_block = LAYOUTS[read.layout](len(elements))
    for symbol in elements:
        element = _next_values(lines, 2)
        try:
            mass = float(element[1])
        except (IndexError, ValueError):
            mass = float("nan")
        if not (np.isfinite(mass) and mass > 0):
            raise ValueError(
                f"{path}: the element line of {symbol} has no positive mass"
            )
        read.masses.append(mass)
        read.embedding.append(_next_table(lines, read.nrho, path, f"{symbol} F(rho)"))
        tables = [
            _next_table(lines, read.nr, path, f"{symbol} rho(r)")
            for _ in range(per_block)
        ]
        read.density.append(tables * len(elements) if per_block == 1 else tables)
    read.rphi.extend([None] * len(elements) for _ in elements)
    for a, first in enumerate(elements):
        for b, second in enumerate(elements[: a + 1]):
            table = _next_table(lines, read.nr, path, f"{first}-{second} r*phi(r)")
            read.rphi[a][b] = read.rphi[b][a] = table


def check_fs_elements(layout: str, elements: Any) -> None:
    """Refuse an ``eam/fs`` layout with more than one element mapped (ValueError).

    In ``eam/fs`` an atom's density depends on both elements of a pair, and the
    evaluator holds one density table per element.
    """
    if layout == "fs" and len(set(elements)) > 1:
        raise ValueError(
            f"{_BACKEND} reads pair_style eam/fs with one element mapped, and "
            f"pair_coeff maps {' '.join(elements)}: in eam/fs the density an atom "
            "gets depends on both elements of a pair, and the Rust evaluator "
            "holds one density table per element"
        )


def read_setfl(path: str | Path, header_only: bool = False) -> EamFile:
    """Read a setfl (``eam/alloy``) file: :func:`read_eam_file`, layout ``"setfl"``."""
    return read_eam_file(path, "setfl", header_only)


def _box(cell: Any, pbc: Any) -> np.ndarray:
    """Return the box lengths of a fully periodic orthorhombic ``cell``, or refuse."""
    cell = np.asarray(cell, dtype=np.float64)
    if (
        cell.shape != (3, 3)
        or not np.all(np.asarray(pbc))
        or not np.array_equal(cell, np.diag(np.diag(cell)))
    ):
        raise ValueError(f"{_BACKEND} needs a fully periodic orthorhombic cell")
    return np.ascontiguousarray(np.diag(cell))


def _check_reach(cutoff: float, skin: float, box: np.ndarray) -> None:
    """Refuse a non-positive skin, or a cutoff plus skin of half the box or more."""
    half = box.min() / 2
    if not (np.isfinite(skin) and skin > 0 and cutoff + skin < half):
        raise ValueError(
            f"{_BACKEND} needs the cutoff plus the {skin} A skin "
            f"({cutoff + skin:g} A) under half the shortest box length "
            f"({half:g} A)"
        )


def _check_type_count(elements: list[str], species: list[str], system: str) -> None:
    """Refuse a ``pair_coeff`` that does not map one element per species."""
    if len(elements) != len(species):
        raise ValueError(
            f"{_BACKEND}: pair_coeff maps {len(elements)} atom types "
            f"({' '.join(elements)}), and {system} has {len(species)} species "
            f"({' '.join(species)}), one type each"
        )


class FixedBackgroundEAM:
    """Full-cell energy and masked forces of setfl or eam/fs EAM, in given atom order.

    Called with (N, 3) positions in Å, it returns ``(energy, forces)`` in eV and
    eV/Å, forces zero outside ``movable_mask``. A geometry with no finite answer (a
    non-finite position, energy or force, a coordinate beyond
    :data:`COORDINATE_BOUND` box lengths, two atoms at one point) gives a NaN energy
    and NaN forces, which Python ARTn ends as one failed search; any other refusal
    of the library raises RuntimeError, and a library file that does not load raises
    ctypes' OSError. Close it to free the native handle, which it owns alone: it
    cannot be copied.

    ``cell`` must be orthorhombic and ``pbc`` full; ``types`` gives each atom's
    species; ``movable_mask`` is (N,) bool, the atoms that get forces; ``skin`` is
    in Å; ``threads`` counts native force workers (1, the serial path, is the
    default). After a skin breach, ``neighbor_mode`` "local"
    lists again the pairs that touch movable atoms and "full" rebuilds. ``elements``
    are the ``pair_coeff * * <potential>`` symbols in type order (default
    ``species``); each type takes its element's tables and mass. ``species`` is
    every species of the simulation (default those in ``types``): type ``k`` is the
    ``k``-th alphabetically, as pyKMC numbers LAMMPS types, so pass it when
    ``types`` is a region that may miss one. ``layout`` is a key of :data:`LAYOUTS`.
    ``masses`` is (N,), amu: each atom's element mass in the file. A system or
    potential it does not support raises ValueError.
    """

    def __init__(
        self,
        library: str | Path,
        potential: str | Path,
        cell: Any,
        pbc: Any,
        types: Any,
        movable_mask: np.ndarray,
        skin: float = SKIN,
        threads: int = 1,
        neighbor_mode: str = "local",
        elements: Any = None,
        species: Any = None,
        layout: str = "setfl",
    ) -> None:
        t = perf_counter()
        self.box = _box(cell, pbc)
        self._bound = COORDINATE_BOUND * self.box
        setfl = read_eam_file(potential, layout)
        self.mask = np.array(movable_mask, dtype=np.uint8, copy=True, order="C")
        if self.mask.shape != (len(types),):
            raise ValueError("The movable mask must have one entry per atom")
        species = sorted(set(types if species is None else species))
        elements = list(species if elements is None else elements)
        _check_type_count(elements, species, "the system")
        missing = set(types) - set(species)
        if missing:
            raise ValueError(
                f"{_BACKEND}: atoms of {' '.join(sorted(missing))} are not among "
                f"the species {' '.join(species)}"
            )
        type_element = setfl.type_elements(elements)
        check_fs_elements(layout, elements)
        number = {symbol: k for k, symbol in enumerate(species)}
        self.types = np.array([number[t] for t in types], dtype=np.int32)
        self.ntypes = len(species)
        type_masses = np.array([setfl.masses[e] for e in type_element])
        self.masses = type_masses[self.types]
        # Per type, end to end, as eam_create takes them. In setfl each element
        # has one density table, the one every other element's atoms receive;
        # in eam/fs, with one element mapped, it is that element's own.
        self.embedding = np.concatenate([setfl.embedding[e] for e in type_element])
        self.density = np.concatenate([setfl.density[e][e] for e in type_element])
        self.rphi = np.concatenate(
            [
                setfl.rphi[type_element[a]][type_element[b]]
                for a in range(self.ntypes)
                for b in range(a + 1)
            ]
        )
        self.drho, self.dr = setfl.drho, setfl.dr
        self.nrho, self.nr = setfl.nrho, setfl.nr
        if neighbor_mode not in ("full", "local"):
            raise ValueError("neighbor_mode must be full or local")
        self.neighbor_mode = neighbor_mode
        self.threads = index(threads)
        if self.threads < 1:
            raise ValueError("threads must be a positive integer")
        self.cutoff = setfl.cutoff
        self.skin = float(skin)
        # The comparison and the error each halve the box. NumPy can warn
        # on both divisions here, while startup computes the half only once.
        if not (
            np.isfinite(self.skin)
            and self.skin > 0
            and self.cutoff + self.skin < self.box.min() / 2
        ):
            raise ValueError(
                f"{_BACKEND} needs the cutoff plus the {self.skin} A skin "
                f"({self.cutoff + self.skin:g} A) under half the shortest box "
                f"length ({self.box.min() / 2:g} A)"
            )
        self.lib = _bind(Path(library))
        self._moving_ids = np.flatnonzero(self.mask).astype(np.int32)
        self._frozen_ids = np.flatnonzero(self.mask == 0).astype(np.int32)
        self._frozen_tree = None
        self._frozen_reference = None
        self._counts = (ct.c_size_t * self.threads)()
        self.handle = None
        self.stats = dict(
            backend="rust_fixed_background",
            force_calls=0,
            builds=0,
            candidate_pair_counts=[],
            setup_s=perf_counter() - t,
            pair_list_s=0.0,
            native_build_s=0.0,
            callback_s=0.0,
            threads_requested=self.threads,
            active_worker_counts={},
            first_worker_pair_counts=None,
            neighbor_mode=self.neighbor_mode,
            full_builds=0,
            local_refreshes=0,
            frozen_change_rebuilds=0,
            full_pair_list_s=0.0,
            local_pair_list_s=0.0,
            full_native_build_s=0.0,
            local_native_refresh_s=0.0,
            invalid_results=0,
        )

    def __copy__(self) -> FixedBackgroundEAM:
        """Refuse with TypeError: a copy would free the same native handle twice."""
        raise TypeError(
            "FixedBackgroundEAM owns its native handle and cannot be copied; "
            "build another evaluator"
        )

    def __deepcopy__(self, memo: dict) -> FixedBackgroundEAM:
        """Refuse, as :meth:`__copy__`."""
        return self.__copy__()

    @classmethod
    def from_config(
        cls,
        lammps_config: Any,
        cell: Any,
        pbc: Any,
        types: Any,
        movable_mask: np.ndarray,
        species: Any = None,
    ) -> FixedBackgroundEAM:
        """Build the evaluator of the search potential named in `[Lammps]`.

        Its types take the ``pair_coeff`` elements, ``species`` is as for the
        constructor, and its force workers are :func:`threads_from_environment`'s. An
        unbuilt library raises RuntimeError; an unsupported potential or system, or a
        bad ``PYKMC_RUST_EAM_THREADS``, raises ValueError.
        """
        from ..config import rust_eam_potential

        threads = threads_from_environment()
        potential, elements, layout = rust_eam_potential(lammps_config)
        missing = missing_library_message()
        if missing is not None:
            raise RuntimeError(missing)
        return cls(
            library_path(),
            potential,
            cell,
            pbc,
            types,
            movable_mask,
            threads=threads,
            elements=elements,
            species=species,
            layout=layout,
        )

    def close(self) -> None:
        """Free the native handle; the next call builds a new one."""
        if self.handle is not None:
            self.lib.eam_destroy(self.handle)
            self.handle = None
        self._frozen_tree = None
        self._frozen_reference = None

    def _timed(self, start: float, *timers: str) -> float:
        """Add the time since ``start`` to each of ``timers`` in stats, then restart."""
        elapsed = perf_counter() - start
        for timer in timers:
            self.stats[timer] += elapsed
        return perf_counter()

    def _wrap(self, xyz: np.ndarray) -> np.ndarray:
        wrapped = np.remainder(xyz, self.box)
        # Rounding tiny negative coordinates modulo L can produce exactly L.
        wrapped[wrapped >= self.box] = 0.0
        return wrapped

    def _build(self, xyz: np.ndarray) -> None:
        t = perf_counter()
        wrapped = self._wrap(xyz)
        tree = cKDTree(wrapped, boxsize=self.box)
        pairs = np.ascontiguousarray(
            tree.query_pairs(self.cutoff + self.skin, output_type="ndarray"),
            dtype=np.int32,
        )
        frozen_reference = frozen_tree = None
        if self.neighbor_mode == "local" and len(self._frozen_ids):
            frozen_reference = xyz[self._frozen_ids]
            frozen_tree = cKDTree(wrapped[self._frozen_ids], boxsize=self.box)
        t = self._timed(t, "pair_list_s", "full_pair_list_s")
        # Guards the FFI lengths taken from the arrays.
        if (len(self.embedding), len(self.density), len(self.rphi)) != (
            self.ntypes * self.nrho,
            self.ntypes * self.nr,
            self.ntypes * (self.ntypes + 1) // 2 * self.nr,
        ):
            raise ValueError("The tables do not match the grid and the atom types")
        handle = self.lib.eam_create(
            len(xyz),
            xyz,
            self.box,
            self.mask,
            self.types,
            self.ntypes,
            len(pairs),
            pairs,
            self.nrho,
            self.drho,
            self.embedding,
            self.nr,
            self.dr,
            self.density,
            self.rphi,
            self.cutoff,
            self.skin,
        )
        if handle is None:
            raise RuntimeError(
                "Rust eam_create rejected the geometry, pair list or potential"
            )
        if self.threads > 1 and self.lib.eam_set_threads(handle, self.threads):
            self.lib.eam_destroy(handle)
            raise RuntimeError("Rust EAM could not start its force workers")
        self._timed(t, "native_build_s", "full_native_build_s")
        self.close()
        self.handle = handle
        self._frozen_reference = frozen_reference
        self._frozen_tree = frozen_tree
        self.stats["builds"] += 1
        self.stats["full_builds"] += 1
        self.stats["candidate_pair_counts"].append(len(pairs))

    def _mobile_pairs(self, xyz: np.ndarray) -> np.ndarray:
        """Return full-cell ids of mobile-mobile and mobile-frozen skin neighbours."""
        mobile = self._wrap(xyz[self._moving_ids])
        reach = self.cutoff + self.skin
        mobile_tree = cKDTree(mobile, boxsize=self.box)
        within = mobile_tree.query_pairs(reach, output_type="ndarray")
        mobile_pairs = self._moving_ids[within]
        if self._frozen_tree is None or len(mobile) == 0:
            return np.ascontiguousarray(mobile_pairs, dtype=np.int32)
        neighbors = self._frozen_tree.query_ball_point(
            mobile, reach, return_sorted=False
        )
        sizes = np.fromiter(map(len, neighbors), dtype=np.intp, count=len(mobile))
        count = sizes.sum()
        if count == 0:
            return np.ascontiguousarray(mobile_pairs, dtype=np.int32)
        pairs = np.empty((len(within) + count, 2), dtype=np.int32)
        pairs[: len(within)] = mobile_pairs
        cross = pairs[len(within) :]
        cross[:, 0] = np.repeat(self._moving_ids, sizes)
        # Empty individual neighbor lists have float dtype if concatenated by NumPy.
        local_frozen = np.concatenate(neighbors, dtype=np.intp, casting="unsafe")
        cross[:, 1] = self._frozen_ids[local_frozen]
        return pairs

    def _rebuild(self, xyz: np.ndarray) -> None:
        if self.neighbor_mode == "full":
            self._build(xyz)
            return
        if self._frozen_reference is not None:
            frozen = xyz[self._frozen_ids]
            if not np.array_equal(frozen, self._frozen_reference):
                delta = frozen - self._frozen_reference
                if np.any(delta - self.box * np.rint(delta / self.box)):
                    self._build(xyz)
                    self.stats["frozen_change_rebuilds"] += 1
                    return
        t = perf_counter()
        pairs = self._mobile_pairs(xyz)
        t = self._timed(t, "pair_list_s", "local_pair_list_s")
        status = self.lib.eam_refresh_mobile(self.handle, xyz, len(pairs), pairs)
        self._timed(t, "native_build_s", "local_native_refresh_s")
        if status == _NEEDS_REBUILD:
            # The native fixed-background guard is authoritative.
            self._build(xyz)
            self.stats["frozen_change_rebuilds"] += 1
            return
        if status:
            raise RuntimeError(f"Rust eam_refresh_mobile returned {status}")
        self.stats["builds"] += 1
        self.stats["local_refreshes"] += 1
        self.stats["candidate_pair_counts"].append(len(pairs))

    def __call__(self, positions: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the energy (eV) and the masked forces (eV/Å) at ``positions``."""
        t = perf_counter()
        xyz = np.ascontiguousarray(positions, dtype=np.float64)
        if xyz.shape != (len(self.mask), 3):
            raise ValueError("Geometry differs from the EAM instance atom count")
        # No neighbour list can be built on a NaN, infinite or out-of-bound
        # coordinate (the comparison is False for NaN), and no step from one
        # imaged exactly; eam_eval refuses them too (_NON_FINITE), as it
        # refuses a non-finite energy or force. Its other refusals (_INVALID)
        # are misuse and raise.
        if not (np.abs(xyz) <= self._bound).all():
            return self._invalid(xyz, t)
        if self.handle is None:
            self._build(xyz)
        energy = ct.c_double()
        forces = np.empty_like(xyz)
        rc = self.lib.eam_eval(self.handle, xyz, ct.byref(energy), forces)
        if rc == _NEEDS_REBUILD:
            self._rebuild(xyz)
            rc = self.lib.eam_eval(self.handle, xyz, ct.byref(energy), forces)
        if rc == _NON_FINITE:
            return self._invalid(xyz, t)
        if rc:  # _INVALID, or a status this adapter does not know: never a search's
            raise RuntimeError(f"Rust eam_eval returned {rc}")
        count = self.lib.eam_worker_pairs(self.handle, self._counts, self.threads)
        pairs = self._counts[:count]
        active = sum(n > 0 for n in pairs)
        histogram = self.stats["active_worker_counts"]
        histogram[active] = histogram.get(active, 0) + 1
        if self.stats["first_worker_pair_counts"] is None:
            self.stats["first_worker_pair_counts"] = pairs
        self.stats["force_calls"] += 1
        self.stats["callback_s"] += perf_counter() - t
        return energy.value, forces

    def _invalid(self, xyz: np.ndarray, t: float) -> tuple[float, np.ndarray]:
        """Return the NaN energy and forces of a geometry with no finite answer."""
        self.stats["invalid_results"] += 1
        self.stats["force_calls"] += 1
        self.stats["callback_s"] += perf_counter() - t
        return math.nan, np.full_like(xyz, math.nan)


def ranks_per_search(world_size: int, n_sessions: int) -> int:
    """Return the most MPI ranks a session (and so a search) gets.

    Rank 0 runs the KMC loop; the others are split into ``n_sessions``
    near-equal blocks, as :class:`pykmc.manager.factory.ManagerFactory` does.
    """
    workers = max(world_size - 1, 0)
    return -(-workers // n_sessions) if n_sessions > 0 else workers


def check_force_backend(config: Any, world_size: int) -> None:
    """Refuse ``py_artn_force_backend = rust`` on a system or launch it cannot run.

    Called on every rank once the input is read, before any engine starts; it does
    nothing with another backend. It needs one MPI rank per search (``world_size``
    is the size of ``MPI.COMM_WORLD``), a well-formed metal-units potential in the
    search pair style's layout, one ``pair_coeff`` element per species of the
    initial configuration, in the file and in the species' alphabetical order, a
    fully periodic orthorhombic cell, the cutoff plus :data:`SKIN` under half the
    shortest box length, and a library that loads. Each refusal is a ValueError.
    ``PYKMC_RUST_EAM_THREADS`` is read where each evaluator is built, so a value set
    on one rank cannot fail that rank at start-up; a malformed one raises ValueError
    when that rank builds its evaluator.
    """
    if config.eventsearch.py_artn_force_backend != "rust":
        return
    from ..config import rust_eam_potential
    from ..system import System

    n_sessions = config.control.n_sessions
    ranks = ranks_per_search(world_size, n_sessions)
    if ranks > 1:
        raise ValueError(
            f"{_BACKEND} runs a search on one MPI rank, and {world_size} ranks with "
            f"n_sessions = {n_sessions} give a search up to {ranks} ranks: launch "
            f"n_sessions + 1 = {n_sessions + 1} ranks"
        )
    potential, elements, layout = rust_eam_potential(config.lammps)
    setfl = read_eam_file(potential, layout)
    system = System.create_from_file(config.control.initial_config)
    species = sorted(set(system.types))
    if len(elements) != len(species):  # read the path again only to name it
        _check_type_count(elements, species, config.control.initial_config)
    setfl.type_elements(elements)
    # Out of type order, atoms would get another element's tables, and LAMMPS runs it.
    for k, (element, symbol) in enumerate(zip(elements, species, strict=True), start=1):
        if element != symbol:
            raise ValueError(
                f"{_BACKEND}: type {k} is {symbol} (types follow the species in "
                f"alphabetical order: {' '.join(species)}), and pair_coeff maps "
                f"it to {element}"
            )
    _check_reach(setfl.cutoff, SKIN, _box(system.cell, system.pbc))
    missing = missing_library_message()
    if missing is not None:
        raise ValueError(missing)
