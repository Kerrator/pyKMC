"""Python ARTn forces from the optional Rust EAM library.

``[EventSearch] py_artn_force_backend = rust`` gives Python ARTn's searches and
refinements their forces from :class:`FixedBackgroundEAM`, a single-core
evaluator of a one-element ``eam/alloy`` (setfl) potential on a fully periodic
orthorhombic cell, instead of a LAMMPS instance. The evaluator lives in the
crate ``native/fixed-background-eam``, built into the ``pykmc`` package only
when pyKMC is installed with ``PYKMC_BUILD_RUST_EAM=1``, and called through
ctypes.

The evaluator returns the full cell's energy, and forces on the movable atoms
only (zero elsewhere): the atoms outside the movable mask, `[frozen_atoms]`
among them, are a fixed background whose pair and embedding terms are summed
once. Its neighbour list reaches the cutoff plus :data:`SKIN`. When a movable
atom has moved more than half the skin, the pairs that touch movable atoms are
listed again; when a background atom moves, the evaluator is rebuilt.

:func:`check_force_backend` makes the start-up checks the input alone cannot.
"""

from __future__ import annotations

import ctypes as ct
import sys
from operator import index
from pathlib import Path
from time import perf_counter
from typing import Any, NamedTuple, Optional

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "BUILD_VARIABLE",
    "FixedBackgroundEAM",
    "SKIN",
    "check_force_backend",
    "library_path",
    "missing_library_message",
    "read_setfl",
]

#: Verlet skin of the evaluator's neighbour list, Å.
SKIN = 0.5
#: Environment variable that builds the library at install time.
BUILD_VARIABLE = "PYKMC_BUILD_RUST_EAM"
# Must match setup.py's LIBRARY.
LIBRARY_NAMES = {
    "darwin": "libfixed_background_eam.dylib",
    "win32": "fixed_background_eam.dll",
}
_NEEDS_REBUILD = 1
_BACKEND = "[EventSearch] py_artn_force_backend = rust"


def library_path() -> Path:
    """Return where the built library sits: in the ``pykmc`` package directory."""
    name = LIBRARY_NAMES.get(sys.platform, "libfixed_background_eam.so")
    return Path(__file__).resolve().parents[1] / name


def missing_library_message() -> Optional[str]:
    """Return why the Rust EAM library cannot be used, or None if it is built."""
    path = library_path()
    if path.is_file():
        return None
    return (
        f"{_BACKEND} needs the Rust EAM library {path.name}, which is not built in "
        f"this pyKMC install ({path.parent}). Install pyKMC with "
        f"{BUILD_VARIABLE}=1 and Rust's cargo on PATH, e.g. "
        f"`{BUILD_VARIABLE}=1 pip install -e .` in the pyKMC checkout "
        "(user guide, 'Python ARTn forces from Rust')."
    )


def _bind(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(Path(path).resolve()))
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.eam_create.argtypes = [
        ct.c_size_t,  # n
        f64,  # xyz (n, 3)
        f64,  # box lengths (3,)
        u8,  # movable mask (n,)
        ct.c_size_t,  # npairs
        i32,  # pairs (npairs, 2)
        ct.c_size_t,  # nrho
        ct.c_double,  # drho
        f64,  # embedding F(rho)
        ct.c_size_t,  # nr
        ct.c_double,  # dr
        f64,  # density rho(r)
        f64,  # r * phi(r)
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


class Setfl(NamedTuple):
    """The parts of a setfl (``eam/alloy``) file the evaluator reads."""

    elements: list[str]
    cutoff: float  # Å
    mass: Optional[float]  # amu; None unless the file has one element
    table: Optional[tuple]  # eam_create's table arguments; None as for mass


def read_setfl(path: str | Path, header_only: bool = False) -> Setfl:
    """Read a setfl file: its elements and cutoff, and the table if it has one element.

    Raises
    ------
    ValueError
        If the file is not a setfl file, or its one-element table is malformed.

    """
    with Path(path).open() as source:
        lines = [source.readline() for _ in range(5)]
        words, grid = lines[3].split(), lines[4].split()
        try:
            count = int(words[0])
            nrho, drho = int(grid[0]), float(grid[1])
            nr, dr, cutoff = int(grid[2]), float(grid[3]), float(grid[4])
        except (IndexError, ValueError):
            count = -1
        if count < 1 or len(words) != count + 1 or len(grid) != 5:
            raise ValueError(f"{path} is not a setfl (eam/alloy) file")
        elements = words[1:]
        if header_only or len(elements) != 1:
            return Setfl(elements, cutoff, None, None)
        element = source.readline().split()
        mass = float(element[1]) if len(element) > 1 else float("nan")
        if not (np.isfinite(mass) and mass > 0):
            raise ValueError(f"{path}: the element line has no positive mass")
        table = np.array(source.read().split(), dtype=np.float64)
    if table.size != nrho + 2 * nr or not np.isfinite(table).all():
        raise ValueError(
            f"{path}: expected {nrho + 2 * nr} finite table values for one element, "
            f"found {table.size}"
        )
    embedding, density, rphi = np.split(table, [nrho, nrho + nr])
    return Setfl(
        elements,
        cutoff,
        mass,
        (nrho, drho, embedding, nr, dr, density, rphi, cutoff),
    )


class FixedBackgroundEAM:
    """Full-cell energy and masked forces of one-element EAM, in the given atom order.

    Called with the (N, 3) positions in Å, it returns ``(energy, forces)`` in eV
    and eV/Å, the query Python ARTn takes. Forces are zero outside
    ``movable_mask``. Close it (or use :func:`contextlib.closing`) to free
    the native handle.

    Parameters
    ----------
    library : str | Path
        The shared library (:func:`library_path`).
    potential : str | Path
        The one-element setfl file.
    cell, pbc
        The cell, which must be orthorhombic, and its periodicity, which must be
        full.
    types : sequence of str
        Each atom's element; all must be the potential's element.
    movable_mask : np.ndarray
        (N,) bool: the atoms that get forces and may move.
    skin : float
        Neighbour-list skin, Å.
    threads : int
        Native force workers; 1 is the scalar path pyKMC uses.
    neighbor_mode : {"local", "full"}
        After a skin breach, list again only the pairs that touch movable atoms
        ("local") or rebuild the whole evaluator ("full"). Both give the same
        numbers.

    Raises
    ------
    ValueError
        If the system or potential is one it does not support.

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
    ) -> None:
        t = perf_counter()
        cell = np.asarray(cell, dtype=np.float64)
        if (
            cell.shape != (3, 3)
            or not np.all(np.asarray(pbc))
            or not np.array_equal(cell, np.diag(np.diag(cell)))
        ):
            raise ValueError(f"{_BACKEND} needs a fully periodic orthorhombic cell")
        self.box = np.ascontiguousarray(np.diag(cell))
        setfl = read_setfl(potential)
        if len(setfl.elements) != 1:
            raise ValueError(f"{_BACKEND} needs one species; {potential} has several")
        self.element = setfl.elements[0]
        self.mask = np.array(movable_mask, dtype=np.uint8, copy=True, order="C")
        if self.mask.shape != (len(types),):
            raise ValueError("The movable mask must have one entry per atom")
        if not np.all(np.asarray(types) == self.element):
            raise ValueError(f"{_BACKEND} needs every atom to be {self.element}")
        if neighbor_mode not in ("full", "local"):
            raise ValueError("neighbor_mode must be full or local")
        self.neighbor_mode = neighbor_mode
        self.threads = index(threads)
        if self.threads < 1:
            raise ValueError("threads must be a positive integer")
        self.mass_amu, self.table = setfl.mass, setfl.table
        self.cutoff = setfl.cutoff
        self.skin = float(skin)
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
        )

    @classmethod
    def from_config(
        cls,
        lammps_config: Any,
        cell: Any,
        pbc: Any,
        types: Any,
        movable_mask: np.ndarray,
    ) -> FixedBackgroundEAM:
        """Build the serial evaluator of the search potential named in `[Lammps]`.

        Raises
        ------
        RuntimeError
            If the library is not built (the message names the build variable).
        ValueError
            If the potential or the system is one it does not support.

        """
        from ..config import rust_eam_potential

        potential, _element = rust_eam_potential(lammps_config)
        missing = missing_library_message()
        if missing is not None:
            raise RuntimeError(missing)
        return cls(library_path(), potential, cell, pbc, types, movable_mask)

    def close(self) -> None:
        """Free the native handle; the next call builds a new one."""
        if self.handle is not None:
            self.lib.eam_destroy(self.handle)
            self.handle = None
        self._frozen_tree = None
        self._frozen_reference = None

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
        elapsed = perf_counter() - t
        self.stats["pair_list_s"] += elapsed
        self.stats["full_pair_list_s"] += elapsed
        t = perf_counter()
        handle = self.lib.eam_create(
            len(xyz),
            xyz,
            self.box,
            self.mask,
            len(pairs),
            pairs,
            *self.table,
            self.skin,
        )
        if handle is None:
            raise RuntimeError(
                "Rust eam_create rejected the geometry, pair list or potential"
            )
        if self.threads > 1 and self.lib.eam_set_threads(handle, self.threads):
            self.lib.eam_destroy(handle)
            raise RuntimeError("Rust EAM could not start its force workers")
        elapsed = perf_counter() - t
        self.stats["native_build_s"] += elapsed
        self.stats["full_native_build_s"] += elapsed
        self.close()
        self.handle = handle
        self._frozen_reference = frozen_reference
        self._frozen_tree = frozen_tree
        self.stats["builds"] += 1
        self.stats["full_builds"] += 1
        self.stats["candidate_pair_counts"].append(len(pairs))

    def _mobile_pairs(self, xyz: np.ndarray) -> np.ndarray:
        """Return full-cell indices of mobile–mobile and mobile–frozen skin neighbors."""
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
        elapsed = perf_counter() - t
        self.stats["pair_list_s"] += elapsed
        self.stats["local_pair_list_s"] += elapsed
        t = perf_counter()
        status = self.lib.eam_refresh_mobile(self.handle, xyz, len(pairs), pairs)
        elapsed = perf_counter() - t
        self.stats["native_build_s"] += elapsed
        self.stats["local_native_refresh_s"] += elapsed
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
        if self.handle is None:
            self._build(xyz)
        energy = ct.c_double()
        forces = np.empty_like(xyz)
        rc = self.lib.eam_eval(self.handle, xyz, ct.byref(energy), forces)
        if rc == _NEEDS_REBUILD:
            self._rebuild(xyz)
            rc = self.lib.eam_eval(self.handle, xyz, ct.byref(energy), forces)
        if rc:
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


def ranks_per_search(world_size: int, n_sessions: int) -> int:
    """Return the most MPI ranks a session (and so a search) gets.

    Rank 0 runs the KMC loop; the others are split into ``n_sessions``
    near-equal blocks, as :class:`pykmc.manager.factory.ManagerFactory` does.
    """
    workers = max(world_size - 1, 0)
    return -(-workers // n_sessions) if n_sessions > 0 else workers


def check_force_backend(config: Any, world_size: int) -> None:
    """Refuse ``py_artn_force_backend = rust`` on a system or launch it cannot run.

    Called once the input is read, on every rank, before any engine starts;
    `Config` has already refused what the input alone rules out. Does nothing
    with the default backend. Checks, in order: one MPI rank per search; one
    species in the potential file and in the initial configuration, the
    potential's element; a fully periodic orthorhombic cell; the cutoff plus
    :data:`SKIN` under half the shortest box length; and that the library is
    built.

    Parameters
    ----------
    config : Config
        The run's configuration.
    world_size : int
        Size of ``MPI.COMM_WORLD``.

    Raises
    ------
    ValueError
        Naming the reason the run is refused.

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
    potential, element = rust_eam_potential(config.lammps)
    setfl = read_setfl(potential, header_only=True)
    if len(setfl.elements) != 1:
        raise ValueError(
            f"{_BACKEND} needs one species; {potential} has "
            f"{len(setfl.elements)} ({' '.join(setfl.elements)})"
        )
    if element != setfl.elements[0]:
        raise ValueError(
            f"{_BACKEND}: pair_coeff maps {element}, and {potential} holds "
            f"{setfl.elements[0]}"
        )
    system = System.create_from_file(config.control.initial_config)
    species = sorted(set(system.types))
    if len(species) != 1:
        raise ValueError(
            f"{_BACKEND} needs one species; {config.control.initial_config} has "
            f"{len(species)} ({' '.join(species)})"
        )
    if species[0] != element:
        raise ValueError(
            f"{_BACKEND}: the atoms are {species[0]} and the potential is {element}"
        )
    cell = np.asarray(system.cell, dtype=float)
    if not np.all(system.pbc) or not np.array_equal(cell, np.diag(np.diag(cell))):
        raise ValueError(
            f"{_BACKEND} needs an orthorhombic cell, periodic along x, y and z; "
            f"the cell is {cell.tolist()} with pbc {np.asarray(system.pbc).tolist()}"
        )
    half = np.diag(cell).min() / 2
    if not setfl.cutoff + SKIN < half:
        raise ValueError(
            f"{_BACKEND} needs the potential cutoff plus the {SKIN} A skin "
            f"({setfl.cutoff + SKIN:g} A) under half the shortest box length "
            f"({half:g} A)"
        )
    missing = missing_library_message()
    if missing is not None:
        raise ValueError(missing)
