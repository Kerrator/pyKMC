"""Force queries for one dimer search on its private serial LAMMPS engine."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from ase.cell import Cell

from ..dimer import _minimum_image, _wrap

if TYPE_CHECKING:
    from .lammps import LammpsEngine

ForceQuery = Callable[[np.ndarray], tuple[float, np.ndarray]]
_NEIGHBOR_SKIN = 0.5  # Å
#: Force check of the Rust backend against LAMMPS: largest energy difference per
#: atom of the evaluated system (eV) and largest force component difference on
#: the movable atoms (eV/Å).
RUST_CHECK_ENERGY_PER_ATOM = 1e-8
RUST_CHECK_FORCE = 1e-6


class _EAMForceEvaluator:
    """Evaluate prescribed positions on the private serial engine for one search."""

    def __init__(self, engine: LammpsEngine, cell: Cell, pbc: np.ndarray) -> None:
        self.engine = engine
        self.cell = np.asarray(cell)
        self.pbc = pbc
        self.fixed_axes = None if pbc.all() else np.linalg.inv(self.cell)[:, ~pbc]
        self.previous: np.ndarray | None = None

    def __call__(self, positions: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the fresh EAM potential energy and forces at this geometry."""
        engine = self.engine
        delta = None if self.previous is None else positions - self.previous
        small_step = delta is not None and np.max(np.abs(delta)) <= _NEIGHBOR_SKIN / 2
        if small_step and self.fixed_axes is not None:
            # Let full setup detect a lost atom immediately at a fixed face.
            fixed = positions @ self.fixed_axes
            small_step = np.all((fixed >= 0) & (fixed < 1))
        if small_step:
            # With dt = 1 in metal units, nve/noforce translates every atom by
            # its prescribed increment. Verlet updates ghosts and checks the
            # accumulated displacement against half the skin before computing
            # the EAM energy and forces. Scattering x and skipping setup would
            # bypass this part of the integration loop.
            velocity = np.ascontiguousarray(
                engine._positions_to_lammps(delta), dtype=np.float64
            )
            engine.lmp.scatter_atoms(
                "v", 1, 3, velocity.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            )
            engine.command("run 1 pre no post no")
            values = engine.lmp.get_thermo("pe"), engine._gather_forces()
        else:
            # A new search may change the frozen group. Use full setup for it
            # and for large jumps, including a change of periodic image.
            values = engine.get_energy_and_forces(_wrap(positions, self.cell, self.pbc))
        # The minimizer can update its positions in place between calls.
        self.previous = positions.copy()
        return values


def configure_neighbor_reuse(engine: LammpsEngine) -> None:
    """Configure Verlet updates on the worker's private EAM instance."""
    engine.command(f"neighbor {_NEIGHBOR_SKIN} bin")
    engine.command("neigh_modify delay 0 every 1 check yes")
    engine.command("thermo_style custom step pe")
    engine.command("timestep 1")
    engine.command("fix f_dimer_displace all nve/noforce")


def _interaction_bound(engine: LammpsEngine, reuse: bool) -> float | None:
    """Read an upper bound for this initialized EAM instance's pair cutoff.

    In single-collection communication mode LAMMPS reports at least the
    largest active pair cutoff plus the neighbor skin. Only subtract a skin
    explicitly set by this worker. Native EAM exposes no cutoff via extract_pair.
    """
    comm = engine.comm
    if comm is not None and comm.Get_size() == 1:
        comm = None
    leader = comm is None or comm.Get_rank() == 0
    directory = None
    path = None
    bound = None
    try:
        if leader:
            try:
                directory = TemporaryDirectory()
                path = str(Path(directory.name) / "communication")
            except OSError:
                pass
        if comm is not None:
            path = comm.bcast(path, root=0)
        if path is not None:
            # All ranks run the same command; LAMMPS writes only on rank zero.
            success = True
            try:
                engine.command(f'info communication out overwrite "{path}"')
            except OSError:
                success = False
            if comm is not None:
                success = all(comm.allgather(success))
            if leader and success:
                bound = _read_interaction_bound(Path(path), reuse)
    finally:
        if directory is not None:
            try:
                directory.cleanup()
            except OSError:
                bound = None
    return comm.bcast(bound, root=0) if comm is not None else bound


def _read_interaction_bound(path: Path, reuse: bool) -> float | None:
    """Read the interaction bound from the communication report, on rank zero."""
    try:
        for line in path.read_text().splitlines():
            if line.startswith("Communication cutoff = "):
                limit = float(line.split("=")[1])
                if reuse:
                    limit -= _NEIGHBOR_SKIN
                if np.isfinite(limit) and limit > 0:
                    # Older LAMMPS reports can round to six significant digits.
                    return limit + 1e-5 * (limit + _NEIGHBOR_SKIN)
    except (OSError, ValueError):
        pass
    return None


def _crop_selection(
    start: np.ndarray,
    movable: np.ndarray,
    center: np.ndarray,
    lattice: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
) -> tuple[np.ndarray, Callable[[np.ndarray], bool]] | None:
    """Return kept atom indices and a reach check, or None if a crop saves little."""

    def radii(x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(_minimum_image(x - center, lattice, pbc), axis=1)

    distance = radii(start)
    # The 0.5 margin lets atoms move a little outward before the full system is used.
    max_reach = float(distance[movable].max()) + 0.5
    # The embedding force needs the neighbors of each movable atom's
    # neighbors. Keep both shells around every position a movable atom may reach.
    kept = np.flatnonzero(distance <= np.nextafter(max_reach + 2 * cutoff, np.inf))
    # A nearly full crop adds mapping and checking work and saves little.
    if len(kept) > 0.9 * len(start):
        return None

    def within_reach(positions: np.ndarray) -> bool:
        return bool(np.all(radii(positions) <= max_reach))

    return kept, within_reach


def _cropped_query(
    engine: LammpsEngine,
    full: ForceQuery,
    types: Sequence[str] | np.ndarray,
    start: np.ndarray,
    full_energy: float,
    cell: Cell,
    pbc: np.ndarray,
    movable: np.ndarray,
    central_atom: int,
    reuse: bool,
    resources: ExitStack,
) -> ForceQuery:
    """Build a per-search local instance only if enough frozen atoms can be omitted."""
    from .lammps import LammpsEngine

    cutoff = _interaction_bound(engine, reuse)
    if cutoff is None:
        return full
    lattice = np.asarray(cell)
    selection = _crop_selection(
        start, movable, start[central_atom].copy(), lattice, pbc, cutoff
    )
    if selection is None:
        return full
    kept, within_reach = selection
    local = LammpsEngine(
        engine.config,
        engine.comm,
        engine_id=f"crop.{engine.engine_id}",
        search_instance=True,
    )
    resources.callback(local.close)
    local.start()
    local.initialize_parameters()
    local.initialize_system(
        np.asarray(types)[kept],
        _wrap(start[kept], lattice, pbc),
        cell,
        pbc,
        species=sorted(set(types)),
    )
    local.initialize_potential()
    if reuse:
        configure_neighbor_reuse(local)
    local_evaluate = (
        _EAMForceEvaluator(local, cell, pbc) if reuse else local.get_energy_and_forces
    )
    local_energy, _ = local_evaluate(start[kept])
    offset = full_energy - local_energy
    if not np.isfinite(offset):
        return full
    frozen = np.flatnonzero(~movable)
    frozen_positions = start[frozen]
    mobile = np.flatnonzero(movable)
    local_mobile = np.flatnonzero(movable[kept])
    use_full = False

    def evaluate(positions: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal use_full
        if not use_full:
            use_full = not (
                np.array_equal(positions[frozen], frozen_positions)
                and within_reach(positions[mobile])
            )
        if not use_full:
            energy, local_forces = local_evaluate(positions[kept])
            mobile_forces = local_forces[local_mobile]
            if np.isfinite(energy) and np.isfinite(mobile_forces).all():
                forces = np.zeros_like(positions)
                forces[mobile] = mobile_forces
                return energy + offset, forces
            use_full = True
        return full(positions)

    return evaluate


class LeftActiveVolume(Exception):
    """A movable atom moved past the local system's margin; the search ends."""


def read_force_cutoff(engine: LammpsEngine, species: Sequence[str]) -> float:
    """Return the largest force cutoff of the potential, read once on a small system.

    As HTST reads it: one atom per species, 3 Å apart, in a 40 Å periodic cube,
    with a zero neighbor skin, so the communication cutoff LAMMPS reports is the
    largest pair cutoff. ``engine`` must be started and hold no system; it is
    cleared again afterwards.

    Raises
    ------
    RuntimeError
        If LAMMPS does not report the cutoff.

    """
    positions = np.full((len(species), 3), 3.0)
    positions[:, 0] += 3.0 * np.arange(len(species))
    engine.initialize_system(
        list(species), positions, Cell(40.0 * np.eye(3)), (True,) * 3, species=species
    )
    engine.initialize_potential()
    engine.command("neighbor 0.0 bin")
    engine.command("run 0 post no")
    cutoff = _interaction_bound(engine, reuse=False)
    engine.command("clear")
    engine.initialize_parameters()
    if cutoff is None:
        raise RuntimeError("local_system: LAMMPS did not report the force cutoff")
    return cutoff


def local_system_atoms(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    movable: np.ndarray,
    centre: np.ndarray,
    margin: float,
    cutoff: float,
) -> tuple[np.ndarray, float]:
    """Return which atoms form the local system, and how far movable atoms may go.

    The local system is a core-shell sphere around ``centre`` (minimum image on
    the periodic axes): the core reaches ``margin`` beyond the farthest movable
    atom, and the shell adds two force cutoffs, so that every atom whose EAM
    density a movable atom within the core affects keeps all its neighbors.

    Returns
    -------
    tuple[np.ndarray, float]
        The (N,) mask of the local system and the core radius, Å: movable atoms
        farther than that from ``centre`` leave the region where the local
        system's forces are those of the full cell.

    """
    from ..region import CoreShellParams, RegionStrategy
    from ..utils.geometry import minimum_image

    _, radii = minimum_image(positions[movable] - centre, cell, pbc)
    reach = float(np.max(radii, initial=0.0)) + margin
    region = RegionStrategy.create(
        "core_shell",
        config=CoreShellParams(
            center=centre, core_radius=reach, shell_thickness=2 * cutoff
        ),
    )
    return region.contains(positions, cell, pbc), reach


def local_system_query(
    evaluate: ForceQuery,
    movable: np.ndarray,
    centre: np.ndarray,
    reach: float | None,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> ForceQuery:
    """Wrap a local system's evaluation for one search.

    Energies are relative to the first call, which the dimer core makes at its
    start. Forces are the local instance's, in local atom order; the core
    zeroes them on the fixed atoms. With ``reach`` set, a call whose movable
    atoms are not all within ``reach`` of ``centre`` (minimum image) raises
    :class:`LeftActiveVolume` instead of evaluating.
    """
    from ..utils.geometry import minimum_image

    mobile = np.flatnonzero(movable)
    start_energy = None

    def query(positions: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal start_energy
        if reach is not None:
            _, radii = minimum_image(positions[mobile] - centre, cell, pbc)
            if np.max(radii, initial=0.0) > reach:
                raise LeftActiveVolume
        energy, forces = evaluate(positions)
        if start_energy is None:
            start_energy = energy
        return energy - start_energy, forces

    return query


def dimer_force_query(
    engine: LammpsEngine,
    types: Sequence[str] | np.ndarray,
    cell: Cell,
    pbc: np.ndarray,
    movable: np.ndarray,
    central_atom: int,
    reuse: bool,
    crop: bool,
    resources: ExitStack,
) -> ForceQuery:
    """Create a query in full pyKMC atom order for the lifetime of one search."""
    full = (
        _EAMForceEvaluator(engine, cell, pbc) if reuse else engine.get_energy_and_forces
    )
    if not crop or movable.all() or not movable.any():
        return full
    query = None

    def evaluate(positions: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal query
        if query is None:
            # The first dimer evaluation is always at its starting geometry.
            # Use its full-system result to anchor the absolute energy.
            energy, forces = full(positions)
            query = full
            if np.isfinite(energy) and np.isfinite(forces).all():
                query = _cropped_query(
                    engine,
                    full,
                    types,
                    positions,
                    energy,
                    cell,
                    pbc,
                    movable,
                    central_atom,
                    reuse,
                    resources,
                )
            return energy, forces
        return query(positions)

    return evaluate


def rust_evaluator(
    lammps_config: Any,
    cell: np.ndarray,
    pbc: np.ndarray,
    types: Sequence[str] | np.ndarray,
    movable: np.ndarray,
    species: Sequence[str],
) -> tuple[Any, Optional[str]]:
    """Build the Rust EAM evaluator of the search potential, or say why it cannot.

    Returns
    -------
    tuple
        The :class:`~pykmc.engine.rust_eam.FixedBackgroundEAM` on ``types`` in
        ``cell`` with forces on ``movable``, and None; or None and the reason
        (the library is not built, the pair style or potential is one it does
        not support or cannot read, or the cell is not fully periodic and
        orthorhombic with the cutoff plus skin under half its shortest length).

    """
    from .rust_eam import FixedBackgroundEAM

    try:
        evaluator = FixedBackgroundEAM.from_config(
            lammps_config, cell, pbc, types, movable, species=list(species)
        )
    except (OSError, RuntimeError, ValueError) as err:
        return None, f"{type(err).__name__}: {err}"
    return evaluator, None


def rust_force_mismatch(
    rust: ForceQuery,
    lammps: tuple[float, np.ndarray],
    positions: np.ndarray,
    movable: np.ndarray,
) -> tuple[Optional[str], float, float]:
    """Compare Rust's energy and movable-atom forces at ``positions`` with LAMMPS's.

    Returns
    -------
    tuple
        None when both are within :data:`RUST_CHECK_ENERGY_PER_ATOM` (times the
        atom count) and :data:`RUST_CHECK_FORCE`, else the reason; then the
        absolute energy difference (eV) and the largest force component
        difference on the movable atoms (eV/Å).

    """
    energy, forces = rust(positions)
    reference_energy, reference_forces = lammps
    d_energy = abs(float(energy) - float(reference_energy))
    d_force = float(
        np.max(np.abs(forces[movable] - reference_forces[movable]), initial=0.0)
    )
    limit = RUST_CHECK_ENERGY_PER_ATOM * len(positions)
    if not (d_energy <= limit and d_force <= RUST_CHECK_FORCE):
        return (
            f"Rust and LAMMPS differ by {d_energy:.3g} eV (limit {limit:.3g}) and "
            f"{d_force:.3g} eV/A (limit {RUST_CHECK_FORCE:g})",
            d_energy,
            d_force,
        )
    return None, d_energy, d_force
