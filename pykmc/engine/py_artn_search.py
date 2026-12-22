"""Run one Python ARTn search or refinement per worker request.

Full-system LAMMPS forces can span ranks. Active volumes use the worker
leader, and the Rust evaluator requires a single-rank worker.
"""

from __future__ import annotations

import ctypes
from contextlib import closing, contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional, cast

import numpy as np
from ase.cell import Cell
from mpi4py import MPI

from ..py_artn import EnergyAndForces, RefineResult
from ..py_artn import py_artn_refine as run_refine
from ..py_artn import py_artn_search as run_py_artn
from ..config import (
    search_pair_style,
    supports_neighbor_reuse,
    validate_dimer_eam_style,
    validate_dimer_neighbor_reuse,
)
from ..dimer import DimerResult, SearchStart, _minimum_image, _wrap
from ..search_rules import map_to_full_system
from ..system import System
from ..utils.geometry import minimum_image
from .base import EngineExtension
from .defect_forces import DefectForces
from .dimer_forces import (
    _NEIGHBOR_SKIN,
    configure_neighbor_reuse,
    dimer_force_query,
)
from .dimer_search import DimerSearchExtension, _movable_mask

if TYPE_CHECKING:
    from ..region.defect_volume import DefectSelection
    from .lammps import LammpsEngine

__all__ = ["PyArtnSearchExtension", "with_refiner"]


def _set_outer_start(
    start: np.ndarray,
    held: np.ndarray,
    outer_start: Optional[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Set additional starting coordinates without changing the pre-relaxation mask."""
    if outer_start is None:
        return
    atoms, coordinates = map(np.asarray, outer_start)
    if (
        atoms.ndim != 1
        or not np.issubdtype(atoms.dtype, np.integer)
        or np.any(atoms < 0)
        or np.any(atoms >= len(start))
        or len(np.unique(atoms)) != len(atoms)
        or np.any(np.isin(atoms, held))
        or coordinates.shape != (len(atoms), 3)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError(
            "outer_start needs distinct free atoms and finite (N, 3) positions"
        )
    start[atoms] = coordinates


def with_refiner(
    extensions: list[type[EngineExtension]], refine_style: str
) -> list[type[EngineExtension]]:
    """Include the Python ARTn extension in place of its base when refining with it."""
    extensions = list(extensions)
    if refine_style != "py_artn" or any(
        issubclass(ext, PyArtnSearchExtension) for ext in extensions
    ):
        return extensions
    kept = [ext for ext in extensions if not issubclass(PyArtnSearchExtension, ext)]
    return [*kept, PyArtnSearchExtension]


class PyArtnSearchExtension(DimerSearchExtension):
    """Run Python ARTn on full-system or active-volume coordinates.

    Worker requests use full-system atom order and (N, 3) positions in Å.
    Only the leader returns a result. Other ranks return None.
    """

    def py_artn_cutoff(self, species: list[str]) -> Optional[float]:
        """Read the EAM cutoff bound once per species list on the worker leader."""
        comm = self.engine.comm
        if comm is not None and comm.Get_rank() != 0:
            return None
        validate_dimer_eam_style(search_pair_style(self.engine.config), "defect volume")
        key = tuple(sorted(set(species)))
        if self._force_cutoff is not None and self._force_cutoff[0] == key:
            return self._force_cutoff[1]
        try:
            return self._local_instance(key)[1]
        except BaseException:
            self._drop_dedicated_engine()
            raise

    @contextmanager
    def _defect_forces(
        self,
        selection: DefectSelection,
        system: System,
        central_atom: int,
        *,
        full: bool = False,
        reuse: bool = True,
    ) -> Iterator[DefectForces]:
        """Keep one fixed background for all force probes of this request.

        Use the original cell and periodic axes even on a crop. Keep all
        atoms when the Python ARTn crop would save less than ten percent.
        """
        if not all(isinstance(v, (bool, np.bool_)) for v in (full, reuse)):
            raise ValueError("defect_full and reuse_neighbor_list must be boolean")
        validate_dimer_eam_style(search_pair_style(self.engine.config), "defect volume")
        positions = np.asarray(system.positions, dtype=float)
        lattice = np.asarray(system.cell, dtype=float)
        pbc = np.broadcast_to(np.asarray(system.pbc, dtype=bool), (3,))
        types = np.asarray(system.types)
        species = tuple(sorted({str(t) for t in types}))
        ids = selection.atom_map
        if full or len(ids) > 0.9 * len(positions):
            ids = np.arange(len(positions))
        try:
            engine, cutoff = self._local_instance(species)
            if not selection.cutoff >= cutoff:
                raise ValueError("Defect volume needs the search engine's full cutoff")
            engine.initialize_system(
                types[ids],
                _wrap(positions[ids], lattice, pbc),
                Cell(lattice),
                pbc,
                species=list(species),
            )
            engine.initialize_potential()
            if reuse:
                configure_neighbor_reuse(engine)
            yield DefectForces(
                selection,
                positions,
                lattice,
                pbc,
                central_atom,
                ids,
                self._instance_masses(),
                dimer_force_query(engine, Cell(lattice), pbc, reuse),
            )
        except BaseException:
            self._drop_dedicated_engine()
            raise

    def py_artn_search(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        central_atom: int,
        seed: int,
        options: Optional[Mapping[str, Any]] = None,
    ) -> Optional[DimerResult]:
        """Search from a minimum with the dimer worker's geometry and index conventions.

        Pass :func:`pykmc.py_artn.py_artn_search` keywords in ``options``.
        FIRE uses the force evaluator's masses in amu. LAMMPS defaults to
        ``reuse_neighbor_list`` for supported pair styles. On multiple ranks the
        full-system path can also request ``eam_force_crop``. With
        ``force_backend="rust"`` the worker ignores reuse and rejects cropping
        and multi-rank requests.

        ``av_radii = (rmov, rbuff)`` in Å selects a fully periodic active
        volume in an axis-aligned orthogonal cell. The buffer has zero force
        but can move unless ``av_hold_buffer`` is set. ``av_frozen`` gives
        full-system indices that stay fixed even in the buffer. Rust requires
        periodic input on all axes. Energies are for the active volume.
        Atoms outside it retain their positions and have zero mode.

        ``defect_selection`` fixes the mobile rows and excursion surface.
        Its CPU EAM evaluator retains two cutoffs of fixed shell, or all
        atoms for ``defect_full``. Compare energies within one calculation.
        """
        search_options = dict(options or {})
        if "defect_selection" in search_options:
            if self.engine.comm is not None and self.engine.comm.Get_rank() != 0:
                return None
            selection = _defect_options(search_options, movable)
            with self._defect_forces(
                selection,
                System(np.asarray(types), positions, np.asarray(cell), np.asarray(pbc)),
                central_atom,
                full=search_options.pop("defect_full", False),
                reuse=search_options.pop("reuse_neighbor_list", True),
            ) as forces:
                return forces.search(seed, search_options)
        rust = self._use_rust(search_options)
        av_radii = search_options.pop("av_radii", None)
        av_frozen = search_options.pop("av_frozen", None)
        hold_buffer = bool(search_options.pop("av_hold_buffer", False))
        if av_radii is not None:
            return self._av_search(
                av_radii,
                positions,
                types,
                cell,
                movable,
                av_frozen,
                central_atom,
                seed,
                search_options,
                hold_buffer=hold_buffer,
                pbc=pbc,
                rust=rust,
            )
        if rust:
            mask = _movable_mask(movable, len(positions))
            with closing(self._rust_query(cell, pbc, types, mask)) as query:
                return run_py_artn(
                    SearchStart(
                        np.array(positions, dtype=float),
                        np.array(cell, dtype=float),
                        np.asarray(pbc, dtype=bool),
                        mask,
                        central_atom,
                    ),
                    seed,
                    query,
                    masses=query.masses,
                    **search_options,
                )
        comm = self.engine.comm
        if comm is not None and comm.Get_size() > 1:
            from .py_artn_ranks import distributed_search

            return distributed_search(
                cast("LammpsEngine", self.engine),
                SearchStart(positions, cell, pbc, movable, central_atom, types),
                seed,
                search_options,
            )

        def core(*args: Any, **kwargs: Any) -> DimerResult:
            # The instance exists and holds this system once the core is called.
            return run_py_artn(*args, masses=self._instance_masses(), **kwargs)

        return self._search(
            core,
            positions,
            types,
            cell,
            pbc,
            movable,
            central_atom,
            seed,
            search_options,
        )

    def py_artn_refine(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        central_atom: int,
        saddle_idx: list[int] | np.ndarray,
        saddle_positions: np.ndarray,
        seeds: list[int],
        delr_sad_thr: float,
        relax_radius: Optional[float] = None,
        options: Optional[Mapping[str, Any]] = None,
        outer_start: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> Optional[RefineResult]:
        """Refine a reference saddle and return its barrier in eV.

        Start from the minimum ``positions`` with ``saddle_idx`` placed at
        ``saddle_positions`` (one row per index, in Å). LAMMPS holds these
        atoms and frozen atoms during pre-relaxation. On the full system it
        also holds atoms beyond ``relax_radius`` (Å) when supplied. The force
        evaluator gives the energy at the original minimum.

        With ``av_radii``, the leader pre-relaxes on the active volume with
        the buffer held. The reference energy is the relaxed LAMMPS minimum
        even when Rust supplies the saddle energy. Positions outside the
        volume stay at the input minimum.

        With ``defect_selection``, guarded FIRE relaxes only unsupplied mobile
        rows. It uses the force tolerance and work limits in ``frz_min``.
        The relative energy tolerance depends on the crop and is ignored.
        ARTn must converge even if pre-relaxation reaches its work limit.

        Use the worker options of :meth:`py_artn_search` and one seed per
        attempt. The first saddle strictly within ``delr_sad_thr`` Å of the
        pre-relaxed start wins. The result includes pre-relaxation iterations.
        Full-system multi-rank requests cannot supply per-attempt options.
        Give free outer atoms an optional starting field with outer_start
        only on a single-rank full-system LAMMPS worker.
        """
        refine_options = dict(options or {})
        if "defect_selection" in refine_options:
            if self.engine.comm is not None and self.engine.comm.Get_rank() != 0:
                return None
            selection = _defect_options(
                refine_options, movable, outer_start, relax_radius
            )
            with self._defect_forces(
                selection,
                System(np.asarray(types), positions, np.asarray(cell), np.asarray(pbc)),
                central_atom,
                full=refine_options.pop("defect_full", False),
                reuse=refine_options.pop("reuse_neighbor_list", True),
            ) as forces:
                return forces.refine(
                    (saddle_idx, saddle_positions),
                    seeds,
                    delr_sad_thr,
                    self.engine.config.frz_min,
                    refine_options,
                )
        rust = self._use_rust(refine_options)
        av_radii = refine_options.pop("av_radii", None)
        av_frozen = refine_options.pop("av_frozen", None)
        hold_buffer = bool(refine_options.pop("av_hold_buffer", False))
        if outer_start is not None and (
            av_radii is not None
            or rust
            or (self.engine.comm is not None and self.engine.comm.Get_size() > 1)
        ):
            raise ValueError(
                "outer_start requires a serial full-system LAMMPS refinement"
            )
        if av_radii is not None:
            return self._av_refine(
                av_radii,
                positions,
                types,
                cell,
                movable,
                av_frozen,
                central_atom,
                saddle_idx,
                saddle_positions,
                seeds,
                delr_sad_thr,
                refine_options,
                hold_buffer=hold_buffer,
                pbc=pbc,
                rust=rust,
            )
        comm = self.engine.comm
        multi_rank = comm is not None and comm.Get_size() > 1
        if multi_rank and refine_options.get("attempt_options"):
            raise ValueError("attempt_options need a single-rank worker")
        positions = np.array(positions, dtype=float)
        saddle_idx = np.asarray(saddle_idx, dtype=int).ravel()
        start = positions.copy()
        start[saddle_idx] = np.asarray(saddle_positions, dtype=float)
        held = np.union1d(
            saddle_idx, np.flatnonzero(~_movable_mask(movable, len(positions)))
        )
        if relax_radius is not None:
            offsets = _minimum_image(
                positions - positions[central_atom],
                np.asarray(cell, dtype=float),
                np.asarray(pbc, dtype=bool),
            )
            far = np.flatnonzero(np.linalg.norm(offsets, axis=1) > relax_radius)
            held = np.union1d(held, far)

        _set_outer_start(start, held, outer_start)
        # The pre-relaxation, on every rank of the worker's own engine.
        worker = cast("LammpsEngine", self.engine)
        worker.set_positions(positions=start)
        before = int(worker.lmp.extract_global("ntimestep"))
        worker.minimize_freeze_core(held)
        iterations = int(worker.lmp.extract_global("ntimestep")) - before
        start = worker.get_positions()
        if rust:
            mask = _movable_mask(movable, len(positions))
            with closing(self._rust_query(cell, pbc, types, mask)) as query:
                result = run_refine(
                    SearchStart(
                        np.asarray(start, dtype=float),
                        np.array(cell, dtype=float),
                        np.asarray(pbc, dtype=bool),
                        mask,
                        central_atom,
                    ),
                    seeds,
                    query,
                    delr_sad_thr=delr_sad_thr,
                    minimum=positions,
                    masses=query.masses,
                    **refine_options,
                )
        elif multi_rank:
            from .py_artn_ranks import distributed_search

            start = comm.bcast(start, root=0)
            result = distributed_search(
                worker,
                SearchStart(start, cell, pbc, movable, central_atom, types),
                0,
                {
                    **refine_options,
                    "seeds": seeds,
                    "delr_sad_thr": delr_sad_thr,
                    "minimum": positions,
                },
                core=_refine_core,
            )
        else:

            def core(
                start: SearchStart, _seed: int, query: Any, **kwargs: Any
            ) -> RefineResult:
                return run_refine(
                    start,
                    seeds,
                    query,
                    delr_sad_thr=delr_sad_thr,
                    minimum=positions,
                    masses=self._instance_masses(),
                    **kwargs,
                )

            result = self._search(
                core,
                start,
                types,
                cell,
                pbc,
                movable,
                central_atom,
                0,
                refine_options,
            )
        return (
            None if result is None else result._replace(prerelax_iterations=iterations)
        )

    def _use_rust(self, options: dict[str, Any]) -> bool:
        """Validate the backend and set neighbor reuse only for LAMMPS."""
        if _force_backend(options) == "rust":
            _rust_worker_options(self.engine.comm, options)
            return True
        options.setdefault(
            "reuse_neighbor_list",
            supports_neighbor_reuse(search_pair_style(self.engine.config)),
        )
        return False

    def _rust_query(
        self,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        types: list[str] | np.ndarray,
        mask: np.ndarray,
        species: Optional[list[str]] = None,
    ) -> Any:
        """Build a Rust evaluator using full-system species even for a subset of atoms."""
        from .rust_eam import FixedBackgroundEAM

        return FixedBackgroundEAM.from_config(
            self.engine.config, cell, pbc, types, mask, species=species
        )

    def _av_search(
        self,
        av_radii: tuple[float, float],
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        movable: list[int] | np.ndarray,
        frozen: Optional[list[int] | np.ndarray],
        central_atom: int,
        seed: int,
        options: dict[str, Any],
        *,
        hold_buffer: bool = False,
        pbc: list[bool] | np.ndarray,
        rust: bool = False,
    ) -> Optional[DimerResult]:
        """Search the active volume on the leader and map its result to the full system."""
        comm = self.engine.comm
        if comm is not None and comm.Get_rank() != 0:
            return None
        from ..activevolume.active_volume import partn_search_AV

        positions = np.array(positions, dtype=float)
        cell = _av_cell(cell)
        mask = _movable_mask(movable, len(positions))
        rmov, rbuff = av_radii
        reuse = not rust and bool(options.pop("reuse_neighbor_list"))
        try:
            force_engine = self._av_engine(reuse)
            atom_map, _ = partn_search_AV(
                force_engine, central_atom, positions, cell, types, rmov, rbuff
            )
            core_mask, zero_force = _av_masks(
                positions, cell, atom_map, central_atom, rmov, mask, frozen, hold_buffer
            )
            with self._av_forces(
                force_engine,
                cell,
                pbc,
                types,
                atom_map,
                core_mask,
                zero_force,
                reuse,
                rust,
            ) as (query, masses):
                result = run_py_artn(
                    SearchStart(
                        positions[atom_map],
                        cell,
                        np.ones(3, dtype=bool),
                        core_mask,
                        int(np.flatnonzero(atom_map == central_atom)[0]),
                    ),
                    seed,
                    query,
                    masses=masses,
                    **options,
                )
        except BaseException:
            self._drop_dedicated_engine()
            raise

        def full(array: Optional[np.ndarray], base: np.ndarray) -> Optional[np.ndarray]:
            return None if array is None else map_to_full_system(array, atom_map, base)

        return result._replace(
            saddle_positions=full(result.saddle_positions, positions),
            min1_positions=full(result.min1_positions, positions),
            min2_positions=full(result.min2_positions, positions),
            mode=full(result.mode, np.zeros_like(positions)),
        )

    def _av_refine(
        self,
        av_radii: tuple[float, float],
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        movable: list[int] | np.ndarray,
        frozen: Optional[list[int] | np.ndarray],
        central_atom: int,
        saddle_idx: list[int] | np.ndarray,
        saddle_positions: np.ndarray,
        seeds: list[int],
        delr_sad_thr: float,
        options: dict[str, Any],
        *,
        hold_buffer: bool = False,
        pbc: list[bool] | np.ndarray,
        rust: bool = False,
    ) -> Optional[RefineResult]:
        """Refine on the leader using the relaxed active-volume minimum as reference."""
        comm = self.engine.comm
        if comm is not None and comm.Get_rank() != 0:
            return None
        from ..activevolume.active_volume import partn_refine_AV

        positions = np.array(positions, dtype=float)
        cell = _av_cell(cell)
        mask = _movable_mask(movable, len(positions))
        rmov, rbuff = av_radii
        reuse = not rust and bool(options.pop("reuse_neighbor_list"))
        try:
            force_engine = self._av_engine(reuse)
            e_init, atom_map, _ = partn_refine_AV(
                force_engine,
                SimpleNamespace(lammps=self.engine.config),
                central_atom,
                positions,
                cell,
                types,
                np.asarray(saddle_idx, dtype=int).ravel(),
                np.asarray(saddle_positions, dtype=float),
                rmov,
                rbuff,
                held_idx=np.flatnonzero(~mask),
            )
            # partn_refine_AV resets the step count after relaxing the
            # minimum, so the count is the pre-relaxation's iterations.
            iterations = int(force_engine.lmp.extract_global("ntimestep"))
            start = (
                np.ctypeslib.as_array(force_engine.lmp.gather_atoms("x", 1, 3))
                .reshape(-1, 3)
                .copy()
            )
            core_mask, zero_force = _av_masks(
                positions, cell, atom_map, central_atom, rmov, mask, frozen, hold_buffer
            )
            with self._av_forces(
                force_engine,
                cell,
                pbc,
                types,
                atom_map,
                core_mask,
                zero_force,
                reuse,
                rust,
            ) as (query, masses):
                result = run_refine(
                    SearchStart(
                        start,
                        cell,
                        np.ones(3, dtype=bool),
                        core_mask,
                        int(np.flatnonzero(atom_map == central_atom)[0]),
                    ),
                    seeds,
                    query,
                    delr_sad_thr=delr_sad_thr,
                    e_start=float(e_init),
                    masses=masses,
                    **options,
                )
        except BaseException:
            self._drop_dedicated_engine()
            raise
        saddle = result.saddle_positions
        return result._replace(
            saddle_positions=(
                None
                if saddle is None
                else map_to_full_system(saddle, atom_map, positions)
            ),
            prerelax_iterations=iterations,
        )

    def _av_engine(self, reuse: bool) -> LammpsEngine:
        """Return the serial instance whose system the active volume will replace."""
        from .lammps import LammpsEngine

        if reuse:
            validate_dimer_neighbor_reuse(search_pair_style(self.engine.config))
        force_engine = self._force_engine
        if force_engine is None:
            force_engine = LammpsEngine(
                config=self.engine.config,
                comm=MPI.COMM_SELF,
                engine_id=f"dimer.{self.engine.engine_id}",
                search_instance=True,
            )
            self._force_engine = force_engine
            force_engine.start()
        # The active volume replaces whatever system the instance held.
        self._force_engine_system = None
        return force_engine

    @contextmanager
    def _av_forces(
        self,
        force_engine: LammpsEngine,
        cell: np.ndarray,
        pbc: list[bool] | np.ndarray,
        types: list[str] | np.ndarray,
        atom_map: np.ndarray,
        core_mask: np.ndarray,
        zero_force: np.ndarray,
        reuse: bool,
        rust: bool,
    ) -> Iterator[tuple[EnergyAndForces, np.ndarray]]:
        """Yield the active-volume force callback and FIRE masses in amu."""
        if not rust:
            yield (
                _av_lammps_query(force_engine, zero_force, reuse),
                self._instance_masses(),
            )
            return
        # Moving buffer atoms belong in the evaluator's mobile set even
        # though their forces are zeroed after evaluation.
        evaluator = self._rust_query(
            cell,
            pbc,
            np.asarray(types)[atom_map],
            core_mask,
            species=sorted(set(types)),
        )
        with closing(evaluator):

            def query(x: np.ndarray) -> tuple[float, np.ndarray]:
                energy, forces = evaluator(x)
                forces[zero_force] = 0.0
                return energy, forces

            yield query, evaluator.masses

    def _instance_masses(self) -> np.ndarray:
        """Return each atom's mass on the serial instance, amu, in pyKMC order."""
        lmp = self._force_engine.lmp
        types = np.array(lmp.gather_atoms("type", 0, 1), dtype=int)
        per_type = lmp.numpy.extract_atom("mass")
        return np.asarray(per_type, dtype=float)[types]


def _defect_options(
    options: dict[str, Any],
    movable: list[int] | np.ndarray,
    outer_start: Optional[tuple[np.ndarray, np.ndarray]] = None,
    relax_radius: Optional[float] = None,
) -> DefectSelection:
    """Validate the selection accompanying a direct worker call."""
    if outer_start is not None or relax_radius is not None:
        raise ValueError("Defect refinement requires its own relaxation region")
    selection = options.pop("defect_selection")
    if not np.array_equal(selection.movable, movable):
        raise ValueError("Movable IDs differ from the defect selection")
    if _force_backend(options) != "lammps" or "av_radii" in options:
        raise ValueError("Defect volumes require the dedicated LAMMPS force path")
    return selection


def _force_backend(options: dict[str, Any]) -> str:
    """Extract and validate the requested force backend."""
    backend = options.pop("force_backend", "lammps")
    if backend not in ("lammps", "rust"):
        raise ValueError(f"Unknown Python ARTn force backend {backend!r}")
    return backend


def _rust_worker_options(comm: Optional[MPI.Comm], options: dict[str, Any]) -> None:
    """Reject multi-rank workers and cropping, then discard LAMMPS reuse settings."""
    if comm is not None and comm.Get_size() > 1:
        raise ValueError("The Rust force backend runs on a single-rank worker")
    for name in ("reuse_neighbor_list", "eam_force_crop"):
        value = options.pop(name, False)
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean")
        if name == "eam_force_crop" and value:
            raise ValueError(
                "eam_force_crop = True crops the LAMMPS search instance; the Rust "
                "force backend evaluates the full cell and cannot honour it: set it "
                "to False"
            )


def _av_cell(cell: Cell | np.ndarray) -> np.ndarray:
    """Require an axis-aligned orthogonal cell for the periodic active volume."""
    cell = np.array(cell, dtype=float)
    if not np.allclose(cell, np.diag(np.diag(cell)), rtol=0.0, atol=1e-12):
        raise ValueError(
            "the active volume needs an orthogonal cell with its edges along x, y and z"
        )
    return cell


def _av_masks(
    positions: np.ndarray,
    cell: np.ndarray,
    atom_map: np.ndarray,
    central_atom: int,
    rmov: float,
    mask: np.ndarray,
    frozen: Optional[list[int] | np.ndarray],
    hold_buffer: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return masks for movable and zero-force rows in active-volume order."""
    _, distance = minimum_image(positions[atom_map] - positions[central_atom], cell)
    buffer = np.abs(distance) > rmov
    in_movable = mask[atom_map] & ~buffer
    held = np.isin(atom_map, [] if frozen is None else frozen)
    # A zero force does not prevent an eigenvector push from moving the buffer.
    core = in_movable if hold_buffer else in_movable | (buffer & ~held)
    return core, ~in_movable


def _av_lammps_query(
    force_engine: LammpsEngine, zero_force: np.ndarray, reuse: bool
) -> EnergyAndForces:
    """Return a force callback that zeros held and buffer forces after each run."""
    if reuse:
        configure_neighbor_reuse(force_engine)
    previous: Optional[np.ndarray] = None

    def query(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal previous
        step = None if previous is None else x - previous
        if step is not None and np.max(np.abs(step)) <= _NEIGHBOR_SKIN / 2:
            # As the dimer's evaluator: nve/noforce moves each atom by
            # its step and Verlet checks the list before the forces.
            force_engine.lmp.scatter_atoms(
                "v",
                1,
                3,
                np.ascontiguousarray(step).ctypes.data_as(
                    ctypes.POINTER(ctypes.c_double)
                ),
            )
            force_engine.command("run 1 pre no post no")
        else:
            force_engine.set_positions(x)
            force_engine.command("run 0 post no")
        if reuse:
            previous = x.copy()
        energy = force_engine.lmp.get_thermo("pe")
        forces = np.ctypeslib.as_array(
            force_engine.lmp.gather_atoms("f", 1, 3)
        ).reshape(-1, 3)
        forces = forces.copy()
        forces[zero_force] = 0.0
        return energy, forces

    return query


def _refine_core(
    start: SearchStart,
    _seed: int,
    energy_and_forces: Any,
    /,
    *,
    seeds: list[int],
    **options: Any,
) -> RefineResult:
    """Adapt refinement to the distributed search callback signature."""
    return run_refine(start, seeds, energy_and_forces, **options)
