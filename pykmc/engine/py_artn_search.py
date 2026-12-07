"""One Python ARTn saddle search or refinement as a worker operation.

:class:`PyArtnSearchExtension` adds the ``py_artn_search`` and ``py_artn_refine``
operations to the dimer's worker extension. A single-rank worker uses the
dimer's serial force path. On a multi-rank worker, each rank evaluates the
forces on its own rows. The search uses :func:`pykmc.py_artn.py_artn_search`, the
refinement :func:`pykmc.py_artn.py_artn_refine`. With the worker option
``av_radii`` the search runs instead on pARTn's active volume, built as
``partn_search`` builds it, so the forces are pARTn's; it runs on the
worker's leader rank. Refinement uses the same instance and force path when
``av_radii`` is given and starts from the active-volume pre-relaxation. With the
worker option ``force_backend = "rust"`` both take their forces from the Rust EAM
evaluator (:mod:`pykmc.engine.rust_eam`) on a single-rank worker, on the full
system or, with ``av_radii``, on the same active volume.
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
    validate_dimer_neighbor_reuse,
)
from ..dimer import DimerResult, _minimum_image
from ..search_rules import map_to_full_system
from ..utils.geometry import minimum_image
from .base import EngineExtension
from .dimer_forces import _NEIGHBOR_SKIN, configure_neighbor_reuse
from .dimer_search import DimerSearchExtension, _movable_mask

if TYPE_CHECKING:
    from .lammps import LammpsEngine

__all__ = ["PyArtnSearchExtension", "with_refiner"]


def with_refiner(
    extensions: list[type[EngineExtension]], refine_style: str
) -> list[type[EngineExtension]]:
    """Return the engine extensions a run needs, the refiner's included.

    With ``refine_style = py_artn`` the Python ARTn extension is loaded whatever the
    search style; it extends the dimer's, so it takes the dimer's place.
    """
    extensions = list(extensions)
    if refine_style != "py_artn" or any(
        issubclass(ext, PyArtnSearchExtension) for ext in extensions
    ):
        return extensions
    kept = [ext for ext in extensions if not issubclass(PyArtnSearchExtension, ext)]
    return [*kept, PyArtnSearchExtension]


class PyArtnSearchExtension(DimerSearchExtension):
    """Run one Python ARTn search on all ranks of the worker."""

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
        """Run one Python ARTn search from ``positions`` and return what it found.

        Arguments, errors and the result are as for
        :meth:`~pykmc.engine.dimer_search.DimerSearchExtension.dimer_search`,
        with the Python ARTn core in place of the dimer's. ``options`` are keyword
        options of :func:`pykmc.py_artn.py_artn_search` (the `[pARTn]` parameters it
        takes) plus the worker option ``reuse_neighbor_list``, ``eam_force_crop``
        on a worker of several ranks, and ``av_radii`` (default None). On any
        worker, ``reuse_neighbor_list`` is on by default for ``eam/alloy``,
        ``eam/fs``, ``mtp``, ``mtp/small`` and ``sw``, as for the dimer, and
        ``eam_force_crop`` is off by default. ``av_radii = (rmov, rbuff)`` runs the search on pARTn's
        active volume
        (:meth:`_av_search`) instead of the full system, on the leader rank
        whatever the worker's size; with it, ``av_frozen`` (full-system
        indices, default none) names the `[frozen_atoms]`, which the core
        does not move even in the buffer, and ``av_hold_buffer`` (default
        False) keeps the whole buffer out of the core's movable atoms. FIRE gets the masses the force instance
        uses: pyKMC sets them from ASE's table, and an EAM file read by
        ``pair_coeff`` replaces them with its own. The worker option
        ``force_backend = "rust"`` (default ``"lammps"``) runs the search on the
        Rust EAM evaluator instead (:meth:`_rust_search`), on the active volume
        with ``av_radii``; it ignores ``reuse_neighbor_list``, and refuses
        ``eam_force_crop = True`` and a multi-rank worker
        (:func:`_rust_worker_options`).

        Returns
        -------
        Optional[DimerResult]
            The Python ARTn core's result on the leader rank, None on the other ranks.

        """
        search_options = dict(options or {})
        if _force_backend(search_options) == "rust":
            return self._rust_search(
                positions,
                types,
                cell,
                pbc,
                movable,
                central_atom,
                seed,
                search_options,
            )
        search_options.setdefault(
            "reuse_neighbor_list",
            supports_neighbor_reuse(search_pair_style(self.engine.config)),
        )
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
            )
        comm = self.engine.comm
        if comm is not None and comm.Get_size() > 1:
            from .py_artn_ranks import distributed_search

            return distributed_search(
                cast("LammpsEngine", self.engine),
                positions,
                types,
                cell,
                pbc,
                movable,
                central_atom,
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
    ) -> Optional[RefineResult]:
        """Refine one saddle from the minimum ``positions`` and return what it found.

        On the full system, every rank of the worker pre-relaxes on the worker's own engine,
        as pyKMC's ``partn_refine`` does on the full path: the rcut atoms
        ``saddle_idx`` are moved to ``saddle_positions`` and held while LAMMPS
        minimizes the others (``[lammps] min_style`` and ``frz_min``,
        :meth:`~pykmc.engine.lammps.LammpsEngine.minimize_freeze_core`), and
        so are the atoms outside ``movable`` (`[frozen_atoms]`). With
        ``relax_radius`` (``rmov`` with the active volume on), the atoms
        farther than it from the central atom are held too. Then
        :func:`pykmc.py_artn.py_artn_refine` runs from the pre-relaxed positions on
        the search's force path, one attempt per seed, and takes the start
        energy at ``positions``, the potential energy (``thermo_pe``) on the
        same instance as the saddle's, so the result's ``barrier`` is the
        barrier itself. With ``av_radii`` the worker leader pre-relaxes and refines
        on the private active-volume instance as described in :meth:`_av_refine`.
        With the worker option ``force_backend = "rust"`` the pre-relaxation is
        the same, and the refinement and the start energy at ``positions`` use the
        Rust EAM evaluator (one for every attempt) in place of the search's force
        path; it refuses a multi-rank worker. With ``av_radii`` too, the
        refinement uses the Rust evaluator on the active volume and the start
        energy is still ``E_init`` from LAMMPS (:meth:`_av_refine`).

        Parameters
        ----------
        positions : np.ndarray
            The minimum, full system, (N, 3), Å, pyKMC atom order.
        types, cell, pbc, movable, central_atom
            As for :meth:`py_artn_search`; ``movable`` is the core's movable set.
        saddle_idx : list[int] | np.ndarray
            The rcut atoms, which start at the reference saddle.
        saddle_positions : np.ndarray
            Their reference saddle positions, (len(saddle_idx), 3), Å.
        seeds : list[int]
            One seed per attempt (``r_max_attempts`` of them).
        delr_sad_thr : float
            Acceptance distance, Å (``r_delr_sad_thr``).
        relax_radius : Optional[float]
            Radius of the pre-relaxation around the central atom, Å; None
            relaxes every atom but the rcut atoms. Unused with ``av_radii``.
        options : Optional[Mapping[str, Any]]
            Keyword options of :func:`pykmc.py_artn.py_artn_refine` and the worker
            options of :meth:`py_artn_search`. ``av_radii = (rmov, rbuff)`` selects
            pARTn's active volume, ``av_frozen`` holds the `[frozen_atoms]`
            in its buffer and ``av_hold_buffer`` the whole buffer.

        Returns
        -------
        Optional[RefineResult]
            The refiner's result on the leader rank, with the pre-relaxation's
            iterations; None on the other ranks.

        Raises
        ------
        ValueError
            If ``attempt_options`` are given for full-system refinement on a
            multi-rank worker, or an argument is malformed.

        """
        refine_options = dict(options or {})
        rust = _force_backend(refine_options) == "rust"
        if rust:
            _rust_worker_options(self.engine.comm, refine_options)
        else:
            refine_options.setdefault(
                "reuse_neighbor_list",
                supports_neighbor_reuse(search_pair_style(self.engine.config)),
            )
        av_radii = refine_options.pop("av_radii", None)
        av_frozen = refine_options.pop("av_frozen", None)
        hold_buffer = bool(refine_options.pop("av_hold_buffer", False))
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
                    np.asarray(start, dtype=float),
                    np.array(cell, dtype=float),
                    np.asarray(pbc, dtype=bool),
                    mask,
                    central_atom,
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
                start,
                types,
                cell,
                pbc,
                movable,
                central_atom,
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
                x: np.ndarray,
                cell: np.ndarray,
                pbc: np.ndarray,
                mask: np.ndarray,
                central: int,
                _seed: int,
                query: Any,
                **kwargs: Any,
            ) -> RefineResult:
                return run_refine(
                    x,
                    cell,
                    pbc,
                    mask,
                    central,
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

    def _rust_search(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        central_atom: int,
        seed: int,
        options: dict[str, Any],
    ) -> Optional[DimerResult]:
        """Run one Python ARTn search on the Rust EAM evaluator (``force_backend``).

        The full cell, the atoms outside ``movable`` held as a fixed background.
        FIRE gets each atom's mass from the potential file, as LAMMPS
        ``pair_style eam/alloy`` or ``eam/fs`` sets each type's.
        With ``av_radii`` the search runs on the active volume instead, as
        :meth:`_av_search` runs it.
        """
        _rust_worker_options(self.engine.comm, options)
        av_radii = options.pop("av_radii", None)
        av_frozen = options.pop("av_frozen", None)
        hold_buffer = bool(options.pop("av_hold_buffer", False))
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
                options,
                hold_buffer=hold_buffer,
                pbc=pbc,
                rust=True,
            )
        mask = _movable_mask(movable, len(positions))
        with closing(self._rust_query(cell, pbc, types, mask)) as query:
            return run_py_artn(
                np.array(positions, dtype=float),
                np.array(cell, dtype=float),
                np.asarray(pbc, dtype=bool),
                mask,
                central_atom,
                seed,
                query,
                masses=query.masses,
                **options,
            )

    def _rust_query(
        self,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        types: list[str] | np.ndarray,
        mask: np.ndarray,
        species: Optional[list[str]] = None,
    ) -> Any:
        """Return a Rust EAM evaluator of the worker's search potential.

        ``species``: every species of the simulation, when ``types`` is a
        region that may miss one (:class:`~pykmc.engine.rust_eam.FixedBackgroundEAM`).
        """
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
        """Run one Python ARTn search on pARTn's active volume, on the leader rank.

        The serial instance is cleared and the active volume built on it as
        ``partn_search`` builds it
        (:func:`~pykmc.activevolume.active_volume.partn_search_AV`): the atoms
        within ``rmov + rbuff`` of the central atom, in a box with every axis periodic
        whose edges are the cell's diagonal, the buffer (beyond ``rmov``) under
        a zero ``setforce``. Each force call places its atoms and runs
        LAMMPS ``run 0``. With the option ``reuse_neighbor_list`` the active volume gets
        the dimer's 0.5 Å skin and a step that moves no atom further than half
        of it is made by ``fix nve/noforce`` and ``run 1 pre no``, so LAMMPS
        rebuilds its neighbor list only when its own check asks.

        As under pARTn, the core sees zero force on the buffer but moves it:
        the buffer is movable to the core, unless ``hold_buffer``. Atoms within
        ``rmov`` that are not in ``movable`` (``[frozen_atoms]``) also see zero
        force and never move, nor do the buffer atoms in ``frozen``.
        The result is mapped back to the full system: atoms beyond ``rmov + rbuff``
        keep their positions and get zero mode; energies are the active volume's.

        With ``rust`` the LAMMPS instance still builds the active volume, and
        the forces come from the Rust EAM evaluator on the same atoms and box
        (:meth:`_av_forces`); ``options`` then hold no ``reuse_neighbor_list``.

        Raises
        ------
        ValueError
            If ``movable`` is malformed, or the cell is not orthogonal with
            its edges along the axes (its box uses only its diagonal).

        """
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
                    positions[atom_map],
                    cell,
                    np.ones(3, dtype=bool),
                    core_mask,
                    int(np.flatnonzero(atom_map == central_atom)[0]),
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
        """Refine one saddle on pARTn's active volume, on the leader rank.

        The active volume and the start are built on the serial instance by
        pyKMC's own :func:`~pykmc.activevolume.active_volume.partn_refine_AV`,
        as ``partn_refine`` builds them: the active volume as for
        :meth:`_av_search`; ``E_init``, its potential energy at the minimum
        ``positions`` relaxed with the buffer and the atoms outside ``movable``
        held (``[lammps] min_style`` and ``minimize``); then the unrelaxed
        ``positions`` with the rcut atoms at
        ``saddle_positions``, held with the buffer and the atoms outside
        ``movable`` (`[frozen_atoms]`) while ``[lammps] min_style`` and
        ``frz_min`` relax the others. The refiner starts from
        the positions LAMMPS then holds, on the forces :meth:`_av_search` uses,
        and the barrier
        is ``E_sad - E_init``. The saddle is mapped back to the full system:
        atoms beyond ``rmov + rbuff`` keep their positions in ``positions``.
        With ``rust`` the refiner's forces and ``E_sad`` come from the Rust EAM
        evaluator as in :meth:`_av_search`; the active volume, the
        pre-relaxation and ``E_init`` stay on LAMMPS.

        Raises
        ------
        ValueError
            As :meth:`_av_search`.

        """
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
                    start,
                    cell,
                    np.ones(3, dtype=bool),
                    core_mask,
                    int(np.flatnonzero(atom_map == central_atom)[0]),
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
        """Return the started serial instance; an active volume replaces its system."""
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
        """Yield the active volume's force query and the masses FIRE gets.

        Without ``rust``, the query runs LAMMPS on the active volume the
        instance holds (:func:`_av_lammps_query`) and the masses are the
        instance's. With ``rust``, a Rust EAM evaluator of the same atoms in
        the same box, with the caller's ``pbc`` (it refuses any but full
        periodicity, which the active volume's box has), its mobile set
        ``core_mask``: every atom
        the core can move, the buffer included unless ``av_hold_buffer``
        holds it. The atoms the core never moves (``[frozen_atoms]``, and the
        held buffer) are its fixed background, so its frozen terms hold
        whenever the core calls it; were a background atom moved,
        the evaluator would rebuild from the positions it is given. Buffer
        forces are computed, since buffer atoms move, then zeroed as LAMMPS's
        ``setforce`` zeroes them. FIRE gets each atom's mass from the
        potential file. The atom types follow the full system's species, which
        the active volume may not all hold.
        """
        if not rust:
            yield (
                _av_lammps_query(force_engine, zero_force, reuse),
                self._instance_masses(),
            )
            return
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


def _force_backend(options: dict[str, Any]) -> str:
    """Pop the worker option ``force_backend`` from ``options``: lammps or rust."""
    backend = options.pop("force_backend", "lammps")
    if backend not in ("lammps", "rust"):
        raise ValueError(f"Unknown Python ARTn force backend {backend!r}")
    return backend


def _rust_worker_options(comm: Optional[MPI.Comm], options: dict[str, Any]) -> None:
    """Check a Rust-backend request and remove the LAMMPS instance's own options.

    Refuses a multi-rank worker; the start-up check refuses it too
    (:func:`pykmc.engine.rust_eam.check_force_backend`), so this guards a
    direct call. ``reuse_neighbor_list`` and
    ``eam_force_crop`` belong to the LAMMPS search instance and are removed:
    either value of ``reuse_neighbor_list`` gives the same numbers, since the
    evaluator keeps its own neighbour list, while ``eam_force_crop = True``
    cannot be honoured and is refused.
    """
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
    """Return ``cell`` as an array; the active-volume box uses only its diagonal.

    Raises
    ------
    ValueError
        If the cell is not orthogonal with its edges along the axes.

    """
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
    """Return the core's movable mask on the active volume and its zero-force mask.

    The buffer is found by the active volume's rule: beyond ``rmov`` of the
    central atom, minimum image. It sees zero force, as do atoms outside
    ``mask``. As under pARTn's fix, the core still moves the buffer, but not
    its atoms in ``frozen`` (full-system indices); its random first Lanczos
    vector and so its eigenvector pushes carry buffer components that no
    force undoes. With ``hold_buffer`` the buffer is not movable to the core,
    as pARTn's own buffer is with ``if_pos = 0`` on it.
    """
    _, distance = minimum_image(positions[atom_map] - positions[central_atom], cell)
    buffer = np.abs(distance) > rmov
    in_movable = mask[atom_map] & ~buffer
    held = np.isin(atom_map, [] if frozen is None else frozen)
    core = in_movable if hold_buffer else in_movable | (buffer & ~held)
    return core, ~in_movable


def _av_lammps_query(
    force_engine: LammpsEngine, zero_force: np.ndarray, reuse: bool
) -> EnergyAndForces:
    """Return the force query on the active volume the LAMMPS instance holds.

    Forces on ``zero_force`` are zeroed. When reuse is enabled, LAMMPS updates
    its neighbor list on short steps.
    """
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
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    movable: np.ndarray,
    central_atom: int,
    _seed: int,
    energy_and_forces: Any,
    *,
    seeds: list[int],
    **options: Any,
) -> RefineResult:
    """Call :func:`pykmc.py_artn.py_artn_refine` as the rank driver calls a search."""
    return run_refine(
        positions, cell, pbc, movable, central_atom, seeds, energy_and_forces, **options
    )
