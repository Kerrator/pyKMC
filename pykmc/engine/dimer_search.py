"""Run dimer searches on the worker leader's private serial instance.

Only the leader searches. Other ranks return None.
"""

from __future__ import annotations

import hashlib
import logging
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

import numpy as np
from ase.cell import Cell
from mpi4py import MPI

from ..config import (
    search_pair_style,
    validate_dimer_eam_style,
    validate_dimer_neighbor_reuse,
)
from ..dimer import DimerResult, SearchStart, _minimum_image, _wrap
from ..dimer import dimer_search as run_dimer
from .base import Engine, EngineExtension
from .dimer_forces import (
    LeftActiveVolume,
    configure_neighbor_reuse,
    dimer_force_query,
    local_system_atoms,
    local_system_query,
    read_force_cutoff,
    rust_evaluator,
    rust_force_mismatch,
)

if TYPE_CHECKING:
    from ..region.defect_volume import DefectSelection
    from .lammps import LammpsEngine

__all__ = ["DimerSearchExtension"]

# LAMMPS ids of the group and fix holding the frozen atoms during a search.
_FROZEN_GROUP = "g_dimer_frozen"
_FROZEN_FIX = "f_dimer_frozen"
# Reason of a local-system search ended by a movable atom past the margin.
LEFT_ACTIVE_VOLUME = "left_active_volume"
_LOG = logging.getLogger(__name__)


def _movable_mask(movable: list[int] | np.ndarray, n_atoms: int) -> np.ndarray:
    """Convert in-range integer indices to an (N,) boolean mask."""
    movable = np.asarray(movable).ravel()
    if movable.size == 0:
        movable = movable.astype(int)
    if not np.issubdtype(movable.dtype, np.integer):
        raise ValueError("movable must hold integer atom indices, not a mask")
    if movable.size and (movable.min() < 0 or movable.max() >= n_atoms):
        raise ValueError("movable holds an index outside the system")
    mask = np.zeros(n_atoms, dtype=bool)
    mask[movable] = True
    return mask


def _pop_force_backend(options: dict[str, Any]) -> str:
    """Pop and validate the worker's LAMMPS or Rust force backend."""
    backend = options.pop("force_backend", "lammps")
    if backend not in ("lammps", "rust"):
        raise ValueError(f"Unknown dimer force backend {backend!r}")
    return backend


def _state_digest(
    positions: np.ndarray, types: np.ndarray, cell: np.ndarray, atoms: int
) -> bytes:
    """Return a digest of a state: positions, species, cell and checked atom count."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(positions, dtype=float).tobytes())
    digest.update("\0".join(str(t) for t in types).encode())
    digest.update(np.ascontiguousarray(cell, dtype=float).tobytes())
    digest.update(int(atoms).to_bytes(8, "little"))
    return digest.digest()


def _local_system_options(options: dict[str, Any]) -> Optional[float]:
    """Pop local options and return the enabled margin in Å or None."""
    local = options.pop("local_system", False)
    margin = options.pop("local_system_margin", 0.5)
    if not isinstance(local, (bool, np.bool_)):
        raise ValueError("local_system must be a boolean")
    if "defect_volume_margin" in options or "defect_selection" in options:
        if not local:
            raise ValueError("A defect volume needs local_system")
        margin = options.get("defect_volume_margin", margin)
        if not 0 <= margin < np.inf:
            raise ValueError("defect_volume_margin must be nonnegative and finite")
        return float(margin)
    if not local:
        return None
    if not (np.isfinite(margin) and margin > 0):
        raise ValueError("local_system_margin must be positive and finite")
    return float(margin)


@dataclass
class _LocalJob:
    """A local system in full-cell ID order with a radial or whole-defect guard."""

    engine: LammpsEngine
    reuse: bool
    ids: np.ndarray
    positions: np.ndarray
    mask: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    centre: np.ndarray
    reach: Optional[float]
    full_start: np.ndarray
    rust: Any = None
    selection: Optional[DefectSelection] = None

    def expand(self, result: DimerResult) -> DimerResult:
        """Write the result's positions and mode into full-cell arrays."""
        if len(self.ids) == len(self.full_start):
            return result

        def full(local: Optional[np.ndarray], base: np.ndarray) -> Optional[np.ndarray]:
            if local is None:
                return None
            array = base.copy()
            array[self.ids] = local
            return array

        wrapped = _wrap(self.full_start, self.cell, self.pbc)
        zeros = np.zeros_like(self.full_start)
        return result._replace(
            saddle_positions=full(result.saddle_positions, wrapped),
            min1_positions=full(result.min1_positions, wrapped),
            min2_positions=full(result.min2_positions, wrapped),
            mode=full(result.mode, zeros),
        )


class DimerSearchExtension(EngineExtension):
    """Run searches without disturbing the worker's main engine.

    The serial instance is reset for a new system or neighbor-list mode.
    Rust uses the same atoms and falls back to LAMMPS if unavailable or
    if the initial energy and movable forces fail the worker's state check.
    """

    def __init__(self, engine: Engine) -> None:
        super().__init__(engine)
        self._force_engine: Optional[LammpsEngine] = None
        self._force_engine_system: Optional[tuple] = None
        # (species, force cutoff in Å) for the local system, read once.
        self._force_cutoff: Optional[tuple[tuple[str, ...], float]] = None
        # (digest of the state, mismatch reason or None) of the last Rust check.
        self._dimer_rust_check: Optional[tuple[bytes, Optional[str]]] = None
        #: One record per Rust force check and fallback, in order.
        self.force_backend_log: list[dict[str, Any]] = []

    def dimer_search(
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
        """Return a full-cell dimer result on the leader and None on other ranks.

        Provide (N, 3) positions and (3, 3) cell rows in Å, one element per
        atom in pyKMC order, periodicity per axis and integer movable indices.
        The seed sets the initial direction around ``central_atom`` for a local
        start. Results wrap only periodic axes. Engine errors propagate.

        The worker defaults to removing translation. It consumes the
        ``reuse_neighbor_list``, ``force_backend``, ``local_system`` and
        ``local_system_margin`` options before calling :func:`pykmc.dimer.dimer_search`.
        Local energies are relative to the start. Moving past the margin in Å
        fails with ``left_active_volume`` and no saddle.
        A ``defect_selection`` supplies the retained atoms and excursion surface.
        The per-site fallback uses ``defect_volume_margin`` in enabled modes.
        """
        geometry = (positions, types, cell, pbc, movable)
        search_options = {"remove_translation": True, **(options or {})}
        margin = _local_system_options(search_options)
        if margin is not None:
            return self._local_searches(
                *geometry, [(central_atom, seed)], search_options, margin, volume=False
            )
        return self._search(run_dimer, *geometry, central_atom, seed, search_options)

    def dimer_search_volume(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        starts: list[tuple[int, int]],
        options: Mapping[str, Any],
    ) -> Optional[list[DimerResult]]:
        """Search (central atom, seed) pairs in order on the leader.

        Successful searches contribute saddle displacements before event
        filtering. A shared selection or the first centre sets the local system.
        Other ranks return None.
        """
        if self.engine.comm is not None and self.engine.comm.Get_rank() != 0:
            return None
        geometry = (positions, types, cell, pbc, movable)
        options = dict(options)
        margin = _local_system_options(options)
        if margin is not None:
            return self._local_searches(
                *geometry,
                starts,
                {"remove_translation": True, **options},
                margin,
                volume=True,
            )
        return self._volume_searches(
            lambda centre, seed, known: self.dimer_search(
                *geometry, centre, seed, {**options, "known_saddles": known}
            ),
            positions,
            cell,
            pbc,
            movable,
            starts,
        )

    @staticmethod
    def _volume_searches(
        search: Callable[[int, int, tuple[np.ndarray, ...]], Optional[DimerResult]],
        positions: np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        starts: list[tuple[int, int]],
    ) -> list[DimerResult]:
        """Search in request order, keeping distinct successful saddle displacements."""
        active = _movable_mask(movable, len(positions))
        history: list[np.ndarray] = []
        barriers: list[float] = []
        results = []
        for centre, seed in starts:
            result = search(centre, seed, tuple(history))
            assert result is not None
            results.append(result)
            if result.success:
                assert result.saddle_positions is not None
                assert result.e_start is not None and result.e_saddle is not None
                disp = _minimum_image(
                    result.saddle_positions[active] - positions[active],
                    np.asarray(cell),
                    np.asarray(pbc),
                )
                barrier = result.e_saddle - result.e_start
                # SEAKMC within-AV defaults EnTol4AVSP (eV), Tol4AVSP (Å).
                if not any(
                    abs(barrier - e) < 0.1 and np.max(np.abs(disp - d)) < 0.1
                    for e, d in zip(barriers, history, strict=True)
                ):
                    barriers.append(barrier)
                    history.append(disp)
        return results

    def _force_settings(self, options: dict[str, Any]) -> tuple[bool, str]:
        """Consume worker options before passing the remaining keywords to the core."""
        reuse = options.pop("reuse_neighbor_list", False)
        if not isinstance(reuse, (bool, np.bool_)):
            raise ValueError("reuse_neighbor_list must be a boolean")
        if reuse:
            validate_dimer_neighbor_reuse(search_pair_style(self.engine.config))
        return reuse, _pop_force_backend(options)

    def _local_searches(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        starts: list[tuple[int, int]],
        options: dict[str, Any],
        margin: float,
        volume: bool,
    ) -> Optional[DimerResult | list[DimerResult]]:
        """Run a single search or a volume on one local system on the leader."""
        comm = self.engine.comm
        if comm is not None and comm.Get_rank() != 0:
            return None
        positions = np.array(positions, dtype=float)
        validate_dimer_eam_style(search_pair_style(self.engine.config), "local_system")
        job = None
        try:
            job = self._local_job(
                positions, types, cell, pbc, movable, starts, margin, options
            )

            def search(
                centre: int, seed: int, known: tuple[np.ndarray, ...] = ()
            ) -> DimerResult:
                return self._local_search(
                    job, centre, seed, {**options, "known_saddles": known}
                )

            if not volume:
                return search(*starts[0])
            return self._volume_searches(
                search, positions, job.cell, job.pbc, movable, starts
            )
        except BaseException:
            self._drop_dedicated_engine()
            raise
        finally:
            if job is not None and job.rust is not None:
                job.rust.close()

    def _serial_instance(self, system: Optional[tuple] = None) -> LammpsEngine:
        """Reuse a matching full cell, or start a fresh system for a new crop."""
        from .lammps import LammpsEngine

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
        elif system is not None and system == self._force_engine_system:
            return force_engine
        else:
            force_engine.command("clear")
        self._force_engine_system = None
        force_engine.initialize_parameters()
        return force_engine

    def _local_instance(self, species: tuple[str, ...]) -> tuple[LammpsEngine, float]:
        """Prepare a private serial engine for a new local cell and read its cutoff."""
        force_engine = self._serial_instance()
        if self._force_cutoff is None or self._force_cutoff[0] != species:
            self._force_cutoff = (species, read_force_cutoff(force_engine, species))
        return force_engine, self._force_cutoff[1]

    def _local_job(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        starts: list[tuple[int, int]],
        margin: float,
        options: dict[str, Any],
    ) -> _LocalJob:
        """Keep the selected shell, falling back to a cut around the first centre."""
        reuse, backend = self._force_settings(options)
        selection = options.pop("defect_selection", None)
        defect = options.pop("defect_volume_margin", None) is not None
        if (defect or selection is not None) and backend != "lammps":
            raise ValueError("Defect volumes require LAMMPS forces")
        mask = _movable_mask(movable, len(positions))
        types = np.asarray(types)
        cell = Cell(np.array(cell, dtype=float))
        lattice = np.array(cell)
        pbc = np.array(pbc, dtype=bool)
        species = tuple(sorted({str(t) for t in types}))
        force_engine, cutoff = self._local_instance(species)
        centre = positions[starts[0][0]].copy()
        centres = [c for c, _ in starts]
        if selection is not None:
            if not np.array_equal(movable, selection.movable):
                raise ValueError("Movable IDs differ from the defect selection")
            if not selection.cutoff >= cutoff:
                raise ValueError("Defect volume needs the search engine's full cutoff")
            ids = selection.atom_map
            if not np.isin(centres, ids).all():
                raise ValueError("Defect volume must retain every start atom")
            reach = None
        else:
            local, reach = local_system_atoms(
                positions, lattice, pbc, mask, centre, margin, cutoff
            )
            local[centres] = True
            if local.all() and not defect:
                reach = None
            ids = np.flatnonzero(local)
        local_positions = positions[ids]
        force_engine.initialize_system(
            types[ids],
            _wrap(local_positions, lattice, pbc),
            cell,
            pbc,
            species=list(species),
        )
        force_engine.initialize_potential()
        if reuse:
            configure_neighbor_reuse(force_engine)
        rust = None
        if backend == "rust":
            start = _wrap(local_positions, lattice, pbc)
            rust = self._dimer_rust_evaluator(
                (positions, types),
                lattice,
                pbc,
                types[ids],
                mask[ids],
                list(species),
                start,
                lambda: force_engine.get_energy_and_forces(start),
            )
        return _LocalJob(
            engine=force_engine,
            reuse=reuse,
            ids=ids,
            positions=local_positions,
            mask=mask[ids],
            cell=lattice,
            pbc=pbc,
            centre=centre,
            reach=reach,
            full_start=positions,
            rust=rust,
            selection=selection,
        )

    def _local_search(
        self, job: _LocalJob, central_atom: int, seed: int, options: Mapping[str, Any]
    ) -> DimerResult:
        """Search in local atom order and expand the result to the full cell."""
        evaluate = job.rust
        if evaluate is None:
            evaluate = dimer_force_query(job.engine, Cell(job.cell), job.pbc, job.reuse)
        query = local_system_query(
            evaluate, job.mask, job.centre, job.reach, job.cell, job.pbc
        )
        selection = job.selection
        if selection is not None:
            minimum = job.positions[job.mask]
        calls = 0

        def counted(x: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal calls
            calls += 1
            if selection is not None and not selection.within_margin(
                x[job.mask], minimum, job.cell, job.pbc
            ):
                raise LeftActiveVolume
            return query(x)

        local_centre = int(np.searchsorted(job.ids, central_atom))
        try:
            result = run_dimer(
                SearchStart(job.positions, job.cell, job.pbc, job.mask, local_centre),
                seed,
                counted,
                **options,
            )
        except LeftActiveVolume:
            fields: dict = dict.fromkeys(DimerResult._fields)
            fields.update(
                success=False,
                reason=LEFT_ACTIVE_VOLUME,
                e_start=0.0,
                force_calls_saddle=calls,
                force_calls_total=calls,
                seed=seed,
            )
            return DimerResult(**fields)
        return job.expand(result)

    def _search(
        self,
        core: Callable[..., Any],
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        movable: list[int] | np.ndarray,
        central_atom: int,
        seed: int,
        options: Mapping[str, Any],
    ) -> Any:
        """Call the supplied core on the leader with worker options removed."""
        comm = self.engine.comm
        if comm is not None and comm.Get_rank() != 0:
            return None

        positions = np.array(positions, dtype=float)
        cell = Cell(np.array(cell, dtype=float))
        pbc = np.array(pbc, dtype=bool)
        mask = _movable_mask(movable, len(positions))
        frozen = np.flatnonzero(~mask)
        start = SearchStart(positions, np.array(cell), pbc, mask, central_atom)

        search_options = dict(options)
        reuse, backend = self._force_settings(search_options)
        if backend == "rust":
            rust = self._dimer_full_cell_rust(positions, types, cell, pbc, mask, reuse)
            if rust is not None:
                with closing(rust):
                    return core(start, seed, rust, **search_options)
        try:
            force_engine = self._dedicated_engine(types, positions, cell, pbc, reuse)
            if frozen.size:
                # One id argument per run of consecutive frozen atoms: LAMMPS
                # scans every atom once per argument, so a flat list of the
                # frozen ids costs seconds on a large cell.
                breaks = np.flatnonzero(np.diff(frozen) != 1) + 1
                starts = frozen[np.r_[0, breaks]] + 1
                stops = frozen[np.r_[breaks - 1, frozen.size - 1]] + 1
                ids = " ".join(
                    f"{a}:{b}" if b > a else f"{a}"
                    for a, b in zip(starts, stops, strict=True)
                )
                force_engine.command(f"group {_FROZEN_GROUP} id {ids}")
                force_engine.command(
                    f"fix {_FROZEN_FIX} {_FROZEN_GROUP} setforce 0 0 0"
                )
            result = core(
                start,
                seed,
                dimer_force_query(force_engine, cell, pbc, reuse),
                **search_options,
            )
            if frozen.size:
                force_engine.command(f"unfix {_FROZEN_FIX}")
                force_engine.command(f"group {_FROZEN_GROUP} delete")
        except BaseException:
            # An error from LAMMPS leaves the instance unusable: close and drop
            # it so a later search builds a new one, and let the error abort
            # the run.
            self._drop_dedicated_engine()
            raise
        return result

    def _dimer_full_cell_rust(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell,
        pbc: np.ndarray,
        mask: np.ndarray,
        reuse: bool,
    ) -> Any:
        """Return a checked full-cell Rust evaluator or None for LAMMPS."""
        lattice = np.array(cell)
        types = np.asarray(types)
        start = _wrap(positions, lattice, pbc)

        def lammps() -> tuple[float, np.ndarray]:
            try:
                engine = self._dedicated_engine(types, positions, cell, pbc, reuse)
                return engine.get_energy_and_forces(start)
            except BaseException:
                self._drop_dedicated_engine()
                raise

        return self._dimer_rust_evaluator(
            (positions, types),
            lattice,
            pbc,
            types,
            mask,
            sorted({str(t) for t in types}),
            start,
            lammps,
        )

    def _dimer_rust_evaluator(
        self,
        state: tuple[np.ndarray, np.ndarray],
        cell: np.ndarray,
        pbc: np.ndarray,
        types: np.ndarray,
        mask: np.ndarray,
        species: list[str],
        start: np.ndarray,
        lammps: Callable[[], tuple[float, np.ndarray]],
    ) -> Any:
        """Check Rust against LAMMPS once per state on this worker and log fallbacks."""
        digest = _state_digest(*state, cell, len(start))
        known = (
            self._dimer_rust_check is not None and self._dimer_rust_check[0] == digest
        )
        if known and self._dimer_rust_check[1] is not None:
            # This state already failed the check here: skip the build.
            self._record_rust_fallback("mismatch", self._dimer_rust_check[1])
            return None
        rust, reason = rust_evaluator(
            self.engine.config, cell, pbc, types, mask, species
        )
        if rust is None:
            self._record_rust_fallback("unavailable", reason)
            return None
        if not known:
            try:
                reason, d_energy, d_force = rust_force_mismatch(
                    rust, lammps(), start, mask
                )
            except BaseException:
                rust.close()
                raise
            self._dimer_rust_check = (digest, reason)
            self.force_backend_log.append(
                {
                    "event": "check",
                    "atoms": len(start),
                    "energy_diff": d_energy,
                    "force_diff": d_force,
                    "passed": reason is None,
                }
            )
        reason = self._dimer_rust_check[1]
        if reason is not None:
            rust.close()
            self._record_rust_fallback("mismatch", reason)
            return None
        return rust

    def _record_rust_fallback(self, event: str, reason: Optional[str]) -> None:
        """Log and record why a search falls back to LAMMPS."""
        _LOG.warning("dimer force_backend = rust: using LAMMPS (%s): %s", event, reason)
        self.force_backend_log.append({"event": event, "reason": reason})

    def _dedicated_engine(
        self,
        types: list[str] | np.ndarray,
        positions: np.ndarray,
        cell: Cell,
        pbc: np.ndarray,
        reuse: bool,
    ) -> LammpsEngine:
        """Prepare the serial instance for the requested system and neighbor-list mode."""
        system = (
            tuple(str(t) for t in types),
            np.array(cell).tobytes(),
            tuple(bool(p) for p in pbc),
            reuse,
        )
        force_engine = self._serial_instance(system)
        if self._force_engine_system is None:
            if reuse:
                positions = _wrap(positions, np.asarray(cell), pbc)
            force_engine.initialize_system(types, positions, cell, pbc)
            force_engine.initialize_potential()
            if reuse:
                configure_neighbor_reuse(force_engine)
            self._force_engine_system = system
        return force_engine

    def _drop_dedicated_engine(self) -> None:
        """Close the serial instance, if any, and forget it."""
        force_engine = self._force_engine
        self._force_engine = None
        self._force_engine_system = None
        if force_engine is not None:
            # A failed close must not replace the original search error.
            try:
                force_engine.close()
            except Exception:
                return
