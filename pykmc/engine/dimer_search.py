"""One dimer saddle search as a worker operation, on its own LAMMPS instance.

The manager sends each operation to whichever worker is free, with no session
affinity, so a dimer search cannot be driven force call by force call from
rank 0. :class:`DimerSearchExtension` runs a whole search inside one operation
instead: attach it through the engine factory's ``engine_extensions`` argument
and call ``dimer_search`` through the manager like ``partn_search``.

Forces come from one dedicated serial LAMMPS instance per worker, on the
worker's leader rank (``MPI.COMM_SELF``). It is built on the first search and
reused by every later one, and pARTn never touches it. The worker's own engine
is left as it was. A worker with several ranks therefore gets no speed-up on
dimer force calls: its other ranks wait at the operation's closing barrier
while the leader searches.

With the ``local_system`` option the instance holds a local system instead of
the full cell: the movable atoms and a fixed shell of two force cutoffs and a
margin around them, cut once per job (one search, or one volume's searches
with ``angle_check``). The dimer core runs on the local system with the same
movable atoms, and its result is written back into full-cell arrays once.
"""

from __future__ import annotations

from contextlib import ExitStack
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
from ..dimer import DimerResult, _minimum_image, _wrap
from ..dimer import dimer_search as run_dimer
from .base import Engine, EngineExtension
from .dimer_forces import (
    LeftActiveVolume,
    _EAMForceEvaluator,
    configure_neighbor_reuse,
    dimer_force_query,
    local_system_atoms,
    local_system_query,
    read_force_cutoff,
)

if TYPE_CHECKING:
    from .lammps import LammpsEngine

__all__ = ["DimerSearchExtension"]

# LAMMPS ids of the group and fix holding the frozen atoms during a search.
_FROZEN_GROUP = "g_dimer_frozen"
_FROZEN_FIX = "f_dimer_frozen"
# Reason of a local-system search ended by a movable atom past the margin.
LEFT_ACTIVE_VOLUME = "left_active_volume"


def _movable_mask(movable: list[int] | np.ndarray, n_atoms: int) -> np.ndarray:
    """Return the (N,) mask of the atoms indexed by ``movable``.

    Raises
    ------
    ValueError
        If ``movable`` is not a set of integer indices within the system.

    """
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


def _local_system_options(options: dict[str, Any]) -> Optional[float]:
    """Pop the local-system options; return the margin if the key is on, else None.

    Raises
    ------
    ValueError
        If ``local_system`` is not a boolean, is combined with
        ``eam_force_crop``, or the margin is not positive and finite.

    """
    local = options.pop("local_system", False)
    margin = options.pop("local_system_margin", 0.5)
    if not isinstance(local, (bool, np.bool_)):
        raise ValueError("local_system must be a boolean")
    if not local:
        return None
    if options.get("eam_force_crop", False):
        raise ValueError("local_system cannot be combined with eam_force_crop")
    if not (np.isfinite(margin) and margin > 0):
        raise ValueError("local_system_margin must be positive and finite")
    return float(margin)


@dataclass
class _LocalJob:
    """One job's local system on the serial instance.

    ``ids`` are the full-cell indices of the local atoms, ascending, so the
    movable atoms keep their order. ``reach`` is None when the local system is
    the whole cell: no atom can then leave it.
    """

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

    def expand(self, result: DimerResult) -> DimerResult:
        """Write the result's positions and mode into full-cell arrays."""
        if self.reach is None:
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
    """Run one dimer search per call on a dedicated serial LAMMPS instance.

    The instance takes the potential from the worker engine's configuration
    and the system (types, cell, periodicity) from the request. It is kept for
    later searches while the system and neighbor-list mode stay the same.
    Changing either resets it with the LAMMPS ``clear`` command. Any
    error during a search closes and drops it, so the next search builds a new
    one.

    Parameters
    ----------
    engine : Engine
        The worker's engine, a :class:`~pykmc.engine.lammps.LammpsEngine`.

    """

    def __init__(self, engine: Engine) -> None:
        super().__init__(engine)
        self._force_engine: Optional[LammpsEngine] = None
        self._force_engine_system: Optional[tuple] = None
        # (species, force cutoff in Å) for the local system, read once.
        self._force_cutoff: Optional[tuple[tuple[str, ...], float]] = None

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
        """Run one dimer search from ``positions`` and return what it found.

        Every rank of the worker runs this operation; only the leader rank
        searches, and the other ranks return at once.

        Parameters
        ----------
        positions : np.ndarray
            Starting positions of the full system, (N, 3), Å, pyKMC atom order.
        types : list[str] | np.ndarray
            Element symbol of each atom.
        cell : Cell | np.ndarray
            Cell vectors as rows, (3, 3), Å.
        pbc : list[bool] | np.ndarray
            Periodicity of each cell axis.
        movable : list[int] | np.ndarray
            Integer indices of the atoms the search may move. The others are
            frozen: they never move and LAMMPS reports zero force on them.
        central_atom : int
            Atom the ``local`` start is centred on.
        seed : int
            Seed of the starting direction.
        options : Optional[Mapping[str, Any]]
            Keyword options of :func:`pykmc.dimer.dimer_search`, such as
            ``start``, ``start_radius`` and ``force_tolerance``. An
            interatomic potential is translation-invariant, so
            ``remove_translation`` is True unless set here. The worker option
            ``reuse_neighbor_list`` enables Verlet neighbor-list reuse for
            native static ``eam/alloy`` and ``eam/fs`` (default False).
            ``eam_force_crop`` limits the private EAM force calculation to a
            guarded neighborhood of the movable atoms (default False).
            ``local_system`` runs the search on a local system (see the
            module docstring; default False), and ``local_system_margin``
            (Å, default 0.5) is how far beyond the movable atoms' starting
            radius around ``central_atom`` a movable atom may move.

        Returns
        -------
        Optional[DimerResult]
            The dimer core's result on the leader rank, positions in pyKMC atom
            order and wrapped on the periodic axes only; None on the other
            ranks. A failed search carries a reason and its force-call counts.
            With ``local_system``, energies are relative to the start (0
            there), and a search in which a movable atom moves past the
            margin fails with ``"left_active_volume"``, its saddle fields
            None.

        Raises
        ------
        ValueError
            If ``movable`` is not a set of integer indices within the system,
            or an option is malformed (an unknown option raises TypeError). An
            error from LAMMPS is not caught.

        """
        search_options = {"remove_translation": True, **(options or {})}
        margin = _local_system_options(search_options)
        if margin is not None:
            return self._local_searches(
                positions,
                types,
                cell,
                pbc,
                movable,
                [(central_atom, seed)],
                search_options,
                margin,
                volume=False,
            )
        return self._search(
            run_dimer,
            positions,
            types,
            cell,
            pbc,
            movable,
            central_atom,
            seed,
            search_options,
        )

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
        """Search one volume in request order, with its previous saddle displacements.

        A history entry requires a first-order saddle and successful endpoint
        relaxations. Rank zero applies the ordinary event acceptance rules to
        each returned result. Other volumes can run on independent workers.
        With ``local_system`` the volume is one job: its local system is cut
        once, around the first start's central atom, for all its searches.
        """
        if self.engine.comm is not None and self.engine.comm.Get_rank() != 0:
            return None
        options = dict(options)
        margin = _local_system_options(options)
        if margin is not None:
            return self._local_searches(
                positions,
                types,
                cell,
                pbc,
                movable,
                starts,
                {"remove_translation": True, **options},
                margin,
                volume=True,
            )
        return self._volume_searches(
            lambda centre, seed, known: self.dimer_search(
                positions,
                types,
                cell,
                pbc,
                movable,
                centre,
                seed,
                {**options, "known_saddles": known},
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
        """Run ``search(centre, seed, known_saddles)`` per start, keeping the history."""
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
        """Run one job's searches on its local system, on the leader rank.

        Without ``volume`` the job is the one search of ``starts`` and its
        result is returned; with it, the job is one volume's searches, run in
        order with the previous saddles passed on as :meth:`dimer_search_volume`
        does, and their results are returned as a list. Other ranks return
        None at once.
        """
        comm = self.engine.comm
        if comm is not None and comm.Get_rank() != 0:
            return None
        positions = np.array(positions, dtype=float)
        mask = _movable_mask(movable, len(positions))
        options = dict(options)
        reuse = options.pop("reuse_neighbor_list", False)
        if not isinstance(reuse, (bool, np.bool_)):
            raise ValueError("reuse_neighbor_list must be a boolean")
        if reuse:
            validate_dimer_neighbor_reuse(search_pair_style(self.engine.config))
        if options.pop("eam_force_crop", False):
            raise ValueError("local_system cannot be combined with eam_force_crop")
        validate_dimer_eam_style(search_pair_style(self.engine.config), "local_system")
        try:
            job = self._local_job(
                positions, types, cell, pbc, mask, starts, margin, bool(reuse)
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

    def _local_job(
        self,
        positions: np.ndarray,
        types: list[str] | np.ndarray,
        cell: Cell | np.ndarray,
        pbc: list[bool] | np.ndarray,
        mask: np.ndarray,
        starts: list[tuple[int, int]],
        margin: float,
        reuse: bool,
    ) -> _LocalJob:
        """Cut this job's local system and load it into the serial instance.

        Centred on the first start's central atom; every start's central atom
        is kept, so a ``local`` start can be drawn around it.
        """
        from .lammps import LammpsEngine

        types = np.asarray(types)
        cell = Cell(np.array(cell, dtype=float))
        lattice = np.array(cell)
        pbc = np.array(pbc, dtype=bool)
        species = tuple(sorted({str(t) for t in types}))
        force_engine = self._force_engine
        if force_engine is None:
            force_engine = LammpsEngine(
                config=self.engine.config,
                comm=MPI.COMM_SELF,
                engine_id=f"dimer.{self.engine.engine_id}",
                search_instance=True,
            )
            self._force_engine = force_engine
            self._force_engine_system = None
            force_engine.start()
        else:
            force_engine.command("clear")
        force_engine.initialize_parameters()
        # The instance holds no full-cell system from here on.
        self._force_engine_system = None
        if self._force_cutoff is None or self._force_cutoff[0] != species:
            self._force_cutoff = (species, read_force_cutoff(force_engine, species))
        centre = positions[starts[0][0]].copy()
        local, reach = local_system_atoms(
            positions, lattice, pbc, mask, centre, margin, self._force_cutoff[1]
        )
        local[[c for c, _ in starts]] = True
        whole = bool(local.all())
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
        return _LocalJob(
            engine=force_engine,
            reuse=reuse,
            ids=ids,
            positions=local_positions,
            mask=mask[ids],
            cell=lattice,
            pbc=pbc,
            centre=centre,
            reach=None if whole else reach,
            full_start=positions,
        )

    def _local_search(
        self, job: _LocalJob, central_atom: int, seed: int, options: Mapping[str, Any]
    ) -> DimerResult:
        """Run one dimer search on the job's local system; return full-cell arrays."""
        evaluate = (
            _EAMForceEvaluator(job.engine, Cell(job.cell), job.pbc)
            if job.reuse
            else job.engine.get_energy_and_forces
        )
        query = local_system_query(
            evaluate, job.mask, job.centre, job.reach, job.cell, job.pbc
        )
        calls = 0

        def counted(x: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal calls
            calls += 1
            return query(x)

        local_centre = int(np.searchsorted(job.ids, central_atom))
        try:
            result = run_dimer(
                job.positions,
                job.cell,
                job.pbc,
                job.mask,
                local_centre,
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
        """Run one search ``core`` on the serial instance, on the leader rank.

        ``core`` is called as :func:`pykmc.dimer.dimer_search` is, with the
        force query in place of the callback and ``options`` as keywords,
        less the worker options ``reuse_neighbor_list`` and
        ``eam_force_crop``. Other ranks return None at once. Arguments,
        errors and the frozen atoms are as for :meth:`dimer_search`.
        """
        comm = self.engine.comm
        if comm is not None and comm.Get_rank() != 0:
            return None

        positions = np.array(positions, dtype=float)
        cell = Cell(np.array(cell, dtype=float))
        pbc = np.array(pbc, dtype=bool)
        mask = _movable_mask(movable, len(positions))
        frozen = np.flatnonzero(~mask)

        search_options = dict(options)
        reuse = search_options.pop("reuse_neighbor_list", False)
        if not isinstance(reuse, (bool, np.bool_)):
            raise ValueError("reuse_neighbor_list must be a boolean")
        if reuse:
            validate_dimer_neighbor_reuse(search_pair_style(self.engine.config))
        crop = search_options.pop("eam_force_crop", False)
        if not isinstance(crop, (bool, np.bool_)):
            raise ValueError("eam_force_crop must be a boolean")
        if crop:
            validate_dimer_eam_style(
                search_pair_style(self.engine.config), "eam_force_crop"
            )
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
            with ExitStack() as resources:
                query = dimer_force_query(
                    force_engine,
                    types,
                    cell,
                    pbc,
                    mask,
                    central_atom,
                    reuse,
                    crop,
                    resources,
                )
                result = core(
                    positions,
                    np.array(cell),
                    pbc,
                    mask,
                    central_atom,
                    seed,
                    query,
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

    def _dedicated_engine(
        self,
        types: list[str] | np.ndarray,
        positions: np.ndarray,
        cell: Cell,
        pbc: np.ndarray,
        reuse: bool,
    ) -> LammpsEngine:
        """Return the serial instance, set up for this system.

        Built on first use and reset when the types, cell, periodicity or
        neighbor-list mode differ from the last search's.
        """
        from .lammps import LammpsEngine

        system = (
            tuple(str(t) for t in types),
            np.array(cell).tobytes(),
            tuple(bool(p) for p in pbc),
            reuse,
        )
        force_engine = self._force_engine
        if force_engine is None:
            force_engine = LammpsEngine(
                config=self.engine.config,
                comm=MPI.COMM_SELF,
                engine_id=f"dimer.{self.engine.engine_id}",
                search_instance=True,
            )
            self._force_engine = force_engine
            self._force_engine_system = None
            force_engine.start()
            force_engine.initialize_parameters()
        elif system != self._force_engine_system:
            self._force_engine_system = None
            force_engine.command("clear")
            force_engine.initialize_parameters()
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
            try:
                force_engine.close()
            except Exception:  # already handling an error; keep that one
                pass
