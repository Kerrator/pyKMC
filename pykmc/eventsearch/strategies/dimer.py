"""Dimer event search strategy.

The dimer finds the events and pARTn refines them. Each search runs as one
`dimer_search` operation on a worker (:mod:`pykmc.engine.dimer_search`), and
its raw output goes through the shared search rules on rank 0.
"""

from __future__ import annotations

from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Callable, Protocol

import numpy as np

from ...atomic_environment import frozen_atom_indices
from ...dimer import _minimum_image
from ...engine.dimer_search import DimerSearchExtension
from ...search_rules import (
    SearchEndpoints,
    add_search_details,
    move_atom,
    orient_mode,
    search_result,
)
from .base import EventSearchStrategy

if TYPE_CHECKING:
    from ...dimer import DimerResult
    from ...engine import EngineExtension
    from ...manager import Manager
    from ...result import ErrorInfo, EventSearchOutput, Result
    from ...system import System
    from ..eventsearch import SearchRequest

__all__ = ["DimerStrategy", "dimer_search_result"]


class DimerSearchConfig(Protocol):
    """Configuration read by `DimerStrategy`."""

    control: Any
    atomicenvironment: Any
    eventsearch: Any
    dimer: Any
    frozen_atoms: Any


class DimerStrategy(EventSearchStrategy):
    """Event search with the dimer, run by the `dimer_search` engine extension.

    Each request carries a seed, drawn by the facade, and the movable atoms:
    those within `rmov` of the central atom with the active volume on, every
    atom with it off, and in both cases none of `[frozen_atoms]`.
    """

    name = "dimer"
    uses_seed = True

    def __init__(self, config: DimerSearchConfig) -> None:
        self.config = config
        self.options = config.dimer.model_dump()

    @property
    def engine_extensions(self) -> list[type[EngineExtension]]:
        """The `dimer_search` operation's extension."""
        return [DimerSearchExtension]

    def movable_atoms(self, central_atom: int, system: System) -> np.ndarray:
        """Return the indices of the atoms the dimer may move.

        Parameters
        ----------
        central_atom : int
            Index of the atom the search is centred on.
        system : System
            The atomic system.

        Returns
        -------
        np.ndarray
            Sorted atom indices.

        """
        return movable_atom_indices(self.config, central_atom, system)

    def submit(self, requests: list[SearchRequest], manager: Manager) -> list[Future]:
        """Submit one `dimer_search` op per request.

        Parameters
        ----------
        requests : list[SearchRequest]
            The searches to perform, each with a seed and a movable set.
        manager : Manager
            The manager that runs the searches on the engines.

        Returns
        -------
        list[Future]
            One future per request, in the same order, each resolving to the
            search's `Result`. An error raised by the operation, such as a
            LAMMPS error, is raised by the future.

        """
        delr_threshold = self.config.eventsearch.delr_thr
        if self.options.get("angle_check"):
            return self._submit_volumes(requests, manager, delr_threshold)
        futures = []
        for request in requests:
            future = manager.submit(
                "dimer_search",
                positions=request.positions,
                types=request.types,
                cell=request.cell,
                pbc=request.pbc,
                movable=request.movable,
                central_atom=request.central_atom,
                seed=request.seed,
                options=self.options,
            )
            futures.append(
                _then(
                    future,
                    lambda raw, request=request: dimer_search_result(
                        raw, request, delr_threshold
                    ),
                )
            )
        return futures

    def _submit_volumes(
        self, requests: list[SearchRequest], manager: Manager, delr_threshold: float
    ) -> list[Future]:
        """Submit independent volumes concurrently and preserve the caller's request order."""
        # The facade takes all requests in a batch from the same system snapshot.
        # A local push centre can change without changing the movable atom set.
        volumes: dict[bytes, list[int]] = {}
        by_centre: dict[int, bytes] = {}
        for i, request in enumerate(requests):
            key = b""
            if self.config.eventsearch.active_volume:
                centre = request.central_atom
                if centre not in by_centre:
                    by_centre[centre] = np.asarray(
                        request.movable, dtype=np.intp
                    ).tobytes()
                key = by_centre[centre]
            volumes.setdefault(key, []).append(i)
        futures: dict[int, Future] = {}
        for indices in volumes.values():
            first = requests[indices[0]]
            starts = [(requests[i].central_atom, requests[i].seed) for i in indices]
            batch = manager.submit(
                "dimer_search_volume",
                positions=first.positions,
                types=first.types,
                cell=first.cell,
                pbc=first.pbc,
                movable=first.movable,
                starts=starts,
                options=self.options,
            )
            for j, i in enumerate(indices):
                futures[i] = _then(
                    batch,
                    lambda rows, j=j, req=requests[i]: dimer_search_result(
                        rows[j], req, delr_threshold
                    ),
                )
        return [futures[i] for i in range(len(requests))]


def movable_atom_indices(config: Any, central_atom: int, system: Any) -> np.ndarray:
    """Return the atoms a dimer or Python ARTn search, or a Python ARTn refinement, may move.

    Those within `rmov` of the central atom (minimum image) with the active
    volume on, every atom with it off, and in both cases none of
    `[frozen_atoms]`.

    Parameters
    ----------
    config : Config
        Reads `[EventSearch] active_volume` and `rmov`, and
        `[frozen_atoms]`.
    central_atom : int
        Index of the atom the search is centred on.
    system : System
        The atomic system, or anything with its ``positions``, ``cell``,
        ``pbc`` and ``types``.

    Returns
    -------
    np.ndarray
        Sorted atom indices.

    """
    positions = np.asarray(system.positions)
    pbc = np.broadcast_to(np.asarray(system.pbc, dtype=bool), (3,))
    if config.eventsearch.active_volume:
        offsets = _minimum_image(
            positions - positions[central_atom], system.cell, pbc=pbc
        )
        movable = np.linalg.norm(offsets, axis=1) <= config.eventsearch.rmov
    else:
        movable = np.ones(len(positions), dtype=bool)
    movable[frozen_atom_indices(config.frozen_atoms, positions, system.types)] = False
    return np.flatnonzero(movable)


def dimer_search_result(
    raw: DimerResult,
    request: SearchRequest,
    delr_threshold: float,
    backend: str = "dimer",
) -> Result[EventSearchOutput, ErrorInfo]:
    """Turn one dimer (or Python ARTn) search's raw output into an event search result.

    A failed search gives ``EVENT_NOT_FOUND`` with ``(1, reason)`` as details.
    A saddle whose minima are both farther than ``delr_threshold`` from the
    start gives ``EVENT_MINIMA_NOT_MATCH_POSITIONS``. Otherwise the event is
    oriented by the shared rules and its move atom picked by the corrected
    rule, from the oriented initial minimum.

    Every result carries the optional details (:func:`add_search_details`):
    the backend name, the seed and the force calls up to the saddle (or the
    failure) and after it; an event also its three energies, the saddle's
    curvature and the unstable mode; an error also its failure reason, and the
    saddle's energy and curvature when a saddle was found.

    Parameters
    ----------
    raw : DimerResult
        The `dimer_search` operation's output.
    request : SearchRequest
        The request the search was run for.
    delr_threshold : float
        ``eventsearch.delr_thr``.
    backend : str
        Backend name for the details: ``"dimer"``, or ``"py_artn"`` for pyKMC's
        Python ARTn core, which returns the same fields.

    Returns
    -------
    Result[EventSearchOutput, ErrorInfo]
        The event search result.

    """
    error = (0, "") if raw.success else (1, str(raw.reason))

    def read_distances() -> tuple[float, float]:
        return raw.delr1, raw.delr2

    def read_endpoints() -> SearchEndpoints:
        # The shared rules take the closer minimum as the initial state.
        initial = raw.min1_positions if raw.delr1 < raw.delr2 else raw.min2_positions
        return SearchEndpoints(
            e_min1=raw.e_min1,
            e_saddle=raw.e_saddle,
            e_min2=raw.e_min2,
            min1_positions=raw.min1_positions,
            saddle_positions=raw.saddle_positions,
            min2_positions=raw.min2_positions,
            move_atom_index=move_atom(
                initial, raw.saddle_positions, request.cell, request.pbc
            ),
        )

    mode = None
    if raw.success:
        # The core points the mode from the start; measure it from the
        # oriented initial minimum, as for pARTn.
        initial = raw.min1_positions if raw.delr1 < raw.delr2 else raw.min2_positions
        mode = orient_mode(
            raw.mode, initial, raw.saddle_positions, request.cell, request.pbc
        )
    result = search_result(
        central_atom_index=request.central_atom,
        error=error,
        read_distances=read_distances,
        read_endpoints=read_endpoints,
        delr_threshold=delr_threshold,
        types=request.types,
    )
    return add_search_details(
        result,
        backend=backend,
        seed=int(raw.seed),
        e_saddle=raw.e_saddle,
        curvature=raw.curvature,
        force_calls=int(raw.force_calls_saddle),
        force_calls_endpoints=int(raw.force_calls_total - raw.force_calls_saddle),
        force_calls_predicted=int(raw.force_calls_predicted or 0) or None,
        mode=mode,
    )


def _then(future: Future, fn: Callable[[Any], Any]) -> Future:
    """Return a future resolving to ``fn`` of ``future``'s result.

    An exception raised by ``future`` or by ``fn`` is raised by the returned
    future.
    """
    mapped: Future = Future()

    def done(source: Future) -> None:
        try:
            mapped.set_result(fn(source.result()))
        except BaseException as exc:
            mapped.set_exception(exc)

    future.add_done_callback(done)
    return mapped
