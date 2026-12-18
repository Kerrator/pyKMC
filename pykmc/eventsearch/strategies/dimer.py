"""Submit dimer searches and apply the shared event rules on rank zero."""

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
    """Dispatch seeded dimer requests in input order.

    Angle checks group starts with the same movable atoms on one worker.
    """

    name = "dimer"
    uses_seed = True

    def __init__(self, config: DimerSearchConfig) -> None:
        self.config = config
        self.options = config.dimer.model_dump()

    @property
    def engine_extensions(self) -> list[type[EngineExtension]]:
        """Return the worker extension for dimer operations."""
        return [DimerSearchExtension]

    def movable_atoms(self, central_atom: int, system: System) -> np.ndarray:
        """Return sorted indices of atoms allowed to move around the central atom."""
        return movable_atom_indices(self.config, central_atom, system)

    def submit(self, requests: list[SearchRequest], manager: Manager) -> list[Future]:
        """Return one future per request in input order.

        Each future yields the event result or raises the operation's error.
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
    """Return sorted movable indices for dimer or Python ARTn.

    Include atoms within ``rmov`` Å of the central atom by minimum image,
    or all atoms when the active volume is off. Always exclude frozen atoms.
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
    """Orient a dimer or Python ARTn event and attach the search details.

    A failed search gives ``EVENT_NOT_FOUND``. At least one endpoint must
    be strictly closer than ``delr_threshold`` Å to the start. Otherwise
    return ``EVENT_MINIMA_NOT_MATCH_POSITIONS``.
    Pick each mover from its own minimum. Orient the mode from the closer
    minimum, choosing minimum 2 on a tie.
    """
    error = (0, "") if raw.success else (1, str(raw.reason))

    def read_distances() -> tuple[float, float]:
        return raw.delr1, raw.delr2

    def read_endpoints() -> SearchEndpoints:
        return SearchEndpoints(
            e_min1=raw.e_min1,
            e_saddle=raw.e_saddle,
            e_min2=raw.e_min2,
            min1_positions=raw.min1_positions,
            saddle_positions=raw.saddle_positions,
            min2_positions=raw.min2_positions,
            move1_atom_index=move_atom(
                raw.min1_positions, raw.saddle_positions, request.cell, request.pbc
            ),
            move2_atom_index=move_atom(
                raw.min2_positions, raw.saddle_positions, request.cell, request.pbc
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
    """Map a future's result and propagate errors from either operation."""
    mapped: Future = Future()

    def done(source: Future) -> None:
        try:
            mapped.set_result(fn(source.result()))
        except BaseException as exc:
            mapped.set_exception(exc)

    future.add_done_callback(done)
    return mapped
