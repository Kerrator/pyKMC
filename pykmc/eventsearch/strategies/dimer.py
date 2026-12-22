"""Submit dimer searches and apply the shared event rules on rank zero."""

from __future__ import annotations

from collections.abc import Iterable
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

    In whole-defect modes, angle checks share a worker per group or fallback
    site. Otherwise they group starts with the same movable atoms.
    """

    name = "dimer"

    def __init__(self, config: DimerSearchConfig) -> None:
        self.config = config
        self.options = config.dimer.model_dump()
        es = config.eventsearch
        self.requires_defect_volumes = getattr(es, "defect_volume_mode", "off") != "off"
        if self.requires_defect_volumes:
            self.options["defect_volume_margin"] = es.defect_volume_margin

    @property
    def engine_extensions(self) -> list[type[EngineExtension]]:
        """Return the worker extension for dimer operations."""
        return [DimerSearchExtension]

    def movable_atoms(self, central_atom: int, system: System) -> np.ndarray:
        """Return sorted indices of atoms allowed to move around the central atom."""
        return movable_atom_indices(self.config, central_atom, system)

    def _volumes(self, requests: list[SearchRequest]) -> Iterable[list[int]]:
        """Group angle histories by domain within this relaxed state."""
        volumes: dict[bytes | tuple, list[int]] = {}
        by_centre: dict[int, bytes] = {}
        for i, request in enumerate(requests):
            centre = request.central_atom
            key: bytes | tuple = b""
            if self.requires_defect_volumes:
                # Two fallback spheres can have identical atoms and different surfaces.
                selection = request.defect_selection
                key = selection.key if selection is not None else ("site", centre)
            elif self.config.eventsearch.active_volume:
                if centre not in by_centre:
                    by_centre[centre] = np.asarray(
                        request.movable, dtype=np.intp
                    ).tobytes()
                key = by_centre[centre]
            volumes.setdefault(key, []).append(i)
        return volumes.values()

    def submit(self, requests: list[SearchRequest], manager: Manager) -> list[Future]:
        """Submit singles or angle-check groups, returning futures in request order."""
        delr_threshold = self.config.eventsearch.delr_thr
        grouped = self.options.get("angle_check")
        groups = (
            self._volumes(requests) if grouped else ([i] for i in range(len(requests)))
        )
        futures: dict[int, Future] = {}
        for indices in groups:
            first = requests[indices[0]]
            options = self.options
            if self.requires_defect_volumes and first.defect_selection is not None:
                options = {**options, "defect_selection": first.defect_selection}
            if grouped:
                starts = [(requests[i].central_atom, requests[i].seed) for i in indices]
                launch = {"starts": starts}
            else:
                launch = {"central_atom": first.central_atom, "seed": first.seed}
            batch = manager.submit(
                "dimer_search_volume" if grouped else "dimer_search",
                positions=first.positions,
                types=first.types,
                cell=first.cell,
                pbc=first.pbc,
                movable=first.movable,
                options=options,
                **launch,
            )
            for j, i in enumerate(indices):
                futures[i] = _then(
                    batch,
                    lambda raw, j=j, req=requests[i]: dimer_search_result(
                        raw[j] if grouped else raw, req, delr_threshold
                    ),
                )
        return [futures[i] for i in range(len(requests))]


def movable_atom_indices(config: Any, central_atom: int, system: Any) -> np.ndarray:
    """Return sorted movable indices for dimer or Python ARTn.

    The per-site sphere uses ``rmov`` Å by minimum image. Outside a defect,
    it falls back to ``defect_volume_radius`` when ``rmov`` is absent.
    Both modes off allow the whole cell. Always exclude frozen atoms.
    """
    positions = np.asarray(system.positions)
    pbc = np.broadcast_to(np.asarray(system.pbc, dtype=bool), (3,))
    es = config.eventsearch
    if es.active_volume or getattr(es, "defect_volume_mode", "off") != "off":
        # A site outside the defect groups uses the usual per-atom sphere,
        # even when only the defect volume radius was specified.
        radius = es.rmov or es.defect_volume_radius
        offsets = _minimum_image(
            positions - positions[central_atom], system.cell, pbc=pbc
        )
        movable = np.linalg.norm(offsets, axis=1) <= radius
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
