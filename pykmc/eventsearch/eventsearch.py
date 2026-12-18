"""Module implementing the EventSearch facade that deals with the event search procedure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ..result import ErrorInfo, EventSearchOutput, Result
from ..rng import draw_seed
from ..utils.geometry import translate
from .strategies import EventSearchStrategy

if TYPE_CHECKING:
    from ..engine import EngineExtension
    from ..log import LogKMC
    from ..manager import Manager
    from ..system import System


@dataclass(frozen=True, eq=False)
class SearchRequest:
    """Copies of the system's arrays for one search around `central_atom`.

    Positions are (N, 3), the cell (3, 3), types (N,) and pbc (3,). The facade
    sets `seed`, the search's task seed, for every request, and `movable` (atom
    indices) when the strategy uses them.
    """

    central_atom: int
    positions: np.ndarray
    cell: np.ndarray
    types: np.ndarray
    pbc: np.ndarray
    seed: Optional[int] = None
    movable: Optional[np.ndarray] = None


class EventSearch:
    """Perform event searches with a pluggable strategy and keep the last results.

    The system, manager and loggers are given to each `execute` call, which sets
    `system` and `results` (one result per central atom, in request order).
    """

    def __init__(self, strategy: EventSearchStrategy) -> None:
        self._strategy = strategy
        self._cell: Optional[np.ndarray] = None
        self.system: Optional[System] = None
        self.results: Optional[list[Result[EventSearchOutput, ErrorInfo]]] = None

    def execute(
        self,
        central_atom_research_list: list[int],
        system: System,
        manager: Manager,
        loggers: LogKMC,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Execute an event search for each central atom in the central_atom_research_list list.

        It stores the results of the event searches in self.results

        Parameters
        ----------
        central_atom_research_list : list[int]
            list of central atom around which we will perform the event search.
        system : System
            The atomic system.
        manager : Manager
            The manager that runs the searches on the engines.
        loggers : LogKMC
            The KMC simulation loggers.
        rng : np.random.Generator
            The step's generator: each search gets one task seed drawn from
            it (:func:`pykmc.rng.draw_seed`), whatever the strategy.

        """
        cell = system.cell.copy()
        results = []
        loggers.info(
            "log",
            "\t :=> Searching {} reference events".format(
                len(central_atom_research_list)
            ),
        )
        # Seeds are drawn here, on rank 0 and in request order, so they do not
        # depend on how many workers run the searches or in which order they end,
        # and every strategy draws as many as pyKMC 1.0's pARTn search does.
        requests = [
            SearchRequest(
                central_atom=atom,
                positions=system.positions.copy(),
                cell=cell.copy(),
                types=system.types.copy(),
                pbc=np.array(system.pbc, dtype=bool),
                seed=draw_seed(rng),
                movable=self._strategy.movable_atoms(atom, system),
            )
            for atom in central_atom_research_list
        ]
        futures = self._strategy.submit(requests, manager)
        for f in futures:
            results.append(f.result())

            loggers.progress_bar(
                "progress", len(results), len(central_atom_research_list)
            )

        self.system = system
        self._cell = cell
        self.results = results

    @property
    def engine_extensions(self) -> list[type[EngineExtension]]:
        """Engine extensions the strategy needs, for the engine factory."""
        return self._strategy.engine_extensions

    @classmethod
    def create(cls, style: str, **kwargs: Any) -> "EventSearch":
        """Build an EventSearch around the strategy registered as `style`.

        ``kwargs`` go to the strategy's constructor.
        """
        return cls(strategy=EventSearchStrategy.create(style, **kwargs))

    def _center_event_positions(
        self, event_search_output: EventSearchOutput
    ) -> EventSearchOutput:
        """Translate positions of the events so that the atom that move the most during the event is at the center of the simulation box.

        It is used to that when we store positions in the reference table around the atom that move the most we don't have periodic bound problems.

        Parameters
        ----------
        event_search_output : EventSearchOutput
            The dataclass countaining the event search outputs.

        Returns
        -------
        EventSearchOutput
            The dataclass countaining the event search outputs with translated positions.

        """
        # Translate atoms so that the atom that moves the most is at the center of the cell at start event, prevent pbc problem with psr
        cell = self._cell
        ax, ay, az = cell[0][0], cell[1][1], cell[2][2]
        # displacement
        move_atom_idx = event_search_output.move1_atom_index
        dx, dy, dz = (
            ax / 2 - event_search_output.min1_positions[move_atom_idx][0],
            ay / 2 - event_search_output.min1_positions[move_atom_idx][1],
            az / 2 - event_search_output.min1_positions[move_atom_idx][2],
        )
        displacement = np.array([dx, dy, dz])
        event_search_output.min1_positions = translate(
            event_search_output.min1_positions, displacement, cell
        )
        event_search_output.saddle_positions = translate(
            event_search_output.saddle_positions, displacement, cell
        )
        event_search_output.min2_positions = translate(
            event_search_output.min2_positions, displacement, cell
        )
        event_search_output.cell = cell
        return event_search_output

    def get_successes_results(self) -> list[EventSearchOutput]:
        """Return a list of only successful event searches.

        Returns
        -------
        list[EventSearchOutput]
            List of successful event searches.

        """
        return [
            self._center_event_positions(e.ok_value())
            for e in self.results
            if e.is_ok()
        ]
