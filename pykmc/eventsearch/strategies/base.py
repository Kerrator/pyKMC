"""Base class for event search strategies."""

from __future__ import annotations

from abc import abstractmethod
from concurrent.futures import Future
from typing import TYPE_CHECKING, ClassVar, Optional

import numpy as np

from pykmc._core import Registrable

if TYPE_CHECKING:
    from ...engine import EngineExtension
    from ...manager import Manager
    from ...system import System
    from ..eventsearch import SearchRequest


class EventSearchStrategy(Registrable, root=True):
    """Base class for event search methods.

    A strategy is built from its config alone and turns search requests into
    engine jobs. With `uses_seed` set, the facade draws one seed per request on
    rank 0, in request order, from the run-wide stream `[Control] seed` seeds.
    """

    uses_seed: ClassVar[bool] = False

    @property
    def engine_extensions(self) -> list[type[EngineExtension]]:
        """Engine extensions the strategy's operations need on every engine."""
        return []

    def movable_atoms(self, central_atom: int, system: System) -> Optional[np.ndarray]:
        """Return the indices of the atoms a search may move, or None.

        None leaves the choice to the backend.
        """

    @abstractmethod
    def submit(self, requests: list[SearchRequest], manager: Manager) -> list[Future]:
        """Submit one search per request and return one future per request, in order.

        Each future resolves to a `Result[EventSearchOutput, ErrorInfo]`.
        """
