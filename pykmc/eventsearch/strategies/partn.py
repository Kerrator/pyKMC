"""pARTn event search strategy."""

from __future__ import annotations

from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Protocol

from .base import EventSearchStrategy

if TYPE_CHECKING:
    from ...manager import Manager
    from ..eventsearch import SearchRequest


class PartnSearchConfig(Protocol):
    """Run configuration, forwarded whole to the engine's `partn_search` op.

    The op also reads its `partn` section.
    """

    eventsearch: Any


class PartnStrategy(EventSearchStrategy):
    """Event search with pARTn, run by the engine's `partn_search` op."""

    name = "partn"

    def __init__(self, config: PartnSearchConfig) -> None:
        self.config = config

    def submit(self, requests: list[SearchRequest], manager: Manager) -> list[Future]:
        """Submit one `partn_search` op per request and return the futures in order.

        Each op gets the request's task seed as pARTn's ``zseed``. With the
        active volume on, it also receives the cell.
        """
        if self.config.eventsearch.active_volume:
            return [
                manager.submit(
                    "partn_search",
                    config=self.config,
                    central_atom_idx=request.central_atom,
                    positions=request.positions,
                    cell=request.cell,
                    types=request.types,
                    rmov=self.config.eventsearch.rmov,
                    rbuff=self.config.eventsearch.rbuff,
                    zseed=request.seed,
                )
                for request in requests
            ]
        return [
            manager.submit(
                "partn_search",
                config=self.config,
                central_atom_idx=request.central_atom,
                positions=request.positions,
                types=request.types,
                zseed=request.seed,
            )
            for request in requests
        ]
