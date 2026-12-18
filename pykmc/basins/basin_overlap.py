"""Two live basins whose zones overlap: restart both, then merge or dissolve.

Engine-free. When two influence zones overlap, both draws die and each basin
restarts from one state sampled from its alpha(t) (:func:`restart_on_contact`,
the ``"sample"`` form of :func:`restart_basin`). The caller then builds the
merged basin's graph from those states, one centroid per defect, and
:func:`merge` explores it from one pool: ready within the ceiling, it forms
with one draw; past the ceiling it dissolves and its hops are ordinary events.
A dissolved pair stays ordinary until its zones separate; then
:func:`reform` forms each basin again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from pykmc.basins.chain_solver import ChainFactor
from pykmc.basins.live_basin import LiveBasin, Ordinary, Restart, restart_basin
from pykmc.basins.shared_pool import BasinGraph, Exploration, rounds, step

MERGE_RULE = "restart-sampled; merge-if-ready-within-ceiling; else-dissolve-until-apart"


def zones_overlap(a: LiveBasin | BasinGraph, b: LiveBasin | BasinGraph) -> bool:
    """Return whether the zones or footprints of `a` and `b` share an atom."""
    return not (a.footprint | a.zone).isdisjoint(b.footprint | b.zone)


def restart_on_contact(
    live: Sequence[tuple[LiveBasin, ChainFactor]],
    time: float,
    rng: np.random.Generator,
) -> tuple[Restart, ...]:
    """Return one restart per live basin in contact at `time`; every draw dies.

    Each `(basin, chain)` pair is a live basin and the chain in force since it
    formed. Each basin samples one state from its alpha(t) (``"sample"``
    form); its rebuild is the merge, so each :attr:`Restart.basin` is None and
    :attr:`Restart.state` indexes that basin's chain. Two basins must overlap.
    """
    if len(live) != 2:
        raise ValueError(f"contact needs exactly two live basins, got {len(live)}")
    if not zones_overlap(live[0][0], live[1][0]):
        raise ValueError("the two basins' zones do not overlap: no contact")
    return tuple(
        restart_basin(b, chain, time, lambda _: None, rng, "sample")
        for b, chain in live
    )


@dataclass(frozen=True)
class Merge:
    """The merged basin's exploration, and its basin or the ordinary events.

    `basin` is None when the merged basin dissolved; `ordinary` then holds its
    hops from the merged entry (every event of both defects) and is otherwise
    empty. `merge_rule` names the rule used.
    """

    exploration: Exploration
    basin: LiveBasin | None
    ordinary: list[Ordinary]
    merge_rule: str = MERGE_RULE


def merge(  # noqa: PLR0913 (the merged graph, the draw and the readiness rules)
    graph: BasinGraph,
    rng: np.random.Generator,
    time: float,
    *,
    workers: int,
    ceiling: int,
    energy_thr: float,
    d_exit: float,
    weights: Callable[[Exploration], np.ndarray] | None = None,
) -> Merge:
    """Explore the merged basin `graph` from one pool and form or dissolve it.

    Ready within `ceiling` transient states: one draw from its entry at `time`.
    Past the ceiling: dissolved, its hops from the entry are ordinary events.
    """
    *_, pool = rounds(
        [graph], workers=workers, ceiling=ceiling, energy_thr=energy_thr, d_exit=d_exit
    )
    live, ordinary = step(pool, rng, time, weights)
    return Merge(pool[0], live[0] if live else None, ordinary)


def reform(  # noqa: PLR0913 (the graphs, the draw and the readiness rules)
    graphs: Sequence[BasinGraph],
    rng: np.random.Generator,
    time: float,
    *,
    workers: int,
    ceiling: int,
    energy_thr: float,
    d_exit: float,
    weights: Callable[[Exploration], np.ndarray] | None = None,
) -> tuple[list[LiveBasin], list[Ordinary]] | None:
    """Form the basins of a dissolved pair again once their zones are apart.

    Returns None while two zones still overlap (the pair stays ordinary);
    otherwise explores every graph from one pool and returns the live basins
    and ordinary events of :func:`step` at `time`.
    """
    if any(zones_overlap(a, b) for a, b in combinations(graphs, 2)):
        return None
    *_, pool = rounds(
        graphs, workers=workers, ceiling=ceiling, energy_thr=energy_thr, d_exit=d_exit
    )
    return step(pool, rng, time, weights)
