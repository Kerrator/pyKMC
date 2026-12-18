"""Triggered basins explored from one worker pool, with no engine.

Each basin explores a given graph breadth first from its entry. A hop whose
barrier is at or over `energy_thr`, or whose target's centroid is at least
`d_exit` from the entry's, ends that branch at an exit. A merged basin of
several defects gives one centroid per defect: a target is a displacement exit
once any defect's centroid is at least `d_exit` from that defect's entry. A basin is ready once no
branch is open. A basin that would hold more than `ceiling` transient states
dissolves. Each round the pool's workers go to the basins still exploring, one
frontier state per worker; a ready or dissolved basin gets none. No step is taken
while a basin explores: `step` refuses, and otherwise forms each ready basin with
its one draw and hands a dissolved basin's hops to the ordinary list.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from pykmc.basins.chain_solver import FirstPassageSampler
from pykmc.basins.live_basin import LiveBasin, Ordinary, form_basin

Status = Literal["exploring", "ready", "dissolved"]


@dataclass(frozen=True)
class Hop:
    """One hop of the given graph: its target state, barrier and rate."""

    target: Hashable
    barrier: float
    rate: float


@dataclass(frozen=True)
class Exit:
    """An exit state, why it ends a branch, and its displacement from the entry."""

    state: Hashable
    reason: Literal["barrier", "displacement"]
    displacement: tuple[float, ...]


@dataclass(frozen=True)
class BasinGraph:
    """A triggered basin: entry, hops and centroid of a state, footprint, zone.

    `centroid` returns `defects` centroids end to end, one per defect.
    """

    entry: Hashable
    hops: Callable[[Hashable], Sequence[Hop]]
    centroid: Callable[[Hashable], Sequence[float]]
    footprint: frozenset[int]
    zone: frozenset[int]
    defects: int = 1


@dataclass
class Exploration:
    """One basin's exploration: states in visit order, exits, workers per round."""

    graph: BasinGraph
    states: list[Hashable]
    frontier: deque[Hashable]
    status: Status = "exploring"
    exits: dict[Hashable, Exit] = field(default_factory=dict)
    edges: list[tuple[Hashable, Hashable, float]] = field(default_factory=list)
    workers: list[int] = field(default_factory=list)
    resolved_round: int | None = None


def rounds(
    graphs: Sequence[BasinGraph],
    *,
    workers: int,
    ceiling: int,
    energy_thr: float,
    d_exit: float,
) -> Iterator[list[Exploration]]:
    """Explore `graphs` from one pool of `workers`; yield the pool after each round.

    Stops once no basin explores. Each round, the workers are allocated to the
    exploring basins first, then each expands one frontier state per worker.
    """
    if workers < 1 or ceiling < 1:
        raise ValueError(f"workers {workers} and ceiling {ceiling} must be >= 1")
    pool = [Exploration(g, [g.entry], deque([g.entry])) for g in graphs]
    n = 0
    while any(e.status == "exploring" for e in pool):
        n += 1
        open_ = [len(e.frontier) for e in pool if e.status == "exploring"]
        given = iter(allocate(open_, workers))
        for e in pool:
            w = next(given) if e.status == "exploring" else 0
            e.workers.append(w)
            for _ in range(w):
                _expand(e, e.frontier.popleft(), ceiling, energy_thr, d_exit)
                if e.status == "dissolved":
                    break
            if e.status == "exploring" and not e.frontier:
                e.status = "ready"
            if e.status != "exploring" and e.resolved_round is None:
                e.resolved_round = n
        yield pool


def allocate(frontiers: Sequence[int], workers: int) -> list[int]:
    """Return the workers per basin from a pool of `workers`.

    One worker at a time goes to the basin with the most frontier states left
    unassigned (the first on a tie), never more workers than frontier states.
    """
    given = [0] * len(frontiers)
    for _ in range(workers):
        left = [f - g for f, g in zip(frontiers, given, strict=True)]
        if not left or max(left) <= 0:
            break
        given[left.index(max(left))] += 1
    return given


def _expand(
    e: Exploration, state: Hashable, ceiling: int, energy_thr: float, d_exit: float
) -> None:
    """Expand one frontier state; dissolve `e` past the ceiling."""
    origin = np.asarray(e.graph.centroid(e.graph.entry), dtype=float)
    for hop in e.graph.hops(state):
        if not (np.isfinite(hop.barrier) and 0 < hop.rate < np.inf):
            raise ValueError(f"hop {hop} has no finite barrier and positive rate")
        e.edges.append((state, hop.target, hop.rate))
        if hop.target in e.exits or hop.target in e.states:
            continue
        shift = np.asarray(e.graph.centroid(hop.target), dtype=float) - origin
        moved = np.linalg.norm(shift.reshape(e.graph.defects, -1), axis=1).max()
        if hop.barrier >= energy_thr:
            e.exits[hop.target] = Exit(hop.target, "barrier", tuple(map(float, shift)))
        elif moved >= d_exit:
            e.exits[hop.target] = Exit(
                hop.target, "displacement", tuple(map(float, shift))
            )
        elif len(e.states) >= ceiling:
            e.status, e.frontier = "dissolved", deque()
            return
        else:
            e.states.append(hop.target)
            e.frontier.append(hop.target)


def chain(e: Exploration) -> tuple[np.ndarray, np.ndarray]:
    """Return K (transient to transient) and X (transient to exit) of a ready basin.

    Columns of X follow the order the exits were found; row 0 is the entry.
    """
    if e.status != "ready":
        raise ValueError(f"basin is {e.status}, not ready")
    row = {s: i for i, s in enumerate(e.states)}
    col = {s: j for j, s in enumerate(e.exits)}
    K = np.zeros((len(row), len(row)))
    X = np.zeros((len(row), len(col)))
    for source, target, rate in e.edges:
        if target in row:
            K[row[source], row[target]] += rate
        else:
            X[row[source], col[target]] += rate
    return K, X


def step(
    pool: Sequence[Exploration],
    rng: np.random.Generator,
    formed_at: float = 0.0,
    weights: Callable[[Exploration], np.ndarray] | None = None,
) -> tuple[list[LiveBasin], list[Ordinary]]:
    """Return the live basins and the ordinary events the step races.

    Refused while a basin explores. A ready basin is formed with one draw from
    its entry (reversible `weights` of its states; equal by default). A dissolved
    basin's hops from its entry join the ordinary list, moving its footprint.
    """
    if any(e.status == "exploring" for e in pool):
        raise ValueError("a triggered basin is still exploring: the step waits")
    live, ordinary = [], []
    for e in pool:
        g = e.graph
        if e.status == "dissolved":
            ordinary += [Ordinary(h.rate, g.footprint) for h in g.hops(g.entry)]
            continue
        K, X = chain(e)
        w = np.ones(len(e.states)) if weights is None else weights(e)
        sampler = FirstPassageSampler(K, X, 0, w)
        live.append(form_basin(sampler, rng, g.footprint, g.zone, formed_at))
    return live, ordinary
