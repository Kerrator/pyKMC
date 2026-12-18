"""Tests of pykmc.basins.shared_pool: triggered basins share one pool, step waits."""

import random

import numpy as np
import pytest

from pykmc.basins.live_basin import DRAW_ROUTES, Ordinary, run_basins
from pykmc.basins.shared_pool import BasinGraph, Hop, chain, rounds, step

RULES = {"ceiling": 64, "energy_thr": 0.5, "d_exit": 1.0}


def walker(spacing, atom, barrier=0.1):
    """Return a one-dimensional walker: site i at i * spacing a0, hop rate 1 each way."""
    return BasinGraph(
        0,
        lambda i: [Hop(i - 1, barrier, 1.0), Hop(i + 1, barrier, 1.0)],
        lambda i: (i * spacing,),
        frozenset({atom}),
        frozenset({atom, atom + 100}),
    )


def explore(graphs, workers):
    """Return the pool after its last round."""
    *_, pool = rounds(graphs, workers=workers, **RULES)
    return pool


@pytest.mark.parametrize(
    "spacing, barrier, n_side, reason, shift",
    [
        (0.4, 0.1, 2, "displacement", 1.2),  # walker A
        (0.15, 0.1, 6, "displacement", 1.05),  # walker B
        (0.5, 0.1, 1, "displacement", 1.0),  # a site at exactly 1 a0 is an exit
        (0.4, 0.5, 0, "barrier", 0.4),  # every hop at energy_thr
    ],
)
def test_ready_basin_holds_every_exit(spacing, barrier, n_side, reason, shift):
    """A ready basin's states are inside d_exit and every branch ends at an exit.

    Gap: no lint or ratchet explores a basin to readiness; the evidence walkers
    have no site at 1 a0 and no barrier exit.
    """
    (e,) = explore([walker(spacing, 1, barrier)], workers=2)
    assert e.status == "ready" and not e.frontier
    assert sorted(e.states) == list(range(-n_side, n_side + 1))
    out = n_side + 1
    assert {s: (x.reason, x.displacement) for s, x in e.exits.items()} == {
        -out: (reason, pytest.approx((-shift,), rel=1e-12)),
        out: (reason, pytest.approx((shift,), rel=1e-12)),
    }
    K, X = chain(e)
    assert K.sum() == pytest.approx(2 * (len(e.states) - 1))  # each edge both ways
    assert X.sum(axis=0) == pytest.approx([1.0, 1.0])  # one hop into each exit


@pytest.mark.parametrize(
    "workers, a_workers, b_workers, resolved",
    [
        (2, [1] * 5 + [0] * 4, [1] * 5 + [2] * 4, (5, 9)),
        (4, [1, 2, 2] + [0] * 4, [1] + [2] * 6, (3, 7)),  # B's frontier caps it at 2
        (1, [1] * 5 + [0] * 13, [0] * 5 + [1] * 13, (5, 18)),  # ties go to the first
    ],
)
def test_ready_basin_releases_its_workers(workers, a_workers, b_workers, resolved):
    """Each round the pool goes to the exploring basins; a ready basin gets none.

    Gap: no lint or ratchet runs the shared pool; the evidence uses two workers.
    """
    a, b = explore([walker(0.4, 1), walker(0.15, 2)], workers=workers)
    assert (a.workers, b.workers) == (a_workers, b_workers)
    assert (a.resolved_round, b.resolved_round) == resolved


@pytest.mark.parametrize("clock", ["queue", "rate"])
def test_step_waits_for_every_triggered_basin(clock):
    """No step while a basin explores; then each ready basin forms and fires once.

    Gap: no lint or ratchet runs a step gate; the evidence counts refusals only.
    """
    rng, refused = np.random.default_rng(3), []
    for pool in rounds([walker(0.4, 1), walker(0.15, 2)], workers=2, **RULES):
        try:
            live, ordinary = step(pool, rng)
        except ValueError as err:
            assert "still exploring" in str(err)
            refused.append(len(refused) + 1)
    assert refused == list(range(1, pool[1].resolved_round))
    assert [b.footprint for b in live] == [frozenset({1}), frozenset({2})]
    assert all(b.route in DRAW_ROUTES for b in live)  # each draw records its route
    assert ordinary == []
    random.seed(3)
    fired = run_basins(live, ordinary, clock=clock, rng=np.random.default_rng(0))
    assert sorted(f.basin.footprint for f in fired) == [{1}, {2}]
    assert {f.clock for f in fired} == {clock}


@pytest.mark.parametrize("clock", ["queue", "rate"])
def test_basin_past_ceiling_dissolves(clock):
    """A basin past the ceiling dissolves, its hops turn ordinary, the other fires.

    Gap: no lint or ratchet reaches the ceiling; the evidence uses one ceiling.
    """
    a, c = pool = explore([walker(0.4, 1), walker(0.01, 2)], workers=2)
    assert (a.status, c.status) == ("ready", "dissolved")
    assert (len(c.states), c.resolved_round, c.workers[-1]) == (64, 34, 2)
    with pytest.raises(ValueError, match="not ready"):
        chain(c)
    live, ordinary = step(pool, np.random.default_rng(4))
    assert [b.footprint for b in live] == [frozenset({1})]
    assert ordinary == [Ordinary(1.0, frozenset({2}))] * 2
    random.seed(4)
    (fired,) = run_basins(live, ordinary, clock=clock, rng=np.random.default_rng(0))
    assert (fired.basin, fired.clock) == (live[0], clock)
