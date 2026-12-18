"""Tests of pykmc.basins.live_basin: live basins held as one event, both clocks."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pykmc.basins.chain_solver import ChainFactor, FirstPassageSampler
from pykmc.basins.live_basin import (
    LiveBasin,
    Ordinary,
    form_basin,
    restart_basin,
    run_basin,
    run_basins,
    run_restarting,
)

FOOTPRINT, ZONE, ONES = frozenset({1}), frozenset({1, 2}), np.ones(3)
# The #325 toy: 0<->1 at 5, 1<->2 at 1, exit A from 0 at 0.2, exit B from 2 at 2.
K = np.array([[0.0, 5.0, 0.0], [5.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
X = np.array([[0.2, 0.0], [0.0, 0.0], [0.0, 2.0]])
# No draw route: flicker 1e10, a 1e3 exit from each state, no weights (the
# slowest mode misses each exit's mean time by 5e-8; 1e7 hops per walk).
PARTLY_STIFF = (np.array([[0.0, 1e10], [1e10, 0.0]]), np.diag([1e3, 1e3]), None)
# Three states, flicker 1e10 along a line, a 1e3 exit from each, no weights:
# no draw route from any start (1.3e7 hops per walk).
PARTLY_STIFF_3 = (
    np.array([[0.0, 1e10, 0.0], [1e10, 0.0, 1e10], [0.0, 1e10, 0.0]]),
    np.diag([1e3, 1e3, 1e3]),
)
# The #301 flicker chain: 1e12 each way, exit 1 from state 1 (stiff).
FLICKER = (np.array([[0.0, 1e12], [1e12, 0.0]]), np.array([[0.0], [1.0]]), ONES[:2])
EVENTS = [
    Ordinary(3.0, frozenset({1, 9})),  # in the footprint: the basin's own
    Ordinary(0.5, frozenset({5})),  # bystanders
    Ordinary(0.25, frozenset({6})),
]


@pytest.mark.parametrize(
    "clock, rows, picks, waits, n_ordinary, fires_at",
    [
        ("queue", [0.5, 0.25], [0, 1, 0, 1], [0.3] * 4, 3, 1.0),
        ("queue", [], [], [], 0, 1.0),
        ("rate", [0.5, 0.25], [0, 1, 2], [0.3] * 3, 2, 0.9),
        ("rate", [], [0], [0.5], 0, 0.5),
        ("rate", [], [0], [0.0], 0, 0.0),
    ],
)
def test_basin_keeps_one_draw_against_bystanders(
    monkeypatch, clock, rows, picks, waits, n_ordinary, fires_at
):
    """A basin's one draw, its catalogue row and the ordinary list hold until it fires.

    Gap: no lint or ratchet runs a live basin; sampled laws are evidence only.
    """
    sampler = FirstPassageSampler(K, X, 0, np.ones(3))
    taus, exits = sampler.sample(np.random.default_rng(7))
    basin = form_basin(sampler, np.random.default_rng(7), FOOTPRINT, ZONE, 10.0)
    joint = (basin.entry, basin.exit_state, basin.tau)
    assert joint == pytest.approx((sampler.entry, exits[0], taus[0]), rel=1e-12)
    events = EVENTS[: 1 + len(rows)]  # the footprint event, then the bystander rows
    rows = rows + ([1.0 / basin.tau] if clock == "rate" else [])
    cum, total = np.cumsum(rows), sum(rows)
    draws = iter(  # the real BKL picks row `i` after `wait` tau with these rows
        u
        for i, wait in zip(picks, waits, strict=True)
        for u in ((cum[i] - rows[i] / 2) / total, -np.expm1(-wait * basin.tau * total))
    )
    rng = SimpleNamespace(random=lambda: next(draws))
    fired = run_basin(basin, events, clock=clock, rng=rng)
    assert (fired.basin, fired.clock, fired.n_ordinary) == (basin, clock, n_ordinary)
    assert fired.time - 10.0 == pytest.approx(fires_at * basin.tau, rel=1e-9)


# Two basins formed at 10 whose zones share no atom; the earlier draw is listed last.
SLOW = LiveBasin(0, 10.0, 1, 2.0, frozenset({1}), frozenset({1, 2}))
FAST = LiveBasin(0, 10.0, 0, 1.0, frozenset({3}), frozenset({3, 4}))
JOINED = [0.5, 0.5]  # the bystander, then FAST's own event once FAST has fired
STEPS = {  # (BKL rows, row picked, time step) per call; FAST is due at 11, SLOW at 12
    "queue": [([0.5], 0, 0.6)] * 2 + [(JOINED, 1, 0.6)] * 2,
    "rate": [
        ([0.5, 0.5, 1.0], 0, 0.3),
        ([0.5, 0.5, 1.0], 2, 0.3),
        ([*JOINED, 0.5], 2, 0.3),
    ],
}


@pytest.mark.parametrize(
    "clock, reset_tau, steps, times, counts",
    [
        ("queue", None, STEPS["queue"], [11.0, 12.0], [1, 1]),
        ("queue", 0.5, STEPS["queue"][:3], [11.0, 11.5], [1, 0]),
        ("rate", None, STEPS["rate"], [10.6, 10.9], [1, 0]),
        (
            "rate",
            0.25,
            STEPS["rate"][:2] + [([*JOINED, 4.0], 2, 0.3)],
            [10.6, 10.9],
            [1, 0],
        ),
    ],
)
def test_basin_not_picked_keeps_its_draw(
    monkeypatch, clock, reset_tau, steps, times, counts
):
    """The earliest basin fires; the other keeps its exit, tau and 1/tau row.

    Gap: no lint or ratchet runs two live basins; the entry-state reset is the
    flagged comparator and redraws only at the first exit.
    """
    draws = iter(  # the real BKL picks row `i` after time step `dt` with these rows
        u
        for rows, i, dt in steps
        for u in (
            (np.cumsum(rows)[i] - rows[i] / 2) / sum(rows),
            -np.expm1(-dt * sum(rows)),
        )
    )
    rng = SimpleNamespace(random=lambda: next(draws))
    resets = []

    def reset(basin, time):
        resets.append((basin, time))
        return replace(basin, formed_at=time, tau=reset_tau)

    events = [*EVENTS[:2], Ordinary(0.5, frozenset({3}))]  # SLOW's, bystander, FAST's
    fired = run_basins(
        [SLOW, FAST],
        events,
        clock=clock,
        reset_to_entry=reset if reset_tau else None,
        rng=rng,
    )
    kept = (
        SLOW if reset_tau is None else replace(SLOW, formed_at=times[0], tau=reset_tau)
    )
    assert [f.basin for f in fired] == [FAST, kept]
    assert resets == ([] if reset_tau is None else [(SLOW, times[0])])
    assert [(f.clock, f.n_ordinary) for f in fired] == [(clock, n) for n in counts]
    assert [f.time for f in fired] == pytest.approx(times, rel=1e-9)


EARLY = replace(FAST, formed_at=0.0, tau=1e-9)  # fires before the toy basin


def _from_entry(basin, time):
    """Return `basin` re-formed at `time` from entry 1, not its own."""
    return replace(basin, entry=1, formed_at=time)


@pytest.mark.parametrize(
    "events, weights, clock, t0, reason, other",
    [
        ([Ordinary(0.5, frozenset({2}))], ONES, "queue", 0.0, "influence zone", None),
        ([Ordinary(0.5, frozenset({2}))], ONES, "rate", 0.0, "influence zone", None),
        ([Ordinary(2.0**80, frozenset({5}))], ONES, "rate", 0.0, "cannot be", None),
        ([Ordinary(np.inf, frozenset({5}))], ONES, "queue", 0.0, "not finite", None),
        (
            [Ordinary(1e308, frozenset({r})) for r in (5, 6)],
            ONES,
            "queue",
            0.0,
            "sum",
            None,
        ),
        (EVENTS, "partly_stiff", "queue", 0.0, "no exact basin draw", None),
        (EVENTS, ONES, "mfpt", 0.0, "is not 'queue' or 'rate'", None),
        ([], ONES, "rate", np.nan, "formed_at = nan", None),
        ([], ONES, "queue", 2.0**60, "rounds away", None),
        ([], ONES, "queue", 0.0, "share an atom", (replace(FAST, zone={2, 3}), None)),
        ([Ordinary(1, frozenset({1, 4}))], ONES, "queue", 0, "zone", (EARLY, None)),
        ([], ONES, "queue", 0.0, "fires before", (replace(FAST, formed_at=99), None)),
        ([], ONES, "rate", 0.0, "cannot be", (replace(FAST, tau=2.0**80), None)),
        ([], ONES, "rate", 0.0, "its entry", (replace(FAST, tau=1e9), _from_entry)),
    ],
)
def test_draw_that_would_not_hold_is_refused(events, weights, clock, t0, reason, other):
    """A zone event or overlap, a bad row, draw or reset, a lost step or no clock fails.

    Gap: the evidence toy has no zone event, disjoint zones and an exact draw.
    """
    chain = PARTLY_STIFF if isinstance(weights, str) else (K, X, weights)
    sampler = FirstPassageSampler(*chain[:2], 0, chain[2])
    with pytest.raises(ValueError, match=reason):
        basin = form_basin(sampler, np.random.default_rng(1), FOOTPRINT, ZONE, t0)
        if other is None:
            run_basin(basin, events, clock=clock, rng=np.random.default_rng(0))
        else:
            run_basins(
                [basin, other[0]],
                events,
                clock=clock,
                reset_to_entry=other[1],
                rng=np.random.default_rng(0),
            )


# #326: the first ordinary event swaps the exit rates (A 0.2 -> 2, B 2 -> 0.2).
X_SWAP = np.array([[2.0, 0.0], [0.0, 0.0], [0.0, 0.2]])
OLD = ChainFactor(K, X, np.zeros(3))
ALPHA_02 = (0.555516935493, 0.400551974106, 0.043931090402)  # alpha(0.2), #246
QSD = (0.429404749, 0.411957476, 0.158637775)


def _rebuild(calls, dissolve=()):
    """Return a rebuild under the swapped rates that records its starts."""

    def rebuild(start):
        calls.append(start)
        if np.ndim(start) == 0 and int(start) in dissolve:
            return None
        if np.ndim(start) == 1 and "keep" in dissolve:
            return None
        return FirstPassageSampler(K, X_SWAP, start, ONES)

    return rebuild


@pytest.mark.parametrize(
    "form, start, dt, alpha, dissolve, used, rebuilt_from",
    [
        ("sample", (), 0.2, ALPHA_02, (), "sample", "state"),
        ("keep", (), 0.2, ALPHA_02, (), "keep", "alpha"),
        ("keep", (), 0.2, ALPHA_02, ("keep",), "sample", "state"),
        ("entry", (), 0.2, ALPHA_02, (), "entry", "entry"),
        ("sample", (), 0.0, (1.0, 0.0, 0.0), (), "sample", "state"),
        ("sample", (), 2000.0, QSD, (), "sample", "state"),
        ("sample", (), 0.2, ALPHA_02, (0, 1, 2), "sample", None),
        ("keep", QSD, 0.2, QSD, (), "keep", "alpha"),
    ],
)
def test_disturbed_basin_restarts_from_alpha_t(
    form, start, dt, alpha, dissolve, used, rebuilt_from
):
    """A restart draws from alpha(t) of the old chain and alpha0, drops the old draw
    and forms a new basin at t under the new rates, or none off the trigger.

    Gap: no lint or ratchet disturbs a live basin; sampled laws are evidence only.
    """
    old = LiveBasin(0, 0.0, 1, 0.123, FOOTPRINT, ZONE, start)
    calls = []
    restart = restart_basin(
        old, OLD, dt, _rebuild(calls, dissolve), np.random.default_rng(3), form
    )
    np.testing.assert_allclose(restart.alpha, alpha, rtol=0, atol=1e-9)
    assert (restart.time, restart.elapsed) == (dt, dt)
    assert (restart.form, restart.comparator) == (used, used == "entry")
    replay = np.random.default_rng(3)  # the same draws, in order
    if used == "sample":
        u = replay.random()
        assert restart.state == np.searchsorted(np.cumsum(restart.alpha), u, "right")
    else:
        assert restart.state == (0 if used == "entry" else None)
    if rebuilt_from == "alpha":
        np.testing.assert_array_equal(calls[-1], restart.alpha)
    else:
        assert calls[-1] == restart.state
    if rebuilt_from is None:
        assert restart.basin is None
        return
    sampler = FirstPassageSampler(
        K, X_SWAP, restart.alpha if rebuilt_from == "alpha" else restart.state, ONES
    )
    taus, exits = sampler.sample(replay)
    new = restart.basin
    assert (new.formed_at, new.footprint, new.zone) == (dt, FOOTPRINT, ZONE)
    assert (new.exit_state, new.tau) == (exits[0], pytest.approx(taus[0], rel=1e-12))
    kept = rebuilt_from == "alpha"
    assert new.entry == (0 if kept else restart.state)
    if kept:
        np.testing.assert_array_equal(new.start, restart.alpha)
    else:
        assert new.start == ()


DISTURBER = Ordinary(0.5, frozenset({2}))  # moves a zone atom, not a footprint atom
BYSTANDER = Ordinary(0.25, frozenset({5}))


@pytest.mark.parametrize(
    "clock, steps, dissolve, fires_at",
    [  # (BKL rows, row picked, time step); the old draw is due at 11, the new tau 0.5
        (
            "queue",
            [([0.25, 0.5], 0, 0.2), ([0.25, 0.5], 1, 0.2), ([0.25], 0, 0.9)],
            (),
            10.9,
        ),
        (
            "rate",
            [
                ([0.25, 0.5, 1.0], 0, 0.2),
                ([0.25, 0.5, 1.0], 1, 0.2),
                ([0.25, 2.0], 1, 0.3),
            ],
            (),
            10.7,
        ),
        ("queue", [([0.25, 0.5], 1, 0.2)], (0, 1, 2), None),
        ("rate", [([0.25, 0.5, 1.0], 1, 0.2)], (0, 1, 2), None),
    ],
)
def test_zone_event_restarts_the_basin_and_bystanders_do_not(
    monkeypatch, clock, steps, dissolve, fires_at
):
    """Only a zone event ends the draw; the new draw fires, never the old one.

    Gap: no lint or ratchet runs a zone event against a live basin.
    """
    draws = iter(  # the real BKL picks row `i` after time step `dt` with these rows
        u
        for rows, i, dt in steps
        for u in (
            (np.cumsum(rows)[i] - rows[i] / 2) / sum(rows),
            -np.expm1(-dt * sum(rows)),
        )
    )
    rng = SimpleNamespace(random=lambda: next(draws))
    basin = LiveBasin(0, 10.0, 1, 1.0, FOOTPRINT, ZONE)
    seen = []

    def on_disturb(b, t, event):
        seen.append((b, event))
        rebuild = _rebuild([], dissolve)
        r = restart_basin(b, OLD, t, rebuild, np.random.default_rng(0), "sample")
        if r.basin is not None:  # a known new draw: tau 0.5
            r = replace(r, basin=replace(r.basin, tau=0.5))
        return r, [BYSTANDER]  # the disturber has fired; its own events go on

    events = [BYSTANDER, DISTURBER, EVENTS[0]]
    fired, restarts = run_restarting(
        basin, events, clock=clock, on_disturb=on_disturb, rng=rng
    )
    hit = 10.0 + sum(dt for _, _, dt in steps[: 1 if dissolve else 2])
    assert seen == [(basin, DISTURBER)]
    assert [r.time for r in restarts] == pytest.approx([hit], rel=1e-12)
    if dissolve:
        assert fired is None and restarts[0].basin is None
        return
    assert fired.basin is restarts[0].basin and fired.basin.tau == 0.5
    assert (fired.clock, fired.n_ordinary) == (clock, 2)
    assert fired.time == pytest.approx(fires_at, rel=1e-12)


@pytest.mark.parametrize(
    "time, form, rebuild, reason",
    [
        (10.2, "mfpt", None, "is not 'sample'"),
        (9.0, "sample", None, "not finite and non-negative"),
        (10.2, "keep", lambda s: FirstPassageSampler(K, X_SWAP, 0, ONES), "restart"),
        (10.2, "sample", lambda s: FirstPassageSampler(*PARTLY_STIFF_3, s), "exact"),
        (10.2, "keep", lambda s: FirstPassageSampler(*PARTLY_STIFF_3, s), "exact"),
    ],
)
def test_restart_that_would_not_hold_is_refused(time, form, rebuild, reason):
    """A bad form, a restart before formation, a rebuild from another start, or a
    rebuilt chain with no exact draw route (the fallback) fails.

    Gap: the evidence toy restarts only after formation, from the right start.
    """
    basin = LiveBasin(0, 10.0, 1, 1.0, FOOTPRINT, ZONE)
    with pytest.raises(ValueError, match=reason):
        restart_basin(basin, OLD, time, rebuild, np.random.default_rng(0), form)


def test_restart_at_another_time_is_refused(monkeypatch):
    """on_disturb must restart the basin at the zone event's time.

    Gap: the evidence toy restarts at the event time.
    """
    draws = iter([0.75, -np.expm1(-0.2 * 0.5)])
    rng = SimpleNamespace(random=lambda: next(draws))
    basin = LiveBasin(0, 10.0, 1, 1.0, FOOTPRINT, ZONE)

    def late(b, t, event):
        r = restart_basin(b, OLD, t, lambda s: None, np.random.default_rng(0), "sample")
        return replace(r, time=t + 1.0), []

    with pytest.raises(ValueError, match="event time"):
        run_restarting(basin, [DISTURBER], clock="queue", on_disturb=late, rng=rng)


@pytest.mark.parametrize("clock", ["queue", "rate"])
@pytest.mark.parametrize(
    "chain, route",
    [((K, X, ONES), "spectral"), ((K, X, None), "walk"), (FLICKER, "qsd")],
    ids=["spectral", "walk", "stiff"],
)
def test_draw_records_its_route(chain, route, clock):
    """A basin's draw records the sampler route it took, and the firing carries
    it under either clock (#301 "No silent fallback").

    Gap: before #301 only the spectral route formed a basin, so no route was
    recorded; nothing else marks a stiff or walked draw.
    """
    sampler = FirstPassageSampler(*chain[:2], 0, chain[2])
    basin = form_basin(sampler, np.random.default_rng(1), FOOTPRINT, ZONE)
    assert basin.route == sampler.mode == route and basin.tau > 0
    assert (
        run_basin(basin, EVENTS, clock=clock, rng=np.random.default_rng(0)).basin.route
        == route
    )


@pytest.mark.parametrize(
    "form, weights, route",
    [("sample", ONES, "spectral"), ("sample", None, "walk"), ("keep", None, "walk")],
)
def test_restart_draw_records_its_route(form, weights, route):
    """A restarted basin's new draw, from a sampled state or from alpha(t) kept,
    takes the sampler's route choice from that start and records it (#301).

    Gap: the restart rows rebuild only reversible chains, which draw spectrally.
    """
    old = LiveBasin(0, 0.0, 1, 0.123, FOOTPRINT, ZONE)
    rebuild = lambda start: FirstPassageSampler(K, X_SWAP, start, weights)  # noqa: E731
    restart = restart_basin(old, OLD, 0.2, rebuild, np.random.default_rng(3), form)
    assert restart.form == form and restart.basin.route == route
    assert restart.basin.tau > 0
