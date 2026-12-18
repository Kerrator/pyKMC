"""Live basins held as one event each against ordinary events, with no engine.

The clock has no default. ``"queue"``: a basin fires at formed_at + tau,
ordinary events fire by BKL while they land before the earliest basin.
``"rate"``: each basin is a BKL row of rate 1 / tau. A basin not picked keeps
its draw. Events moving a footprint atom are that basin's own; an ordinary
event moving an influence-zone atom would end a draw and is refused, as are
two basins whose zones share an atom. Every basin records the sampler route
its draw took (`DRAW_ROUTES`); the mean-time fallback is refused.

A disturbed basin restarts from alpha(t) (:func:`restart_basin`): a zone event
in :func:`run_restarting`, or a replaced chain, both through the same call.
The restart's new draw goes through :func:`form_basin`, so it takes the
sampler's route choice from its start and records it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from pykmc.algorithms import rejection_free
from pykmc.basins.chain_solver import ChainFactor, FirstPassageSampler

Clock = Literal["queue", "rate"]
Form = Literal["sample", "keep", "entry"]
# Sampler routes a basin may be drawn by (chain_solver, "Sample"). "qsd" is
# the stiff route of #301, exact to SPECTRAL_RTOL under `queue`; under
# `rate` it is reported, not gated.
DRAW_ROUTES = ("spectral", "qsd", "walk")


@dataclass(frozen=True)
class LiveBasin:
    """A live basin: entry, formation time, one draw (an X column, tau), atoms.

    `route` is the sampler route the draw took (`DRAW_ROUTES`), empty for a
    basin not formed by :func:`form_basin`. `cacheable` is false for a basin
    truncated at the live cap: it fires, and it is not stored.
    """

    entry: int
    formed_at: float
    exit_state: int
    tau: float
    footprint: frozenset[int]
    zone: frozenset[int]
    start: tuple[float, ...] = ()  # alpha at formation; () is the entry
    route: str = ""
    cacheable: bool = True


@dataclass(frozen=True)
class Ordinary:
    """An ordinary event: its rate and the atoms it moves."""

    rate: float
    moved: frozenset[int]


@dataclass(frozen=True)
class Fired:
    """The basin that fired, when, after how many ordinary events, by which clock."""

    basin: LiveBasin
    time: float
    n_ordinary: int
    clock: Clock


def ordinary_rates(basin: LiveBasin, events: list[Ordinary]) -> list[float]:
    """Return the rates of the ordinary list: no moving atom in the footprint."""
    return _ordinary_rates([basin], events)


def _ordinary_rates(basins: list[LiveBasin], events: list[Ordinary]) -> list[float]:
    """Return the rates of the events with no moving atom in a live footprint.

    An event in one basin's footprint is that basin's own unless it also moves
    an atom of another live basin, whose draw it would end.
    """
    rates = []
    for event in events:
        hit = [b for b in basins if not event.moved.isdisjoint(b.footprint | b.zone)]
        if len(hit) == 1 and not event.moved.isdisjoint(hit[0].footprint):
            continue
        if not 0 < event.rate < np.inf:
            raise ValueError(f"ordinary rate {event.rate} is not finite positive")
        if hit:
            raise ValueError("an ordinary event in the influence zone ends the draw")
        rates.append(event.rate)
    return rates


def form_basin(
    sampler: FirstPassageSampler,
    rng: np.random.Generator,
    footprint: frozenset[int],
    zone: frozenset[int],
    formed_at: float = 0.0,
) -> LiveBasin:
    """Return a basin formed from its chain at `formed_at`, with its one draw.

    The draw records its route; a sampler on none of `DRAW_ROUTES`, or a
    spectral inversion that fell back, is refused.
    """
    if sampler.mode not in DRAW_ROUTES:
        raise ValueError(f"no exact basin draw: {sampler.reason}")
    taus, exits = sampler.sample(rng)
    if sampler.last_fallback:
        raise ValueError("no exact basin draw: the inversion fell back")
    return LiveBasin(
        sampler.entry,
        formed_at,
        int(exits[0]),
        float(taus[0]),
        footprint,
        zone,
        route=sampler.mode,
    )


def draw_live_basin(  # noqa: PLR0913 (the chain, the atoms and the cache flag)
    sampler: FirstPassageSampler,
    rng: np.random.Generator,
    footprint: frozenset[int],
    zone: frozenset[int],
    formed_at: float = 0.0,
    *,
    cacheable: bool = True,
) -> LiveBasin:
    """Return one draw. ``cacheable`` false marks a truncated basin live-only.

    The draw is :func:`form_basin`. A closed basin stays cacheable.

    Parameters
    ----------
    sampler : FirstPassageSampler
        The chain, already on a draw route.
    rng : numpy.random.Generator
        The draw's generator.
    footprint : frozenset of int
        Atoms that move inside the basin.
    zone : frozenset of int
        Footprint plus the influence zone.
    formed_at : float
        Formation time.
    cacheable : bool
        False when the frontier was absorbed at the live cap.

    Returns
    -------
    LiveBasin
        The draw. ``cacheable`` is the flag passed in.

    """
    basin = form_basin(sampler, rng, footprint, zone, formed_at)
    if cacheable:
        return basin
    return replace(basin, cacheable=False)


def run_basin(
    basin: LiveBasin,
    events: list[Ordinary],
    *,
    clock: Clock,
    rng: np.random.Generator,
) -> Fired:
    """Race the basin against recurring `events` and fire it.

    The BKL draws come from `rng`, which may be the Generator given to
    `form_basin`.
    """
    return run_basins([basin], events, clock=clock, rng=rng)[0]


def run_basins(
    basins: Sequence[LiveBasin],
    events: list[Ordinary],
    *,
    clock: Clock,
    rng: np.random.Generator,
    reset_to_entry: Callable[[LiveBasin, float], LiveBasin] | None = None,
) -> list[Fired]:
    """Race live basins against recurring `events` until each has fired once.

    The clock starts at the latest formation. The earliest fires: under
    ``"queue"`` the least formed_at + tau, under ``"rate"`` the BKL pick over
    the ordinary rows, then one 1 / tau row per live basin in input order. A
    fired basin is removed; the others keep their exit state and tau. Returns
    the firings in time order, `n_ordinary` counting the ordinary events since
    the previous firing.

    `reset_to_entry` is the biased B2 comparator, never the default: after each
    firing, every basin still live is replaced by ``reset_to_entry(basin,
    time)``, which must re-form it from its entry at that time (for example
    ``form_basin(sampler, rng, basin.footprint, basin.zone, time)``).
    """
    if clock not in ("queue", "rate"):
        raise ValueError(f"clock {clock!r} is not 'queue' or 'rate'")
    live = list(basins)
    _check_live(live)
    if not live:
        return []
    start = max(b.formed_at for b in live)
    due = [b.formed_at - start + b.tau for b in live]  # since start; queue only
    if clock == "queue" and min(due) < 0:
        raise ValueError("a basin fires before the latest basin formed")
    fired: list[Fired] = []
    elapsed, count, rates = 0.0, 0, _catalogue(live, events, clock)
    last = (0.0, start)  # elapsed and time at the previous firing
    while live:
        k, elapsed = _step(due, rates, len(live), clock, elapsed, rng)
        if k < 0:
            count += 1
            continue
        fired.append(Fired(live.pop(k), _time(start, elapsed, last), count, clock))
        del due[k]
        last, count = (elapsed, fired[-1].time), 0
        if reset_to_entry is not None:
            live = [_reset(reset_to_entry, b, last[1]) for b in live]
            due = [elapsed + b.tau for b in live]
        if live:
            rates = _catalogue(live, events, clock)
    return fired


def _step(
    due: list[float],
    rates: list[float],
    n_live: int,
    clock: Clock,
    elapsed: float,
    rng: np.random.Generator,
) -> tuple[int, float]:
    """Return the live basin that fires next (-1: an ordinary event) and when."""
    if clock == "rate":
        index, dt, _ = rejection_free(rates, rng=rng)
        return int(index) - (len(rates) - n_live), elapsed + dt
    k = int(np.argmin(due))
    if rates:
        _, dt, _ = rejection_free(rates, rng=rng)
        if elapsed + dt < due[k]:
            return -1, elapsed + dt
    return k, due[k]


def _check_live(live: list[LiveBasin]) -> None:
    """Refuse a bad draw, or two basins whose zones or footprints share an atom."""
    seen: frozenset[int] = frozenset()
    for basin in live:
        if not np.isfinite(basin.formed_at):
            raise ValueError(f"formed_at = {basin.formed_at} is not finite")
        if not 0 < basin.tau < np.inf:
            raise ValueError(f"basin draw tau = {basin.tau} is not finite positive")
        if not seen.isdisjoint(basin.footprint | basin.zone):
            raise ValueError("the zones or footprints of two live basins share an atom")
        seen |= basin.footprint | basin.zone


def _reset(
    reset_to_entry: Callable[[LiveBasin, float], LiveBasin],
    basin: LiveBasin,
    time: float,
) -> LiveBasin:
    """Return `basin` re-formed from its entry at `time` (the B2 comparator)."""
    new = reset_to_entry(basin, time)
    same = (new.entry, new.footprint, new.zone, new.formed_at)
    if same != (basin.entry, basin.footprint, basin.zone, time):
        raise ValueError("reset_to_entry must re-form the basin from its entry now")
    _check_live([new])
    return new


def _catalogue(
    live: list[LiveBasin], events: list[Ordinary], clock: Clock
) -> list[float]:
    """Return the BKL rows: the ordinary list, then a 1 / tau row per basin (rate)."""
    rates = _ordinary_rates(live, events)
    if not np.isfinite(np.sum(rates)):
        raise ValueError("the ordinary rates sum to infinity")
    if clock == "rate":
        n = len(rates)
        with np.errstate(divide="ignore", over="ignore"):
            rates += [1.0 / b.tau for b in live]
            total = float(np.sum(rates))
        if not np.isfinite(total):
            # a subnormal tau makes 1 / tau overflow; refused like the loop's
            # own non-finite clock, never handed to rejection_free
            raise ValueError(f"No finite clock: total rate {total} with the basin rows")
        # the largest random draw must still reach each basin row, which must
        # keep a width, with the prefix sums rejection_free builds
        top = (1.0 - 2.0**-53) * np.sum(rates)
        for j in range(n, len(rates)):
            below = np.sum(rates[:j])
            if not (top > below and np.sum(rates[: j + 1]) > below):
                raise ValueError("the basin row 1/tau cannot be selected")
    return rates


def _time(start: float, elapsed: float, last: tuple[float, float]) -> float:
    """Return start + elapsed, refusing a positive step that rounds away."""
    time = start + elapsed
    if not np.isfinite(time) or (elapsed > last[0] and time <= last[1]):
        raise ValueError(f"formed_at {start} + {elapsed} rounds away")
    return time


@dataclass(frozen=True)
class Restart:
    """A disturbed basin's replacement at `time`, `elapsed` after it formed.

    `alpha` is alpha(t) from the old chain, `state` the sampled state (None
    when alpha(t) was kept as the start), and `basin` the new basin, None when
    the state no longer meets the trigger. `form` is the form used;
    ``"entry"`` is the biased comparator and sets `comparator`.
    """

    time: float
    elapsed: float
    form: Form
    alpha: np.ndarray
    state: int | None
    basin: LiveBasin | None
    comparator: bool


def disturbs(basin: LiveBasin, event: Ordinary) -> bool:
    """Return whether `event` moves a zone atom and is not the basin's own."""
    own = not event.moved.isdisjoint(basin.footprint)
    return not own and not event.moved.isdisjoint(basin.zone)


def restart_basin(  # noqa: PLR0913 (the old chain, its rebuild and the form)
    basin: LiveBasin,
    old: ChainFactor,
    time: float,
    rebuild: Callable[[int | np.ndarray], FirstPassageSampler | None],
    rng: np.random.Generator,
    form: Form,
) -> Restart:
    """Return the replacement of `basin`, disturbed at `time`; its old draw is dropped.

    A zone event and a replaced chain both restart through here. alpha(t) =
    alpha0 exp(S dt) / (alpha0 exp(S dt) 1), dt = time - formed_at, alpha0 the
    basin's start, from the `old` chain (the one in force since formation),
    normalised by :meth:`ChainFactor.occupation`. ``"sample"`` draws one state
    x from it and calls ``rebuild(x)``. ``"keep"`` calls ``rebuild(alpha(t))``
    and, when that gives None (the rebuilt basin does not hold every weighted
    state), samples as ``"sample"``. ``"entry"`` is the biased comparator:
    ``rebuild(entry)``, no propagation. `rebuild` returns the sampler of the
    basin under the new environment from that start, or None when x no
    longer meets the trigger: then nothing is scheduled. The new basin forms
    at `time` with a new draw and keeps the footprint and zone.
    """
    if form not in ("sample", "keep", "entry"):
        raise ValueError(f"restart form {form!r} is not 'sample', 'keep' or 'entry'")
    alpha0 = np.array(basin.start) if basin.start else basin.entry
    elapsed = time - basin.formed_at
    alpha = old.occupation(alpha0, elapsed)  # refuses a negative or inf elapsed
    state, sampler, used = None, None, form
    if form == "entry":
        state = basin.entry
        sampler = rebuild(state)
    elif form == "keep":
        sampler = rebuild(alpha)
    if form == "sample" or (form == "keep" and sampler is None):
        used, state = "sample", old.draw_state(alpha0, elapsed, rng)
        sampler = rebuild(state)
    new = None
    if sampler is not None:
        start = alpha if state is None else np.eye(len(alpha))[state]
        if sampler.alpha.shape != start.shape or not np.allclose(
            sampler.alpha, start, rtol=0, atol=1e-12
        ):
            raise ValueError("rebuild must start the new basin from the restart")
        new = form_basin(sampler, rng, basin.footprint, basin.zone, time)
        kept = tuple(float(a) for a in alpha) if state is None else ()
        new = replace(new, entry=basin.entry if state is None else state, start=kept)
    return Restart(time, elapsed, used, alpha, state, new, used == "entry")


def run_restarting(
    basin: LiveBasin,
    events: list[Ordinary],
    *,
    clock: Clock,
    rng: np.random.Generator,
    on_disturb: Callable[[LiveBasin, float, Ordinary], tuple[Restart, list[Ordinary]]],
) -> tuple[Fired | None, list[Restart]]:
    """Race one basin against `events`, restarting it when a zone event fires.

    As :func:`run_basin`, except that an event moving a zone atom
    (:func:`disturbs`) is a row of the ordinary list. When it fires at time t,
    ``on_disturb(basin, t, event)`` returns the :class:`Restart` (from
    :func:`restart_basin`) and the events in force after it; the old draw is
    not used again. Returns the firing (None when a restart scheduled nothing)
    and the restarts in order. ``Fired.n_ordinary`` counts every ordinary
    event, disturbing or not.
    """
    if clock not in ("queue", "rate"):
        raise ValueError(f"clock {clock!r} is not 'queue' or 'rate'")
    _check_live([basin])
    restarts: list[Restart] = []
    start, elapsed, due, count = basin.formed_at, 0.0, basin.tau, 0
    last = (0.0, start)
    while True:
        rows = [e for e in events if e.moved.isdisjoint(basin.footprint)]
        # with the zone shrunk to the footprint, _catalogue's guards accept the
        # disturbing rows; rows keep their order, the 1 / tau row comes last
        rates = _catalogue([replace(basin, zone=basin.footprint)], rows, clock)
        index, dt = -1, 0.0
        if rates:
            i, dt, _ = rejection_free(rates, rng=rng)
            index = int(i) if int(i) < len(rows) else -1
        if clock == "queue" and not (index >= 0 and elapsed + dt < due):
            index, elapsed = -1, due  # the unused BKL increment is dropped
        else:
            elapsed += dt
        time = _time(start, elapsed, last)
        last = (elapsed, time)
        if index < 0:
            return Fired(basin, time, count, clock), restarts
        count += 1
        if not disturbs(basin, rows[index]):
            continue
        restart, events = on_disturb(basin, time, rows[index])
        new = restart.basin
        if restart.time != time or (new is not None and new.formed_at != time):
            raise ValueError("on_disturb must restart the basin at the event time")
        restarts.append(restart)
        if new is None:
            return None, restarts
        _check_live([new])
        basin, due = new, elapsed + new.tau
