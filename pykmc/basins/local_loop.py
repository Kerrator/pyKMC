"""Local basins in the KMC loop: the ``[Experimental] local_basins`` hooks.

A ready basin is drawn once and held as one live event beside the ordinary
catalogue (``[Basin] one_event_placeholder``). The earliest live basin or
ordinary event fires; a second, separable defect holds its own basin. The same
hooks run the chain lookup of ``style = chain_detect_placeholder``, publish a
closed basin as ``superbasin-entry/1`` (``d_exit``) and log the whole-defect
volume. :mod:`pykmc.experimental` installs :class:`LocalBasinLoop` only when the
key is true; :mod:`pykmc.kmc` sees it as generic step hooks.

:class:`LocalBasinLoop` keeps only the basin state. Every other attribute it
reads (system, tables, manager, loggers, configuration) is the attached
:class:`~pykmc.kmc.KMC` object's, and the total energy it writes goes back to
that object.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd

from pykmc import ActiveEventTable
from pykmc.algorithms import rejection_free
from pykmc.basins import BasinsGenericEvents
from pykmc.basins.chain_detect import ChainDetector
from pykmc.basins.chain_solver import FirstPassageSampler, write_entry
from pykmc.basins.closed_export import ExportRefused
from pykmc.basins.defect_volume import (
    centre_components,
    influence_zone_ids,
    union_atom_ids,
)
from pykmc.basins.live_basin import (
    Clock,
    LiveBasin,
    Ordinary,
    _catalogue,
    _check_live,
    draw_live_basin,
)
from pykmc.basins.truncated import UNCACHEABLE, chain_is_cacheable
from pykmc.refinement import is_adaptive_cache
from pykmc.result import Err, ErrorInfo, ErrorType, EventRefinementOutput, Result
from pykmc.step_hooks import StepHooks
from pykmc.utils import per_atom_displacement

if TYPE_CHECKING:
    from pykmc.adaptive_cache import CheckedLanding
    from pykmc.kmc import KMC


def _publish_closed_basin(
    basin: BasinsGenericEvents, step: int, loggers: object, viable: bool
) -> None:
    """Write a closed basin's entry, or log why it was not written.

    A truncated basin is live-only: it is not written. A dissolved basin is
    an error and is not written either.

    Parameters
    ----------
    basin : BasinsGenericEvents
        The basin just prepared or executed.
    step : int
        KMC step number, used in the file name.
    loggers : object
        Run loggers. ``info`` writes one line.
    viable : bool
        True once the step has a usable exit or has registered a live draw.

    """
    if basin.truncated or not chain_is_cacheable({"cacheable": basin.cacheable}):
        basin.export_refusal = basin.export_refusal or UNCACHEABLE
    elif basin.dissolved:
        basin.export_refusal = "dissolved at the ceiling"
    elif not viable:
        basin.export_refusal = basin.export_refusal or "no viable basin draw"
    elif not basin.was_capped:
        if basin._exit_excluded_states:
            basin.export_refusal = "the basin has excluded exits"
        elif basin._deferred_states:
            basin.export_refusal = "the basin has a deferred frontier"
        else:
            try:
                basin.closed_entry = basin.to_superbasin_entry(step)
            except ExportRefused as exc:
                basin.export_refusal = str(exc)
    refusal = f" refusal {basin.export_refusal}" if basin.export_refusal else ""
    loggers.info("log", "\t :=> Basin closed-export: " + basin.exit_counts() + refusal)
    if basin.shells:
        Path(f"basin-shells-{step}.json").write_text(
            json.dumps(basin.shells, indent=1) + "\n"
        )
    if basin.closed_entry is not None:
        write_entry(basin.closed_entry, f"superbasin-entry-{step}")
        loggers.info("log", f"\t :=> Wrote superbasin-entry-{step}.")


@dataclass(frozen=True)
class CatalogueChoice:
    """One step of the clock switch: an ordinary row, or one live basin."""

    fires_basin: bool
    index: int
    delta_t: float
    time: float
    ktot: float
    basin_index: int = -1


@dataclass
class LiveOneEvent:
    """One ready basin and the exit move applied when that basin fires."""

    basin: LiveBasin
    central_atom: int
    saddle_positions: np.ndarray
    final_positions: np.ndarray
    neighbors: np.ndarray
    energy_barrier: float
    num_reference_event: int
    hops: float
    from_positions: np.ndarray
    outer_atoms: np.ndarray | None = None
    outer_saddle_displacements: np.ndarray | None = None
    reference_key: tuple | None = None
    # The endpoints checked when a warm adaptive start refined this exit.
    checked_landing: CheckedLanding | None = None


def chain_rates(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return K, X and absorbing state ids from a basin connectivity table.

    Transient states are the source ids. A target that is not a source is
    absorbing. Columns of X follow those absorbing ids in ascending order.
    """
    sources = {int(s) for s in frame["state"]}
    targets = {int(s) for s in frame["state_connexion"]}
    transient = sorted(sources)
    absorbing = sorted(targets - sources)
    row = {state: i for i, state in enumerate(transient)}
    col = {state: j for j, state in enumerate(absorbing)}
    rates_k = np.zeros((len(transient), len(transient)))
    rates_x = np.zeros((len(transient), len(absorbing)))
    for state, target, rate in zip(
        frame["state"], frame["state_connexion"], frame["k_forward"], strict=True
    ):
        i = row[int(state)]
        j = int(target)
        if j in col:
            rates_x[i, col[j]] += float(rate)
        else:
            rates_k[i, row[j]] += float(rate)
    return rates_k, rates_x, absorbing


# A destination id, or a specific saddle key (from, to, atom, event,
# symmetry) and the barrier from that row when a landing is shared.
_LiveExit = int | tuple[tuple[int, int, int, int, int], float]


def _live_exit_rates(
    explorer: BasinsGenericEvents,
) -> tuple[np.ndarray, np.ndarray, list[_LiveExit]]:
    """Resolve one absorbing column per incoming saddle for a live draw.

    The conditional distribution of the source depends on the sampled
    exit time. Drawing a destination then picking its creating row would
    lose that dependence. Keep the first column for each destination in
    the usual order and append the other channels without copying states.
    """
    frame = explorer.connectivity_table.df
    rates_k, rates_x, absorbing = chain_rates(frame)
    excluded = explorer._exit_excluded_states
    saddles = explorer.absorbing_saddle_positions
    excluded.update(set(absorbing) - {key[1] for key in saddles})
    blocked = [j for j, state in enumerate(absorbing) if state in excluded]
    rates_x[:, blocked] = 0.0
    if not np.any(rates_x > 0):
        raise ValueError("the basin has no viable exit")
    # Without volume identity a permutation of identical atoms can count as
    # the same minimum. Keep the original geometry selection on that path.
    if explorer.config.basin.d_exit is None:
        return rates_k, rates_x, list(absorbing)
    exits = frame[frame["state_connexion"].isin(absorbing)].sort_values(
        "state_connexion", kind="stable"
    )
    additional = exits["state_connexion"].duplicated()
    if not additional.any():
        return rates_k, rates_x, list(absorbing)
    exits = pd.concat([exits[~additional], exits[additional]])
    source_index = {s: i for i, s in enumerate(sorted(set(frame["state"])))}
    channels: list[_LiveExit] = []
    rates_x = np.zeros((len(rates_k), len(exits)))
    for col, row in enumerate(exits.itertuples()):
        key = explorer._saddle_key(
            row.state,
            row.state_connexion,
            row.central_atom,
            row.event_connexion,
            row.sym,
        )
        channels.append((key, float(row.dE_forward)))
        if row.state_connexion in excluded:
            continue
        if row.k_forward > 0 and saddles.get(key) is None:
            raise ValueError("a live exit channel has no saddle")
        rates_x[source_index[row.state], col] = row.k_forward
    return rates_k, rates_x, channels


def _live_exit_sampler(
    explorer: BasinsGenericEvents,
) -> tuple[FirstPassageSampler, list[_LiveExit]]:
    """Resolve the frontier before drawing the live exit and its time.

    Materialization redirects every row into a return or a duplicate in the
    connectivity table. Reading K and X afterwards keeps all internal rates,
    even for a return that the original draw would never have picked.
    Excluded exits keep their diagnostic rows and column numbers but supply
    no rate to the live chain.
    """
    excluded = explorer._exit_excluded_states
    deferred = sorted(explorer._deferred_states - excluded)
    merged = False
    for state in deferred:
        result = explorer._materialize_exit_state(state)
        explorer._n_reconstruction_attempts += 1
        if not result.is_ok():
            explorer._mark_failed_absorbing(state, result.err_value())
        elif result.ok_value() != state:
            merged = True
    if merged:
        rows = explorer.connectivity_table.df
        rows["transient"] = rows["state_connexion"].isin(rows["state"])
        explorer.collapse_duplicate_rows()
    if deferred:
        budget = explorer._check_failure_budget()
        if not budget.is_ok():
            raise ValueError(budget.err_value().message)
    rates_k, rates_x, channels = _live_exit_rates(explorer)
    return FirstPassageSampler(rates_k, rates_x, 0, np.ones(len(rates_k))), channels


def hold_basin(  # noqa: PLR0913 (the chain, the entry and the cache flag)
    sampler: FirstPassageSampler,
    rng: np.random.Generator,
    atoms: tuple[frozenset[int], frozenset[int]],
    now: float,
    discarded: tuple[float, np.ndarray],
    *,
    cacheable: bool = True,
) -> tuple[LiveBasin, float, np.ndarray]:
    """Draw one basin at `now` and return that time with the entry positions.

    `discarded` is the step's BKL increment and the positions at detection.
    The increment is not added: the basin forms at the current time, and the
    atoms stay at the entry. ``cacheable`` false marks a truncated basin.

    Parameters
    ----------
    sampler : FirstPassageSampler
        The chain.
    rng : numpy.random.Generator
        The draw.
    atoms : tuple of frozenset of int
        Footprint and influence zone.
    now : float
        Formation time, ps.
    discarded : tuple of float and ndarray
        The step's BKL increment and the entry positions.
    cacheable : bool
        False when the frontier was absorbed at the live cap.

    Returns
    -------
    tuple
        The basin, the formation time and a copy of the entry positions.

    """
    bkl_dt, positions = discarded
    if not np.isfinite(bkl_dt):
        raise ValueError("the discarded BKL increment is not finite")
    footprint, zone = atoms
    basin = draw_live_basin(sampler, rng, footprint, zone, now, cacheable=cacheable)
    return basin, now, np.array(positions, copy=True)


def _finite_rate_clock(
    clock: Clock, delta_t: float, ktot: float
) -> tuple[float, float]:
    """Return the BKL increment and total, refusing a non-finite rate clock.

    Under ``rate`` the increment advances the KMC clock, so an infinite wait
    or total is refused as the loop refuses its own. Under ``queue`` an
    unbounded ordinary wait only means the basin fires first.
    """
    step, total = float(delta_t), float(ktot)
    if clock == "rate" and not (np.isfinite(total) and total > 0 and np.isfinite(step)):
        raise ValueError(f"No finite clock: total rate {total}, time increment {step}.")
    return step, total


def compete_one_event(
    basin: LiveBasin,
    events: list[Ordinary],
    clock: Clock,
    now: float,
) -> CatalogueChoice:
    """Race one live basin against `events` for one step.

    An event that moves a footprint atom is not in the catalogue. The zone
    used for the catalogue is the footprint, so a zone-only event stays
    ordinary. Under ``rate`` the basin row is 1/tau and the clock advances by
    the BKL increment. Under ``queue`` the basin fires at formed_at + tau
    when that time is earlier, and the ordinary increment is not added.
    """
    if clock not in ("rate", "queue"):
        raise ValueError(f"clock {clock!r} is not 'rate' or 'queue'")
    kept_at = [
        i for i, event in enumerate(events) if event.moved.isdisjoint(basin.footprint)
    ]
    kept = [events[i] for i in kept_at]
    rates = _catalogue([replace(basin, zone=basin.footprint)], kept, clock)
    due = basin.formed_at + basin.tau
    if clock == "queue" and not kept:
        return CatalogueChoice(True, -1, due - now, due, 0.0)
    index, delta_t, ktot = rejection_free(rates)
    step, total = _finite_rate_clock(clock, delta_t, ktot)
    if clock == "rate" and int(index) >= len(kept):
        return CatalogueChoice(True, -1, step, now + step, total)
    if clock == "rate" or now + step < due:
        return CatalogueChoice(False, kept_at[int(index)], step, now + step, total)
    return CatalogueChoice(True, -1, due - now, due, total)


def split_defect_zones(  # noqa: PLR0913 (the cell, the centres and the two radii)
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
    centres: np.ndarray,
    radius: float,
    cutoff: float,
) -> tuple[tuple[frozenset[int], frozenset[int]], ...]:
    """Return each defect's volume and influence zone, or refuse an overlap.

    The volume is the union of spheres of `radius` about that defect's
    centres. The zone is the volume plus `cutoff`. Defects whose zones share
    an atom are not separable.
    """
    if not np.isfinite(radius) or radius < 0:
        raise ValueError(f"union radius {radius} is not finite and non-negative")
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError(f"zone cutoff {cutoff} is not finite and non-negative")
    seen: frozenset[int] = frozenset()
    defects: list[tuple[frozenset[int], frozenset[int]]] = []
    for component in centre_components(positions, cell, pbc, centres, radius):
        centres_i = np.array(sorted(component), dtype=int)
        volume = frozenset(
            int(i) for i in union_atom_ids(positions, cell, pbc, centres_i, radius)
        )
        zone = frozenset(
            int(i)
            for i in influence_zone_ids(
                positions, cell, pbc, np.array(sorted(volume), dtype=int), cutoff
            )
        )
        if not seen.isdisjoint(zone):
            raise ValueError("the defects are not separable")
        seen |= zone
        defects.append((volume, zone))
    return tuple(defects)


def event_touches_another_zone(basins: list[LiveBasin], event: Ordinary) -> bool:
    """Return whether `event` touches a live zone it does not belong to.

    With one basin this is false, so a zone-only event stays ordinary. With
    more than one, an event that meets a live zone other than the single
    basin whose footprint it moves is true.
    """
    if len(basins) < 2:
        return False
    hit = [b for b in basins if not event.moved.isdisjoint(b.footprint | b.zone)]
    own = len(hit) == 1 and not event.moved.isdisjoint(hit[0].footprint)
    return bool(hit) and not own


def _own_event(basins: list[LiveBasin], event: Ordinary) -> bool:
    """Return whether `event` moves exactly one live footprint and no other zone."""
    hit = [b for b in basins if not event.moved.isdisjoint(b.footprint | b.zone)]
    return len(hit) == 1 and not event.moved.isdisjoint(hit[0].footprint)


def compete_basins(
    basins: list[LiveBasin],
    events: list[Ordinary],
    clock: Clock,
    now: float,
) -> CatalogueChoice:
    """Race the live basins against `events` for one step.

    The earliest fires. The others are left unchanged. An event that moves
    exactly one footprint, and no other live zone, is that basin's own and is
    not a row. One basin delegates to :func:`compete_one_event`. With more
    than one, an event that touches another live zone is refused.
    """
    if len(basins) == 1:
        choice = compete_one_event(basins[0], events, clock, now)
        fired = 0 if choice.fires_basin else -1
        return replace(choice, basin_index=fired)
    if not basins:
        raise ValueError("no live basin")
    if clock not in ("queue", "rate"):
        raise ValueError(f"clock {clock!r} is not 'queue' or 'rate'")
    _check_live(basins)
    for event in events:
        if event_touches_another_zone(basins, event):
            raise ValueError("an ordinary event in the influence zone ends the draw")
    kept_at = [i for i, event in enumerate(events) if not _own_event(basins, event)]
    kept = [events[i] for i in kept_at]
    due_at = [basin.formed_at + basin.tau for basin in basins]
    earliest = int(np.argmin(due_at))
    due = due_at[earliest]
    if clock == "queue" and not kept:
        return CatalogueChoice(True, -1, due - now, due, 0.0, earliest)
    rates = _catalogue(basins, kept, clock)
    index, delta_t, ktot = rejection_free(rates)
    step, total = _finite_rate_clock(clock, delta_t, ktot)
    if clock == "rate" and int(index) >= len(kept):
        return CatalogueChoice(
            True, -1, step, now + step, total, int(index) - len(kept)
        )
    if clock == "rate" or now + step < due:
        return CatalogueChoice(False, kept_at[int(index)], step, now + step, total, -1)
    return CatalogueChoice(True, -1, due - now, due, total, earliest)


def keep_other_draws(live: list[LiveOneEvent], new: LiveOneEvent) -> list[LiveOneEvent]:
    """Return `live` plus `new`. A shared zone atom is refused.

    Basins already in `live` are the same objects, with the same exit and tau.
    """
    _check_live([*(item.basin for item in live), new.basin])
    return [*live, new]


# result, delta_t (ps), ktot, selected index, failed reference ids, failed environments
_StepPick = tuple[Result, float, float, int, list, list]


def _same_link(old: object, new: object) -> bool:
    """Return whether a reverse link is unchanged, an absent link included."""
    if pd.isna(old) and pd.isna(new):
        return True
    return old == new


def restore_failed_exit(
    positions: np.ndarray,
    time: float,
    energy: float,
    clock: Clock,
) -> tuple[np.ndarray, float, float, Clock]:
    """Return the positions, time and energy from before a failed basin exit."""
    if clock not in ("rate", "queue"):
        raise ValueError(f"clock {clock!r} is not 'rate' or 'queue'")
    return np.array(positions, copy=True), float(time), float(energy), clock


class LocalBasinLoop(StepHooks):
    """Hold ready basins as live events and run the local-basin step options."""

    def __init__(self, kmc: Optional[KMC] = None) -> None:
        if kmc is not None:
            self.attach(kmc)
        # Built in setup() if [Basin] style = chain_detect_placeholder (detect only).
        self.chain_detector: ChainDetector | None = None
        # Live basins held across steps when one_event_placeholder is on.
        self._lives: list[LiveOneEvent] = []
        self._basin_stop: str | None = None
        self._exit_applied = False
        self._basin_rng: np.random.Generator | None = None
        self._now_ps: float | None = None
        self._one_event_trigger: int | None = None
        self._one_event_atom: int | None = None

    def __getattr__(self, name: str) -> Any:
        """Read any attribute this loop does not hold from the attached KMC."""
        if name == "kmc":
            raise AttributeError(name)
        return getattr(self.kmc, name)

    @property
    def total_energy(self) -> float:
        """The attached KMC's total energy."""
        return self.kmc.total_energy

    @total_energy.setter
    def total_energy(self, value: float) -> None:
        self.kmc.total_energy = value

    # -- StepHooks ---------------------------------------------------------

    def setup(self) -> None:
        """Build the chain detector once the cell is known."""
        if (
            self.config.control.basin
            and self.config.basin is not None
            and self.config.basin.style == "chain_detect_placeholder"
        ):
            self.chain_detector = ChainDetector.from_config(
                self.config.basin, self.system.cell, self.system.pbc, self.loggers
            )

    def before_selection(self, total_time: float) -> None:
        """Keep the clock (ps) a live basin is raced against."""
        if self._lives:
            self._now_ps = total_time * 10**12

    def select(self, active_table: ActiveEventTable) -> Optional[tuple]:
        """Race the live basins against the catalogue, when any is held."""
        if self._lives:
            return self._reconstruction_with_live_basin(active_table)
        return None

    def stopped(self) -> bool:
        """End the run after a refused basin step."""
        return self._basins_stopped()

    def purge(self, removed_refs: set[int]) -> None:
        """Drop chain-lookup state tied to removed references."""
        if self.chain_detector is not None:
            self.chain_detector.purge(removed_refs)

    def basin_detection_allowed(self) -> bool:
        """Detect no basin after a fired exit, or beside a live basin without one-event."""
        return not self._exit_applied and (not self._lives or self._one_event_on())

    def basin_step(
        self,
        step: int,
        total_time: float,
        delta_t: float,
        selected: tuple,
        triggered: bool,
    ) -> Optional[float]:
        """Finish a step whose live basin fired, or hold a newly triggered basin."""
        if self._exit_applied:
            # The live basin already fired inside reconstruction.
            self._exit_applied = False
            return delta_t
        if triggered and self._one_event_on():
            return self._form_one_event_step(step, total_time, delta_t, selected)
        return None

    def basin_observed(
        self, step: int, row: pd.Series, result_reconstruction: Result
    ) -> None:
        """Look the triggering event up in the stored chains (log only)."""
        if self.chain_detector is not None:
            self.chain_detector.observe(
                step,
                int(row["num_reference_event"]),
                int(row["atom_index"]),
                result_reconstruction.ok_value().min1_positions,
                self.system.types,
                self.config.rateconstant.T,
                self.refine_seeds,
                self.reference_table.table,
            )

    def basin_built(self, basin: BasinsGenericEvents, row: pd.Series) -> None:
        """Name the trigger for the displacement exit."""
        if self.config.basin.d_exit is not None:
            basin.trigger_idx = int(row["num_reference_event"])
            basin.trigger_atom = int(row["atom_index"])

    def basin_executed(
        self, basin: BasinsGenericEvents, step: int, result: Result
    ) -> None:
        """Publish a closed basin and log its volume."""
        if self.config.basin.d_exit is not None:
            _publish_closed_basin(basin, step, self.loggers, result.is_ok())
        self._log_basin_volume(basin, result.is_ok())

    def basin_saved(self, basin: BasinsGenericEvents, step: int) -> None:
        """Save the basin's states beside its connectivity table."""
        basin.save_states("basin_states_" + str(step) + ".npz")

    # -- Live basins -------------------------------------------------------

    def _one_event_on(self) -> bool:
        """Return whether this run holds a ready basin as one event."""
        basin = self.config.basin
        return basin is not None and bool(basin.one_event_placeholder)

    def _one_event_clock(self) -> Clock:
        """Return the named clock, or refuse when the option is on without one."""
        basin = self.config.basin
        clock = None if basin is None else basin.one_event_clock_placeholder
        if clock is None:
            raise ValueError(
                "one_event_placeholder needs one_event_clock_placeholder "
                "('rate' or 'queue'); it has no default"
            )
        return clock

    def _landing_error(
        self,
        result: Result,
        shell: set[int],
        prior: np.ndarray,
        contact: str,
    ) -> str | None:
        """Check both minima before moving the cell or consuming a held exit.

        An ordinary row's first minimum already matched its source over the
        whole cell in its reconstruction, so only the contact is checked here.
        """
        move = result.ok_value()
        if getattr(self.config.basin, "d_exit", None) is not None and not (
            np.shape(move.min1_positions) == prior.shape
            and np.shape(move.min2_positions) == prior.shape
            and np.isfinite(move.min1_positions).all()
            and np.isfinite(move.min2_positions).all()
            and np.isfinite(move.min2_etot)
        ):
            return "invalid full-cell landing for a displacement move"
        if self._touches_hold(shell, prior, move.min1_positions, move.min2_positions):
            return contact
        return None

    def _one_event_source_error(
        self, row: pd.Series, result: Result, source: np.ndarray
    ) -> ErrorInfo | None:
        """Check a held exit's first minimum on every atom used to reconstruct it.

        The source is the saved transient, of which only part was restored for
        the push: the exit's reconstruction skips the source check, so every
        neighbour and retained outer atom is checked here, also with no outer
        atom.
        """
        if getattr(self.config.basin, "d_exit", None) is None:
            return None
        outer = row.get("outer_atoms")
        if not isinstance(outer, np.ndarray):
            outer = np.empty(0, dtype=int)
        neighbors = row.get("neighbors")
        if not isinstance(neighbors, np.ndarray):
            neighbors = self.neighbors_list.get_neighbors(
                "rcut", int(row["atom_index"])
            )
        atoms = np.concatenate((neighbors, outer))
        actual = result.ok_value().min1_positions[atoms]
        expected = source[atoms]
        worst = float("inf")
        if np.isfinite(actual).all() and np.isfinite(expected).all():
            distances = per_atom_displacement(
                expected, actual, self.system.cell, self.system.pbc
            )
            worst = float(np.max(distances))
        if worst <= self.config.psr.matching_score_thr:
            return None
        return ErrorInfo(
            type=ErrorType.RECONSTRUCTION_INVALID_MIN1,
            message=f"one-event reconstruction missed its source by {worst:.6g} A",
            variables={"delr1": worst},
        )

    def _form_one_event_step(
        self,
        step: int,
        now_s: float,
        delta_t: float,
        selected: tuple[int, Result, ActiveEventTable],
    ) -> float:
        """Draw one basin at the current time, or apply the triggering event.

        On a formed basin the returned increment is zero: the BKL increment is
        not added. A second separable defect is held beside basins already
        live; those draws are not replaced. A step whose defects are not
        separable sets `_basin_stop` and does not apply the triggering event.
        Recycling and the reverse cache are left to the caller, which detaches
        them for this step as today's basin step does.
        """
        idx, result, table = selected
        row = table.table.iloc[idx]
        component = None
        if "atom_index" in table.table.columns:
            component = self._component_for(int(row["atom_index"]))
        if getattr(self, "_basin_stop", None):
            return 0.0
        shell = self._trigger_shell(row) if getattr(self, "_lives", None) else set()
        self._basin_stop = self._landing_error(
            result,
            shell,
            self.system.positions,
            "the triggering event touches another live basin",
        )
        if self._basin_stop is not None:
            return 0.0
        move = result.ok_value()
        prior = np.array(self.system.positions, copy=True)
        self.loggers.info("log", "\t :=> System is in a Basin.")
        if self.chain_detector is not None:
            self.chain_detector.observe(
                step,
                int(row["num_reference_event"]),
                int(row["atom_index"]),
                result.ok_value().min1_positions,
                self.system.types,
                self.config.rateconstant.T,
                self.refine_seeds,
                self.reference_table.table,
            )
        self.loggers.info("log", "\t :=> One-event basin: draw once and hold it.")
        self._one_event_trigger = int(row["num_reference_event"])
        self._one_event_atom = (
            int(row["atom_index"]) if "atom_index" in row.index else None
        )
        now_ps = now_s * 10**12
        self.system.update_positions(move.min1_positions)
        self._restore_outside(prior, shell)
        entry = np.array(self.system.positions, copy=True)
        if component is None:
            held = self._try_form_one_event(step, now_ps, delta_t, entry)
        else:
            with self._explore_defect(component[0]):
                held = self._try_form_one_event(step, now_ps, delta_t, entry, component)
        if getattr(self, "_basin_stop", None):
            # A refined exit can touch another held draw even if the two
            # entry volumes were disjoint. Undo the tentative min1 placement.
            self.system.positions = prior
            return 0.0
        if held is None:
            # The energy belongs to the entire relaxed product. Splicing the
            # old exterior back in can hide a contact or lose a displacement.
            self.loggers.info(
                "log",
                "\t :=> One-event basin was not formed, back to original event.",
            )
            self.system.update_positions(result.ok_value().min2_positions)
            self.total_energy = result.ok_value().min2_etot
            return delta_t
        held_time, entry_positions = held
        self.system.positions = entry_positions
        return held_time - now_ps

    def _try_form_one_event(
        self,
        step: int,
        now_ps: float,
        bkl_dt: float,
        positions: np.ndarray,
        component: tuple[frozenset[int], frozenset[int]] | None = None,
    ) -> tuple[float, np.ndarray] | None:
        """Explore, draw once, and restore the entry positions either way."""
        energy = self.total_energy
        explorer = BasinsGenericEvents(
            self.config,
            self.reference_table,
            self.visited_environments,
            self.manager,
            rate_constant=self.rate_constant,
            loggers=self.loggers,
            refine_seeds=self.refine_seeds,
        )
        if self.config.basin is not None and self.config.basin.d_exit is not None:
            explorer.trigger_idx = self._one_event_trigger
            explorer.trigger_atom = getattr(self, "_one_event_atom", None)
            cache = getattr(self, "event_cache", None)
            if is_adaptive_cache(cache):
                explorer.adaptive_cache = cache
        result = explorer.prepare(self.system)
        self._log_exit_withdrawals()
        held = None
        if result.is_ok():
            if component is None:
                held = self._hold_explored(explorer, now_ps, bkl_dt, positions)
            else:
                held = self._hold_explored(
                    explorer, now_ps, bkl_dt, positions, component
                )
        if self.config.basin is not None and self.config.basin.d_exit is not None:
            _publish_closed_basin(explorer, step, self.loggers, held is not None)
        self._log_basin_volume(explorer, held is not None)
        self.system.positions = np.array(positions, copy=True)
        self.total_energy = energy
        if explorer.connectivity_table is not None:
            explorer.connectivity_table.save(
                "basin_connectivity_" + str(step) + ".pickle"
            )
            explorer.save_states("basin_states_" + str(step) + ".npz")
        return held

    def _hold_explored(
        self,
        explorer: BasinsGenericEvents,
        now_ps: float,
        bkl_dt: float,
        positions: np.ndarray,
        component: tuple[frozenset[int], frozenset[int]] | None = None,
    ) -> tuple[float, np.ndarray] | None:
        """Register one draw, or return None when the chain cannot be drawn."""
        if explorer.connectivity_table is None:
            return None
        try:
            sampler, channels = _live_exit_sampler(explorer)
            footprint, zone = self._defect_atoms(explorer)
            if component is not None:
                volume, zone = component
                footprint = footprint & volume or volume
                zone = zone | footprint
            basin, held_time, entry = hold_basin(
                sampler,
                self._draw_rng(),
                (footprint, zone),
                now_ps,
                (bkl_dt, positions),
                cacheable=explorer.cacheable,
            )
            _check_live([basin])
            move = self._exit_geometry(
                explorer, channels[basin.exit_state], basin, float(sampler.hops)
            )
        except (ValueError, IndexError, OverflowError, np.linalg.LinAlgError) as exc:
            if "share an atom" in str(exc):
                self._basin_stop = str(exc)
                return None
            self.loggers.info("log", "\t :=> One-event draw refused: {}.".format(exc))
            return None
        if move is None:
            self.loggers.info(
                "log", "\t :=> One-event draw refused: the exit has no saddle."
            )
            return None
        try:
            self._lives = keep_other_draws(self._lives, move)
        except ValueError as exc:
            self._basin_stop = str(exc)
            return None
        self.loggers.info(
            "log",
            "\t :=> One-event basin formed: clock {} tau_ps {:.6e} exit {} "
            "route {} hops {:.6e}{}.".format(
                self._one_event_clock(),
                basin.tau,
                basin.exit_state,
                basin.route,
                sampler.hops,
                "" if basin.cacheable else " cached 0",
            ),
        )
        return held_time, entry

    def _draw_rng(self) -> np.random.Generator:
        """Return the numpy generator used for one-event draws."""
        if self._basin_rng is None:
            self._basin_rng = np.random.default_rng(self.config.control.seed)
        return self._basin_rng

    def _log_basin_volume(self, explorer: BasinsGenericEvents, ok: bool) -> None:
        """Log the held whole-defect volume when that option is on."""
        if (
            self.config.basin is None
            or not self.config.basin.whole_defect_volume_placeholder
            or explorer.defect_centre_ids is None
        ):
            return
        truncated = getattr(explorer, "truncated", False)
        closed = ok and not explorer.was_capped and not truncated
        self.loggers.info(
            "log",
            "\t :=> Basin volume: centres {} atoms {} zone {} closed {} capped {}{}.".format(
                len(explorer.defect_centre_ids),
                len(explorer.defect_volume_ids),
                len(explorer.influence_zone_ids),
                int(closed),
                int(explorer.was_capped),
                " truncated 1" if truncated else "",
            ),
        )

    def _defect_atoms(
        self, explorer: BasinsGenericEvents
    ) -> tuple[frozenset[int], frozenset[int]]:
        """Return the footprint and the influence zone of an explored basin.

        The footprint is every atom that moves in a transient state, and the
        central atom of every row the basin explored, a row dropped as a
        duplicate of the same hop included. The held basin owns
        those channels, its exits included: an ordinary row centred on one
        of those atoms is not raced against it, even when the entry is the
        only transient state. The zone is the whole-defect influence zone
        when that option is on, otherwise the footprint.
        """
        entry = explorer.states[0].system
        rows = explorer.connectivity_table.df
        n_transient = int(rows["state"].nunique())
        threshold = self.config.control.disp_thr
        limit = 0.0 if threshold is None else float(threshold)
        moved: set[int] = {int(atom) for atom in rows["central_atom"]}
        moved.update(explorer.collapsed_central_atoms)
        for idx, state in explorer.states.items():
            if int(idx) >= n_transient or state.system is None:
                continue
            disp = per_atom_displacement(
                entry.positions, state.system.positions, entry.cell, entry.pbc
            )
            moved.update(int(i) for i in np.flatnonzero(disp > limit))
        footprint = frozenset(moved)
        if not footprint:
            raise ValueError("the basin owns no atom")
        if explorer.influence_zone_ids is None:
            return footprint, footprint
        zone = frozenset(int(i) for i in explorer.influence_zone_ids) | footprint
        return footprint, zone

    def _exit_geometry(
        self,
        explorer: BasinsGenericEvents,
        channel: _LiveExit,
        basin: LiveBasin,
        hops: float,
    ) -> LiveOneEvent | None:
        """Bind the selected row's geometry and protected atoms to this draw."""
        if isinstance(channel, int):
            state = channel
            row = explorer._select_exit_row(state)
            if not row.is_ok():
                return None
            from_state, event_idx, central, sym, barrier, saddle = row.ok_value()
            key = explorer._saddle_key(from_state, state, central, event_idx, sym)
        else:
            key, barrier = channel
            from_state, state, central, event_idx, _sym = key
            saddle = explorer.absorbing_saddle_positions.get(key)
            if saddle is None:
                return None
        n_transient = int(explorer.connectivity_table.df["state"].nunique())
        built = explorer.states.get(state)
        if state < n_transient or built is None or built.system is None:
            return None
        details = explorer.live_saddle_atoms.get(key)
        outer = vectors = None
        if details is None:
            explorer._ensure_full(int(from_state))
            neighbors = np.asarray(
                explorer.states[int(from_state)].neighbors_list.get_neighbors(
                    "rcut", int(central)
                ),
                dtype=int,
            )
        else:
            neighbors, outer, vectors = details
            # Reserve the actual reconstruction atoms after component clipping.
            # Only the footprint is reset to the from-state before firing.
            zone = basin.zone.union(map(int, neighbors), map(int, outer))
            basin = replace(basin, zone=zone)
        final = np.array(built.system.positions[neighbors], copy=True)
        if (details is not None or not isinstance(channel, int)) and (
            np.shape(saddle) != final.shape or not np.isfinite(saddle).all()
        ):
            raise ValueError("invalid live exit saddle geometry")
        origin = explorer.states[int(from_state)].system
        if origin is None:
            return None
        reference_key = self._live_reference_key(int(event_idx))
        if reference_key is None:
            raise ValueError("missing or ambiguous live exit reference")
        return LiveOneEvent(
            basin=basin,
            central_atom=int(central),
            saddle_positions=np.array(saddle, copy=True),
            final_positions=final,
            neighbors=neighbors,
            energy_barrier=float(barrier),
            num_reference_event=int(event_idx),
            hops=hops,
            from_positions=np.array(origin.positions, copy=True),
            outer_atoms=outer,
            outer_saddle_displacements=vectors,
            reference_key=reference_key,
            checked_landing=explorer.exit_landings.get(key),
        )

    def _live_reference_key(self, index: int) -> tuple | None:
        """Bind an exit to its reference identity and rate inputs across steps."""
        refs = self.reference_table.table
        matches = refs[refs["idx_ref"] == index]
        if len(matches) != 1:
            return None
        row = matches.iloc[0]
        return tuple(
            row.get(k)
            for k in (
                "event_id",
                "id_saddle",
                "id_final",
                "idx_backward",
                "energy_barrier",
                "k_pref",
            )
        )

    def _held_references_changed(self, failed: list[int]) -> bool:
        """Check the full pending purge, including shared reverse events.

        The purge is previewed on a copy of the reference table, as the loop
        previews it for the adaptive cache: a held exit whose reference would
        be removed, or whose reverse link would move, has changed. Every
        held basin is checked, with or without ``d_exit``.
        """
        if failed:
            before = self.reference_table.table
            preview = copy.copy(self.reference_table)
            preview.table = before.copy()
            removed = preview.remove(list(failed))
            links = dict(zip(before["idx_ref"], before["idx_backward"], strict=True))
            relinked = {
                int(ref)
                for ref, backward in zip(
                    preview.table["idx_ref"], preview.table["idx_backward"], strict=True
                )
                if not _same_link(links.get(ref), backward)
            }
            return any(
                item.num_reference_event in removed
                or item.num_reference_event in relinked
                for item in self._lives
            )
        for item in self._lives:
            current = self._live_reference_key(item.num_reference_event)
            if current is None or item.reference_key not in (None, current):
                return True
        return False

    def _reconstruction_with_live_basin(
        self, active_table: ActiveEventTable
    ) -> _StepPick:
        """Select with every live basin in the catalogue, and fire the earliest."""
        now_ps = self._now_ps
        if not self._lives or now_ps is None:
            raise ValueError("no live basin")
        clock = self._one_event_clock()
        if not self._prepare_catalogue(active_table):
            return self._idle_pick()
        err_reference: list = []
        err_ae: list = []
        while True:
            if self._held_references_changed(err_reference):
                self._basin_stop = "a live exit reference changed or would be purged"
                break
            events = self._ordinary_from_table(active_table)
            try:
                choice = compete_basins(
                    [item.basin for item in self._lives], events, clock, now_ps
                )
            except ValueError as exc:
                self._basin_stop = str(exc)
                return self._idle_pick()
            if choice.fires_basin:
                return self._apply_live_exit(
                    active_table, choice, now_ps, (err_reference, err_ae)
                )
            self.loggers.info("log", "\t :=> Event Reconstruction")
            result = self._reconstruction_active_event(choice.index, active_table)
            if result.is_ok():
                if getattr(self.config.basin, "d_exit", None) is not None:
                    row = active_table.table.iloc[choice.index]
                    self._basin_stop = self._landing_error(
                        result,
                        self._trigger_shell(row),
                        self.system.positions,
                        "the ordinary event touches a held basin",
                    )
                    if self._basin_stop is not None:
                        break
                return (
                    result,
                    choice.delta_t,
                    choice.ktot,
                    choice.index,
                    err_reference,
                    err_ae,
                )
            self._discard_failed_active(
                active_table, (choice.index, result, err_reference, err_ae)
            )
        return self._idle_pick()

    def _log_exit_withdrawals(self) -> None:
        """Log the exit starts a basin build withdrew, from its last report."""
        cache = getattr(self, "event_cache", None)
        if not is_adaptive_cache(cache) or not cache.exit_checks:
            return
        withdrawn = cache.exit_checks[-1]["withdrawn"]
        if withdrawn:
            self.loggers.error(
                "log",
                f"Basin exit checks at step {cache.step}, withdrawn={withdrawn}",
            )

    def _checked_exit_error(self, live: LiveOneEvent, result: Result) -> str | None:
        """Recheck a warm exit on its own saved endpoints, after the step guards expired.

        A mismatch stops the run before a product is installed or time charged.
        """
        error = (
            f"a checked basin exit missed its saved landing "
            f"(reference {live.num_reference_event}, centre {live.central_atom})"
        )
        if not result.is_ok():
            return f"{error} {result.err_value()}"
        if not is_adaptive_cache(self.event_cache):
            return error
        landing = live.checked_landing
        assert landing is not None
        move = result.ok_value()
        try:
            energy = self.manager.group_get_total_energy(
                positions=move.saddle_positions.copy()
            )
        except (RuntimeError, ValueError, OSError, ArithmeticError) as exc:
            return f"{error} saddle energy unavailable ({type(exc).__name__})"
        passed = self.event_cache.verify_execution(
            (landing, live.basin.zone, energy, live.from_positions),
            (live.num_reference_event, live.central_atom, True),
            (live.neighbors, live.final_positions),
            self.system.positions,
            move,
        )
        if passed:
            return None
        self.loggers.error(
            "log",
            f"Basin exit check at step {self.event_cache.step} failed: "
            f"{self.event_cache.executions[-1]}",
        )
        return error

    def _check_held_exit(
        self, live: LiveOneEvent, row: pd.Series, result: Result, prior: np.ndarray
    ) -> tuple[Result, str | None]:
        """Check a held exit's reconstruction before it consumes its draw.

        Return the result, made an error if it missed its saved source, and
        the reason to stop the run: contact with another held basin, or a
        warm exit that missed its checked endpoints.
        """
        if result.is_ok() and getattr(self.config.basin, "d_exit", None) is not None:
            contact = self._landing_error(
                result,
                self._exit_shell(live),
                prior,
                "the live exit touches another held basin",
            )
            if contact is not None:
                return result, contact
        if result.is_ok():
            failure = self._one_event_source_error(row, result, live.from_positions)
            if failure is not None:
                result = Err(failure)
        if live.checked_landing is not None:
            return result, self._checked_exit_error(live, result)
        return result, None

    def _apply_live_exit(
        self,
        active_table: ActiveEventTable,
        choice: CatalogueChoice,
        now_ps: float,
        failed: tuple[list, list],
    ) -> _StepPick:
        """Reconstruct the stored exit. A failure restores the positions and the clock.

        A displacement exit must leave the other live regions untouched.
        On contact stop before consuming either draw or installing a product.
        Without d_exit only the firing footprint and exit shell are kept.
        """
        index = choice.basin_index if choice.basin_index >= 0 else 0
        if not 0 <= index < len(self._lives):
            raise ValueError("no live basin")
        if self._held_references_changed([]):
            self._basin_stop = "a live exit reference changed"
            return self._idle_pick()
        live = self._lives.pop(index)
        clock = self._one_event_clock()
        err_reference, err_ae = failed
        before_positions = self.system.positions.copy()
        before_energy = self.total_energy
        tmp_table = ActiveEventTable(self.config, rate_constant=self.rate_constant)
        tmp_table.add_events(
            EventRefinementOutput(
                central_atom_index=live.central_atom,
                saddle_positions=live.saddle_positions,
                E_saddle=-1,
                min2_positions=live.final_positions,
                dE_forward=live.energy_barrier,
                num_reference_event=live.num_reference_event,
                neighbors=live.neighbors,
                outer_atoms=live.outer_atoms,
                outer_saddle_displacements=live.outer_saddle_displacements,
            ),
            self.reference_table,
        )
        self._place_footprint(live)
        # Only the footprint is back on the saved transient, so any source
        # check in the cell would read the partial restoration. A displacement
        # exit checks the saved source and the other holds below instead.
        displacement_exit = getattr(self.config.basin, "d_exit", None) is not None
        result = self._reconstruction_active_event(
            0, tmp_table, check_exterior=False, check_source=not displacement_exit
        )
        result, self._basin_stop = self._check_held_exit(
            live, tmp_table.table.iloc[0], result, before_positions
        )
        if self._basin_stop is not None:
            self.system.positions = before_positions
            self.total_energy = before_energy
            self._lives.insert(index, live)
            return self._idle_pick()
        # The ordinary competitors raced against this exit are the step's draw.
        self._record_adaptive_draw(active_table, None)
        active_table.table = tmp_table.table
        self._exit_applied = True
        if result.is_ok():
            self.system.update_positions(result.ok_value().min2_positions)
            if not displacement_exit:
                self._restore_outside(before_positions, self._exit_shell(live))
            self.total_energy = result.ok_value().min2_etot
            self.loggers.info(
                "log",
                "\t :=> One-event basin fired: clock {} time_ps {:.6e}.".format(
                    clock, choice.time
                ),
            )
            return (
                result,
                choice.delta_t,
                choice.ktot,
                0,
                err_reference,
                err_ae,
            )
        self.loggers.info(
            "log",
            "\t :=> One-event exit reconstruction failed ({}); basin removed.".format(
                result.err_value()
            ),
        )
        positions, restored, energy, _clock = restore_failed_exit(
            before_positions, now_ps, before_energy, clock
        )
        self.system.positions = positions
        self.total_energy = energy
        return result, restored - now_ps, choice.ktot, 0, err_reference, err_ae

    def _basins_stopped(self) -> bool:
        """Log a basin refusal and return whether the run should end."""
        if self._basin_stop is None:
            return False
        self.loggers.info(
            "log",
            "\t :=> One-event basins stopped: {}.".format(self._basin_stop),
        )
        return True

    def _idle_pick(self) -> _StepPick:
        """Return an unused step result after a basin step was refused."""
        message = self._basin_stop or "one-event basins stopped"
        result: Result = Err(
            ErrorInfo(type=ErrorType.BASIN_NO_VIABLE_EXIT, message=message)
        )
        return result, 0.0, 0.0, 0, [], []

    def _prepare_catalogue(self, active_table: ActiveEventTable) -> bool:
        """Drop each basin's own rows. A row that touches another zone stops the run.

        With one live basin, footprint rows are dropped and a zone-only row stays,
        as the one-basin catalogue does. With more than one, a row that touches
        a zone it does not belong to is refused rather than skipped.
        """
        if len(self._lives) <= 1:
            self._drop_footprint_rows(active_table)
            return True
        basins = [item.basin for item in self._lives]
        drop: list[int] = []
        for i, event in enumerate(self._ordinary_from_table(active_table)):
            if event_touches_another_zone(basins, event):
                self._basin_stop = (
                    "an ordinary event in the influence zone ends the draw"
                )
                return False
            if _own_event(basins, event):
                drop.append(i)
        for i in reversed(drop):
            active_table.remove(i)
        return True

    def _drop_footprint_rows(self, active_table: ActiveEventTable) -> None:
        """Remove active rows that move an atom of a live footprint."""
        if not self._lives:
            return
        footprint: set[int] = set()
        for live in self._lives:
            footprint.update(live.basin.footprint)
        drop = [
            i
            for i in range(len(active_table.table))
            if not self._row_moved(active_table.table.loc[i]).isdisjoint(footprint)
        ]
        for i in reversed(drop):
            active_table.remove(i)

    def _defect_split_inputs(
        self,
    ) -> tuple[list[int] | None, float | None, float | None]:
        """Return noncrystal centres, the union radius and the zone cutoff."""
        environment = getattr(self, "atomic_environment", None)
        search = getattr(self.config, "eventsearch", None)
        environment_cfg = getattr(self.config, "atomicenvironment", None)
        radius = None if search is None else getattr(search, "rmov", None)
        cutoff = (
            None if environment_cfg is None else getattr(environment_cfg, "rcut", None)
        )
        centres = None
        if environment is not None and environment.noncrystal_ids:
            centres = [int(i) for i in environment.noncrystal_ids]
        if not centres or radius is None or cutoff is None:
            return None, None, None
        return centres, float(radius), float(cutoff)

    def _component_for(
        self, central: int
    ) -> tuple[frozenset[int], frozenset[int]] | None:
        """Return the trigger's defect, or None to keep the single-basin path.

        Sets `_basin_stop` when the defects are not separable, or a second
        basin cannot be given a zone of its own.
        """
        centres, radius, cutoff = self._defect_split_inputs()
        if centres is None or radius is None or cutoff is None:
            if self._lives:
                self._basin_stop = "a second defect has no separable volume"
            return None
        try:
            defects = split_defect_zones(
                self.system.positions,
                self.system.cell,
                self.system.pbc,
                np.asarray(centres, dtype=int),
                radius,
                cutoff,
            )
        except ValueError as exc:
            self._basin_stop = str(exc)
            return None
        if len(defects) <= 1:
            if self._lives:
                self._basin_stop = (
                    "a second flickering cluster is not a separate defect"
                )
            return None
        owning = [item for item in defects if central in item[0]]
        if len(owning) != 1:
            self._basin_stop = "the triggering atom is not in one defect volume"
            return None
        volume, zone = owning[0]
        for live in self._lives:
            covered = live.basin.footprint | live.basin.zone
            if not covered.isdisjoint(volume | zone):
                self._basin_stop = (
                    "the zones or footprints of two live basins share an atom"
                )
                return None
        return volume, zone

    @contextmanager
    def _explore_defect(self, volume: frozenset[int]) -> Iterator[None]:
        """Limit one exploration to `volume`, then restore the atom list."""
        basin = self.config.basin
        if basin is None:
            yield
            return
        previous = basin.explore_atoms
        chosen = set(volume)
        if previous is not None:
            chosen &= set(previous)
        basin.explore_atoms = sorted(chosen)
        try:
            yield
        finally:
            basin.explore_atoms = previous

    def _ordinary_from_table(self, active_table: ActiveEventTable) -> list[Ordinary]:
        """Return one ordinary event per active row, in table order."""
        events = []
        for i in range(len(active_table.table)):
            row = active_table.table.loc[i]
            events.append(Ordinary(float(row.at["k"]), self._row_moved(row)))
        return events

    def _restore_outside(self, prior: np.ndarray, keep: set[int]) -> None:
        """Put atoms outside `keep` back when another basin is still live.

        `prior` is the cell before this minimum. The basin that did not fire
        stays on those positions, which are its entry until it fires or is
        disturbed. With no other basin the minimum is left as it is.
        """
        if not getattr(self, "_lives", None):
            return
        count = len(prior)
        chosen = [i for i in range(count) if i not in keep]
        for live in self._lives:
            chosen.extend(int(atom) for atom in live.basin.footprint)
        if not chosen:
            return
        ids = np.array(sorted(set(chosen)), dtype=int)
        self.system.update_positions(np.asarray(prior, dtype=float)[ids], atom_idx=ids)

    def _exit_shell(self, live: LiveOneEvent) -> set[int]:
        """Return the firing basin's footprint plus the exit's neighbour shell."""
        shell = {int(atom) for atom in live.basin.footprint}
        shell.add(int(live.central_atom))
        if live.outer_atoms is not None:
            shell.update(map(int, live.outer_atoms))
        neighbors = live.neighbors
        if isinstance(neighbors, np.ndarray):
            shell.update(int(atom) for atom in np.atleast_1d(neighbors))
        return shell

    def _trigger_shell(self, row: pd.Series) -> set[int]:
        """Keep the trigger centre, neighbours and retained exterior at entry."""
        centre = int(row["atom_index"])
        shell = {centre}
        neighbors = row.get("neighbors")
        if isinstance(neighbors, np.ndarray):
            shell.update(int(atom) for atom in np.atleast_1d(neighbors))
        else:
            shell.update(self._rcut_shell(centre))
        outer = row.get("outer_atoms")
        if isinstance(outer, np.ndarray):
            shell.update(int(atom) for atom in outer)
        return shell

    def _touches_hold(
        self, shell: set[int], prior: np.ndarray, *minima: np.ndarray
    ) -> bool:
        """Check the selected shell and every minimum to be placed.

        Full-cell relaxation can move atoms outside the recorded saddle.
        On the protected atoms allow only periodic images and roundoff.
        """
        protected: set[int] = set()
        for live in getattr(self, "_lives", ()):
            protected.update(live.basin.footprint, live.basin.zone)
        if not protected:
            return False
        if not protected.isdisjoint(shell):
            return True
        ids = np.array(sorted(protected), dtype=int)
        for minimum in minima:
            displacement = per_atom_displacement(
                prior[ids], minimum[ids], self.system.cell, self.system.pbc
            )
            if not np.all(displacement <= 1e-12):
                return True
        return False

    def _place_footprint(self, live: LiveOneEvent) -> None:
        """Put the footprint back on its from-state and leave every other atom."""
        ids = np.array(sorted(live.basin.footprint), dtype=int)
        if ids.size == 0:
            return
        origin = np.asarray(live.from_positions, dtype=float)
        self.system.update_positions(origin[ids], atom_idx=ids)

    def _row_moved(self, row: pd.Series) -> frozenset[int]:
        """Return the atoms an active row moves, including its central atom.

        A row with no final positions, such as a cache hit or an unrefined
        row, counts its centre's rcut shell as moved.
        """
        centre = int(row.at["atom_index"])
        moved = {centre}
        neighbors = row.get("neighbors")
        final = row.get("final_positions")
        if isinstance(final, np.ndarray) and final.ndim == 2 and len(final) > 0:
            if isinstance(neighbors, np.ndarray):
                ids = np.asarray(neighbors, dtype=int)
                end = np.asarray(final, dtype=float)
                if len(ids) == len(end) and len(ids) > 0:
                    disp = per_atom_displacement(
                        self.system.positions[ids],
                        end,
                        self.system.cell,
                        self.system.pbc,
                    )
                    threshold = self.config.control.disp_thr
                    limit = 0.0 if threshold is None else float(threshold)
                    moved.update(
                        int(atom)
                        for atom, distance in zip(ids, disp, strict=True)
                        if distance > limit
                    )
                else:
                    moved.update(int(atom) for atom in ids)
        else:
            moved.update(self._rcut_shell(centre))
        outer = row.get("outer_atoms")
        if isinstance(outer, np.ndarray):
            moved.update(int(atom) for atom in outer)
        return frozenset(moved)

    def _rcut_shell(self, centre: int) -> set[int]:
        """Return the centre's rcut neighbours."""
        shell = self.neighbors_list.get_neighbors("rcut", centre)
        return {int(atom) for atom in np.atleast_1d(shell)}
