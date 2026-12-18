"""Detect-only chain lookup at basin detection (`[Basin] style = chain_detect_placeholder`).

PLACEHOLDER style name, awaiting Stephen's choice.

When the KMC loop detects a basin, :meth:`ChainDetector.observe` looks the
selected event's site up in a :class:`~pykmc.basins.chain_key.ChainStore`
(bucket: the event's reference row; anchor: its move atom) and logs one line
to the "log" logger:

- ``basin hit ...`` or ``basin candidate ...``: entry id, trigger row, turn
  index (nearest cubic operation), its deviation, the translation t (or
  ``unknown`` when the entry records no build site), ``match`` (verified or synthetic
  reference rows), ``footprint`` (full only when the entry records full
  coverage; partial; or unknown when it records none), ``eligibility`` (``geometric_candidate``
  until the step's cluster assessment says a single cluster is active), the
  grade, a digest of the state of the step generator that the step's
  refinements draw their seeds from (nothing is drawn from it), and the exit and exit time the chain's sampler would return,
  with the mean time tau and the sampler route used (``spectral``,
  ``qsd``, ``walk`` or ``fallback``). The draw uses a generator of its own seeded from (entry id,
  step), so no run stream moves. Only a verified match with a full footprint
  and a single-cluster assessment is a ``hit``; anything else is a
  ``candidate``. Two fields are logged: ``grade_may_advance_clock`` (True
  for a ``complete`` entry, ``unruled`` for ``provisional``, owed Stephen's
  ruling, False otherwise) and ``verified_hit_on_complete_grade``, True only
  when every detection check passes: verified reference rows, full
  footprint, single-cluster assessment, a ``complete`` grade and a finite
  exit time. It is not a clock decision: the entry's validity domain
  (temperature range, potential) is not checked.
- ``basin miss <reason>`` or ``basin refused <reason>``.
- ``basin detect_error <reason>``: setup or observation raised; the entry
  (or, failing that, the whole detector) is disabled and the step goes on.

The detector only reads its inputs and never raises into the run: it never
sets the clock, positions or tables, and the step then runs as with
`chain_detect_base_style`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from .chain_key import (
    ChainHit,
    ChainStore,
    ReferenceMissing,
    entry_dependencies,
    footprint_coverage,
    reference_identity,
)
from .chain_solver import (
    FirstPassageSampler,
    SuperbasinEntry,
    entry_digest,
    read_entry,
)


# Structured records kept for a failing log sink (the count goes on).
LOG_FAILURE_RECORDS = 10


def translation_text(translation: Optional[np.ndarray]) -> str:
    """Return the log text of a site translation, or ``unknown``."""
    if translation is None:
        return "unknown"
    values = np.asarray(translation, dtype=float).reshape(3)
    return ",".join(f"{float(value):.6g}" for value in values)


def seed_state_digest(seeds: Optional[np.random.Generator]) -> str:
    """Return a short sha256 of a generator's state, without drawing from it."""
    if seeds is None:
        return "none"
    state = json.dumps(seeds.bit_generator.state, sort_keys=True, default=str)
    return hashlib.sha256(state.encode()).hexdigest()[:16]


def draw_generator(entry_id: str, step: int) -> np.random.Generator:
    """Return the generator of the would-be draw, seeded from (entry id, step)."""
    word = int.from_bytes(hashlib.sha256(entry_id.encode()).digest()[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([word, int(step)]))


@dataclass
class DetectResult:
    """What one observation found and what a hit would have done.

    Attributes
    ----------
    outcome : str
        ``"hit"``, ``"candidate"``, ``"miss <reason>"``, ``"refused <reason>"``,
        ``"detect_error <reason>"`` or ``"disabled"``.
    line : str
        The line logged.
    hit : Optional[ChainHit]
        The hit, or None.
    exit_index : Optional[int]
        The exit the sampler would return (column of the entry's absorbing
        states), or None.
    exit_label : str
        That exit state's label.
    t_exit : Optional[float]
        The exit time the sampler would return, s.
    tau : Optional[float]
        The chain's mean exit time from its entry state at T, s.
    sampler_mode : str
        The sampler route: ``"spectral"``, ``"qsd"``, ``"walk"`` or
        ``"fallback"``.
    grade_may_advance_clock : bool or str
        The entry grade's eligibility: True (``complete``), ``"unruled"``
        (``provisional``) or False.
    verified_hit_on_complete_grade : bool
        True only when every detection check passes: a verified hit
        (``outcome == "hit"``: verified rows, full footprint, single cluster)
        on a ``complete`` grade with a finite time. Not a clock decision; the
        validity domain is not checked.
    match : str
        ``"verified"``, ``"synthetic"`` or ``"reference_changed"``
        (:meth:`ChainDetector.match`).
    footprint : str
        ``"full"``, ``"partial"`` or ``"unknown"``
        (:func:`~pykmc.basins.chain_key.footprint_coverage`); only full can
        be a hit.
    eligibility : str
        ``"geometric_candidate"`` (cluster unassessed) or ``"single_cluster"``.
    error : str
        The exception type a contained error raised, or empty.

    """

    outcome: str
    line: str
    hit: Optional[ChainHit] = None
    exit_index: Optional[int] = None
    exit_label: str = ""
    t_exit: Optional[float] = None
    tau: Optional[float] = None
    sampler_mode: str = ""
    grade_may_advance_clock: bool | str = False
    verified_hit_on_complete_grade: bool = False
    match: str = ""
    footprint: str = ""
    eligibility: str = ""
    error: str = ""


class ChainDetector:
    """Look chains up at basin detection and log what they would do.

    Parameters
    ----------
    store : ChainStore
        The chains looked up.
    loggers : Any
        pyKMC's loggers (``loggers.info("log", line)``), or None.

    """

    def __init__(self, store: Optional[ChainStore], loggers: Any = None) -> None:
        self.store = store
        self.loggers = loggers
        self.samplers: dict[tuple[str, float], FirstPassageSampler] = {}
        self.counts: Counter = Counter()
        # Every contained error: {"stage", "error", "message", "action"}
        self.errors: list[dict[str, str]] = []

    @property
    def disabled(self) -> bool:
        """Return whether the detector is off (setup failed, or an error with no entry)."""
        return self.store is None

    @classmethod
    def from_config(
        cls,
        basin_config: Any,
        cell: np.ndarray,
        pbc: np.ndarray,
        loggers: Any = None,
    ) -> ChainDetector:
        """Build the detector of a run: a store holding `chain_detect_entries`.

        Never raises. A store that cannot be built (a cell too narrow for the
        key radius, ...) leaves the detector disabled; an entry that cannot be
        read or stored is skipped. Each is logged as ``basin detect_error``.
        """
        detector = cls(None, loggers)
        try:
            detector.store = ChainStore(cell, pbc)
        except Exception as err:  # a diagnostic never stops the run
            detector._record("setup", err, "detector disabled")
            detector._error(f"setup {type(err).__name__}: {err}")
            return detector
        for path in basin_config.chain_detect_entries or []:
            try:
                if not detector.store.store_saved(read_entry(path)):
                    detector._record("entry", None, f"{path} not stored")
                    detector._error(f"entry {path} not stored")
            except Exception as err:
                detector._record("entry", err, f"{path} skipped")
                detector._error(f"entry {path} {type(err).__name__}: {err}")
        return detector

    def _sampler(self, hit: ChainHit, temperature: float) -> FirstPassageSampler:
        """Return the entry's sampler at T, kept per entry content and temperature."""
        key = (entry_digest(hit.entry), float(temperature))
        if key not in self.samplers:
            self.samplers[key] = hit.entry.sampler(temperature)
        return self.samplers[key]

    def observe(
        self,
        step: int,
        row: int,
        anchor: int,
        positions: np.ndarray,
        types: np.ndarray,
        temperature: float,
        rng: Optional[np.random.Generator] = None,
        reference_table: Optional[pd.DataFrame] = None,
        cluster_assessment: str = "unassessed",
    ) -> DetectResult:
        """Look the site up, log the outcome and return it; change nothing, never raise.

        Parameters
        ----------
        step : int
            The KMC step.
        row : int
            The selected event's reference row (`num_reference_event`).
        anchor : int
            Its move atom.
        positions : np.ndarray
            The state the event starts from, (N, 3).
        types : np.ndarray
            Atom types, (N,).
        temperature : float
            The run's temperature, K.
        rng : Optional[np.random.Generator]
            The step's generator, which refinements draw from; only its
            state is read.
        reference_table : Optional[pd.DataFrame]
            The run's reference table, to verify the entry's recorded
            reference identity (:meth:`match`).
        cluster_assessment : str
            The step's assessment of active flickering clusters:
            ``"unassessed"`` (the default; no rule is built yet), whose
            matches are geometric candidates only, ``"single_cluster"`` or
            ``"multiple_clusters"`` (refused).

        """
        if self.store is None:
            return DetectResult(outcome="disabled", line="")
        try:
            return self._observe(
                step,
                row,
                anchor,
                positions,
                types,
                temperature,
                rng,
                reference_table,
                cluster_assessment,
            )
        except Exception as err:  # a diagnostic never stops the run
            entry = getattr(err, "entry", None)
            reason = f"observe {type(err).__name__}: {err}"
            try:
                removed = entry is not None and self.store.remove(entry)
            except Exception as cleanup:  # cleanup failed: switch the detector off
                reason += f"; cleanup {type(cleanup).__name__}: {cleanup}"
                removed = False
            if removed:
                action = f"entry {entry.entry_id} disabled"
            else:
                self.store = None
                action = "detector disabled"
            reason += "; " + action
            self._record("observe", err, action)
            line = self._error(reason, step)
            return DetectResult(
                outcome=f"detect_error {reason}", line=line, error=type(err).__name__
            )

    def _observe(
        self,
        step: int,
        row: int,
        anchor: int,
        positions: np.ndarray,
        types: np.ndarray,
        temperature: float,
        rng: Optional[np.random.Generator],
        reference_table: Optional[pd.DataFrame],
        cluster_assessment: str,
    ) -> DetectResult:
        """Do :meth:`observe`'s work; an error raised after a match carries its entry."""
        where = f"row={int(row)} anchor={int(anchor)} step={step}"
        if cluster_assessment == "multiple_clusters":
            outcome = "refused second_cluster"
            return self._result(outcome, f"basin {outcome} {where}")
        if cluster_assessment not in ("unassessed", "single_cluster"):
            raise ValueError(f"unknown cluster_assessment {cluster_assessment!r}")
        hit, outcome = self.store.lookup(int(row), positions, types, int(anchor))
        if hit is None:
            return self._result(outcome, f"basin {outcome} {where}")
        entry = hit.entry
        try:
            match = self.match(entry, reference_table)
            if match in ("reference_changed", "reference_missing"):
                outcome = f"refused {match}"
                return self._result(outcome, f"basin {outcome} {where}", match=match)
            footprint = footprint_coverage(entry)
            eligibility = (
                "single_cluster"
                if cluster_assessment == "single_cluster"
                else "geometric_candidate"
            )
            verified = (
                match == "verified"
                and footprint == "full"
                and eligibility == "single_cluster"
            )
            outcome = "hit" if verified else "candidate"
            sampler = self._sampler(hit, temperature)
            times, exits = sampler.sample(draw_generator(entry.entry_id, step), 1)
        except Exception as err:
            err.entry = entry  # type: ignore[attr-defined]
            raise
        exit_index = int(exits[0])
        label = entry.states[entry.absorbing[exit_index]].label
        mode = "fallback" if sampler.last_fallback else sampler.mode
        grade = entry.clock_eligibility
        advance = bool(verified and grade is True and math.isfinite(times[0]))
        line = (
            f"basin {outcome} entry={entry.entry_id} row={hit.row} "
            f"anchor={int(anchor)} step={step} turn_index={hit.turn_index} "
            f"turn_deviation={hit.turn_deviation:.3g} "
            f"t={translation_text(hit.translation)} match={match} "
            f"footprint={footprint} eligibility={eligibility} grade={entry.status} "
            f"refine_seed_state={seed_state_digest(rng)} "
            f"would_exit={exit_index}:{label} would_t_exit_s={times[0]:.6e} "
            f"would_tau_s={sampler.tau:.6e} T={temperature:g} "
            f"sampler={mode} grade_may_advance_clock={grade} "
            f"verified_hit_on_complete_grade={advance}"
        )
        if footprint != "full":
            self.counts[f"note_footprint_{footprint}"] += 1
        if match == "synthetic":
            self.counts["note_match_synthetic"] += 1
        if eligibility == "geometric_candidate":
            self.counts["note_eligibility_geometric_candidate"] += 1
        return self._result(
            outcome,
            line,
            hit=hit,
            exit_index=exit_index,
            exit_label=label,
            t_exit=float(times[0]),
            tau=float(sampler.tau),
            sampler_mode=mode,
            grade_may_advance_clock=grade,
            verified_hit_on_complete_grade=advance,
            match=match,
            footprint=footprint,
            eligibility=eligibility,
        )

    def _result(self, outcome: str, line: str, **fields: Any) -> DetectResult:
        """Log `line`, count the outcome and return the result.

        Observer outcomes are counted apart from the store's geometric
        matches: ``verified_hit``, ``candidate``, ``refused`` or ``miss``
        (``error`` is counted where it is contained).
        """
        kind = {"hit": "verified_hit", "candidate": "candidate"}.get(
            outcome, outcome.split(" ", 1)[0]
        )
        self.counts[f"outcome_{kind}"] += 1
        self._log(line)
        return DetectResult(outcome=outcome, line=line, **fields)

    @staticmethod
    def match(entry: SuperbasinEntry, reference_table: Optional[pd.DataFrame]) -> str:
        """Return how far a matched entry's reference rows are verified.

        The rows are :func:`~pykmc.basins.chain_key.entry_dependencies`
        (trigger row, saddle rows, declared rows). ``"verified"``: the entry
        records a sha256 identity and the run's table, holding every row
        exactly once, gives the same identity over them.
        ``"reference_missing"``: a row is absent or repeated (refused).
        ``"reference_changed"``: the identity differs (refused).
        ``"synthetic"``: the entry records no sha256 identity (an offline or
        saved entry), or no table was given; never a verified hit.
        """
        identity = str(entry.reference.get("identity", ""))
        if not identity.startswith("sha256:") or reference_table is None:
            return "synthetic"
        try:
            found = reference_identity(reference_table, entry_dependencies(entry))
        except ReferenceMissing:
            return "reference_missing"
        return "verified" if found == identity else "reference_changed"

    def purge(self, rows: Iterable[int]) -> int:
        """Drop the chains that depend on purged reference rows; never raise.

        0 when the detector is disabled. A failure is logged as
        ``basin detect_error purge ...`` and disables the detector.
        """
        if self.store is None:
            return 0
        try:
            return self.store.purge(rows)
        except Exception as err:  # a diagnostic never stops the run
            self.store = None
            self._record("purge", err, "detector disabled")
            self._error(f"purge {type(err).__name__}: {err}; detector disabled")
            return 0

    def take_step_info(self) -> dict[str, dict[str, int]]:
        """Return the observer's and the store's counts apart, and reset them.

        ``observer``: outcomes (``outcome_verified_hit``,
        ``outcome_candidate``, ``outcome_refused``, ``outcome_miss``,
        ``outcome_error``) and notes on candidates (``note_*``). ``store``:
        lookups, ``geometric_matches``, misses and refusals by reason.
        """
        observer = {key: int(value) for key, value in sorted(self.counts.items())}
        self.counts.clear()
        store = {} if self.store is None else self.store.take_step_info()
        return {"observer": observer, "store": store}

    def _record(self, stage: str, err: Optional[Exception], action: str) -> None:
        """Keep a contained error as a structured record (:attr:`errors`)."""
        self.errors.append(
            {
                "stage": stage,
                "error": "" if err is None else type(err).__name__,
                "message": "" if err is None else str(err),
                "action": action,
            }
        )

    def _error(self, reason: str, step: Optional[int] = None) -> str:
        """Log and count a ``basin detect_error`` line; return it."""
        self.counts["outcome_error"] += 1
        line = "basin detect_error " + reason
        if step is not None:
            line += f" step={step}"
        self._log(line)
        return line

    def _log(self, line: str) -> None:
        """Send a line to the "log" logger; a failing sink never raises.

        The failure is counted (``log_failures``) and the first
        `LOG_FAILURE_RECORDS` are kept as structured errors (stage ``log``).
        """
        if self.loggers is None:
            return
        try:
            self.loggers.info("log", line)
        except Exception as err:  # a diagnostic never stops the run
            self.counts["log_failures"] += 1
            if sum(e["stage"] == "log" for e in self.errors) < LOG_FAILURE_RECORDS:
                self._record("log", err, "line not logged")
