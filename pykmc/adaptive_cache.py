"""Conservative starting fields for Python ARTn, separate from direct cache hits.

One cache lives for a run. Only an ordinary refinement can teach it. Lookup
takes a snapshot before any result of the current batch is processed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import Future
from dataclasses import dataclass, fields
import hashlib
import math
import sys
from time import perf_counter
from typing import TYPE_CHECKING

from ase.geometry import wrap_positions
import numpy as np
from scipy.spatial import cKDTree

from .utils.geometry import push_towards

if TYPE_CHECKING:
    import pandas as pd

    from .config import Config
    from .manager import Manager
    from .py_artn import RefineResult
    from .result import ReconstructionOutput

# Research tolerances in Å, Å² and eV for adaptive starts only.
PATH = 0.02
FINAL_COMPONENT = 0.01
OMITTED_SQ = 1.0e-4
BARRIER = 0.0025
ENDPOINT = 0.05
RESIDUAL = 1e-3
MAX_BYTES = 64 * 1024**2


def _max(v: np.ndarray) -> float:
    return float(np.linalg.norm(v, axis=1).max(initial=0.0))


def _keep(squared: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Omit complete groups of the smallest equal-length vectors under one budget."""
    keep = np.zeros(len(squared), bool)
    keep[core] = True
    rest = np.sort(squared[~keep])
    n = np.searchsorted(np.cumsum(rest), OMITTED_SQ, side="right")
    if n < len(rest):
        keep |= squared >= rest[n]
    return keep


@dataclass(frozen=True)
class Placement:
    """Reference copy after symmetry and registration, before pre-relaxation."""

    reference: int
    barrier: float
    final: np.ndarray
    destination: np.ndarray
    turn: np.ndarray
    core_order: np.ndarray
    frozen: np.ndarray | None


@dataclass(frozen=True, slots=True)
class _Entry:
    identifier: int
    match: float
    validation: float
    protected: float
    whole: bool
    relative: np.ndarray
    species: np.ndarray
    state: np.ndarray
    core: np.ndarray
    destination: np.ndarray
    core_order: np.ndarray
    turn: np.ndarray
    retained: np.ndarray
    vectors: np.ndarray

    @property
    def size(self) -> int:
        return sys.getsizeof(self) + sum(
            sys.getsizeof(getattr(self, f.name)) for f in fields(self)
        )


@dataclass(frozen=True, slots=True)
class CheckedLanding:
    """Full endpoints of one placement, retained only until its draw fires."""

    initial: np.ndarray
    product: np.ndarray
    frozen: np.ndarray
    drop: float
    reverse: float
    reference: int
    centre: int

    @property
    def size(self) -> int:
        """Return the storage counted against the endpoint budget."""
        return self.initial.nbytes + self.product.nbytes + self.frozen.nbytes


@dataclass(frozen=True)
class _Start:
    identifier: int
    # The whole core, followed by the retained movable exterior in target ID order.
    core: np.ndarray
    outside: np.ndarray
    vectors: np.ndarray
    validation: float
    reach: float
    gap: float
    protected: float
    turn: tuple[float, ...]

    def bounds(
        self, trial: AdaptiveTrial, sites: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bound missing components using the per-vector guarantee, never as measured zeros.

        Rows follow `sites`, sorted target IDs holding the core and this exterior.
        """
        tol = self.protected
        low = np.full((len(sites), 3), -tol)
        high = -low
        # Every target ID is a site of a whole-cell field, already in row order
        whole = len(sites) == len(trial.positions)
        core = trial.core if whole else np.searchsorted(sites, trial.core)
        outside = self.outside if whole else np.searchsorted(sites, self.outside)
        low[core] = high[core] = self.core
        low[outside] = high[outside] = self.vectors
        return low, high


_Box = tuple[np.ndarray, np.ndarray, np.ndarray, float, float]


def _widen(
    box: _Box | None, first: _Start, other: _Start, trial: AdaptiveTrial
) -> tuple[_Box, float]:
    """Bound every pair of alternatives on the sites any of them moves.

    Every other site lies in the widest protected interval. Return the
    bounds and the largest diagonal of any site's component-wise range.
    """
    if box is None:
        sites = np.union1d(trial.core, first.outside)
        low, high = first.bounds(trial, sites)
        box = sites, low, high, -first.protected, first.protected
    sites, low, high, floor, ceiling = box
    grown = sites
    if len(sites) < len(trial.positions):
        grown = np.union1d(sites, other.outside)
    if len(grown) > len(sites):
        wider_low = np.full((len(grown), 3), floor)
        wider_high = np.full((len(grown), 3), ceiling)
        kept = np.searchsorted(grown, sites)
        wider_low[kept], wider_high[kept] = low, high
        sites, low, high = grown, wider_low, wider_high
    lower, upper = other.bounds(trial, sites)
    np.minimum(low, lower, out=low)
    np.maximum(high, upper, out=high)
    floor = min(floor, -other.protected)
    ceiling = max(ceiling, other.protected)
    spread = _max(high - low)
    if len(sites) < len(trial.positions):
        spread = max(spread, _max(np.full((1, 3), ceiling) - floor))
    return (sites, low, high, floor, ceiling), spread


class AdaptiveCache:
    """Hold provisional starts for fresh refinements. Never store an energy."""

    search = reverse = False

    def __init__(self, config: Config, cell: np.ndarray, pbc: np.ndarray) -> None:
        from .experimental import enabled

        if config.control.basin and not enabled(config, "adaptive_basins"):
            raise ValueError("Adaptive cache cannot be used with basins")
        self.config = config
        self.options = config.eventcache
        self.width = np.diag(np.asarray(cell, dtype=float)).copy()
        if not (
            np.all(pbc)
            and np.isfinite(self.width).all()
            and (self.width > 0).all()
            and np.array_equal(cell, np.diag(self.width))
        ):
            raise ValueError(
                "Adaptive event starts need a fully periodic orthorhombic cell"
            )
        self.entries: dict[int, list[_Entry]] = {}
        self.checked: dict[int, set[tuple[float, ...]]] = defaultdict(set)
        self.choices: list[dict] = []
        self.unpaired: dict[int, list[int]] = {}
        self.alerts: list[dict] = []
        self.suspect_since: int | None = None
        self.step = 1
        self.next_id = 0
        self.bytes = 0
        self.peak = 0
        self.guards: dict[int, CheckedLanding] = {}
        # This step's endpoint checks and their forces, by digest of every input.
        # They share the endpoint allowance with the guards and give way to them.
        self.landings: dict[bytes, tuple[CheckedLanding | None, list[float]]] = {}
        self.unheld: set[int] = set()
        self.landing_bytes = 0
        self.guard_bytes = 0
        self.next_guard = 0
        self.executions: list[dict] = []
        # exit choices and withdrawals of each basin build, reported when present
        self.exit_checks: list[dict] = []
        # ordinary competitors of the step's draw, saved before a basin
        self.draw_rows: list[dict] | None = None
        self.counts: Counter[str] = Counter()
        self.stores: list[dict] = []
        # Comparison sampling: KMC sets a generator of the step's seed each step.
        self.sampling: np.random.Generator | None = None
        # Requests of one minimum share each centre's arrays and periodic tree
        self.minimum: np.ndarray | None = None
        self.centres: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.trees: dict[int, cKDTree] = {}

    def centred(
        self, positions: np.ndarray, centre: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return read-only offsets and distances from a centre, and sorted distances."""
        if self.minimum is None or not np.array_equal(self.minimum, positions):
            self.minimum = positions.copy()
            self.centres.clear()
            self.trees.clear()
        if centre not in self.centres:
            relative = self.delta(positions - positions[centre])
            distance = np.linalg.norm(relative, axis=1)
            ranked = np.sort(distance)
            for a in (relative, distance, ranked):
                a.flags.writeable = False
            self.centres[centre] = relative, distance, ranked
        return self.centres[centre]

    def tree(self, trial: AdaptiveTrial) -> cKDTree:
        """Build one periodic tree per centre and minimum, from the shared offsets."""
        centre = int(trial.job["central_atom"])
        if centre not in self.trees:
            width = self.width
            self.trees[centre] = cKDTree(trial.relative % width % width, boxsize=width)
        return self.trees[centre]

    def delta(self, d: np.ndarray) -> np.ndarray:
        """Return displacement using the same periodic image on each axis."""
        return d - self.width * np.rint(d / self.width)

    def wrap(self, x: np.ndarray) -> np.ndarray:
        """Use the same image and lower-bound clamp as System.update_positions."""
        return np.maximum(wrap_positions(x, np.diag(self.width)), 0.0)

    def purge(self, references: set[int]) -> None:
        """Forget all starts associated with removed reference IDs."""
        for ref in references:
            for entry in self.entries.pop(ref, ()):
                self.checked.pop(entry.identifier, None)
                self.unpaired.pop(entry.identifier, None)
                self.bytes -= entry.size
                self.counts["purged"] += 1

    def execution_failed(
        self, reference: int, source: str | None, entry_id: int | None
    ) -> None:
        """Invalidate the complete reference on downstream rejection."""
        if isinstance(source, str) and source == "adaptive" and entry_id is not None:
            self.counts["failed_adaptive"] += 1
            self.invalidate(reference, entry_id, "execution")
        elif reference in self.entries:
            self.invalidate(reference, None, "ordinary execution")

    def invalidate(self, reference: int, identifier: int | None, reason: str) -> None:
        """Flag unchecked uses of every entry that is about to be withdrawn."""
        steps = sorted(
            {
                step
                for entry in self.entries.get(reference, ())
                for step in self.unpaired.get(entry.identifier, ())
            }
        )
        if steps:
            self.suspect_since = min(self.suspect_since or self.step, steps[0])
        self.alerts.append(
            dict(
                reference=int(reference),
                id=None if identifier is None else int(identifier),
                reason=reason,
                unpaired_steps=steps,
            )
        )
        self.purge({reference})

    def exit_batch(self) -> AdaptiveCache:
        """Read the starts and qualified turns for one basin build, without changing them.

        Only ordinary refinements teach the run's cache. A disagreement can
        withdraw sibling exit choices in this build, never an already priced
        competitor. No step guard, random stream or draw is shared.
        """
        batch = AdaptiveCache(self.config, np.diag(self.width), np.ones(3, bool))
        batch.entries = {ref: list(entries) for ref, entries in self.entries.items()}
        batch.bytes = self.bytes
        batch.checked.update({i: set(turns) for i, turns in self.checked.items()})
        return batch

    def record_exits(self, batch: AdaptiveCache) -> None:
        """Report exit work separately from ordinary lookup and execution."""
        self.counts.update({f"basin_{k}": v for k, v in batch.counts.items()})
        self.exit_checks.append(dict(choices=batch.choices, withdrawn=batch.alerts))

    def hold(self, landing: CheckedLanding) -> int | None:
        """Bound the additional full endpoint arrays independently of the entries.

        Guards reserve the allowance in submission order, whatever is memoized.
        Then drop memoized landings no guard holds until both fit together.
        """
        if self.guard_bytes + landing.size > MAX_BYTES:
            self.counts["guard_capacity"] += 1
            return None
        key = self.next_guard
        self.next_guard += 1
        self.guards[key] = landing
        self.guard_bytes += landing.size
        if id(landing) in self.unheld:
            self.unheld.discard(id(landing))
            self.landing_bytes -= landing.size
        for digest, (kept, _) in list(self.landings.items()):
            if self.guard_bytes + self.landing_bytes <= MAX_BYTES:
                break
            if kept is not None and id(kept) in self.unheld:
                del self.landings[digest]
                self.unheld.discard(id(kept))
                self.landing_bytes -= kept.size
        return key

    def release(self) -> None:
        """Forget the memoized checks once every request of the batch is resolved."""
        self.landings.clear()
        self.unheld.clear()
        self.landing_bytes = 0

    def memoize(
        self, digest: bytes, landing: CheckedLanding | None, forces: list
    ) -> None:
        """Keep a check for identical requests only if it fits beside the guards."""
        if landing is None:
            self.landings[digest] = landing, forces
        elif self.guard_bytes + self.landing_bytes + landing.size <= MAX_BYTES:
            self.landings[digest] = landing, forces
            self.unheld.add(id(landing))
            self.landing_bytes += landing.size

    def verify_execution(
        self,
        key: int
        | tuple[CheckedLanding, frozenset[int], float | None, np.ndarray]
        | None,
        placement: tuple[int, int, bool],
        target: tuple[np.ndarray, np.ndarray],
        origin: np.ndarray,
        result: ReconstructionOutput,
    ) -> bool:
        """Compare the actual group relaxation with the pre-selection check.

        `key` is this step's guard, or for a held basin exit its saved
        landing, protected zone, the energy of the assembled saddle and the
        saved source. Only the footprint is restored before a held exit
        fires, so its protected atoms are compared with the saved source.
        """
        reference, centre, warm = placement
        core, final = target
        held = key if isinstance(key, tuple) else None
        guard = held[0] if held is not None else self.guards.get(key)
        report: dict = dict(
            reference=int(reference), centre=int(centre), warm=warm, passed=False
        )
        self.executions.append(report)
        if held is not None:
            report["basin_exit"] = True
        x0, x1 = result.min1_positions, result.min2_positions
        e0, e1 = result.min1_etot, result.min2_etot
        if (
            guard is None
            or guard.reference != reference
            or guard.centre != centre
            or e0 is None
            or not np.isfinite([e0, e1]).all()
            or any(
                x.shape != origin.shape or not np.isfinite(x).all() for x in (x0, x1)
            )
        ):
            return False
        delta = self.delta
        initial, product = guard.initial, guard.product
        start = origin
        if held is not None:
            saddle_energy = held[2]
            if saddle_energy is None or not np.isfinite(saddle_energy):
                return False
            forward_error = float(saddle_energy - e0 - (guard.reverse - guard.drop))
            reverse_error = float(saddle_energy - e1 - guard.reverse)
            report.update(
                forward_error_eV=forward_error, reverse_error_eV=reverse_error
            )
            if (
                saddle_energy <= max(e0, e1)
                or max(abs(forward_error), abs(reverse_error)) > BARRIER
            ):
                return False
            # Independent moves may have changed the background since the
            # draw. Require absolute endpoints in the protected zone and
            # the same labelled displacement elsewhere, including bystanders.
            background = np.ones(len(origin), bool)
            background[list(held[1])] = False
            offset = np.zeros_like(origin)
            offset[background] = delta(origin[background] - initial[background])
            initial, product = initial + offset, product + offset
            start = origin.copy()
            start[~background] = held[3][~background]
        source_error = _max(delta(x0 - initial))
        product_error = _max(delta(x1 - product))
        target_error = _max(delta(x1[core] - final))
        drop_error = float((e0 - e1) - guard.drop)
        limit = min(ENDPOINT, self.config.psr.matching_score_thr)
        frozen = guard.frozen
        passed = bool(
            source_error <= limit
            and product_error <= limit
            and target_error <= limit
            and _max(delta(x0 - start)) <= limit
            and _max(delta(x1 - start)) > ENDPOINT
            and _max(delta(x1 - x0)) > ENDPOINT
            and abs(drop_error) <= BARRIER
            and guard.reverse + drop_error > 0
            and all(_max(delta(x[frozen] - origin[frozen])) <= 1e-8 for x in (x0, x1))
        )
        report.update(
            source_error_A=source_error,
            product_error_A=product_error,
            target_error_A=target_error,
            drop_error_eV=drop_error,
            passed=passed,
        )
        return passed

    def record_draw(self, table: pd.DataFrame, selected: int | None) -> list[dict]:
        """Save the step's warm rows that survived deduplication, once per step.

        Called before a basin can replace the active table, and otherwise
        when the step is reported. ``selected`` is the drawn row, or None.
        Returns the saved rows.
        """
        if self.draw_rows is None:
            self.draw_rows = []
            if "cache_source" in table:
                warm = table.loc[table["cache_source"] == "adaptive"]
                for idx, row in warm.iterrows():
                    self.draw_rows.append(
                        dict(
                            active_index=int(idx),
                            id=int(row["cache_entry_id"]),
                            reference=int(row["num_reference_event"]),
                            centre=int(row["atom_index"]),
                            barrier_eV=float(row["energy_barrier"]),
                            rate_per_ps=float(row["k"]),
                            selected=bool(idx == selected),
                        )
                    )
        return self.draw_rows

    def take_step_info(self) -> dict:
        """Report work including failures and checks. Entries persist across steps."""
        info: dict = {
            key: 0
            for key in (
                "hits",
                "misses",
                "stored",
                "refusals",
                "fallbacks",
                "audited",
                "accepted",
            )
        }
        info.update(self.counts)
        info.update(
            strategy=self.options.strategy,
            entries=sum(map(len, self.entries.values())),
            entry_bytes=self.bytes,
            peak_entry_bytes=self.peak,
            endpoint_array_bytes=self.landing_bytes
            + sum({id(g): g.size for g in self.guards.values()}.values()),
            endpoint_array_limit=MAX_BYTES,
            execution_checks=self.executions,
            adaptive_stores=self.stores,
            adaptive_choices=self.choices,
            adaptive_alerts=self.alerts,
            suspect_since_step=self.suspect_since,
        )
        if self.exit_checks:
            info["basin_exit_checks"] = self.exit_checks
            self.exit_checks = []
        self.counts.clear()
        self.guards.clear()
        self.release()
        self.minimum = None
        self.centres.clear()
        self.trees.clear()
        self.guard_bytes = 0
        self.executions = []
        self.draw_rows = None
        self.alerts = []
        self.step += 1
        self.stores = []
        self.choices = []
        return info

    def store(self, trial: AdaptiveTrial, vectors: np.ndarray) -> None:
        """Choose recognition, validation and retained motion independently for each event."""
        if sum(map(len, self.entries.values())) >= self.options.max_entries:
            self.counts["not_stored_full"] += 1
            return
        core = trial.core
        rcut = self.config.atomicenvironment.rcut
        if rcut is None:
            raise ValueError("Adaptive cache requires rcut")
        rel = trial.relative
        d = np.linalg.norm(rel, axis=1)
        sq = np.einsum("ij,ij->i", vectors, vectors)
        keep = _keep(sq, core)
        # The aggregate budget alone can discard individual vectors large
        # enough to execute. Never truncate those in the stored start.
        protected = min(0.001, self.config.reconstruction.saddle_disp_thr)
        keep |= np.linalg.norm(vectors, axis=1) > protected
        order = np.argsort(sq)
        shells = np.bincount(np.floor(d[order]).astype(int), weights=sq[order])
        # First complete one-Å shell containing 90% of the squared motion.
        match = max(
            # Use the actual rcut, never an observed atom distance plus epsilon:
            # numerical noise otherwise drops the outermost core atom on replay.
            max(rcut, float(d[core].max())) + 1e-9,
            float(1 + np.searchsorted(np.cumsum(shells), 0.9 * math.fsum(sq))),
        )
        # Include a neighbour shell beyond the retained field and cover the
        # movable boundary. If that sphere cannot be unique, map the cell.
        guard = self.config.atomicenvironment.rnei
        extent = max(match, float(d[keep].max()), trial.job["relax_radius"] or 0.0)
        validation = float(math.ceil(extent + guard))
        whole = 2 * validation >= self.width.min()
        include = np.ones(len(rel), bool) if whole else d < validation
        local = np.flatnonzero(include)
        # Both NumPy selectors preserve local atom order. A dense field
        # needs less memory with one boolean per validated site.
        retained = keep[local]
        if np.count_nonzero(retained) * np.dtype(np.intp).itemsize <= retained.nbytes:
            retained = np.flatnonzero(retained).copy()
        retained.flags.writeable = False
        q = trial.placement
        entry = _Entry(
            self.next_id,
            match,
            validation,
            protected,
            whole,
            rel[local],
            trial.species[local],
            trial.state[local],
            np.searchsorted(local, core),
            q.destination.copy(),
            q.core_order.copy(),
            q.turn.copy(),
            retained,
            vectors[keep],
        )
        if self.bytes + entry.size > MAX_BYTES:
            self.counts["not_stored_full"] += 1
            return
        self.entries.setdefault(q.reference, []).append(entry)
        self.bytes += entry.size
        self.peak = max(self.peak, self.bytes)
        self.next_id += 1
        self.counts["stored"] += 1
        self.stores.append(
            dict(
                id=entry.identifier,
                reference=int(q.reference),
                match_A=match,
                protected_A=protected,
                validation_A=None if whole else validation,
                whole_cell=bool(whole),
                sites=len(local),
                vectors=len(entry.vectors),
                index_format="mask" if retained.dtype == bool else "indices",
                index_bytes=retained.nbytes,
                omitted_A2=float(sq[~keep].sum()),
                max_omitted_A=float(np.sqrt(sq[~keep].max(initial=0.0))),
                entry_bytes=entry.size,
            )
        )

    def guard_channels(self, contexts: list[dict], manager: Manager) -> None:
        """Keep ordinary results where a change could merge active-table channels.

        Check ordinary rows with the same centre and final state before
        table deduplication, and overlapping copies of symmetric references.
        A protected channel always needs its ordinary control, so queue it now
        beside the batch instead of later on one worker.
        """
        by_centre = defaultdict(list)
        by_ref = defaultdict(list)
        for ctx in contexts:
            if "central_atom" in ctx:
                by_centre[ctx["central_atom"]].append(ctx)
                by_ref[ctx["num_reference_event"]].append(ctx)
        for group in by_ref.values():
            symmetric = len({c["central_atom"] for c in group}) < len(group)
            for ctx in group:
                trial = ctx.get("adaptive")
                if trial is None or trial.start is None:
                    continue
                centre = ctx["central_atom"]
                # The neighbours at a given centre have one order in this step.
                same = any(
                    other is not ctx
                    and _max(
                        self.delta(ctx["min2_positions"] - other["min2_positions"])
                    )
                    < self.config.psr.matching_score_thr
                    for other in by_centre[centre]
                )
                overlap = symmetric and any(
                    other["central_atom"] != centre
                    and (
                        other["central_atom"] in ctx["neighbors"]
                        or centre in other["neighbors"]
                    )
                    for other in group
                )
                if same or overlap:
                    trial.collision = True
                    self.counts["protected_channels"] += 1
                    if not trial.compare:
                        trial.queued = manager.py_artn_refine(**trial.job)

    def lookup(self, trial: AdaptiveTrial) -> _Start | None:
        """Consider every compatible entry before choosing a path."""
        entries = self.entries.get(trial.placement.reference, ())
        if not entries:
            self.counts["misses"] += 1
            return None
        tree = self.tree(trial)
        best = None
        box = None
        reach, validation = 0.0, math.inf
        for entry in entries:
            mapped = trial.map_entry(entry, tree)
            if mapped is None:
                continue
            reach = max(reach, mapped.reach)
            validation = min(validation, mapped.validation)
            if best is None:
                best = mapped
                continue
            # The union of retained sites must lie inside every verified map.
            self.counts["alternatives"] += 1
            box, spread = _widen(box, best, mapped, trial)
            if reach >= validation or spread > PATH:
                trial.eligible = False
                self.counts["ambiguous_path"] += 1
                self.counts["refusals"] += 1
                return None
            if mapped.gap < best.gap:
                best = mapped
        if best is None:
            self.counts["refusals"] += 1
        else:
            self.counts["hits"] += 1
        return best


class AdaptiveTrial:
    """One immutable ordinary request and a possible alternative starting field."""

    def __init__(
        self,
        cache: AdaptiveCache,
        placement: Placement,
        *,
        exit_target: np.ndarray | None = None,
    ) -> None:
        self.cache = cache
        self.placement = placement
        # A basin exit's built product: its ordinary request always runs first.
        self.exit_target = exit_target
        self.counts = cache.counts
        self.used: int | None = None
        self.guard_id: int | None = None
        self.control: RefineResult | None = None
        self.choice: dict = {}
        self.residuals: list[float] = []
        self.extra_runs = 0
        self.sample = False
        self.collision = False
        self.compare = cache.options.strategy == "adaptive_check" or cache.options.audit
        self.start: _Start | None = None
        self.job: dict = {}
        self.queued: Future | None = None

    def submit(self, manager: Manager, job: dict) -> Future:
        """Submit on the main thread after one ordinary seed draw."""
        begin = perf_counter()
        self.job = job
        self.core = np.asarray(job["saddle_idx"], int)
        self.positions = job["positions"]
        self.species = np.asarray(job["types"], dtype=str)
        self.relative, self.distance, self.ranked = self.cache.centred(
            self.positions, int(job["central_atom"])
        )
        self.state = np.zeros(len(self.positions), np.int8)
        self.state[job["movable"]] = 1
        if self.placement.frozen is not None:
            self.state[self.placement.frozen] = 2
        self.eligible = bool(
            np.all(job["pbc"])
            and np.array_equal(job["cell"], np.diag(self.cache.width))
            and np.isfinite(self.placement.barrier)
            and all(
                np.isfinite(v).all()
                for v in (
                    self.positions,
                    job["saddle_positions"],
                    self.placement.destination,
                    self.placement.final,
                    self.placement.turn,
                )
            )
        )
        if self.eligible:
            self.start = self.cache.lookup(self)
        else:
            self.counts["refusals"] += 1
        self.counts["mapping_ns"] += int((perf_counter() - begin) * 1e9)
        if (
            self.start is not None
            and self.start.turn not in self.cache.checked[self.start.identifier]
        ):
            self.compare = True
            self.counts["first_checks"] += 1
        if self.start is not None and not self.compare:
            # Even an unselected rate competes with a live exit. Compare
            # every candidate in basin runs, including subsequent hits.
            self.sample = (
                self.cache.config.control.basin or self.cache.sampling.random() < 0.10
            )
            if self.exit_target is None:
                return manager.py_artn_refine(**self._candidate())
        return manager.py_artn_refine(**self.job)

    def _ordinary(self, manager: Manager) -> RefineResult:
        """Wait for the unmodified request, submitting it only if not yet queued."""
        if self.queued is None:
            return manager.py_artn_refine(**self.job).result()
        return self.queued.result()

    def _candidate(self) -> dict:
        start = self.start
        assert start is not None
        outside = start.outside
        wrap = self.cache.wrap
        return dict(
            self.job,
            saddle_positions=wrap(self.positions[self.core] + start.core),
            outer_start=(outside, wrap(self.positions[outside] + start.vectors)),
        )

    def _turn(self, e: _Entry) -> np.ndarray | None:
        """Use the registered turn only if it preserves each periodic image."""
        r = e.turn.T @ self.placement.turn
        eye = np.eye(3)
        if not np.allclose(r.T @ r, eye, rtol=0, atol=1e-6):
            return None
        if self.cache.options.orientation == "same":
            return eye if _max(e.vectors @ r - e.vectors) <= PATH else None
        if not e.whole:
            return r
        # A whole-cell turn must map lattice translations to translations.
        # Snap numerical noise in a fitted signed permutation only if this
        # changes every site by at most 1% of the pairing tolerance.
        width = self.cache.width
        signed = np.rint(r)
        drift = np.linalg.norm(r - signed, ord=2) * np.linalg.norm(width)
        if (
            drift > self.cache.options.position_tol * 0.01
            or not np.array_equal(signed.T @ signed, eye)
            or not np.array_equal(abs(signed) @ width, width)
        ):
            return None
        return signed

    def _partners(
        self, e: _Entry, tree: cKDTree, turn: np.ndarray
    ) -> np.ndarray | None:
        width = self.cache.width
        tol = self.cache.options.position_tol
        dist, indices = tree.query(
            (e.relative @ turn) % width % width, k=2, distance_upper_bound=tol + 1.0e-12
        )
        if np.any(dist[:, 0] >= tol) or np.any(dist[:, 1] <= tol):
            self.counts["partner_rejected"] += 1
            return None
        partner = indices[:, 0]
        if len(np.unique(partner)) != len(partner):
            self.counts["duplicate_partner"] += 1
            return None
        if not (
            np.array_equal(self.species[partner], e.species)
            and np.array_equal(self.state[partner], e.state)
        ):
            self.counts["species_or_state_rejected"] += 1
            return None
        src = np.linalg.norm(e.relative, axis=1)
        for radius in (e.match, np.inf if e.whole else e.validation):
            # Distinct partners inside radius, as many as target atoms inside it
            inside = partner[src < radius]
            if len(inside) != np.searchsorted(self.ranked, radius) or not np.all(
                self.distance[inside] < radius
            ):
                self.counts["boundary_rejected"] += 1
                return None
        if e.retained.dtype == bool and (
            e.retained.shape != partner.shape
            or np.count_nonzero(e.retained) != len(e.vectors)
            or not e.retained[e.core].all()
        ):
            self.counts["mask_rejected"] += 1
            return None
        return partner

    def map_entry(self, e: _Entry, tree: cKDTree) -> _Start | None:
        """Map the source, core and exterior under one registered transformation."""
        turn = self._turn(e)
        q = self.placement
        if turn is None or len(q.core_order) != len(e.core_order):
            self.counts["turn_or_size_rejected"] += 1
            return None
        order = np.argsort(q.core_order)[e.core_order]
        if np.max(abs(q.destination[order] - e.destination @ turn)) > FINAL_COMPONENT:
            self.counts["destination_rejected"] += 1
            return None
        partner = self._partners(e, tree, turn)
        if partner is None:
            self.counts["map_rejected"] += 1
            return None
        if not np.array_equal(partner[e.core], self.core[order]):
            self.counts["registration_rejected"] += 1
            return None
        moved = partner[e.retained]
        vectors = e.vectors @ turn
        order = np.argsort(moved)
        core = vectors[order[np.searchsorted(moved[order], self.core)]]
        supplied = self.cache.delta(
            self.job["saddle_positions"] - self.positions[self.core]
        )
        gap = _max(core - supplied)
        if gap > PATH:
            self.counts["path_rejected"] += 1
            return None
        outside = order[
            (self.state[moved[order]] == 1) & ~np.isin(moved[order], self.core)
        ]
        return _Start(
            e.identifier,
            core,
            moved[outside],
            vectors[outside],
            math.inf if e.whole else e.validation,
            _max(self.relative[moved]),
            gap,
            e.protected,
            tuple(turn.ravel().tolist()),
        )

    def _field(self, raw: RefineResult) -> np.ndarray | None:
        if (
            not raw.success
            or raw.saddle_positions is None
            or raw.saddle_positions.shape != self.positions.shape
        ):
            return None
        if (
            raw.barrier is None
            or raw.curvature is None
            or raw.e_saddle is None
            or raw.e_start is None
            or not np.isfinite(
                [raw.barrier, raw.curvature, raw.e_saddle, raw.e_start]
            ).all()
            or raw.curvature >= 0
            or raw.barrier <= 0
            or abs(raw.e_saddle - raw.e_start - raw.barrier) > 1.0e-7
            or abs(raw.barrier - self.placement.barrier)
            > self.cache.config.eventsearch.refined_energy_thr
        ):
            return None
        delta = self.cache.delta(raw.saddle_positions - self.positions)
        if not np.isfinite(delta).all() or _max(delta[self.state != 1]) > 1.0e-8:
            return None
        delta[self.state != 1] = 0
        return delta

    def _charge(self, kind: str, raw: RefineResult) -> None:
        self.counts[kind + "_calls"] += int(raw.force_calls)
        self.counts[kind + "_attempts"] += len(raw.attempts)
        self.counts["prerelax_iterations"] += int(raw.prerelax_iterations or 0)

    def _land(
        self, manager: Manager, raw: RefineResult, field: np.ndarray
    ) -> CheckedLanding | None:
        """Check the executed field with the actual core and threshold, before selection.

        Within one step, a request identical in every input reuses the outcome
        and the endpoint forces of the first check instead of relaxing again.
        """
        if raw.e_start is None or raw.e_saddle is None:
            return None
        key = hashlib.blake2b(digest_size=32)
        for a in (self.positions, field, self.placement.final, self.state, self.core):
            a = np.ascontiguousarray(a)
            key.update(f"{a.dtype}{a.shape}".encode())
            key.update(a.tobytes())
        key.update(
            repr(
                (
                    float(raw.e_start),
                    float(raw.e_saddle),
                    int(self.placement.reference),
                    int(self.job["central_atom"]),
                    np.asarray(self.job["cell"], float).tolist(),
                    list(self.job["types"]),
                    self.exit_target is not None,
                )
            ).encode()
        )
        digest = key.digest()
        if digest in self.cache.landings:
            self.counts["endpoint_checks_shared"] += 1
            landing, residuals = self.cache.landings[digest]
            self.residuals.extend(residuals)
            return landing
        known = len(self.residuals)
        landing = self._relax_endpoints(manager, raw, field)
        self.cache.memoize(digest, landing, self.residuals[known:])
        return landing

    def _relax_endpoints(
        self, manager: Manager, raw: RefineResult, field: np.ndarray
    ) -> CheckedLanding | None:
        """Relax both pushes of the field on the separate engine and check them."""
        assert raw.e_start is not None and raw.e_saddle is not None
        cfg = self.cache.config
        core = self.core
        rec = cfg.reconstruction
        keep = np.linalg.norm(field, axis=1) > rec.saddle_disp_thr
        keep[core] = True
        pose = self.positions.copy()
        pose[keep] = self.cache.wrap(pose[keep] + field[keep])
        cell = self.job["cell"]
        first = push_towards(pose, self.positions, rec.push_fraction, cell)
        second = pose.copy()
        second[core] = push_towards(
            pose[core], self.placement.final, rec.push_fraction, cell
        )
        endpoints = []
        for guess in (first, second):
            self.counts["endpoint_minimizations"] += 1
            x, energy = manager.global_minimize_with_results(
                config=cfg, positions=guess, types=self.job["types"]
            )
            if (
                x.shape != pose.shape
                or not np.isfinite(x).all()
                or not np.isfinite(energy)
                or energy >= raw.e_saddle
            ):
                return None
            # A minimiser can stop early even at the expected energy.
            forces = manager.global_get_forces()
            self.counts["endpoint_force_checks"] += 1
            frozen = self.state == 2
            if forces.shape != pose.shape or not np.isfinite(forces).all():
                self.counts["failed_residual_or_frozen"] += 1
                return None
            residual = _max(forces[~frozen])
            self.residuals.append(residual)
            if (
                residual >= RESIDUAL
                or _max(self.cache.delta(x[frozen] - self.positions[frozen])) > 1e-8
            ):
                self.counts["failed_residual_or_frozen"] += 1
                return None
            endpoints.append((x.copy(), float(energy)))
        (x0, e0), (x1, e1) = endpoints
        delta = self.cache.delta
        bad_saddle = False
        if self.exit_target is not None:
            # Check the saddle as assembled for firing. It omits small
            # exterior vectors, so its energy can differ from the worker's.
            self.counts["saddle_energy_checks"] += 1
            energy = manager.group_get_total_energy(positions=pose)
            if (
                energy is None
                or not np.isfinite(energy)
                or energy <= max(e0, e1)
                or abs(energy - raw.e_saddle) > BARRIER
            ):
                self.counts["different_assembled_saddle"] += 1
                bad_saddle = True
        limit = min(ENDPOINT, cfg.psr.matching_score_thr)
        if (
            bad_saddle
            or _max(delta(x0 - self.positions)) > limit
            or abs(raw.e_start - e0) > BARRIER
            or _max(delta(x1[core] - self.placement.final)) > limit
            or _max(delta(x1 - self.positions)) <= ENDPOINT
            or _max(delta(x1 - x0)) <= ENDPOINT
        ):
            return None
        return CheckedLanding(
            x0,
            x1,
            np.flatnonzero(frozen),
            e0 - e1,
            float(raw.e_saddle - e1),
            self.placement.reference,
            int(self.job["central_atom"]),
        )

    def _agrees(
        self,
        manager: Manager,
        candidate: RefineResult,
        ordinary: RefineResult,
        landed: CheckedLanding,
    ) -> CheckedLanding | None:
        ref = self._field(ordinary)
        if (
            ref is None
            or ordinary.saddle_positions is None
            or candidate.saddle_positions is None
            or ordinary.barrier is None
            or candidate.barrier is None
        ):
            self._disagreed("invalid_control")
            return None
        delta = self.cache.delta
        if _max(delta(ordinary.saddle_positions - candidate.saddle_positions)) > PATH:
            self._disagreed("different_saddle")
            return None
        if abs(ordinary.barrier - candidate.barrier) > BARRIER:
            self._disagreed("different_barrier")
            return None
        if self._basin_membership_changed(ordinary, candidate):
            return None
        other = self._land(manager, ordinary, ref)
        # A basin graph already names its product. Compare both descents on
        # all atom IDs, with no endpoint refit.
        limit = min(ENDPOINT, self.cache.config.psr.matching_score_thr)
        if (
            other is not None
            and self.exit_target is not None
            and any(
                _max(delta(endpoint.product - self.exit_target)) > limit
                for endpoint in (other, landed)
            )
        ):
            self._disagreed("different_basin_target")
            other = None
        if (
            other is not None
            and _max(delta(other.initial - landed.initial)) <= ENDPOINT
            and _max(delta(other.product - landed.product)) <= ENDPOINT
            and abs(other.reverse - landed.reverse) <= BARRIER
        ):
            return other
        self._disagreed("different_endpoints")
        return None

    def _disagreed(self, reason: str) -> None:
        """Count why a paired start disagreed, in basin runs only.

        A run without basins keeps the step report it had before these counts.
        """
        if self.cache.config.control.basin:
            self.counts[reason] += 1

    def _check_start(
        self, manager: Manager, raw: RefineResult
    ) -> CheckedLanding | None:
        field = self._field(raw)
        start = self.start
        assert start is not None
        supplied = self.cache.delta(
            self.job["saddle_positions"] - self.positions[self.core]
        )
        if (
            field is None
            or _max(field[self.core] - start.core) > PATH
            or _max(field[self.core] - supplied) > PATH
            or _max(field[start.outside] - start.vectors) > PATH
        ):
            self.counts["rejected_refinement"] += 1
            return None
        omitted = np.ones(len(field), bool)
        omitted[self.core] = False
        omitted[start.outside] = False
        if _max(field[omitted]) + start.protected > PATH:
            self.counts["unexpected_exterior"] += 1
            return None
        landed = self._land(manager, raw, field)
        if landed is None:
            self.counts["rejected_endpoint"] += 1
        return landed

    def finish(self, manager: Manager, first: RefineResult) -> RefineResult:
        """Finish on the coordinator in submit order. The MPI callback thread must never wait."""
        if self.start is None:
            self._charge("ordinary", first)
            if self.exit_target is not None:
                return first
            field = self._field(first) if self.eligible else None
            if field is not None:
                self.cache.store(self, field)
            else:
                self.counts["not_stored_invalid"] += 1
            return first
        entry_id = self.start.identifier
        ref = self.placement.reference
        if not any(e.identifier == entry_id for e in self.cache.entries.get(ref, ())):
            # An earlier resolution in this batch withdrew a shared entry.
            self.counts["stale"] += 1
            self.counts["fallbacks"] += 1
            if not self.compare and self.exit_target is None:
                self._charge("candidate", first)
                self.extra_runs = 1
                first = self._ordinary(manager)
            self._charge("ordinary", first)
            return first
        result = self._resolve(manager, first, entry_id)
        self.choice = dict(
            id=entry_id,
            reference=int(ref),
            centre=int(self.job["central_atom"]),
            turn=list(self.start.turn),
            gap_A=self.start.gap,
            endpoint_max_forces=self.residuals,
            sampled=bool(self.sample),
            paired=self.extra_runs > 0,
            accepted=False,
        )
        self.cache.choices.append(self.choice)
        return result

    def finalize(self, manager: Manager, result: RefineResult) -> RefineResult:
        """Recheck the entire batch for withdrawal before emitting any warm results."""
        if self.used is None:
            return result
        sources = self.cache.entries.get(self.placement.reference, ())
        if not any(e.identifier == self.used for e in sources):
            self.used = None
            self.guard_id = None
            self.counts["stale"] += 1
            self.counts["fallbacks"] += 1
            if self.control is None:
                self.extra_runs += 1
                self.control = self._ordinary(manager)
                self._charge("ordinary", self.control)
                self.choice["paired"] = True
            return self.control
        if not self.sample:
            self.cache.unpaired.setdefault(self.used, []).append(self.cache.step)
            self.counts["unpaired"] += 1
        self.choice["accepted"] = True
        self.counts["accepted"] += 1
        return result

    def _hold_control(self, control: CheckedLanding, entry_id: int) -> None:
        """Qualify a new turn only if its control can be checked at firing.

        A basin exit never qualifies a turn: only ordinary refinements teach
        the run's cache.
        """
        assert self.start is not None
        if self.exit_target is not None:
            return
        self.guard_id = self.cache.hold(control)
        if self.guard_id is not None:
            self.cache.checked[entry_id].add(self.start.turn)

    def _resolve(
        self, manager: Manager, first: RefineResult, entry_id: int
    ) -> RefineResult:
        if self.compare or self.exit_target is not None:
            self.extra_runs = 1
            candidate = manager.py_artn_refine(**self._candidate()).result()
            ordinary = first
        else:
            candidate = first
            ordinary = None
        self._charge("candidate", candidate)
        control = None
        reason = "path or endpoint"
        landed = self._check_start(manager, candidate)
        if (
            self.compare
            or self.sample
            or self.collision
            or landed is None
            or self.exit_target is not None
        ):
            if ordinary is None:
                self.extra_runs = 1
                ordinary = self._ordinary(manager)
            self._charge("ordinary", ordinary)
            if landed is not None:
                self.counts["audited"] += 1
                control = self._agrees(manager, candidate, ordinary, landed)
                if control is None:
                    self.counts["audit_failed"] += 1
                    reason = "paired disagreement"
                    landed = None
                else:
                    self.counts["paired_pass"] += 1
        if landed is None:
            self.counts["fallbacks"] += 1
            self.cache.invalidate(self.placement.reference, entry_id, reason)
            assert ordinary is not None
            return ordinary
        if self.compare or self.collision:
            assert control is not None and ordinary is not None
            self._hold_control(control, entry_id)
            return ordinary
        self.guard_id = self.cache.hold(landed)
        if self.guard_id is None:
            self.counts["fallbacks"] += 1
            if ordinary is None:
                self.extra_runs = 1
                ordinary = self._ordinary(manager)
                self._charge("ordinary", ordinary)
            return ordinary
        self.control = ordinary
        self.used = entry_id
        return candidate

    def _basin_membership_changed(
        self, ordinary: RefineResult, candidate: RefineResult
    ) -> bool:
        """Return whether a paired start changes what a basin run reads.

        Small continuous discrepancies can still change the strict trigger
        threshold or add an atom to a competing event's shell. Without basins
        nothing is checked.
        """
        cfg = self.cache.config
        if not cfg.control.basin:
            return False
        threshold = cfg.basin.energy_thr
        if (ordinary.barrier < threshold) != (candidate.barrier < threshold):
            self.counts["different_trigger"] += 1
            return True
        delta = self.cache.delta
        limit = cfg.reconstruction.saddle_disp_thr
        cold = (
            np.linalg.norm(delta(ordinary.saddle_positions - self.positions), axis=1)
            > limit
        )
        warm = (
            np.linalg.norm(delta(candidate.saddle_positions - self.positions), axis=1)
            > limit
        )
        changed = cold != warm
        changed[self.core] = False
        if changed.any():
            self.counts["different_exterior"] += 1
            return True
        return False
