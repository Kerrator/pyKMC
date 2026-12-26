"""Module implementing the Refinement class that deals with the event refinement procedure.

`[EventSearch] refine_style` picks the refiner: pARTn or Python ARTn.
"""

from .result import Result, EventRefinementOutput, ErrorInfo, ErrorType, Err, Ok
from .psr import PointSetRegistration
from .utils import geometry
from .config import Config
from .system import System
from .neighbors_list import NeighborsList
from .log import LogKMC
from .atomic_environment import AtomicEnvironment, frozen_atom_indices
from .manager import Manager
from .rng import draw_seed
from .py_artn import RefineResult
from .symmetries import native_copies
from .eventsearch import state_defect_volumes
from .eventsearch.strategies.py_artn import (
    py_artn_force_options,
    py_artn_refine_options,
)
from .eventsearch.strategies.dimer import _then, movable_atom_indices
from collections import Counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Optional
from . import constants
import ase.geometry
import logging
import sys
import math
import numpy as np
import pandas as pd
import concurrent.futures

if TYPE_CHECKING:
    from .adaptive_cache import AdaptiveCache, AdaptiveTrial
    from .event_cache import EventCache, Hit, Sphere
    from .region.defect_volume import DefectSelection, DefectVolumes

# Spawn key of the refinement seeds' child of the [Control] seed.


def displaced_outer_atoms(
    system: System,
    saddle_positions: np.ndarray,
    neighbors: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return displaced atoms outside the ordered shell and all minimum-image vectors."""
    displacements, distances = geometry.minimum_image(
        saddle_positions - system.positions, system.cell, system.pbc
    )
    displaced = distances > threshold
    displaced[neighbors] = False
    return np.flatnonzero(displaced), displacements


def draw_refine_seeds(rng: np.random.Generator, config: Config) -> list[int]:
    """Draw the ``r_max_attempts`` seeds of one Python ARTn refinement.

    One task seed comes from the step's generator, as for a pARTn refinement
    (:func:`pykmc.rng.draw_seed`); attempt ``n`` uses that seed plus ``n``.
    """
    seed = draw_seed(rng)
    return [seed + attempt for attempt in range(config.partn.r_max_attempts)]


def _onto_site(
    config: Config,
    positions: np.ndarray,
    types: Any,
    cell: Any,
    neighbors: np.ndarray,
    at_idx: int,
    dfevent: pd.Series,
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Register a reference event's start onto a site, its move atom onto `at_idx`.

    Return the map of the event's positions to those of `neighbors`, or None if the
    start does not register.
    """
    initial = dfevent.at["initial_positions"]
    if len(initial) != len(neighbors):
        return None
    coords = geometry.unwrap_relative_to(positions[neighbors], positions[at_idx], cell)
    if config.atomicenvironment.atom_coloring_mode == "full":
        site_types = list(np.array(types)[neighbors])
        reference_types = list(dfevent.at["types"])
    else:
        site_types = reference_types = ["X"] * len(coords)
    result_psr = PointSetRegistration.create(
        config.psr.style, config=config.ira
    ).match_and_check(
        len(coords),
        site_types,
        coords,
        len(initial),
        reference_types,
        initial,
        config.psr.matching_score_thr,
        candidate1=int(np.flatnonzero(neighbors == at_idx)[0]),
        candidate2=int(dfevent.at["move_atom_idx"]),
    )
    if not result_psr.is_ok():
        return None
    psr = result_psr.ok_value()

    def onto_site(reference_positions: np.ndarray) -> np.ndarray:
        return geometry.transform_positions(
            reference_positions,
            psr.rotation_matrix,
            psr.translation_matrix,
            psr.permutation_matrix,
        )

    return onto_site


def map_reference_event(
    config: Config,
    positions: np.ndarray,
    types: Any,
    cell: Any,
    neighbors: np.ndarray,
    at_idx: int,
    dfevent: pd.Series,
) -> Optional[tuple[np.ndarray, list[np.ndarray]]]:
    """Map a reference event onto a site, as :meth:`Refinement.refine_single` does.

    `positions`, `types` and `cell` are the minimum the event starts from, and
    `neighbors` the rcut atoms of the site `at_idx`, which takes the reference's
    move atom.

    Returns
    -------
    Optional[tuple[np.ndarray, list[np.ndarray]]]
        The reference's initial positions on the site, and the final positions
        of each symmetric copy, both in the order of `neighbors`. None if the
        reference does not register onto the site.

    """
    neighbors = np.asarray(neighbors, dtype=int)
    onto_site = _onto_site(config, positions, types, cell, neighbors, at_idx, dfevent)
    if onto_site is None:
        return None
    initial = dfevent.at["initial_positions"]
    displacement = dfevent.at["final_positions"] - initial
    native = native_copies(dfevent)  # an added copy is never cached
    finals = [
        onto_site(
            initial + geometry.transform_positions(displacement, sym_matrix, 0, perm)
        )
        for sym_matrix, perm in zip(
            dfevent.at["sym_matrix"][:native],
            dfevent.at["sym_perm"][:native],
            strict=False,
        )
    ]
    return onto_site(initial.copy()), finals


def event_makes_hop(
    config: Config,
    system: System,
    at_idx: int,
    dfevent: pd.Series,
    saddle: np.ndarray,
    end: np.ndarray,
) -> bool:
    """Whether a reference event at `at_idx` leads over `saddle` to `end`.

    `system` is the minimum it has to start from, and `saddle` and `end` are frames of
    the whole cell. One registration has to place the start, the saddle and the end
    within `[PSR] matching_score_thr`, for one of the event's symmetric copies.

    No label is compared. The label of the site changes if an atom crosses rcut, so the
    event is registered onto as many of the nearest atoms as it holds. And the labels
    of an event and its linked reverse swap if both were stored from one search, but
    need not if a row that was already stored was linked: that match compares the
    start's label, the barrier and the registered path, not the label of the end.
    """
    _, distances = geometry.minimum_image(
        system.positions - system.positions[at_idx], system.cell, system.pbc
    )
    initial = dfevent.at["initial_positions"]
    nearest = np.argsort(distances, kind="stable")[: len(initial)]
    onto_site = _onto_site(
        config, system.positions, system.types, system.cell, nearest, at_idx, dfevent
    )
    if onto_site is None:
        return False

    def placed(field: str, sym_matrix: np.ndarray, perm: np.ndarray) -> np.ndarray:
        shift = dfevent.at[field] - initial
        return onto_site(
            initial + geometry.transform_positions(shift, sym_matrix, 0, perm)
        )

    return any(
        all(
            geometry.compute_delr(
                placed(field, *copy), frame[nearest], system.cell, system.pbc
            )
            <= config.psr.matching_score_thr
            for field, frame in (("saddle_positions", saddle), ("final_positions", end))
        )
        for copy in zip(dfevent.at["sym_matrix"], dfevent.at["sym_perm"], strict=False)
    )


def refinement_atoms(
    config: Config,
    system: System | SimpleNamespace,
    site: int,
    volumes: "DefectVolumes | None",
) -> "tuple[np.ndarray, DefectSelection | None]":
    """Resolve the movable atoms on a site's minimum before mapping a saddle."""
    if volumes is not None:
        selection = volumes.for_site(site)
        if selection is not None:
            return selection.movable, selection
    elif getattr(config.eventsearch, "defect_volume_mode", "off") != "off":
        raise ValueError(
            "Whole-defect refinement needs the relaxed state's defect volumes"
        )
    return movable_atom_indices(config, site, system), None


def submit_py_artn_refine(
    manager: Manager,
    config: Config,
    rng: np.random.Generator,
    central_atom_idx: int,
    positions: np.ndarray,
    cell: Any,
    types: Any,
    pbc: Any,
    saddle_idx: Any,
    saddle_positions: np.ndarray,
    *,
    adaptive: "AdaptiveTrial | None" = None,
    defect_volumes: "DefectVolumes | None" = None,
) -> concurrent.futures.Future:
    """Submit one `py_artn_refine` operation and return its future `Result`.

    The ``r_max_attempts`` seeds are drawn from the step's generator `rng`
    here, on rank 0 in submit order, so they do not depend on the worker count. The movable
    atoms are the search's (within `rmov` with the active volume on, less
    `[frozen_atoms]`), and the pre-relaxation holds the others. With AV
    refinement forces the worker builds the active volume, `[frozen_atoms]`
    go with it (``av_frozen``) and `py_artn_hold_buffer` holds the buffer
    (``av_hold_buffer``); with full-system forces and the active volume on,
    it pre-relaxes within `rmov`. `py_artn_force_backend = rust` and a
    `py_artn_force_predictor` other than exact are passed on to the worker.

    With `defect_volumes`, the mapped event takes the volume of the destination
    site `central_atom_idx` in this relaxed state. Neither the original launch
    site nor the trial saddle determines the movable set.

    `positions` is the full-system minimum, (N, 3); `saddle_idx` are the rcut
    atoms and `saddle_positions` their reference saddle after symmetry and PSR.
    The future resolves to ``Ok(EventRefinementOutput)`` whose ``E_saddle`` is
    the barrier itself, or ``Err`` with ``EVENT_NOT_FOUND``. An adaptive
    trial receives the raw worker result. The coordinator resolves it in
    submission order, outside the manager thread, before table insertion.
    """
    pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,)).copy()
    system = SimpleNamespace(positions=positions, cell=cell, pbc=pbc, types=types)
    movable, selection = refinement_atoms(
        config, system, central_atom_idx, defect_volumes
    )
    seeds = draw_refine_seeds(rng, config)
    options = py_artn_refine_options(config.partn)
    options.update(py_artn_force_options(config, selection))
    relax_radius = None
    if defect_volumes is not None and selection is None:
        # A per-site fallback uses full forces. The pre-relaxation holds all
        # non-movable positions, so keep them at the original minimum.
        held = ~np.isin(saddle_idx, movable)
        saddle_positions = np.array(saddle_positions, copy=True)
        saddle_positions[held] = positions[np.asarray(saddle_idx)[held]]
    elif "av_radii" in options:
        if config.frozen_atoms is not None:
            options["av_frozen"] = frozen_atom_indices(
                config.frozen_atoms, positions, types
            )
    elif defect_volumes is None and config.eventsearch.active_volume:
        relax_radius = config.eventsearch.rmov
    request = dict(
        positions=positions,
        types=types,
        cell=cell,
        pbc=pbc,
        movable=movable,
        central_atom=int(central_atom_idx),
        saddle_idx=saddle_idx,
        saddle_positions=saddle_positions,
        seeds=seeds,
        delr_sad_thr=config.partn.r_delr_sad_thr,
        relax_radius=relax_radius,
        options=options,
    )
    if adaptive is not None:
        return adaptive.submit(manager, request)
    return _then(
        manager.py_artn_refine(**request),
        lambda raw: py_artn_refine_result(
            raw, int(central_atom_idx), config.partn.verbosity
        ),
    )


def py_artn_refine_result(
    raw: RefineResult, central_atom_idx: int, verbosity: int = 0
) -> Result[EventRefinementOutput, ErrorInfo]:
    """Turn the Python ARTn refiner's result into a refinement `Result`.

    At positive `[pARTn] verbosity` the debug log has one line per attempt:
    its seed, its end, ``delr_sad`` and force calls.
    """
    logger = logging.getLogger("log")
    if verbosity > 0 and logger.isEnabledFor(logging.DEBUG):
        for number, attempt in enumerate(raw.attempts, start=1):
            logger.debug(
                "Python ARTn refinement atom %d attempt %d seed %d: %s, delr_sad=%s A, "
                "%d force calls%s",
                central_atom_idx,
                number,
                attempt.seed,
                attempt.reason or "saddle",
                attempt.delr_sad,
                attempt.force_calls,
                f" ({attempt.force_calls_predicted} predicted)"
                if attempt.force_calls_predicted
                else "",
            )
    if raw.success:
        return Ok(
            EventRefinementOutput(
                central_atom_index=central_atom_idx,
                saddle_positions=raw.saddle_positions,
                E_saddle=raw.barrier,
                refined="T",
            )
        )
    return Err(
        ErrorInfo(
            type=ErrorType.EVENT_NOT_FOUND,
            message="no event found",
            details=(1, raw.reason),
            variables={
                "central_atom": central_atom_idx,
                "delr_sad": raw.delr_sad,
                "refiner": "py_artn",
                "seeds": [attempt.seed for attempt in raw.attempts],
            },
        )
    )


def is_adaptive_cache(cache: object) -> bool:
    """Return whether `cache` is the adaptive cache, without importing that module.

    An adaptive cache can exist only once its module has been imported, so a
    run without one never loads it.
    """
    module = sys.modules.get("pykmc.adaptive_cache")
    return module is not None and isinstance(cache, module.AdaptiveCache)


class Refinement:
    """Perfrom event refinements and deal with results.

    Parameters
    ----------
    config : Config
        The configuration of the simulation.
    loggers : LogKMC
        The logger of the KMC simulation.
    system : System
        The atomic system.
    neighbors_list : NeighborsList
        The neighbors lists of the system.
    atomic_environment : AtomicEnvironment
        The atomic environment of the system.
    manager : Manager
        Manager that dispatches the refinements to the workers.
    event_cache : Optional[EventCache]
        The event cache, if `[EventCache] enabled`.
    rng : np.random.Generator, optional
        Generator used to draw the seed of each refinement. A fresh unseeded
        one is used if None.
    defect_volumes : DefectVolumes, optional
        The relaxed state's shared search selections.
    added_rng : numpy.random.Generator, optional
        Draws the seeds of the added symmetry copies, so the other placements
        draw as they do without them. `rng` if None.

    """

    def __init__(
        self,
        config: Config,
        loggers: LogKMC,
        system: System,
        neighbors_list: NeighborsList,
        atomic_environment: AtomicEnvironment,
        manager: Manager,
        event_cache: "EventCache | AdaptiveCache | None" = None,
        rng: np.random.Generator | None = None,
        defect_volumes: "DefectVolumes | None" = None,
        added_rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.loggers = loggers
        self.system = system
        self.neighbors_list = neighbors_list
        self.atomic_environment = atomic_environment
        self.manager = manager
        self.rng = rng if rng is not None else np.random.default_rng()
        self.added_rng = added_rng if added_rng is not None else self.rng
        # Directional selection has its own checks and takes no added copy
        self.place_added = bool(
            getattr(getattr(config, "ira", None), "added_copies", False)
            and not getattr(
                getattr(config, "reconstruction", None), "preselect_directions", False
            )
        )
        # (site, event) pairs with added copies
        self.added_pairs: set[tuple[int, int]] = set()
        # The placements that gave no row: event, atom, number of copies, reason
        self.failures: list[dict[str, Any]] = []
        # During `retry`: the copies to place, by (atom, event)
        self._only: dict[tuple[int, int], set[int]] | None = None
        self.k_thr = 0.0  # rate (ps^-1) under which no event was refined
        if is_adaptive_cache(event_cache):
            self.adaptive, self.event_cache = event_cache, None
        else:
            self.adaptive, self.event_cache = None, event_cache
        self.results = None
        # Refinements submitted to the engine, audits of cache hits excluded
        self.n_run = 0
        self._spheres: "dict[int, Sphere]" = {}
        # With [EventCache] search: the step's event searches, by move atom
        self._searched: dict[int, list[SimpleNamespace]] = {}
        # With [frozen_atoms]: the step's frozen atoms
        self._frozen: Optional[np.ndarray] = None
        self.defect_volumes = defect_volumes
        if (
            defect_volumes is None
            and getattr(config.eventsearch, "defect_volume_mode", "off") != "off"
        ):
            self.defect_volumes = state_defect_volumes(
                config, system, atomic_environment, manager
            )

    def execute(
        self,
        df_reference_events: pd.DataFrame,
        total_energy: float,
        existing_pairs: set[tuple[int, int]] | None = None,
    ) -> None:
        """Execute event refinements for each reference event in the df_reference_events dataframe.

        It stores the results of the event refinements in self.results.

        With `[EventCache] search`, a successful search of the step may be stored
        at its move atom, under the reference row and copy it matches, just
        before that copy's lookup; :meth:`_store_searched` makes the checks.

        Parameters
        ----------
        df_reference_events : pd.DataFrame
            dataframe of reference events to refine.
        total_energy : float
            Total energy of the current configuration.
        existing_pairs : set[tuple[int, int]] | None, optional
            `(atom_index, num_reference_event)` pairs already present in the
            active event table (carried over from the previous step). These
            are skipped during refinement.

        """
        existing_pairs = existing_pairs or set()
        self.results = []
        self.failures = []
        self._take_searches()
        self._frozen = None
        if self.config.frozen_atoms is not None:
            # No refinement, executed event or cache hit may move one
            self._frozen = frozen_atom_indices(
                self.config.frozen_atoms, self.system.positions, self.system.types
            )

        total_refinements, placements = self.get_total_refinements_todo(
            df_reference_events
        )
        k_thr = self.get_rate_thr_refine(df_reference_events, placements)
        self.k_thr = k_thr
        self.loggers.info("log", "\t :=> Refining {} events".format(total_refinements))
        self._refine_rows(
            df_reference_events, total_energy, existing_pairs, k_thr, total_refinements
        )
        if self._cumulative:
            self._cover_rate(
                df_reference_events, total_energy, existing_pairs, k_thr, placements
            )

    @property
    def _cumulative(self) -> bool:
        """Whether `refine_thr` is a share of the summed rate: in Cu pair runs only."""
        control = getattr(self.config, "control", None)
        return getattr(control, "cu_pair_run_id", None) is not None

    def _cover_rate(
        self,
        df_reference_events: pd.DataFrame,
        total_energy: float,
        existing_pairs: set[tuple[int, int]],
        k_thr: float,
        placements: np.ndarray,
    ) -> None:
        """Refine further events if failed placements took part of the counted rate.

        The first cut counts every placement of every event. Placements that then
        fail made the total too large and the cut too high. The cut is taken again
        from the placements that hold, until the events left under it carry at most
        ``1 - refine_thr`` of that rate. With an event cache only the first cut is
        made.
        """
        if self.event_cache is not None or self.adaptive is not None:
            return
        while k_thr > 0:
            k = df_reference_events["k"].to_numpy(dtype=float)
            refs = df_reference_events["idx_ref"].to_numpy(dtype=int)
            copies = [self._copies(row) for _, row in df_reference_events.iterrows()]
            under = k < k_thr
            carried = Counter(int(ref) for _, ref in existing_pairs)
            held = Counter(
                int(res.ok_value().num_reference_event)
                for res in self.results
                if res.is_ok()
            )
            found = np.array(
                [held[r] + carried[r] * n for r, n in zip(refs, copies, strict=True)]
            )
            holding = np.where(under, placements, np.minimum(found, placements))
            cut = self.get_rate_thr_refine(df_reference_events, holding)
            again = under & (k >= cut)
            if not again.any():
                return
            self.lower_cut(df_reference_events, total_energy, cut, existing_pairs)
            k_thr = cut

    def lower_cut(
        self,
        df_reference_events: pd.DataFrame,
        total_energy: float,
        cut: float,
        existing_pairs: set[tuple[int, int]] | None = None,
    ) -> None:
        """Refine the events from the rate ``cut`` up to the last cut as well.

        Their stored outcomes are replaced, and ``cut`` becomes the last cut. A row marked
        ``rescued`` came from no placement of its event, so it stays.
        """
        k = df_reference_events["k"].to_numpy(dtype=float)
        refs = df_reference_events["idx_ref"].to_numpy(dtype=int)
        again = (k < self.k_thr) & (k >= cut)
        redo = {int(ref) for ref in refs[again]}
        self.results = [
            r
            for r in self.results
            if self._reference_of(r) not in redo or (r.is_ok() and r.ok_value().rescued)
        ]
        self.failures = [f for f in self.failures if f["reference"] not in redo]
        rows = df_reference_events.loc[again]
        total, _ = self.get_total_refinements_todo(rows)
        self.loggers.info(
            "log",
            f"\t :=> Refining {total} more events: the rate that holds is lower "
            "than the refine_thr cut assumed",
        )
        self.k_thr = cut
        self._refine_rows(rows, total_energy, existing_pairs or set(), cut, total)

    def retry(
        self,
        df_reference_events: pd.DataFrame,
        total_energy: float,
        failures: list[dict[str, Any]],
        limits: dict[str, Any],
    ) -> int:
        """Refine these failed placements once more, under other limits of ``[pARTn]``.

        Each entry of ``failures`` names an event, an atom and the ``copy`` of the event
        there. No other placement is refined again. A placement that fails again
        replaces its entry. The seeds come from the stream of the added copies, so the
        random numbers of the draw stay as they are. Each result keeps its copy as
        ``retried``, so that `withdraw` can take it back. Return how many gave a candidate,
        whether or not one is later merged into another row as its copy.
        """
        only: dict[tuple[int, int], set[int]] = {}
        for f in failures:
            only.setdefault((f["atom"], f["reference"]), set()).add(f["copy"])
        self.failures = [
            f
            for f in self.failures
            if f.get("copy") not in only.get((f["atom"], f["reference"]), ())
        ]
        refs = {ref for _, ref in only}
        rows = df_reference_events[df_reference_events["idx_ref"].isin(refs)]
        config, rng, before = self.config, self.rng, len(self.results)
        self.config = config.model_copy(deep=True)
        for name, value in limits.items():
            setattr(self.config.partn, name, value)
        self.rng, self._only = self.added_rng, only
        try:
            self._refine_rows(rows, total_energy, set(), self.k_thr, len(failures))
        finally:
            self.config, self.rng, self._only = config, rng, None
        return sum(result.is_ok() for result in self.results[before:])

    def withdraw(self, refused: dict[tuple[int, int, int], ErrorInfo]) -> None:
        """Turn these results of `retry` into failures.

        ``refused`` gives the reason by atom, event and copy. Each becomes a failed
        placement again, so the record does not lose it with its row.
        """
        for n, result in enumerate(self.results):
            if not result.is_ok() or result.ok_value().retried is None:
                continue
            found = result.ok_value()
            site, ref = int(found.central_atom_index), int(found.num_reference_event)
            error = refused.get((site, ref, found.retried))
            if error is None:
                continue
            error.variables = {"n_ref_event": ref, "central_atom": site}
            self.results[n] = Err(error)
            self._note_failure(
                dict(
                    num_reference_event=ref,
                    site=site,
                    copy=found.retried,
                    added=found.added,
                ),
                error,
            )
            self.failures[-1]["reason"] += f": {error.message}"

    def _copies(self, dfevent: pd.Series) -> int:
        """Return how many copies of an event may be placed on one atom."""
        if self.place_added:
            return len(dfevent["sym_matrix"])
        return native_copies(dfevent)

    @staticmethod
    def _reference_of(result: Result[EventRefinementOutput, ErrorInfo]) -> int | None:
        """Return the reference event a result belongs to, if it is recorded."""
        if result.is_ok():
            return int(result.ok_value().num_reference_event)
        ref = (result.err_value().variables or {}).get("n_ref_event")
        return None if ref is None else int(ref)

    def _refine_rows(
        self,
        df_reference_events: pd.DataFrame,
        total_energy: float,
        existing_pairs: set[tuple[int, int]],
        k_thr: float,
        total_refinements: int,
    ) -> None:
        """Place every event of the dataframe and append the outcomes to the results."""
        all_futures = []
        future_context = {}  # mapping future -> contexte

        # Launch all refine Jobs
        for _, dfevent in df_reference_events.iterrows():
            ###=>Find atoms with same atomic environment as the generic event
            atoms_refine_idx = self.atomic_environment.get_atoms_with_id(
                dfevent["event_id"]
            )
            ref_idx = int(dfevent["idx_ref"])

            for at_idx in atoms_refine_idx:
                if (at_idx, ref_idx) in existing_pairs:
                    continue
                if self._only is not None and (at_idx, ref_idx) not in self._only:
                    continue
                ###=>refine single generic
                futures = self.refine_single(
                    at_idx, dfevent, total_energy, future_context, k_thr
                )
                if isinstance(futures, list):  # If symmetries
                    all_futures.extend(futures)
                else:
                    all_futures.append(futures)

        if self.event_cache is not None and self.event_cache.search:
            for searched in self._searched.values():
                for s in searched:
                    if not s.used:
                        # Matched only by copies whose saddle is not finite
                        self.event_cache.search_not_stored(
                            "not_finite" if s.not_finite else "unmatched"
                        )
            self.event_cache.release()

        if self.adaptive is not None:
            self.adaptive.guard_channels(
                [ctx for ctx in future_context.values() if not ctx.get("added")],
                self.manager,
            )
            # A later failure can withdraw an earlier warm start. Resolve
            # the complete batch before finalizing any result for selection.
            for future in all_futures:
                ctx = future_context[future]
                if "adaptive" in ctx:
                    ctx["resolved"] = ctx["adaptive"].finish(
                        self.manager, future.result()
                    )
            self.adaptive.release()

        # Get results and update values :
        for f in all_futures:
            # get results
            res = f.result()
            # get specific results info
            ctx = future_context[f]
            _ = future_context.pop(f)

            self.loggers.progress_bar(
                "progress", total_refinements - len(future_context), total_refinements
            )

            if "adaptive" in ctx:
                trial = ctx["adaptive"]
                raw = trial.finalize(self.manager, ctx["resolved"])
                self.n_run += trial.extra_runs
                res = py_artn_refine_result(
                    raw, int(trial.job["central_atom"]), self.config.partn.verbosity
                )
                if res.is_ok():
                    res.ok_value().cache_guard_id = trial.guard_id
                if trial.used is not None and res.is_ok():
                    res.ok_value().cache_source = "adaptive"
                    res.ok_value().cache_entry_id = trial.used
            if "hit" in ctx:
                # An audited cache hit: record the fresh refinement, use the hit.
                self._record_audit(res, ctx, total_energy)
                res = Ok(ctx["hit"])

            # Checked here, not through event_cache, so a run without a
            # cache never imports it.
            if res.is_ok() and not all(
                np.all(np.isfinite(np.asarray(value, dtype=float)))
                for value in (res.ok_value().saddle_positions, res.ok_value().E_saddle)
            ):
                # Compressing to the neighbours and displaced outer atoms
                # would drop a non-finite coordinate elsewhere unseen.
                res = Err(
                    ErrorInfo(
                        type=ErrorType.REFINEMENT_INVALID_SADDLE,
                        message="Non-finite refined saddle or energy",
                        variables={"n_ref_event": ctx["num_reference_event"]},
                    )
                )
            # update result
            if res.is_ok():
                res.ok_value().min2_positions = ctx["min2_positions"]
                res.ok_value().num_reference_event = ctx["num_reference_event"]
                res.ok_value().added = ctx.get("added", False)
                if self._only is not None:
                    res.ok_value().retried = int(ctx["copy"])
                # The saddle covers the whole system. Outside rcut, keep the
                # atoms it displaces, so the executed event moves them as well.
                outer_atoms, saddle_displacements = self._displaced_outer_atoms(
                    res.ok_value().saddle_positions, ctx["neighbors"]
                )
                res.ok_value().outer_atoms = outer_atoms
                res.ok_value().outer_saddle_displacements = saddle_displacements[
                    outer_atoms
                ]
                res.ok_value().saddle_positions = res.ok_value().saddle_positions[
                    ctx["neighbors"]
                ]
                # Keep the order the stored positions follow: the neighbors list is
                # rebuilt every step, so a recycled event cannot re-derive it.
                res.ok_value().neighbors = np.asarray(ctx["neighbors"], dtype=int)
                # Where those atoms are now: the shell-displacement recycling rule
                # measures how far they have moved since.
                res.ok_value().shell_positions = ctx.get("shell_positions")
                # Now check if energy barrier consistent with generic one
                # TODO: with the active volume, E_saddle holds the barrier instead of
                # the saddle total energy. Return the same quantity in both cases.
                if self._barrier_given():
                    res.ok_value().dE_forward = res.ok_value().E_saddle
                else:
                    res.ok_value().dE_forward = res.ok_value().E_saddle - total_energy
                refined_barrier = res.ok_value().dE_forward
                central_atom = res.ok_value().central_atom_index
                res = self.check_refinement_energy(
                    res,
                    abs(refined_barrier - ctx["reference_energy_barrier"]),
                    self.config.eventsearch.refined_energy_thr,
                )
                if (
                    res.is_ok()
                    and self.event_cache is not None
                    and res.ok_value().refined == "T"
                    and not ctx.get("added", False)
                ):
                    self.event_cache.store(
                        int(ctx["num_reference_event"]),
                        self._sphere(central_atom, self.system.positions),
                        ctx["neighbors"],
                        ctx["final_displacements"],
                        saddle_displacements,
                        refined_barrier,
                    )
                if not res.is_ok():
                    self.loggers.info(
                        "log",
                        "\t :=> Refinement mismatch: reference event {}, atom {}: "
                        "barrier {:.4f} eV against {:.4f} eV, |dE| = {:.4f} eV > {} eV".format(
                            ctx["num_reference_event"],
                            central_atom,
                            refined_barrier,
                            ctx["reference_energy_barrier"],
                            abs(refined_barrier - ctx["reference_energy_barrier"]),
                            self.config.eventsearch.refined_energy_thr,
                        ),
                    )

            else:
                err = res.err_value()
                if not isinstance(err.variables, dict):
                    err.variables = {}
                err.variables["n_ref_event"] = ctx["num_reference_event"]
                moved = self._exceeded(err.variables)
                if moved is not None:
                    self.loggers.info(
                        "log",
                        "\t :=> Refinement mismatch: reference event {}, atom {}: "
                        "{} moved {:.4f} A >= {} {} A".format(
                            ctx["num_reference_event"],
                            err.variables.get("central_atom"),
                            *moved,
                        ),
                    )

            if not res.is_ok():
                self._note_failure(ctx, res.err_value())
            self.results.append(res)

    def _exceeded(self, found: dict[str, Any]) -> tuple[str, float, str, float] | None:
        """Return the first distance limit that a failed refinement's saddle exceeds.

        A refinement can also fail with a saddle within its limits, for example over an
        energy that is not finite, and Python ARTn reports no farthest atom.
        """
        exceeded = (
            (what, found[key], name, limit)
            for what, key, name in (
                ("saddle", "delr_sad", "r_delr_sad_thr"),
                ("one atom of the saddle", "delr_sad_max", "r_delr_sad_max_thr"),
            )
            if found.get(key) is not None
            and (limit := getattr(self.config.partn, name)) is not None
            and found[key] >= limit
        )
        return next(exceeded, None)

    def _note_failure(self, ctx: dict[str, Any], error: ErrorInfo) -> None:
        """Keep which placement gave no row, and why."""
        reason = getattr(error.type, "name", str(error.type))
        if isinstance(error.details, tuple):  # pARTn's own code and text
            reason += f": {str(error.details[-1]).strip()}"
        entry = {
            "reference": int(ctx["num_reference_event"]),
            "atom": int(ctx.get("site", -1)),
            "copies": int(ctx.get("copies", 1)),
            "added": bool(ctx.get("added", False)),
            "reason": reason,
        }
        if "copy" in ctx:  # which symmetry of the event, if it could be placed
            entry["copy"] = int(ctx["copy"])
        self.failures.append(entry)

    def _displaced_outer_atoms(
        self, saddle_positions: np.ndarray, neighbors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the outer atoms the saddle displaces and every atom's displacement.

        Displacements run from the current minimum to the saddle, each the
        minimum-image vector, shape (N, 3). Outer atoms are those outside
        `neighbors` displaced by more than `Reconstruction.saddle_disp_thr`.
        """
        return displaced_outer_atoms(
            self.system,
            saddle_positions,
            neighbors,
            self.config.reconstruction.saddle_disp_thr,
        )

    def _sphere(self, atom: int, positions: np.ndarray) -> "Sphere":
        """Return the cache sphere of `atom` at the current minimum, once per step."""
        if atom not in self._spheres:
            self._spheres[atom] = self.event_cache.sphere(
                positions, self.system.types, atom
            )
        return self._spheres[atom]

    def _hit_output(
        self, at_idx: int, hit: "Hit", positions: np.ndarray, total_energy: float
    ) -> EventRefinementOutput:
        """Return a cache hit as a ``C`` refinement with a full-system saddle."""
        saddle = positions.copy()
        saddle[hit.atoms] += hit.displacements
        return EventRefinementOutput(
            central_atom_index=at_idx,
            saddle_positions=saddle,
            E_saddle=hit.barrier
            if self._barrier_given()
            else total_energy + hit.barrier,
            refined="C",
            cache_source=hit.source,
            cache_entry_id=hit.entry_id,
        )

    def _record_audit(
        self,
        res: Result[EventRefinementOutput, ErrorInfo],
        ctx: dict,
        total_energy: float,
    ) -> None:
        """Give the cache the fresh refinement of an audited hit."""
        refined = None
        if res.is_ok():
            refined = res.ok_value().E_saddle
            if not self._barrier_given():
                refined -= total_energy
        self.event_cache.record_audit(
            ctx["hit"].central_atom_index,
            ctx["num_reference_event"],
            ctx["cached_barrier"],
            refined,
            source=ctx["hit_source"],
            turned=ctx["hit_turned"],
        )

    def _take_searches(self) -> None:
        """Take the step's searches from the cache by move atom, less unusable ones."""
        self._searched = {}
        if self.event_cache is None or not self.event_cache.search:
            return
        from .event_cache import _finite

        search_events, self.event_cache.searched = self.event_cache.searched, []
        for event in search_events:
            # A NaN compares False with every tolerance: such a search would
            # pass the copy checks and claim a copy.
            if not _finite(
                event.min1_positions,
                event.min2_positions,
                event.saddle_positions,
                event.dE_forward,
            ):
                self.event_cache.search_not_stored("not_finite")
                continue
            if (
                self.config.eventsearch.active_volume
                and event.central_atom_index != event.move1_atom_index
            ):
                # Its active volume is not the one a refinement of the move
                # atom has, so its barrier is not that refinement's.
                self.event_cache.search_not_stored("centre")
                continue
            self._searched.setdefault(int(event.move1_atom_index), []).append(
                SimpleNamespace(event=event, used=False, not_finite=False)
            )

    def _store_searched(
        self,
        at_idx: int,
        dfevent: pd.Series,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        saddle_displacements: np.ndarray,
        positions: np.ndarray,
        copy: int,
    ) -> None:
        """Store the step's searches that are this copy of the event at this atom."""
        from .event_cache import COPY_ATOL, _finite

        # final_displacements, saddle_displacements: the copy's final and saddle
        # positions on the site less the reference's mapped initial positions;
        # positions: the step's minimum; copy: the copy's index in `sym_matrix`
        for searched in self._searched.get(at_idx, ()):
            event = searched.event
            if searched.used:
                continue
            final = ase.geometry.find_mic(
                (event.min2_positions - event.min1_positions)[neighbors],
                self.system.cell,
                pbc=True,
            )[0]
            # This copy: final displacements within COPY_ATOL, saddle within
            # position_tol of the copy's
            if np.any(np.abs(final - final_displacements) > COPY_ATOL):
                continue
            if not _finite(saddle_displacements):
                # Not claimed: a later copy whose saddle is finite may be it.
                searched.not_finite = True
                continue
            saddle = ase.geometry.find_mic(
                event.saddle_positions - event.min1_positions,
                self.system.cell,
                pbc=True,
            )[0]
            tolerance = self.event_cache.position_tol
            if np.any(
                np.linalg.norm(saddle[neighbors] - saddle_displacements, axis=1)
                > tolerance
            ):
                continue
            searched.used = True
            # Offered to the cache once, with its own saddle and barrier, unless
            # the row's barrier is not finite, it is not an event, its minimum
            # is not the step's, or its barrier is off the row's.
            if not _finite(dfevent["energy_barrier"]):
                self.event_cache.search_not_stored("not_finite")
                continue
            if np.linalg.norm(final, axis=1).max() <= tolerance:
                self.event_cache.search_not_stored("null")
                continue
            # Relative to the move atom: the search's positions are centred.
            off_minimum = ase.geometry.find_mic(
                (event.min1_positions - event.min1_positions[at_idx])
                - (positions - positions[at_idx]),
                self.system.cell,
                pbc=True,
            )[1]
            if off_minimum.max() > tolerance:
                self.event_cache.search_not_stored("minimum")
                continue
            if (
                abs(event.dE_forward - dfevent["energy_barrier"])
                > self.config.eventsearch.refined_energy_thr
            ):
                self.event_cache.search_not_stored("energy")
                continue
            self.event_cache.store(
                int(dfevent["idx_ref"]),
                self._sphere(at_idx, positions),
                neighbors,
                final_displacements,
                saddle,
                event.dE_forward,
                source="search",
                copy=copy,  # until the step's release, this copy only
            )

    def refine_single(
        self,
        at_idx: int,
        dfevent: pd.Series,
        total_energy: float,
        future_context: dict,
        k_thr: float,
    ) -> list[Result[EventRefinementOutput, ErrorInfo]]:
        """Perform a single reference event refinement.

        If a reference event has symmetries, it also refine those symmetric events.

        Parameters
        ----------
        at_idx : int
            index of the central atom for which we perform the refinement.
        dfevent : pd.Series
            a Series of the reference event to refine.
        total_energy : float
            Total energy of the current configuration.
        future_context : dict
            Maps each submitted future to its context. Filled by this method.
        k_thr : float
            Rate (ps^-1) under which the reference event is not refined; its
            reference values are used.

        Returns
        -------
        list[Result[EventRefinementOutput, ErrorInfo]]
            list of Result of the refinements.
        """
        ##=>PSR between generic event and at_idx environments

        # Build the point clouds PointSetRegistration needs: local neighborhood of
        # at_idx in self.system (coords1/typ1) against the reference event's
        # initial positions (coords2/typ2)
        neighbor_list = self.neighbors_list.get_neighbors("rcut", at_idx)
        coords1 = self.system.positions[neighbor_list]
        coords2 = dfevent.at["initial_positions"]

        if self.config.atomicenvironment.atom_coloring_mode == "full":
            typ1 = list(np.array(self.system.types)[neighbor_list])
            typ2 = list(dfevent.at["types"])
        else:
            # Grey alloy: all atoms treated identically -> species-blind IRA
            # matching (a single shared dummy label, sized per structure).
            typ1 = ["X"] * len(coords1)
            typ2 = ["X"] * len(coords2)

        # unwrap around the central atom (minimum-image convention, valid for
        # orthorhombic and triclinic cells alike)
        coords1 = geometry.unwrap_relative_to(
            coords1, self.system.positions[at_idx], self.system.cell
        )

        ##=>Check results if match or match < matching_score
        result_psr = PointSetRegistration.create(
            self.config.psr.style, config=self.config.ira
        ).match_and_check(
            len(coords1),
            typ1,
            coords1,
            len(coords2),
            typ2,
            coords2,
            self.config.psr.matching_score_thr,
            candidate1=int(np.where(np.asarray(neighbor_list) == at_idx)[0][0]),
            candidate2=int(dfevent.at["move_atom_idx"]),
        )
        if not result_psr.is_ok():
            f = concurrent.futures.Future()
            f.set_result(result_psr)
            placed = self.place_added and dfevent.at["k"] >= k_thr
            future_context[f] = {
                "num_reference_event": dfevent["idx_ref"],
                "site": int(at_idx),
                "copies": len(dfevent.at["sym_matrix"])
                if placed
                else native_copies(dfevent),
            }
            return f

        else:
            ##=> Get Saddle positions to refine

            output_psr = result_psr.ok_value()
            if self.event_cache is not None or self.adaptive is not None:
                # The reference's initial positions mapped onto the site: the
                # final positions less these tell symmetric copies apart.
                mapped_initial = geometry.transform_positions(
                    dfevent.at["initial_positions"].copy(),
                    output_psr.rotation_matrix,
                    output_psr.translation_matrix,
                    output_psr.permutation_matrix,
                )

            displacement_saddle = (
                dfevent.at["saddle_positions"].copy()
                - dfevent.at["initial_positions"].copy()
            )
            displacement_final = (
                dfevent.at["final_positions"].copy()
                - dfevent.at["initial_positions"].copy()
            )

            # all_results = []
            futures = []

            ###=>Apply symmetries

            current_positions = (
                self.system.positions.copy()
            )  # save to restore system after
            held = None
            if self.defect_volumes is not None:
                # Resolve on the destination minimum before any symmetry copy
                # temporarily installs its saddle on the system.
                movable, _ = refinement_atoms(
                    self.config, self.system, at_idx, self.defect_volumes
                )
                held = ~np.isin(neighbor_list, movable)
            elif self._frozen is not None:
                held = np.isin(neighbor_list, self._frozen)

            native = native_copies(dfevent)
            if self.place_added and native < len(dfevent.at["sym_matrix"]):
                # Built again next step, never carried
                self.added_pairs.add((int(at_idx), int(dfevent["idx_ref"])))
            for copy, (sym_matrix, perm_matrix) in enumerate(
                zip(dfevent.at["sym_matrix"], dfevent.at["sym_perm"], strict=False)
            ):
                # An added copy is placed only if its event is refined. It stays
                # outside the caches and is checked before the draw
                # (ActiveEventTable.remove_duplicates).
                added = copy >= native
                if added and (not self.place_added or dfevent.at["k"] < k_thr):
                    break
                if self._only is not None:
                    if copy not in self._only[int(at_idx), int(dfevent["idx_ref"])]:
                        continue
                rng = self.added_rng if added else self.rng
                ###=> Apply symmetries to displacements
                new_displacement_saddle = geometry.transform_positions(
                    displacement_saddle, sym_matrix, 0, perm_matrix
                )
                new_displacement_final = geometry.transform_positions(
                    displacement_final, sym_matrix, 0, perm_matrix
                )

                ###=> Get symmetric saddle and final positions
                saddle_positions = (
                    dfevent.at["initial_positions"].copy() + new_displacement_saddle
                )
                final_positions = (
                    dfevent.at["initial_positions"].copy() + new_displacement_final
                )

                ###=> Apply PSR to the saddle and final positions do get specific saddle and final positions (before refinement)
                new_positions_saddle = geometry.transform_positions(
                    saddle_positions,
                    output_psr.rotation_matrix,
                    output_psr.translation_matrix,
                    output_psr.permutation_matrix,
                )
                new_positions_final = geometry.transform_positions(
                    final_positions,
                    output_psr.rotation_matrix,
                    output_psr.translation_matrix,
                    output_psr.permutation_matrix,
                )
                neighbors = self.neighbors_list.get_neighbors("rcut", at_idx).copy()
                # The frozen rcut atoms stay where they are, in the saddle the
                # refiner starts from and in the final positions the event is
                # executed toward. The cache keeps the reference's displacements.
                held_saddle, held_final = new_positions_saddle, new_positions_final
                if held is not None:
                    frozen_now = current_positions[np.asarray(neighbors)[held]]
                    held_saddle = new_positions_saddle.copy()
                    held_final = new_positions_final.copy()
                    held_saddle[held] = frozen_now
                    held_final[held] = frozen_now

                ###=> move the system to the saddle point
                self.system.update_positions(
                    new_positions=held_saddle, atom_idx=neighbors
                )
                hit = None
                adaptive = None
                if dfevent.at["k"] < k_thr:  # We dont refine, we use generic date
                    # create a fake future to store the result
                    f = concurrent.futures.Future()
                    # TODO: same as in execute(), E_saddle differs with the active volume.
                    f.set_result(
                        Ok(
                            EventRefinementOutput(
                                central_atom_index=at_idx,
                                saddle_positions=self.system.positions.copy(),
                                E_saddle=dfevent["energy_barrier"]
                                if self._barrier_given()
                                else total_energy + dfevent["energy_barrier"],
                                refined="F",
                            )
                        )
                    )

                else:  # we refine
                    if self.event_cache is not None and not added:
                        self._store_searched(
                            at_idx,
                            dfevent,
                            neighbors,
                            new_positions_final - mapped_initial,
                            new_positions_saddle - mapped_initial,
                            current_positions,
                            copy,
                        )
                        hit = self.event_cache.lookup(
                            int(dfevent["idx_ref"]),
                            self._sphere(at_idx, current_positions),
                            neighbors,
                            new_positions_final - mapped_initial,
                            copy=copy,
                            saddle_displacements=new_positions_saddle - mapped_initial,
                            barrier=dfevent["energy_barrier"],
                            frozen=self._frozen,
                        )
                    # TODO : same here, we should send the same information to the partn_refine function
                    # TODO : when AV, partn_refine needs the minimum positions to compute the initial energy with AV
                    # TODO : but this is the third parameter here, and without AV, the third parameter is the saddle positions.
                    # TODO : and with AV, you only need to send saddle positions in the rcut, while without we send all saddle positions, this is just too confusing
                    if hit is not None and not self.event_cache.audit:
                        # Draw the seed the refinement would have used, so the
                        # draws that follow are those of a run without the hit.
                        draw_seed(self.rng)
                        f = concurrent.futures.Future()
                        f.set_result(
                            Ok(
                                self._hit_output(
                                    at_idx, hit, current_positions, total_energy
                                )
                            )
                        )
                    elif self.config.eventsearch.refine_style == "py_artn":
                        if self.adaptive is not None and not added:
                            from .adaptive_cache import AdaptiveTrial, Placement

                            copy_info = Placement(
                                reference=int(dfevent["idx_ref"]),
                                barrier=float(dfevent["energy_barrier"]),
                                final=held_final.copy(),
                                destination=self.adaptive.delta(
                                    new_positions_final - mapped_initial
                                ),
                                turn=np.asarray(sym_matrix).T
                                @ np.asarray(output_psr.rotation_matrix).T,
                                core_order=np.asarray(perm_matrix)[
                                    output_psr.permutation_matrix
                                ],
                                frozen=self._frozen,
                            )
                            adaptive = AdaptiveTrial(self.adaptive, copy_info)
                        f = submit_py_artn_refine(
                            self.manager,
                            self.config,
                            rng,
                            at_idx,
                            current_positions.copy(),
                            self.system.cell,
                            self.system.types.copy(),
                            self.system.pbc,
                            neighbors.copy(),
                            self.system.positions.copy()[neighbors.copy()],
                            adaptive=adaptive,
                            defect_volumes=self.defect_volumes,
                        )
                    elif self.config.eventsearch.active_volume:
                        # add a job to manager queue
                        f = self.manager.partn_refine(
                            config=self.config,
                            central_atom_idx=at_idx,
                            positions=current_positions.copy(),
                            cell=self.system.cell,
                            types=self.system.types.copy(),
                            saddle_idx=neighbors.copy(),
                            saddle_positions=self.system.positions.copy()[
                                neighbors.copy()
                            ],
                            rmov=self.config.eventsearch.rmov,
                            rbuff=self.config.eventsearch.rbuff,
                            zseed=draw_seed(rng),
                        )  # send copy not reference !
                    else:
                        # add a job to manager queue
                        f = self.manager.partn_refine(
                            config=self.config,
                            central_atom_idx=at_idx,
                            positions=self.system.positions.copy(),
                            types=self.system.types.copy(),
                            saddle_idx=neighbors.copy(),
                            zseed=draw_seed(rng),
                        )  # send copy not reference !
                    if hit is None:
                        self.n_run += 1
                futures.append(f)

                # NOTE: TEMPORARY, NEED TO FIND A BETTER WAY
                future_context[f] = {
                    "min2_positions": ase.geometry.wrap_positions(
                        held_final, cell=self.system.cell, pbc=self.system.pbc
                    ),
                    "num_reference_event": dfevent["idx_ref"],
                    "site": int(at_idx),
                    "copy": copy,
                    "reference_energy_barrier": dfevent["energy_barrier"],
                    "neighbors": neighbors.copy(),
                    "shell_positions": current_positions[neighbors].copy(),
                }
                if added:
                    future_context[f]["added"] = True
                if self.adaptive is not None:
                    future_context[f]["central_atom"] = int(at_idx)
                if adaptive is not None:
                    future_context[f]["adaptive"] = adaptive
                if self.event_cache is not None:
                    future_context[f]["final_displacements"] = (
                        new_positions_final - mapped_initial
                    )
                    if hit is not None and self.event_cache.audit:
                        future_context[f]["hit"] = self._hit_output(
                            at_idx, hit, current_positions, total_energy
                        )
                        future_context[f]["cached_barrier"] = hit.barrier
                        future_context[f]["hit_source"] = hit.source
                        future_context[f]["hit_turned"] = hit.turned

                # => Restore the system to its initial state
                self.system.update_positions(current_positions)
            return futures

    def _barrier_given(self) -> bool:
        """Return whether `E_saddle` is the barrier: pARTn with AV, or Python ARTn."""
        return bool(
            self.config.eventsearch.active_volume
            or self.config.eventsearch.refine_style == "py_artn"
        )

    def check_refinement_energy(
        self,
        result_refine: Result[EventRefinementOutput, ErrorInfo],
        energy_mismatch: float,
        refined_energy_thr: float,
    ) -> Result[EventRefinementOutput, ErrorInfo]:
        """Check if the energy barrier of the refinement correspond the one of the reference event.

        Parameters
        ----------
        result_refine : Result[EventRefinementOutput, ErrorInfo]
            Results of the refinement procedure.
        energy_mismatch : float
            Difference between the reference event energy barrier and the refine one.
        refined_energy_thr : float
            maximum allowed difference (in eV) between a reference event's initial barrier energy and its refined barrier energy

        Returns
        -------
        Result[EventRefinementOutput, ErrorInfo]
            list of results of the procedure.

        """
        if energy_mismatch > refined_energy_thr:
            return Err(
                ErrorInfo(
                    type=ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER,
                    message="refinement energy barrier does not match reference one",
                )
            )
        else:
            return result_refine

    def get_total_refinements_todo(
        self, df_reference_events: pd.DataFrame
    ) -> tuple[int, np.ndarray]:
        """Count the placements of the step.

        Parameters
        ----------
        df_reference_events : pd.DataFrame
            dataframe with reference events to refine.

        Returns
        -------
        tuple[int, np.ndarray]
            The number of placements, and the number of each event: atoms with its
            environment times its symmetric copies, added ones included.

        """
        placements = np.array(
            [
                len(self.atomic_environment.get_atoms_with_id(row["event_id"]))
                * self._copies(row)
                for _, row in df_reference_events.iterrows()
            ],
            dtype=int,
        )
        return int(placements.sum()), placements

    def get_rate_thr_refine(
        self, df_reference_events: pd.DataFrame, placements: np.ndarray
    ) -> float:
        """Return the rate (ps^-1) under which reference events are not refined.

        The total counts each event once per placement. The threshold is a rate
        lowered by the Boltzmann factor of 0.1 eV, a margin of 0.1 eV in barrier if
        the prefactors are equal. In an ordinary run that is the largest single rate
        under `refine_thr` times the total, or `k0` if there is none. With
        `cu_pair_run_id`, the events are taken by decreasing rate until they carry
        `refine_thr` of the total, and it is the rate of the last one. The events
        under the threshold then carry at most ``1 - refine_thr`` of the total.
        It is 0 with `refine_all` or `preselect_directions`, so every event is refined.
        """
        # A generic rate alone cannot qualify a directed placement. Even a
        # slow reverse must get the opportunity to refine at the live source.
        if getattr(self.config.control, "refine_all", False) or getattr(
            self.config.reconstruction, "preselect_directions", False
        ):
            return 0.0
        margin = math.exp(-0.1 / (constants.KB * self.config.rateconstant.T))
        k = df_reference_events["k"].to_numpy(dtype=float)
        if not self._cumulative:
            # Added in table order: another order rounds otherwise at the strict cut
            total = 0.0
            for rate in k * placements:
                total += rate
            under = k[k < total * self.config.control.refine_thr]
            fastest = under.max() if len(under) else self.config.rateconstant.k0
            return float(fastest) * margin
        if len(df_reference_events) == 0:
            return 0.0
        order = np.argsort(-k, kind="stable")
        covered = np.cumsum((k * placements)[order])
        target = covered[-1] * self.config.control.refine_thr
        last = min(int(np.searchsorted(covered, target)), len(order) - 1)
        return float(k[order[last]]) * margin

    def get_successes_results(self) -> list[EventRefinementOutput]:
        """Return successful results.

        Returns
        -------
        list[EventRefinementOutput]
            list of EventRefinementOutpout dataclass with refine event's informations.

        """
        return [e.ok_value() for e in self.results if e.is_ok()]
