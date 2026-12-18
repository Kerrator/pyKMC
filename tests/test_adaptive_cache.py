"""Adaptive starting fields, ordinary controls and refusal paths, without MPI."""

from collections import Counter
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pykmc.adaptive_cache import AdaptiveCache, AdaptiveTrial, Placement, _keep
from pykmc.config import Config, EventCacheConfig
from pykmc.event_table import ActiveEventTable, ReferenceEventTable
from pykmc.kmc import KMC
from pykmc.py_artn import RefineAttempt, RefineResult
from pykmc.refinement import Refinement
from pykmc.result import Err, ErrorInfo, ErrorType, Ok
from tests.test_py_artn_refine import (
    CELL,
    NEIGHBORS,
    POSITIONS,
    SADDLE,
    IdentityPSR,
    _config,
    _event,
    _system,
)


def config(strategy: str = "adaptive_refine", **options: Any) -> SimpleNamespace:
    """Use the same registration and worker settings as the ordinary tests."""
    cfg = _config("py_artn", False)
    cfg.eventcache = EventCacheConfig(enabled=True, strategy=strategy, **options)
    cfg.control = SimpleNamespace(seed=39, basin=False)
    cfg.atomicenvironment.rnei = 3.46
    cfg.atomicenvironment.rcut = 6.5
    cfg.reconstruction.push_fraction = 0.15
    return cfg


def cache(**options: Any) -> AdaptiveCache:
    """Start an empty cache with a deterministic, unsampled follow-up."""
    store = AdaptiveCache(config(**options), CELL, np.ones(3, bool))
    store.sampling = SimpleNamespace(random=lambda: 0.5)
    return store


FINAL = POSITIONS.copy()
FINAL[NEIGHBORS] = _event()["final_positions"]
FIELD = np.zeros_like(POSITIONS)
FIELD[NEIGHBORS] = SADDLE - POSITIONS[NEIGHBORS]
FIELD[-1, 1] = 0.03


def output(job: dict, field: np.ndarray = FIELD) -> RefineResult:
    """Distinguish the candidate's new barrier and cost from the ordinary ones."""
    warm = "outer_start" in job
    barrier = 0.6002 if warm else 0.6
    calls = 3 if warm else 8
    return RefineResult(
        success=True,
        reason=None,
        saddle_positions=job["positions"] + field,
        e_start=-100.0,
        e_saddle=-100.0 + barrier,
        barrier=barrier,
        curvature=-1.0,
        delr_sad=0.01,
        attempts=(RefineAttempt(job["seeds"][0], None, 0.01, calls - 1),),
        force_calls=calls,
        prerelax_iterations=3,
    )


class Manager:
    """One-session scheduler returning independent ordinary and warm outcomes."""

    field = FIELD

    def __init__(self) -> None:
        self.jobs: list[dict] = []
        self.guesses: list[np.ndarray] = []
        self.candidate = {}
        self.ends = [POSITIONS, FINAL, POSITIONS, FINAL]
        self.forces = np.zeros_like(POSITIONS)

    def py_artn_refine(self, **job: Any) -> Future:
        """Submit one untouched ordinary or warm input."""
        self.jobs.append(job)
        data = output(job, self.field)
        if "outer_start" in job:
            data = data._replace(**self.candidate)
        f = Future()
        f.set_result(data)
        return f

    def global_minimize_with_results(self, **job: Any) -> tuple[np.ndarray, float]:
        """Record the two actual pushes, including any exterior."""
        i = len(self.guesses) % 4
        self.guesses.append(job["positions"].copy())
        return self.ends[i], -100.1 if i % 2 else -100.0

    def global_get_forces(self) -> np.ndarray:
        """Check the residual separately from the energy."""
        return self.forces


def run_step(
    store: AdaptiveCache | None,
    manager: Manager,
    stream: np.random.Generator,
    copies: int = 1,
) -> Refinement:
    """Exercise the actual coordinator rather than the lookup alone."""
    cfg = config() if store is None else store.config
    ref = Refinement(
        cfg,
        SimpleNamespace(info=lambda *a: None, progress_bar=lambda *a: None),
        _system(),
        SimpleNamespace(get_neighbors=lambda kind, atom: NEIGHBORS.copy()),
        SimpleNamespace(get_atoms_with_id=lambda event_id: [0]),
        manager,
        rng=stream,
        event_cache=store,
    )
    ref.get_total_refinements_todo = lambda df: (copies, 1.0)
    ref.get_rate_thr_refine = lambda df, k: 0.0
    ref.execute(pd.DataFrame([_event()] * copies), -100.0)
    return ref


@pytest.fixture(autouse=True)
def registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the placement known while checking dispatch."""
    monkeypatch.setattr("pykmc.refinement.PointSetRegistration", IdentityPSR)


def proven(store: AdaptiveCache) -> None:
    """One cold store and its first mandatory ordinary comparison."""
    manager = Manager()
    for _ in range(2):
        row = run_step(store, manager, np.random.default_rng(9)).results[0].ok_value()
        assert row.cache_source is None and row.dE_forward == 0.6
        info = store.take_step_info()
    assert info["paired_pass"] == info["first_checks"] == 1
    assert info["entries"] == info["audited"] == 1
    assert info["endpoint_minimizations"] == info["endpoint_force_checks"] == 4
    assert info["ordinary_calls"] == 8 and info["candidate_calls"] == 3
    assert info["accepted"] == 0


@pytest.mark.parametrize(
    ("strategy", "audit", "accept"),
    [
        ("adaptive_check", False, False),
        ("adaptive_refine", True, False),
        ("adaptive_refine", False, True),
    ],
)
def test_identical_seed_draws_and_fresh_barrier(
    strategy: str, audit: bool, accept: bool
) -> None:
    """Paired control is authoritative. Only a checked warm start may supply a fresh barrier.

    Gap: A direct cache hit does not exercise two starts with one seed draw.
    """
    store = cache(strategy=strategy, audit=audit)
    proven(store)
    manager, base = Manager(), Manager()
    stream, original = np.random.default_rng(13), np.random.default_rng(13)
    trial = run_step(store, manager, stream)
    run_step(None, base, original)
    row = trial.results[0].ok_value()
    assert row.refined == "T"
    assert row.cache_source == ("adaptive" if accept else None)
    assert row.dE_forward == (0.6002 if accept else 0.6)
    assert len(manager.jobs) == trial.n_run == (1 if accept else 2)
    assert all(j["seeds"] == base.jobs[0]["seeds"] for j in manager.jobs)
    assert stream.integers(2**32) == original.integers(2**32)
    ids, x = manager.jobs[-1]["outer_start"]
    np.testing.assert_array_equal(ids, [4])
    np.testing.assert_allclose(x, POSITIONS[ids] + FIELD[ids])
    np.testing.assert_allclose(manager.guesses[0], POSITIONS + FIELD * 0.85)
    np.testing.assert_allclose(manager.guesses[1][-1], POSITIONS[-1] + FIELD[-1])
    np.testing.assert_array_equal(row.outer_atoms, ids)
    np.testing.assert_allclose(row.outer_saddle_displacements, FIELD[ids])
    info = store.take_step_info()
    assert info["stored"] == 0 and info["entries"] == 1
    assert info["accepted"] == accept
    assert info["adaptive_choices"][0]["accepted"] == accept
    assert info["adaptive_choices"][0]["endpoint_max_forces"] == [0.0] * (
        2 if accept else 4
    )
    assert store.take_step_info()["hits"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "failed",
        "barrier",
        "curvature",
        "moved",
        "origin",
        "product",
        "residual",
        "not_finite",
        "reverse",
        "basin_threshold",
        "basin_outer",
    ],
)
def test_failed_warm_attempt_retries_unmodified_request(fault: str) -> None:
    """Refuse changed paths and endpoint failures before a rate can be installed.

    Gap: The smoke cases do not force each warm failure before the draw.
    """
    store = cache()
    proven(store)
    manager = Manager()
    if fault == "failed":
        manager.candidate.update(success=False, reason="did not converge")
    elif fault == "barrier":
        manager.candidate.update(barrier=-0.01)
    elif fault == "curvature":
        manager.candidate.update(curvature=0.0)
    elif fault == "moved":
        manager.candidate.update(saddle_positions=POSITIONS + FIELD + [0.0, 0.024, 0.0])
    elif fault == "origin":
        manager.ends[0] = POSITIONS.copy()
        manager.ends[0][-1, 1] += 0.051
    elif fault == "product":
        manager.ends[1] = POSITIONS
    elif fault == "residual":
        manager.forces[-1, 2] = 0.0011
    elif fault == "not_finite":
        manager.candidate.update(e_saddle=np.nan)
    elif fault in ("basin_threshold", "basin_outer"):
        # Continuous tolerances alone admit both of these changes. The two
        # barriers straddle the trigger, or the warm row drops atom 4.
        store.config.control.basin = True
        store.config.basin = SimpleNamespace(
            energy_thr=0.6001 if fault == "basin_threshold" else 0.7
        )
        if fault == "basin_outer":
            store.config.reconstruction.saddle_disp_thr = 0.0295
            field = FIELD.copy()
            field[4, 1] = 0.029
            manager.candidate.update(saddle_positions=POSITIONS + field)
    else:
        store.sampling = SimpleNamespace(random=lambda: 0.0)
        manager.ends[3] = FINAL.copy()
        manager.ends[3][-1, 2] += 0.06
    trial = run_step(store, manager, np.random.default_rng(14))
    row = trial.results[0].ok_value()
    assert row.dE_forward == 0.6 and row.cache_source is None
    assert trial.n_run == len(manager.jobs) == 2
    warm, ordinary = manager.jobs
    assert "outer_start" in warm and "outer_start" not in ordinary
    assert warm["seeds"] == ordinary["seeds"]
    np.testing.assert_allclose(ordinary["saddle_positions"], SADDLE)
    np.testing.assert_allclose(ordinary["positions"], POSITIONS)
    info = store.take_step_info()
    assert info["fallbacks"] == 1 and info["accepted"] == 0
    assert info["candidate_calls"] + info["ordinary_calls"] == 11
    assert info["entries"] == info["entry_bytes"] == 0
    if fault in ("reverse", "basin_threshold", "basin_outer"):
        assert info["audit_failed"] == 1
        # A basin run names the disagreement; a run without basins keeps the
        # step report it had.
        reasons = {key for key in info if key.startswith("different_")}
        assert (
            reasons
            == {
                "reverse": set(),
                "basin_threshold": {"different_trigger"},
                "basin_outer": {"different_exterior"},
            }[fault]
        )
    if fault == "residual":
        assert info["adaptive_choices"][0]["endpoint_max_forces"] == [0.0011]


def test_earlier_failure_invalidates_dispatched_peer_and_flags_previous_step() -> None:
    """A batch cannot consume a withdrawn ID, even if its jobs were already submitted.

    Gap: A single lookup cannot expose stale proposals in flight.
    """
    store = cache()
    proven(store)
    run_step(store, Manager(), np.random.default_rng(44))
    assert store.take_step_info()["unpaired"] == 1
    manager = Manager()
    manager.candidate.update(curvature=1.0)
    ref = run_step(store, manager, np.random.default_rng(50), copies=2)
    assert all(r.ok_value().cache_source is None for r in ref.results)
    info = store.take_step_info()
    assert info["stale"] == 1 and info["fallbacks"] == 2
    assert info["suspect_since_step"] == 3
    assert info["adaptive_alerts"][0]["unpaired_steps"] == [3]
    assert ref.n_run == 4


@pytest.mark.parametrize("sample", [True, False])
def test_late_failure_withdraws_earlier_success(sample: bool) -> None:
    """An independent later failure invalidates a proposed row before selection.

    Gap: A late disagreement is invisible to a per-request assertion.
    """
    store = cache()
    proven(store)
    store.sampling = SimpleNamespace(random=lambda: 0.0 if sample else 0.5)
    left, lm = request(store)
    right, rm = request(store)
    first = left.finish(lm, output(lm.jobs[0]))
    assert left.used is not None
    failed = right.finish(rm, output(rm.jobs[0])._replace(success=False))
    result = left.finalize(lm, first)
    assert right.finalize(rm, failed).barrier == result.barrier == 0.6
    assert left.used is None and right.used is None
    assert len(lm.jobs) == len(rm.jobs) == 2
    assert lm.jobs[0]["seeds"] == lm.jobs[1]["seeds"]
    assert "outer_start" not in lm.jobs[1]
    info = store.take_step_info()
    assert info["fallbacks"] == 2 and info["stale"] == 1
    assert info["accepted"] == 0 and not info.get("unpaired")
    assert info["ordinary_calls"] == 16 and info["candidate_calls"] == 6
    assert all(not c["accepted"] for c in info["adaptive_choices"])


@pytest.mark.parametrize("moved", [0.0, 1e-6])
def test_identical_requests_share_one_endpoint_check(moved: float) -> None:
    """Within a step, only a request identical in every input reuses an endpoint check.

    Gap: The ratchet counts refinement force calls, not repeated endpoint relaxations.
    """
    store = cache()
    proven(store)
    left, lm = request(store)
    right, rm = request(store)
    left.finish(lm, output(lm.jobs[0]))
    field = FIELD.copy()
    field[-1, 0] += moved
    right.finish(rm, output(rm.jobs[0], field))
    assert left.used is not None and right.used is not None
    assert len(lm.guesses) == 2
    assert len(rm.guesses) == (2 if moved else 0)
    info = store.take_step_info()
    assert info["endpoint_minimizations"] == (4 if moved else 2)
    assert info.get("endpoint_checks_shared", 0) == (0 if moved else 1)
    forces = [c["endpoint_max_forces"] for c in info["adaptive_choices"]]
    assert forces == [[0.0, 0.0], [0.0, 0.0]]


def test_product_must_be_distinct_from_current_input() -> None:
    """Residuals of opposite signs cannot turn a return into two different minima.

    Gap: A core-only match can hide a return to the source.
    """
    store = cache()
    trial, manager = request(
        store, placement={"final": POSITIONS[NEIGHBORS] + [0.03, 0.0, 0.0]}
    )
    manager.ends[:2] = [POSITIONS - [0.03, 0.0, 0.0], POSITIONS + [0.03, 0.0, 0.0]]
    assert trial._land(manager, output(trial.job), FIELD) is None


@pytest.mark.parametrize(("selected", "in_step"), [(0, False), (1, False), (1, True)])
def test_persist_warm_rows_after_deduplication(selected: int, in_step: bool) -> None:
    """Ordinary rows with missing IDs must not appear among warm uses.

    Gap: Totals cannot identify the surviving or selected placement.
    """
    sim = KMC.__new__(KMC)
    sim.event_cache = cache()
    active = ActiveEventTable.__new__(ActiveEventTable)
    active.table = pd.DataFrame(
        {
            "num_reference_event": [3, 5],
            "atom_index": [10, 20],
            "energy_barrier": [0.6, 0.5],
            "k": [1.0, 2.0],
            "cache_source": pd.array([None, "adaptive"], dtype="string"),
            "cache_entry_id": pd.array([None, 0], dtype="Int64"),
        }
    )
    if in_step:
        # The in-step exit replaces both the table and the selected index.
        sim._record_adaptive_draw(active, selected)
        active.table = active.table.iloc[:1]
    info = sim._cache_step_info(active, 0 if in_step else selected)
    assert info["adaptive_rows"] == [
        dict(
            active_index=1,
            id=0,
            reference=5,
            centre=20,
            barrier_eV=0.5,
            rate_per_ps=2.0,
            selected=selected == 1,
        )
    ]
    active.table = active.table.drop(columns=["cache_source", "cache_entry_id"])
    assert sim._cache_step_info(active, 0)["adaptive_rows"] == []
    sim.event_cache = None
    assert sim._cache_step_info(active, 0) is None


@pytest.mark.parametrize(
    "failure", ["warm", "placement", "solo", "ordinary", "unrelated", "all"]
)
def test_withdrawal_during_execution(failure: str) -> None:
    """No redraw with a withdrawn warm row. Keep the history even on the last failure.

    Gap: Successful runs never exercise a failed final draw.
    """
    store = cache()
    proven(store)
    first = store.entries[3][0]
    other = replace(first, identifier=first.identifier + 1)
    store.entries[3].append(other)
    store.bytes += other.size
    store.unpaired = {first.identifier: [6], other.identifier: [4, 6]}
    store.step = 7
    warm = failure in ("warm", "placement", "solo")
    peer = other
    if failure == "unrelated":
        peer = replace(other, identifier=other.identifier + 1)
        store.entries[4] = [peer]
        store.bytes += peer.size
        store.unpaired[peer.identifier] = [2]
    sim = KMC.__new__(KMC)
    sim._lives = []
    sim.event_cache = store
    log: list[str] = []
    sim.loggers = SimpleNamespace(
        info=lambda *a: None, error=lambda name, message: log.append(message)
    )
    sim.reference_table = ReferenceEventTable.__new__(ReferenceEventTable)
    sim.reference_table.table = pd.DataFrame([_event()]).assign(idx_backward=3)
    active = ActiveEventTable.__new__(ActiveEventTable)
    active.table = pd.DataFrame(
        {
            "num_reference_event": [3, 4 if failure == "unrelated" else 3],
            "refined": ["T", "T"],
            "cache_source": ["adaptive" if warm else None, "adaptive"],
            "cache_entry_id": pd.array(
                [first.identifier if warm else None, peer.identifier],
                dtype="Int64",
            ),
        }
    )
    if failure == "solo":
        active.table = active.table.iloc[:1]
    if failure == "all":
        active.table = active.table.iloc[:1].drop(
            columns=["cache_source", "cache_entry_id"]
        )
    draws: list[int] = []

    def draw(table: ActiveEventTable) -> tuple[int, float, float]:
        draws.append(len(table.table))
        return 0, 0.5, 1.0

    reason = (
        ErrorType.RECONSTRUCTION_INVALID_PLACEMENT
        if failure == "placement"
        else ErrorType.RECONSTRUCTION_INVALID_MIN1
    )
    bad = Err(ErrorInfo(type=reason, message="min1"))
    sim._select_event = draw
    sim._reconstruction_active_event = lambda *a: bad if len(draws) == 1 else Ok(None)
    sim.manager = SimpleNamespace(shutdown=lambda: None)
    if failure == "unrelated":
        assert sim.reconstruction(active)[0].is_ok()
        assert draws == [2, 1]
        assert store.unpaired == {peer.identifier: [2]}
        assert list(store.entries) == [4] and store.bytes == peer.size
    elif failure == "all":
        with pytest.raises(SystemExit):
            sim.reconstruction(active)
        assert draws == [1]
    else:
        with pytest.raises(RuntimeError, match="Stopping before another draw"):
            sim.reconstruction(active)
        assert draws == ([1] if failure == "solo" else [2])
    assert store.alerts[-1]["reference"] == 3
    assert store.alerts[-1]["unpaired_steps"] == [4, 6]
    assert store.suspect_since == 4
    if failure != "unrelated":
        assert not store.entries and store.bytes == 0
        assert "suspect_since_step=4" in log[0] and "unpaired_steps" in log[0]


@pytest.mark.parametrize(
    "failures,shared",
    [([3], False), ([3], True), ([5], True), ([3, 5], True), ([5, 3], True)],
)
@pytest.mark.parametrize("placement_only", [False, True])
def test_reverse_withdrawal_before_redraw(
    failures: list[int], shared: bool, placement_only: bool
) -> None:
    """Retire exactly the partners the real purge would drop, across multiple redraws.

    Gap: One failing row can retire a different logical reference.
    """
    store = cache()
    proven(store)
    store.entries[4] = store.entries.pop(3)
    identifier = store.entries[4][0].identifier
    store.unpaired[identifier] = [2]
    sim = KMC.__new__(KMC)
    sim.event_cache = store
    sim._lives = []
    log: list[str] = []
    sim.loggers = SimpleNamespace(
        info=lambda *a: None, error=lambda name, message: log.append(message)
    )
    ref = ReferenceEventTable.__new__(ReferenceEventTable)
    ids = [3, 4, 5] if shared else [3, 4]
    ref.table = pd.DataFrame(
        {"idx_ref": ids, "idx_backward": [4, 3, 4][: len(ids)], "event_id": ids}
    )
    sim.reference_table = ref
    initial = ref.table.copy()
    active = ActiveEventTable.__new__(ActiveEventTable)
    active.table = pd.DataFrame(
        {
            "num_reference_event": [*failures, 4],
            "refined": "T",
            "cache_source": [None] * len(failures) + ["adaptive"],
            "cache_entry_id": [None] * len(failures) + [identifier],
        }
    )
    draws: list[int] = []

    def draw(table: ActiveEventTable) -> tuple[int, float, float]:
        draws.append(int(table.table.at[0, "num_reference_event"]))
        return 0, 0.5, 1.0

    sim._select_event = draw
    reason = (
        ErrorType.RECONSTRUCTION_INVALID_PLACEMENT
        if placement_only
        else ErrorType.RECONSTRUCTION_INVALID_MIN1
    )
    bad = Err(ErrorInfo(type=reason, message="min1"))
    sim._reconstruction_active_event = lambda *a: Ok(None) if draws[-1] == 4 else bad
    surviving = shared and len(failures) == 1
    if placement_only or surviving:
        result, _, _, _, pending, _ = sim.reconstruction(active)
        assert result.is_ok()
        assert pending == ([] if placement_only else failures)
        assert draws == [*failures, 4] and not store.alerts
        assert store.unpaired[identifier] == [2]
    else:
        with pytest.raises(RuntimeError, match="Stopping before another draw"):
            sim.reconstruction(active)
        assert draws == failures
        assert store.suspect_since == 2 and not store.unpaired
        assert store.alerts[-1]["reference"] == 4
        assert "suspect_since_step=2" in log[0]
    pd.testing.assert_frame_equal(ref.table, initial)
    if placement_only:
        assert 4 in store.entries
        return
    ref.remove(failures)
    assert (4 in store.entries) == surviving
    links = dict(zip(ref.table["idx_ref"], ref.table["idx_backward"], strict=True))
    if surviving:
        owner = 5 if failures == [3] else 3
        assert links == {owner: 4, 4: owner}
    else:
        assert not links


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "image",
        "offset",
        "source",
        "product",
        "energy",
        "nan",
        "missing",
        "control",
        "first_control",
        "control_peer",
        "drift",
    ],
)
def test_check_executed_endpoints_before_install(fault: str) -> None:
    """A matching core alone cannot validate the actual worker's landing.

    Gap: A group can land elsewhere even after a valid independent check.
    """
    store = cache(
        strategy="adaptive_check" if fault == "control" else "adaptive_refine"
    )
    control = fault in ("control", "first_control", "control_peer")
    if fault in ("first_control", "control_peer"):
        run_step(store, Manager(), np.random.default_rng(9))
        store.take_step_info()
    else:
        proven(store)
    manager = Manager()
    if fault == "drift":
        manager.ends[1] = FINAL.copy()
        manager.ends[1][0, 0] += 0.04
    event = run_step(store, manager, np.random.default_rng(9)).results[0].ok_value()
    assert (event.cache_source == "adaptive") == (not control)
    sim = KMC.__new__(KMC)
    sim.config = store.config
    sim.system = _system()
    sim.event_cache = store
    sim._lives = []
    sim.manager = manager
    sim.loggers = SimpleNamespace(info=lambda *a: None, error=lambda *a: None)
    sim.reference_table = ReferenceEventTable.__new__(ReferenceEventTable)
    sim.reference_table.table = pd.DataFrame([_event()]).assign(idx_backward=3)
    rate = SimpleNamespace(
        compute=lambda jobs: [Ok(SimpleNamespace(k=1.0, prefactor=1.0)) for _ in jobs]
    )
    sim.active_table = ActiveEventTable(sim.config, rate)
    sim.neighbors_list = SimpleNamespace(get_neighbors=lambda *args: NEIGHBORS)
    active = sim.add_active_events([event])
    if fault == "missing":
        active.table = active.table.drop(columns=["cache_guard_id"])
    if fault == "control_peer":
        peer = active.table.copy()
        peer["cache_source"] = "adaptive"
        active.table = pd.concat([active.table, peer], ignore_index=True)
    draws = []

    def draw(table: ActiveEventTable) -> tuple[int, float, float]:
        draws.append(0)
        return 0, 0.5, 1.0

    sim._select_event = draw
    x0, x1 = POSITIONS.copy(), FINAL.copy()
    if fault == "image":
        x1[-1] += CELL[0]
    if fault == "source":
        x0[-1, 1] += 0.1
    if fault == "drift":
        x1[0, 0] += 0.08
    if fault == "product" or control:
        x1[-1, 1] += 0.1
    if fault == "nan":
        x1[-1, 0] = np.nan
    offset = 1.0 if fault == "offset" else 0.0
    ends = iter(
        [(x0, -100.0 + offset), (x1, -100.09 if fault == "energy" else -100.1 + offset)]
    )
    manager.group_minimize_with_results = lambda **kwargs: next(ends)
    if fault == "control_peer":
        with pytest.raises(RuntimeError, match="before installing"):
            sim.reconstruction(active)
        assert not store.entries and not store.checked
    elif fault in ("none", "image", "offset") or control:
        assert sim.reconstruction(active)[0].is_ok()
        info = store.take_step_info()
        assert info["endpoint_array_bytes"] == 2 * POSITIONS.nbytes
        assert info["execution_checks"][0]["passed"] == (not control)
        assert store.guard_bytes == 0 and not store.guards
        if control:
            assert not store.checked and not store.entries
            retry = (
                run_step(store, Manager(), np.random.default_rng(9))
                .results[0]
                .ok_value()
            )
            assert retry.cache_source is None and store.counts["hits"] == 0
            assert info["adaptive_alerts"][-1]["reason"] == "control execution"
    else:
        with pytest.raises(RuntimeError, match="Stopping before another draw"):
            sim.reconstruction(active)
        assert not store.entries and store.suspect_since == 3
    assert draws == [0]
    np.testing.assert_allclose(sim.system.positions, POSITIONS, atol=1e-12)


@pytest.mark.parametrize(
    ("case", "hits", "passed", "accepted", "fallbacks"),
    [
        ("off", 0, 0, 0, 0),
        ("cold", 0, 0, 0, 0),
        ("deferred", 0, 0, 0, 0),
        ("first", 1, 1, 0, 0),
        ("check", 1, 1, 0, 0),
        ("audit", 1, 1, 0, 0),
        ("qualified", 1, 1, 1, 0),
        ("reordered", 1, 1, 1, 0),
        ("repeated", 1, 1, 0, 0),
        ("withdrawn", 2, 1, 0, 2),
        ("threshold", 1, 0, 0, 1),
        ("outer", 1, 0, 0, 1),
        ("target", 1, 0, 0, 1),
        ("assembled", 1, 0, 0, 1),
        ("capacity", 1, 1, 0, 1),
        ("transport", 1, 0, 0, 1),
        ("failed_warm", 1, 0, 0, 1),
        ("failed_ordinary", 1, 0, 0, 1),
    ],
)
def test_adaptive_absorbing_exit(
    case: str,
    hits: int,
    passed: int,
    accepted: int,
    fallbacks: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Install one fresh live exit from a same-seed pair without training the outer cache.

    Gap: No ratchet compares a warm refinement to a built graph target
    or verifies the rate and full saddle installed on the absorbing row.
    """
    from pykmc.basins.basin import BasinsGenericEvents, StateData
    from pykmc.basins.connectivity import BasinStatesConnectivity
    from pykmc.config import BasinConfig, RateConstantConfig
    from pykmc.constants import KB
    from pykmc.rate_constant import RateConstant
    from pykmc.refinement import draw_refine_seeds

    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", IdentityPSR)
    strategy = "adaptive_check" if case == "check" else "adaptive_refine"
    store = cache(strategy=strategy, audit=case == "audit")
    cfg = store.config
    cfg.control.basin = True
    cfg.experimental = SimpleNamespace(local_basins=True, adaptive_basins=True)
    cfg.basin = BasinConfig(
        energy_thr=0.5,
        d_exit=1.0,
        whole_defect_volume_placeholder=True,
        one_event_placeholder=True,
        one_event_clock_placeholder="queue",
    )
    if case == "first":
        run_step(store, Manager(), np.random.default_rng(9))
        store.take_step_info()
        assert store.entries and not any(store.checked.values())
    elif case != "cold":
        proven(store)
        # An outer ordinary event already owns a guard for exactly this placement.
        event = (
            run_step(store, Manager(), np.random.default_rng(9)).results[0].ok_value()
        )
        assert event.cache_guard_id in store.guards

    def outer_state() -> tuple:
        return (
            {k: tuple(id(e) for e in v) for k, v in store.entries.items()},
            {k: frozenset(v) for k, v in store.checked.items()},
            {k: id(v) for k, v in store.guards.items()},
            store.guard_bytes,
            store.next_guard,
            store.next_id,
            store.step,
        )

    before = outer_state()
    if case == "capacity":
        monkeypatch.setattr("pykmc.adaptive_cache.MAX_BYTES", POSITIONS.nbytes)

    class ExitManager(Manager):
        def group_get_total_energy(self, positions: np.ndarray) -> float:
            return -99.39 if case == "assembled" else -99.4

        def py_artn_refine(self, **job: Any) -> Future:
            future = super().py_artn_refine(**job)
            if case == "transport" and "outer_start" in job:
                broken = Future()
                broken.set_exception(RuntimeError("lost supplemental worker reply"))
                return broken
            if case != "failed_ordinary" or "outer_start" in job:
                return future
            failed = Future()
            failed.set_result(
                future.result()._replace(success=False, reason="unconverged")
            )
            return failed

    manager = ExitManager()
    warm = POSITIONS + FIELD
    warm[0, 0] += 0.003
    warm[4, 1] += 0.002
    if case == "outer":
        cfg.reconstruction.saddle_disp_thr = 0.0295
        warm[4, 1] = POSITIONS[4, 1] + 0.029
    elif case == "threshold":
        cfg.basin.energy_thr = 0.6001
    elif case == "failed_warm":
        manager.candidate.update(success=False, reason="unconverged")
    # Renumber every atom after qualification, including the centre and exterior.
    order = np.arange(len(FIELD))
    if case == "reordered":
        order = np.roll(order, 1)
    ids = np.argsort(order)
    core, outer = ids[NEIGHBORS], ids[[4]]
    centre = int(core[0])
    source = _system()
    source.update_positions(POSITIONS[order])
    manager.field = FIELD[order]
    manager.ends = [end[order] for end in manager.ends]
    manager.candidate.update(saddle_positions=warm[order])
    # A cold reference reaching the same pair protects both channels. A later
    # mismatch on another pair using the same start must withdraw the first.
    references = [3, 4] if case == "repeated" else [3]
    edges = [(1, ref) for ref in references]
    if case == "withdrawn":
        edges.append((2, 3))
    events = pd.DataFrame([_event()] * len(references)).assign(
        idx_ref=references, k_pref=7.0
    )
    stream, baseline = np.random.default_rng(42), np.random.default_rng(42)
    seeds = [draw_refine_seeds(baseline, cfg) for _ in edges]
    cfg.rateconstant = RateConstantConfig(style="constant", k0=1.0, T=600.0)
    rates = RateConstant.create("constant", T=600.0, config=cfg.rateconstant)
    explorer = BasinsGenericEvents(
        cfg,
        SimpleNamespace(table=events),
        set(),
        manager,
        rate_constant=rates,
        rng=stream,
    )
    explorer.adaptive_cache = None if case == "off" else store
    explorer._exit_excluded_states = set()
    explorer._deferred_states = {1} if case == "deferred" else set()
    neighbors = SimpleNamespace(get_neighbors=lambda kind, atom: core.copy())
    explorer.states = {
        0: StateData(source, object(), neighbors, transient=True, energy=-100.0)
    }
    table = explorer.connectivity_table = BasinStatesConnectivity()
    for destination, ref in edges:
        product = FINAL.copy()
        if case == "target" or destination == 2:
            # Both starts land on FINAL and agree on every core atom with the graph.
            product[4, 2] += 0.08
        target = _system()
        target.update_positions(product[order])
        explorer.states[destination] = StateData(
            None if case == "deferred" else target, None, None, energy=-100.1
        )
        table.add_connectivity(
            0, destination, ref, centre, 0, False, 0.57, 1.0, 0.67, 1.0
        )
    result = explorer.refine_absorbing(source)
    assert outer_state() == before
    assert stream.bit_generator.state == baseline.bit_generator.state
    assert store.counts["basin_hits"] == hits
    assert store.counts["basin_paired_pass"] == passed
    assert store.counts["basin_accepted"] == accepted
    assert store.counts["basin_fallbacks"] == fallbacks
    assert store.counts["basin_stale"] == (case == "withdrawn")
    assert [j["seeds"] for j in manager.jobs] == seeds + seeds[:hits]
    assert store.counts["basin_supplement_failed"] == (case == "transport")
    assert store.counts["basin_different_assembled_saddle"] == (case == "assembled")
    for job in manager.jobs:
        np.testing.assert_allclose(job["saddle_positions"], SADDLE)
        np.testing.assert_allclose(job["positions"], POSITIONS[order])
        if "outer_start" in job:
            outside, points = job["outer_start"]
            np.testing.assert_array_equal(outside, outer)
            np.testing.assert_allclose(points, POSITIONS[[4]] + FIELD[[4]])
    key = (0, 1, centre, 3, 0)
    assert set(explorer.exit_landings) == ({key} if accepted else set())
    if case == "failed_ordinary":
        assert not result.is_ok() and not explorer.cacheable
        assert key not in explorer.live_saddle_atoms
        return
    assert result.is_ok()
    barrier = 0.6002 if accepted else 0.6
    np.testing.assert_allclose(table.df.dE_forward, barrier)
    np.testing.assert_allclose(
        table.df.k_forward, 7.0 * np.exp(-barrier / (KB * 600.0))
    )
    saddle = warm if accepted else POSITIONS + FIELD
    for destination, ref in edges:
        channel = (0, destination, centre, ref, 0)
        np.testing.assert_allclose(
            explorer.absorbing_saddle_positions[channel], saddle[NEIGHBORS]
        )
        shell, ids, vectors = explorer.live_saddle_atoms[channel]
        np.testing.assert_array_equal(shell, core)
        np.testing.assert_array_equal(ids, outer)
        np.testing.assert_allclose(vectors, saddle[[4]] - POSITIONS[[4]])
    if accepted:
        landing = explorer.exit_landings[key]
        assert all(landing is not guard for guard in store.guards.values())
        assert landing.centre == centre
        np.testing.assert_allclose(landing.product, FINAL[order])


@pytest.mark.parametrize("sample", [True, False])
def test_no_room_for_guard_keeps_ordinary(
    sample: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full guard budget cannot allow unchecked firing or duplicate an audit.

    Gap: Small smoke cases do not exhaust the endpoint memory allowance.
    """
    store = cache()
    proven(store)
    if sample:
        store.sampling = SimpleNamespace(random=lambda: 0.0)
    monkeypatch.setattr("pykmc.adaptive_cache.MAX_BYTES", POSITIONS.nbytes)
    manager = Manager()
    row = run_step(store, manager, np.random.default_rng(9)).results[0].ok_value()
    assert row.cache_source is None and row.cache_guard_id is None
    assert row.dE_forward == 0.6 and len(manager.jobs) == 2
    info = store.take_step_info()
    assert info["guard_capacity"] == info["fallbacks"] == 1
    assert info["accepted"] == 0 and info["entries"] == 1
    assert info["ordinary_calls"] == 8 and info["candidate_calls"] == 3


def test_first_check_needs_space_for_the_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defer qualification until a paired result can be checked at execution.

    Gap: Exhaustion after qualification misses the first control for a new turn.
    """
    store = cache()
    manager = Manager()
    run_step(store, manager, np.random.default_rng(9))
    assert store.take_step_info()["stored"] == 1
    with monkeypatch.context() as limit:
        limit.setattr("pykmc.adaptive_cache.MAX_BYTES", POSITIONS.nbytes)
        row = run_step(store, manager, np.random.default_rng(9)).results[0].ok_value()
    assert row.cache_source is None and row.cache_guard_id is None
    info = store.take_step_info()
    assert info["paired_pass"] == info["first_checks"] == info["guard_capacity"] == 1
    assert not any(store.checked.values())
    row = run_step(store, manager, np.random.default_rng(9)).results[0].ok_value()
    assert row.cache_source is None and row.cache_guard_id is not None
    retry = store.take_step_info()
    assert retry["paired_pass"] == retry["first_checks"] == 1
    assert retry["accepted"] == 0 and retry["ordinary_calls"] == 8
    assert any(store.checked.values())


def test_paired_check_shares_one_endpoint_allowance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memoized endpoint checks and held controls fit one allowance together.

    The control is held as without memoization; a memoized check gives way.

    Gap: Small smoke cases do not exhaust the endpoint memory allowance.
    """
    store = cache()
    run_step(store, Manager(), np.random.default_rng(9))
    assert store.take_step_info()["stored"] == 1
    room = 2 * POSITIONS.nbytes  # One landing: both endpoints, nothing frozen
    monkeypatch.setattr("pykmc.adaptive_cache.MAX_BYTES", room)
    trial, manager = request(store)
    assert trial.compare
    trial.finish(manager, output(manager.jobs[0]))
    assert trial.guard_id is not None and any(store.checked.values())
    kept = {id(g): g for g in store.guards.values()}
    kept.update({id(x): x for x, _ in store.landings.values() if x is not None})
    assert sum(x.size for x in kept.values()) == room
    info = store.take_step_info()
    assert info["endpoint_array_bytes"] == room and info["paired_pass"] == 1
    assert "guard_capacity" not in info


def test_potential_duplicate_keeps_ordinary() -> None:
    """Guard same-centre copies before active-table deduplication.

    Their ordinary controls are queued with the batch, before any endpoint
    check, and each runs once.

    Gap: A hit count cannot show that a competing rate was merged.
    """
    store = cache()
    proven(store)
    manager = Manager()
    relax = manager.global_minimize_with_results
    queued: list[int] = []

    def first_check(**job: Any) -> tuple[np.ndarray, float]:
        queued.append(len(manager.jobs))
        return relax(**job)

    manager.global_minimize_with_results = first_check
    ref = run_step(store, manager, np.random.default_rng(50), copies=2)
    assert all(r.ok_value().cache_source is None for r in ref.results)
    assert queued[0] == len(manager.jobs) == ref.n_run == 4
    assert [j["seeds"] for j in manager.jobs[2:]] == [
        j["seeds"] for j in manager.jobs[:2]
    ]
    assert all("outer_start" not in j for j in manager.jobs[2:])
    info = store.take_step_info()
    assert info["protected_channels"] == info["paired_pass"] == 2
    assert info["accepted"] == 0
    assert info["ordinary_calls"] == 16 and info["candidate_calls"] == 6


def request(
    store: AdaptiveCache,
    order: np.ndarray | None = None,
    shift: float = 0.0,
    **updates: Any,
) -> tuple[AdaptiveTrial, Manager]:
    """Move the same input across a seam with independent ID and neighbour order."""
    ids = np.arange(len(POSITIONS)) if order is None else order
    core = NEIGHBORS if order is None else NEIGHBORS[::-1]
    target = np.argsort(ids)[core]
    xyz = (POSITIONS[ids] + shift) % 10.0
    q = Placement(
        3,
        0.6,
        (FINAL[core] + shift) % 10.0,
        FINAL[core] - POSITIONS[core],
        np.eye(3),
        core,
        None,
    )
    q = replace(q, **updates.pop("placement", {}))
    job = dict(
        cell=CELL,
        pbc=np.ones(3, bool),
        positions=xyz,
        types=["Fe"] * len(xyz),
        central_atom=int(np.argsort(ids)[0]),
        saddle_idx=target,
        saddle_positions=(SADDLE[core] + shift) % 10.0,
        seeds=[8, 5],
        movable=np.arange(len(xyz)),
        relax_radius=None,
    )
    job.update(updates)
    trial, manager = AdaptiveTrial(store, q), Manager()
    trial.submit(manager, job)
    return trial, manager


@pytest.mark.parametrize("noise", [0.0, 1e-7])
def test_registered_turn_moves_the_exterior_on_the_same_map(noise: float) -> None:
    """Even for an axial core, rotate every outer vector onto its own target ID.

    Gap: Core-only comparisons miss an incorrectly turned exterior.
    """
    store = cache(orientation="any")
    proven(store)
    turn = np.diag([1.0, -1.0, -1.0])
    centre = POSITIONS[0]
    xyz = (POSITIONS - centre) @ turn + centre
    trial, manager = request(
        store,
        positions=xyz,
        saddle_positions=(SADDLE - centre) @ turn + centre,
        placement=dict(
            turn=turn
            @ np.array([[1.0, noise, 0.0], [-noise, 1.0, 0.0], [0.0, 0.0, 1.0]])
        ),
    )
    assert trial.start is not None
    assert "outer_start" not in manager.jobs[0]  # unverified orientation
    assert trial.compare and store.counts["first_checks"] == 1
    ids, outside = trial._candidate()["outer_start"]
    np.testing.assert_array_equal(ids, [4])
    np.testing.assert_allclose(outside, xyz[ids] + FIELD[ids] @ turn)
    assert outside[0, 1] < xyz[4, 1]


def test_rotation_must_preserve_the_periodic_cell() -> None:
    """A local symmetry is insufficient when matching an entire periodic field.

    Gap: A local fit does not establish periodic compatibility.
    """
    store = cache(orientation="any")
    proven(store)
    theta = 0.01
    c, s = np.cos(theta), np.sin(theta)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    trial, _ = request(store, placement=dict(turn=turn))
    assert trial.start is None
    assert store.counts["turn_or_size_rejected"] == 1


def test_reordered_crossing_preserves_every_vector() -> None:
    """Use target IDs, including the outer one, after crossing a periodic seam.

    Gap: Small examples keep a fixed atom and neighbour order.
    """
    store = cache()
    proven(store)
    order = np.array([3, 4, 1, 2, 0])
    trial, manager = request(store, order, 8.98)
    assert trial.start is not None
    job = manager.jobs[0]
    idx, outside = job["outer_start"]
    np.testing.assert_array_equal(idx, [1])
    np.testing.assert_allclose(outside, (POSITIONS[4:] + FIELD[4:] + 8.98) % 10)
    np.testing.assert_allclose(job["saddle_positions"], (SADDLE[::-1] + 8.98) % 10)


@pytest.mark.parametrize(
    "change",
    [
        dict(types=["Fe"] * 4 + ["Ni"]),
        dict(movable=NEIGHBORS),
        dict(placement=dict(frozen=np.array([4]))),
        dict(placement=dict(turn=np.diag([1.0, -1.0, -1.0]))),
        dict(placement=dict(core_order=np.array([1, 0, 2, 3]))),
        dict(placement=dict(destination=FINAL[:4] - POSITIONS[:4] + 0.011)),
        dict(saddle_positions=SADDLE + [0.0, 0.021, 0.0]),
        dict(positions=np.vstack((POSITIONS[:4], POSITIONS[-1] + [0.0, 0.025, 0.0]))),
        dict(positions=np.vstack((POSITIONS[:4], POSITIONS[1] + [0.0, 0.001, 0.0]))),
    ],
    ids=[
        "species",
        "movable",
        "frozen",
        "turn-exterior",
        "registration",
        "destination",
        "saddle",
        "unmatched-outer",
        "two-partners",
    ],
)
@pytest.mark.parametrize("primed", [False, True])
def test_changed_site_or_copy_is_an_ordinary_request(
    change: dict, primed: bool
) -> None:
    """A miss cannot quietly truncate an exterior or change a symmetry copy.

    It cannot reuse the offsets or tree of an earlier request at another minimum.

    Gap: Routine examples do not vary one matching constraint at a time.
    """
    store = cache()
    proven(store)
    if primed:
        assert request(store)[0].start is not None
    trial, manager = request(store, **change)
    assert trial.start is None and "outer_start" not in manager.jobs[0]
    assert store.counts["refusals"] == 1


@pytest.mark.parametrize("alternative", ["core", "outer", "support"])
def test_divergent_compatible_saddles_refuse_before_use(alternative: str) -> None:
    """Compare all alternatives and never fill a missing observation with zero.

    Gap: A converged refinement alone cannot identify the intended path.
    """
    store = cache()
    first, _ = request(store)
    left, right = FIELD.copy(), FIELD.copy()
    if alternative == "core":
        left[0, 2], right[0, 2] = -0.015, 0.015
    elif alternative == "outer":
        right[-1, 1] *= -1
    else:
        left[-1, 1], right[-1, 1] = -0.0009, 0.0197
    store.store(first, left)
    store.store(first, right)
    trial, manager = request(store)
    assert trial.start is None and "outer_start" not in manager.jobs[0]
    assert store.counts["ambiguous_path"] == 1
    trial.finish(manager, output(trial.job))
    assert len(store.entries[3]) == 2


def test_small_uncertainty_on_verified_common_support() -> None:
    """Resolve threshold ties only if the entire box of possible motions is safe.

    Gap: Checking each candidate alone misses differences between candidates.
    """
    store = cache()
    trial, _ = request(store)
    for motion in (0.0009, 0.0011):
        field = FIELD.copy()
        field[-1, 1] = motion
        store.store(trial, field)
    again, _ = request(store)
    assert again.start is not None
    assert store.counts["alternatives"] == 1


def test_tied_displacement_tail_and_entry_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the whole core and complete ties. A limit refuses the store, never the job.

    Gap: A typical saddle does not put ties at the storage boundary.
    """
    sq = np.array([0.0, 6e-5, 6e-5, 1e-6, 0.01])
    np.testing.assert_array_equal(
        _keep(sq, np.array([0])), [True, True, True, False, True]
    )
    store = cache(max_entries=1)
    trial, _ = request(store)
    store.store(trial, FIELD)
    store.store(trial, FIELD)
    info = store.take_step_info()
    assert info["entry_bytes"] == info["peak_entry_bytes"] > 0
    assert info["entries"] == info["not_stored_full"] == 1
    assert info["adaptive_stores"][0]["whole_cell"]
    assert info["adaptive_stores"][0]["vectors"] == 5
    store.purge({3})
    assert not store.entries and not store.bytes
    monkeypatch.setattr("pykmc.adaptive_cache.MAX_BYTES", 1)
    store.store(trial, FIELD)
    assert not store.entries and store.counts["not_stored_full"] == 1


@pytest.mark.parametrize(
    ("threshold", "motion"), [(0.001, 0.0011), (0.0002, 0.0003), (0.02, 0.0011)]
)
def test_budget_never_drops_protected_exterior_vectors(
    threshold: float, motion: float
) -> None:
    """A small sum of squared displacements can still hide an executable vector.

    Gap: The total omitted norm cannot certify an individual protected atom.
    """
    store = cache()
    store.config.reconstruction.saddle_disp_thr = threshold
    trial, _ = request(store)
    field = FIELD.copy()
    field[-1, 1] = motion
    assert motion**2 < 1e-4
    store.store(trial, field)
    assert store.stores[0]["max_omitted_A"] == 0
    assert store.stores[0]["vectors"] == len(field)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_selector_size_boundary(offset: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cheaper selector keeps the same local order and actual memory charge.

    Gap: The examples do not exercise the mask and index crossover.
    """
    cell = 4 * CELL
    store = AdaptiveCache(config(), cell, np.ones(3, bool))
    index_bytes = 6 * np.dtype(np.intp).itemsize
    n = index_bytes + offset
    # Two remote sites leave gaps between the local and global atom IDs.
    pad = np.indices((5, 5, 5)).reshape(3, -1).T[: n - 6] + [8.25, 3.25, 3.25]
    x = np.vstack(
        (POSITIONS[:4], [20, 20, 20], [12.25, 5, 5], pad, [21, 20, 20], [5, 12.5, 5])
    )
    field = np.zeros_like(x)
    field[:4], field[-1] = FIELD[:4], FIELD[-1]
    field[5] = [0.014, -0.012, 0.001]
    monkeypatch.setattr(Manager, "field", field)
    options = dict(
        positions=x, types=["Fe"] * len(x), movable=np.arange(len(x)), cell=cell
    )
    trial, _ = request(store, **options)
    store.store(trial, field)
    e = store.entries[3][0]
    assert e.retained.flags.owndata
    assert not e.retained.flags.writeable
    assert e.retained.nbytes == min(index_bytes, n)
    assert not e.whole
    np.testing.assert_array_equal(np.arange(n)[e.retained], [0, 1, 2, 3, 4, n - 1])
    np.testing.assert_array_equal(e.vectors, field[[0, 1, 2, 3, 5, -1]])
    record = store.stores[0]
    assert record["index_format"] == ("mask" if offset < 0 else "indices")
    assert record["vectors"] == 6 and record["index_bytes"] == e.retained.nbytes
    assert record["sites"] == n
    # Swapping the moving exterior atoms must swap the corresponding vectors.
    y = x.copy()
    y[[-1, 5]] = x[[5, -1]]
    again, _ = request(store, **dict(options, positions=y))
    assert again.start is not None
    np.testing.assert_array_equal(again.start.outside, [5, n + 1])
    np.testing.assert_array_equal(again.start.vectors, field[[-1, 5]])
    if offset < 0:
        for invalid in (e.retained[:-1], ~e.retained, np.roll(e.retained, 2)):
            store.entries[3][0] = replace(e, retained=invalid)
            rejected, _ = request(store, **options)
            assert rejected.start is None
        store.entries[3][0] = e
        assert store.counts["mask_rejected"] == 3
    store.purge({3})
    assert store.bytes == 0
    monkeypatch.setattr("pykmc.adaptive_cache.MAX_BYTES", e.size - 1)
    store.store(trial, field)
    assert not store.entries
    monkeypatch.setattr("pykmc.adaptive_cache.MAX_BYTES", e.size)
    store.store(trial, field)
    assert len(store.entries[3]) == 1 and store.bytes == e.size


def test_two_fields_choose_different_storage_and_validation() -> None:
    """A local hop and a collective field in the same cell need different footprints.

    Gap: A single local hop cannot show per-event adaptation.
    """
    big = np.eye(3) * 48
    store = AdaptiveCache(config(), big, True)
    x = POSITIONS.copy()
    x[-1] = [18.0, 5.0, 5.0]
    trial, _ = request(store, cell=big, positions=x)
    local = FIELD.copy()
    local[-1] = 0.00025
    collective = FIELD.copy()
    collective[-1] = [0.4, 0.0, 0.0]
    store.store(trial, local)
    store.store(trial, collective)
    small, large = store.stores
    assert small["match_A"] < large["match_A"]
    assert small["validation_A"] < large["validation_A"]
    assert small["sites"] == small["vectors"] == 4
    assert large["sites"] == large["vectors"] == 5
    assert 0 < small["omitted_A2"] <= 1e-4
    assert not large["whole_cell"] and not large["omitted_A2"]
    # Extra target atom in the guard band, even when nothing was stored for it.
    store.entries[3].pop()
    x[-1] = [9.5, 5.0, 5.0]
    again, _ = request(store, cell=big, positions=x)
    assert again.start is None


def test_config_round_trip_and_unsupported_combinations(tmp_path: Path) -> None:
    """Old defaults stay off. Avoid silently combining incompatible cache semantics.

    Gap: A valid example cannot expose a silently ignored strategy.
    """
    src = (
        (Path(__file__).parent / "data" / "input.in")
        .read_text()
        .replace("basin = True", "basin = False")
    )
    path = tmp_path / "input.in"
    path.write_text(src)
    ordinary = Config.from_ini_file(str(path))
    assert not ordinary.eventcache.enabled and ordinary.eventcache.strategy == "direct"
    src = src.replace(
        "nsearch = 10", "nsearch = 10\nrefine_style = py_artn\npy_artn_forces = full"
    )
    src += "\n[EventCache]\nenabled = True\nstrategy = adaptive_check\n"
    path.write_text(src)
    good = Config.from_ini_file(str(path))
    # Inherited simulation parameters are not explicit cache keys.
    inherited = "[DEFAULT]\nrun_seed = 271\n" + src
    path.write_text(inherited)
    assert Config.from_ini_file(str(path)).eventcache.strategy == "adaptive_check"
    path.write_text(inherited + "run_seed = 271\n")
    with pytest.raises(ValueError, match="run_seed"):
        Config.from_ini_file(str(path))
    path.write_text(
        "[DEFAULT]\nrun_seed = 271\n"
        + src.split("[EventCache]")[0]
        + "[EventCache]\nenabled = False\n"
    )
    assert not Config.from_ini_file(str(path)).eventcache.enabled
    for typo in ("Strategy", "stratgey"):
        path.write_text(src.replace("strategy =", typo + " ="))
        with pytest.raises(ValueError, match=typo):
            Config.from_ini_file(str(path))
    for invalid in ("", "Adaptive_check", "obsolete"):
        path.write_text(src.replace("adaptive_check", invalid))
        with pytest.raises(ValueError):
            Config.from_ini_file(str(path))
    path.write_text(src + "\n[eventcache]\nenabled = True\n")
    with pytest.raises(ValueError, match="EventCache"):
        Config.from_ini_file(str(path))
    path.write_text(src.replace("strategy = adaptive_check", ""))
    assert Config.from_ini_file(str(path)).eventcache.strategy == "direct"
    misplaced = src.replace("strategy = adaptive_check", "").replace(
        "[EventSearch]", "[EventSearch]\nstrategy = adaptive_check"
    )
    path.write_text(misplaced)
    with pytest.raises(ValueError, match="EventCache"):
        Config.from_ini_file(str(path))
    assert (
        Config.model_validate(good.model_dump()).eventcache.strategy == "adaptive_check"
    )
    for wrong in (
        "reverse = True",
        "search = True",
        "radius = 15",
        "position_tol = 0.05",
        "lookup_centre = mapped",
        "centre = midpoint",
    ):
        path.write_text(src + wrong + "\n")
        with pytest.raises(ValueError, match="Adaptive cache"):
            Config.from_ini_file(str(path))
    for wrong in (
        src.replace("rcut = 6.5", ""),
        src.replace("rcut = 6.5", "rcut = nan"),
        src.replace("rnei = 2.8", "rnei = 0"),
        src.replace("basin = False", "basin = True"),
        src.replace("basin = False", "recycle = True")
        + "\n[EventRecycling]\nstyle = displacement\n",
        src.replace("basin = False", "bias = True")
        + "\n[Bias]\nstyle = direction\ndirection = 1 0 0\n",
        src.replace("style = constant", "style = htst").replace("k0 = 1e12", "k0 = 10"),
        src.replace("refine_style = py_artn", "refine_style = partn"),
        src + "\n[frozen_atoms]\nregion_type = sphere\ncenter = 1 1 1\nradius = 10\n",
    ):
        path.write_text(wrong)
        with pytest.raises(ValueError, match="Adaptive cache"):
            Config.from_ini_file(str(path))
    with pytest.raises(ValueError, match="periodic"):
        AdaptiveCache(good, CELL, [True, True, False])
    good.control.basin = True
    with pytest.raises(ValueError, match="basins"):
        AdaptiveCache(good, CELL, np.ones(3, bool))
    keys = "\n[Experimental]\nlocal_basins = true\nadaptive_basins = true\n"
    for strategy in ("adaptive_check", "adaptive_refine"):
        enabled = src.replace("basin = False", "basin = True").replace(
            "adaptive_check", strategy
        )
        for clock in (None, "queue", "rate"):
            options = ""
            if clock:
                options = (
                    "\none_event_placeholder = True\n"
                    f"one_event_clock_placeholder = {clock}\n"
                    "whole_defect_volume_placeholder = True\nd_exit = 6.057"
                )
            path.write_text(
                enabled.replace("energy_thr = 0.5", "energy_thr = 0.5" + options) + keys
            )
            cfg = Config.model_validate(Config.from_ini_file(str(path)).model_dump())
            store = AdaptiveCache(cfg, CELL, np.ones(3, bool))
            assert store.config.control.basin and store.options.strategy == strategy
            assert cfg.basin.one_event_clock_placeholder == clock


@pytest.mark.parametrize("strategy", ["adaptive_check", "adaptive_refine"])
def test_independent_of_direct_cache(
    strategy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabled and adaptive starts must never consult or teach a direct cache.

    Gap: A fresh and a reused barrier can look identical on the same site.
    """

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unexpected direct cache access")

    for method in ("lookup", "store"):
        monkeypatch.setattr(f"pykmc.event_cache.EventCache.{method}", forbidden)
    store = cache(strategy=strategy)
    base, cold = Manager(), Manager()
    off = run_step(None, base, np.random.default_rng(9)).results[0].ok_value()
    first = run_step(store, cold, np.random.default_rng(9)).results[0].ok_value()
    assert (
        off.dE_forward == first.dE_forward
        and off.cache_source is first.cache_source is None
    )
    np.testing.assert_array_equal(off.saddle_positions, first.saddle_positions)
    np.testing.assert_array_equal(
        off.outer_saddle_displacements, first.outer_saddle_displacements
    )
    assert cold.jobs[0]["seeds"] == base.jobs[0]["seeds"]
    store.take_step_info()
    for _ in range(2):
        hit = run_step(store, Manager(), np.random.default_rng(9)).results[0].ok_value()
        info = store.take_step_info()
        assert info["strategy"] == strategy and info["hits"] == 1
        assert info["endpoint_array_limit"] == 64 * 1024**2
    assert (hit.cache_source == "adaptive") == (strategy == "adaptive_refine")


@pytest.mark.parametrize(
    ("basin", "warm_barrier", "moved_atom", "changed"),
    [
        (True, 0.45, None, False),
        (True, 0.55, None, True),
        (True, 0.45, 2, True),
        (True, 0.45, 0, False),
        (False, 0.55, 2, False),
    ],
    ids=["same", "crosses_threshold", "new_shell_atom", "core_atom", "no_basins"],
)
def test_basin_membership_of_a_paired_start(
    basin: bool, warm_barrier: float, moved_atom: int | None, changed: bool
) -> None:
    """With basins on, a warm start disagrees if it changes the trigger or the shell.

    Gap: no ratchet entry runs the adaptive cache with [Experimental] adaptive_basins.
    """
    positions = np.zeros((4, 3))
    cold = positions.copy()
    cold[0] = [0.5, 0.0, 0.0]
    warm = cold.copy()
    if moved_atom is not None:
        warm[moved_atom] += [0.3, 0.0, 0.0]
    config = SimpleNamespace(
        control=SimpleNamespace(basin=basin),
        basin=SimpleNamespace(energy_thr=0.5),
        reconstruction=SimpleNamespace(saddle_disp_thr=0.2),
    )
    trial = SimpleNamespace(
        cache=SimpleNamespace(config=config, delta=lambda d: d),
        positions=positions,
        core=np.array([0]),
        counts=Counter(),
    )
    ordinary = SimpleNamespace(barrier=0.45, saddle_positions=cold)
    candidate = SimpleNamespace(barrier=warm_barrier, saddle_positions=warm)
    assert (
        AdaptiveTrial._basin_membership_changed(trial, ordinary, candidate) is changed
    )
    # Each disagreement names its reason in the basin run's step report.
    reason = "different_trigger" if warm_barrier > 0.5 else "different_exterior"
    assert trial.counts == (Counter({reason: 1}) if changed else Counter())
