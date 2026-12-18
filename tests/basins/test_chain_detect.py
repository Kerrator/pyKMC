"""Tests of pykmc.basins.chain_detect: a detect-only hit changes nothing it is given."""

import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_chain_key import ROW, build, shift_key_atom

from pykmc.basins.chain_detect import ChainDetector
from pykmc.basins.chain_solver import Exit, Saddle, State, SuperbasinEntry, solve_chain

_SPEC = importlib.util.spec_from_file_location(
    "basin_cache_check",
    Path(__file__).resolve().parents[2] / "scripts" / "basin_cache_check.py",
)
H = importlib.util.module_from_spec(_SPEC)
sys.modules["basin_cache_check"] = H
_SPEC.loader.exec_module(H)


def test_hit_on_incomplete_entry_changes_nothing_and_carries_the_would_be_draw():
    """A hit on an incomplete entry leaves positions, types, the refinement seed
    stream and the global RNGs (NumPy and Python) as they were, does not advance the clock, and carries
    the exit and tau the chain's sampler gives.

    Gap: no lint or ratchet runs the detect-only hook (the style is off in every
    example).
    """
    store, entry, pos, types, anchor, final, anchor_pos = build()
    detector = ChainDetector(store)
    seeds = np.random.default_rng(12345)
    pos_in, types_in = pos.copy(), types.copy()
    seed_state = seeds.bit_generator.state
    global_before = np.random.get_state()  # the caller's state, not reseeded
    python_before = random.getstate()
    result = detector.observe(3, ROW, anchor, pos, types, 600.0, seeds)
    # synthetic reference rows and no cluster assessment: a candidate, not a hit
    assert result.outcome == "candidate" and result.hit.entry is entry
    assert result.match == "synthetic" and result.eligibility == "geometric_candidate"
    assert result.footprint == "full"
    np.testing.assert_array_equal(pos, pos_in)
    np.testing.assert_array_equal(types, types_in)
    assert seeds.bit_generator.state == seed_state
    global_after = np.random.get_state()
    assert global_after[0] == global_before[0]
    np.testing.assert_array_equal(global_after[1], global_before[1])
    assert global_after[2:] == global_before[2:]
    assert random.getstate() == python_before
    assert entry.status == "incomplete"
    assert result.grade_may_advance_clock is False
    assert result.verified_hit_on_complete_grade is False
    K, X = entry.rates(600.0)
    np.testing.assert_allclose(result.tau, solve_chain(K, X).tau[0], rtol=1e-12)
    assert result.exit_index == 0 and result.t_exit > 0
    # the same (entry, step) gives the same would-be draw
    again = detector.observe(3, ROW, anchor, pos, types, 600.0, seeds)
    np.testing.assert_allclose(again.t_exit, result.t_exit, rtol=1e-12)


def test_reference_rows_decide_verified_synthetic_and_purge():
    """A match is verified only when the run's table holds every dependency row
    (trigger, saddle and declared rows) exactly once and gives the recorded identity
    over them; a missing row or a changed row refuses; with no identity it is
    synthetic; only a verified, single-cluster match whose entry records full
    footprint coverage is a hit (no recorded coverage is unknown, a candidate);
    only such a hit on a complete grade passes every detection check;
    purging any dependency, declared or not, removes the chain.

    Gap: no lint or ratchet runs the chain store against a reference table.
    """
    import pandas as pd

    from pykmc.basins.chain_key import entry_dependencies, reference_identity

    store, entry, pos, types, anchor, final, anchor_pos = build()
    detector = ChainDetector(store)
    table = pd.DataFrame(
        {"idx_ref": [3, 4, 5, ROW, 123], "dE_forward": [0.5, 0.6, 0.7, 0.4, 0.9]}
    )
    assert detector.observe(1, ROW, anchor, pos, types, 600.0).match == "synthetic"
    entry.saddles[0].reference_row = 123  # a saddle row, not declared
    entry.reference = {"rows": [3, 4]}
    assert entry_dependencies(entry) == [3, 4, ROW, 123]
    entry.reference["identity"] = reference_identity(table, entry_dependencies(entry))
    verified = detector.observe(2, ROW, anchor, pos, types, 600.0, None, table)
    assert verified.match == "verified" and verified.outcome == "candidate"
    single = detector.observe(
        3, ROW, anchor, pos, types, 600.0, None, table, "single_cluster"
    )
    assert single.outcome == "hit" and single.eligibility == "single_cluster"
    assert single.verified_hit_on_complete_grade is False  # grade incomplete
    entry.status = "provisional"
    single = detector.observe(
        3, ROW, anchor, pos, types, 600.0, None, table, "single_cluster"
    )
    assert single.grade_may_advance_clock == "unruled"
    assert single.verified_hit_on_complete_grade is False
    entry.status = "complete"
    single = detector.observe(
        3, ROW, anchor, pos, types, 600.0, None, table, "single_cluster"
    )
    assert single.grade_may_advance_clock is True
    assert single.verified_hit_on_complete_grade is True
    # a complete grade does not make an unassessed candidate advance the clock
    candidate = detector.observe(3, ROW, anchor, pos, types, 600.0, None, table)
    assert (
        candidate.outcome == "candidate" and candidate.grade_may_advance_clock is True
    )
    assert candidate.verified_hit_on_complete_grade is False
    counts = detector.take_step_info()
    assert counts["observer"]["outcome_verified_hit"] == 3
    assert counts["store"]["geometric_matches"] >= 5
    # no recorded coverage: unknown, a candidate at most
    entry.footprint.pop("coverage")
    unknown = detector.observe(
        3, ROW, anchor, pos, types, 600.0, None, table, "single_cluster"
    )
    assert unknown.outcome == "candidate" and unknown.footprint == "unknown"
    entry.footprint["coverage"] = "full"
    for name, other in (
        ("reference_missing", table[table["idx_ref"] != ROW]),
        ("reference_missing", table[table["idx_ref"] != 123]),
        ("reference_changed", table.assign(dE_forward=[0.5, 0.61, 0.7, 0.4, 0.9])),
    ):
        result = detector.observe(4, ROW, anchor, pos, types, 600.0, None, other)
        assert result.outcome == f"refused {name}" and result.hit is None
    assert detector.purge([123]) == 1
    assert detector.observe(5, ROW, anchor, pos, types, 600.0).outcome == (
        "miss no_entry_for_row"
    )


class _Raises:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("sampler broke")


FAILURES = [
    "narrow_cell",
    "missing_entry",
    "sampler_raises",
    "purge_when_disabled",
    "second_entry_of_a_row_raises",
]


@pytest.mark.parametrize("failure", FAILURES)
def test_a_detector_error_never_changes_the_run(failure, tmp_path, monkeypatch):
    """Setup, observation or purge that fails is contained as a structured error,
    disables the entry (or, failing that, the detector), never raises into the run
    and leaves its inputs as they were; the other entries still observe.

    Gap: no lint or ratchet runs the detect-only hook.
    """
    store, entry, pos, types, anchor, final, anchor_pos = build()
    pos_in = pos.copy()
    site = pos
    expect = None
    if failure in ("narrow_cell", "purge_when_disabled"):
        config = SimpleNamespace(chain_detect_entries=None)
        detector = ChainDetector.from_config(config, np.eye(3) * 19.93, [True] * 3)
        assert detector.disabled
        assert detector.errors[0]["stage"] == "setup"
        assert detector.errors[0]["error"] == "ValueError"
        if failure == "purge_when_disabled":
            assert detector.purge([ROW, 3]) == 0
    elif failure == "missing_entry":
        config = SimpleNamespace(chain_detect_entries=[str(tmp_path / "absent.json")])
        detector = ChainDetector.from_config(config, store.cell, store.pbc)
        assert not detector.disabled and len(detector.store) == 0
        assert detector.errors[0]["error"] == "FileNotFoundError"
    elif failure == "sampler_raises":
        detector = ChainDetector(store)
        monkeypatch.setattr(entry, "sampler", lambda T: _Raises())
        expect = "RuntimeError"
    else:
        # two keys under one row; the second entry's sampler raises
        second_pos = shift_key_atom(pos, types, anchor, anchor_pos)[0]
        second = SuperbasinEntry(
            entry_id="second",
            entry_state=0,
            states=[State(0.0, True), State(-0.02, False)],
            saddles=[Saddle(0, 1, 0.7, 1e13, 1e13)],
            exits=[Exit(state=1, reason="test")],
            footprint=dict(entry.footprint),
            geometry={
                k: v
                for k, v in entry.geometry.items()
                if k.startswith(("foot", "valid", "field"))
            },
        )
        assert store.store(second, ROW, second_pos, types, anchor)
        detector = ChainDetector(store)
        monkeypatch.setattr(second, "sampler", lambda T: _Raises())
        site = second_pos
        expect = "RuntimeError"
    site_in = site.copy()
    result = detector.observe(1, ROW, anchor, site, types, 600.0)
    assert result.hit is None and result.t_exit is None
    np.testing.assert_array_equal(pos, pos_in)
    np.testing.assert_array_equal(site, site_in)
    if expect is not None:
        assert result.error == expect
        assert detector.errors[-1]["stage"] == "observe"
        assert not detector.disabled  # the entry went, not the detector
    if failure == "second_entry_of_a_row_raises":
        assert len(store) == 1
        after = detector.observe(2, ROW, anchor, pos, types, 600.0)
        assert after.hit is not None and after.hit.entry is entry


class _BrokenSink:
    def info(self, name, line):
        raise OSError("log sink down")


@pytest.mark.parametrize("stage", ["setup", "observe", "purge"])
def test_a_failing_log_sink_never_escapes(stage, monkeypatch):
    """A log sink that raises never escapes setup, observation or purge: the primary
    error is recorded first, the sink failure is recorded too, and the step goes on.

    Gap: no lint or ratchet runs the detect-only hook with a failing logger.
    """
    store, entry, pos, types, anchor, final, anchor_pos = build()
    if stage == "setup":
        config = SimpleNamespace(chain_detect_entries=None)
        detector = ChainDetector.from_config(
            config, np.eye(3) * 19.93, [True] * 3, _BrokenSink()
        )
        assert detector.disabled and detector.errors[0]["stage"] == "setup"
    elif stage == "observe":
        detector = ChainDetector(store, _BrokenSink())
        result = detector.observe(1, ROW, anchor, pos, types, 600.0)
        assert result.hit is not None and result.outcome == "candidate"
    else:
        detector = ChainDetector(store, _BrokenSink())

        def broken(rows):
            raise RuntimeError("purge broke")

        monkeypatch.setattr(store, "purge", broken)
        assert detector.purge([ROW]) == 0
        assert detector.disabled and detector.errors[0]["stage"] == "purge"
        assert detector.errors[-1]["stage"] == "log"
    assert detector.errors[-1]["error"] == "OSError"


def _loaded(tmp_path, entry_path=None):
    return H.prepare(tmp_path, entry_path=entry_path, entries=True)


def test_the_listed_rung1_entry_is_stored_once(tmp_path):
    """The listed rung-1 entry is stored once, keeps its build site, and has the toy rates.
    Gap: lint and the ratchet never load a chain entry.
    """
    prepared = _loaded(tmp_path)
    loaded = prepared.detector.store.buckets[prepared.toy.row][0][1]
    assert len(prepared.detector.store) == 1
    assert prepared.detector.errors == []
    assert H.rate_gap(loaded, prepared.toy.temperature) < 1e-6
    assert np.allclose(
        loaded.provenance["build_anchor_A"],
        prepared.toy.positions[prepared.toy.anchor],
        atol=1e-9,
    )
    assert np.allclose(loaded.provenance["build_cell_A"], prepared.toy.cell, atol=1e-9)


def _assert_applied_map(prepared, hit):
    report = H.map_report(prepared.detector, prepared.toy, hit, prepared.copy)
    assert report["turn_index"] == report["applied_index"]
    assert report["translation_residual_A"] < prepared.detector.store.position_tol
    assert report["pairing_equal"]
    assert report["field_error_A"] < 0.03
    assert report["footprint_atoms_wrapped"] >= 1
    return report


def test_turned_face_crossing_copy_is_a_candidate_under_the_applied_map(tmp_path):
    """A turned, face-crossing copy with no cluster assessment is a candidate under the applied map.
    Gap: lint and the ratchet never look a preloaded chain up.
    """
    prepared = _loaded(tmp_path)
    result = H.observe(
        prepared.detector, prepared.toy, prepared.copy.positions, prepared.copy.anchor
    )
    assert result.outcome == "candidate"
    assert result.footprint == "full"
    assert result.match == "verified"
    assert result.eligibility == "geometric_candidate"
    assert result.hit is not None
    _assert_applied_map(prepared, result.hit)


def test_single_cluster_with_the_reference_table_is_a_hit_under_the_same_map(tmp_path):
    """The same copy is a hit, with the same map, when the reference matches and one cluster is assessed.
    Gap: lint and the ratchet never assess a cluster on a preloaded chain.
    """
    prepared = _loaded(tmp_path)
    result = H.observe(
        prepared.detector,
        prepared.toy,
        prepared.copy.positions,
        prepared.copy.anchor,
        cluster="single_cluster",
    )
    assert result.outcome == "hit"
    assert result.eligibility == "single_cluster"
    assert result.verified_hit_on_complete_grade is False
    _assert_applied_map(prepared, result.hit)


def test_a_different_defect_inside_the_key_misses(tmp_path):
    """A copy whose difference lies inside the key sphere misses as key_unpaired.
    Gap: lint and the ratchet never look a changed site up through the loader.
    """
    prepared = _loaded(tmp_path)
    positions, anchor = H.different_defect(prepared.toy, prepared.copy)
    result = H.observe(prepared.detector, prepared.toy, positions, anchor)
    assert result.hit is None
    assert result.outcome == "miss key_unpaired"


def test_a_deck_with_no_entries_stores_nothing(tmp_path):
    """A deck with no chain_detect_entries stores no chain.
    Gap: lint and the ratchet run with chain detection off.
    """
    prepared = H.prepare(tmp_path, entries=False)
    assert prepared.detector.store is not None
    assert len(prepared.detector.store) == 0
    assert prepared.detector.errors == []
    result = H.observe(prepared.detector, prepared.toy, np.zeros((1, 3)), 0)
    assert result.hit is None
    assert result.outcome == "miss no_entry_for_row"


def test_the_committed_rung1_fixture_matches_the_builder(tmp_path):
    """The committed rung-1 fixture's build site and rates match the builder.
    Gap: lint and the ratchet never read the fixture.
    """
    prepared = _loaded(tmp_path, entry_path=H.FIXTURE.with_suffix(".json"))
    loaded = prepared.detector.store.buckets[prepared.toy.row][0][1]
    assert H.rate_gap(loaded, prepared.toy.temperature) < 1e-6
    assert np.allclose(
        loaded.provenance["build_anchor_A"],
        prepared.toy.positions[prepared.toy.anchor],
        atol=1e-9,
    )
    result = H.observe(
        prepared.detector, prepared.toy, prepared.copy.positions, prepared.copy.anchor
    )
    assert result.outcome == "candidate"
    _assert_applied_map(prepared, result.hit)
