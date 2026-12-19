"""The examples ratchet's tolerance gate (``scripts/examples_ratchet.py``).

No run of an example: the floors, the tolerance arithmetic and its exact rounding, the seeded check's
verdict, the seeded recorder, coverage and the audit on/off event comparison,
with ``run_example`` replaced by fixed results where a run would be needed.
"""

import argparse
import configparser
import importlib.util
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "examples_ratchet.py"
_SPEC = importlib.util.spec_from_file_location("_examples_ratchet", _SCRIPT)
ratchet = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ratchet)

ROW = (
    "1 1.045136e-05 1.045136e-05 -27064.6109716 0.5702536 4 "
    "2.631223e-09 4.610298e-08 1.07 2.14 12"
)
PLATFORM = "Darwin arm64, Python 3.13.7, LAMMPS (22 Jul 2025), mpirun 5.0.7, 6 ranks"
# The core counters of a run of ROW.
CORE = {
    "energy_1": -27064.6109716,
    "k_ratio_1": 17.521502,
    "nmoved_1": 12,
    "drmax_1": 1.07,
    "force_calls_per_search": 717.23,
    "refinement_attempts": 446,
}
# The core counters --dry-check reads from the stored record of _run():
# force_calls / searches = 100 / 10 and its 5 refinements.
RECORD_CORE = {**CORE, "force_calls_per_search": 10.0, "refinement_attempts": 5}


def _run(seed=1, platform=PLATFORM, barrier=0.5703, rows=(ROW,), **counters):
    """Return what ``run_example`` returns for a clean run with these counters."""
    return {
        "problems": [],
        "steps_done": 3,
        "steps": 3,
        "first_barrier": barrier,
        "searches": 10,
        "search_successes": 10,
        "refinements": 5,
        "refinement_successes": 5,
        "counters": counters,
        "force_calls": 100,
        "rows": list(rows),
        "cache": {},
        "wall_seconds": 1.0,
        "seed": seed,
        "platform": platform,
        "ranks": 6,
        "selections": [],
    }


def _seeded_entry(exact=True, record=None, **counters):
    """Return a one-seed baseline entry holding ``counters`` (value, tolerance)."""
    return {
        "steps": 3,
        "runs": 1,
        "first_barrier": 0.5703,
        "searches": 10,
        "search_successes": 10,
        "refinements": 5,
        "refinement_successes": 5,
        "counters": {
            name: {"value": value, "tolerance": tolerance, "runs": 1}
            for name, (value, tolerance) in counters.items()
        },
        "platform": PLATFORM,
        "seeds": {
            "1": {
                "exact": exact,
                "first_barrier": 0.5703,
                "kept": True,
                "record": record or {},
            }
        },
    }


def _args(runs=2):
    return argparse.Namespace(
        mpirun="mpirun",
        timeout=1,
        runs=runs,
        missing=[],
        seeded_runs={},
        pin=None,
    )


@pytest.mark.parametrize(
    ("name", "values", "tolerance"),
    [
        ("energy_1", [-17800.4961897], 1e-5),
        ("energy_1", [0.0, 3e-5, 0.0], 3e-5),
        ("k_ratio_1", [7.991453], 1e-3),
        ("nmoved_1", [41], 2),
        ("nmoved_1", [40, 43, 43], 3),
        ("drmax_1", [1.08], 0.02),
        ("force_calls_per_search", [717.23], 3.0),
        ("cache_worst_audit_error", [9.31e-5], 2e-4),
        ("refinement_attempts", [446], 22.3),
        ("refinement_attempts", [440, 446, 452], 22.3),
        ("refinement_attempts", [-446], 22.3),
        ("refinements_run", [-446], 22.3),
        ("cache_misses", [-446], 22.3),
        ("refinements_run", [10], 1),
        ("cache_misses", [0], 1),
        ("cache_hits", [10, 20, 30], 30),
    ],
    ids=[
        "energy_floor",
        "energy_spread_over_floor",
        "k_ratio_floor",
        "nmoved_floor",
        "nmoved_spread_over_floor",
        "drmax_floor",
        "force_calls_floor",
        "audit_error_floor",
        "count_floor_5_percent",
        "count_floor_beats_3_sigma",
        "count_floor_of_a_negative_median",
        "refinements_run_floor_of_a_negative_median",
        "cache_misses_floor_of_a_negative_median",
        "count_floor_least_1",
        "count_floor_at_zero",
        "count_3_sigma_over_floor",
    ],
)
def test_a_tolerance_is_the_larger_of_spread_and_floor(
    name: str, values: list[float], tolerance: float
) -> None:
    """Each counter's tolerance is max(historical spread, floor set B).

    A count's 5% floor is converted to counts at the median before the max:
    440/446/452 has 3 sigma = 18 counts, under 5% of 446 = 22.3 counts (a
    percentage compared unconverted, 5 < 18, would give 18). A negative median
    gives the floor of its absolute value. With one observation there is no
    spread, so ``floor_of`` at that value is the tolerance itself.

    Gap: lint runs no code, and the ratchet uses a tolerance only after a run.
    """
    results = [{"counters": {name: v}} for v in values]

    assert ratchet.measure_tolerances(results)[name]["tolerance"] == tolerance
    if len(values) == 1:  # no spread: the tolerance is the floor at the value
        assert ratchet.floor_of(name, values[0]) == tolerance


# N=2 pools (DEFAULT_RUNS) for every counter: (name, pool, median, tolerance).
# Spread rule: largest deviation from the median; sigma rule: 3 sample standard
# deviations (3 * 14.142136 = 42.426407 for 10/30 and 700/720); a count's floor
# is 5% of the median (22.3 at 446) when it is larger. Values are dyadic or
# land on the 6-decimal grid, so rounding up or to nearest gives the same.
N2_POOLS = [
    ("energy_1", [0.0, 6e-5], 3e-5, 3e-5),
    ("k_ratio_1", [8.0, 8.0625], 8.03125, 0.03125),
    ("nmoved_1", [40, 46], 43, 3),
    ("drmax_1", [1.0, 1.0625], 1.03125, 0.03125),
    ("force_calls_per_search", [700.0, 720.0], 710, 42.426407),
    ("refinement_attempts", [444, 448], 446, 22.3),
    ("refinements_run", [10, 30], 20, 42.426407),
    ("refinements_run", [444, 448], 446, 22.3),
    ("cache_hits", [10, 30], 20, 42.426407),
    ("cache_hits", [444, 448], 446, 22.3),
    ("cache_misses", [10, 30], 20, 42.426407),
    ("cache_misses", [444, 448], 446, 22.3),
    ("cache_worst_audit_error", [0.0, 1e-3], 5e-4, 5e-4),
    ("recycled_rows", [10, 30], 20, 42.426407),
]


@pytest.mark.parametrize(
    ("name", "pool", "median", "tolerance"),
    N2_POOLS,
    ids=[f"{row[0]}_{row[1][1]}" for row in N2_POOLS],
)
def test_an_n2_pool_gives_each_counter_its_median_tolerance_and_band(
    name: str, pool: list[float], median: float, tolerance: float
) -> None:
    """Two runs give each counter its median, its tolerance by its own rule, its band.

    The band is median +/- tolerance: both edges pass, 1e-6 beyond fails.

    Gap: lint runs no code, and no baseline entry is an N=2 pool yet.
    """
    entry = ratchet.measure_tolerances([{"counters": {name: v}} for v in pool])

    assert entry[name] == {"value": median, "tolerance": tolerance, "runs": 2}
    for edge in (median - tolerance, median + tolerance):
        assert ratchet.compare_counters({name: edge}, entry) == []
    for outside in (median - tolerance - 1e-6, median + tolerance + 1e-6):
        assert ratchet.compare_counters({name: outside}, entry) != []


def test_a_counter_exactly_at_its_band_edge_plus_slack_passes() -> None:
    """A deviation of exactly tolerance + 1e-9 passes; the next float above fails.

    Gap: lint runs no code.
    """
    entry = {"energy_1": {"value": 0.0, "tolerance": 1e-5, "runs": 1}}
    edge = 1e-5 + 1e-9

    assert ratchet.compare_counters({"energy_1": edge}, entry) == []
    above = math.nextafter(edge, math.inf)
    assert ratchet.compare_counters({"energy_1": above}, entry) != []


@pytest.mark.parametrize("entry_from", ["stored", "measured"])
@pytest.mark.parametrize(
    ("name", "centre", "observed", "passes"),
    [
        ("refinement_attempts", 446, 430, True),
        ("refinement_attempts", 446, 395, False),
        ("refinement_attempts", 446, 423.7, True),
        ("refinement_attempts", 446, 468.31, False),
        ("refinement_attempts", -446, -430, True),
        ("refinements_run", -446, -430, True),
        ("cache_misses", -446, -430, True),
        ("cache_misses", -446, -395, False),
        ("force_calls_per_search", 717.23, 719.86, True),
        ("energy_1", -17800.4961897, -17800.4961317, False),
        ("nmoved_1", 41, 39, True),
        ("force_calls_per_search", 448.74, 448.8, True),
    ],
    ids=[
        "fe6746_inside_floor",
        "fe6746_outside_floor",
        "fe6746_float_at_lower_edge",
        "fe6746_float_above_upper_edge",
        "negative_attempts_inside_floor",
        "negative_refinements_run_inside_floor",
        "negative_cache_misses_inside_floor",
        "negative_cache_misses_outside_floor",
        "fe6746_force_calls_gap",
        "ni_sia_energy_gap",
        "ni_sia_nmoved_gap",
        "ni_sia_force_calls",
    ],
)
def test_a_stored_entry_is_held_to_its_floor_without_re_recording(
    name: str, centre: float, observed: float, passes: bool, entry_from: str
) -> None:
    """A stored tolerance under the floor is widened to it when a run is checked.

    An entry stored like Fe 6746 at 446 +/- 0 (one seed, old floor 0) is checked
    against the floor 5% of 446 = 22.3: the band is 423.7 to 468.3, both read as
    floats against the integer centre. A negative centre gets the floor of its
    absolute value, 22.3, not the least count 1. The Linux/Darwin gaps of one
    observation each: force calls up 2.63 and 0.06 pass (floor 3, not a
    ceiling), the Ni SIA energy off 5.8e-5 eV fails (floor 1e-5 eV, absolute,
    not relative), Nmoved 39 against 41 passes at the two-atom edge.

    Each row is judged twice: against the legacy entry stored at +/- 0, and
    against the entry measure_tolerances records from that one run, whose
    centre, run count and floor-wide tolerance reach compare_counters as made.

    Gap: lint runs no code; the stored entries predate the floors.
    """
    if entry_from == "stored":
        entry = {name: {"value": centre, "tolerance": 0.0, "runs": 1}}
    else:
        entry = ratchet.measure_tolerances([{"counters": {name: centre}}])

    assert (ratchet.compare_counters({name: observed}, entry) == []) is passes


@pytest.mark.parametrize("platform", [PLATFORM, "Linux x86_64, 6 ranks"])
@pytest.mark.parametrize("exact", [True, False, None])
@pytest.mark.parametrize(("energy", "fails"), [(-27064.61097, False), (-27064.6, True)])
def test_a_seeded_check_is_the_tolerance_gate_on_any_platform(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    exact: bool | None,
    energy: float,
    fails: bool,
) -> None:
    """The verdict is the tolerance comparison whatever the fingerprint or exactness.

    The stored record is the run's own, so the old exact-repeat shortcut would
    pass the out-of-band run on the recording platform; another platform or
    an inexact seed would have skipped to a note.

    Gap: no test or CI job runs a seeded check; lint runs no code.
    """
    result = _run(platform=platform, energy_1=energy)
    entry = _seeded_entry(
        exact=exact, record=ratchet.record(result), energy_1=(-27064.6109716, 1e-6)
    )
    if exact is None:
        del entry["seeds"]["1"]["exact"]
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: result)

    failed, differs = ratchet.check_seeded(
        "seeded", entry, Path("/nonexistent"), _args()
    )

    assert failed is fails
    assert differs is fails


def _two_seed_entry(exact: dict[str, bool], platform: str) -> dict:
    """Return an entry with kept seeds 1 then 2, energy -27064.6109716 +/- 1e-5."""
    entry = _seeded_entry(energy_1=(-27064.6109716, 1e-5))
    entry["platform"] = platform
    entry["seeds"] = {
        seed: {"exact": exact[seed], "first_barrier": 0.5703, "kept": True}
        for seed in ("1", "2")
    }
    return entry


@pytest.mark.parametrize(
    ("exact", "platform"),
    [
        ({"1": False, "2": True}, PLATFORM),
        ({"1": True, "2": False}, PLATFORM),
        ({"1": False, "2": True}, "Linux x86_64, 6 ranks"),
        ({"1": True, "2": False}, "Linux x86_64, 6 ranks"),
    ],
    ids=[
        "seed2_exact",
        "seed1_exact",
        "seed2_exact_other_platform",
        "seed1_exact_other_platform",
    ],
)
def test_neither_exact_nor_the_fingerprint_chooses_the_seed_or_the_verdict(
    monkeypatch: pytest.MonkeyPatch, exact: dict[str, bool], platform: str
) -> None:
    """The first kept seed is run and judged, whatever the exact flags or platform.

    Seed 1 runs out of band (-27064.6) and seed 2 in band: preferring an exact
    seed would pass with seed 2 exact and fail with seed 1 exact.

    Gap: the check ran the first exact seed, so flags set at recording chose
    the verdict; lint runs no code.
    """
    energy = {1: -27064.6, 2: -27064.6109716}

    def fake_run(name, steps, folder, args, seed=None):
        return _run(seed=seed, energy_1=energy[seed])

    monkeypatch.setattr(ratchet, "run_example", fake_run)
    args = _args()

    failed, _ = ratchet.check_seeded(
        "v", _two_seed_entry(exact, platform), Path("/n"), args
    )

    assert failed is True
    assert list(args.seeded_runs) == [("v", 1, 3)]


@pytest.mark.parametrize(
    ("seeds", "runs", "schedule"),
    [
        ([1], 1, [1]),
        ([1], 2, [1, 2]),
        ([2, 3, 1], 2, [2, 3, 1]),
        ([3], 3, [3, 1, 2]),
        ([], 2, [1, 2]),
        ([2, 2], 2, [2, 1]),
    ],
    ids=[
        "single",
        "extended",
        "declared_enough",
        "skips_declared",
        "none_declared",
        "repeated_seed",
    ],
)
def test_seeded_update_runs_at_least_n_distinct_seeds(
    monkeypatch: pytest.MonkeyPatch, seeds: list[int], runs: int, schedule: list[int]
) -> None:
    """--update records at least N distinct seeds, one observation each.

    With N=2 the entry holds every counter's median and tolerance of the pool.

    Gap: the seeded recorder ran only the declared seeds, whatever --runs was;
    lint runs no code.
    """

    # Seeds 1 and 2 give each counter its N=2 pool; seed 3 the pool's first value.
    first_rows = {row[0]: row for row in reversed(N2_POOLS)}
    remaining = set(schedule)

    def fake_run(name, steps, folder, args, seed=None):
        remaining.remove(seed)
        index = seed - 1 if seed in (1, 2) else 0
        return _run(seed=seed, **{n: row[1][index] for n, row in first_rows.items()})

    monkeypatch.setattr(ratchet, "run_example", fake_run)

    entry = ratchet.seeded_entry("v", seeds, 3, Path("/none"), _args(runs=runs))

    if len(schedule) == 2:
        assert entry["counters"] == {
            n: {"value": row[2], "tolerance": row[3], "runs": 2}
            for n, row in first_rows.items()
        }
    assert set(entry["counters"]) == set(ratchet.COUNTERS)
    assert ratchet.seed_schedule(seeds, runs) == schedule
    assert list(entry["seeds"]) == [str(s) for s in schedule]
    assert all("exact" not in item for item in entry["seeds"].values())
    assert entry["runs"] == len(schedule)
    assert [o["seed"] for o in entry["observations"]] == schedule
    assert {(o["ranks"], o["platform"], o["kept"]) for o in entry["observations"]} == {
        (6, PLATFORM, True)
    }
    assert ratchet.retained_problems(entry, runs) == []


@pytest.mark.parametrize(
    ("barriers", "runs", "written"),
    [([0.5, 0.5], 2, True), ([0.5, 0.6, 0.7], 2, False), ([0.5, 0.5, 0.6], 3, False)],
    ids=["agree", "no_majority_of_three", "too_few_kept"],
)
def test_an_entry_keeping_fewer_than_n_runs_is_not_written(
    monkeypatch: pytest.MonkeyPatch, barriers: list[float], runs: int, written: bool
) -> None:
    """An entry is written only when at least N runs agree on the first barrier.

    Gap: the recorder wrote any majority, however few runs it kept.
    """
    barrier = dict(enumerate(barriers, start=1))

    def fake_run(name, steps, folder, args, seed=None):
        return _run(seed=seed, barrier=barrier[seed], **CORE)

    monkeypatch.setattr(ratchet, "run_example", fake_run)

    entry = ratchet.seeded_entry("v", [], 3, Path("/none"), _args(runs=runs))
    problems = entry.get("problems") or ratchet.retained_problems(entry, runs)

    assert (problems == []) is written


def test_a_missing_core_counter_is_coverage_a_missing_other_one_a_note() -> None:
    """An entry lacking a core counter is coverage; lacking a run-only one, a note.

    A counter the entry holds but the run lacks fails.

    Gap: the legacy entries hold no counters, and an entry missing some core
    counters passed silently.
    """
    one = {"value": 1.0, "tolerance": 0.0, "runs": 1}
    full = {name: one for name in ratchet.CORE_COUNTERS}
    partial = {"refinement_attempts": one}
    run = {**CORE, "refinements_run": 65}

    assert ratchet.compare_counters({}, {"energy_1": one}) == [
        "energy_1: not read from the run"
    ]
    assert ratchet.coverage_gaps(full) == []
    assert ratchet.coverage_gaps(partial) == [
        "core counter(s) energy_1, k_ratio_1, nmoved_1, drmax_1, "
        "force_calls_per_search: no baseline value"
    ]
    assert ratchet.coverage_gaps({}) == [
        "the entry has no counters: " + ", ".join(ratchet.CORE_COUNTERS) + " unchecked"
    ]
    assert ratchet.unbaselined(run, partial) == [
        "refinements_run: measured, no baseline value (not gated)"
    ]
    assert ratchet.unbaselined(CORE, full) == []


@pytest.mark.parametrize("seeded", [True, False])
@pytest.mark.parametrize(
    ("held", "status"),
    [((), 3), (("refinement_attempts",), 3), (tuple(CORE), 0)],
    ids=["no_counters", "one_core_counter", "every_core_counter"],
)
def test_a_live_check_exits_3_without_core_counters_and_0_with_them(
    monkeypatch: pytest.MonkeyPatch, seeded: bool, held: tuple[str, ...], status: int
) -> None:
    """A run checked against an entry lacking core counters is missing coverage.

    An entry holding every core counter passes with exit 0, although the run
    also measured refinements_run, which the entry has no value for.

    Gap: the gate passed an entry holding only refinement_attempts with exit 0,
    and reported every entry without refinements_run as missing coverage.
    """
    result = _run(**CORE, **({"refinements_run": 65} if held == tuple(CORE) else {}))
    entry = _seeded_entry(**{name: (CORE[name], 0.0) for name in held})
    if not held:
        del entry["counters"]
    if not seeded:
        del entry["seeds"], entry["platform"]
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: result)
    args = _args()

    failed, _ = ratchet.check("x", entry, Path("/none"), args)

    assert (failed, ratchet.exit_status(failed, args.missing)) == (False, status)


def test_a_live_seeded_check_with_no_kept_seed_is_missing_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A seeded entry whose seeds were all left out runs nothing and exits 3.

    Gap: the check indexed the first kept seed and crashed when there was none.
    """
    entry = _seeded_entry(**{n: (v, 0.0) for n, v in CORE.items()})
    entry["seeds"]["1"]["kept"] = False
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: pytest.fail("ran"))
    args = _args()

    failed, _ = ratchet.check("x", entry, Path("/none"), args)

    assert (failed, ratchet.exit_status(failed, args.missing)) == (False, 3)


@pytest.mark.parametrize(
    ("failed", "missing", "status"),
    [(True, ["gap"], 1), (True, [], 1), (False, ["gap"], 3), (False, [], 0)],
    ids=["failed_and_gap", "failed", "gap", "clean"],
)
def test_a_failure_outranks_missing_coverage_in_the_exit_status(
    failed: bool, missing: list[str], status: int
) -> None:
    """Exit status 1 if anything failed, else 3 if coverage is missing, else 0.

    Gap: lint runs no code.
    """
    assert ratchet.exit_status(failed, missing) == status


def test_update_refuses_a_core_counter_missing_from_a_retained_run(
    capsys: pytest.CaptureFixture,
) -> None:
    """--update refuses an entry missing a core counter from one retained run.

    A non-core counter missing from one run is left out with a warning.

    Gap: measure_tolerances silently drops a counter any retained run lacks.
    """
    without_core = {k: v for k, v in CORE.items() if k != "force_calls_per_search"}
    refused = ratchet.pool(3, [_run(seed=1, **CORE), _run(seed=2, **without_core)])
    warned = ratchet.pool(
        3,
        [
            _run(seed=1, **CORE, cache_worst_audit_error=1e-4),
            _run(seed=2, **CORE),
        ],
    )

    assert refused == {
        "problems": [
            "core counter(s) force_calls_per_search missing from some retained "
            "runs: entry not written"
        ]
    }
    assert set(warned["counters"]) == set(CORE)
    assert "WARNING: cache_worst_audit_error is missing" in capsys.readouterr().out


def test_update_says_when_it_shrinks_a_larger_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Re-recording a 22-run entry from 2 runs writes it and prints the shrink.

    Gap: --update replaced larger validated pools without a word.
    """
    old = {**_seeded_entry(), "runs": 22}
    del old["seeds"], old["platform"]
    baseline = tmp_path / "baseline.json"
    data = {"notes": [], "default": [], "examples": {"ex": old}}
    baseline.write_text(json.dumps(data))
    monkeypatch.setattr(ratchet, "BASELINE", baseline)
    monkeypatch.setattr(ratchet, "is_known", lambda name: True)
    monkeypatch.setattr(ratchet, "load_variants", lambda: {})
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: _run(**CORE))
    argv = ["examples_ratchet.py", "--update", "--keep", str(tmp_path / "runs"), "ex"]
    monkeypatch.setattr(ratchet.sys, "argv", argv)

    status = ratchet.main()

    assert status == 0
    assert json.loads(baseline.read_text())["examples"]["ex"]["runs"] == 2
    assert "entry ex: runs 22 -> 2 (shrinks the pool)" in capsys.readouterr().out
    assert ratchet.shrink_notice("ex", 2, 2) is None
    assert ratchet.shrink_notice("ex", None, 2) is None


@pytest.mark.parametrize(
    "mode",
    [[], ["--dry-check"], ["--cores", "0-1"]],
    ids=["check", "dry_check", "cores"],
)
def test_a_broken_optional_library_fails_every_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: list[str]
) -> None:
    """A variant whose optional library is there but broken fails the check in every mode.

    Gap: --dry-check and --cores returned before the broken flag was read, so a
    broken Rust build exited 0 there; lint runs no code.
    """
    baseline = tmp_path / "baseline.json"
    data = {"notes": [], "smoke": [], "large": [], "examples": {"ok": _seeded_entry()}}
    baseline.write_text(json.dumps(data))
    monkeypatch.setattr(ratchet, "BASELINE", baseline)
    monkeypatch.setattr(ratchet, "is_known", lambda name: True)
    monkeypatch.setattr(
        ratchet,
        "missing_need",
        lambda name: (
            ("error", "the library does not load") if name == "rusty" else None
        ),
    )
    monkeypatch.setattr(ratchet, "dry_check", lambda names, entries: 0)
    monkeypatch.setattr(ratchet, "packed", lambda names, entries, args: 0)
    monkeypatch.setattr(ratchet, "check", lambda *args: (False, False))
    argv = [
        "examples_ratchet.py",
        *mode,
        "--keep",
        str(tmp_path / "runs"),
        "rusty",
        "ok",
    ]
    monkeypatch.setattr(ratchet.sys, "argv", argv)

    assert ratchet.main() == 1


def test_naming_only_a_skipped_entry_runs_nothing_and_exits_0(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Naming only a SKIPPED entry runs nothing, says so, and exits 0.

    Gap: the skip left an empty run list that looked like a pass.
    """
    monkeypatch.setattr(ratchet, "SKIPPED", {"ex": "a reason"})
    monkeypatch.setattr(ratchet.sys, "argv", ["examples_ratchet.py", "ex"])
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: pytest.fail("ran"))

    assert ratchet.main() == 0
    assert "nothing to run" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("where", "value"),
    [("run", math.nan), ("run", math.inf), ("entry", math.nan)],
    ids=["nan_in_run", "inf_in_run", "nan_in_entry"],
)
def test_a_non_finite_counter_or_barrier_fails(where: str, value: float) -> None:
    """A NaN or infinite counter or first barrier, in a run or its entry, fails.

    Gap: abs(nan - x) > bound is False, so a NaN passed every comparison.
    """
    entry = _seeded_entry(**{n: (v, 0.0) for n, v in CORE.items()})
    result = _run(**CORE)
    if where == "run":
        result["counters"]["energy_1"] = value
        result["first_barrier"] = value
    else:
        entry["counters"]["energy_1"]["value"] = value
        entry["first_barrier"] = value

    problems = ratchet.compare(result, entry)

    assert len(problems) == 2


EVENTS = """#Step: 1
========== Applicable Events (Selected=1) ==========
   Types  Central Atom  Ref Event  dE forward
0     Fe          2133          4    0.570254
1     Fe          2140          4    0.570254
#Step: 2
========== Applicable Events (Selected=0) ==========
   Types  Central Atom  Ref Event  dE forward
0     Fe           977          7    0.611000
========== Basin Exit Events (Selected=0) ==========
0     Fe            11         99    0.100000
"""


def test_the_selected_events_are_read_from_pykmc_events(tmp_path: Path) -> None:
    """Each step's selected row gives its central atom and reference event.

    Gap: lint runs no code; no test reads pykmc.events.
    """
    (tmp_path / "pykmc.events").write_text(EVENTS)

    assert ratchet.read_selections(tmp_path) == [
        {"step": 1, "atom": 2140, "ref": 4},
        {"step": 2, "atom": 977, "ref": 7},
    ]


_SELECTED = [{"step": 1, "atom": 2140, "ref": 4}]
_THREE_ROWS = [ROW, ROW.replace("1 ", "2 ", 1), ROW.replace("1 ", "3 ", 1)]
_UNREAD = "{}: not read from both runs (pykmc.out)"


@pytest.mark.parametrize(
    ("row", "selections", "problems", "gaps"),
    [
        (ROW, _SELECTED, 0, 0),
        (
            ROW.replace("1.045136e-05 1.045136e-05", "1.045137e-05 1.045137e-05"),
            _SELECTED,
            0,
            0,
        ),
        (
            ROW.replace("1.045136e-05 1.045136e-05", "1.046136e-05 1.046136e-05"),
            _SELECTED,
            1,
            0,
        ),
        (ROW, [{"step": 1, "atom": 2133, "ref": 4}], 1, 0),
        (ROW.replace(" 4 2.631223e-09", " 5 2.631223e-09"), _SELECTED, 1, 0),
        (ROW, None, 0, 2),
        (ROW.replace("0.5702536", "0.5702546"), _SELECTED, 0, 0),
        (ROW.replace("0.5702536", "0.5702547"), _SELECTED, 1, 0),
        (ROW.replace("-27064.6109716", "-27064.6109717"), _SELECTED, 0, 0),
        (ROW.replace("-27064.6109716", "-27064.6109718"), _SELECTED, 1, 0),
        (ROW.replace(" 1.07 ", " 1.08 "), _SELECTED, 0, 0),
        (ROW.replace(" 1.07 ", " 1.09 "), _SELECTED, 1, 0),
        (ROW.replace(" 2.14 ", " 2.16 "), _SELECTED, 1, 0),
        (ROW.replace("0.5702536", "nan?"), _SELECTED, 0, 1),
        (ROW.rsplit(" ", 2)[0], _SELECTED, 0, 2),
        (
            [ROW, ROW.replace("1 ", "2 ", 1)],
            _SELECTED,
            ["2 steps, 1 in the other run"],
            [],
        ),
        (ROW.replace("0.5702536", "nan"), _SELECTED, [], [_UNREAD.format("ea")]),
        (ROW.replace("4.610298e-08", "inf"), _SELECTED, [], [_UNREAD.format("draw")]),
        (
            ROW.replace("1.045136e-05 1.045136e-05", "1e+300 1e+300").replace(
                "4.610298e-08", "1e+300"
            ),
            _SELECTED,
            [],
            [_UNREAD.format("draw")],
        ),
        (
            ROW.replace("1 ", "2 ", 1),
            [{**_SELECTED[0], "step": 2}],
            ["step 2: step 2, 1"],
            [],
        ),
        (
            ([ROW], [ROW.replace("1 ", "2 ", 1)]),
            [_SELECTED[0], {**_SELECTED[0], "step": 2}],
            ["step 1: step 1, 2"],
            [],
        ),
        (
            (_THREE_ROWS, _THREE_ROWS[:2]),
            [{**_SELECTED[0], "step": n} for n in (1, 2, 3)],
            ["3 steps, 2 in the other run"],
            [],
        ),
    ],
    ids=[
        "same",
        "draw_within_print_precision",
        "draw_differs",
        "other_atom",
        "other_ref",
        "no_pykmc_events",
        "barrier_within_1e-6",
        "barrier_beyond_1e-6",
        "energy_one_printed_unit",
        "energy_two_printed_units",
        "drmax_one_printed_unit",
        "drmax_two_printed_units",
        "drtot_two_printed_units",
        "barrier_unreadable",
        "row_without_drtot_and_nmoved",
        "two_steps_against_one",
        "barrier_nan",
        "rate_inf",
        "draw_overflows",
        "step_2_row_against_step_1",
        "step_1_row_against_step_2",
        "three_steps_against_two",
    ],
)
def test_audit_on_and_off_must_select_the_same_events(
    row: str | list[str] | tuple[list[str], list[str]],
    selections: list[dict] | None,
    problems: int | list[str],
    gaps: int | list[str],
) -> None:
    """Same hop, draw and step state pass; a difference fails; no data is coverage.

    The audit-off run is the reference row with atom 2140, reference event 4,
    or, for a (rows, reference rows) pair, the reference rows with the same
    selections.
    Bounds: Ea 1e-6 eV; E, drmax and drtot one printed unit (1e-7 eV, 0.01 A).
    Another step count, or another step number in either run, is a difference;
    a nan or inf value, or a
    time draw dT * k_tot that overflows to inf from finite values, is coverage.
    A count is checked as a number of lines, a list line for line.

    Gap: the audit variant's exact step-row match was skipped on another
    platform and failed on float noise; abs(nan - x) > bound is False, so a NaN
    barrier passed; rows were paired by position and their step numbers never
    compared. Lint runs no code.
    """
    rows, reference_rows = row if isinstance(row, tuple) else (row, [ROW])
    rows = rows if isinstance(rows, list) else [rows]
    reference = ratchet.event_trace(
        reference_rows, selections if isinstance(row, tuple) else _SELECTED
    )

    found, missing = ratchet.compare_events(
        ratchet.event_trace(rows, selections), reference
    )

    for want, got in ((problems, found), (gaps, missing)):
        assert (got == want) if isinstance(want, list) else (len(got) == want)


def test_every_stored_record_passes_its_own_entry(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The dry check finds no default or smoke record outside its own entry.

    Reads the committed baseline, whose default set was re-recorded with
    pyKMC 1.0 on 2026-12-18. The smoke and default sets exit 3, missing
    coverage and no failure, and each gap is one of three kinds: the entries
    hold a refinements_run counter that the recorder stores in a seed record
    only for an event cache run, stored records hold no pykmc.events for an
    audit comparison, and the frozen dimer's records, written before its gate
    asked for them, hold no engine refinement count. Under --all the only failure is the large set's Rust
    entry: its pre-1.0 records are held to the re-recorded LAMMPS entry.
    EXPECTED TO CHANGE when the recorder stores refinements_run for every run
    and the large set is re-recorded.

    Gap: --update never checked its records against the entry, and the floors
    changed after they were recorded.
    """
    data = json.loads(ratchet.BASELINE.read_text())
    smoke = ratchet.skip_listed(data["smoke"])
    default = ratchet.skip_listed(ratchet.default_names(data))
    every = ratchet.skip_listed(sorted(data["examples"]))

    capsys.readouterr()
    assert ratchet.dry_check(smoke, data["examples"]) == 3, "changes on re-record"
    assert ratchet.dry_check(default, data["examples"]) == 3, "changes on re-record"
    gaps = [
        line.strip()
        for line in capsys.readouterr().out.splitlines()
        if line.strip().startswith("missing coverage:")
    ]
    assert gaps
    assert all(
        "refinements_run: not in the stored record" in gap
        or "not read from both runs (pykmc.events)" in gap
        or "refinements run: not in the stored record" in gap
        for gap in gaps
    )
    assert ratchet.dry_check(every, data["examples"]) == 1, "changes on re-record"
    failed = {
        line.split(", seed")[0]
        for line in capsys.readouterr().out.splitlines()
        if line.endswith("FAILED (stored record)")
    }
    assert failed == {
        "Fe_bcc_1998at_divacancy+py_artn+event_cache+search+recycle+audit+rust"
    }
    assert failed <= set(data["large"])


def test_the_dry_check_fails_a_record_outside_and_flags_an_empty_entry() -> None:
    """A record inside its entry passes, one outside fails, a gap is coverage.

    Gaps: no counters, a core counter missing, a counter the record cannot
    give (refinements_run without the cache), every seed left out.

    Gap: lint runs no code.
    """
    stored = ratchet.record(_run())
    held = {name: (v, 0.0) for name, v in RECORD_CORE.items()}
    inside = _seeded_entry(record=stored, **held)
    outside = _seeded_entry(record=stored, **{**held, "energy_1": (-27064.6, 1e-6)})
    legacy = {key: inside[key] for key in ("steps", "runs", "first_barrier")}
    no_energy = _seeded_entry(
        record=stored, **{k: v for k, v in held.items() if k != "energy_1"}
    )
    unrecorded = _seeded_entry(record=stored, **held, refinements_run=(65, 0.0))
    none_kept = _seeded_entry(record=stored, **held)
    none_kept["seeds"]["1"]["kept"] = False
    nan_record = ratchet.record(_run())
    nan_record["rows"] = [ROW.replace("-27064.6109716", "nan")]
    nan_entry = _seeded_entry(record=nan_record, **held)

    assert ratchet.dry_check(["x"], {"x": inside}) == 0
    assert ratchet.dry_check(["x"], {"x": outside}) == 1
    assert ratchet.dry_check(["x"], {"x": nan_entry}) == 1
    for gap in (legacy, no_energy, unrecorded, none_kept):
        assert ratchet.dry_check(["x"], {"x": gap}) == 3


def _audit_off(kind: str) -> dict:
    """Return an audit-off run: the same events as _run(), or one way not."""
    run = _run(**CORE)
    run["selections"] = _SELECTED
    if kind == "other_atom":
        run["selections"] = [{"step": 1, "atom": 2133, "ref": 4}]
    elif kind == "other_barrier":
        run["rows"] = [ROW.replace("0.5702536", "0.5702636")]
    elif kind == "failed":
        run["problems"] = ["mpirun exited with code 1"]
    return run


@pytest.mark.parametrize("platform", [PLATFORM, "Linux x86_64, 6 ranks"])
@pytest.mark.parametrize(
    ("cached", "fresh", "selected", "status", "gaps"),
    [
        ("same", "other_atom", True, 0, 0),
        (None, "same", True, 0, 0),
        ("other_atom", "same", True, 1, 0),
        ("other_barrier", "same", True, 1, 0),
        (None, "failed", True, 3, 1),
        ("failed", "same", True, 3, 1),
        ("failed", "same", False, 3, 1),
    ],
    ids=[
        "reused",
        "run_here",
        "other_atom",
        "other_barrier",
        "missing_sibling",
        "cached_sibling_failed",
        "cached_sibling_failed_none_selected",
    ],
)
def test_a_seeded_check_compares_events_with_its_same_events_variant(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    cached: str | None,
    fresh: str,
    selected: bool,
    status: int,
    gaps: int,
) -> None:
    """The audit-on check runs or reuses audit-off with its seed and compares events.

    A differing hop or barrier fails the variant; an audit-off run that fails
    is one missing comparison (exit status 3, one gap), not a pass. An audit-off run already
    made with the same seed and steps is reused: a fresh run here would select
    another atom ("reused"), so only reuse passes. The comparison runs on a
    platform other than the recording's too. The failed audit-off run is a gap
    also when the audit-on run selected no events.

    Gap: no test or CI job runs a seeded check; the exact-row check it
    replaced was skipped on another platform.
    """
    audit_on = _run(platform=platform, **CORE)
    audit_on["selections"] = _SELECTED if selected else []
    variants = {"on": {"require": {"same_events": {"entry": "off"}}}}
    monkeypatch.setattr(ratchet, "load_variants", lambda: variants)
    runs = {"on": audit_on, "off": _audit_off(fresh)}
    monkeypatch.setattr(ratchet, "run_example", lambda name, *a, **k: runs[name])
    args = _args()
    if cached:
        args.seeded_runs[("off", 1, 3)] = _audit_off(cached)
    entry = _seeded_entry(**{name: (v, 0.0) for name, v in CORE.items()})

    failed, _ = ratchet.check_seeded("on", entry, Path("/none"), args)

    assert ratchet.exit_status(failed, args.missing) == status
    assert len(args.missing) == gaps


def _barrier_runs(monkeypatch: pytest.MonkeyPatch, barriers: dict) -> None:
    """Supply one barrier per seed, or one per unseeded run in order."""
    remaining = dict(barriers)
    order = iter(remaining.pop(None, []))

    def fake_run(name, steps, folder, args, seed=None):
        barrier = next(order, None) if seed is None else remaining.pop(seed, None)
        if barrier is None:
            pytest.fail(f"an extra run was made: seed {seed}")
        return _run(seed=seed, barrier=barrier, **CORE)

    monkeypatch.setattr(ratchet, "run_example", fake_run)


@pytest.mark.parametrize(
    ("barriers", "runs", "kept"),
    [
        ([0.5, 0.6, 0.5], 2, [True, False, True]),
        ([0.5, 0.6, 0.6], 2, [False, True, True]),
        ([0.5, 0.5], 2, [True, True]),
        ([0.5, 0.5, 0.6], 3, [True, True, False]),
    ],
    ids=["third_sides_with_first", "third_sides_with_second", "agree", "n3_unchanged"],
)
def test_an_n2_update_of_disagreeing_runs_adds_one_run(
    monkeypatch: pytest.MonkeyPatch, barriers: list[float], runs: int, kept: list[bool]
) -> None:
    """Two runs that disagree on the first barrier get one more; two of three agree.

    The entry keeps the two that agree (N=2 again) and records the third as left
    out. Agreeing runs, or N=3, make no extra run.

    Gap: an N=2 update of two disagreeing runs wrote nothing and never asked
    for a third run.
    """
    _barrier_runs(monkeypatch, {None: barriers})

    entry = ratchet.baseline_entry("ex", 3, Path("/none"), _args(runs=runs))

    assert [o["kept"] for o in entry["observations"]] == kept
    assert entry["runs"] == kept.count(True)
    assert entry["first_barrier"] == max(set(barriers), key=barriers.count)


@pytest.mark.parametrize(
    ("declared", "barriers", "seeds_run", "kept"),
    [
        ([1], {1: 0.5, 2: 0.6, 3: 0.5}, [1, 2, 3], [True, False, True]),
        ([2, 5], {2: 0.5, 5: 0.6, 1: 0.6}, [2, 5, 1], [False, True, True]),
        ([2, 5, 2], {2: 0.5, 5: 0.6, 1: 0.6}, [2, 5, 1], [False, True, True]),
        ([1, 2, 3], {1: 0.5, 2: 0.6, 3: 0.5}, [1, 2, 3], [True, False, True]),
        ([1, 2, 4], {1: 0.5, 2: 0.6, 4: 0.6}, [1, 2, 4], [False, True, True]),
    ],
    ids=[
        "schedule_1_2_adds_3",
        "declared_2_5_adds_1",
        "repeat_of_2_still_adds_1",
        "declared_third_seed",
        "declared_seed_4_not_3",
    ],
)
def test_an_n2_seeded_update_of_disagreeing_seeds_adds_the_next_unused_seed(
    monkeypatch: pytest.MonkeyPatch,
    declared: list[int],
    barriers: dict,
    seeds_run: list[int],
    kept: list[bool],
) -> None:
    """The extra seed is the next unused one, run once like the others.

    With three distinct seeds at --runs 2, only those seeds run, in
    their declared order (the third is seed 4 if declared, not the next unused),
    and no fourth is added. The observations keep that run order, and their
    kept flags equal the seed records' flags, both in order.

    Gap: an N=2 update of two disagreeing seeds wrote nothing and never asked
    for a third seed.
    """
    _barrier_runs(monkeypatch, barriers)

    entry = ratchet.seeded_entry("v", declared, 3, Path("/none"), _args(runs=2))

    assert list(entry["seeds"]) == [str(s) for s in seeds_run]
    assert [o["seed"] for o in entry["observations"]] == seeds_run
    observed, by_seed = _kept_flags(entry)
    assert observed == by_seed == kept
    assert all("exact" not in item for item in entry["seeds"].values())
    assert entry["runs"] == 2


@pytest.mark.parametrize("seeded", [False, True])
def test_no_majority_of_three_writes_nothing_and_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    seeded: bool,
) -> None:
    """Three runs on three barriers: nothing is written, the update exits 1.

    The message names the three barriers and asks for more independent runs.

    Gap: lint runs no code.
    """
    baseline = tmp_path / "baseline.json"
    text = json.dumps({"notes": [], "default": [], "examples": {}})
    baseline.write_text(text)
    monkeypatch.setattr(ratchet, "BASELINE", baseline)
    monkeypatch.setattr(ratchet, "is_known", lambda name: True)
    variants = {"ex": {"seeds": [1]}} if seeded else {}
    monkeypatch.setattr(ratchet, "load_variants", lambda: variants)
    _barrier_runs(monkeypatch, {1: 0.5, 2: 0.6, 3: 0.7, None: [0.5, 0.6, 0.7]})
    argv = ["examples_ratchet.py", "--update", "--keep", str(tmp_path / "runs"), "ex"]
    monkeypatch.setattr(ratchet.sys, "argv", argv)

    status = ratchet.main()

    assert status == 1
    assert baseline.read_text() == text
    out = capsys.readouterr().out
    assert "no first barrier has a majority of the three runs: [0.5, 0.6, 0.7]" in out


def _scripted_runs(monkeypatch: pytest.MonkeyPatch, script: dict) -> None:
    """Stub run_example from a script: key = seed (None for unseeded runs).

    Each value lists one outcome per execution, in order: a first barrier, or
    "crash" for a run that reports a problem. An execution past the script
    fails the test: no other run may be made.
    """
    left = {key: list(outcomes) for key, outcomes in script.items()}

    def fake_run(name, steps, folder, args, seed=None):
        if not left.get(seed):
            pytest.fail(f"a run not in the script was made: seed {seed}")
        outcome = left[seed].pop(0)
        if outcome == "crash":
            result = _run(seed=seed, **CORE)
            result["problems"] = ["mpirun exited with code 1"]
            return result
        return _run(seed=seed, barrier=outcome, **CORE)

    monkeypatch.setattr(ratchet, "run_example", fake_run)


def _seeded_script(barriers: dict) -> dict:
    """Supply one outcome per seed."""
    return {seed: [b] for seed, b in barriers.items()}


def _kept_flags(entry: dict) -> tuple[list[bool], list[bool]]:
    """Return the kept flags of the observations and of the seeds, in order."""
    return (
        [o["kept"] for o in entry["observations"]],
        [item["kept"] for item in entry["seeds"].values()],
    )


@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize(
    ("barriers", "runs", "extra"),
    [
        ([0.500, 0.506, 0.503], 2, True),
        ([0.500, 0.506, 0.503], 3, False),
        ([0.5, 0.51, 0.52], 3, False),
    ],
    ids=["chain_after_extra_run", "chain_at_n3", "three_apart_at_n3"],
)
def test_a_chained_or_split_majority_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    seeded: bool,
    barriers: list[float],
    runs: int,
    extra: bool,
) -> None:
    """No unique pairwise majority: nothing is written, all barriers are named.

    0.500 and 0.506 are 0.006 apart, so 0.503 makes two pairs, {0.500, 0.503}
    and {0.503, 0.506}: a tie, not a majority. Only the N=2 update made an
    extra run, and only its message says so.

    Gap: runs within the tolerance of one reference were kept together, so
    0.500 and 0.506 were pooled through 0.503.
    """
    seeds = dict(zip((1, 2, 3), barriers, strict=True))
    if seeded:
        _scripted_runs(monkeypatch, _seeded_script(seeds))
        declared = [1, 2] if extra else [1, 2, 3]
        entry = ratchet.seeded_entry("v", declared, 3, Path("/n"), _args(runs=runs))
    else:
        _scripted_runs(monkeypatch, {None: barriers})
        entry = ratchet.baseline_entry("ex", 3, Path("/n"), _args(runs=runs))

    assert list(entry) == ["problems"]
    (message,) = entry["problems"]
    assert str(barriers) in message
    assert ("fourth and fifth" in message) is extra


@pytest.mark.parametrize(
    ("barriers", "kept", "stored"),
    [
        ([0.500, 0.504, 0.520], [True, True, False], 0.500),
        ([0.503, 0.507, 0.506, 0.499], [True, True, True, False], 0.503),
    ],
    ids=["pair_and_outlier", "chain_neighbour_left_out"],
)
@pytest.mark.parametrize("seeded", [False, True])
def test_a_pairwise_majority_is_kept_and_both_kept_flags_agree(
    monkeypatch: pytest.MonkeyPatch,
    seeded: bool,
    barriers: list[float],
    kept: list[bool],
    stored: float,
) -> None:
    """The unique largest pairwise set is kept; seeds and observations agree.

    0.499 is within the tolerance of the stored 0.503 but 0.008 from 0.507:
    it is left out, so a seed's flag cannot come from the stored barrier.

    Gap: a seed's kept flag was recomputed from the stored barrier and could
    disagree with the pooled set.
    """
    seeds = dict(zip(range(1, len(barriers) + 1), barriers, strict=True))
    if seeded:
        _scripted_runs(monkeypatch, _seeded_script(seeds))
        entry = ratchet.seeded_entry("v", list(seeds), 3, Path("/n"), _args(runs=2))
        observed, by_seed = _kept_flags(entry)
        assert observed == by_seed == kept
    else:
        _scripted_runs(monkeypatch, {None: barriers})
        entry = ratchet.baseline_entry("ex", 3, Path("/n"), _args(runs=len(barriers)))
        assert [o["kept"] for o in entry["observations"]] == kept

    assert entry["first_barrier"] == stored
    assert entry["runs"] == kept.count(True)


@pytest.mark.parametrize(
    ("seeded", "script"),
    [
        (False, {None: [0.5, 0.6, "crash"]}),
        (True, {1: ["crash"]}),
        (True, {1: [0.5], 2: ["crash"]}),
        (True, {1: [0.5], 2: [0.6], 3: ["crash"]}),
    ],
    ids=["third_run", "first_seed", "second_seed", "extra_seed"],
)
def test_a_crash_in_the_extra_run_is_returned_and_nothing_is_pooled(
    monkeypatch: pytest.MonkeyPatch, seeded: bool, script: dict
) -> None:
    """A problem in any scheduled seed or the extra run prevents pooling.

    Gap: lint runs no code.
    """
    _scripted_runs(monkeypatch, script)

    if seeded:
        entry = ratchet.seeded_entry("v", [1], 3, Path("/n"), _args(runs=2))
    else:
        entry = ratchet.baseline_entry("ex", 3, Path("/n"), _args(runs=2))

    assert entry == {"problems": ["mpirun exited with code 1"]}


@pytest.mark.parametrize(
    ("barriers", "kept", "stored"),
    [
        ([0.5700, 0.5725, 0.5750], None, None),
        ([0.5000, 0.5000, 0.5050], [True, True, False], 0.5),
        ([0.5000, 0.5001, 0.5051], [True, True, False], 0.5),
        ([0.500, 0.506, 0.503], None, None),
    ],
    ids=["edge_step_tie", "edge_step_out", "edge_step_unique_pair", "chain_tie"],
)
@pytest.mark.parametrize("seeded", [False, True])
def test_a_majority_uses_the_same_float_test_as_every_barrier_check(
    monkeypatch: pytest.MonkeyPatch,
    seeded: bool,
    barriers: list[float],
    kept: list[bool] | None,
    stored: float | None,
) -> None:
    """Barriers exactly 0.0050 apart at 4 decimals disagree, as in compare.

    abs(0.505 - 0.5) is 0.0050000000000000044 > 0.005, while 0.5 + 0.005 >=
    0.505: a window bounded by low + tolerance kept 0.5050 with 0.5000, and
    made a false tie of 0.5000/0.5001/0.5051. Every kept run's barrier passes
    compare against the entry it is pooled into.

    Gap: the pooled window and compare used different float tests.
    """
    seeds = dict(zip((1, 2, 3), barriers, strict=True))
    if seeded:
        _scripted_runs(monkeypatch, _seeded_script(seeds))
        entry = ratchet.seeded_entry("v", [1, 2, 3], 3, Path("/n"), _args(runs=3))
    else:
        _scripted_runs(monkeypatch, {None: barriers})
        entry = ratchet.baseline_entry("ex", 3, Path("/n"), _args(runs=3))

    if kept is None:
        assert list(entry) == ["problems"]
        assert str(barriers) in entry["problems"][0]
        return
    assert [o["kept"] for o in entry["observations"]] == kept
    if seeded:
        assert [item["kept"] for item in entry["seeds"].values()] == kept
    assert entry["first_barrier"] == stored
    for barrier, is_kept in zip(barriers, kept, strict=True):
        problems = ratchet.compare(_run(barrier=barrier, **CORE), entry)
        assert (problems == []) is is_kept


def test_an_edge_step_pair_triggers_the_extra_seed_and_is_not_pooled_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seeds 0.5 and 0.505 disagree for the extra-run trigger and for the pool.

    The extra seed 3 (0.7) agrees with neither: nothing is written, where the
    old window pooled 0.5 with 0.505 and the kept 0.505 seed then failed its
    own entry.

    Gap: needs_third_run and the pool used different float tests.
    """
    pair = [_run(barrier=0.5), _run(barrier=0.505)]
    close = [_run(barrier=0.5), _run(barrier=0.5049)]
    _scripted_runs(monkeypatch, _seeded_script({1: 0.5, 2: 0.505, 3: 0.7}))

    entry = ratchet.seeded_entry("v", [1], 3, Path("/n"), _args(runs=2))

    assert ratchet.needs_third_run(pair, 2) is True
    assert ratchet.pairwise_majority(pair) is None
    assert ratchet.needs_third_run(close, 2) is False
    assert ratchet.pairwise_majority(close) == close
    assert list(entry) == ["problems"]
    assert "[0.5, 0.505, 0.7]" in entry["problems"][0]


@pytest.mark.parametrize(
    ("barriers", "kept"),
    [
        ([0.5, 0.5, 0.6, 0.7], None),
        ([0.5, 0.5, 0.5, 0.6, 0.7], [True, True, True, False, False]),
    ],
    ids=["two_of_four", "three_of_five"],
)
def test_a_majority_holds_more_than_half_the_runs(
    barriers: list[float], kept: list[bool] | None
) -> None:
    """Two agreeing runs of four are not a majority; three of five are.

    Gap: lint runs no code.
    """
    entry = ratchet.pool(
        3, [_run(seed=i, barrier=b, **CORE) for i, b in enumerate(barriers)]
    )

    if kept is None:
        assert list(entry) == ["problems"]
    else:
        assert [o["kept"] for o in entry["observations"]] == kept
        assert entry["runs"] == 3


@pytest.mark.parametrize(
    ("value", "places", "expected"),
    [
        (1.2e-6, 6, 2e-6),
        (1e-6, 6, 1e-6),
        (0.0, 6, 0.0),
        (0.0104501, 6, 0.010451),
        (1e-4, 6, 1e-4),
        (0.01, 6, 0.01),
        (0.000123, 6, 0.000123),
        (0.1 + 0.2, 6, 0.300001),
        (5e-324, 6, 1e-6),
        (-1.2e-6, 6, -1e-6),
        (-5e-324, 6, 0.0),
        (1e22, 6, 1e22),
        (1e308, 6, 1e308),
        (11.0, -1, 20.0),
        (2**53 + 1, 6, 2.0**53 + 2),
        (0.5, 29, 0.5),
        (1e308, -1, 1e308),
        (Fraction(1, 3), 6, 0.333334),
        (Fraction(2**53 + 1, 2), 0, 2.0**52 + 1),
    ],
    ids=[
        "above_a_step",
        "exact_step",
        "zero",
        "between_steps",
        "1e-4",
        "0.01",
        "scaled_binary_overshoots",
        "float_noise",
        "subnormal",
        "negative",
        "negative_subnormal",
        "1e22",
        "1e308",
        "integer_to_tens",
        "int_above_2**53",
        "places_past_the_default_context",
        "1e308_to_tens",
        "fraction",
        "fraction_to_units",
    ],
)
def test_ceil_places_rounds_up_to_six_decimals_exactly(
    value: float, places: int, expected: float
) -> None:
    """A value is rounded up at ``places`` decimals, never down; an exact step stays.

    The ratchet rounds at 6 decimals; a negative ``places`` (tens) still rounds
    an integral value up, an int or a Fraction is rounded exactly (one no float
    holds goes to the float above it), and ``places`` past the default decimal context's 28 digits still round.

    Gap: lint runs no code, and the ratchet only uses a tolerance after a run.
    """
    assert ratchet.ceil_places(value, places) == expected


@pytest.mark.parametrize(
    ("value", "places", "refusal"),
    [
        (math.nan, 6, "non-finite"),
        (math.inf, 6, "non-finite"),
        (-math.inf, 6, "non-finite"),
        (1.0, ratchet.MAX_PLACES + 1, "places = 401"),
        (1.7e308, -308, "overflows a float"),
        (int(sys.float_info.max) + 1, 6, "overflows a float"),
    ],
    ids=[
        "nan",
        "inf",
        "minus_inf",
        "places_too_many",
        "overflow",
        "int_past_the_largest_float",
    ],
)
def test_ceil_places_refuses_what_it_cannot_round(
    value: float, places: int, refusal: str
) -> None:
    """A non-finite value, an out-of-range ``places`` or an overflow is refused.

    Gap: lint runs no code, and no run in the baseline has a non-finite counter.
    """
    with pytest.raises(ValueError, match=refusal):
        ratchet.ceil_places(value, places)


@pytest.mark.parametrize(
    ("name", "values", "outcome"),
    [
        ("energy_1", [0.0, 2e22], 1e22),
        ("energy_1", [0.0, None], None),
        ("energy_1", [0.0, math.nan], ValueError),
        ("energy_1", [0.0, math.inf], ValueError),
        ("energy_1", [-math.inf, 0.0], ValueError),
        ("energy_1", [math.nan, None], ValueError),
        ("nmoved_1", [0, 2**53], 2.0**52),
        ("nmoved_1", [0, 2**53 + 1], ValueError),
        ("nmoved_1", [0, 10**400], ValueError),
    ],
    ids=[
        "huge_spread",
        "partial_pool",
        "nan",
        "inf",
        "minus_inf",
        "nan_in_a_partial_pool",
        "int_at_2**53",
        "int_above_2**53",
        "int_past_the_float_range",
    ],
)
def test_measure_tolerances_keeps_omits_or_refuses_a_counter(
    name: str, values: list[float | None], outcome: float | type | None
) -> None:
    """A counter some runs lack is left out; a non-finite one is refused, even then.

    None is a run without the counter; a huge finite spread is kept. An int
    counter above 2**53, even past the float range, is refused by name. The
    outcome is the tolerance, None when the counter is left out, or ValueError
    naming the counter refused (its wording may change).

    Gap: lint runs no code, and no run in the baseline has a non-finite counter,
    lacks a counter or has an integer counter above 2**53.
    """
    results = [{"counters": {} if v is None else {name: v}} for v in values]
    if outcome is ValueError:
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            ratchet.measure_tolerances(results)
    elif outcome is None:
        assert name not in ratchet.measure_tolerances(results)
    else:
        assert ratchet.measure_tolerances(results)[name]["tolerance"] == outcome


@pytest.mark.parametrize("name", list(ratchet.COUNTERS))
@pytest.mark.parametrize(
    ("values", "tolerance"),
    [
        ([-9107.578576, -9107.578576, -9107.5785772], 2e-6),
        ([1e8 + 1e-7, 1e8 + 2e-7, 1e8 + 3e-7, 1e8 + 1.2e-6], 2e-6),
        ([0] * 9 + [1], 1.0),
        ([1e308, 1e308], 1e-6),
        ([-9107.578576, -9107.578576, -9107.5785999], 2.4e-5),
    ],
    ids=[
        "seeded",
        "rounded_centre",
        "one_outlier_in_ten",
        "overflowing_median",
        "above_the_floor",
    ],
)
def test_a_measured_tolerance_covers_every_run_it_was_measured_on(
    values: list[float], tolerance: float, name: str
) -> None:
    """Every pooled run passes the baseline entry measured from it, for every counter.

    The seeded case that failed: a 1.2e-6 eV spread was rounded down to 1e-6,
    and seed 3 (-9107.5785772) failed its own entry (-9107.578576 +/- 1e-06).
    The others: a spread measured from the unrounded median while runs are
    checked against the rounded one, a sigma tolerance (3
    standard deviations, 0.95) under the one run of ten that is 1 off, and
    the mean of two equal huge values overflowing to inf. ``tolerance`` is
    energy_1's before its floor; every counter's covers the exact spread of an
    int pool.

    Gap: the ratchet's --update writes the entry without checking its own runs
    against it, and lint runs no code.
    """
    results = [{"counters": {name: v}} for v in values]

    entries = ratchet.measure_tolerances(results)

    entry = entries[name]
    if name == "energy_1":
        assert entry["tolerance"] == max(tolerance, ratchet.COUNTERS[name][1])
    if all(isinstance(v, int) for v in values):
        exact = max(abs(Fraction(v) - Fraction(entry["value"])) for v in values)
        assert entry["tolerance"] >= exact
    for result in results:
        assert ratchet.compare_counters(result["counters"], entries) == []


SADDLE = [[0.0, 0.0, 0.0], [1.433, 1.433, 1.433], [2.866, 0.0, 0.0], [0.0, 2.866, 1.2]]
CLOSE = [*SADDLE[:3], [0.0004, 0.0, 0.0]]  # two rows within the bound of each other


@pytest.mark.parametrize(
    ("change", "recorded", "problem"),
    [
        ({"saddle": [SADDLE[i] for i in (2, 0, 3, 1)]}, SADDLE, None),
        ({"saddle": [[x + 9e-4, y, z] for x, y, z in SADDLE[::-1]]}, SADDLE, None),
        ({"saddle": CLOSE}, CLOSE, "ambiguous saddle pairing, 2 or more"),
        ({"saddle": SADDLE[:3]}, SADDLE, "saddle of 3 atoms, recorded 4"),
        ({"idx_ref": 5}, SADDLE, "catalogued reference events [5], recorded [4]"),
        ({"saddle": [*SADDLE[:3], [2e-3, 2.866, 1.2]]}, SADDLE, "no one-to-one"),
        ({"barrier": 0.6572}, SADDLE, "barrier 0.6572, recorded 0.6512"),
        ({"saddle": [1, 2, 3]}, [1, 2, 3], None),
        ({"saddle": [1, 2, 3.01]}, [1, 2, 3], "saddle moved 0.01 A (bound 0.001)"),
        ({"saddle": 1}, 1, None),
        ({"saddle": [[[1, 2, 3]]]}, [[[1, 2, 3]]], None),
        ({"saddle": [[[1, 2, 3.01]]]}, [[[1, 2, 3]]], "saddle moved 0.01 A"),
    ],
)
def test_a_saddle_is_paired_row_for_row_in_any_order(
    change: dict, recorded: object, problem: str | None
) -> None:
    """Saddle rows pair one-to-one within the bound in any order; else one problem.

    A permutation passes, also with each row 9e-4 A off. Two pairings is
    ambiguous, never guessed. Another row count or idx_ref list, an atom
    2e-3 A off with no other partner, or a barrier 6 meV off fails. A saddle
    that is not (n, 3) coordinates (flat, scalar, 3-D) is compared row by row,
    as before pairing: the same result, no exception.

    Gap: rows were compared by position, and Linux lists the same saddle atoms
    in another order than the Mac, which read as a 5-10 A move; the first
    pairing raised on saddles of other shapes where the row-by-row check did not.
    """
    event = {"idx_ref": 4, "barrier": 0.6512, "saddle": recorded}
    mine = {"catalogued_saddles": [{**event, **change}], "dimer_searches": []}

    problems = ratchet.saddle_problems(mine, {"catalogued_saddles": [event]})

    assert problems == [] if problem is None else len(problems) == 1
    assert problem is None or problem in problems[0]


def test_only_the_ni_sia_cache_variants_loosen_the_minimiser() -> None:
    """The three Ni SIA cache variants, and no other, set [Lammps] minimize.

    The shipped template keeps its 1e-10 1e-12 tolerances; the variants set a
    force tolerance of 1e-4 on a copy of it.

    Gap: a variant's keys reach a run only through set_keys on a copy of the
    input, so nothing checked that the looser minimiser stays on these three
    variants and off the shipped template; lint runs no code.
    """
    ni = "Ni_fcc_4001at_sia+py_artn+event_cache"
    names = {f"{ni}+audit", f"{ni}+midpoint+audit", f"{ni}+midpoint+mapped+audit"}
    variants = ratchet.load_variants()
    template = ratchet.EXAMPLES / "Ni_fcc_4001at_sia" / "input.in.template"
    lines = template.read_text().splitlines()

    setting = {
        name
        for name, variant in variants.items()
        for keys in variant.get("set", {}).values()
        if "minimize" in {key.lower() for key in keys}
    }

    assert setting == names
    assert "minimize = 1e-10 1e-12 10000 10000" in lines
    for name in names:
        parser = configparser.ConfigParser()
        parser.optionxform = str
        parser.read(template)
        ratchet.set_keys(parser, variants[name]["set"])
        assert parser.sections().count("Lammps") == 1
        assert parser["Lammps"]["minimize"] == "0.0 1e-4 10000 100000"


_ENTRIES = sorted(
    set(json.loads(ratchet.BASELINE.read_text())["examples"])
    | set(ratchet.load_variants())
)


@pytest.mark.parametrize("name", _ENTRIES)
def test_every_entry_input_loads_and_reads_each_key_its_variant_sets(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each entry's input, written as a run writes it, loads; every key its variant sets is read.

    Gap: the ratchet writes these inputs only inside an 8-rank run. pyKMC 1.0
    moved five bases to tests/regression/ and dropped [pARTn] zseed, which two
    variants still set: a missing base or an ignored key showed only there.
    """
    from pykmc.config import Config

    assert ratchet.is_known(name), f"{name}: no example folder for its base"
    folder = tmp_path / "run"
    parser = ratchet.write_input(name, 3, folder, seed=1)
    monkeypatch.chdir(folder)
    reference = Config.from_ini_file("input.in")
    for section, keys in ratchet.load_variants().get(name, {}).get("set", {}).items():
        target = next(s for s in parser.sections() if s.lower() == section.lower())
        for key in keys:
            poked = configparser.ConfigParser()
            poked.optionxform = str
            poked.read_dict(parser)
            poked[target][key] = "__not_a_value__"
            with open("poked.in", "w") as handle:
                poked.write(handle)
            try:
                read = Config.from_ini_file("poked.in") != reference
            except ValueError:
                read = True
            assert read, f"{name}: [{section}] {key} is set but no parameter reads it"


def test_an_unseeded_entry_runs_with_seed_zero_over_a_seeded_template(
    tmp_path: Path,
) -> None:
    """An entry run without a seed writes [Control] seed = 0, a new seed per run.

    Gap: pyKMC 1.0 templates ship seed = 12345, so every pooled run and retry
    of an unseeded entry repeated one trajectory while the record said
    unseeded; only an 8-rank --update showed it.
    """
    name = "Cu_fcc_2047at_monovacancy"
    template = configparser.ConfigParser()
    template.read(ratchet.input_file(ratchet.example_dir(name)))
    assert template["Control"]["seed"] == "12345"
    parser = ratchet.write_input(name, 3, tmp_path / "run")
    assert parser["Control"]["seed"] == "0"
    written = configparser.ConfigParser()
    written.read(tmp_path / "run" / "input.in")
    assert written["Control"]["seed"] == "0"
    assert (
        ratchet.write_input(name, 3, tmp_path / "seeded", seed=7)["Control"]["seed"]
        == "7"
    )


FROZEN = "Ni_fcc_2047at_monovacancy+dimer+partn+frozen"
# Seeds 1, 2 and 3 of FROZEN under pyKMC 1.0: three first events, no majority.
FROZEN_BARRIERS = {1: 1.2417, 2: 1.2036, 3: 1.2125}


def _rows(*steps: int) -> list[str]:
    """``pykmc.out`` step rows like ROW, numbered ``steps`` in order."""
    return [" ".join([str(step), *ROW.split()[1:]]) for step in steps]


def _frozen_run(seed: int, moved: float = 0.0) -> dict:
    """A clean three-step FROZEN run of ``seed``: its own barrier, energy and k ratio."""
    result = _run(
        seed=seed,
        rows=_rows(1, 2, 3),
        barrier=FROZEN_BARRIERS[seed],
        energy_1=-8019.2 - seed,
        k_ratio_1=1.0 + seed,
        **{k: v for k, v in CORE.items() if k not in ("energy_1", "k_ratio_1")},
    )
    result["counters"]["refinements_run"] = 12  # pykmc.info n_run, summed
    result["frozen_displacement"] = moved
    if moved > ratchet.FROZEN_TOLERANCE:  # as run_example reports it
        result["problems"] = [f"frozen atoms moved by up to {moved:.3g} A"]
    return result


def test_frozen_dimer_entry_is_gated_on_its_invariants_only() -> None:
    """Only the frozen dimer entry takes the invariant gate, and it freezes atoms.

    Gap: a gate typo or a gate on an entry without frozen atoms would check
    nothing; lint reads no JSON.
    """
    variants = ratchet.load_variants()
    gated = {name for name, v in variants.items() if "gate" in v}
    assert gated == {FROZEN}
    assert variants[FROZEN]["gate"] == "invariants"
    assert "Frozen_Atoms" in variants[FROZEN]["set"]


@pytest.mark.parametrize("name", [FROZEN, "v"])
def test_invariant_gate_records_seeds_without_a_barrier_majority(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """--update writes the gated entry from all its seeds, without a barrier majority.

    An ungated entry with the same three barriers is refused, as before.

    Gap: under pyKMC 1.0 the frozen dimer's seeds select three first events,
    so its --update failed on the majority rule that the gate drops.
    """
    monkeypatch.setattr(
        ratchet, "run_example", lambda n, s, f, a, seed=None: _frozen_run(seed)
    )

    entry = ratchet.seeded_entry(name, [1, 2, 3], 3, Path("/none"), _args())

    if name == "v":
        assert "no unique majority" in entry["problems"][0]
        return
    assert "problems" not in entry
    assert entry["runs"] == 3
    assert [item["kept"] for item in entry["seeds"].values()] == [True] * 3
    records = [item["record"] for item in entry["seeds"].values()]
    assert [r["frozen_displacement"] for r in records] == pytest.approx([0.0] * 3)
    assert entry["first_barrier"] == pytest.approx(FROZEN_BARRIERS[1])


def test_invariant_gate_update_refuses_a_moved_frozen_atom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--update of the gated entry still fails when a frozen atom moves.

    Gap: the gate drops the barrier majority, so the frozen-atom check is the
    entry's only physics guard.
    """
    monkeypatch.setattr(
        ratchet,
        "run_example",
        lambda n, s, f, a, seed=None: _frozen_run(seed, 0.02 if seed == 2 else 0.0),
    )

    entry = ratchet.seeded_entry(FROZEN, [1, 2, 3], 3, Path("/none"), _args())

    assert entry["problems"] == ["frozen atoms moved by up to 0.02 A"]


@pytest.mark.parametrize(
    ("name", "moved", "failed"),
    [(FROZEN, 0.0, False), (FROZEN, 0.02, True), ("v", 0.0, True)],
    ids=["gated_still", "gated_moved", "ungated_other_barrier"],
)
def test_invariant_gate_checks_frozen_atoms_not_barriers(
    monkeypatch: pytest.MonkeyPatch, name: str, moved: float, failed: bool
) -> None:
    """A check of the gated entry passes on another barrier and fails on a moved atom.

    The stored entry holds seed 1 (1.2417 eV, its energy and k ratio); the run
    takes seed 2's barrier, energy and k ratio. An ungated entry fails on them.

    Gap: the check failed the frozen dimer on first-event splits that its gate
    no longer judges; lint runs no code.
    """
    stored = _frozen_run(1)
    entry = _seeded_entry(
        energy_1=(stored["counters"]["energy_1"], 1e-5),
        k_ratio_1=(stored["counters"]["k_ratio_1"], 1e-3),
    )
    entry["first_barrier"] = FROZEN_BARRIERS[1]
    run = _frozen_run(2, moved)
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: run)
    args = _args()

    bad, _ = ratchet.check_seeded(name, entry, Path("/none"), args)

    assert bad is failed
    if name == FROZEN:
        assert args.missing == []
        unmeasured = {**run, "problems": []}
        del unmeasured["frozen_displacement"]
        assert ratchet.compare(unmeasured, entry, invariants=True) == [
            "frozen atoms: not measured, the invariant gate needs them"
        ]


@pytest.mark.parametrize(
    ("moved", "status"),
    [(0.0, 0), (0.02, 1), (None, 3)],
    ids=["still", "moved", "none"],
)
def test_invariant_gate_dry_check_reads_the_stored_frozen_move(
    moved: float | None, status: int
) -> None:
    """--dry-check of the gated entry judges the stored frozen move, not the barrier.

    Gap: a stored record of the gated entry has no counter worth judging; only
    its frozen move tells whether it was a good run.
    """
    entry = _seeded_entry(energy_1=(-1.0, 1e-5))
    entry["first_barrier"] = 9.0  # far from the stored row's barrier: not judged
    entry["seeds"]["1"]["record"] = _frozen_record(frozen_displacement=moved)

    assert ratchet.dry_check([FROZEN], {FROZEN: entry}) == status


@pytest.mark.parametrize(
    ("case", "problem"),
    [
        ("no_search", "no event searches ran"),
        ("attempts_only", "no refinement reached the engine"),
        ("unreported", "refinements run: not read from the run (pykmc.info n_run)"),
    ],
)
def test_invariant_gate_needs_searches_and_engine_refinements(
    monkeypatch: pytest.MonkeyPatch, case: str, problem: str
) -> None:
    """A gated run needs a search and a refinement the engine ran, at --update and check.

    Refinement attempts do not count: a reference event above the cut is
    attempted without the engine (refinements_run, pykmc.info n_run). The
    baseline the check runs against has none either, so nothing comes from it.

    Gap: the gate counted attempts, so a run whose every refinement fell back
    to the reference values passed --update, the check and --dry-check.
    """
    run = _frozen_run(1)
    if case == "no_search":
        run["searches"] = 0
    elif case == "attempts_only":
        run["counters"]["refinements_run"] = 0
    else:
        del run["counters"]["refinements_run"]
    assert run["refinements"] > 0  # attempts stay positive in every case
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: run)

    entry = ratchet.seeded_entry(FROZEN, [1, 2, 3], 3, Path("/none"), _args())
    assert entry["problems"] == [problem]

    stored = _seeded_entry()
    stored["searches"] = stored["refinements_run"] = 0
    bad, _ = ratchet.check_seeded(FROZEN, stored, Path("/none"), _args())
    assert bad is True


def _frozen_record(**fields: object) -> dict:
    """A stored seed record of a clean three-step FROZEN run, with ``fields`` set."""
    record = {
        "rows": _rows(1, 2, 3),
        "searches": 10,
        "search_successes": 10,
        "refinements": 5,
        "refinement_successes": 5,
        "force_calls": 100,
        "frozen_displacement": 0.0,
        "refinements_run": 12,
    }
    record.update(fields)
    return {k: v for k, v in record.items() if v is not None}


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({}, 0),
        ({"refinements_run": 0}, 1),
        ({"refinements_run": None}, 3),
        ({"searches": 0}, 1),
        ({"rows": [ROW]}, 1),
    ],
    ids=["clean", "no_engine_refinement", "unrecorded", "no_search", "one_step"],
)
def test_invariant_gate_dry_check_needs_the_stored_evidence(
    fields: dict, status: int
) -> None:
    """--dry-check of a gated record needs every step, a search and an engine refinement.

    A record without the engine's refinement count is missing coverage, not a pass.

    Gap: the dry check passed a stored record of one step, or of refinements
    attempted without the engine, if its frozen move and attempts looked right.
    """
    entry = _seeded_entry(energy_1=(-1.0, 1e-5))
    entry["seeds"]["1"]["record"] = _frozen_record(**fields)

    assert ratchet.dry_check([FROZEN], {FROZEN: entry}) == status


def test_invariant_gate_update_stores_the_engine_refinements_per_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--update stores each gated seed's engine refinement count, for --dry-check.

    Gap: a seed record kept refinements_run for event cache runs only, so the
    dry check of the gated entry could not see it.
    """
    monkeypatch.setattr(
        ratchet, "run_example", lambda n, s, f, a, seed=None: _frozen_run(seed)
    )

    entry = ratchet.seeded_entry(FROZEN, [1, 2, 3], 3, Path("/none"), _args())

    assert [i["record"]["refinements_run"] for i in entry["seeds"].values()] == [12] * 3


def _xyz(frames: int, shift: float = 0.0) -> str:
    """An extended XYZ file of ``frames`` frames of two atoms in a 10 A cube."""
    frame = (
        '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3\n'
        f"Ni 1.0 1.0 1.0\nNi {2.0 + shift} 2.0 2.0\n"
    )
    return frame * frames


@pytest.mark.parametrize(
    ("frames", "steps", "moved"),
    [(4, 3, 0.0), (1, 3, None), (3, 3, None), (5, 3, None)],
    ids=["initial_and_3_steps", "initial_only", "one_short", "one_extra"],
)
def test_frozen_move_needs_the_initial_frame_and_one_per_step(
    tmp_path: Path, frames: int, steps: int, moved: float | None
) -> None:
    """The frozen move is measured only on the initial frame plus one per completed step.

    Gap: a trajectory holding only KMC.run's initial snapshot measured 0 A,
    so a run that never wrote a step passed the frozen-atom check.
    """
    (tmp_path / "initial_config.xyz").write_text(_xyz(1))
    (tmp_path / "trajkmc.xyz").write_text(_xyz(frames))

    got = ratchet.frozen_displacement(tmp_path, [1], steps)
    if moved is None:
        assert got is None
    else:
        assert got == pytest.approx(moved, abs=1e-12)


@pytest.mark.parametrize(
    ("steps", "problem"),
    [
        ((1, 2, 3), None),
        ((1, 3), "steps 1, 3 in pykmc.out, 1 to 3 expected"),
        ((1, 1, 3), "steps 1, 1, 3 in pykmc.out, 1 to 3 expected"),
        ((2, 1, 3), "steps 2, 1, 3 in pykmc.out, 1 to 3 expected"),
    ],
    ids=["complete", "missing_middle", "repeated", "out_of_order"],
)
def test_invariant_gate_needs_every_step_once_in_order(
    monkeypatch: pytest.MonkeyPatch, steps: tuple[int, ...], problem: str | None
) -> None:
    """A gated run or record holds the step rows 1 to N once each, in order.

    --update, the check, the smoke check and --dry-check agree.

    Gap: run_example read only the last step number, so a run of steps 1 and
    3, or 1, 1 and 3, passed --update and the check, and the dry check
    counted rows without reading their numbers.
    """
    run = _frozen_run(1)
    run["rows"] = _rows(*steps)
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: run)
    failed = problem is not None

    entry = ratchet.seeded_entry(FROZEN, [1, 2, 3], 3, Path("/none"), _args())
    assert entry.get("problems") == ([problem] if failed else None)

    stored = _seeded_entry()
    assert ratchet.check_seeded(FROZEN, stored, Path("/none"), _args())[0] is failed
    assert ratchet.smoke_check(FROZEN, stored, Path("/none"), _args())[0] is failed

    stored["seeds"]["1"]["record"] = _frozen_record(rows=_rows(*steps))
    assert ratchet.dry_check([FROZEN], {FROZEN: stored}) == (1 if failed else 0)


def test_smoke_check_of_the_gated_entry_needs_its_engine_refinements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The smoke check of the gated entry applies its invariants, as the full check does.

    Gap: the smoke verdict judged only run_example's problems and the first
    barrier, which the gate skips, so a run without engine refinements passed.
    """
    run = _frozen_run(1)
    run["counters"]["refinements_run"] = 0
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: run)

    assert ratchet.smoke_check(FROZEN, _seeded_entry(), Path("/none"), _args())[0]


def _frame(count: int, rows: list[str]) -> str:
    """One extended XYZ frame declaring ``count`` atoms, with ``rows``."""
    return (
        f'{count}\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3\n'
        + "".join(f"{row}\n" for row in rows)
    )


ATOMS = ["Ni 1.0 1.0 1.0", "Ni 2.0 2.0 2.0", "Ni 3.0 3.0 3.0"]


@pytest.mark.parametrize(
    ("last", "moved"),
    [
        (_frame(3, ATOMS), 0.0),
        (_frame(3, ATOMS[:2]), None),
        (_frame(2, ATOMS[:2]), None),
        (_frame(3, [*ATOMS[:2], "Ni nan 3.0 3.0"]), None),
        (_frame(3, [ATOMS[0], "Ni nan 2.0 2.0", ATOMS[2]]), None),
    ],
    ids=["complete", "truncated", "declares_fewer", "nan_other_atom", "nan_frozen"],
)
def test_gated_trajectory_needs_every_atom_of_every_frame(
    tmp_path: Path, last: str, moved: float | None
) -> None:
    """With ``complete``, every frame holds the initial atoms, declared and read, all finite.

    Gap: a final frame cut short, or one declaring another atom count, passed
    while the frozen atoms' rows were readable, and a NaN coordinate gave a
    zero move, so the gated entry accepted a broken trajectory.
    """
    (tmp_path / "initial_config.xyz").write_text(_frame(3, ATOMS))
    (tmp_path / "trajkmc.xyz").write_text(_frame(3, ATOMS) * 3 + last)

    got = ratchet.frozen_displacement(tmp_path, [1], 3, complete=True)

    if moved is None:
        assert got is None
    else:
        assert got == pytest.approx(moved, abs=1e-12)


def _nan_row(step: int, field: int) -> str:
    """A step row like ROW with one field not finite."""
    fields = _rows(step)[0].split()
    fields[field] = "nan"
    return " ".join(fields)


@pytest.mark.parametrize(
    "case",
    ["barrier", "energy_row", "frozen", "short_rows"],
)
def test_gated_entry_refuses_non_finite_or_short_physics(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """--update, the check and smoke refuse a gated run with a non-finite value or short row.

    Gap: a NaN first barrier or step energy, a NaN frozen move, or rows
    holding only their step numbers passed the gate, and --update would have
    stored NaN.
    """
    run = _frozen_run(1)
    if case == "barrier":
        run["first_barrier"] = math.nan
    elif case == "energy_row":
        run["rows"] = [_nan_row(1, 3), *_rows(2, 3)]
        run["counters"]["energy_1"] = math.nan
    elif case == "frozen":
        run["frozen_displacement"] = math.nan
    else:
        run["rows"] = [_rows(1)[0], "2", "3"]
    monkeypatch.setattr(ratchet, "run_example", lambda *a, **k: run)

    entry = ratchet.seeded_entry(FROZEN, [1, 2, 3], 3, Path("/none"), _args())
    assert entry.get("problems")

    stored = _seeded_entry()
    assert ratchet.check_seeded(FROZEN, stored, Path("/none"), _args())[0] is True
    assert ratchet.smoke_check(FROZEN, stored, Path("/none"), _args())[0] is True


@pytest.mark.parametrize(
    ("fields", "barrier"),
    [
        ({"frozen_displacement": math.nan}, 0.5703),
        ({"rows": [_nan_row(1, 4), *_rows(2, 3)]}, 0.5703),
        ({"rows": [_rows(1)[0], "2", "3"]}, 0.5703),
        ({}, math.nan),
    ],
    ids=["nan_frozen", "nan_row", "short_rows", "nan_barrier"],
)
def test_gated_dry_check_refuses_non_finite_or_short_records(
    fields: dict, barrier: float
) -> None:
    """--dry-check fails a gated record with a non-finite value or rows short of fields.

    Gap: NaN compares false with every bound, so a stored NaN frozen move or
    barrier passed, as did rows holding only step numbers.
    """
    entry = _seeded_entry(energy_1=(-1.0, 1e-5))
    entry["seeds"]["1"]["record"] = _frozen_record(**fields)
    entry["seeds"]["1"]["first_barrier"] = barrier

    assert ratchet.dry_check([FROZEN], {FROZEN: entry}) == 1
