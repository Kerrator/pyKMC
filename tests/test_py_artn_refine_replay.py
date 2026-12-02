"""Step replay of pARTn v1.1.0 refinement recordings through the Python ARTn core (no LAMMPS).

Issue R03 recorded pyKMC's ``partn_refine`` on the Fe vacancy cell's active
volume, one file per attempt. ``tests/data/py_artn_refine_replay`` holds one of
them, cut to pARTn's steps (see its README): a retry (``ffail-r00_a2``), which
stops at the saddle and starts from the eigenvector pARTn carried from attempt
1, with ``nperp = -1`` and ``old_lanczos_vec`` zeroed.
``PYKMC_PY_ARTN_REFINE_RECORDINGS`` names a folder of all eighteen full
recordings to read instead (154 MB, outside git); the tests that need other
attempts skip without it.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from pykmc.dimer import _minimum_image

from .py_artn_replay import check_refine, load_refine_recording, replay_refinement

RECORDINGS_ENV = "PYKMC_PY_ARTN_REFINE_RECORDINGS"
RECORDINGS = Path(
    os.environ.get(RECORDINGS_ENV)
    or Path(__file__).parent / "data" / "py_artn_refine_replay"
)
ATTEMPTS = sorted(p.stem for p in RECORDINGS.glob("*_a[0-9]*.npz")) or ["ffail-r00_a2"]


def recorded(name: str) -> dict:
    """One attempt, from the fixture or ``PYKMC_PY_ARTN_REFINE_RECORDINGS``."""
    path = RECORDINGS / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} is not in {RECORDINGS}")
    return load_refine_recording(path)


@pytest.mark.parametrize("name", ATTEMPTS)
def test_refinement_attempt_matches_partn(name: str) -> None:
    """Every step to pARTn's saddle or failure, the end, and the force calls."""
    check = check_refine(recorded(name))
    assert not (problems := check.problems()), problems
    steps = check.report.steps
    assert [s.block for s in steps[:2]] == ["start", "LANC"]  # r_ninit = 0
    assert any(s.block == "EIGN" for s in steps)
    fire = [s for s in steps if s.block == "PERP"]
    assert fire and all(s.velocity is not None for s in fire)
    assert all(s.mode is not None for s in steps if s.block == "LANC")


def test_retry_needs_partns_carried_state() -> None:
    """Attempt 2 parts from pARTn without each piece of the state it carries."""
    rec = recorded("ffail-r00_a2")
    assert rec["params"]["nperp_start"] == -1
    assert rec["params"]["zero_old_lanczos_vec"]
    fresh = np.random.default_rng(0).standard_normal(rec["x"][0].shape)
    for change, step in (
        # A fresh first Lanczos vector: the first probe moves elsewhere.
        (dict(first_lanczos_vector=fresh), 1),
        # The list's first limit, 3, ends the first relaxation out of the basin
        # after 3 steps where pARTn took 7.
        (dict(params={**rec["params"], "nperp_start": None}), 25),
        # The first block compared with the injected vector: the alignment test
        # (C4) stays off where pARTn's ended that relaxation.
        (dict(params={**rec["params"], "zero_old_lanczos_vec": False}), 29),
    ):
        report = check_refine({**rec, **change}).report
        assert report.first_mismatch is not None and report.first_mismatch.step == step


def test_retry_through_py_py_artn_refine() -> None:
    """py_artn_refine with pARTn's carried state in attempt_options replays the retry.

    With ``r_delr_sad_thr`` 0 its saddle is rejected, as pARTn's was; with
    pyKMC's default 0.4 it is accepted, the saddle pARTn found.
    """
    rec = recorded("ffail-r00_a2")
    result, seen = replay_refinement([rec])
    assert not result.success and result.reason == "far_saddle"
    assert result.force_calls == 85 == seen[0][0]
    assert abs(result.delr_sad - rec["partn"]["delr_sad"]) < 1e-9

    result, seen = replay_refinement([rec], delr_sad_thr=0.4)
    assert result.success and len(result.attempts) == 1 and result.force_calls == 85
    assert abs(result.e_saddle - rec["partn"]["etot_sad"]) <= 1e-9
    offset = _minimum_image(
        result.saddle_positions - rec["tau_sad"], rec["cell"], rec["pbc"]
    )
    assert np.max(np.abs(offset)) <= 1e-10
    assert seen[0][1] <= 1e-10


def test_first_two_attempts_through_py_py_artn_refine() -> None:
    """ffail-r00's first two attempts in one refinement (full recordings only).

    With ``r_delr_sad_thr`` 0 both saddles are rejected, as pARTn's were;
    with 0.4, as in r00, the first is accepted.
    """
    recs = [recorded("ffail-r00_a1"), recorded("ffail-r00_a2")]
    result, seen = replay_refinement(recs, delr_sad_thr=0.0)
    assert not result.success and result.reason == "far_saddle"
    assert [a.force_calls for a in result.attempts] == [81, 85] == [s for s, _ in seen]
    assert result.force_calls == 166
    for rec, attempt in zip(recs, result.attempts, strict=True):
        assert abs(attempt.delr_sad - rec["partn"]["delr_sad"]) < 1e-9
    assert max(d for _, d in seen) <= 1e-10

    result, seen = replay_refinement(recs[:1], delr_sad_thr=0.4)
    assert result.success and len(result.attempts) == 1 and result.force_calls == 81
    assert abs(result.e_saddle - recs[0]["partn"]["etot_sad"]) <= 1e-9
    rec = recs[0]
    offset = _minimum_image(
        result.saddle_positions - rec["tau_sad"], rec["cell"], rec["pbc"]
    )
    assert np.max(np.abs(offset)) <= 1e-10


@pytest.mark.parametrize(
    ("run", "reason", "calls"),
    (
        ("ffail-r00", "far_saddle", [81, 85, 85, 85, 85]),
        ("fretry-r00", "max_force_calls", [75] * 5),
    ),
)
def test_five_attempts_through_py_py_artn_refine(
    run: str, reason: str, calls: list
) -> None:
    """The forced retry and failure, all five attempts (full recordings only)."""
    recs = [recorded(f"{run}_a{k}") for k in range(1, 6)]
    result, seen = replay_refinement(recs)
    assert not result.success and result.reason == reason
    assert [a.force_calls for a in result.attempts] == calls == [s for s, _ in seen]
    assert max(d for _, d in seen) <= 1e-10


def test_changed_saddle_fails_the_refinement_check() -> None:
    """A saddle energy 2e-9 eV off, or a position 2e-10 A off, fails."""
    rec = recorded("ffail-r00_a2")
    assert not check_refine(rec).problems()
    partn = dict(rec["partn"], etot_sad=rec["partn"]["etot_sad"] + 2e-9)
    assert any("saddle:" in p for p in check_refine({**rec, "partn": partn}).problems())
    tau = rec["tau_sad"].copy()
    tau[0, 0] += 2e-10
    assert any("saddle:" in p for p in check_refine({**rec, "tau_sad": tau}).problems())
