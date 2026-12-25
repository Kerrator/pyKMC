"""Retries of ``style = partn`` refinement start fresh, with a seed each.

``partn_refine`` once kept one pARTn instance for every attempt and set its
keys once. pARTn then carried the last eigenvector into the next attempt's
first Lanczos run and kept ``nperp = -1``, so with a fixed task seed attempts
3 to 5 repeated attempt 2. After a failed attempt, when another follows, the
instance is now destroyed and a new one gets ``reset_input`` and the same keys
as the first attempt, with a ``zseed`` of its own derived from the task seed
the caller passes.

The tests drive ``partn_refine`` with a recording ``lmp`` and a fake pARTn
whose attempts end as each test scripts them.
"""

from __future__ import annotations

import sys

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("lammps")

from pykmc.engine.lammps import LammpsEngine, _refine_attempt_zseed  # noqa: E402
from pykmc.result import Err, Ok  # noqa: E402

ZSEED = 494828123
R_NPERP = 3
FAIL = (1, "stub failure")

Outcome = tuple[tuple[int, str], float]  # one attempt: (error, delr_sad)

# The first attempt's keys, in the order partn_refine has always set them
# (defaults: push modes list, r_nperp and r_nperp_limitation set).
FIRST_ATTEMPT_KEYS = [
    "filout",
    "engine_units",
    "verbose",
    "struc_format_out",
    "delr_thr",
    "lpush_final",
    "lmove_nextmin",
    "zseed",
    "push_mode",
    "push_step_size",
    "push_ids",
    "ninit",
    "lanczos_min_size",
    "lanczos_max_size",
    "lanczos_disp",
    "lanczos_eval_conv_thr",
    "eigval_thr",
    "eigen_step_size",
    "nsmooth",
    "neigen",
    "alpha_mix_cr",
    "nnewchance",
    "nperp",
    "nperp_limitation",
    "forc_thr",
]


class _Run:
    """What the fake pARTn and the recording ``lmp`` share in one refinement."""

    def __init__(self, outcomes: list[Outcome]) -> None:
        self.outcomes = outcomes
        self.attempt = -1  # advanced by each ``minimize``
        self.log: list[tuple] = []  # pARTn calls and LAMMPS commands, in order
        self.n_instances = 0


class _Recorder:
    """Stand-in for the ``lammps`` object: log every command string."""

    def __init__(self, run: _Run) -> None:
        self.run = run

    def command(self, cmd: str) -> None:
        if cmd.startswith("minimize"):
            self.run.attempt += 1
        self.run.log.append(("lmp", cmd))

    def has_style(self, category: str, name: str) -> bool:
        return True


class _FakeArtn:
    """pARTn stand-in: logs its calls; each attempt ends as ``_Run`` scripts."""

    lib = SimpleNamespace(_name="stub-artn")
    run: _Run | None = None

    def __init__(self, engine: str) -> None:
        run = _FakeArtn.run
        run.n_instances += 1
        self.id = run.n_instances
        self.alive = True
        run.log.append(("new", self.id))

    def _log(self, *entry: object) -> None:
        assert self.alive, f"call on destroyed instance {self.id}: {entry}"
        _FakeArtn.run.log.append(entry + (self.id,))

    def destroy(self) -> None:
        self._log("destroy")
        self.alive = False

    def reset_input(self) -> None:
        self._log("reset_input")

    def set(self, key: str, value: object) -> None:
        self._log("set", key, value)

    def get_error(self) -> tuple[int, str]:
        self._log("get_error")
        run = _FakeArtn.run
        err = run.outcomes[run.attempt][0]
        return (err[0], f"{err[1]} {run.attempt + 1}")

    def extract(self, key: str) -> Any:
        self._log("extract", key)
        run = _FakeArtn.run
        if key == "delr_sad":
            return run.outcomes[run.attempt][1]
        if key == "etot_sad":
            return -100.0 + run.attempt
        if key == "tau_sad":
            return np.full((2, 3), float(run.attempt))
        raise KeyError(key)


class _Params:
    """pARTn parameters; keys these tests don't read are 1."""

    fire_mode = "fire"
    neighbor_skin = None
    push_mode = "list"
    r_push_mode = "list"
    r_nperp = R_NPERP
    r_nperp_limitation = [100]
    r_delr_sad_thr = 0.1
    r_delr_sad_max_thr = None

    def __init__(self, max_attempts: int) -> None:
        self.r_max_attempts = max_attempts

    def __getattr__(self, name: str) -> int:
        return 1


@pytest.fixture
def refine(monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[Any, _Run]]:
    """Run ``partn_refine`` on a scripted refinement; return (result, run)."""
    monkeypatch.setitem(sys.modules, "pypARTn", SimpleNamespace(artn=_FakeArtn))

    def _refine(
        outcomes: list[Outcome],
        zseed: int = ZSEED,
        max_attempts: int | None = None,
        comm: object = None,
    ) -> tuple[Any, _Run]:
        run = _Run(outcomes)
        monkeypatch.setattr(_FakeArtn, "run", run)
        eng = LammpsEngine(config=None)
        eng.lmp = _Recorder(run)
        eng.comm = comm
        eng._is_orthorhombic = True
        config = SimpleNamespace(
            frozen_atoms=None,
            control=SimpleNamespace(active_volume=False),
            partn=_Params(max_attempts or len(outcomes)),
        )
        result = eng.partn_refine(config, 0, saddle_idx=[0], zseed=zseed)
        return result, run

    return _refine


def _sets(run: _Run, instance: int) -> list[tuple[str, object]]:
    return [(e[1], e[2]) for e in run.log if e[0] == "set" and e[-1] == instance]


def _seeds(run: _Run) -> list[int]:
    return [e[2] for e in run.log if e[0] == "set" and e[1] == "zseed"]


def test_each_retry_gets_a_new_instance_with_the_first_attempts_keys(
    refine: Callable[..., tuple[Any, _Run]],
) -> None:
    """A retry destroys the instance; a new one gets reset_input and the keys."""
    _, run = refine([(FAIL, 0.0)] * 3)

    assert run.n_instances == 3
    for k in (1, 2):
        # instance k is destroyed after attempt k's minimize, before the next
        # instance exists, and nothing reads it after that
        destroyed = run.log.index(("destroy", k))
        assert run.log.index(("new", k + 1)) == destroyed + 1
        assert max(i for i, e in enumerate(run.log) if e[-1] == k) == destroyed
        minimizes = [
            i
            for i, e in enumerate(run.log)
            if e[0] == "lmp" and e[1].startswith("minimize")
        ]
        assert minimizes[k - 1] < destroyed < minimizes[k]
    assert ("destroy", 3) not in run.log

    first = _sets(run, 1)
    assert [key for key, _ in first] == FIRST_ATTEMPT_KEYS
    for k in (2, 3):
        reset = run.log.index(("reset_input", k))
        assert run.log[reset - 1] == ("new", k)
        later = _sets(run, k)
        assert [key for key, _ in later] == FIRST_ATTEMPT_KEYS
        assert dict(later)["nperp"] == R_NPERP
        differs = [
            key
            for (key, a), (_, b) in zip(first, later, strict=True)
            if not np.array_equal(a, b)
        ]
        assert differs == ["zseed"]


def test_fixed_zseed_gives_each_attempt_its_own_seed(
    refine: Callable[..., tuple[Any, _Run]],
) -> None:
    """The task seed, then the task seed + 1, ... per attempt."""
    _, run = refine([(FAIL, 0.0)] * 5)
    assert _seeds(run) == [ZSEED + k for k in range(5)]


def test_zseed_zero_stays_zero_on_every_attempt(
    refine: Callable[..., tuple[Any, _Run]],
) -> None:
    """With ``zseed = 0`` pARTn seeds every attempt from the clock."""
    _, run = refine([(FAIL, 0.0)] * 5, zseed=0)
    assert _seeds(run) == [0] * 5


@pytest.mark.parametrize(
    "zseed, attempt, expected",
    [
        (ZSEED, 0, ZSEED),
        (ZSEED, 4, ZSEED + 4),
        (0, 3, 0),
        (2**31 - 1, 0, 2**31 - 1),
        (2**31 - 1, 1, 1),
        (2**31 - 2, 2, 1),
        (1, 1, 2),
        (-(2**31), 0, -(2**31)),
        (-7, 0, -7),
        (-1, 1, 2**31 - 1),
    ],
)
def test_attempt_seed_stays_in_partn_range(
    zseed: int, attempt: int, expected: int
) -> None:
    """Fixed seeds wrap into distinct values from 1 to 2**31 - 1 on retries."""
    assert _refine_attempt_zseed(zseed, attempt) == expected
    if zseed:
        retries = [_refine_attempt_zseed(zseed, k) for k in range(1, 6)]
        assert all(1 <= seed <= 2**31 - 1 for seed in retries)
        assert len(set(retries)) == len(retries)


def test_accepted_first_attempt_is_unchanged(
    refine: Callable[..., tuple[Any, _Run]],
) -> None:
    """One instance, one reset, the same commands; no destroy."""
    result, run = refine([((0, ""), 0.0)], max_attempts=5)

    assert isinstance(result, Ok)
    assert result.ok_value().E_saddle == -100.0
    assert run.n_instances == 1
    assert not any(e[0] == "destroy" for e in run.log)
    assert [key for key, _ in _sets(run, 1)] == FIRST_ATTEMPT_KEYS
    assert _seeds(run) == [ZSEED]
    assert [e[1] for e in run.log if e[0] == "lmp"] == [
        "plugin load stub-artn",
        "fix 10 all artn dmax 1",
        "min_style fire",
        "minimize 1e-6 1e-8 10000 1",
        "unfix 10",
    ]


def test_single_attempt_failure_is_unchanged(
    refine: Callable[..., tuple[Any, _Run]],
) -> None:
    """``r_max_attempts = 1``: one instance, no destroy, its error reported."""
    result, run = refine([(FAIL, 0.0)])

    assert isinstance(result, Err)
    assert result.err_value().details == (1, "stub failure 1")
    assert run.n_instances == 1
    assert not any(e[0] == "destroy" for e in run.log)


def test_final_failure_reports_the_last_attempts_error(
    refine: Callable[..., tuple[Any, _Run]],
) -> None:
    """The error read after the loop is the last attempt's, on its instance."""
    result, run = refine([(FAIL, 0.0)] * 3)

    assert isinstance(result, Err)
    assert result.err_value().details == (1, "stub failure 3")
    assert run.log[-1] == ("get_error", 3)


@pytest.mark.parametrize("driver", ["fire", "next_displ"])
def test_far_saddle_retries_and_a_later_attempt_is_accepted(
    refine: Callable[..., tuple[Any, _Run]],
    monkeypatch: pytest.MonkeyPatch,
    driver: str,
) -> None:
    """A saddle beyond ``r_delr_sad_thr`` retries on the same driver; attempt 2's saddle returns."""

    def step(lmp, artn, comm, limit):
        lmp.run.attempt += 1
        lmp.run.log.append(("step", artn.id))

    monkeypatch.setattr(_Params, "fire_mode", driver)
    monkeypatch.setattr("pykmc.engine.partn_step.run_steps", step)
    result, run = refine([((0, ""), 0.5), ((0, ""), 0.0), (FAIL, 0.0)])

    assert isinstance(result, Ok)
    assert result.ok_value().E_saddle == -99.0
    assert np.all(result.ok_value().saddle_positions == 1.0)
    assert run.n_instances == 2
    assert _seeds(run) == [ZSEED, ZSEED + 1]
    if driver == "next_displ":
        assert [e[1] for e in run.log if e[0] == "step"] == [1, 2]
        assert not any(
            e[0] == "lmp" and e[1].startswith(("minimize", "fix 10", "min_style"))
            for e in run.log
        )


def test_a_second_limit_holds_for_the_atom_that_moves_farthest(
    refine: Callable[..., tuple[Any, _Run]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``r_delr_sad_max_thr`` a wide norm accepts many small shifts, also across the boundary, and refuses one long one.

    Gap: no example sets this limit, and a wide norm alone would accept another saddle.
    """
    box = ([0.0] * 3, [10.0] * 3, 0.0, 0.0, 0.0, [1, 1, 1], 0)
    monkeypatch.setattr(_Recorder, "extract_box", lambda _: box, raising=False)
    monkeypatch.setattr(_Params, "r_delr_sad_thr", 0.8)
    monkeypatch.setattr(_Params, "r_delr_sad_max_thr", 0.4)
    start = np.zeros((9, 3))
    extract = _FakeArtn.extract

    def ended(shifts: np.ndarray) -> tuple[Any, _Run]:
        frames = dict(tau_init=start, tau_sad=(start + shifts) % 10.0)
        monkeypatch.setattr(
            _FakeArtn,
            "extract",
            lambda self, key: frames[key] if key in frames else extract(self, key),
        )
        return refine([((0, ""), float(np.linalg.norm(shifts)))])

    many = np.zeros((9, 3))
    many[:, 0] = -0.19
    result, _ = ended(many)  # a norm of 0.57 A
    assert isinstance(result, Ok)
    one = np.zeros((9, 3))
    one[4, 1] = 0.45
    result, _ = ended(one)
    assert isinstance(result, Err)
    assert result.err_value().variables["delr_sad_max"] == pytest.approx(0.45)


class _Replay:
    """One of two session ranks. The leader's broadcasts are kept for the other rank."""

    def __init__(self, rank: int, sent: list) -> None:
        self.rank, self.sent = rank, sent

    def Get_rank(self) -> int:  # noqa: N802
        return self.rank

    def Get_size(self) -> int:  # noqa: N802
        return 2

    def bcast(self, value: Any, root: int) -> Any:
        assert root == 0
        if self.rank:
            assert self.sent, "this rank would wait for ever"
            return self.sent.pop(0)
        self.sent.append(value)
        return value


@pytest.mark.parametrize("driver", ["fire", "next_displ"])
def test_an_error_of_the_leader_ends_the_refinement_on_every_rank(
    refine: Callable[..., tuple[Any, _Run]],
    monkeypatch: pytest.MonkeyPatch,
    driver: str,
) -> None:
    """If the leader cannot read pARTn's result, the other ranks raise as well and do not wait for a flag that never comes. Without a failure they return after the same attempts.

    Gap: the ranks run one after the other, so no real broadcast is made.
    """

    def step(lmp, artn, comm, limit):
        lmp.run.attempt += 1

    monkeypatch.setattr(_Params, "fire_mode", driver)
    monkeypatch.setattr(_Params, "r_delr_sad_max_thr", 0.4)
    monkeypatch.setattr("pykmc.engine.partn_step.run_steps", step)
    outcomes = [(FAIL, 0.0), ((0, ""), 0.0), (FAIL, 0.0)]

    def unread(self, artn):
        raise ValueError("no tau_init")

    monkeypatch.setattr(LammpsEngine, "_farthest_shift", unread)
    sent: list = []
    for rank in (0, 1):
        with pytest.raises(RuntimeError, match="session leader: ValueError: no tau_in"):
            refine(outcomes, comm=_Replay(rank, sent))
        assert _FakeArtn.run.attempt == 1
    assert sent == []

    monkeypatch.setattr(LammpsEngine, "_farthest_shift", lambda *_: 0.1)
    result, _ = refine(outcomes, comm=_Replay(0, sent))
    assert result.ok_value().E_saddle == -99.0
    result, run = refine(outcomes, comm=_Replay(1, sent))
    assert (result, run.attempt, sent) == (None, 1, [])


def test_a_plugin_without_the_minimizer_is_named(
    refine: Callable[..., tuple[Any, _Run]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fire/artn` stops before the first step if the loaded plugin lacks it.

    Gap: LAMMPS aborts the MPI job on an unknown min_style, without naming the plugin.
    """
    monkeypatch.setattr(_Params, "fire_mode", "fire/artn")
    monkeypatch.setattr(_Recorder, "has_style", lambda *_: False)
    with pytest.raises(RuntimeError, match="fire/artn"):
        refine([((0, ""), 0.0)])
    assert _FakeArtn.run.attempt == -1
    monkeypatch.setattr(_Recorder, "has_style", lambda *_: True)
    monkeypatch.setattr(_Params, "neighbor_skin", 0.5)
    result, run = refine([((0, ""), 0.0)])
    assert isinstance(result, Ok)
    commands = [e[1] for e in run.log if e[0] == "lmp"]
    assert {"neighbor 0.5 bin", "min_style fire/artn"} <= set(commands)
