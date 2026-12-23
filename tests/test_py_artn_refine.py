"""The Python ARTn refiner (refine_style = py_artn), without LAMMPS or pARTn.

The core's stop at the saddle and the retry loop run on the curved valley,
whose saddle for atom 0 is at the origin, 0.5 eV above the minimum at
(1, 0.5, 0). The engine operation runs on a fake worker engine, and both
callers on a recording manager.
"""

import logging
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from mpi4py import MPI

import pykmc.py_artn
from pykmc.py_artn import RefineResult, py_artn_refine, py_artn_search
from pykmc.atomic_environment import frozen_atom_indices
from pykmc.basins.basin import BasinsGenericEvents, StateData
from pykmc.config import (
    BasinConfig,
    Config,
    EventSearchConfig,
    PartnConfig,
    RegionConfig,
)
from pykmc.dimer import DimerResult, SearchStart
from pykmc.engine.py_artn_ranks import DistributedSpace
from pykmc.engine.py_artn_search import PyArtnSearchExtension, with_refiner
from pykmc.engine.dimer_search import DimerSearchExtension, _movable_mask
from pykmc.eventsearch.strategies.py_artn import (
    PyArtnStrategy,
    py_artn_refine_options,
    ignored_partn_parameters,
)
from pykmc.initializer import Initializer
from pykmc.refinement import (
    Refinement,
    py_artn_refine_result,
    draw_refine_seeds,
    submit_py_artn_refine,
)
from pykmc.result import ErrorType, EventRefinementOutput, Ok
from pykmc.rng import draw_seed
from pykmc.system import System
from tests.engine.test_py_artn_ranks_offline import ThreadComm, parallel
from tests.test_dimer import (
    NO_PBC,
    OPEN_CELL,
    VALLEY_BARRIER,
    counting,
    curved_valley,
    valley_start,
)

OPTIONS = py_artn_refine_options(PartnConfig())
MASK = np.ones(4, bool)
MINIMUM = np.array([[1.0, 0.5, 3.0 * i] for i in range(4)])


def at_saddle(offset: float = 0.0) -> np.ndarray:
    """Return the minimum with atom 0 at the valley's saddle, or ``offset`` off it."""
    x = MINIMUM.copy()
    x[0] = [offset, 0.3 * offset, 0.0]
    return x


# ---------------------------------------------------------------- the core


def test_the_core_started_at_the_saddle_stops_there() -> None:
    """Stop as pARTn's lpush_final = .false. does: the saddle, its eigenvalue, no minima."""
    surface = counting(curved_valley)
    result = py_artn_search(
        SearchStart(at_saddle(), OPEN_CELL, NO_PBC, MASK, 0),
        7,
        surface,
        stop_at_saddle=True,
        **OPTIONS,
    )

    assert result.success and result.reason is None
    np.testing.assert_allclose(result.saddle_positions, at_saddle(), atol=1e-12)
    assert result.e_saddle == pytest.approx(VALLEY_BARRIER, abs=1e-12)
    assert result.delr_sad < 1e-12
    assert result.curvature == pytest.approx(-2.0, abs=1e-3)
    assert result.min1_positions is None and result.min2_positions is None
    assert result.force_calls_saddle == result.force_calls_total == surface.count


@pytest.mark.parametrize("offset", [0.02, 0.05])
def test_the_core_started_off_the_saddle_climbs_back_and_stops(offset: float) -> None:
    """Off the saddle, it climbs back to it and stops; delr_sad is pARTn's 3N norm."""
    start = at_saddle(offset)
    result = py_artn_search(
        SearchStart(start, OPEN_CELL, NO_PBC, MASK, 0),
        7,
        curved_valley,
        stop_at_saddle=True,
        **OPTIONS,
    )

    assert result.success
    np.testing.assert_allclose(result.saddle_positions[0], [0, 0, 0], atol=5e-4)
    np.testing.assert_allclose(result.saddle_positions[1:], start[1:], atol=1e-6)
    assert result.e_saddle == pytest.approx(VALLEY_BARRIER, abs=1e-6)
    assert result.delr_sad == pytest.approx(
        np.linalg.norm(result.saddle_positions - start), rel=1e-12
    )
    assert result.min1_positions is None


def test_the_full_search_is_unchanged_and_reports_delr_sad() -> None:
    """Without the stop the search still pushes over; delr_sad is now set too."""
    options = dict(push_mode="list", push_step_size=0.3)
    x = valley_start()
    full = py_artn_search(
        SearchStart(x, OPEN_CELL, NO_PBC, MASK, 0), 5, curved_valley, **options
    )
    stopped = py_artn_search(
        SearchStart(x, OPEN_CELL, NO_PBC, MASK, 0),
        5,
        curved_valley,
        stop_at_saddle=True,
        **options,
    )

    assert full.success and full.min2_positions is not None
    assert stopped.min1_positions is None
    np.testing.assert_array_equal(stopped.saddle_positions, full.saddle_positions)
    assert stopped.force_calls_total == full.force_calls_saddle
    assert stopped.delr_sad == full.delr_sad
    assert full.delr_sad == pytest.approx(np.linalg.norm(full.saddle_positions - x))


def test_a_saddle_on_the_last_allowed_call_still_fails() -> None:
    """As pARTn's guard: call nevalf_max fails even if it finds the saddle."""
    calls = py_artn_search(
        SearchStart(at_saddle(), OPEN_CELL, NO_PBC, MASK, 0),
        7,
        curved_valley,
        stop_at_saddle=True,
        **OPTIONS,
    ).force_calls_total
    capped = py_artn_search(
        SearchStart(at_saddle(), OPEN_CELL, NO_PBC, MASK, 0),
        7,
        curved_valley,
        stop_at_saddle=True,
        **{**OPTIONS, "nevalf_max": calls},
    )

    assert capped.reason == "max_force_calls"


# ---------------------------------------------------------------- retry loop


def _scripted(outcomes: dict[int, tuple[bool, float | None, str | None]]) -> Any:
    """Return a fake core giving ``outcomes[seed]`` = (success, delr_sad, reason)."""
    seen = []

    def fake(start, seed, callback, **options):  # noqa: ANN001, ANN003, ANN202
        positions, cell, pbc, movable, central = start[:5]
        seen.append((seed, options))
        success, delr, reason = outcomes[seed]
        fields = dict.fromkeys(DimerResult._fields)
        fields.update(
            success=success,
            reason=reason,
            seed=seed,
            force_calls_saddle=10 + seed,
            force_calls_total=10 + seed,
            delr_sad=delr,
        )
        if success:
            fields.update(saddle_positions=positions + seed, e_saddle=5.0 + seed)
            fields.update(curvature=-1.0)
        return DimerResult(**fields)

    fake.seen = seen
    return fake


@pytest.mark.parametrize(
    "options, expected_ninit",
    [({}, [0, 0, 0]), ({"attempt_options": [{}, {"ninit": 2}]}, [0, 2, 0])],
    ids=["plain", "override"],
)
def test_the_retry_loop_accepts_on_attempt_k(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any], expected_ninit: list[int]
) -> None:
    """Attempts run in seed order until one is closer than delr_sad_thr."""
    fake = _scripted(
        {
            1: (False, None, "eigenvalue_lost"),
            2: (True, 0.4, None),
            3: (True, 0.1, None),
        }
    )
    monkeypatch.setattr(pykmc.py_artn, "py_artn_search", fake)
    result = py_artn_refine(
        SearchStart(MINIMUM, OPEN_CELL, NO_PBC, MASK, 0), [1, 2, 3, 4], curved_valley,
        delr_sad_thr=0.4, e_start=2.0, ninit=0, **options,
    )  # fmt: skip

    assert result.success and result.reason is None
    assert [a.seed for a in result.attempts] == [1, 2, 3]
    assert [a.reason for a in result.attempts] == ["eigenvalue_lost", None, None]
    assert result.attempts[1].delr_sad == 0.4  # at the threshold: retried
    assert result.barrier == pytest.approx(8.0 - 2.0)
    assert result.delr_sad == 0.1
    np.testing.assert_array_equal(result.saddle_positions, MINIMUM + 3)
    assert result.force_calls == 11 + 12 + 13
    assert all(opts["stop_at_saddle"] for _, opts in fake.seen)
    assert [opts["ninit"] for _, opts in fake.seen] == expected_ninit


def test_the_retry_loop_fails_after_the_last_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After r_max_attempts the last attempt's end is the failure."""
    fake = _scripted({1: (False, None, "max_force_calls"), 2: (True, 0.9, None)})
    monkeypatch.setattr(pykmc.py_artn, "py_artn_search", fake)
    far = py_artn_refine(
        SearchStart(MINIMUM, OPEN_CELL, NO_PBC, MASK, 0),
        [1, 2],
        curved_valley,
        e_start=0.0,
    )
    lost = py_artn_refine(
        SearchStart(MINIMUM, OPEN_CELL, NO_PBC, MASK, 0),
        [2, 1],
        curved_valley,
        e_start=0.0,
    )

    assert not far.success and far.reason == "far_saddle" and far.delr_sad == 0.9
    assert far.barrier is None and far.saddle_positions is None
    assert len(far.attempts) == 2
    assert lost.reason == "max_force_calls" and lost.delr_sad is None


def test_retries_draw_fresh_and_a_failed_attempt_retries_for_real() -> None:
    """A capped first attempt fails; the second, with its own seed, is accepted."""
    surface = counting(curved_valley)
    result = py_artn_refine(
        SearchStart(at_saddle(0.02), OPEN_CELL, NO_PBC, MASK, 0), [11, 12, 13], surface,
        minimum=MINIMUM, attempt_options=[{"nevalf_max": 5}], **OPTIONS,
    )  # fmt: skip

    assert result.success
    assert [(a.seed, a.reason) for a in result.attempts] == [
        (11, "max_force_calls"),
        (12, None),
    ]
    # The start energy is the callback's at the minimum, one call apart.
    assert result.e_start == pytest.approx(0.0, abs=1e-12)
    assert result.barrier == pytest.approx(VALLEY_BARRIER, abs=1e-6)
    assert (
        result.force_calls
        == surface.count
        == sum(a.force_calls for a in result.attempts) + 1
    )


@pytest.mark.parametrize(
    ("source", "value"),
    [("minimum", np.nan), ("minimum", np.inf), ("e_start", np.nan)],
    ids=["nan_at_minimum", "inf_at_minimum", "nan_given"],
)
def test_a_non_finite_start_energy_fails_the_refinement(
    source: str, value: float
) -> None:
    """A non-finite start energy fails the refinement, on every backend.

    The saddle is accepted first; the start energy, given or taken at the
    minimum, is checked before a barrier is formed.

    Gap: the search checks the energies it takes, but the start energy is
    outside it; lint runs no code and the ratchet's runs have finite energies.
    """
    surface = counting(curved_valley)

    def refusing(x: np.ndarray) -> tuple[float, np.ndarray]:
        energy, forces = surface(x)
        return (
            (value, np.full_like(forces, value))
            if np.array_equal(x, MINIMUM)
            else (energy, forces)
        )

    start = {"minimum": MINIMUM} if source == "minimum" else {"e_start": value}
    result = py_artn_refine(
        SearchStart(at_saddle(), OPEN_CELL, NO_PBC, MASK, 0), [7], refusing,
        **start, **OPTIONS,
    )  # fmt: skip

    assert (result.success, result.reason) == (False, "non_finite_force")
    assert result.barrier is None and result.e_start is None
    assert result.saddle_positions is None
    extra = 1 if source == "minimum" else 0
    assert result.force_calls == surface.count == result.attempts[0].force_calls + extra


def test_refine_arguments_are_checked() -> None:
    """Exactly one start energy source, a seed, and no more options than seeds."""
    args = (SearchStart(MINIMUM, OPEN_CELL, NO_PBC, MASK, 0),)
    with pytest.raises(ValueError, match="e_start"):
        py_artn_refine(*args, [1], curved_valley)
    with pytest.raises(ValueError, match="e_start"):
        py_artn_refine(*args, [1], curved_valley, e_start=0.0, minimum=MINIMUM)
    with pytest.raises(ValueError, match="seed"):
        py_artn_refine(*args, [], curved_valley, e_start=0.0)
    with pytest.raises(ValueError, match="seed"):
        py_artn_refine(*args, [1], curved_valley, e_start=0.0, attempt_options=[{}, {}])


def test_a_refinement_over_ranks_matches_the_serial_one() -> None:
    """With a rank-local callback, the refinement and its barrier equal one rank's."""
    start = at_saddle(0.02)
    serial = py_artn_refine(
        SearchStart(start, OPEN_CELL, NO_PBC, MASK, 0),
        [3, 4],
        curved_valley,
        minimum=MINIMUM,
        **OPTIONS,
    )

    def run(comm: ThreadComm) -> Any:
        ids = np.flatnonzero(np.arange(4) % 2 == comm.rank)
        space = DistributedSpace(comm, ids, MASK, start)

        def query(local: np.ndarray) -> tuple[float, np.ndarray]:
            energy, forces = curved_valley(local)
            return comm.allreduce(energy, MPI.SUM), forces

        local = py_artn_refine(
            SearchStart(start[ids], OPEN_CELL, NO_PBC, MASK[ids], 0), [3, 4], query,
            minimum=MINIMUM[ids], vectors=space, **OPTIONS,
        )  # fmt: skip
        return space.collect_result(local, OPEN_CELL, NO_PBC)

    combined, peer = parallel(2, run)
    assert peer is None
    assert combined.success
    for ours, theirs in zip(combined.attempts, serial.attempts, strict=True):
        assert ours[:2] == theirs[:2] and ours.force_calls == theirs.force_calls
        assert ours.delr_sad == pytest.approx(theirs.delr_sad, rel=1e-12)
    np.testing.assert_allclose(
        combined.saddle_positions, serial.saddle_positions, atol=1e-12
    )
    assert combined.barrier == pytest.approx(serial.barrier, abs=1e-12)
    assert combined.delr_sad == pytest.approx(serial.delr_sad, rel=1e-12)


# ---------------------------------------------------------------- engine operation


class FakeWorker:
    """The worker's own engine: records the pre-relaxation, never reads etotal."""

    comm = None

    def __init__(self) -> None:
        self.config = SimpleNamespace(pair_style="eam/alloy")
        self.x: np.ndarray | None = None
        self.held: list[np.ndarray] = []
        self.steps = 0
        self.lmp = SimpleNamespace(extract_global=lambda name: self.steps)

    def register(self, extension: object) -> None:
        """Accept the extension."""

    def set_positions(self, positions: np.ndarray) -> None:
        """Hold the positions."""
        self.x = np.array(positions, dtype=float)

    def minimize_freeze_core(self, core_idx: np.ndarray) -> None:
        """Record the held atoms; the valley's other atoms are already relaxed."""
        self.held.append(np.array(core_idx))
        self.steps += 7

    def get_positions(self) -> np.ndarray:
        """Return the positions held."""
        return self.x.copy()

    def get_total_energy(self, *args: Any, **kwargs: Any) -> float:
        """Fail: the refiner must not read etotal."""
        raise AssertionError("the refiner reads the potential energy, not etotal")


# The instance's potential energy: the valley plus an offset, as a total pe is.
OFFSET = -7.0


def offset_valley(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the curved valley's energy plus OFFSET, and its forces."""
    energy, forces = curved_valley(x)
    return energy + OFFSET, forces


@pytest.fixture
def operation(monkeypatch: pytest.MonkeyPatch) -> tuple[PyArtnSearchExtension, dict]:
    """Build the extension on a fake worker, its force path on the offset valley."""
    seen: dict = {}

    def search(  # noqa: ANN202
        self,  # noqa: ANN001
        core,  # noqa: ANN001
        positions,  # noqa: ANN001
        types,  # noqa: ANN001
        cell,  # noqa: ANN001
        pbc,  # noqa: ANN001
        movable,  # noqa: ANN001
        central,  # noqa: ANN001
        seed,  # noqa: ANN001
        options,  # noqa: ANN001
    ):
        seen.update(start=positions, options=dict(options), central=central)
        core_options = {
            k: v
            for k, v in options.items()
            if k not in ("reuse_neighbor_list", "eam_force_crop")
        }
        mask = _movable_mask(movable, len(positions))
        return core(
            SearchStart(positions, cell, pbc, mask, central),
            seed,
            offset_valley,
            **core_options,
        )

    monkeypatch.setattr(PyArtnSearchExtension, "_search", search)
    monkeypatch.setattr(
        PyArtnSearchExtension, "_instance_masses", lambda self: np.ones(4)
    )
    return PyArtnSearchExtension(FakeWorker()), seen


@pytest.mark.parametrize("relax_radius", [None, 4.0])
def test_the_operation_returns_the_barrier_itself(
    operation: tuple[PyArtnSearchExtension, dict], relax_radius: float | None
) -> None:
    """Saddle energy minus the minimum's potential energy, with or without the AV."""
    extension, seen = operation
    result = extension.py_artn_refine(
        MINIMUM, ["Fe"] * 4, OPEN_CELL, NO_PBC, np.arange(4), 0,
        saddle_idx=[0], saddle_positions=np.zeros((1, 3)), seeds=[5, 6],
        delr_sad_thr=0.4, relax_radius=relax_radius, options=OPTIONS,
    )  # fmt: skip

    assert result.success and result.prerelax_iterations == 7
    assert result.e_start == pytest.approx(OFFSET, abs=1e-12)
    assert result.e_saddle == pytest.approx(OFFSET + VALLEY_BARRIER, abs=1e-12)
    assert result.barrier == pytest.approx(VALLEY_BARRIER, abs=1e-12)
    # The core starts from the pre-relaxed positions, rcut atoms at the saddle.
    np.testing.assert_array_equal(seen["start"], at_saddle())
    assert seen["options"]["reuse_neighbor_list"] is True
    held = extension.engine.held[0]
    if relax_radius is None:
        np.testing.assert_array_equal(held, [0])  # minimize_freeze_core(saddle_idx)
    else:
        np.testing.assert_array_equal(held, [0, 2, 3])  # and the atoms beyond rmov


def test_extra_start_positions_do_not_change_the_core_or_energy(
    operation: tuple[PyArtnSearchExtension, dict],
) -> None:
    """Pass free starting coordinates to the worker without changing the pre-relaxation constraint.

    Gap: A barrier alone does not reveal a changed pre-relaxation mask.
    """
    extension, seen = operation
    expected = at_saddle()
    expected[1, 1] += 0.03
    minimum = MINIMUM.copy()
    result = extension.py_artn_refine(
        minimum, ["Fe"] * 4, OPEN_CELL, NO_PBC, np.arange(4), 0,
        saddle_idx=[0], saddle_positions=np.zeros((1, 3)), seeds=[5, 6],
        delr_sad_thr=0.4, relax_radius=4., options=OPTIONS,
        outer_start=(np.array([1]), expected[1:2].copy()),
    )  # fmt: skip
    np.testing.assert_allclose(seen["start"], expected, atol=1e-6)
    np.testing.assert_array_equal(extension.engine.held[0], [0, 2, 3])
    np.testing.assert_array_equal(minimum, MINIMUM)
    assert result.success and result.e_start == pytest.approx(OFFSET)
    assert result.barrier == pytest.approx(VALLEY_BARRIER)


@pytest.mark.parametrize(
    ("ids", "xyz"),
    [
        ([0], [[1.0, 0, 0]]),
        ([2], [[1.0, 0, 0]]),
        ([1], [[1.0, np.nan, 0]]),
        ([-1], [[1.0, 0, 0]]),
        ([4], [[1.0, 0, 0]]),
        ([1], [[1.0, 0]]),
        ([1, 1], [[1.0, 0, 0], [1.0, 0, 0]]),
        ([1.5], [[1.0, 0, 0]]),
    ],
)
def test_outer_start_rejects_held_or_invalid_positions(
    operation: tuple[PyArtnSearchExtension, dict],
    ids: list,
    xyz: list,
) -> None:
    """All coordinates must belong to distinct, movable exterior atoms.

    Gap: Valid inputs never exercise malformed or overlapping exterior indices.
    """
    extension, _ = operation
    with pytest.raises(ValueError, match="outer_start"):
        extension.py_artn_refine(
            MINIMUM, ["Fe"] * 4, OPEN_CELL, NO_PBC, np.arange(4), 0,
            saddle_idx=[0], saddle_positions=np.zeros((1, 3)), seeds=[5, 6],
            delr_sad_thr=0.4, relax_radius=4., options=OPTIONS,
            outer_start=(np.asarray(ids), np.asarray(xyz)),
        )  # fmt: skip
    assert extension.engine.held == []


class RankInstance:
    """A distributed LAMMPS instance on the curved valley, rows split over ranks."""

    def __init__(self, config: Any, comm: ThreadComm, engine_id: str, **_: Any) -> None:
        self.comm, self.lmp, self.numpy = comm, self, self

    def start(self) -> None:
        """Start nothing."""

    initialize_parameters = initialize_potential = close = start

    def initialize_system(
        self, types: Any, x: np.ndarray, *args: Any, **kw: Any
    ) -> None:
        """Keep every size-th row, from this rank's."""
        self.ids = np.arange(self.comm.rank, len(x), self.comm.Get_size())
        self.x, self.n = x[self.ids].copy(), len(x)

    def get_natoms(self) -> int:
        """Return the atom count."""
        return self.n

    def extract_global(self, key: str) -> int:
        """Return the local atom count."""
        return len(self.ids)

    def extract_atom(self, key: str) -> np.ndarray:
        """Return a per-atom array of this rank's rows."""
        return dict(
            id=self.ids + 1,
            x=self.x,
            f=curved_valley(self.x)[1],
            type=np.ones(len(self.ids), int),
            mass=np.array([0.0, 1.0]),
        )[key]

    def command(self, cmd: str) -> None:
        """Accept a run or an atom migration."""
        assert cmd in ("run 0 post no", "displace_atoms all move 0 0 0 units box")

    def get_thermo(self, key: str) -> float:
        """Return the potential energy summed over ranks."""
        return self.comm.allreduce(curved_valley(self.x)[0], MPI.SUM)

    @staticmethod
    def _positions_to_lammps(x: np.ndarray) -> np.ndarray:
        return x

    _positions_from_lammps = _positions_to_lammps


class RankWorker(FakeWorker):
    """The worker's own engine on one rank of a multi-rank worker."""

    def __init__(self, comm: ThreadComm) -> None:
        super().__init__()
        self.comm, self.engine_id = comm, 0
        self.config = SimpleNamespace(pair_style="eam/fs")

    def get_positions(self) -> np.ndarray | None:
        """Return the positions on rank 0 only, as LAMMPS's gather does."""
        return self.x.copy() if self.comm.rank == 0 else None


def test_a_multi_rank_worker_refines_as_one_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rank driver runs the refiner: same attempts, saddle and barrier."""
    import sys

    monkeypatch.setitem(
        sys.modules, "pykmc.engine.lammps", SimpleNamespace(LammpsEngine=RankInstance)
    )
    monkeypatch.setattr(
        PyArtnSearchExtension, "_instance_masses", lambda self: np.ones(4)
    )
    request = dict(
        positions=MINIMUM, types=["Fe"] * 4, cell=OPEN_CELL, pbc=NO_PBC,
        movable=np.arange(4), central_atom=0, saddle_idx=[0],
        saddle_positions=[[0.02, 0.006, 0.0]], seeds=[3, 4], delr_sad_thr=0.4,
        options={**OPTIONS, "reuse_neighbor_list": False},
    )  # fmt: skip

    def invoke(comm: ThreadComm) -> Any:
        return PyArtnSearchExtension(RankWorker(comm)).py_artn_refine(**request)

    leader, *others = parallel(3, invoke)
    serial = py_artn_refine(
        SearchStart(at_saddle(0.02), OPEN_CELL, NO_PBC, MASK, 0), [3, 4], curved_valley,
        minimum=MINIMUM, masses=np.ones(4), **OPTIONS,
    )  # fmt: skip

    assert others == [None, None]
    assert leader.success and leader.prerelax_iterations == 7
    assert [a[:2] for a in leader.attempts] == [a[:2] for a in serial.attempts]
    assert leader.force_calls == serial.force_calls
    np.testing.assert_allclose(
        leader.saddle_positions, serial.saddle_positions, atol=1e-12
    )
    assert leader.barrier == pytest.approx(serial.barrier, abs=1e-12)
    with pytest.raises(ValueError, match="single-rank"):
        parallel(
            2,
            lambda comm: PyArtnSearchExtension(RankWorker(comm)).py_artn_refine(
                **{
                    **request,
                    "options": {**request["options"], "attempt_options": [{}]},
                }
            ),
        )


# ---------------------------------------------------------------- the switch


def test_refine_style_defaults_to_partn_and_takes_py_artn() -> None:
    """[EventSearch] refine_style: partn by default, py_artn by choice, nothing else."""
    assert EventSearchConfig(style="py_artn", nsearch=1).refine_style == "partn"
    assert (
        EventSearchConfig(style="dimer", nsearch=1, refine_style="py_artn").refine_style
        == "py_artn"
    )
    with pytest.raises(ValueError):
        EventSearchConfig(style="partn", nsearch=1, refine_style="dimer")


def test_refine_style_py_artn_takes_either_force_path(tmp_path: Path) -> None:
    """refine_style reads from the input; with the AV on, full and av both load."""
    text = (Path(__file__).parent / "data" / "input.in").read_text()
    text = text.replace("emin_event = 0.0", "emin_event = 0.0\nrefine_style = py_artn")
    path = tmp_path / "input.in"
    for forces in ("full", "av"):
        av = f"active_volume = True\nrmov = 6.0\nrbuff = 4.0\npy_artn_forces = {forces}"
        path.write_text(text.replace("nsearch = 10", f"nsearch = 10\n{av}"))
        config = Config.from_ini_file(str(path))
        assert config.eventsearch.refine_style == "py_artn"
        assert config.eventsearch.style == "partn"
        assert config.eventsearch.py_artn_forces == forces


_GPU_ARGS = "-k on g 1 -sf kk"


def _gpu_refine_input(
    tmp_path: Path,
    lammps_options: str,
    *,
    active: bool = True,
    refine_style: str | None = None,
    py_artn_forces: str | None = None,
    min_style: str = "cg",
) -> Config:
    """Read an ARTn input with the given LAMMPS instance and refinement settings."""
    text = (Path(__file__).parent / "data" / "input.in").read_text()
    text = text.replace("min_style = cg", f"min_style = {min_style}")
    text = text.replace(
        "pair_style = eam/alloy", f"{lammps_options}\npair_style = eam/alloy"
    )
    text = text.replace("style = partn", "style = py_artn")
    if refine_style is not None:
        text = text.replace(
            "nsearch = 10", f"nsearch = 10\nrefine_style = {refine_style}"
        )
    av = f"active_volume = {active}\nrmov = 6\nrbuff = 4"
    if py_artn_forces is not None:
        av += f"\npy_artn_forces = {py_artn_forces}"
    text = text.replace("nsearch = 10", f"nsearch = 10\n{av}")
    path = tmp_path / "gpu_refinement.in"
    path.write_text(text)
    return Config.from_ini_file(str(path))


@pytest.mark.parametrize(
    ("lammps_options", "settings", "expected"),
    [
        (f"search_cmdargs = {_GPU_ARGS}", {}, "py_artn"),
        ("cmdargs = -kokkos yes gpus 2 -suffix kk", {}, "py_artn"),
        ("library = mtpkk", {}, "partn"),
        ("search_cmdargs = -k on t 4 -sf kk", {}, "partn"),
        (f"group_cmdargs = {_GPU_ARGS}", {}, "partn"),
        (f"search_cmdargs = {_GPU_ARGS}", {"active": False}, "partn"),
        (f"cmdargs = {_GPU_ARGS}\nsearch_cmdargs = -k off", {}, "partn"),
        ("search_cmdargs = -k on g 1 -sf hybrid kk omp", {}, "py_artn"),
        ("search_cmdargs = -k on g 1 -pk kokkos neigh half", {}, "partn"),
        (f"search_cmdargs = {_GPU_ARGS} -sf omp", {}, "partn"),
        (f"search_cmdargs = {_GPU_ARGS}", {"min_style": "fire"}, "partn"),
        (
            f"search_cmdargs = {_GPU_ARGS}",
            {"min_style": "fire", "refine_style": "py_artn"},
            "py_artn",
        ),
        (f"search_cmdargs = {_GPU_ARGS}", {"refine_style": "partn"}, "partn"),
    ],
    ids=[
        "search-gpu",
        "global-gpu",
        "library-only",
        "cpu-kokkos",
        "group-only",
        "av-off",
        "search-disables-gpu",
        "hybrid-kk",
        "no-kk-suffix",
        "last-suffix-not-kk",
        "fire-default",
        "fire-explicit-py-artn",
        "explicit-partn",
    ],
)
def test_refinement_default_uses_the_active_volume_search_gpu(
    tmp_path: Path, lammps_options: str, settings: dict, expected: str
) -> None:
    """Honor explicit refiners and fall back when Kokkos cannot pre-relax."""
    config = _gpu_refine_input(tmp_path, lammps_options, **settings)
    assert config.eventsearch.refine_style == expected
    if settings.get("min_style") == "fire" and expected == "py_artn":
        assert config.py_artn_force_region == "full"


@pytest.mark.parametrize(
    ("lammps_options", "min_style"),
    [
        (f"search_cmdargs = {_GPU_ARGS}", "fire"),
        ("search_cmdargs = -k on g 1", "cg"),
        ("search_cmdargs = -k on t 4", "cg"),
    ],
    ids=["gpu-fire", "gpu-no-suffix", "cpu-kokkos-no-suffix"],
)
def test_explicit_av_refinement_needs_a_kokkos_minimizer(
    tmp_path: Path, lammps_options: str, min_style: str
) -> None:
    with pytest.raises(ValueError, match="min_style"):
        _gpu_refine_input(
            tmp_path,
            lammps_options,
            refine_style="py_artn",
            py_artn_forces="av",
            min_style=min_style,
        )


def test_the_gpu_default_survives_a_dump_and_reload(tmp_path: Path) -> None:
    config = _gpu_refine_input(tmp_path, f"search_cmdargs = {_GPU_ARGS}")
    reloaded = Config.model_validate(config.model_dump())
    for c in (config, reloaded):
        assert c.eventsearch.refine_style == "py_artn"
        assert c.eventsearch.py_artn_forces is None
        assert c.py_artn_force_region == "av"


def test_the_log_says_why_a_gpu_input_keeps_partn(tmp_path: Path) -> None:
    lines: list[str] = []
    for min_style in ("fire", "cg"):
        config = _gpu_refine_input(
            tmp_path, f"search_cmdargs = {_GPU_ARGS}", min_style=min_style
        )
        kmc = SimpleNamespace(
            config=config,
            loggers=SimpleNamespace(info=lambda name, line: lines.append(line)),
        )
        Initializer(kmc).log_refine_region()
    # style = py_artn: the search's region is logged too.
    assert len(lines) == 3
    assert lines[0] == "Python ARTn force region = full"
    assert "min_style = fire), so pARTn refines" in lines[1]
    assert lines[2] == "Python ARTn force region = av"


@pytest.mark.parametrize(
    ("refine_style", "py_artn_forces", "search_radii", "refine_radii"),
    [
        (None, None, (6, 4), (6, 4)),
        ("py_artn", None, (6, 4), (6, 4)),
        (None, "av", (6, 4), (6, 4)),
        (None, "full", None, None),
        ("py_artn", "av", (6, 4), (6, 4)),
        ("py_artn", "full", None, None),
    ],
)
def test_gpu_default_and_explicit_force_regions_reach_the_worker(
    tmp_path: Path,
    refine_style: str | None,
    py_artn_forces: str | None,
    search_radii: tuple[int, int] | None,
    refine_radii: tuple[int, int] | None,
) -> None:
    config = _gpu_refine_input(
        tmp_path,
        f"search_cmdargs = {_GPU_ARGS}",
        refine_style=refine_style,
        py_artn_forces=py_artn_forces,
    )
    assert config.eventsearch.refine_style == "py_artn"
    assert PyArtnStrategy(config).options.get("av_radii") == search_radii

    manager = RecordingManager()
    system = _system()
    submit_py_artn_refine(
        manager,
        config,
        np.random.default_rng(9),
        0,
        system.positions,
        system.cell,
        system.types,
        system.pbc,
        NEIGHBORS,
        SADDLE,
    ).result()
    ((op, sent),) = manager.calls
    assert op == "py_artn_refine"
    assert sent["options"].get("av_radii") == refine_radii
    assert sent["relax_radius"] == (None if refine_radii else 6)


@pytest.mark.parametrize(
    ("py_artn_forces", "hold"), [("av", False), ("av", True), ("full", True)]
)
def test_av_refinement_carries_the_frozen_atoms(
    py_artn_forces: str, hold: bool
) -> None:
    """[frozen_atoms] and a held buffer leave the movable set, and go with the active volume."""
    config = _config("py_artn", active_volume=True, py_artn_forces=py_artn_forces)
    config.frozen_atoms = RegionConfig(indices=[1, 4])
    config.eventsearch.py_artn_hold_buffer = hold
    manager = RecordingManager()
    submit_py_artn_refine(
        manager,
        config,
        np.random.default_rng(9),
        0,
        POSITIONS,
        CELL,
        np.array(["Ni"] * len(POSITIONS)),
        [True] * 3,
        NEIGHBORS,
        SADDLE,
    ).result()

    ((_, sent),) = manager.calls
    np.testing.assert_array_equal(sent["movable"], [0, 2, 3])
    if py_artn_forces == "av":
        np.testing.assert_array_equal(sent["options"]["av_frozen"], [1, 4])
    else:
        assert "av_frozen" not in sent["options"]
    assert sent["options"].get("av_hold_buffer", False) == (
        hold and py_artn_forces == "av"
    )


def test_the_py_artn_extension_is_loaded_for_any_search_style() -> None:
    """refine_style = py_artn adds the Python ARTn extension, in place of the dimer's."""
    assert with_refiner([], "partn") == []
    assert with_refiner([DimerSearchExtension], "partn") == [DimerSearchExtension]
    assert with_refiner([], "py_artn") == [PyArtnSearchExtension]
    assert with_refiner([DimerSearchExtension], "py_artn") == [PyArtnSearchExtension]
    assert with_refiner([PyArtnSearchExtension], "py_artn") == [PyArtnSearchExtension]


def test_r_parameters_reach_the_core_under_its_names() -> None:
    """Every r_* field partn_refine passes to pARTn maps to the core's keyword."""
    partn = PartnConfig(
        r_push_mode="rad", r_push_dist_thr=2.5, r_nperp=None, r_nevalf_max=77
    )
    options = py_artn_refine_options(partn)

    assert options["push_mode"] == "rad" and options["push_dist_thr"] == 2.5
    assert options["nperp"] is None and options["nevalf_max"] == 77
    assert options["dmax"] == partn.r_dmax and options["forc_thr"] == partn.r_forc_thr
    assert "convergence_property" not in options and "push_over" not in options
    py_artn_search(
        SearchStart(at_saddle(), OPEN_CELL, NO_PBC, MASK, 0),
        1,
        curved_valley,
        stop_at_saddle=True,
        **options,
    )


# ---------------------------------------------------------------- seeds


def test_refinement_seeds_are_one_task_seed_and_its_retries() -> None:
    """One task seed from the step's generator, as a pARTn zseed, then one more per retry."""
    config = _config("py_artn", False)
    seeds = draw_refine_seeds(np.random.default_rng([42, 3]), config)
    task = draw_seed(np.random.default_rng([42, 3]))
    assert 1 <= task < 2**30
    assert seeds == [task + n for n in range(config.partn.r_max_attempts)]


# ---------------------------------------------------------------- callers


class RecordingManager:
    """Records each operation submitted and answers with a prepared result."""

    def __init__(self, workers: int = 1) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.workers = workers

    def _answer(self, op: str, kwargs: dict) -> Future:
        self.calls.append((op, kwargs))
        future: Future = Future()
        if op == "py_artn_refine":
            future.set_result(
                RefineResult(
                    success=True, reason=None, saddle_positions=np.array(kwargs["positions"]),
                    e_saddle=-99.4, e_start=-100.0, barrier=0.6, curvature=-1.0,
                    delr_sad=0.01, attempts=(), force_calls=3,
                )
            )  # fmt: skip
        elif op == "get_total_energy":
            future.set_result(-100.0)
        else:
            future.set_result(
                Ok(
                    EventRefinementOutput(
                        central_atom_index=kwargs["central_atom_idx"],
                        saddle_positions=np.array(kwargs["positions"]),
                        E_saddle=-99.4,
                        refined="T",
                    )
                )
            )
        return future

    def __getattr__(self, op: str) -> Any:
        """Submit any operation by name, as the manager does."""
        return lambda **kwargs: self._answer(op, kwargs)


CELL = np.diag([10.0, 10.0, 10.0])
POSITIONS = np.array(
    [
        [5.0, 5.0, 5.0],
        [6.2, 5.0, 5.0],
        [5.0, 6.2, 5.0],
        [5.0, 5.0, 6.2],
        [1.0, 1.0, 1.0],
    ]
)
NEIGHBORS = np.array([0, 1, 2, 3])
SADDLE = POSITIONS[NEIGHBORS] + [[0.6, 0.0, 0.0], [-0.1, 0, 0], [0, 0, 0], [0, 0, 0]]


def _config(
    refine_style: str,
    active_volume: bool,
    py_artn_forces: str = "full",
    frozen: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        py_artn_force_region=py_artn_forces,
        atomicenvironment=SimpleNamespace(atom_coloring_mode="full"),
        eventsearch=SimpleNamespace(
            refined_energy_thr=0.05,
            refine_style=refine_style,
            active_volume=active_volume,
            rmov=3.0,
            rbuff=3.0,
            py_artn_hold_buffer=False,
        ),
        psr=SimpleNamespace(style="ira", matching_score_thr=0.1),
        ira=None,
        partn=PartnConfig(),
        frozen_atoms=None if frozen is None else RegionConfig(indices=frozen),
        reconstruction=SimpleNamespace(saddle_disp_thr=0.001),
    )


class IdentityPSR:
    """A registration that matches the event to the site as it is."""

    @staticmethod
    def create(style: str, config: Any) -> "IdentityPSR":
        """Build one, whatever the style."""
        return IdentityPSR()

    def match_and_check(self, *args: Any, **kwargs: Any) -> Ok:
        """Match with no rotation, translation or permutation."""
        return Ok(
            SimpleNamespace(
                rotation_matrix=np.eye(3),
                translation_matrix=np.zeros(3),
                permutation_matrix=np.arange(len(NEIGHBORS)),
            )
        )


def _event() -> pd.Series:
    initial = POSITIONS[NEIGHBORS]
    return pd.Series(
        {
            "event_id": "e",
            "idx_ref": 3,
            "initial_positions": initial,
            "saddle_positions": SADDLE.copy(),
            "final_positions": initial
            + [[1.2, 0, 0], [-0.15, 0, 0], [0, 0, 0], [0, 0, 0]],
            "types": ["Fe"] * 4,
            "sym_matrix": [np.eye(3)],
            "sym_perm": [np.arange(4)],
            "energy_barrier": 0.6,
            "move_atom_idx": 0,
            "k_pref": 1e13,
            "k": 1.0,
        }
    )


def _system() -> System:
    return System(
        positions=POSITIONS.copy(),
        types=["Fe"] * 5,
        cell=CELL,
        pbc=np.array([True, True, True]),
        index=np.arange(5),
    )


def _refinement_call(  # noqa: ANN202
    refine_style: str,
    active_volume: bool,
    monkeypatch,  # noqa: ANN001
    py_artn_forces: str = "full",
    frozen: list[int] | None = None,
):
    monkeypatch.setattr("pykmc.refinement.PointSetRegistration", IdentityPSR)
    manager = RecordingManager()
    neighbors = SimpleNamespace(get_neighbors=lambda kind, atom: NEIGHBORS.copy())
    refinement = Refinement(
        _config(refine_style, active_volume, py_artn_forces, frozen),
        SimpleNamespace(info=lambda *a: None, progress_bar=lambda *a: None),
        _system(),
        neighbors,
        SimpleNamespace(get_atoms_with_id=lambda event_id: [0]),
        manager,
        rng=np.random.default_rng(9),
    )
    refinement.get_total_refinements_todo = lambda df: (1, 1.0)
    refinement.get_rate_thr_refine = lambda df, k: 0.0
    refinement.execute(pd.DataFrame([_event()]), -100.0)
    return manager.calls, refinement.results


@pytest.mark.parametrize(
    ("active_volume", "py_artn_forces"),
    [(False, "full"), (True, "full"), (True, "av")],
    ids=["av-off", "av-full", "av-region"],
)
def test_refinement_routes_by_refine_style(
    monkeypatch,  # noqa: ANN001
    active_volume: bool,
    py_artn_forces: str,
) -> None:
    """refine_style = py_artn sends py_artn_refine the minimum and the rcut saddle."""
    calls, results = _refinement_call(
        "py_artn", active_volume, monkeypatch, py_artn_forces
    )

    assert [op for op, _ in calls] == ["py_artn_refine"]
    sent = calls[0][1]
    np.testing.assert_array_equal(sent["positions"], POSITIONS)  # the minimum
    np.testing.assert_array_equal(sent["saddle_idx"], NEIGHBORS)
    np.testing.assert_allclose(sent["saddle_positions"], SADDLE)
    assert sent["central_atom"] == 0 and sent["delr_sad_thr"] == 0.4
    task = draw_seed(np.random.default_rng(9))
    assert sent["seeds"] == [task + n for n in range(5)]
    if py_artn_forces == "av":
        # The AV's own pre-relaxation holds its buffer; no radius is sent.
        assert sent["options"] == {**OPTIONS, "av_radii": (3.0, 3.0)}
        assert sent["relax_radius"] is None
    else:
        assert sent["options"] == OPTIONS
    if active_volume:
        if py_artn_forces == "full":
            assert sent["relax_radius"] == 3.0
        np.testing.assert_array_equal(sent["movable"], [0, 1, 2, 3])  # within rmov
    else:
        assert sent["relax_radius"] is None
        np.testing.assert_array_equal(sent["movable"], np.arange(5))
    # The refiner's barrier is used as it is, total energy or not.
    assert results[0].ok_value().dE_forward == pytest.approx(0.6)


def test_refine_style_partn_keeps_the_partn_call(monkeypatch) -> None:  # noqa: ANN001
    """The default route: partn_refine with the saddle system and a task seed of the step."""
    calls, results = _refinement_call("partn", False, monkeypatch)

    assert [op for op, _ in calls] == ["partn_refine"]
    sent = calls[0][1]
    assert set(sent) == {
        "config",
        "central_atom_idx",
        "positions",
        "types",
        "saddle_idx",
        "zseed",
    }
    assert sent["zseed"] == draw_seed(np.random.default_rng(9))
    expected = POSITIONS.copy()
    expected[NEIGHBORS] = SADDLE
    np.testing.assert_allclose(sent["positions"], expected)
    assert results[0].ok_value().dE_forward == pytest.approx(-99.4 + 100.0)


@pytest.mark.parametrize("frozen", [None, [1]], ids=["no-frozen", "frozen"])
def test_the_basin_maps_the_event_as_refinement_does(
    monkeypatch,  # noqa: ANN001
    frozen: list[int] | None,
) -> None:
    """basin.py sends the refiner, and builds the next state from, what refinement.py uses.

    With [frozen_atoms], the frozen rcut atoms stay where they are in the saddle
    and in the final positions on both paths (issue 197).
    Gap: no ratchet entry runs a basin with [frozen_atoms].
    """
    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", IdentityPSR)
    from_refinement, refined = _refinement_call(
        "py_artn", False, monkeypatch, frozen=frozen
    )

    config = _config("py_artn", False, frozen=frozen)
    config.rateconstant = None
    config.atomicenvironment.style = "cna"
    config.basin = BasinConfig(style="global")
    manager = RecordingManager()
    # The state minimization leaves the positions it is given.
    manager.group_minimize_with_results = lambda config, positions, types=None: (
        positions,
        -100.0,
    )
    rates = SimpleNamespace(
        compute=lambda requests: [Ok(SimpleNamespace(k=2.0)) for _ in requests]
    )
    basin = BasinsGenericEvents(
        config, SimpleNamespace(table=pd.DataFrame([_event()])), set(), manager,
        rate_constant=rates, rng=np.random.default_rng(9),
    )  # fmt: skip
    basin._initialize(_system())
    neighbors = SimpleNamespace(get_neighbors=lambda kind, atom: NEIGHBORS.copy())
    basin.states = {
        0: StateData(_system(), environment=object(), neighbors_list=neighbors)
    }
    basin.connectivity_table = SimpleNamespace(
        df=pd.DataFrame(
            [
                dict(
                    transient=False, state=0, state_connexion=1, event_connexion=3,
                    central_atom=0, sym=0, dE_forward=np.nan, k_forward=np.nan,
                )
            ]
        )
    )  # fmt: skip

    assert basin.refine_absorbing(None).is_ok()
    refine_calls = [kw for op, kw in manager.calls if op == "py_artn_refine"]
    assert len(refine_calls) == 1
    sent, expected = refine_calls[0], from_refinement[0][1]
    assert sent.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(sent[key], value, err_msg=key)
        else:
            assert sent[key] == value, key
    # The barrier is the refiner's, not minus the state's energy.
    assert basin.connectivity_table.df.loc[0, "dE_forward"] == pytest.approx(0.6)

    # The next basin state is built at the final positions refinement executes toward.
    # refine_absorbing released the state's neighbour list and environment
    basin.states[0] = StateData(
        _system(), environment=object(), neighbors_list=neighbors
    )
    state = basin.system_from_state(0, 3, 0, 0).ok_value()
    np.testing.assert_allclose(
        state.positions[NEIGHBORS], refined[0].ok_value().min2_positions
    )
    if frozen is None:  # every rcut atom at the mapped reference final positions
        np.testing.assert_allclose(
            state.positions[NEIGHBORS], _event()["final_positions"]
        )
    else:  # no frozen atom moves, in the refined saddle or in the state
        moved_saddle = np.linalg.norm(
            sent["saddle_positions"][np.isin(NEIGHBORS, frozen)] - POSITIONS[frozen],
            axis=1,
        )
        moved_state = np.linalg.norm(
            state.positions[frozen] - POSITIONS[frozen], axis=1
        )
        assert moved_saddle.max() <= 1e-6 and moved_state.max() <= 1e-6


@pytest.mark.parametrize(
    ("style", "refine_style", "active_volume"),
    [
        ("global", "partn", False),
        ("global/reconstruction", "py_artn", False),
        ("global", "partn", True),
    ],
    ids=["global+partn", "reconstruction+py_artn", "global+partn-av"],
)
def test_a_basin_never_moves_an_atom_frozen_by_type(
    monkeypatch,  # noqa: ANN001
    style: str,
    refine_style: str,
    active_volume: bool,
) -> None:
    """With [frozen_atoms] by type, a basin state and every exit refiner leave the frozen atom where it is, and the engine can select it.

    The event moves atom 0 by +0.4 A along x (+0.2 at the saddle). It would
    move the Ni atom 1 the same way, and its stored start has the Ni 0.04 A
    off, but Ni is frozen.
    Gap: no ratchet entry runs a basin (issue 202).
    """
    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", IdentityPSR)
    config = _config(refine_style, active_volume)
    config.frozen_atoms = RegionConfig(types=["Ni"])
    config.rateconstant = None
    config.atomicenvironment.style = "cna"
    config.basin = BasinConfig(style=style)
    config.reconstruction.push_fraction = 1.0  # the stand-in minimizer does not relax
    types = ["Fe", "Ni", "Fe", "Fe", "Fe"]
    cell = _system()
    cell.types = types
    initial = POSITIONS[NEIGHBORS] + [[0, 0, 0], [0, 0, 0.04], [0, 0, 0], [0, 0, 0]]
    move = np.array([[0.4, 0, 0], [0.4, 0, 0], [0, 0, 0], [0, 0, 0]])
    event = _event()
    event["initial_positions"] = initial
    event["saddle_positions"] = initial + 0.5 * move
    event["final_positions"] = initial + move
    event["types"] = types[:4]
    saddle, final = POSITIONS.copy(), POSITIONS.copy()
    saddle[0, 0] += 0.2
    final[0, 0] += 0.4

    submitted = []

    def minimize(config: Any, positions: np.ndarray, types: Any = None) -> tuple:
        submitted.append((positions.copy(), types))
        return positions, -100.0

    manager = RecordingManager()
    manager.group_minimize_with_results = minimize
    rates = SimpleNamespace(
        compute=lambda requests: [Ok(SimpleNamespace(k=2.0)) for _ in requests]
    )
    basin = BasinsGenericEvents(
        config, SimpleNamespace(table=pd.DataFrame([event])), set(), manager,
        rate_constant=rates, rng=np.random.default_rng(9),
    )  # fmt: skip
    basin._initialize(cell)
    neighbors = SimpleNamespace(get_neighbors=lambda kind, atom: NEIGHBORS.copy())
    basin.states = {0: StateData(cell, environment=object(), neighbors_list=neighbors)}

    state = basin.system_from_state(0, 3, 0, 0).ok_value()
    np.testing.assert_allclose(state.positions, final, rtol=0, atol=1e-6)

    basin.connectivity_table = SimpleNamespace(
        df=pd.DataFrame(
            [
                dict(
                    transient=False, state=0, state_connexion=1, event_connexion=3,
                    central_atom=0, sym=0, dE_forward=np.nan, k_forward=np.nan,
                )
            ]
        )
    )  # fmt: skip
    basin.states[0] = StateData(cell, environment=object(), neighbors_list=neighbors)
    assert basin.refine_absorbing(None).is_ok()
    (sent,) = [kw for op, kw in manager.calls if op.endswith("_refine")]
    if "saddle_positions" in sent:  # the refiner gets the minimum and the shell
        np.testing.assert_allclose(sent["positions"], POSITIONS, rtol=0, atol=1e-6)
        np.testing.assert_allclose(
            sent["saddle_positions"], saddle[NEIGHBORS], rtol=0, atol=1e-6
        )
    else:  # the refiner gets the cell at the saddle
        np.testing.assert_allclose(sent["positions"], saddle, rtol=0, atol=1e-6)
    submitted.append((sent["positions"], sent.get("types")))

    # Whatever the engine is handed, it can select the Ni, and the Ni is where it was
    assert len(submitted) >= 2
    for positions, handed_types in submitted:
        np.testing.assert_array_equal(
            frozen_atom_indices(config.frozen_atoms, positions, handed_types), [1]
        )
        np.testing.assert_allclose(positions[1], POSITIONS[1], rtol=0, atol=1e-6)


def test_seeds_do_not_depend_on_the_workers() -> None:
    """Seeds are drawn at submit, in submit order, whatever runs the jobs."""
    sent = []
    for workers in (1, 4):
        manager = RecordingManager(workers)
        stream = np.random.default_rng(5)
        for atom in (0, 1, 2):
            submit_py_artn_refine(
                manager, _config("py_artn", False), stream, atom, POSITIONS, CELL,
                ["Fe"] * 5, True, NEIGHBORS, SADDLE,
            )  # fmt: skip
        sent.append([kw["seeds"] for _, kw in manager.calls])
    assert sent[0] == sent[1]
    assert len({seed for seeds in sent[0] for seed in seeds}) == 15


# ---------------------------------------------------------------- logging


def test_ignored_settings_are_only_the_unsupported_modes() -> None:
    """Report only the unsupported neigen settings, per Python ARTn stage."""
    for settings in (
        {},
        dict(push_dist_thr=4.0, push_step_size=0.3, eigval_thr=-0.5, nnewchance=3),
        dict(nsmooth=0, nperp=None, nperp_limitation=None),
        dict(nsmooth=0, nperp=-1, nperp_limitation=[-1]),
    ):
        assert ignored_partn_parameters(PartnConfig(**settings)) == {}
    partn = PartnConfig(neigen=2, r_neigen=3)
    assert set(ignored_partn_parameters(partn, "py_artn", "partn")) == {"neigen"}
    assert set(ignored_partn_parameters(partn, "partn", "py_artn")) == {"r_neigen"}
    both = ignored_partn_parameters(partn, "py_artn", "py_artn")
    assert set(both) == {"neigen", "r_neigen"}

    assert ignored_partn_parameters(PartnConfig(), "partn", "py_artn") == {}
    assert ignored_partn_parameters(partn, "partn", "partn") == {}


def test_the_refiner_line_is_logged_once_at_start(caplog) -> None:  # noqa: ANN001
    """With style != py_artn the initializer logs the refiner's line; with py_artn, the search does."""
    warnings = []
    for style in ("partn", "py_artn"):
        config = SimpleNamespace(
            eventsearch=SimpleNamespace(style=style, refine_style="py_artn"),
            partn=PartnConfig(r_neigen=2),
        )
        kmc = SimpleNamespace(
            config=config,
            loggers=SimpleNamespace(warning=lambda name, line: warnings.append(line)),
        )
        Initializer(kmc).log_ignored_refine_settings()
    assert len(warnings) == 1
    assert warnings[0].startswith("[EventSearch] refine_style = py_artn ignores")
    assert "r_neigen = 2" in warnings[0]


def test_the_search_line_covers_the_refiner_with_both_py_artn() -> None:
    """With style = py_artn, the search's line also lists the refiner's r_neigen."""
    from pykmc.eventsearch import SearchRequest
    from tests.eventsearch.test_dimer_strategy import CELL as SEARCH_CELL
    from tests.eventsearch.test_dimer_strategy import PBC, OrderedManager, _av_config
    from tests.eventsearch.test_dimer_strategy import POSITIONS as SEARCH_X

    config = _av_config(rmov=None)
    config.eventsearch.refine_style = "py_artn"
    config.partn = PartnConfig(r_neigen=2)
    lines = []

    class Recorder(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger("log")
    recorder = Recorder(logging.WARNING)
    logger.addHandler(recorder)
    try:
        request = SearchRequest(
            1, SEARCH_X, SEARCH_CELL, np.array(["Ni"] * 5), PBC, 9, np.arange(5)
        )
        PyArtnStrategy(config).submit([request], OrderedManager(1, [0]))
    finally:
        logger.removeHandler(recorder)
    assert len(lines) == 1
    assert "r_neigen = 2" in lines[0]


def test_each_attempt_is_logged_at_positive_verbosity(caplog) -> None:  # noqa: ANN001
    """One debug line per attempt: seed, end, delr_sad and force calls."""
    raw = RefineResult(
        success=False, reason="far_saddle", saddle_positions=None, e_saddle=None,
        e_start=None, barrier=None, curvature=None, delr_sad=0.7,
        attempts=(
            pykmc.py_artn.RefineAttempt(11, "max_force_calls", None, 299),
            pykmc.py_artn.RefineAttempt(12, None, 0.7, 80),
        ),
        force_calls=379,
    )  # fmt: skip
    with caplog.at_level(logging.DEBUG, logger="log"):
        result = py_artn_refine_result(raw, 4, verbosity=2)
        py_artn_refine_result(raw, 4, verbosity=0)
    lines = [r.getMessage() for r in caplog.records if r.name == "log"]

    assert lines == [
        "Python ARTn refinement atom 4 attempt 1 seed 11: max_force_calls, delr_sad=None A, 299 force calls",
        "Python ARTn refinement atom 4 attempt 2 seed 12: saddle, delr_sad=0.7 A, 80 force calls",
    ]
    error = result.err_value()
    assert error.type == ErrorType.EVENT_NOT_FOUND
    assert error.variables["delr_sad"] == 0.7 and error.variables["seeds"] == [11, 12]


def test_the_rust_refinement_fails_on_a_non_finite_start_energy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The operation's Rust path fails a refinement whose minimum energy is NaN.

    The worker's pre-relaxation is faked; the Rust evaluator is replaced by the
    curved valley, NaN at the minimum, as the evaluator reports a geometry with
    no finite answer.

    Gap: the operation's Rust path needs the library and a LAMMPS worker, and
    the ratchet's Rust runs have finite energies; lint runs no code.
    """

    class Query:
        masses = np.ones(4)

        def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
            energy, forces = curved_valley(x)
            if np.array_equal(x, MINIMUM):
                return np.nan, np.full_like(forces, np.nan)
            return energy, forces

        def close(self) -> None:
            """Free nothing."""

    monkeypatch.setattr(PyArtnSearchExtension, "_rust_query", lambda self, *a: Query())
    extension = PyArtnSearchExtension(FakeWorker())
    result = extension.py_artn_refine(
        MINIMUM, ["Fe"] * 4, OPEN_CELL, NO_PBC, np.arange(4), 0,
        saddle_idx=[0], saddle_positions=np.zeros((1, 3)), seeds=[5, 6],
        delr_sad_thr=0.4, options={**OPTIONS, "force_backend": "rust"},
    )  # fmt: skip

    assert (result.success, result.reason) == (False, "non_finite_force")
    assert result.barrier is None and result.prerelax_iterations == 7
