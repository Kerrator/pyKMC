"""Tests for the dimer event search strategy, with no LAMMPS.

A stub manager stands in for the engines and returns prepared dimer results,
so these tests cover what rank 0 does: the requests (cell, periodicity, seed,
movable atoms), the seeds' independence from worker count and completion
order, the corrected move-atom rule, and the mapping of results and failures
through the shared search rules.
"""

import random
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pykmc.config import Config
from pykmc.dimer import DimerResult
from pykmc.engine.dimer_search import DimerSearchExtension
from pykmc.eventsearch import EventSearch, SearchRequest
from pykmc.eventsearch.strategies.dimer import DimerStrategy, dimer_search_result
from pykmc.eventsearch.strategies.partn import PartnStrategy
from pykmc.initializer import Initializer
from pykmc.kmc import KMC
from pykmc.region.defect_volume import build_defect_volumes
from pykmc.result import SEARCH_DETAIL_FIELDS, ErrorType
from pykmc.rng import draw_seed, step_rng
from pykmc.search_rules import move_atom
from ..conftest import make_rate_constant

INPUT = Path(__file__).parents[1] / "data" / "input.in"
CELL = np.diag([10.0, 10.0, 10.0])
PBC = np.array([True, True, True])


def _input(tmp_path: Path, extra_control: str = "", extra: str = "") -> str:
    text = INPUT.read_text().replace("style = partn", "style = dimer")
    text = text.replace("[Control] \n", f"[Control] \n{extra_control}")
    text += "\n[Dimer]\nstart_radius = 3.0\n" + extra
    path = tmp_path / "input.in"
    path.write_text(text)
    return str(path)


def _system(positions: np.ndarray, pbc=PBC) -> SimpleNamespace:
    return SimpleNamespace(
        positions=np.array(positions, dtype=float),
        cell=CELL.copy(),
        types=np.array(["Ni"] * len(positions)),
        pbc=np.array(pbc, dtype=bool),
    )


def _grid_system(n: int = 12) -> SimpleNamespace:
    rng = np.random.default_rng(3)
    return _system(rng.uniform(0.0, 10.0, size=(n, 3)))


def _raw(
    positions: np.ndarray,
    seed: int = 7,
    success: bool = True,
    reason: str | None = None,
    delr1: float = 0.01,
    delr2: float = 2.0,
    min1: np.ndarray | None = None,
    saddle: np.ndarray | None = None,
    min2: np.ndarray | None = None,
) -> DimerResult:
    min1 = positions.copy() if min1 is None else min1
    saddle = positions + 0.1 if saddle is None else saddle
    min2 = positions + 0.2 if min2 is None else min2
    return DimerResult(
        success=success,
        reason=reason,
        saddle_positions=saddle if success else None,
        min1_positions=min1 if success else None,
        min2_positions=min2 if success else None,
        e_start=-10.0,
        e_saddle=-9.4 if success else None,
        e_min1=-10.0 if success else None,
        e_min2=-9.8 if success else None,
        delr1=delr1 if success else None,
        delr2=delr2 if success else None,
        curvature=-2.0 if success else None,
        mode=np.zeros_like(positions) if success else None,
        force_calls_saddle=100 if success else 40,
        force_calls_total=150 if success else 40,
        seed=seed,
    )


class StubLoggers:
    def info(self, name: str, message: str) -> None:
        pass

    def progress_bar(self, name: str, done: int, total: int) -> None:
        pass


class OrderedManager:
    """Resolves every op once all are submitted, in a given completion order.

    Each op returns a dimer result that echoes the seed it was given.
    """

    def __init__(self, n_requests: int, order: list[int]) -> None:
        self.n_requests = n_requests
        self.order = order
        self.calls = []
        self.futures = []

    def submit(self, op_name: str, **kwargs) -> Future:
        self.calls.append((op_name, kwargs))
        future = Future()
        self.futures.append(future)
        if len(self.calls) == self.n_requests:
            for index in self.order:
                kw = self.calls[index][1]
                self.futures[index].set_result(_raw(kw["positions"], seed=kw["seed"]))
        return future


class PoolManager:
    """Runs each op on a pool of ``n_workers`` threads, after a random delay."""

    def __init__(self, n_workers: int, delay_seed: int) -> None:
        self.pool = ThreadPoolExecutor(max_workers=n_workers)
        self.rng = random.Random(delay_seed)
        self.seen: dict[int, int] = {}
        self.lock = threading.Lock()
        self.calls = []

    def submit(self, op_name: str, **kwargs) -> Future:
        index = len(self.calls)
        self.calls.append((op_name, kwargs))
        delay = self.rng.uniform(0.0, 0.003)

        def work() -> DimerResult:
            threading.Event().wait(delay)
            with self.lock:
                self.seen[index] = kwargs["seed"]
            return _raw(kwargs["positions"], seed=kwargs["seed"])

        return self.pool.submit(work)


# ---------------------------------------------------------------- wiring


def test_dimer_supplies_its_engine_extension_and_partn_none(tmp_path: Path) -> None:
    config = Config.from_ini_file(_input(tmp_path))
    dimer = EventSearch.create("dimer", config=config)
    partn = EventSearch.create("partn", config=Config.from_ini_file(str(INPUT)))

    assert isinstance(dimer._strategy, DimerStrategy)
    assert config.dimer is not None
    assert dimer._strategy.options == config.dimer.model_dump()
    assert dimer.engine_extensions == [DimerSearchExtension]
    assert isinstance(partn._strategy, PartnStrategy)
    assert partn.engine_extensions == []


# ---------------------------------------------------------------- requests


def test_every_request_carries_cell_and_periodicity(tmp_path: Path) -> None:
    system = _system(np.zeros((3, 3)), pbc=[True, True, False])
    for config in (
        Config.from_ini_file(_input(tmp_path)),
        Config.from_ini_file(str(INPUT)),
    ):
        event_search = EventSearch.create(config.eventsearch.style, config=config)
        recorded = []
        event_search._strategy.submit = lambda requests, manager, out=recorded: (
            out.extend(requests) or []
        )

        event_search.execute(
            [0, 2], system, object(), StubLoggers(), rng=np.random.default_rng(0)
        )

        assert len(recorded) == 2
        for request in recorded:
            assert np.array_equal(request.cell, system.cell)
            assert np.array_equal(request.pbc, [True, True, False])
            assert not np.shares_memory(request.pbc, system.pbc)


def test_dimer_request_carries_seed_and_movable_partn_neither(tmp_path: Path) -> None:
    system = _grid_system()
    manager = OrderedManager(2, [0, 1])
    dimer = EventSearch.create("dimer", config=Config.from_ini_file(_input(tmp_path)))
    dimer.execute([4, 9], system, manager, StubLoggers(), rng=np.random.default_rng(0))

    for op_name, kwargs in manager.calls:
        assert op_name == "dimer_search"
        assert set(kwargs) == {
            "positions",
            "types",
            "cell",
            "pbc",
            "movable",
            "central_atom",
            "seed",
            "options",
        }
        assert isinstance(kwargs["seed"], int) and 1 <= kwargs["seed"] < 2**30
        assert np.array_equal(kwargs["movable"], np.arange(len(system.positions)))

    partn = EventSearch(PartnStrategy(Config.from_ini_file(str(INPUT))))
    recorded = []
    partn._strategy.submit = lambda requests, manager: recorded.extend(requests) or []
    partn.execute([4, 9], system, object(), StubLoggers(), rng=np.random.default_rng(0))
    assert [r.movable for r in recorded] == [None, None]
    assert all(1 <= r.seed < 2**30 for r in recorded)  # forwarded as pARTn's zseed


def _av_config(rmov: float, frozen: list[int] | None = None) -> SimpleNamespace:
    frozen_atoms = None
    if frozen is not None:
        from pykmc.config import RegionConfig

        frozen_atoms = RegionConfig(indices=frozen)
    return SimpleNamespace(
        atomicenvironment=SimpleNamespace(rcut=6.5),
        eventsearch=SimpleNamespace(
            delr_thr=0.5,
            refine_style="partn",
            active_volume=rmov is not None,
            rmov=rmov,
            rbuff=None if rmov is None else 12.0 - rmov,
            py_artn_forces="full",
            py_artn_hold_buffer=False,
        ),
        dimer=SimpleNamespace(model_dump=lambda: {"start_radius": 3.0}),
        frozen_atoms=frozen_atoms,
        py_artn_force_region="full",
    )


# Atom 0 sits near the x = 0 face; atom 1 is 0.7 Å away across it, atom 2 is
# 2.5 Å away inside the cell, atom 3 is 4.5 Å away, atom 4 is far.
POSITIONS = np.array(
    [
        [0.5, 5.0, 5.0],
        [9.8, 5.0, 5.0],
        [3.0, 5.0, 5.0],
        [5.0, 5.0, 5.0],
        [5.0, 0.0, 0.0],
    ]
)


# The second and third atoms straddle the 3 Å boundary by 1e-6 Å.
BOUNDARY = [[2, 5, 5], [5 - 1e-6, 5, 5], [2, 8 + 1e-6, 5]]
SKEW = [[10, 0, 0], [4.8, 0.4, 0], [0, 0, 8]]
WITH_FROZEN = np.vstack([POSITIONS, [[1.0, 5.0, 5.0]]])


@pytest.mark.parametrize(
    "positions, cell, pbc, rmov, frozen, expected",
    [
        (POSITIONS, CELL, PBC, 3.0, None, [0, 1, 2]),
        (BOUNDARY, CELL, PBC, 3.0, None, [0, 1]),
        (POSITIONS, CELL, [False, True, True], 3.0, None, [0, 2]),
        # Only a combination of periodic translations reaches atom 1.
        ([[0, 0, 0], [1.5, 0, 0]], SKEW, PBC, 1.4, None, [0, 1]),
        (POSITIONS, CELL, PBC, None, None, [0, 1, 2, 3, 4]),
        (WITH_FROZEN, CELL, PBC, 3.0, [1, 5], [0, 2]),
        (WITH_FROZEN, CELL, PBC, None, [1, 5], [0, 2, 3, 4]),
    ],
    ids=[
        "periodic",
        "boundary",
        "open-x",
        "skew",
        "all",
        "frozen",
        "all-frozen-filter",
    ],
)
def test_movable_atoms_follow_volume_and_frozen_selection(
    positions, cell, pbc, rmov, frozen, expected
) -> None:
    """Only unfrozen atoms inside the minimum-image radius may move when enabled."""
    strategy = DimerStrategy(_av_config(rmov=rmov, frozen=frozen))
    system = _system(positions, pbc=pbc)
    system.cell = np.array(cell)

    assert strategy.movable_atoms(0, system).tolist() == expected


def test_frozen_atoms_from_the_input_file(tmp_path: Path) -> None:
    config = Config.from_ini_file(
        _input(tmp_path, extra="\n[frozen_atoms]\nindices = 1 3\n")
    )

    movable = DimerStrategy(config).movable_atoms(0, _system(POSITIONS))

    assert movable.tolist() == [0, 2, 4]


@pytest.mark.parametrize("angles, margin", [(False, 4.0), (True, 0.0)])
def test_union_dispatch_keeps_angle_histories_on_one_surface(
    angles: bool, margin: float
) -> None:
    """Only launches in the same union group share an angle history.

    Gap: the examples have no fallback sphere with the same movable IDs
    as a union group and no interleaved groups with active_volume off.
    """
    data = Config.from_ini_file(str(INPUT)).model_dump(exclude_unset=True)
    data["eventsearch"].update(style="dimer", defect_volume_mode="union", rmov=1.1)
    if angles:
        data["eventsearch"]["defect_volume_margin"] = margin
    data["dimer"] = dict(start_radius=0.7, local_system=True, angle_check=angles)
    config = Config.model_validate(data)
    assert config.eventsearch.refine_style == "py_artn"
    system = _system(np.array([[x, 5, 5] for x in (1, 15, 2, 1.5)]))
    system.cell *= 4
    volumes = build_defect_volumes(
        system.positions,
        system.cell,
        PBC,
        [0, 1, 2],
        radius=1.1,
        margin=margin,
        cutoff=2,
        component_radius=2.8,
    )
    batches = []

    def submit(op: str, **job: Any) -> Future:
        starts = job["starts"] if angles else [(job["central_atom"], job["seed"])]
        sites = tuple(site for site, _ in starts)
        batches.append(sites)
        options = job["options"]
        assert options.get("defect_selection") is volumes.for_site(sites[0])
        assert options["defect_volume_margin"] == pytest.approx(margin)
        assert options["start_radius"] == pytest.approx(0.7)
        assert job["movable"].tolist() == ([1] if sites[0] == 1 else [0, 2, 3])
        rows = [_raw(system.positions, seed=seed) for _, seed in starts]
        result = Future()
        result.set_result(rows if angles else rows[0])
        return result

    search = EventSearch.create("dimer", config=config)
    sites = [0, 1, 2, 3]
    manager: Any = SimpleNamespace(submit=submit)
    search.execute(
        sites,
        system,
        manager,
        StubLoggers(),
        rng=np.random.default_rng(0),
        defect_volumes=volumes,
    )
    assert sorted(batches) == (
        [(0, 2), (1,), (3,)] if angles else [(i,) for i in sites]
    )
    assert [r.central_atom_index for r in search.get_successes_results()] == sites


# ---------------------------------------------------------------- seeds


def _seeds_through_kmc(input_path: str, manager, central_atoms: list[int]) -> list:
    config = Config.from_ini_file(input_path)
    kmc = KMC(config)
    Initializer(kmc).initialize_event_search()
    kmc.system = _grid_system()
    kmc.manager = manager
    kmc.loggers = StubLoggers()
    kmc.rng = step_rng(config.control.seed, 1)  # as KMC.run() sets it for step 1
    kmc.execute_event_searches(central_atoms)
    return kmc.event_search.results


CENTRAL = [3, 0, 7, 3, 11, 5, 0, 9]


def test_one_control_seed_gives_the_same_seeds_for_any_completion_order(
    tmp_path: Path,
) -> None:
    path = _input(tmp_path, extra_control="seed = 20261116\n")
    n = len(CENTRAL)
    orders = [list(range(n)), list(reversed(range(n))), [5, 2, 7, 0, 3, 6, 1, 4]]

    # The i-th request gets the i-th task seed of the step's generator.
    rng = step_rng(20261116, 1)
    expected = [draw_seed(rng) for _ in CENTRAL]
    assert len(set(expected)) == n  # a seed per search, repeats of an atom included
    for order in orders:
        manager = OrderedManager(n, order)
        results = _seeds_through_kmc(path, manager, CENTRAL)
        assert [kw["seed"] for _, kw in manager.calls] == expected
        assert [r.ok_value().central_atom_index for r in results] == CENTRAL
        assert [r.ok_value().seed for r in results] == expected


def test_one_control_seed_gives_the_same_seeds_for_any_worker_count(
    tmp_path: Path,
) -> None:
    path = _input(tmp_path, extra_control="seed = 20261116\n")

    rng = step_rng(20261116, 1)
    expected = [draw_seed(rng) for _ in CENTRAL]
    for n_workers, delay_seed in ((1, 0), (2, 1), (4, 2), (8, 3)):
        manager = PoolManager(n_workers, delay_seed)
        results = _seeds_through_kmc(path, manager, CENTRAL)
        assert all(r.is_ok() for r in results)
        assert [manager.seen[i] for i in range(len(CENTRAL))] == expected


def test_another_control_seed_gives_other_seeds(tmp_path: Path) -> None:
    first = OrderedManager(len(CENTRAL), list(range(len(CENTRAL))))
    second = OrderedManager(len(CENTRAL), list(range(len(CENTRAL))))
    _seeds_through_kmc(_input(tmp_path, extra_control="seed = 1\n"), first, CENTRAL)
    _seeds_through_kmc(_input(tmp_path, extra_control="seed = 2\n"), second, CENTRAL)

    assert [k["seed"] for _, k in first.calls] != [k["seed"] for _, k in second.calls]


def test_every_strategy_draws_one_task_seed_per_search(tmp_path: Path) -> None:
    """pARTn and the dimer leave the step's generator in the same state.

    The draws after the searches (refinement seeds, event selection) then do
    not depend on the search method, as with pyKMC 1.0's pARTn search.
    """
    expected = step_rng(5, 1)
    for _ in CENTRAL:
        draw_seed(expected)
    for config in (
        Config.from_ini_file(str(INPUT)),
        Config.from_ini_file(_input(tmp_path)),
    ):
        event_search = EventSearch.create(config.eventsearch.style, config=config)
        event_search._strategy.submit = lambda requests, manager: []
        rng = step_rng(5, 1)
        event_search.execute(CENTRAL, _grid_system(), object(), StubLoggers(), rng=rng)
        assert rng.bit_generator.state == expected.bit_generator.state


# ---------------------------------------------------------------- move atom


def test_move_atom_picks_the_hopper_across_the_periodic_boundary() -> None:
    # Atom 0 hops 0.5 Å across the x = 0 face (raw displacement +9.5 Å); atom 1,
    # a bystander, moves 0.3 Å; atom 2 jitters 0.1 Å across the y = 0 face (raw
    # displacement -9.9 Å).
    start = np.array([[0.2, 5.0, 5.0], [3.0, 5.0, 5.0], [6.0, 9.95, 5.0]])
    saddle = start.copy()
    saddle[0, 0] = 9.7
    saddle[1, 0] += 0.3
    saddle[2, 1] = 0.05
    raw = _raw(start, min1=start, saddle=saddle, min2=saddle + 0.0)
    request = SearchRequest(1, start, CELL, np.array(["Ni"] * 3), PBC, 7, None)

    result = dimer_search_result(raw, request, delr_threshold=0.5)

    assert result.is_ok()
    assert result.ok_value().move1_atom_index == 0


def test_move_atom_on_a_non_periodic_axis_takes_the_raw_displacement() -> None:
    start = np.array([[0.2, 5.0, 5.0], [3.0, 5.0, 5.0]])
    saddle = start.copy()
    saddle[0, 0] = 9.7
    saddle[1, 0] += 0.3

    assert move_atom(start, saddle, CELL, np.array([True, True, True])) == 0
    assert move_atom(start, saddle, CELL, np.array([False, True, True])) == 0
    saddle[0, 0] = 0.2 + 0.1
    assert move_atom(start, saddle, CELL, np.array([False, True, True])) == 1


@pytest.mark.parametrize("swapped", [False, True])
def test_triclinic_mover_and_mode_use_the_oriented_minimum(swapped: bool) -> None:
    """Measure the mover and mode from the closest endpoint in either order."""
    cell = np.array([[10.0, 0, 0], [4.0, 10.0, 0], [0, 0, 20.0]])
    start = np.array([[1.0, 1.0, 1.0], [4.0, 2.0, 3.0]])
    saddle = start + [[6.86, 4.9, 0], [0, 0, 6.2]]
    other = saddle.copy()
    other[0, 0] -= 0.7
    mode = np.zeros_like(start)
    mode[0, 0] = 1
    raw = _raw(
        start,
        min1=other if swapped else start,
        min2=start if swapped else other,
        delr1=8.0 if swapped else 0.0,
        delr2=0.0 if swapped else 8.0,
        saddle=saddle,
    )._replace(mode=mode)
    request = SearchRequest(0, start, cell, np.array(["Ni", "Ni"]), PBC, 7, None)

    out = dimer_search_result(raw, request, delr_threshold=0.5).ok_value()

    # Atom 0's shortest displacement is (-3.14, 4.9, 0), length 5.82 Å.
    assert (out.move1_atom_index, out.move2_atom_index) == (1, 0)
    np.testing.assert_array_equal(out.mode, -mode)
    np.testing.assert_array_equal(out.min1_positions, start)


def test_swapped_return_measures_from_the_oriented_initial_minimum() -> None:
    # The backend's minimum 2 is the start (delr2 < delr1), so the event is
    # swapped. From minimum 2 to the saddle atom 1 moves most (0.5 Å against
    # 0.2 Å); from minimum 1 it would be atom 0 (0.9 Å against 0 Å).
    start = np.array([[2.0, 5.0, 5.0], [5.0, 5.0, 5.0], [8.0, 5.0, 5.0]])
    saddle = start.copy()
    saddle[0, 0] += 0.2
    saddle[1, 0] += 0.5
    min1 = saddle.copy()
    min1[0, 0] -= 0.9
    raw = _raw(start, delr1=1.4, delr2=0.003, min1=min1, saddle=saddle, min2=start)
    request = SearchRequest(1, start, CELL, np.array(["Ni"] * 3), PBC, 7, None)

    result = dimer_search_result(raw, request, delr_threshold=0.5)

    out = result.ok_value()
    assert (out.move1_atom_index, out.move2_atom_index) == (1, 0)
    assert np.array_equal(out.min1_positions, start)
    assert np.array_equal(out.min2_positions, min1)
    assert out.dE_forward == pytest.approx(-9.4 - -9.8)
    assert out.dE_backward == pytest.approx(-9.4 - -10.0)
    assert move_atom(min1, saddle, CELL, PBC) == 0


# ---------------------------------------------------------------- results


def _request() -> SearchRequest:
    return SearchRequest(2, POSITIONS, CELL, np.array(["Ni"] * 5), PBC, 7, None)


def test_a_connected_saddle_becomes_an_oriented_event() -> None:
    raw = _raw(POSITIONS)

    out = dimer_search_result(raw, _request(), 0.5).ok_value()

    assert out.central_atom_index == 2
    assert out.dE_forward == pytest.approx(0.6)
    assert out.dE_backward == pytest.approx(0.4)
    assert np.array_equal(out.min1_positions, raw.min1_positions)
    assert np.array_equal(out.types, ["Ni"] * 5)


@pytest.mark.parametrize(
    "reason, seed",
    [
        ("max_iterations", 7),
        ("max_iterations", 11),
        ("positive_curvature", 7),
        ("zero_force", 7),
        ("minimisation_not_converged", 7),
        ("higher_order_saddle", 7),
        ("saddle_order_unverified", 7),
    ],
)
def test_a_failed_search_is_event_not_found_with_its_reason(
    reason: str, seed: int
) -> None:
    """Report the raw search seed, reason and force counts even on failure."""
    result = dimer_search_result(
        _raw(POSITIONS, seed=seed, success=False, reason=reason), _request(), 0.5
    )

    assert not result.is_ok()
    err = result.err_value()
    assert err.type == ErrorType.EVENT_NOT_FOUND
    assert err.details == (1, reason)
    assert err.variables == {
        "failure_reason": reason,
        "backend": "dimer",
        "seed": seed,
        "force_calls": 40,
        "force_calls_endpoints": 0,
    }


def test_a_saddle_not_connected_to_the_start_is_minima_not_matching() -> None:
    raw = _raw(POSITIONS, delr1=1.2, delr2=2.4)

    err = dimer_search_result(raw, _request(), 0.5).err_value()

    assert err.type == ErrorType.EVENT_MINIMA_NOT_MATCH_POSITIONS
    assert err.variables == {
        "delr1": 1.2,
        "delr2": 2.4,
        "failure_reason": "minima_not_matching_positions",
        "backend": "dimer",
        "seed": 7,
        "e_saddle": -9.4,
        "curvature": -2.0,
        "force_calls": 100,
        "force_calls_endpoints": 50,
    }


@pytest.mark.parametrize("swapped", [False, True])
def test_a_dimer_event_fills_every_detail_but_the_failure_reason(
    swapped: bool,
) -> None:
    """A dimer event fills every detail but the failure reason."""
    raw = _raw(
        POSITIONS, delr1=2.0 if swapped else 0.01, delr2=0.01 if swapped else 2.0
    )
    raw = raw._replace(mode=np.arange(15.0).reshape(5, 3))

    out = dimer_search_result(raw, _request(), 0.5).ok_value()

    assert out.backend == "dimer"
    assert out.seed == 7 and type(out.seed) is int
    assert out.e_saddle == -9.4
    assert (out.e_initial, out.e_final) == ((-9.8, -10.0) if swapped else (-10.0, -9.8))
    assert out.dE_forward == pytest.approx(out.e_saddle - out.e_initial)
    assert (out.force_calls, out.force_calls_endpoints) == (100, 50)
    assert out.curvature == -2.0
    # Normalised and measured from the initial minimum: in the swapped case
    # that is minimum 2 (start + 0.2 A), past the saddle (start + 0.1 A).
    sign = -1.0 if swapped else 1.0
    assert np.allclose(out.mode, sign * raw.mode / np.linalg.norm(raw.mode))
    assert out.failure_reason is None
    # No force predictor ran, so the predicted count is unset too.
    assert out.force_calls_predicted is None
    assert all(
        getattr(out, name) is not None
        for name in SEARCH_DETAIL_FIELDS
        if name not in ("failure_reason", "force_calls_predicted")
    )


def test_the_dimer_mode_points_from_the_oriented_initial_minimum() -> None:
    """The dimer mode points from the oriented initial minimum."""
    # Atom 0: start x = 0.5, initial minimum x = 0.8 (0.3 A from the start),
    # saddle x = 0.7. The core's mode (+x) points from the start to the saddle,
    # but from the initial minimum the saddle lies in -x.
    start = POSITIONS.copy()
    initial, saddle = start.copy(), start.copy()
    initial[0, 0] += 0.3
    saddle[0, 0] += 0.2
    mode = np.zeros_like(start)
    mode[0, 0] = 1.0
    raw = _raw(start, delr1=0.3, delr2=2.0, min1=initial, saddle=saddle)._replace(
        mode=mode
    )

    out = dimer_search_result(raw, _request(), 0.5).ok_value()

    assert np.array_equal(out.mode, -mode)


def test_an_error_raised_by_the_op_is_raised_not_turned_into_a_failure() -> None:
    class FailingManager:
        def submit(self, op_name: str, **kwargs) -> Future:
            future = Future()
            future.set_exception(RuntimeError("ERROR: Non-numeric atom coords"))
            return future

    request = _request()

    (future,) = DimerStrategy(_av_config(rmov=None)).submit([request], FailingManager())

    with pytest.raises(RuntimeError, match="Non-numeric"):
        future.result()


# ------------------------------------------------------- saddle order gate


def _two_wells(positions: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the energy and forces of two wells on d = x0 - x1 - (0, 2, 0).

    First-order saddles at 0.9375 eV; an index-two saddle at 1 eV, Hessian
    eigenvalues -4, -1 and 10 eV/Å².
    """
    x, y, z = positions[0] - positions[1] - [0, 2, 0]
    energy = (x * x - 1) ** 2 + (6 * x * x - 0.5) * y * y + y**4 + 5 * z * z
    gradient = np.array(
        [
            4 * x * (x * x - 1) + 12 * x * y * y,
            2 * (6 * x * x - 0.5) * y + 4 * y**3,
            10 * z,
        ]
    )
    forces = np.zeros_like(positions)
    forces[0], forces[1] = -gradient, gradient
    return energy, forces


@pytest.mark.parametrize(("seed", "rows"), [(4, []), (1, [0.9375])])
def test_only_first_order_saddles_reach_the_catalogue(
    tmp_path: Path, seed: int, rows: list
) -> None:
    """Seed 4 climbs to the index-two saddle and adds no row; seed 1 adds its hop."""
    from pykmc.dimer import SearchStart, dimer_search
    from pykmc.event_table import ReferenceEventTable
    from pykmc.system import System

    start = np.array(
        [
            [5.999, 7.0, 5.0],
            [5.0, 5.0, 5.0],
            [6.3, 6.1, 5.9],
            [4.3, 6.2, 5.1],
            [5.5, 6.8, 6.3],
        ]
    )
    cell = np.eye(3) * 12
    pbc = np.zeros(3, bool)
    types = np.array(["Ni", "Cu", "Ag", "Al", "Fe"])
    request = SearchRequest(
        0, start, cell, types, pbc, seed=seed, movable=np.array([0])
    )
    raw = dimer_search(
        SearchStart(start, cell, pbc, np.arange(len(start)) == 0, 0),
        seed,
        _two_wells,
        start="region",
        remove_translation=True,
    )
    config = Config.from_ini_file(_input(tmp_path, extra="start = region\n"))
    search = EventSearch.create("dimer", config=config)
    search._cell = cell
    search.system = System(types=types, positions=start, cell=cell, pbc=pbc)
    search.results = [dimer_search_result(raw, request, delr_threshold=0.5)]
    table = ReferenceEventTable(config, make_rate_constant(config))
    table.add_events(search.get_successes_results())

    barriers = list(table.table["energy_barrier"]) if not table.table.empty else []
    assert barriers == pytest.approx(rows, abs=1e-5)
    if not rows:
        assert raw.reason == "higher_order_saddle"
