"""Contracts for ready basins held as live events by the local-basin loop hooks."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pykmc.basins.local_loop as loop_module
import pykmc.kmc as kmc_module
from pykmc.basins.chain_solver import FirstPassageSampler
from pykmc.basins.live_basin import LiveBasin, Ordinary
from pykmc import ActiveEventTable
from pykmc.config import BasinConfig
from pykmc.kmc import KMC
from pykmc.basins.local_loop import (
    CatalogueChoice,
    LiveOneEvent,
    LocalBasinLoop,
    centre_components,
    chain_rates,
    compete_basins,
    compete_one_event,
    hold_basin,
    keep_other_draws,
    split_defect_zones,
)
from pykmc.result import BasinOutput, Err, ErrorInfo, ErrorType, EventRefinementOutput

from tests.conftest import make_rate_constant

# The #325 toy: 0<->1 at 5, 1<->2 at 1, exit A from 0 at 0.2, exit B from 2 at 2.
K = np.array([[0.0, 5.0, 0.0], [5.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
X = np.array([[0.2, 0.0], [0.0, 0.0], [0.0, 2.0]])
FOOTPRINT, ZONE = frozenset({1}), frozenset({1, 2})


def _draws(*values: float):
    pending = iter(values)
    return lambda: next(pending)


@pytest.mark.parametrize("clock", ["rate", "queue"])
def test_formation_holds_the_entry(monkeypatch, clock):
    """Forming a basin discards the BKL increment and leaves the atoms at the entry.

    Gap: lint and the ratchet never form a live basin, and the examples ratchet
    is not run for this slice.
    """
    positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    sampler = FirstPassageSampler(K, X, 0, np.ones(3))
    taus, exits = sampler.sample(np.random.default_rng(7))
    basin, time, held = hold_basin(
        sampler,
        np.random.default_rng(7),
        (FOOTPRINT, ZONE),
        4.0,
        (1.25, positions),
    )
    assert time == pytest.approx(4.0)
    assert basin.formed_at == pytest.approx(4.0)
    assert basin.tau == pytest.approx(float(taus[0]), rel=1e-12)
    assert basin.exit_state == int(exits[0])
    assert np.array_equal(held, positions)
    # An ordinary event before the basin does not replace the draw or the atoms.
    rng = SimpleNamespace(random=_draws(0.1, -np.expm1(-0.2)))
    choice = compete_one_event(
        basin, [Ordinary(1.0, frozenset({9}))], clock, time, rng=rng
    )
    assert choice.fires_basin is False
    assert basin.tau == pytest.approx(float(taus[0]), rel=1e-12)
    assert np.array_equal(held, positions)


@pytest.mark.parametrize(
    ("clock", "index_u", "time_u", "fires_at", "total"),
    [
        ("rate", 0.75, -np.expm1(-0.3), 10.3, 1.0),
        ("queue", 0.1, -np.expm1(-2.0), 12.0, 0.5),
    ],
)
def test_clock_follows_the_switch(monkeypatch, clock, index_u, time_u, fires_at, total):
    """Under queue the clock is set to the basin's absolute time; under rate it advances by the BKL increment.

    Gap: lint and the ratchet never race a live basin against an ordinary row.
    """
    basin = LiveBasin(0, 10.0, 1, 2.0, frozenset({1}), frozenset({1, 2}))
    rng = SimpleNamespace(random=_draws(index_u, time_u))
    choice = compete_one_event(
        basin, [Ordinary(0.5, frozenset({5}))], clock, 10.0, rng=rng
    )
    assert choice.fires_basin is True
    assert choice.time == pytest.approx(fires_at, rel=1e-12)
    assert choice.ktot == pytest.approx(total, rel=1e-12)
    if clock == "rate":
        assert choice.delta_t == pytest.approx(0.3, rel=1e-12)
    else:
        assert choice.delta_t == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("clock", ["rate", "queue"])
def test_footprint_event_is_not_selectable(monkeypatch, clock):
    """No ordinary row whose atoms sit in the footprint is in the BKL total.

    Gap: lint and the ratchet never build a live basin's catalogue.
    """
    basin = LiveBasin(0, 0.0, 0, 2.0, frozenset({1}), frozenset({1, 4}))
    events = [Ordinary(10.0, frozenset({1})), Ordinary(0.5, frozenset({5}))]
    rng = SimpleNamespace(random=_draws(0.1, -np.expm1(-0.2)))
    choice = compete_one_event(basin, events, clock, 0.0, rng=rng)
    assert choice.fires_basin is False
    assert choice.index == 1
    expected = 0.5 if clock == "queue" else 0.5 + 1.0 / basin.tau
    assert choice.ktot == pytest.approx(expected, rel=1e-12)


class _RecordingLoggers:
    """Logger stand-in that keeps the step line `run` writes."""

    def __init__(self) -> None:
        self.step_lines: list[dict[str, Any]] = []
        self.messages: list[tuple[Any, ...]] = []

    def info(self, *args: Any, **kwargs: Any) -> None:
        """Record info messages."""
        self.messages.append(args)

    def debug(self, *args: Any, **kwargs: Any) -> None:
        """Swallow debug messages."""

    def error(self, *args: Any, **kwargs: Any) -> None:
        """Swallow error messages."""

    def warning(self, *args: Any, **kwargs: Any) -> None:
        """Record warnings."""
        self.messages.append(args)

    def events_file_step_first_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow the events-file step header."""

    def events_applicable_info_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow the events-file selection line."""

    def events_basin_info_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow the events-file basin line."""

    def table_line_info_kmc(
        self, _name: str, _step: int, delta_t: float, total_time: float, *_rest: Any
    ) -> None:
        """Record the time columns of the step line."""
        self.step_lines.append({"delta_t": delta_t, "total_time": total_time})


class _Ok:
    def __init__(self, value: Any) -> None:
        self._value = value

    def is_ok(self) -> bool:
        return True

    def ok_value(self) -> Any:
        return self._value


class _Positions:
    """System stand-in whose `update_positions` replaces the coordinates."""

    def __init__(self, positions: np.ndarray) -> None:
        self.positions = np.array(positions, copy=True)

    def update_positions(self, new_positions: np.ndarray, atom_idx: Any = None) -> None:
        new = np.array(new_positions, copy=True)
        if atom_idx is None:
            self.positions = new
            return
        self.positions = np.array(self.positions, copy=True)
        self.positions[np.asarray(atom_idx, dtype=int)] = new


def _reference(reference_table: Any, config: Any) -> None:
    table = reference_table.table
    table["idx_ref"] = table.index
    table["k_pref"] = config.rateconstant.k0


def test_option_off_executes_the_basin_inside_the_step(
    config_Cu: Any,
    system_Cu: Any,
    reference_table_Cu_fake: Any,
    visited_environments_Cu: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """With the one-event option off, the step applies the in-step exit and its time.

    Gap: lint and the ratchet do not run a basin step, and the examples ratchet
    is not run for this slice.
    """
    from tests.test_kmc_step_logging import (
        _FakeEventSearch,
        _FakeManager,
        _FakeRefinement,
    )

    config = config_Cu
    config.control.n_steps = 1
    config.control.basin = True
    config.control.recycle = False
    config.basin = BasinConfig(energy_thr=10.0)
    _reference(reference_table_Cu_fake, config)
    ref_idx = int(reference_table_Cu_fake.table.index[0])
    entry = np.array(system_Cu.positions, copy=True)
    exit_positions = entry.copy()
    exit_positions[0, 0] += 1.1
    t_exit = 2.5

    sim = KMC(config)
    sim.system = system_Cu
    sim.manager = _FakeManager()
    sim.loggers = _RecordingLoggers()
    sim.rate_constant = make_rate_constant(config)
    sim.reference_table = reference_table_Cu_fake
    sim.visited_environments = visited_environments_Cu
    refined = EventRefinementOutput(
        central_atom_index=0,
        saddle_positions=entry.copy(),
        E_saddle=1.0,
        min2_positions=entry.copy(),
        dE_forward=0.2,
        num_reference_event=ref_idx,
        refined="T",
    )

    class _InStepBasin:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.connectivity_table = None
            self.states = {0: SimpleNamespace(neighbors_list=None)}

        def execute(self, system: Any) -> _Ok:
            return _Ok(
                BasinOutput(
                    initial_system_positions=entry.copy(),
                    central_atom=0,
                    saddle_positions=entry.copy(),
                    final_positions=exit_positions[:1],
                    neighbors=np.array([0]),
                    energy_barrier=0.2,
                    k_tot=1.0,
                    t_exit=t_exit,
                    exit_state=1,
                    from_state=0,
                    num_reference_event=ref_idx,
                )
            )

    monkeypatch.setattr(kmc_module, "BasinsGenericEvents", _InStepBasin)
    monkeypatch.setattr(
        kmc_module,
        "DetectorThreshold",
        lambda: SimpleNamespace(detect=lambda *a, **k: True),
    )
    monkeypatch.setattr(
        kmc_module,
        "info_basin_events",
        lambda *a, **k: (
            0,
            SimpleNamespace(output_msg=lambda selected: (selected, "")),
        ),
    )
    monkeypatch.setattr(
        kmc_module,
        "info_active_events",
        lambda *a, **k: SimpleNamespace(output_msg=lambda selected: (selected, "")),
    )
    monkeypatch.setattr(sim, "minimize_system", lambda: None)
    monkeypatch.setattr(
        sim, "execute_event_searches", lambda atoms: _FakeEventSearch(atoms)
    )
    monkeypatch.setattr(sim, "add_reference_events", lambda results: [])
    monkeypatch.setattr(
        sim,
        "execute_refinements",
        lambda subset, existing_pairs=None: _FakeRefinement([refined]),
    )
    monkeypatch.setattr(
        sim,
        "reconstruction",
        lambda table: (
            _Ok(
                SimpleNamespace(
                    min1_positions=entry, min2_positions=entry, min2_etot=-1.0
                )
            ),
            1.0,
            1.0,
            0,
            [],
            [],
        ),
    )
    monkeypatch.setattr(
        sim,
        "_reconstruction_active_event",
        lambda idx, table, **_: _Ok(
            SimpleNamespace(min2_positions=exit_positions, min2_etot=-3.0)
        ),
    )
    monkeypatch.setattr(sim, "_save", lambda: None)
    monkeypatch.setattr(sim, "_append_snapshot_to_trajectory", lambda: None)
    monkeypatch.setattr(sim, "_save_restart_file", lambda *args: None)
    monkeypatch.setattr(sim, "_close", lambda *_: None)
    monkeypatch.chdir(tmp_path)
    sim.run()

    assert not sim.hooks
    assert np.allclose(sim.system.positions, exit_positions)
    assert sim.loggers.step_lines[0]["delta_t"] == pytest.approx(t_exit * 1e-12)
    assert sim.loggers.step_lines[0]["total_time"] == pytest.approx(t_exit * 1e-12)


def _prepared(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> tuple[LocalBasinLoop, int, np.ndarray]:
    config = config_Cu
    config.control.basin = True
    config.basin = BasinConfig(
        one_event_placeholder=True, one_event_clock_placeholder="rate"
    )
    _reference(reference_table_Cu_fake, config)
    sim = LocalBasinLoop(KMC(config))
    sim.system = _Positions(system_Cu.positions)
    sim.rate_constant = make_rate_constant(config)
    sim.reference_table = reference_table_Cu_fake
    sim.loggers = _RecordingLoggers()
    sim.total_energy = -4.0
    sim._lives = []
    sim._basin_stop = None
    return sim, int(reference_table_Cu_fake.table.index[0]), sim.system.positions.copy()


def _held(ref_idx: int, entry: np.ndarray, from_positions: np.ndarray) -> LiveOneEvent:
    return LiveOneEvent(
        LiveBasin(1, 4.0, 2, 2.0, frozenset({0}), frozenset({0})),
        0,
        entry[:1].copy(),
        entry[:1].copy(),
        np.array([0]),
        0.2,
        ref_idx,
        3.0,
        from_positions,
    )


def test_exit_is_reconstructed_from_its_from_state(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> None:
    """An exit is reconstructed from its from-state, and the landing is then applied.

    Gap: lint never reconstructs a basin exit, and the ratchet does not fire one.
    """
    sim, ref_idx, entry = _prepared(config_Cu, system_Cu, reference_table_Cu_fake)
    from_positions = entry.copy()
    from_positions[0, 0] += 1.5
    landing = entry.copy()
    landing[0, 0] += 2.4
    seen: list[np.ndarray] = []

    def reconstruct(idx: int, table: Any, **_: Any) -> _Ok:
        seen.append(np.array(sim.system.positions, copy=True))
        return _Ok(SimpleNamespace(min2_positions=landing, min2_etot=-2.0))

    sim._reconstruction_active_event = reconstruct  # type: ignore[method-assign]
    sim._lives = [_held(ref_idx, entry, from_positions)]
    _result, delta_t, _ktot, _idx, _refs, _aes = sim._apply_live_exit(
        ActiveEventTable(sim.config, rate_constant=sim.rate_constant),
        CatalogueChoice(True, -1, 0.4, 4.4, 1.0),
        4.0,
        ([], []),
    )
    assert len(seen) == 1
    assert np.array_equal(seen[0], from_positions)
    assert np.array_equal(sim.system.positions, landing)
    assert delta_t == pytest.approx(0.4)
    assert not sim._lives


def test_failed_exit_reconstruction_restores_the_step(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> None:
    """A failed exit reconstruction leaves the positions and the clock as they were, and removes the basin.

    Gap: lint never fails a basin-exit reconstruction, and the ratchet does not either.
    """
    sim, ref_idx, entry = _prepared(config_Cu, system_Cu, reference_table_Cu_fake)
    from_positions = entry.copy()
    from_positions[0, 0] += 1.5
    seen: list[np.ndarray] = []

    def reconstruct(idx: int, table: Any, **_: Any) -> Err:
        seen.append(np.array(sim.system.positions, copy=True))
        sim.system.positions = entry.copy()
        sim.system.positions[0, 0] += 8.0
        sim.total_energy = 50.0
        return Err(
            ErrorInfo(type=ErrorType.RECONSTRUCTION_INVALID_MIN1, message="min1")
        )

    sim._reconstruction_active_event = reconstruct  # type: ignore[method-assign]
    sim._lives = [_held(ref_idx, entry, from_positions)]
    _result, delta_t, _ktot, _idx, _refs, _aes = sim._apply_live_exit(
        ActiveEventTable(sim.config, rate_constant=sim.rate_constant),
        CatalogueChoice(True, -1, 0.4, 4.4, 1.0),
        4.0,
        ([], []),
    )
    assert len(seen) == 1
    assert np.array_equal(seen[0], from_positions)
    assert np.array_equal(sim.system.positions, entry)
    assert sim.total_energy == pytest.approx(-4.0)
    assert delta_t == pytest.approx(0.0)
    assert not sim._lives


def test_firing_keeps_an_ordinary_move_outside_the_footprint(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> None:
    """An ordinary move outside the footprint is still there when the basin fires.

    Gap: lint never fires a live basin after another event, and the ratchet does not either.
    """
    sim, ref_idx, entry = _prepared(config_Cu, system_Cu, reference_table_Cu_fake)
    current = entry.copy()
    current[1, 0] += 0.8
    sim.system.positions = current
    formed = entry.copy()
    formed[0, 0] += 1.5
    seen: list[np.ndarray] = []

    def reconstruct(idx: int, table: Any, **_: Any) -> _Ok:
        seen.append(np.array(sim.system.positions, copy=True))
        landing = np.array(sim.system.positions, copy=True)
        landing[0, 0] += 0.3
        return _Ok(SimpleNamespace(min2_positions=landing, min2_etot=-2.0))

    sim._reconstruction_active_event = reconstruct  # type: ignore[method-assign]
    sim._lives = [_held(ref_idx, entry, formed)]
    sim._apply_live_exit(
        ActiveEventTable(sim.config, rate_constant=sim.rate_constant),
        CatalogueChoice(True, -1, 0.4, 4.4, 1.0),
        4.0,
        ([], []),
    )
    assert seen[0][0, 0] == pytest.approx(formed[0, 0])
    assert seen[0][1, 0] == pytest.approx(current[1, 0])
    assert sim.system.positions[1, 0] == pytest.approx(current[1, 0])


@pytest.mark.parametrize("contact", ["legacy", "product", "source", "nan", "energy"])
def test_firing_one_of_two_copies_only_its_footprint(
    config_Cu: Any,
    system_Cu: Any,
    reference_table_Cu_fake: Any,
    contact: str,
) -> None:
    """Firing one of two basins leaves the other basin's atoms exactly where they were.

    Gap: lint never fires one live basin while another is still held.
    """
    sim, ref_idx, entry = _prepared(config_Cu, system_Cu, reference_table_Cu_fake)
    displacement_exit = contact != "legacy"
    if displacement_exit:
        sim.config.basin.d_exit = 1.0
        sim.system.cell = system_Cu.cell
        sim.system.pbc = system_Cu.pbc
    current = entry.copy()
    current[2, 0] += 0.4
    sim.system.positions = current
    formed_a = entry.copy()
    formed_a[0, 0] += 1.2
    formed_b = entry.copy()
    formed_b[1, 0] += 1.7
    blank = entry[:1].copy()
    basin_a = LiveOneEvent(
        LiveBasin(0, 4.0, 1, 2.0, frozenset({0}), frozenset({0})),
        0,
        blank,
        blank,
        np.array([0]),
        0.2,
        ref_idx,
        1.0,
        formed_a,
        outer_atoms=np.array([2]),
        outer_saddle_displacements=np.array([[0.1, 0.0, 0.0]]),
    )
    basin_b = LiveOneEvent(
        LiveBasin(0, 4.0, 0, 3.0, frozenset({1}), frozenset({1})),
        1,
        blank,
        blank,
        np.array([1]),
        0.2,
        ref_idx,
        1.0,
        formed_b,
    )
    seen: list[np.ndarray] = []

    def reconstruct(idx: int, table: Any, **_: Any) -> _Ok:
        seen.append(np.array(sim.system.positions, copy=True))
        landing = np.array(sim.system.positions, copy=True)
        landing[0, 0] += 0.2
        source = formed_a.copy()
        if contact in {"legacy", "product"}:
            landing[1, 0] += 9.0
        elif contact == "source":
            source[1, 0] += 0.21
        elif contact == "nan":
            landing[3, 0] = np.nan
        landing[2, 0] += 0.15
        return _Ok(
            SimpleNamespace(
                min1_positions=source,
                min2_positions=landing,
                min2_etot=np.inf if contact == "energy" else -2.0,
            )
        )

    sim._reconstruction_active_event = reconstruct  # type: ignore[method-assign]
    sim._lives = [basin_a, basin_b]
    active = ActiveEventTable(sim.config, rate_constant=sim.rate_constant)
    original = active.table
    before = current.copy()
    result, dt, *_ = sim._apply_live_exit(
        active,
        CatalogueChoice(True, -1, 0.4, 4.4, 1.0, 0),
        4.0,
        ([], []),
    )
    assert seen[0][0, 0] == pytest.approx(formed_a[0, 0])
    assert seen[0][1, 0] == pytest.approx(current[1, 0])
    assert seen[0][2, 0] == pytest.approx(current[2, 0])
    if displacement_exit:
        # Restoring B after relaxation would conceal contact and give the
        # installed coordinates an energy calculated for another product.
        assert not result.is_ok() and sim._basin_stop
        assert not sim._exit_applied and active.table is original
        assert dt == pytest.approx(0.0)
        assert sim.total_energy == pytest.approx(-4.0)
        np.testing.assert_allclose(sim.system.positions, before, rtol=0, atol=1e-12)
        assert len(sim._lives) == 2
        assert sim._lives[0] is basin_a and sim._lives[1] is basin_b
        return
    assert np.array_equal(sim.system.positions[1], current[1])
    assert sim.system.positions[2, 0] == pytest.approx(current[2, 0] + 0.15)
    assert sim._lives == [basin_b]
    assert sim._lives[0].basin.tau == pytest.approx(3.0)
    assert sim._lives[0].basin.exit_state == 0


def test_held_entry_is_the_reconstructed_minimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The held entry is the reconstructed minimum, the geometry exploration starts from.

    Gap: lint does not form a live basin, and the ratchet does not either.
    """
    pre = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    minimum = np.array([[0.25, 0.0, 0.0], [1.1, 0.0, 0.0]])
    sim = LocalBasinLoop(KMC.__new__(KMC))
    sim.system = _Positions(pre)
    sim.total_energy = -1.0
    sim.loggers = _RecordingLoggers()
    sim.chain_detector = None
    sim.reference_table = None
    sim.visited_environments = None
    sim.manager = None
    sim.rate_constant = None
    sim.rng = None
    sim.config = SimpleNamespace(
        basin=SimpleNamespace(d_exit=None, whole_defect_volume_placeholder=False)
    )
    seen: list[np.ndarray] = []

    class _Explorer:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.connectivity_table = None

        def prepare(self, system: _Positions) -> _Ok:
            seen.append(np.array(system.positions, copy=True))
            return _Ok(SimpleNamespace())

    monkeypatch.setattr(loop_module, "BasinsGenericEvents", _Explorer)
    monkeypatch.setattr(
        sim,
        "_hold_explored",
        lambda explorer, now_ps, bkl_dt, positions: (
            now_ps,
            np.array(positions, copy=True),
        ),
    )
    table = SimpleNamespace(table=pd.DataFrame({"num_reference_event": [4]}))
    selected = (
        0,
        _Ok(
            SimpleNamespace(min1_positions=minimum, min2_positions=pre, min2_etot=-1.0)
        ),
        table,
    )
    delta_t = sim._form_one_event_step(1, 0.0, 1.5, selected)  # type: ignore[arg-type]
    assert delta_t == pytest.approx(0.0)
    assert np.array_equal(seen[0], minimum)
    assert np.array_equal(sim.system.positions, minimum)


def test_a_return_cycle_without_an_exit_is_not_published(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explored pair with no absorbing exit cannot become a cache entry.

    Gap: the smoke inputs never produce a valid pair of reverse hops with
    no way out. Both barriers and prefactors alone pass the export checks.
    """
    from pykmc import constants
    from pykmc.basins.basin import BasinsGenericEvents, StateData
    from pykmc.basins.connectivity import BasinStatesConnectivity

    monkeypatch.chdir(tmp_path)
    sim = LocalBasinLoop(KMC.__new__(KMC))
    sim.config = SimpleNamespace(
        basin=SimpleNamespace(
            d_exit=2.0,
            energy_thr=0.45,
            max_states=64,
            whole_defect_volume_placeholder=True,
        ),
        eventsearch=SimpleNamespace(refine_style="dimer"),
        rateconstant=SimpleNamespace(T=800.0, k0=10.0),
    )
    sim.system = SimpleNamespace(
        positions=np.zeros((1, 3)), cell=np.eye(3) * 10, types=["Fe"]
    )
    sim.loggers = _RecordingLoggers()
    sim.total_energy = 0.0
    sim._one_event_trigger = 0
    sim.manager = sim.rate_constant = sim.rng = None
    sim.visited_environments = set()
    sim.reference_table = SimpleNamespace(
        table=pd.DataFrame(
            dict(
                idx_ref=[0, 1],
                idx_backward=[1, 0],
                event_id=[0, 1],
                id_final=[1, 0],
                energy_barrier=[0.1, 0.1],
            )
        )
    )
    basin = BasinsGenericEvents(sim.config, sim.reference_table, set(), None, None)
    basin.was_capped = False
    basin._deferred_states = set()
    basin._exit_excluded_states = set()
    basin._n_failed = basin._n_reconstruction_attempts = basin.n_frontier_built = 0
    basin.n_explored = 2
    basin.connectivity_table = BasinStatesConnectivity()
    rate = 10.0 * np.exp(-0.1 / (constants.KB * 800.0))
    for i in (0, 1):
        state = SimpleNamespace(
            positions=sim.system.positions + i * 0.2, cell=sim.system.cell, types=["Fe"]
        )
        basin.states[i] = StateData(
            state,
            None,
            None,
            transient=True,
            energy=0.0,
            displacement=(0.2 * i, 0.0, 0.0),
        )
        basin.connectivity_table.add_connectivity(
            i, 1 - i, i, 0, 0, True, 0.1, rate, 0.1, rate
        )
    monkeypatch.setattr(basin, "prepare", lambda system: _Ok(None))
    monkeypatch.setattr(loop_module, "BasinsGenericEvents", lambda *a, **k: basin)
    assert sim._try_form_one_event(1, 0.0, 0.2, sim.system.positions) is None
    assert basin.closed_entry is None
    assert not list(tmp_path.glob("superbasin-entry-*"))


def test_cache_hit_without_finals_is_not_in_the_catalogue() -> None:
    """A cache hit with no final positions is out of the BKL total when its shell meets the footprint.

    Gap: lint does not build a live catalogue, and the ratchet has no cache hit beside a basin.
    """
    sim = LocalBasinLoop(KMC.__new__(KMC))
    sim.config = SimpleNamespace(control=SimpleNamespace(disp_thr=0.05))
    positions = np.arange(30, dtype=float).reshape(10, 3)
    sim.system = SimpleNamespace(
        positions=positions,
        cell=np.eye(3) * 40.0,
        pbc=np.array([True, True, True]),
    )

    class _Neighbors:
        def get_neighbors(self, cutoff: str, centre: int) -> np.ndarray:
            assert cutoff == "rcut"
            return np.array([centre, 0])

    sim.neighbors_list = _Neighbors()
    finals = positions[8:9].copy()
    finals[0, 0] += 1.0
    table = SimpleNamespace(
        table=pd.DataFrame(
            [
                {"atom_index": 5, "k": 10.0, "refined": "C"},
                {
                    "atom_index": 8,
                    "k": 0.5,
                    "refined": "T",
                    "neighbors": np.array([8]),
                    "final_positions": finals,
                },
            ]
        )
    )
    events = sim._ordinary_from_table(table)  # type: ignore[arg-type]
    basin = LiveBasin(0, 0.0, 1, 2.0, frozenset({0}), frozenset({0}))
    choice = compete_one_event(
        basin, events, "queue", 0.0, rng=np.random.default_rng(0)
    )
    assert choice.ktot == pytest.approx(0.5)


def test_non_positive_draw_is_not_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    """A draw whose exit time is not positive is not registered.

    Gap: lint does not draw a basin, and the ratchet never registers one.
    """
    sim = LocalBasinLoop(KMC.__new__(KMC))
    sim.loggers = _RecordingLoggers()
    sim._lives = []
    sim._basin_stop = None
    sim.rng = np.random.default_rng(0)
    bad = LiveBasin(0, 1.0, 1, 0.0, frozenset({0}), frozenset({0}))
    monkeypatch.setattr(
        sim, "_defect_atoms", lambda explorer: (frozenset({0}), frozenset({0}))
    )
    monkeypatch.setattr(
        loop_module, "hold_basin", lambda *args, **kwargs: (bad, 1.0, np.zeros((1, 3)))
    )
    monkeypatch.setattr(
        loop_module,
        "_live_exit_sampler",
        lambda explorer: (SimpleNamespace(hops=1.0), [1, 2]),
    )
    explorer = SimpleNamespace(
        connectivity_table=SimpleNamespace(df=None), cacheable=True
    )
    held = sim._hold_explored(explorer, 1.0, 0.3, np.zeros((1, 3)))
    assert held is None
    assert not sim._lives


def test_one_detection_decides_the_step(
    config_Cu: Any,
    system_Cu: Any,
    reference_table_Cu_fake: Any,
    visited_environments_Cu: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """One detection decides the step: a non-basin event stays ordinary.

    Gap: lint does not execute the loop, and the ratchet does not select an event.
    """
    from tests.test_kmc_step_logging import (
        _FakeEventSearch,
        _FakeManager,
        _FakeRefinement,
    )

    config = config_Cu
    config.control.n_steps = 1
    config.control.basin = True
    config.control.recycle = False
    config.basin = BasinConfig(
        energy_thr=10.0,
        one_event_placeholder=True,
        one_event_clock_placeholder="queue",
    )
    config.experimental.local_basins = True
    _reference(reference_table_Cu_fake, config)
    ref_idx = int(reference_table_Cu_fake.table.index[0])
    entry = np.array(system_Cu.positions, copy=True)
    ordinary = entry.copy()
    ordinary[0, 0] += 0.4
    basin_landing = entry.copy()
    basin_landing[0, 0] += 1.7
    calls = {"n": 0}

    def detect(*args: Any, **kwargs: Any) -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    class _InStepBasin:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.connectivity_table = None
            self.states = {0: SimpleNamespace(neighbors_list=None)}

        def execute(self, system: Any) -> _Ok:
            return _Ok(
                BasinOutput(
                    initial_system_positions=entry.copy(),
                    central_atom=0,
                    saddle_positions=entry.copy(),
                    final_positions=basin_landing[:1],
                    neighbors=np.array([0]),
                    energy_barrier=0.2,
                    k_tot=1.0,
                    t_exit=2.5,
                    exit_state=1,
                    from_state=0,
                    num_reference_event=ref_idx,
                )
            )

    sim = KMC(config)
    sim.system = system_Cu
    sim.manager = _FakeManager()
    sim.loggers = _RecordingLoggers()
    sim.rate_constant = make_rate_constant(config)
    sim.reference_table = reference_table_Cu_fake
    sim.visited_environments = visited_environments_Cu
    refined = EventRefinementOutput(
        central_atom_index=0,
        saddle_positions=entry.copy(),
        E_saddle=1.0,
        min2_positions=ordinary.copy(),
        dE_forward=0.8,
        num_reference_event=ref_idx,
        refined="T",
    )
    monkeypatch.setattr(kmc_module, "BasinsGenericEvents", _InStepBasin)
    monkeypatch.setattr(
        kmc_module, "DetectorThreshold", lambda: SimpleNamespace(detect=detect)
    )
    monkeypatch.setattr(
        kmc_module,
        "info_active_events",
        lambda *a, **k: SimpleNamespace(output_msg=lambda selected: (selected, "")),
    )
    monkeypatch.setattr(
        kmc_module,
        "info_basin_events",
        lambda *a, **k: (
            0,
            SimpleNamespace(output_msg=lambda selected: (selected, "")),
        ),
    )
    monkeypatch.setattr(sim, "minimize_system", lambda: None)
    monkeypatch.setattr(
        sim, "execute_event_searches", lambda atoms: _FakeEventSearch(atoms)
    )
    monkeypatch.setattr(sim, "add_reference_events", lambda results: [])
    monkeypatch.setattr(
        sim,
        "execute_refinements",
        lambda subset, existing_pairs=None: _FakeRefinement([refined]),
    )
    monkeypatch.setattr(
        sim,
        "reconstruction",
        lambda table: (
            _Ok(
                SimpleNamespace(
                    min1_positions=entry, min2_positions=ordinary, min2_etot=-1.0
                )
            ),
            1.0,
            1.0,
            0,
            [],
            [],
        ),
    )
    monkeypatch.setattr(
        sim,
        "_reconstruction_active_event",
        lambda idx, table, **_: _Ok(
            SimpleNamespace(min2_positions=basin_landing, min2_etot=-3.0)
        ),
    )
    monkeypatch.setattr(sim, "_save", lambda: None)
    monkeypatch.setattr(sim, "_append_snapshot_to_trajectory", lambda: None)
    monkeypatch.setattr(sim, "_save_restart_file", lambda *args: None)
    monkeypatch.setattr(sim, "_close", lambda *_: None)
    monkeypatch.chdir(tmp_path)
    sim.run()

    assert np.allclose(sim.system.positions, ordinary)
    (loop,) = sim.hooks.hooks
    assert not loop._lives
    assert sim.loggers.step_lines[0]["delta_t"] == pytest.approx(1e-12)


def test_draw_exit_is_the_absorbing_state():
    """The live draw's exit column is that absorbing state of the chain.

    Gap: lint does not build a connectivity table, and the ratchet never draws one.
    """
    frame = pd.DataFrame(
        {
            "state": [0, 0, 1],
            "state_connexion": [1, 2, 2],
            "k_forward": [5.0, 0.2, 2.0],
        }
    )
    rates_k, rates_x, absorbing = chain_rates(frame)
    assert rates_k[0, 1] == pytest.approx(5.0)
    assert rates_x[:, 0] == pytest.approx([0.2, 2.0])
    sampler = FirstPassageSampler(rates_k, rates_x, 0, np.ones(2))
    _taus, exits = sampler.sample(np.random.default_rng(1))
    assert absorbing[int(exits[0])] == 2


# Two basins formed at 10 whose zones share no atom. FAST is due first.
_SLOW = LiveBasin(0, 10.0, 1, 2.0, frozenset({1}), frozenset({1, 2}))
_FAST = LiveBasin(0, 10.0, 0, 1.0, frozenset({3}), frozenset({3, 4}))


@pytest.mark.parametrize(
    ("clock", "index_u", "time_u", "fires_at", "total"),
    [
        ("queue", 0.1, -np.expm1(-2.0), 11.0, 0.5),
        ("rate", 0.75, -np.expm1(-0.6), 10.3, 2.0),
    ],
)
def test_earliest_basin_fires_and_the_other_keeps_its_draw(
    monkeypatch: pytest.MonkeyPatch,
    clock: str,
    index_u: float,
    time_u: float,
    fires_at: float,
    total: float,
) -> None:
    """The earliest basin fires; the other keeps its exit and its drawn time.

    Gap: lint and the ratchet never race two live basins, and no real run is
    started for this slice.
    """
    kept = (_SLOW.exit_state, _SLOW.tau, _SLOW.formed_at)
    rng = SimpleNamespace(random=_draws(index_u, time_u))
    choice = compete_basins(
        [_SLOW, _FAST], [Ordinary(0.5, frozenset({9}))], clock, 10.0, rng=rng
    )
    assert choice.fires_basin is True
    assert choice.basin_index == 1
    assert choice.time == pytest.approx(fires_at)
    assert choice.ktot == pytest.approx(total)
    assert (_SLOW.exit_state, _SLOW.tau, _SLOW.formed_at) == kept
    if clock == "queue":
        assert choice.time == pytest.approx(_FAST.formed_at + _FAST.tau)


@pytest.mark.parametrize("clock", ["rate", "queue"])
def test_each_footprint_event_belongs_to_its_basin(
    monkeypatch: pytest.MonkeyPatch, clock: str
) -> None:
    """An event that moves one live footprint is not in the ordinary total.

    Gap: lint and the ratchet never build a catalogue of two live basins.
    """
    events = [Ordinary(10.0, frozenset({1})), Ordinary(0.5, frozenset({9}))]
    rng = SimpleNamespace(random=_draws(0.1, -np.expm1(-0.1)))
    choice = compete_basins([_SLOW, _FAST], events, clock, 10.0, rng=rng)
    ordinary = 0.5
    basin_rows = 0.0 if clock == "queue" else 1.0 / _SLOW.tau + 1.0 / _FAST.tau
    assert choice.fires_basin is False
    assert choice.index == 1
    assert choice.ktot == pytest.approx(ordinary + basin_rows)
    assert choice.ktot < 10.0


@pytest.mark.parametrize("tau", [4.67e-309, 1e308])
@pytest.mark.parametrize("several", [False, True])
def test_rate_clock_refuses_a_non_finite_increment(
    monkeypatch: pytest.MonkeyPatch, tau: float, several: bool
) -> None:
    """Under the rate clock an infinite increment or total is refused, not returned.

    A subnormal tau makes the row 1/tau overflow; a tau near the largest
    float makes the total so small that the BKL wait overflows.

    Gap: the ratchet never holds a basin at an extreme exit rate, and the
    loop's own finite-clock check does not see a step a live basin decides.
    """
    basin = LiveBasin(0, 0.0, 0, tau, frozenset({1}), frozenset({1}))
    rng = SimpleNamespace(random=_draws(0.5, 0.9))
    with pytest.raises(ValueError, match="No finite clock"):
        if several:
            compete_basins([basin], [], "rate", 0.0, rng=rng)
        else:
            compete_one_event(basin, [], "rate", 0.0, rng=rng)


@pytest.mark.parametrize("clock", ["rate", "queue"])
def test_event_touching_another_zone_is_refused(clock: str) -> None:
    """An event in one footprint and another live zone is refused.

    Gap: lint and the ratchet never place two live zones in one catalogue.
    """
    kept = (_SLOW.tau, _SLOW.exit_state, _FAST.tau, _FAST.exit_state)
    event = Ordinary(1.0, frozenset({1, 4}))
    with pytest.raises(ValueError, match="influence zone"):
        compete_basins(
            [_SLOW, _FAST], [event], clock, 10.0, rng=np.random.default_rng(0)
        )
    assert (_SLOW.tau, _SLOW.exit_state, _FAST.tau, _FAST.exit_state) == kept


def test_centres_within_the_union_radius_are_one_defect() -> None:
    """Centres joined by a chain of union-radius steps are one defect.

    Gap: lint does not split a cell into defects, and the ratchet has no
    two-defect geometry.
    """
    positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.4, 0.0, 0.0]])
    cell = np.eye(3) * 40.0
    components = centre_components(positions, cell, True, np.array([0, 1, 2]), 1.5)
    assert components == (frozenset({0, 1, 2}),)
    defects = split_defect_zones(positions, cell, True, np.array([0, 1, 2]), 1.5, 0.1)
    assert len(defects) == 1
    assert defects[0][0] == frozenset({0, 1, 2})


def test_separated_defects_have_disjoint_zones() -> None:
    """Two defects farther apart than their zones share no atom.

    Gap: lint does not build an influence zone, and the ratchet never places
    two defects.
    """
    positions = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    cell = np.eye(3) * 80.0
    defects = split_defect_zones(positions, cell, True, np.array([0, 1]), 1.0, 2.0)
    assert len(defects) == 2
    assert 0 in defects[0][0] and 0 not in defects[1][0]
    assert 1 in defects[1][0] and 1 not in defects[0][0]
    assert defects[0][1].isdisjoint(defects[1][1])


def test_overlapping_zones_are_not_separable() -> None:
    """Defects whose influence zones share an atom are refused.

    Gap: lint does not compare two influence zones, and the ratchet never
    brings two defects into contact.
    """
    positions = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    cell = np.eye(3) * 40.0
    shared = 2
    volumes = []
    for centre in (0, 1):
        ids = np.array([centre])
        volume = split_defect_zones(positions, cell, True, ids, 1.0, 2.0)[0][1]
        volumes.append(volume)
    assert shared in volumes[0] and shared in volumes[1]
    with pytest.raises(ValueError, match="not separable"):
        split_defect_zones(positions, cell, True, np.array([0, 1]), 1.0, 2.0)


def test_a_second_basin_keeps_the_first_draw() -> None:
    """Registering a second basin leaves the first basin's exit and drawn time.

    Gap: lint never holds two basins, and the ratchet does not register one.
    """
    blank = np.zeros((1, 3))
    first = LiveOneEvent(_SLOW, 1, blank, blank, np.array([1]), 0.2, 1, 1.0, blank)
    second = LiveOneEvent(_FAST, 3, blank, blank, np.array([3]), 0.2, 2, 1.0, blank)
    held = keep_other_draws([first], second)
    assert held[0] is first
    assert held[0].basin.tau == pytest.approx(_SLOW.tau)
    assert held[0].basin.exit_state == _SLOW.exit_state
    assert held[1].basin.tau == pytest.approx(_FAST.tau)
    assert held[1].basin.exit_state == _FAST.exit_state


def test_holding_a_second_draw_keeps_the_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second registered draw leaves the first basin's exit and drawn time.

    Gap: lint does not draw a basin, and the ratchet never registers two.
    """
    sim = LocalBasinLoop(KMC.__new__(KMC))
    sim.loggers = _RecordingLoggers()
    blank = np.zeros((1, 3))
    first = LiveOneEvent(_SLOW, 1, blank, blank, np.array([1]), 0.2, 1, 1.0, blank)
    sim._lives = [first]
    sim._basin_stop = None
    sim.rng = np.random.default_rng(0)
    sim.config = SimpleNamespace(
        basin=SimpleNamespace(one_event_clock_placeholder="queue"),
        control=SimpleNamespace(seed=0),
    )
    second = LiveBasin(0, 5.0, 1, 1.5, frozenset({8}), frozenset({8, 9}))
    monkeypatch.setattr(
        sim, "_defect_atoms", lambda explorer: (frozenset({8}), frozenset({8, 9}))
    )
    monkeypatch.setattr(
        loop_module, "hold_basin", lambda *args, **kwargs: (second, 5.0, blank)
    )
    monkeypatch.setattr(
        loop_module,
        "_live_exit_sampler",
        lambda explorer: (SimpleNamespace(hops=1.0), [1, 2]),
    )
    monkeypatch.setattr(
        sim,
        "_exit_geometry",
        lambda explorer, state, basin, hops: LiveOneEvent(
            basin, 8, blank, blank, np.array([8]), 0.1, 1, hops, blank
        ),
    )
    explorer = SimpleNamespace(
        connectivity_table=SimpleNamespace(df=None), cacheable=True
    )
    held = sim._hold_explored(explorer, 5.0, 0.3, blank)
    assert held is not None
    assert sim._lives[0] is first
    assert sim._lives[0].basin.tau == pytest.approx(_SLOW.tau)
    assert sim._lives[0].basin.exit_state == _SLOW.exit_state
    assert sim._lives[1].basin.tau == pytest.approx(1.5)
    assert sim._lives[1].basin.exit_state == 1
    assert sim._basin_stop is None


def test_an_inseparable_step_registers_no_basin() -> None:
    """A step whose defects are not separable registers no basin and does not move.

    Gap: lint does not execute a one-event step, and the ratchet never splits
    a cell.
    """
    positions = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    sim = LocalBasinLoop(KMC.__new__(KMC))
    sim._lives = []
    sim._basin_stop = None
    sim.loggers = _RecordingLoggers()
    sim.chain_detector = None
    sim.config = SimpleNamespace(
        eventsearch=SimpleNamespace(rmov=1.0),
        atomicenvironment=SimpleNamespace(rcut=2.0),
        basin=SimpleNamespace(explore_atoms=None),
    )
    sim.system = SimpleNamespace(
        positions=np.array(positions, copy=True), cell=np.eye(3) * 40.0, pbc=True
    )
    sim.atomic_environment = SimpleNamespace(noncrystal_ids=[0, 1])
    table = SimpleNamespace(table=pd.DataFrame({"atom_index": [0]}))
    delta = sim._form_one_event_step(1, 0.0, 1.25, (0, None, table))
    assert delta == pytest.approx(0.0)
    assert not sim._lives
    assert sim._basin_stop == "the defects are not separable"
    assert np.array_equal(sim.system.positions, positions)


def test_firing_one_basin_leaves_the_other(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> None:
    """Firing one basin removes only that basin; the other's atoms stay put.

    Gap: lint never reconstructs two basin exits, and the ratchet does not
    fire one.
    """
    sim, ref_idx, entry = _prepared(config_Cu, system_Cu, reference_table_Cu_fake)
    first = _held(ref_idx, entry, entry)
    other = LiveOneEvent(
        _SLOW,
        1,
        entry[:1].copy(),
        entry[:1].copy(),
        np.array([1]),
        0.2,
        ref_idx,
        1.0,
        entry,
    )
    landing = entry.copy()
    landing[0, 0] += 2.4
    landing[1, 0] += 8.0

    def reconstruct(idx: int, table: Any, **_: Any) -> _Ok:
        return _Ok(SimpleNamespace(min2_positions=landing, min2_etot=-2.0))

    sim._reconstruction_active_event = reconstruct  # type: ignore[method-assign]
    sim._lives = [other, first]
    sim._apply_live_exit(
        ActiveEventTable(sim.config, rate_constant=sim.rate_constant),
        CatalogueChoice(True, -1, 0.4, 5.0, 1.0, 1),
        4.0,
        ([], []),
    )
    assert len(sim._lives) == 1
    assert sim._lives[0] is other
    assert sim._lives[0].basin.tau == pytest.approx(_SLOW.tau)
    assert sim._lives[0].basin.exit_state == _SLOW.exit_state
    assert np.array_equal(sim.system.positions[1], entry[1])


def test_held_reference_is_protected_without_d_exit(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> None:
    """A held exit's reference is protected from purges with or without d_exit.

    Gap: smoke never purges a reference a live basin holds. Without d_exit the
    purge went ahead, and firing the basin then failed in add_events.
    """
    sim, ref_idx, entry = _prepared(config_Cu, system_Cu, reference_table_Cu_fake)
    assert sim.config.basin.d_exit is None
    live = _held(ref_idx, entry, entry.copy())
    sim._lives = [live]
    live.reference_key = sim._live_reference_key(ref_idx)
    assert not sim._held_references_changed([])
    assert sim._held_references_changed([ref_idx])
    table = reference_table_Cu_fake.table
    reference_table_Cu_fake.table = table[table["idx_ref"] != ref_idx]
    active = ActiveEventTable(sim.config, rate_constant=sim.rate_constant)
    original = active.table
    result, delta_t, *_ = sim._apply_live_exit(
        active, CatalogueChoice(True, -1, 0.4, 4.4, 1.0), 4.0, ([], [])
    )
    assert not result.is_ok() and sim._basin_stop
    assert sim._lives == [live] and active.table is original
    assert delta_t == pytest.approx(0.0)


def test_a_live_exit_keeps_the_warm_competitors_of_its_draw(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> None:
    """The warm rows raced against a held exit stay in the step report after it fires.

    Gap: smoke never fires a held basin beside the adaptive cache. The exit
    replaced the table first, so the report listed no warm competitor.
    """
    from tests.test_adaptive_cache import cache

    sim, ref_idx, entry = _prepared(config_Cu, system_Cu, reference_table_Cu_fake)
    sim.kmc.event_cache = cache()
    landing = entry.copy()
    landing[0, 0] += 0.5
    sim._reconstruction_active_event = lambda idx, table, **_: _Ok(  # type: ignore[method-assign]
        SimpleNamespace(min2_positions=landing, min2_etot=-2.0)
    )
    live = _held(ref_idx, entry, entry.copy())
    live.reference_key = sim._live_reference_key(ref_idx)
    sim._lives = [live]
    active = ActiveEventTable(sim.config, rate_constant=sim.rate_constant)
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
    result, *_ = sim._apply_live_exit(
        active, CatalogueChoice(True, -1, 0.4, 4.4, 1.0), 4.0, ([], [])
    )
    assert result.is_ok() and sim._exit_applied
    rows = sim.kmc._cache_step_info(active, 0)["adaptive_rows"]
    assert [(row["active_index"], row["id"], row["selected"]) for row in rows] == [
        (1, 0, False)
    ]
