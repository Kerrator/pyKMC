"""An executed event moves the atoms its saddle displaces outside rcut.

The refined saddle covers the whole system, and an active row keeps the rcut
neighbours of the central atom. The atoms outside rcut that the saddle displaces
by more than ``Reconstruction.saddle_disp_thr`` are kept beside them, as
displacements from the minimum. The tests run ``Refinement.execute`` ->
``KMC.add_active_events`` -> ``KMC._reconstruction_active_event`` with the PSR
match and the engine stubbed, and read the systems sent to the minimizer.
The live cases refine a basin exit, hold it, then fire it through the same
reconstruction code.
"""

from __future__ import annotations

import concurrent.futures
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import pykmc.refinement as refinement_module
from pykmc import System
from pykmc.basins.basin import BasinsGenericEvents, StateData
from pykmc.basins.connectivity import BasinStatesConnectivity
from pykmc.config import BasinConfig, ReconstructionConfig
from pykmc.event_table import ActiveEventTable
from pykmc.basins.live_basin import LiveBasin
from pykmc.basins.local_loop import (
    LiveOneEvent,
    LocalBasinLoop,
    compete_one_event,
    keep_other_draws,
)
from pykmc.info_simulation import info_active_events, info_refinements
from pykmc.kmc import KMC
from pykmc.psr import PSROutput
from pykmc.refinement import Refinement
from pykmc.result import ErrorType, EventRefinementOutput, Ok
from .conftest import make_rate_constant

_CELL = np.diag([20.0, 20.0, 20.0])
# Atom 0 is the central atom and atom 1 hops. Atoms 0-4 are the rcut neighbours.
# Atom 5 sits at the cell boundary and atom 6 is far away; both are outside rcut.
_MIN = np.array(
    [
        [10.0, 10.0, 10.0],
        [12.5, 10.0, 10.0],
        [10.0, 12.5, 10.0],
        [10.0, 10.0, 12.5],
        [7.5, 10.0, 10.0],
        [19.99, 10.0, 10.0],
        [10.0, 17.0, 10.0],
    ]
)
_RCUT = [4, 0, 3, 1, 2]  # the stored shell order matters
_SADDLE = _MIN.copy()
_SADDLE[1] = [13.75, 10.0, 10.0]
_SADDLE[5] = [0.04, 10.0, 10.0]  # +0.05 along x, across the boundary
_SADDLE[6] = [10.0, 17.001, 10.0]  # below the threshold
_FINAL = _MIN.copy()
_FINAL[1] = [15.0, 10.0, 10.0]
_OUTER_DISPLACEMENT = np.array([0.05, 0.0, 0.0])
_TOTAL_ENERGY = -10.0
_BARRIER = 0.5
_PUSH = 0.15


class _NeighborsList:
    """Neighbour list returning the fixed `rcut` list of the central atom."""

    def get_neighbors(self, cutoff_type: str, idx: int) -> np.ndarray:
        """Return the `rcut` list of the central atom."""
        return np.array(_RCUT)


class _IdentityPSR:
    """Point-set registration mapping the reference event onto itself."""

    @classmethod
    def create(cls, *args: Any, **kwargs: Any) -> "_IdentityPSR":
        """Mirror the strategy factory of `PointSetRegistration`."""
        return cls()

    def match_and_check(self, *args: Any, **kwargs: Any) -> Ok[PSROutput]:
        """Return the identity transformation."""
        return Ok(
            PSROutput(
                matching_score=0.0,
                rotation_matrix=np.eye(3),
                translation_matrix=np.zeros(3),
                permutation_matrix=np.arange(len(_RCUT)),
            )
        )


class _Manager:
    """Engine pool returning the refined saddle and the two minima."""

    def __init__(self) -> None:
        self.minimized: list[np.ndarray] = []
        self.saddles: list[np.ndarray] = []
        self.min1 = _MIN.copy()
        self.saddle = _SADDLE
        self.e_saddle = _TOTAL_ENERGY + _BARRIER

    def get_total_energy(self, positions: np.ndarray) -> concurrent.futures.Future:
        """Return the source energy for absorbing-row refinement."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(_TOTAL_ENERGY)
        return future

    def partn_refine(self, **kwargs: Any) -> concurrent.futures.Future:
        """Return the saddle of the whole system."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(
            Ok(
                EventRefinementOutput(
                    central_atom_index=kwargs["central_atom_idx"],
                    saddle_positions=self.saddles.pop(0)
                    if self.saddles
                    else self.saddle.copy(),
                    E_saddle=self.e_saddle,
                    refined="T",
                )
            )
        )
        return future

    def group_minimize_with_results(
        self, config: Any, positions: np.ndarray, types: Any
    ) -> tuple[np.ndarray, float]:
        """Record the system and return the first minimum, then the second."""
        self.minimized.append(np.array(positions))
        minimum = self.min1 if len(self.minimized) == 1 else _FINAL
        return minimum.copy(), _TOTAL_ENERGY


def _config(saddle_disp_thr: float) -> SimpleNamespace:
    return SimpleNamespace(
        # refine_thr above 1 puts the only reference event under the threshold
        control=SimpleNamespace(recycle=False, refine_thr=2.0, seed=None),
        eventsearch=SimpleNamespace(
            refined_energy_thr=0.1, refine_style="partn", active_volume=False
        ),
        psr=SimpleNamespace(style="ira", matching_score_thr=0.4),
        ira=SimpleNamespace(),
        atomicenvironment=SimpleNamespace(atom_coloring_mode="full"),
        rateconstant=SimpleNamespace(style="constant", k0=10.0, T=300.0),
        reconstruction=SimpleNamespace(
            push_fraction=_PUSH, saddle_disp_thr=saddle_disp_thr
        ),
        frozen_atoms=None,
    )


def _reference_events(
    minimum: np.ndarray = _MIN, saddle: np.ndarray = _SADDLE, final: np.ndarray = _FINAL
) -> pd.DataFrame:
    """One reference event on the rcut neighbours."""
    return pd.DataFrame(
        [
            {
                "event_id": "env",
                "idx_ref": 0,
                "initial_positions": minimum[_RCUT].copy(),
                "types": ["Ni"] * len(_RCUT),
                "move_atom_idx": 1,
                "saddle_positions": saddle[_RCUT].copy(),
                "final_positions": final[_RCUT].copy(),
                "sym_matrix": [np.eye(3)],
                "sym_perm": [np.arange(len(_RCUT))],
                "energy_barrier": _BARRIER,
                "k": 1.0,
                "k_pref": 10.0,
            }
        ]
    )


_EVENT = (_MIN, _SADDLE, _FINAL)
_PERIODIC = (True, True, True)


def _example_kmc(
    saddle_disp_thr: float = 0.01,
    event: tuple[np.ndarray, np.ndarray, np.ndarray] = _EVENT,
    pbc: tuple[bool, bool, bool] = _PERIODIC,
) -> tuple[KMC, _Manager]:
    """One source cell and one local event (minimum, saddle, final)."""
    config = _config(saddle_disp_thr)
    minimum, saddle, _ = event
    system = System(
        types=np.array(["Ni"] * len(minimum)),
        positions=minimum.copy(),
        cell=_CELL.copy(),
        pbc=np.array(pbc),
        index=np.arange(len(minimum)),
    )
    manager = _Manager()
    manager.min1, manager.saddle = minimum.copy(), saddle
    kmc = KMC(config)
    kmc.system = system
    kmc.manager = manager
    kmc.neighbors_list = _NeighborsList()
    kmc.reference_table = SimpleNamespace(table=_reference_events(*event))
    kmc.rate_constant = make_rate_constant(config)
    kmc.active_table = ActiveEventTable(config, kmc.rate_constant)
    return kmc, manager


def _refined_kmc(
    monkeypatch: pytest.MonkeyPatch,
    saddle_disp_thr: float = 0.01,
    event: tuple[np.ndarray, np.ndarray, np.ndarray] = _EVENT,
    pbc: tuple[bool, bool, bool] = _PERIODIC,
) -> tuple[KMC, _Manager]:
    """Refine the event (minimum, saddle, final) on central atom 0 and store its row."""
    monkeypatch.setattr(refinement_module, "PointSetRegistration", _IdentityPSR)
    kmc, manager = _example_kmc(saddle_disp_thr, event, pbc)
    atomic_environment = Mock()
    atomic_environment.get_atoms_with_id.return_value = [0]
    refinement = Refinement(
        kmc.config, Mock(), kmc.system, kmc.neighbors_list, atomic_environment, manager
    )
    refinement.execute(_reference_events(*event), _TOTAL_ENERGY)
    kmc.add_active_events(refinement.get_successes_results())
    assert len(kmc.active_table.table) == 1
    return kmc, manager


def test_refined_row_keeps_displaced_outer_atoms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row keeps atom 5 as a minimum-image displacement, and not atom 6."""
    kmc, _ = _refined_kmc(monkeypatch)
    _assert_refined_row(kmc.active_table.table.loc[0])


def _assert_refined_row(row: pd.Series) -> None:
    """Check the shell order and the outer atom's minimum-image displacement."""
    np.testing.assert_array_equal(row.at["outer_atoms"], [5])
    np.testing.assert_allclose(
        row.at["outer_saddle_displacements"], [_OUTER_DISPLACEMENT], atol=1e-12
    )
    np.testing.assert_array_equal(row.at["neighbors"], _RCUT)
    np.testing.assert_allclose(row.at["saddle_positions"], _SADDLE[_RCUT])


def test_threshold_decides_which_outer_atoms_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lower threshold keeps atom 6, a higher one keeps no outer atom."""
    kmc, _ = _refined_kmc(monkeypatch, saddle_disp_thr=0.0005)
    np.testing.assert_array_equal(kmc.active_table.table.at[0, "outer_atoms"], [5, 6])

    kmc, _ = _refined_kmc(monkeypatch, saddle_disp_thr=0.1)
    assert len(kmc.active_table.table.at[0, "outer_atoms"]) == 0


def _exit_explorer(sim: LocalBasinLoop, path: str) -> BasinsGenericEvents:
    """Build a single landing with a known refined move."""
    kmc = sim.kmc
    kmc.config.experimental = SimpleNamespace(local_basins=True)
    kmc.config.control.disp_thr = 0.05
    kmc.config.basin = BasinConfig(
        one_event_placeholder=True,
        one_event_clock_placeholder="queue",
        whole_defect_volume_placeholder=True,
        d_exit=None if path == "legacy" else 1.0,
    )
    sim.rng = np.random.default_rng(1)
    kmc.total_energy = _TOTAL_ENERGY
    kmc.loggers = Mock()
    kmc.reference_table.table.at[0, "idx_ref"] = 7
    basin = BasinsGenericEvents(
        kmc.config, kmc.reference_table, set(), kmc.manager, kmc.rate_constant
    )
    basin._deferred_states = set()
    basin._exit_excluded_states = set()
    final = deepcopy(kmc.system)
    final.update_positions(_FINAL.copy())
    basin.states = {
        0: StateData(
            deepcopy(kmc.system), object(), kmc.neighbors_list, transient=True
        ),
        1: StateData(final, None, None),
    }
    target = 2 if path == "transplanted" else 1
    table = basin.connectivity_table = BasinStatesConnectivity()
    refs = [7]
    if path == "parallel":
        # Identical shells, two different outer saddles, one true duplicate.
        refs = [8, 7, 9]
        kmc.reference_table.table = pd.concat(
            [kmc.reference_table.table.assign(idx_ref=k) for k in refs],
            ignore_index=True,
        )
        other = _SADDLE.copy()
        other[5, 1] += 1.0
        kmc.manager.saddles = [other, _SADDLE.copy(), _SADDLE.copy()]
    for ref in refs:
        table.add_connectivity(
            0, target, ref, 0, 0, False, _BARRIER, 1.0, _BARRIER, 1.0
        )
    return basin


def _fire_refined_exit(kmc: KMC, path: str) -> Any:
    """Fire the held move after refinement."""
    sim = LocalBasinLoop(kmc)
    basin = _exit_explorer(sim, path)
    table = basin.connectivity_table
    assert basin.refine_absorbing(kmc.system).is_ok()
    if path == "parallel":
        assert basin.collapse_duplicate_rows() == 1
        assert list(table.df.event_connexion) == [8, 7]
    if path == "transplanted":  # a deferred landing folded onto an already known exit
        table.change_state_index(2, 1)
        basin._transplant_saddles(2, 1)
    assert sim._hold_explored(basin, 0.0, 0.2, _MIN.copy()) is not None
    (move,) = sim._lives
    if path != "legacy":
        assert 5 in move.basin.zone and 5 not in move.basin.footprint
        assert 6 not in move.basin.zone
    choice = compete_one_event(
        move.basin, [], "queue", 0.0, rng=np.random.default_rng(0)
    )
    result, *_ = sim._apply_live_exit(kmc.active_table, choice, 0.0, ([], []))
    assert kmc.active_table.table.at[0, "num_reference_event"] == 7
    return result


@pytest.mark.parametrize(
    "path", ["ordinary", "live", "transplanted", "parallel", "legacy"]
)
def test_execution_moves_outer_atoms_to_the_saddle(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """Ordinary and displacement-tracked live exits carry the same outer atoms.

    Gap: smoke never follows a periodic outer displacement through a held
    exit or a deferred merge. Without displacement tracking a hold stays local.
    """
    if path == "ordinary":
        kmc, manager = _refined_kmc(monkeypatch)
        result = kmc._reconstruction_active_event(0, kmc.active_table)
    else:
        monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
        kmc, manager = _example_kmc()
        result = _fire_refined_exit(kmc, path)

    assert result.is_ok()
    toward_min1, toward_min2 = manager.minimized
    # The hopping atom is pushed toward each minimum.
    np.testing.assert_allclose(toward_min1[1], [13.75 - _PUSH * 1.25, 10.0, 10.0])
    np.testing.assert_allclose(toward_min2[1], [13.75 + _PUSH * 1.25, 10.0, 10.0])
    row = kmc.active_table.table.loc[0]
    assembled_saddle = _SADDLE.copy()
    if path == "legacy":
        np.testing.assert_array_equal(row.at["neighbors"], _RCUT)
        assert row.at["outer_atoms"] is None or not len(row.at["outer_atoms"])
        np.testing.assert_allclose(toward_min1[5], _MIN[5])
        np.testing.assert_allclose(toward_min2[5], _MIN[5])
        assembled_saddle[5] = _MIN[5]
    else:
        # Atom 5 crosses the boundary. It has no target on the second push.
        np.testing.assert_allclose(toward_min1[5], [0.04 - _PUSH * 0.05, 10.0, 10.0])
        np.testing.assert_allclose(toward_min2[5], _SADDLE[5])
        _assert_refined_row(row)
    # Atom 6 is under the threshold and never moves.
    np.testing.assert_allclose(toward_min1[6], _MIN[6])
    np.testing.assert_allclose(toward_min2[6], _MIN[6])
    assembled_saddle[6] = _MIN[6]
    np.testing.assert_allclose(result.ok_value().saddle_positions, assembled_saddle)
    np.testing.assert_allclose(
        kmc.system.positions, _MIN if path == "ordinary" else _FINAL
    )


@pytest.mark.parametrize(
    ("path", "relaxed_x", "blocked"),
    [("live", 0.10, True), ("live", 0.01, False), ("legacy", 0.01, False)],
)
def test_trigger_checks_the_outer_source_before_formation(
    monkeypatch: pytest.MonkeyPatch, path: str, relaxed_x: float, blocked: bool
) -> None:
    """Refuse a wrong trigger source even when the local shell matches.

    Gap: lint and smoke never recover a different minimum on outer atoms alone.
    """
    kmc, manager = _refined_kmc(monkeypatch)
    sim = LocalBasinLoop(kmc)
    _exit_explorer(sim, path)
    kmc.config.psr.matching_score_thr = 0.05
    manager.min1[5, 0] = relaxed_x
    # Ordinary reconstruction checks the whole cell, so it refuses a wrong
    # outer source as a bad placement before any trigger sees it.
    result = kmc._reconstruction_active_event(0, kmc.active_table)
    if blocked:
        assert result.err_value().type is ErrorType.RECONSTRUCTION_INVALID_PLACEMENT
        return
    assert result.is_ok()
    # When no hold forms, a valid trigger may take its ordinary move.
    monkeypatch.setattr(sim, "_try_form_one_event", lambda *args: None)
    dt = sim._form_one_event_step(1, 2e-12, 0.2, (0, result, kmc.active_table))
    assert dt == pytest.approx(0.2)
    assert not sim._lives and not sim._basin_stop
    np.testing.assert_allclose(kmc.system.positions, _FINAL)
    assert kmc.total_energy == pytest.approx(_TOTAL_ENERGY)


@pytest.mark.parametrize(
    "touch",
    ["disjoint", "outer", "source", "product", "image", "nan", "energy", "missing"],
)
def test_declined_trigger_installs_the_returned_minimum_beside_a_hold(
    monkeypatch: pytest.MonkeyPatch, touch: str
) -> None:
    """Install the full ordinary product or stop without disturbing another draw.

    Gap: the ratchet never declines a second formation with a retained outer
    atom while an unrelated live event waits to fire.
    """
    kmc, manager = _refined_kmc(monkeypatch)
    sim = LocalBasinLoop(kmc)
    _exit_explorer(sim, "live")
    kmc.config.eventsearch.rmov = 1.0
    kmc.config.atomicenvironment.rcut = 2.0
    kmc.atomic_environment = SimpleNamespace(noncrystal_ids=[0, 6])
    ids = frozenset({6})
    zone = ids | {5} if touch == "outer" else ids
    other = LiveOneEvent(
        LiveBasin(0, 2.0, 1, 100.0, ids, zone),
        6,
        _MIN[[6]],
        _MIN[[6]],
        np.array([6]),
        0.2,
        7,  # the held exit names a live reference
        1.0,
        _MIN.copy(),
    )
    sim._lives = [other]
    prior = kmc.system.positions.copy()
    manager.min1[5, 0] = 0.01
    if touch == "source":
        manager.min1[6, 1] += 0.02
    result = kmc._reconstruction_active_event(0, kmc.active_table)
    assert result.is_ok()
    product = result.ok_value().min2_positions
    result.ok_value().min2_etot = _TOTAL_ENERGY - 0.2
    product[5, 0] = 0.20  # +0.21 across the periodic boundary
    expected = product.copy()
    if touch == "product":
        product[6, 1] += 0.02
    if touch == "image":
        product[6, 1] -= _CELL[1, 1]
    if touch == "nan":
        product[4, 0] = np.nan
    if touch == "energy":
        result.ok_value().min2_etot = np.inf
    if touch == "missing":
        result.ok_value().min2_positions = product[:-1]

    def decline(
        step: int, now: float, dt: float, entry: np.ndarray, *args: Any
    ) -> None:
        np.testing.assert_allclose(entry, manager.min1, rtol=0, atol=1e-12)

    monkeypatch.setattr(sim, "_try_form_one_event", decline)
    dt = sim._form_one_event_step(1, 2e-12, 0.2, (0, result, kmc.active_table))
    blocked = touch not in {"image", "disjoint"}
    assert bool(sim._basin_stop) is blocked
    assert dt == pytest.approx(0.0 if blocked else 0.2)
    np.testing.assert_allclose(
        kmc.system.positions, prior if blocked else expected, rtol=0, atol=1e-12
    )
    assert len(sim._lives) == 1 and sim._lives[0] is other
    assert other.basin.formed_at + other.basin.tau == pytest.approx(102.0)
    assert kmc.total_energy == pytest.approx(
        _TOTAL_ENERGY if blocked else _TOTAL_ENERGY - 0.2
    )


@pytest.mark.parametrize(
    ("fault", "valid"), [("clean", True), ("outer", False), ("protected", False)]
)
def test_ordinary_winner_beside_a_hold(
    monkeypatch: pytest.MonkeyPatch, fault: str, valid: bool
) -> None:
    """Check actual minima before returning a nontriggering ordinary winner.

    A winner whose first minimum misses its source is a bad placement: its row
    is dropped and the race drawn again, leaving the held draw as it was.

    Gap: the examples do not race a disjoint ordinary row against a held exit.
    """
    kmc, manager = _refined_kmc(monkeypatch)
    sim = LocalBasinLoop(kmc)
    _exit_explorer(sim, "live")
    kmc.config.psr.matching_score_thr = 0.05
    ids = frozenset({6})
    other = LiveOneEvent(
        LiveBasin(0, 2.0, 1, 100.0, ids, ids),
        6,
        _MIN[[6]],
        _MIN[[6]],
        np.array([6]),
        0.2,
        7,
        1.0,
        _MIN.copy(),
    )
    sim._lives = [other]
    sim._now_ps = 2.0
    choice = SimpleNamespace(fires_basin=False, index=0, delta_t=0.2, ktot=1.0)
    draws = []

    def compete(*args: Any, **kwargs: Any) -> SimpleNamespace:
        draws.append(len(kmc.active_table.table))
        if len(draws) > 1:
            raise ValueError("drawn again")
        return choice

    monkeypatch.setattr("pykmc.basins.local_loop.compete_basins", compete)
    if fault == "outer":
        manager.min1[5, 0] = 19.929
    elif fault == "protected":
        manager.min1[6, 0] += 0.2
    result, dt, *_ = sim._reconstruction_with_live_basin(kmc.active_table)
    assert result.is_ok() == valid
    assert draws == ([1] if valid else [1, 0])
    assert sim._basin_stop == (None if valid else "drawn again")
    assert dt == pytest.approx(0.2 if valid else 0.0)
    assert len(sim._lives) == 1 and sim._lives[0] is other
    np.testing.assert_allclose(kmc.system.positions, _MIN, rtol=0, atol=1e-12)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "identity", "prefactor"])
def test_reference_change_stops_before_firing(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """A held draw cannot be rebound to another event under the same ID.

    Gap: the examples do not remove or replace a reference between formation
    and execution of a live displacement exit.
    """
    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
    kmc, _manager = _example_kmc()
    sim = LocalBasinLoop(kmc)
    basin = _exit_explorer(sim, "live")
    assert basin.refine_absorbing(kmc.system).is_ok()
    assert sim._hold_explored(basin, 0.0, 0.2, _MIN.copy()) is not None
    (move,) = sim._lives
    prior = kmc.system.positions.copy()
    active = kmc.active_table.table
    refs = kmc.reference_table.table
    if fault == "missing":
        kmc.reference_table.table = refs.iloc[0:0]
    elif fault == "duplicate":
        kmc.reference_table.table = pd.concat([refs, refs], ignore_index=True)
    elif fault == "identity":
        refs.at[0, "event_id"] = "another"
    else:
        refs.at[0, "k_pref"] *= 4
    choice = compete_one_event(
        move.basin, [], "queue", 0.0, rng=np.random.default_rng(0)
    )
    result, dt, *_ = sim._apply_live_exit(kmc.active_table, choice, 0.0, ([], []))
    assert not result.is_ok() and "reference" in sim._basin_stop
    assert kmc.active_table.table is active
    assert len(sim._lives) == 1 and sim._lives[0] is move
    assert dt == pytest.approx(0.0)
    assert kmc.total_energy == pytest.approx(_TOTAL_ENERGY)
    np.testing.assert_allclose(kmc.system.positions, prior, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("relaxed_x", "valid"), [(0.01, True), (19.929, False)])
@pytest.mark.parametrize("spectator_shift", [0.0, 20.0, 0.5e-12, 2.0e-12, 0.5])
def test_held_source_is_the_saved_minimum_not_the_partial_restoration(
    monkeypatch: pytest.MonkeyPatch,
    relaxed_x: float,
    valid: bool,
    spectator_shift: float,
) -> None:
    """Compare the first minimum with the saved transient across a periodic face.

    Gap: lint and the ratchet never distinguish a partial restoration from
    the saved source on an outer atom while a second draw is pending.
    """
    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
    kmc, manager = _example_kmc()
    sim = LocalBasinLoop(kmc)
    explorer = _exit_explorer(sim, "live")
    assert explorer.refine_absorbing(kmc.system).is_ok()
    kmc.config.psr.matching_score_thr = 0.05
    assert sim._hold_explored(explorer, 2.0, 0.2, _MIN.copy()) is not None
    (move,) = sim._lives
    assert 5 in move.basin.zone and 5 not in move.basin.footprint
    # Another draw has no shared atom. Preserve it even on a source mismatch.
    other_ids = frozenset({6})
    other = LiveOneEvent(
        LiveBasin(0, 2.0, 1, 100.0, other_ids, other_ids),
        6,
        _MIN[[6]],
        _MIN[[6]],
        np.array([6]),
        0.2,
        7,
        1.0,
        _MIN.copy(),
    )
    sim._lives = keep_other_draws(sim._lives, other)
    before = _MIN.copy()
    before[5, 0] = 19.945  # within the footprint threshold of 19.99
    kmc.system.update_positions(before.copy())
    manager.min1[5, 0] = relaxed_x
    # The saved source check is local. Independently protect the second
    # draw even when only the uninstalled first minimum crosses its zone.
    manager.min1[6, 1] += spectator_shift
    choice = compete_one_event(
        move.basin, [], "queue", 2.0, rng=np.random.default_rng(0)
    )
    result, dt, *_ = sim._apply_live_exit(kmc.active_table, choice, 2.0, ([], []))
    if spectator_shift in (2.0e-12, 0.5):
        assert not result.is_ok() and "touches" in sim._basin_stop
        assert not sim._exit_applied and dt == pytest.approx(0.0)
        assert len(sim._lives) == 2 and sim._lives[0] is move and sim._lives[1] is other
        assert kmc.total_energy == pytest.approx(_TOTAL_ENERGY)
        np.testing.assert_allclose(kmc.system.positions, before, rtol=0, atol=1e-12)
        return
    assert sim._exit_applied
    assert len(sim._lives) == 1 and sim._lives[0] is other
    assert other.basin.tau == pytest.approx(100.0)
    if valid:
        assert result.is_ok() and dt == pytest.approx(choice.delta_t)
        np.testing.assert_allclose(kmc.system.positions, _FINAL)
    else:
        assert not result.is_ok()
        assert result.err_value().type == ErrorType.RECONSTRUCTION_INVALID_MIN1
        assert dt == pytest.approx(0.0)
        assert kmc.total_energy == pytest.approx(_TOTAL_ENERGY)
        np.testing.assert_allclose(kmc.system.positions, before)


@pytest.mark.parametrize("warm", [False, True], ids=["ordinary", "warm"])
@pytest.mark.parametrize("states", [1, 2])
@pytest.mark.parametrize(
    ("saved", "partial", "valid"), [(0.020, 0.065, True), (0.065, 0.020, False)]
)
def test_held_shell_is_checked_against_the_saved_minimum(
    monkeypatch: pytest.MonkeyPatch,
    saved: float,
    partial: float,
    valid: bool,
    states: int,
    warm: bool,
) -> None:
    """Check every shell atom of a held exit on the saved transient, with no outer atom.

    Gap: lint and the ratchet never move a shell atom outside the footprint
    between holding a displacement exit and firing it, nor fire a warm exit.
    """
    from pykmc.adaptive_cache import AdaptiveCache, CheckedLanding
    from pykmc.config import EventCacheConfig

    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
    kmc, manager = _example_kmc(saddle_disp_thr=0.1)
    sim = LocalBasinLoop(kmc)
    explorer = _exit_explorer(sim, "live")
    exit_key = (0, 1, 0, 7, 0)
    if states == 2:
        # State 1 differs from state 0 by atom 6, moved within saddle_disp_thr
        # so the outer set stays empty; the exit leaves state 1.
        mid = deepcopy(kmc.system)
        moved = _MIN.copy()
        moved[6, 0] += 0.08
        mid.update_positions(moved)
        explorer.states = {
            0: explorer.states[0],
            1: StateData(mid, object(), kmc.neighbors_list, transient=True),
            2: StateData(explorer.states[1].system, None, None),
        }
        table = explorer.connectivity_table = BasinStatesConnectivity()
        table.add_connectivity(0, 1, 7, 6, 0, True, 0.1, 50.0, 0.1, 50.0)
        table.add_connectivity(1, 0, 7, 6, 0, True, 0.1, 50.0, 0.1, 50.0)
        table.add_connectivity(1, 2, 7, 0, 0, False, _BARRIER, 1.0, _BARRIER, 1.0)
        exit_key = (1, 2, 0, 7, 0)
    assert explorer.refine_absorbing(kmc.system).is_ok()
    kmc.config.psr.matching_score_thr = 0.05
    if warm:
        kmc.config.control.basin = True
        kmc.config.experimental = SimpleNamespace(
            local_basins=True, adaptive_basins=True
        )
        kmc.config.eventcache = EventCacheConfig(
            enabled=True, strategy="adaptive_refine"
        )
        cache = kmc.event_cache = AdaptiveCache(kmc.config, _CELL, np.ones(3, bool))
        source = explorer.states[exit_key[0]].system.positions
        explorer.exit_landings[exit_key] = CheckedLanding(
            source.copy(), _FINAL.copy(), np.empty(0, int), 0.0, _BARRIER, 7, 0
        )
        manager.group_get_total_energy = lambda **kwargs: _TOTAL_ENERGY + _BARRIER
    assert sim._hold_explored(explorer, 2.0, 0.2, _MIN.copy()) is not None
    (move,) = sim._lives
    assert (move.checked_landing is not None) == warm
    assert move.outer_atoms is None or len(move.outer_atoms) == 0
    assert 4 in move.neighbors and 4 not in move.basin.footprint
    assert 4 in move.basin.zone
    # Atom 4 is not put back, so the first minimum is `saved` from the saved
    # transient and `partial` from the partly restored cell.
    before = move.from_positions.copy()
    before[4, 0] += saved - partial
    kmc.system.update_positions(before.copy())
    manager.min1 = move.from_positions.copy()
    manager.min1[4, 0] += saved
    choice = compete_one_event(
        move.basin, [], "queue", 2.0, rng=np.random.default_rng(0)
    )
    result, dt, *_ = sim._apply_live_exit(kmc.active_table, choice, 2.0, ([], []))
    if valid:
        assert result.is_ok() and dt == pytest.approx(choice.delta_t)
        assert sim._exit_applied and not sim._lives and sim._basin_stop is None
        if warm:
            check = cache.executions[-1]
            assert check["basin_exit"] and check["passed"]
            assert check["source_error_A"] == pytest.approx(saved)
        np.testing.assert_allclose(kmc.system.positions, _FINAL)
        return
    assert dt == pytest.approx(0.0)
    assert kmc.total_energy == pytest.approx(_TOTAL_ENERGY)
    np.testing.assert_allclose(kmc.system.positions, before, rtol=0, atol=1e-12)
    if warm:
        # A warm exit that missed its saved source stops before firing.
        assert "saved landing" in sim._basin_stop
        assert f"missed its source by {saved:.3f} A" in sim._basin_stop
        assert not sim._exit_applied and sim._lives == [move]
        return
    assert result.err_value().type == ErrorType.RECONSTRUCTION_INVALID_MIN1
    assert result.err_value().variables["delr1"] == pytest.approx(saved)
    assert sim._exit_applied and not sim._lives


@pytest.mark.parametrize("clock", ["queue", "rate"])
@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "source",
        "product",
        "background",
        "drop",
        "failed",
        "barrier",
        "saved_source",
    ],
)
def test_held_adaptive_landing(
    monkeypatch: pytest.MonkeyPatch, clock: str, fault: str
) -> None:
    """Only the selected channel's endpoints survive a delay and an unrelated move.

    Gap: The ordinary execution tests use current-step guards. They cannot
    detect a stale lookup, contact at a held exit or a changed energy drop.
    """
    from pykmc.adaptive_cache import AdaptiveCache, CheckedLanding
    from pykmc.config import EventCacheConfig

    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
    monkeypatch.setattr(
        "pykmc.basins.local_loop.rejection_free", lambda rates, rng: (0, 0.3, rates[0])
    )
    kmc, manager = _example_kmc()
    sim = LocalBasinLoop(kmc)
    basin = _exit_explorer(sim, "live")
    kmc.config.basin.one_event_clock_placeholder = clock
    kmc.config.control.basin = True
    kmc.config.experimental = SimpleNamespace(local_basins=True, adaptive_basins=True)
    kmc.config.eventcache = EventCacheConfig(enabled=True, strategy="adaptive_refine")
    cache = kmc.event_cache = AdaptiveCache(kmc.config, _CELL, np.ones(3, bool))
    assert basin.refine_absorbing(kmc.system).is_ok()
    guard = CheckedLanding(
        _MIN.copy(), _FINAL.copy(), np.empty(0, int), 0.0, _BARRIER, 7, 0
    )
    basin.exit_landings[(0, 1, 0, 7, 0)] = guard
    assert sim._hold_explored(basin, 0.0, 0.2, _MIN.copy()) is not None
    (live,) = sim._lives
    assert live.checked_landing is guard and 6 not in live.basin.zone
    basin.exit_landings.clear()
    cache.take_step_info()
    assert not cache.guards and cache.guard_bytes == 0

    prior, product = _MIN.copy(), _FINAL.copy()
    prior[6, 0] += 1.0
    product[6, 0] += 1.0
    if fault == "saved_source":
        kmc.config.psr.matching_score_thr = 0.05
        guard.initial[5, 1] += 0.03
        prior[5, 1] += 0.03
    kmc.system.update_positions(prior.copy())
    start = prior.copy()
    if fault == "saved_source":
        start[5, 1] += 0.03
    if fault == "source":
        start[5, 1] += 0.08
    if fault == "product":
        product[5, 1] += 0.08
    if fault == "background":
        product[6, 0] -= 1.0
    if fault == "failed":
        product[1, 1] += 1.0
    # An independent event can offset both absolute energies equally.
    ends = iter([(start, -9.0), (product, -9.01 if fault == "drop" else -9.0)])
    manager.group_minimize_with_results = lambda **kwargs: next(ends)
    manager.group_get_total_energy = lambda **kwargs: (
        -8.49 if fault == "barrier" else -8.5
    )
    choice = compete_one_event(live.basin, [], clock, 0.0, rng=np.random.default_rng(0))
    result, dt, *_ = sim._apply_live_exit(kmc.active_table, choice, 0.0, ([], []))
    if fault == "none":
        assert result.is_ok() and dt == choice.delta_t and not sim._lives
        assert cache.executions[-1]["basin_exit"] and cache.executions[-1]["passed"]
        np.testing.assert_allclose(kmc.system.positions, product)
    else:
        assert not result.is_ok() and dt == 0.0
        assert sim._lives[0] is live and not sim._exit_applied
        assert kmc.active_table.table.empty
        assert kmc.total_energy == _TOTAL_ENERGY and "saved landing" in sim._basin_stop
        np.testing.assert_allclose(kmc.system.positions, prior)


def test_exit_outer_atom_conflict_rolls_back_the_second_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outer-only overlap leaves the prior draw, clock and coordinates untouched.

    Gap: smoke never discovers an overlap after placing the trigger minimum.
    """
    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
    kmc, _ = _example_kmc()
    sim = LocalBasinLoop(kmc)
    explorer = _exit_explorer(sim, "live")
    assert explorer.refine_absorbing(kmc.system).is_ok()
    shared = frozenset({5})
    point = _MIN[[5]]
    other = LiveOneEvent(
        LiveBasin(0, 0.0, 1, 2.0, shared, shared),
        5,
        point,
        point,
        np.array([5]),
        0.2,
        7,
        1.0,
        _MIN.copy(),
    )
    # The initial volumes do not meet. Only the refined outer atom touches.
    kmc.config.eventsearch.rmov = 1.0
    kmc.config.atomicenvironment.rcut = 2.0
    kmc.atomic_environment = SimpleNamespace(noncrystal_ids=[0, 5])
    sim._lives = [other]
    pre = _MIN.copy()
    pre[0, 0] -= 0.02
    kmc.system.update_positions(pre.copy())
    row = {"atom_index": 0, "num_reference_event": 7, "neighbors": np.array(_RCUT)}
    table = SimpleNamespace(table=pd.DataFrame([row]))
    selected = Ok(
        SimpleNamespace(
            min1_positions=_MIN.copy(),
            min2_positions=_FINAL.copy(),
            min2_etot=_TOTAL_ENERGY,
        )
    )
    monkeypatch.setattr(
        sim,
        "_try_form_one_event",
        lambda step, *rest: sim._hold_explored(explorer, *rest),
    )
    dt = sim._form_one_event_step(1, 0.0, 0.2, (0, selected, table))
    assert dt == pytest.approx(0.0) and sim._basin_stop
    assert len(sim._lives) == 1 and sim._lives[0] is other
    np.testing.assert_allclose(kmc.system.positions, pre)
    assert kmc.total_energy == pytest.approx(_TOTAL_ENERGY)
    # In reverse order the newly held outer atom must already be protected.
    sim._lives = []
    sim._basin_stop = None
    assert sim._hold_explored(explorer, 0.0, 0.2, _MIN.copy()) is not None
    with pytest.raises(ValueError):
        keep_other_draws(sim._lives, other)


@pytest.mark.parametrize("bad", ["missing", "nonfinite"])
def test_an_unverified_exit_cannot_be_held(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """A live build with an unverified saddle leaves the ordinary move available.

    Gap: smoke never loses an outer coordinate or a refinement in a held exit.
    """
    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
    kmc, manager = _example_kmc()
    sim = LocalBasinLoop(kmc)
    explorer = _exit_explorer(sim, "parallel")
    if bad == "missing":
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_exception(RuntimeError("refinement unavailable"))
        refine = manager.partn_refine
        replies = iter([refine(central_atom_idx=0), future, refine(central_atom_idx=0)])
        monkeypatch.setattr(manager, "partn_refine", lambda **kwargs: next(replies))
    else:
        manager.saddles[-1][5, 0] = np.nan
    assert not explorer.refine_absorbing(kmc.system).is_ok()
    assert not explorer.cacheable
    assert len(sim._lives) == 0
    np.testing.assert_allclose(kmc.system.positions, _MIN)


def test_carried_row_displaces_outer_atoms_from_where_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outer atom that moved since the refinement is displaced from its new place."""
    kmc, manager = _refined_kmc(monkeypatch)
    moved = _MIN.copy()
    moved[5] = [19.99, 11.0, 10.0]
    kmc.system.update_positions(moved)
    manager.min1 = moved

    assert kmc._reconstruction_active_event(0, kmc.active_table).is_ok()

    toward_min1, toward_min2 = manager.minimized
    np.testing.assert_allclose(toward_min1[5], [0.04 - _PUSH * 0.05, 11.0, 10.0])
    np.testing.assert_allclose(toward_min2[5], [0.04, 11.0, 10.0])
    np.testing.assert_allclose(kmc.system.positions, moved)


def _two_placements(
    monkeypatch: pytest.MonkeyPatch, k: tuple[float, float] = (3.0, 1.0)
) -> tuple[KMC, _Manager, ActiveEventTable]:
    """Place linked references 10 and 11. Only the first carries outer atom 5.

    The first draw picks reference 10. A minimization belongs to that
    placement when atom 5 sits near its saddle position.
    """
    kmc, manager = _refined_kmc(monkeypatch)
    kmc.config.psr.matching_score_thr = 0.1
    kmc.loggers = Mock()
    kmc.reference_table.table = pd.DataFrame(
        {"idx_ref": [10, 11], "idx_backward": [11, 10], "event_id": ["a", "b"]}
    )
    rows = kmc.active_table
    rows.table = pd.concat([rows.table, rows.table], ignore_index=True).assign(
        num_reference_event=[10, 11], k=list(k)
    )
    rows.table.at[1, "outer_atoms"] = np.array([], dtype=int)
    kmc.rng = SimpleNamespace(random=lambda: 0.25)
    return kmc, manager, rows


@pytest.mark.parametrize("periodic_z", [True, False])
def test_source_check_keeps_open_boundaries(
    monkeypatch: pytest.MonkeyPatch, periodic_z: bool
) -> None:
    """Across a non-periodic boundary the source check uses the real distance.

    Gap: Every example cell is periodic along the axes the source check reads.
    """
    kmc, manager = _refined_kmc(monkeypatch)
    kmc.config.psr.matching_score_thr = 0.1
    kmc.system.pbc = np.array([True, True, periodic_z])
    source = _MIN.copy()
    source[6, 2] = 0.02
    kmc.system.positions = source.copy()
    # Atom 6 relaxes 0.04 A away through z = 0, or 19.96 A across the slab.
    manager.min1 = source.copy()
    manager.min1[6, 2] = 19.98

    result = kmc._reconstruction_active_event(0, kmc.active_table)

    assert result.is_ok() == periodic_z
    if not periodic_z:
        error = result.err_value()
        assert error.type is ErrorType.RECONSTRUCTION_INVALID_PLACEMENT


@pytest.mark.parametrize("atom", [1, 5, 6])
def test_source_mismatch_reselection(
    monkeypatch: pytest.MonkeyPatch, atom: int
) -> None:
    """A mismatch confined to the exterior drops only that placement before redraw.

    Gap: A valid reverse can be selected yet still be scheduled for deletion.
    """
    kmc, manager, rows = _two_placements(monkeypatch)

    def relax(*, positions: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, float]:
        if positions[1, 0] > _SADDLE[1, 0]:
            return _FINAL.copy(), _TOTAL_ENERGY
        recovered = _MIN.copy()
        recovered[5, 0] -= _CELL[0, 0]  # same atom, different periodic image
        if positions[5, 0] < 1.0:
            # Atom 1 is local, 5 is retained, 6 has no stored displacement.
            recovered[atom, 1] += 0.23
        return recovered, _TOTAL_ENERGY

    monkeypatch.setattr(manager, "group_minimize_with_results", relax)
    result, dt, rate, idx, failed_refs, failed_envs = kmc.reconstruction(rows)

    assert result.is_ok()
    assert list(rows.table["num_reference_event"]) == [11] and idx == 0
    assert rate == pytest.approx(1.0)
    assert dt == pytest.approx(-np.log(0.75))
    assert (failed_refs, failed_envs) == (([10], ["a"]) if atom == 1 else ([], []))
    np.testing.assert_allclose(kmc.system.positions, _MIN)
    np.testing.assert_allclose(result.ok_value().min2_positions, _FINAL)


@pytest.mark.parametrize(
    "bad",
    [
        "local source",
        "source energy",
        "local product",
        "outer product",
        "product energy",
    ],
)
def test_non_finite_result_drops_only_that_placement(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """A non-finite minimum or energy rejects that placement and keeps its reference.

    Gap: A NaN distance or energy compares false against every threshold, and
    only the neighbours had a product target.
    """
    kmc, manager, rows = _two_placements(monkeypatch)

    def relax(*, positions: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, float]:
        product = positions[1, 0] > _SADDLE[1, 0]
        minimum, energy = (_FINAL if product else _MIN).copy(), _TOTAL_ENERGY
        if positions[5, 0] < 1.0:
            atom = {"local source": 1, "local product": 1, "outer product": 6}
            if bad in atom and product == ("product" in bad):
                minimum[atom[bad], 2] = np.nan
            if bad == ("product energy" if product else "source energy"):
                energy = np.nan
        return minimum, energy

    monkeypatch.setattr(manager, "group_minimize_with_results", relax)
    result, _, _, idx, failed_refs, failed_envs = kmc.reconstruction(rows)

    assert result.is_ok()
    assert list(rows.table["num_reference_event"]) == [11] and idx == 0
    assert (failed_refs, failed_envs) == ([], [])
    path = result.ok_value()
    assert np.isfinite(path.min2_positions).all() and np.isfinite(path.min2_etot)
    np.testing.assert_allclose(kmc.system.positions, _MIN)


def test_failed_minimization_leaves_the_live_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reconstruction edits a copy, so an engine error cannot strand the saddle.

    Gap: The live positions were moved to the saddle and restored afterwards.
    """
    kmc, manager = _refined_kmc(monkeypatch)

    def fail(**kwargs: Any) -> tuple[np.ndarray, float]:
        raise RuntimeError("engine failure")

    monkeypatch.setattr(manager, "group_minimize_with_results", fail)
    with pytest.raises(RuntimeError, match="engine failure"):
        kmc._reconstruction_active_event(0, kmc.active_table)
    np.testing.assert_allclose(kmc.system.positions, _MIN)


def test_directional_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw once, execute the chosen saddle and report each retained reverse drop.

    Gap: A successful retry hides duplicate weights, a biased clock and
    incorrect reverse barriers for placements sharing a reference.
    """
    kmc, manager = _refined_kmc(monkeypatch, 0.0)
    kmc.config.reconstruction = ReconstructionConfig(
        preselect_directions=True, saddle_disp_thr=0.0
    )
    kmc.config.psr.matching_score_thr = 0.1
    kmc.total_energy = _TOTAL_ENERGY
    kmc.loggers = Mock()
    active = kmc.active_table
    # 7 and 9 are the same path seen from different centres. 8 has the
    # same local shell and landing but a different exterior saddle.
    # One more placement of 7 starts elsewhere. 10 is a valid reverse.
    rows = pd.concat([active.table] * 5, ignore_index=True).assign(
        num_reference_event=[7, 8, 9, 7, 10],
        atom_index=[0, 0, 2, 0, 0],
        k=[1.0, 2.0, 1.0001, 4.0, 3.0],
    )
    rows.at[1, "energy_barrier"] = 0.42
    # 10, 7 and 8 run a -> c and share the reverse 11 (c -> a).
    kmc.reference_table.table = pd.DataFrame(
        dict(
            idx_ref=[10, 7, 8, 11],
            idx_backward=[11, 11, 11, 7],
            energy_barrier=[0.5, 0.5, 0.5, 0.08],
            event_id=["a", "a", "a", "c"],
            id_final=["c", "c", "c", "a"],
            dra=[0.2, 0.2, 0.2, 0.3],
        )
    )
    for i, shift in enumerate((0.0, 0.2, 0.0, 0.4, 0.6)):
        disp = rows.at[i, "outer_saddle_displacements"].copy()
        disp[0, 1] += shift
        rows.at[i, "outer_saddle_displacements"] = disp
    rows.at[2, "saddle_positions"] = _SADDLE[_RCUT] + _CELL[0]
    reverse = _FINAL.copy()
    reverse[1, 0] += 0.8
    rows.at[4, "final_positions"] = reverse[_RCUT]

    def relax(*, positions: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, float]:
        shift = positions[5, 1] - _MIN[5, 1]
        if positions[1, 0] > _SADDLE[1, 0]:
            if shift > 0.5:
                return reverse.copy(), _TOTAL_ENERGY + 0.15
            return _FINAL.copy(), _TOTAL_ENERGY - 0.12
        recovered = _MIN.copy()
        recovered[5, 0] -= _CELL[0, 0]
        if 0.30 < shift < 0.40:
            recovered[6, 1] += 0.23
        return recovered, _TOTAL_ENERGY

    monkeypatch.setattr(manager, "group_minimize_with_results", relax)
    # Without reconstructed drops the shared partner still supplies 0.08 eV.
    generic = SimpleNamespace(table=rows.loc[[0, 1, 4]])
    fallback = info_active_events(kmc.system.types, kmc.reference_table, generic)
    assert fallback.dE_backward == pytest.approx([0.08] * 3, abs=0.005)

    for order, expected, uniform, target, shift, backward in (
        ([3, 0, 1, 2, 4], [7, 8, 10], 0.95, 10, 0.6, [0.62, 0.54, 0.35]),
        ([2, 1, 4, 3, 0], [7, 8, 10], 0.25, 8, 0.2, [0.62, 0.54, 0.35]),
        ([4, 1, 3, 2, 0], [10, 8, 7], 0.95, 7, 0.0, [0.35, 0.54, 0.62]),
        # Two different saddles at the same site can share a reference.
        ([4, 1, 3, 2, 0], [10, 7, 7], 0.60, 7, 0.2, [0.35, 0.54, 0.62]),
    ):
        rows.at[1, "num_reference_event"] = expected[1]
        active.table = rows.iloc[order].reset_index(drop=True)
        kmc.rng = SimpleNamespace(random=iter([uniform, 0.75]).__next__)
        chosen, dt, rate, idx, refs, envs = kmc._select_direction(active)
        assert list(active.table.num_reference_event) == expected
        assert active.table.at[idx, "num_reference_event"] == target
        info = info_active_events(kmc.system.types, kmc.reference_table, active)
        assert info.dE_backward == pytest.approx(backward, abs=0.005)
        assert info.dE_asym == pytest.approx(
            np.abs(info.dE_forward - backward), abs=0.005
        )
        assert rate == pytest.approx(6.0, rel=1e-8)
        assert dt == pytest.approx(-np.log(0.25) / 6.0)
        assert not refs and not envs
        path = chosen.ok_value()
        assert path.saddle_positions[5, 1] == pytest.approx(10 + shift)
        np.testing.assert_allclose(
            path.min2_positions, reverse if target == 10 else _FINAL
        )
        np.testing.assert_allclose(kmc.system.positions, _MIN)


def test_directional_ambiguity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse ambiguous groups and inconsistent rates before sampling.

    Gap: The examples have no chain of pairwise matches or conflicting copies.
    """
    kmc, manager = _refined_kmc(monkeypatch, 0.0)
    kmc.config.reconstruction = ReconstructionConfig(
        preselect_directions=True, saddle_disp_thr=0.0
    )
    kmc.total_energy = _TOTAL_ENERGY
    kmc.loggers = Mock()
    active = kmc.active_table
    rows = pd.concat([active.table] * 3, ignore_index=True)
    kmc.rng = SimpleNamespace(random=iter([]).__next__)

    def relax(*, positions: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, float]:
        return (
            _MIN if positions[1, 0] < _SADDLE[1, 0] else _FINAL
        ).copy(), _TOTAL_ENERGY

    monkeypatch.setattr(manager, "group_minimize_with_results", relax)
    for key in ("k", "k_pref", "energy_barrier"):
        active.table = rows.copy()
        active.table.at[1, key] *= 2
        with pytest.raises(ValueError, match="Conflicting"):
            kmc._select_direction(active)
    for i, gap in enumerate((0, 0.08, 0.04)):
        rows.at[i, "saddle_positions"] = _SADDLE[_RCUT] + [0, gap, 0]
    active.table = rows
    with pytest.raises(ValueError, match="non-transitive"):
        kmc._select_direction(active)
    kmc.total_energy += 0.02
    with pytest.raises(RuntimeError, match="No directed path"):
        kmc._select_direction(active)


@pytest.mark.parametrize("bad", ["outer position", "energy"])
def test_non_finite_refined_saddle_is_not_stored(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """A refined saddle with a non-finite coordinate or energy adds no placement.

    Gap: Only the neighbours and the displaced outer atoms are stored, so a
    NaN elsewhere vanished, and a NaN barrier passed the energy check.
    """
    monkeypatch.setattr(refinement_module, "PointSetRegistration", _IdentityPSR)
    config = _config(0.01)
    system = System(
        types=np.array(["Ni"] * len(_MIN)),
        positions=_MIN.copy(),
        cell=_CELL.copy(),
        pbc=np.array([True, True, True]),
        index=np.arange(len(_MIN)),
    )
    atomic_environment = Mock()
    atomic_environment.get_atoms_with_id.return_value = [0]
    manager = _Manager()
    if bad == "energy":
        manager.e_saddle = np.nan
    else:
        manager.saddle = _SADDLE.copy()
        manager.saddle[6, 2] = np.nan  # below saddle_disp_thr if it were finite
    refinement = Refinement(
        config, Mock(), system, _NeighborsList(), atomic_environment, manager
    )

    refinement.execute(_reference_events(), _TOTAL_ENERGY)

    assert refinement.get_successes_results() == []
    failures = info_refinements(refinement.results).n_fails
    assert failures["invalid_saddle"]["n"] == 1


@pytest.mark.parametrize("left", [0.0, 1e-314])
def test_redraw_needs_a_finite_clock(
    monkeypatch: pytest.MonkeyPatch, left: float
) -> None:
    """When a rejection leaves only zero or subnormal rates, the step stops.

    Gap: The examples never reject the only placement with a usable rate.
    """
    kmc, manager, rows = _two_placements(monkeypatch, k=(1.0, left))

    def relax(*, positions: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, float]:
        if positions[1, 0] > _SADDLE[1, 0]:
            return _FINAL.copy(), _TOTAL_ENERGY
        recovered = _MIN.copy()
        if positions[5, 0] < 1.0:
            recovered[6, 1] += 0.23  # the first source misses outside rcut
        return recovered, _TOTAL_ENERGY

    monkeypatch.setattr(manager, "group_minimize_with_results", relax)
    monkeypatch.setattr(manager, "shutdown", lambda: None, raising=False)
    with pytest.raises(SystemExit):
        kmc.reconstruction(rows)
    np.testing.assert_allclose(kmc.system.positions, _MIN)


@pytest.mark.parametrize("periodic_z", [True, False])
def test_product_check_keeps_open_boundaries(
    monkeypatch: pytest.MonkeyPatch, periodic_z: bool
) -> None:
    """A product neighbour a full cell away along an open axis is a mismatch.

    Gap: Every example cell is periodic along the axes the product check reads.
    """
    kmc, manager = _refined_kmc(monkeypatch)
    kmc.config.psr.matching_score_thr = 0.1
    kmc.system.pbc = np.array([True, True, periodic_z])

    def relax(*, positions: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, float]:
        if positions[1, 0] > _SADDLE[1, 0]:
            product = _FINAL.copy()
            product[3, 2] -= _CELL[2, 2]
            return product, _TOTAL_ENERGY
        return _MIN.copy(), _TOTAL_ENERGY

    monkeypatch.setattr(manager, "group_minimize_with_results", relax)
    result = kmc._reconstruction_active_event(0, kmc.active_table)

    assert result.is_ok() == periodic_z
    if not periodic_z:
        assert result.err_value().type is ErrorType.RECONSTRUCTION_INVALID_MIN2


@pytest.mark.parametrize("face", ["top", "bottom"])
def test_slab_event_keeps_atoms_past_the_open_face(
    monkeypatch: pytest.MonkeyPatch, face: str
) -> None:
    """Atoms that cross an open face stay there from refinement to reconstruction.

    Gap: Every example cell is periodic along the axes these positions cross.
    """
    minimum = _MIN + [0.0, 0.0, 7.0]
    minimum[6, 2] = 19.98
    saddle, final = _SADDLE + [0.0, 0.0, 7.0], _FINAL + [0.0, 0.0, 7.0]
    saddle[3, 2], final[3, 2] = 20.1, 20.2  # rcut neighbour 3 leaves the slab
    saddle[6, 2] = 20.03  # outer atom 6 is displaced past the face
    kmc, manager = _refined_kmc(
        monkeypatch, event=(minimum, saddle, final), pbc=(True, True, False)
    )
    kmc.config.psr.matching_score_thr = 0.1
    product = final.copy()
    if face == "bottom":
        product[3, 2] -= _CELL[2, 2]  # the periodic image of the target

    def relax(*, positions: np.ndarray, **kwargs: Any) -> tuple[np.ndarray, float]:
        manager.minimized.append(np.array(positions))
        if positions[1, 0] > saddle[1, 0]:
            return product.copy(), _TOTAL_ENERGY
        return minimum.copy(), _TOTAL_ENERGY

    monkeypatch.setattr(manager, "group_minimize_with_results", relax)
    result = kmc._reconstruction_active_event(0, kmc.active_table)

    toward_min1, toward_min2 = manager.minimized
    assert toward_min1[3, 2] == pytest.approx(20.1 + _PUSH * (19.5 - 20.1))
    assert toward_min1[6, 2] == pytest.approx(20.03 + _PUSH * (19.98 - 20.03))
    assert toward_min2[3, 2] == pytest.approx(20.1 + _PUSH * (20.2 - 20.1))
    assert result.is_ok() == (face == "top")
    if face == "bottom":
        assert result.err_value().type is ErrorType.RECONSTRUCTION_INVALID_MIN2


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("rate", [1e307, 9e307, 1e308])
@pytest.mark.parametrize("warm", [False, True])
def test_an_overflowing_exit_rate_stops_before_the_clock(
    monkeypatch: pytest.MonkeyPatch, warm: bool, rate: float
) -> None:
    """A held exit whose 1/tau overflows stops the run before the clock moves.

    An exit rate of 1e307 to 1e308 drawn with seed 25 gives a subnormal tau,
    so the rate-clock row 1/tau is infinite. The step is refused as the loop
    refuses a non-finite clock: no product, no infinite increment or total.
    Above 1e307 the chain's own spectral and slowest-mode checks overflow
    first; they must decline those routes, not raise. No step warns of an
    overflow before the refusal.

    Gap: lint and the ratchet never hold an exit whose rate overflows; the
    loop's own finite-clock check does not see a step the hook selected.
    """
    from pykmc.adaptive_cache import AdaptiveCache, CheckedLanding
    from pykmc.config import EventCacheConfig

    monkeypatch.setattr("pykmc.basins.basin.PointSetRegistration", _IdentityPSR)
    kmc, _manager = _example_kmc()
    sim = LocalBasinLoop(kmc)
    explorer = _exit_explorer(sim, "live")
    kmc.config.basin.one_event_clock_placeholder = "rate"
    assert explorer.refine_absorbing(kmc.system).is_ok()
    explorer.connectivity_table.df["k_forward"] = rate
    if warm:
        kmc.config.control.basin = True
        kmc.config.experimental = SimpleNamespace(
            local_basins=True, adaptive_basins=True
        )
        kmc.config.eventcache = EventCacheConfig(
            enabled=True, strategy="adaptive_refine"
        )
        kmc.event_cache = AdaptiveCache(kmc.config, _CELL, np.ones(3, bool))
        explorer.exit_landings[(0, 1, 0, 7, 0)] = CheckedLanding(
            _MIN.copy(), _FINAL.copy(), np.empty(0, int), 0.0, _BARRIER, 7, 0
        )
    sim.rng = np.random.default_rng(25)
    assert sim._hold_explored(explorer, 0.0, 0.2, _MIN.copy()) is not None
    (live,) = sim._lives
    assert (live.checked_landing is not None) == warm
    assert 0 < live.basin.tau < np.finfo(float).tiny  # 1 / tau overflows
    sim._now_ps = 0.0
    result, dt, ktot, *_ = sim.select(kmc.active_table)
    assert not result.is_ok() and dt == 0.0 and ktot == 0.0
    assert sim.stopped() and sim._basin_stop.startswith("No finite clock")
    assert sim._lives == [live] and not sim._exit_applied
    np.testing.assert_allclose(kmc.system.positions, _MIN, rtol=0, atol=1e-12)
