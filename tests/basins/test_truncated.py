"""A live basin at the cap folds its frontier, then draws one exit."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from pykmc import ActiveEventTable
from pykmc.basins.basin import BasinsGenericEvents
from pykmc.basins.chain_key import ChainStore
from pykmc.basins.chain_solver import (  # noqa: F401
    EntryError,
    FirstPassageSampler,
    State,
    SuperbasinEntry,
)
from pykmc.basins.closed_export import ExportRefused
from pykmc.basins.connectivity import BasinStatesConnectivity
from pykmc.config import BasinConfig
from pykmc.basins.live_basin import Ordinary
from pykmc.basins.local_loop import (
    CatalogueChoice,
    LiveOneEvent,
    LocalBasinLoop,
    chain_rates,
    compete_one_event,
    hold_basin,
)
from pykmc.kmc import KMC
from pykmc.result import Err, ErrorInfo, ErrorType, Ok
from pykmc.system import System

from tests.conftest import make_rate_constant

_CELL = np.diag([20.0, 20.0, 20.0])
_PBC = np.array([True, True, True])


def _atoms(tag: float) -> System:
    positions = np.zeros((3, 3))
    positions[0, 0] = tag
    return System(
        types=["Fe", "Fe", "Fe"],
        positions=positions,
        cell=_CELL,
        pbc=_PBC,
        index=np.arange(3),
    )


class _Chain:
    """One explored state sprouts a return, two copies of one exit, and a child."""

    def __init__(self, copy_centre: int = 0) -> None:
        self.connectivity_table = BasinStatesConnectivity()
        self._child = 0
        self._copy_centre = copy_centre

    def explore(self, state: Any, state_index: int, start_index: int) -> None:
        self.connectivity_table.clear()
        rows = (
            (0, 100.0, 0),  # reconstructs to the entry: a return
            (1, 1.0, 0),  # one new geometry
            (1, 1.0, self._copy_centre),  # the same geometry again
            (2, 4.0, 0),  # a further transient, if exploration continues
        )
        for offset, (event, rate, centre) in enumerate(rows):
            self.connectivity_table.add_connectivity(
                state_index,
                start_index + offset,
                event,
                centre,
                0,
                True,
                0.1,
                rate,
                0.1,
                rate,
            )

    def clear(self) -> None:
        self.connectivity_table.clear()

    def child_tag(self) -> float:
        self._child += 1
        return 10.0 + self._child


def _basin(
    cap: int | None, ceiling: int, copy_centre: int = 0
) -> tuple[BasinsGenericEvents, _Chain]:
    config = SimpleNamespace(
        basin=SimpleNamespace(
            one_event_placeholder=True,
            one_event_clock_placeholder="rate",
            one_event_truncate_cap=cap,
            max_states=ceiling,
            d_exit=1.0,
            energy_thr=0.45,
            whole_defect_volume_placeholder=False,
            style="global",
            max_failed_fraction=1.0,
        ),
        eventsearch=SimpleNamespace(refine_style="dimer"),
        atomicenvironment=SimpleNamespace(
            atom_coloring_mode="full", rnei=1.0, rcut=12.0
        ),
        psr=SimpleNamespace(matching_score_thr=0.05),
        frozen_atoms=None,
        experimental=SimpleNamespace(local_basins=True),
    )
    basin = BasinsGenericEvents(config, None, set(), None, None, None)
    chain = _Chain(copy_centre)
    basin.explorer = chain
    basin.connectivity_table = BasinStatesConnectivity()
    basin.states = {0: _state(0.0)}
    basin.states[0].energy = -1.0
    basin.states[0].transient = True
    basin.states_to_explore = [0]
    basin.explored_states = []
    basin.n_explored = 0
    basin._next_state_index = 1
    basin._deferred_states = set()
    basin._exit_excluded_states = set()
    basin._creating_row = {}
    basin._n_failed = 0
    basin._n_reconstruction_attempts = 0
    basin._shell_before = None
    basin.defect_volume_ids = np.array([0])
    basin._built_energy = -1.0
    basin.truncated = False
    basin.cacheable = True
    basin.dissolved = False
    basin.n_frontier_built = 0
    basin.n_frontier_returns = 0
    basin.n_frontier_duplicates = 0
    basin.loggers = None

    def _stamp(state_idx: int) -> None:
        basin.states[state_idx].displacement = (0.0, 0.0, 0.0)

    def _built(from_state: int, event_idx: int, central: int, sym: int) -> Ok:
        basin._built_energy = -1.0
        if event_idx == 0:
            tag = 0.0
        elif event_idx == 1:
            tag = 5.0
        else:
            tag = chain.child_tag()
        return Ok(_atoms(tag))

    basin._stamp_defect = _stamp  # type: ignore[method-assign]
    basin.system_from_state = _built  # type: ignore[method-assign]
    basin._ensure_full = lambda idx: basin._ensure_neighbors(basin.states[idx])
    basin._initialize = lambda _system: None
    basin.refine_absorbing = lambda _system: _saddles(basin)
    basin.is_states_has_unknown_environments = lambda _state: False  # type: ignore[method-assign]
    return basin, chain


def _state(tag: float) -> Any:
    from pykmc.basins.basin import StateData

    return StateData(system=_atoms(tag), environment=None, neighbors_list=None)


def test_the_ceiling_still_dissolves_when_the_cap_is_off():
    """With the cap off, one transient past the ceiling dissolves the basin.

    Gap: lint and the ratchet stop at the old cap, so the state past max_states
    is still a basin rather than a dissolved one.
    """
    basin, _chain = _basin(None, 2)
    result = basin.construct_connexion_table()
    assert result.is_ok() is False
    assert "dissolved" in result.err_value().message
    assert basin.truncated is False
    assert basin.dissolved is True


def test_the_cap_folds_returns_and_draws_an_exit_outside_the_basin():
    """At the cap a return is internal, a repeated geometry is one exit, and the draw leaves.

    Gap: lint and the ratchet never stop a basin on an open frontier, so a
    hop back onto the entry would be drawn as an exit and the basin dropped.
    """
    basin, _chain = _basin(1, 8)
    result = basin.prepare(basin.states[0].system)
    assert result.is_ok()
    assert basin.truncated is True
    assert basin.dissolved is False
    assert basin.n_frontier_returns == 1
    assert basin.n_frontier_duplicates == 1
    assert basin.n_frontier_built == 2
    rates_k, rates_x, absorbing = chain_rates(basin.connectivity_table.df)
    assert rates_k.shape == (1, 1)
    assert rates_x.shape[1] == 2
    assert sorted(float(v) for v in rates_x.ravel()) == pytest.approx([1.0, 4.0])
    assert 100.0 not in rates_x
    sources = {int(v) for v in basin.connectivity_table.df["state"]}
    assert all(state not in sources for state in absorbing)
    sampler = FirstPassageSampler(rates_k, rates_x, 0, np.ones(1))
    times, exits = sampler.sample(np.random.default_rng(4), 30)
    assert np.all(times > 0)
    assert set(int(e) for e in exits).issubset({0, 1})
    drawn, when, _held = hold_basin(
        sampler,
        np.random.default_rng(4),
        (frozenset({0}), frozenset({0})),
        1.5,
        (0.2, np.zeros((3, 3))),
        cacheable=False,
    )
    assert when == pytest.approx(1.5)
    assert drawn.tau > 0
    assert drawn.cacheable is False
    assert absorbing[drawn.exit_state] not in sources
    with pytest.raises(ExportRefused, match="not cached"):
        basin.to_superbasin_entry(1)
    entry = SuperbasinEntry(
        "truncated",
        0,
        [State(0.0, True)],
        [],
        [],
        provenance={"cacheable": basin.cacheable},
    )
    store = ChainStore(np.eye(3) * 40.0, _PBC)
    assert store.store(entry, 1, np.zeros((3, 3)), np.ones(3, dtype=int), 0) is False
    assert store.counts["not_stored_truncated"] == 1
    assert len(store) == 0
    entry.provenance["cacheable"] = True
    try:
        stored = store.store(entry, 1, np.zeros((3, 3)), np.ones(3, dtype=int), 0)
    except EntryError:
        stored = False
    assert stored is False


@pytest.mark.parametrize("clock", ["rate", "queue"])
@pytest.mark.parametrize("d_exit", [1.0, None])
def test_a_basin_truncated_at_its_entry_owns_its_exit_channels(
    monkeypatch: pytest.MonkeyPatch, clock: str, d_exit: float | None
) -> None:
    """A held basin whose only transient is its entry still owns its exit channels.

    Gap: smoke never holds a basin truncated at cap 1. No atom moves in its
    only transient state, so the exit's ordinary row stayed in the catalogue
    and its rate was counted twice: 2.0 beside the held basin's 1/tau.
    """
    basin, _chain = _basin(1, 8)
    assert basin.prepare(basin.states[0].system).is_ok()
    basin.config.basin.d_exit = d_exit
    basin.config.basin.one_event_clock_placeholder = clock
    (live,), _law = _hold_with_law(basin, monkeypatch)
    assert live.central_atom in live.basin.footprint
    assert live.reference_key is not None
    exit_row = Ordinary(2.0, frozenset({live.central_atom}))
    choice = compete_one_event(
        live.basin, [exit_row], clock, 1.0, rng=np.random.default_rng(0)
    )
    assert choice.fires_basin
    expected = 1.0 / live.basin.tau if clock == "rate" else 0.0
    assert choice.ktot == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("clock", ["rate", "queue"])
@pytest.mark.parametrize("d_exit", [1.0, None])
def test_a_collapsed_duplicate_keeps_both_centres_in_the_footprint(
    monkeypatch: pytest.MonkeyPatch, clock: str, d_exit: float | None
) -> None:
    """A hop found from two central atoms is one channel, owned through both atoms.

    Gap: smoke never collapses a duplicate found from a second central atom.
    The dropped row's centre left the footprint, so an ordinary row on it was
    raced beside the held basin and its rate counted twice.
    """
    basin, _chain = _basin(1, 8, copy_centre=1)
    assert basin.prepare(basin.states[0].system).is_ok()
    assert basin.n_frontier_duplicates == 1
    assert 1 not in set(basin.connectivity_table.df["central_atom"])
    assert basin.collapsed_central_atoms == {1}
    basin.config.basin.d_exit = d_exit
    basin.config.basin.one_event_clock_placeholder = clock
    (live,), _law = _hold_with_law(basin, monkeypatch)
    assert {0, 1} <= live.basin.footprint
    expected = 1.0 / live.basin.tau if clock == "rate" else 0.0
    for centre in (0, 1):
        exit_row = Ordinary(2.0, frozenset({centre}))
        choice = compete_one_event(
            live.basin, [exit_row], clock, 1.0, rng=np.random.default_rng(0)
        )
        assert choice.fires_basin
        assert choice.ktot == pytest.approx(expected, rel=1e-12)


def _hold_with_law(
    basin: BasinsGenericEvents, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[LiveOneEvent], FirstPassageSampler | None]:
    """Keep the sampler's calculated probabilities alongside the real KMC draw."""
    law = None

    def hold(sampler: FirstPassageSampler, *args: Any, **kwargs: Any) -> tuple:
        nonlocal law
        law = sampler
        return hold_basin(sampler, *args, **kwargs)

    monkeypatch.setattr("pykmc.basins.local_loop.hold_basin", hold)
    sim = LocalBasinLoop(KMC.__new__(KMC))
    sim.config = SimpleNamespace(
        basin=basin.config.basin,
        control=SimpleNamespace(seed=1, disp_thr=0.05),
    )
    sim._lives = []
    sim.reference_table = SimpleNamespace(
        table=basin.connectivity_table.df[["event_connexion"]]
        .drop_duplicates()
        .rename(columns={"event_connexion": "idx_ref"})
        .assign(k_pref=1.0)
    )
    sim.rng = np.random.default_rng(1)
    sim._basin_stop = None
    sim.loggers = SimpleNamespace(info=lambda *_a, **_k: None)
    sim._hold_explored(basin, 1.0, 0.2, np.zeros((3, 3)))
    return sim._lives, law


def _saddles(basin: BasinsGenericEvents) -> Ok:
    """Use the same three-atom saddle for both copies of the repeated hop."""
    for row in basin.connectivity_table.df.itertuples():
        key = basin._saddle_key(
            row.state,
            row.state_connexion,
            row.central_atom,
            row.event_connexion,
            row.sym,
        )
        basin.absorbing_saddle_positions[key] = np.zeros((3, 3))
    return Ok(None)


def test_a_deferred_return_keeps_its_rate_in_the_live_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first-passage law includes a return materialized before the live draw.

    Gap: the smoke decks never see a deferred exit return to a different
    transient. Deleting that column would change P(A) from 101/201 to 1/101.
    """
    basin, _ = _basin(1, 8)
    basin.states[1] = _state(2.0)
    basin.states[1].transient = True
    basin.states[1].energy = -1.0
    basin.states[3] = _state(5.0)
    basin.states[4] = _state(7.0)
    basin._deferred_states = {2}  # event 0 reconstructs onto state 0
    table = basin.connectivity_table
    table.add_connectivity(0, 1, 1, 0, 0, True, 0.1, 100.0, 0.1, 100.0)
    table.add_connectivity(1, 2, 0, 0, 0, False, 0.1, 100.0, 0.1, 100.0)
    table.add_connectivity(0, 3, 2, 0, 0, False, 0.2, 1.0, 0.2, 1.0)
    table.add_connectivity(1, 4, 3, 0, 0, False, 0.2, 1.0, 0.2, 1.0)
    _saddles(basin)
    live, law = _hold_with_law(basin, monkeypatch)
    assert len(live) == 1
    assert law is not None
    assert law.B == pytest.approx([101 / 201, 100 / 201])
    assert law.tau == pytest.approx(1.0)
    assert live[0].hops == pytest.approx(100.0)
    assert live[0].num_reference_event in {2, 3}


@pytest.mark.parametrize("all_failed", [False, True])
def test_failed_frontier_states_cannot_fire(
    monkeypatch: pytest.MonkeyPatch, all_failed: bool
) -> None:
    """Only a successfully built frontier exit contributes to a live draw.

    Gap: lint and smoke never fail an individual frontier reconstruction.
    The successful channel must retain its own rate when a neighbour fails.
    """
    basin, _ = _basin(1, 8)
    build = basin.system_from_state

    def fail(from_state: int, event_idx: int, central: int, sym: int) -> Ok | Err:
        if event_idx == 1 or (all_failed and event_idx == 2):
            return Err(ErrorInfo(type=ErrorType.BASIN_NO_VIABLE_EXIT, message="failed"))
        return build(from_state, event_idx, central, sym)

    basin.system_from_state = fail
    assert basin.prepare(basin.states[0].system).is_ok()
    live, law = _hold_with_law(basin, monkeypatch)
    if all_failed:
        assert not live
        return
    assert len(live) == 1
    assert live[0].num_reference_event == 2
    assert not live[0].basin.cacheable
    assert law is not None
    assert law.B == pytest.approx([0.0, 0.0, 1.0])
    assert law.tau == pytest.approx(1 / 4)


@pytest.mark.parametrize("max_failed, expected_live", [(0.0, 0), (0.5, 1)])
def test_deferred_exits_count_towards_the_failure_budget(
    monkeypatch: pytest.MonkeyPatch, max_failed: float, expected_live: int
) -> None:
    """One failed build among two deferred exits refuses the basin below 50%.

    Gap: smoke never exhausts the build budget after the old cap deferred a
    high-barrier exit. The remaining exit can fire only within that budget.
    """
    basin, _ = _basin(None, 1)
    basin.config.basin.d_exit = None
    basin.config.basin.max_failed_fraction = max_failed
    basin.n_explored = 1
    basin.states_to_explore = [1, 2]
    for event, rate in [(1, 2.0), (2, 4.0)]:
        basin.connectivity_table.add_connectivity(
            0, event, event, 0, 0, False, 0.6, rate, 0.6, rate
        )
    basin._cap_remaining_as_absorbing()
    _saddles(basin)

    def build(from_state: int, event_idx: int, central: int, sym: int) -> Ok | Err:
        if event_idx == 1:
            return Err(
                ErrorInfo(type=ErrorType.RECONSTRUCTION_INVALID_MIN2, message="failed")
            )
        return Ok(_atoms(5.0))

    basin.system_from_state = build
    live, law = _hold_with_law(basin, monkeypatch)
    assert len(live) == expected_live
    assert (basin._n_failed, basin._n_reconstruction_attempts) == (1, 2)
    if expected_live:
        assert live[0].num_reference_event == 2
        assert law is not None
        assert law.tau == pytest.approx(1 / 4)


class _Positions:
    def __init__(self, positions: np.ndarray) -> None:
        self.positions = np.array(positions, copy=True)

    def update_positions(self, new_positions: np.ndarray, atom_idx: Any = None) -> None:
        new = np.array(new_positions, copy=True)
        if atom_idx is None:
            self.positions = new
            return
        self.positions = np.array(self.positions, copy=True)
        self.positions[np.asarray(atom_idx, dtype=int)] = new


class _OkGeom:
    def __init__(self, value: Any) -> None:
        self._value = value

    def is_ok(self) -> bool:
        return True

    def ok_value(self) -> Any:
        return self._value


def test_firing_one_truncated_basin_leaves_the_other(
    config_Cu: Any, system_Cu: Any, reference_table_Cu_fake: Any
) -> None:
    """Firing one truncated basin leaves the other basin's draw and its atoms.

    Gap: lint never fires one live basin while another truncated basin is held.
    """
    first, _left = _basin(1, 8)
    second, _right = _basin(1, 8)
    assert first.prepare(first.states[0].system).is_ok()
    assert second.prepare(second.states[0].system).is_ok()
    assert first.truncated and second.truncated
    rates_a, exits_a, absorbing_a = chain_rates(first.connectivity_table.df)
    rates_b, exits_b, _absorbing_b = chain_rates(second.connectivity_table.df)
    drawn_a, _, _ = hold_basin(
        FirstPassageSampler(rates_a, exits_a, 0, np.ones(len(rates_a))),
        np.random.default_rng(1),
        (frozenset({0}), frozenset({0})),
        4.0,
        (0.2, np.zeros((3, 3))),
        cacheable=False,
    )
    drawn_b, _, _ = hold_basin(
        FirstPassageSampler(rates_b, exits_b, 0, np.ones(len(rates_b))),
        np.random.default_rng(2),
        (frozenset({1}), frozenset({1})),
        4.0,
        (0.2, np.zeros((3, 3))),
        cacheable=False,
    )
    assert absorbing_a[drawn_a.exit_state] not in set(
        int(v) for v in first.connectivity_table.df["state"]
    )
    config = config_Cu
    config.control.basin = True
    config.basin = BasinConfig(
        one_event_placeholder=True,
        one_event_clock_placeholder="rate",
        one_event_truncate_cap=8,
        max_states=64,
    )
    table = reference_table_Cu_fake.table
    table["idx_ref"] = table.index
    table["k_pref"] = config.rateconstant.k0
    sim = LocalBasinLoop(KMC(config))
    entry = np.array(system_Cu.positions, copy=True)
    current = entry.copy()
    current[2, 0] += 0.4
    sim.system = _Positions(current)
    sim.rate_constant = make_rate_constant(config)
    sim.reference_table = reference_table_Cu_fake
    sim.loggers = SimpleNamespace(info=lambda *_a, **_k: None)
    sim.total_energy = -4.0
    sim._basin_stop = None
    ref_idx = int(table.index[0])
    blank = entry[:1].copy()
    formed_a = entry.copy()
    formed_a[0, 0] += 1.2
    formed_b = entry.copy()
    formed_b[1, 0] += 1.7
    basin_a = LiveOneEvent(
        drawn_a,
        0,
        blank,
        blank,
        np.array([0]),
        0.2,
        ref_idx,
        1.0,
        formed_a,
    )
    basin_b = LiveOneEvent(
        drawn_b,
        1,
        blank,
        blank,
        np.array([1]),
        0.2,
        ref_idx,
        1.0,
        formed_b,
    )
    kept_tau = basin_b.basin.tau
    kept_exit = basin_b.basin.exit_state

    def reconstruct(idx: int, active: Any, **_: Any) -> _OkGeom:
        landing = np.array(sim.system.positions, copy=True)
        landing[0, 0] += 0.2
        landing[1, 0] += 9.0
        return _OkGeom(SimpleNamespace(min2_positions=landing, min2_etot=-2.0))

    sim._reconstruction_active_event = reconstruct  # type: ignore[method-assign]
    sim._lives = [basin_a, basin_b]
    sim._apply_live_exit(
        ActiveEventTable(sim.config, rate_constant=sim.rate_constant),
        CatalogueChoice(True, -1, 0.4, 4.4, 1.0, 0),
        4.0,
        ([], []),
    )
    assert sim._lives == [basin_b]
    assert basin_b.basin.tau == pytest.approx(kept_tau)
    assert basin_b.basin.exit_state == kept_exit
    assert basin_b.basin.cacheable is False
    np.testing.assert_allclose(sim.system.positions[1], current[1], atol=1e-5)
    np.testing.assert_allclose(sim.system.positions[2], current[2], atol=1e-5)


def test_a_cap_that_is_not_below_the_ceiling_is_refused():
    """A cap at or above max_states is refused, because the ceiling dissolves first.

    Gap: lint and the ratchet never set both stops, so a cap that cannot run
    would still be accepted.
    """
    with pytest.raises(ValidationError, match="below max_states"):
        BasinConfig(
            one_event_placeholder=True,
            one_event_clock_placeholder="rate",
            max_states=8,
            one_event_truncate_cap=8,
        )
    with pytest.raises(ValidationError, match="one_event_truncate_cap"):
        BasinConfig(one_event_truncate_cap=8)
    named = BasinConfig(
        one_event_placeholder=True,
        one_event_clock_placeholder="rate",
        max_states=64,
        one_event_truncate_cap=8,
    )
    assert named.one_event_truncate_cap == 8


@pytest.mark.parametrize("case", ["complete", "missing", "bad_shape", "no_volume"])
def test_live_draw_keeps_the_incoming_saddle_for_a_shared_landing(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The sampled exit channel owns its source, barrier, symmetry and saddle.

    Gap: the smoke decks never fire a live basin with three different
    saddles into one minimum. Picking its creating row loses 6/11 of the flux.
    """
    basin, _ = _basin(None, 8)
    basin.states[1] = _state(2.0)
    basin.states[1].transient = True
    basin.states[2] = _state(5.0)
    basin._creating_row[2] = (0, 0, 2, 0)
    add = basin.connectivity_table.add_connectivity
    add(0, 1, 1, 0, 0, True, 0.1, 2.0, 0.1, 2.0)
    add(1, 0, 1, 0, 0, True, 0.1, 2.0, 0.1, 2.0)
    if case == "no_volume":
        basin.config.basin.d_exit = None
    channels = [(0, 2, 0, 1.0), (1, 3, 1, 1.0), (1, 3, 0, 2.0)]
    for col, (src, event, sym, rate) in enumerate(channels):
        add(src, 2, event, 0, sym, False, 0.2 + col, rate, 0.2, 1.0)
        if case != "missing" or col != 2:
            key = basin._saddle_key(src, 2, 0, event, sym)
            count = 1 if case == "bad_shape" else 3
            basin.absorbing_saddle_positions[key] = np.full((count, 3), col + 0.5)
    live, law = _hold_with_law(basin, monkeypatch)
    if case in ("missing", "bad_shape"):
        assert not live
        return
    # The first row of the inverse transient generator is (5, 2) / 11.
    assert law is not None
    assert law.tau == pytest.approx(7 / 11)
    if case == "no_volume":
        assert law.B == pytest.approx([1.0])
        assert live[0].num_reference_event == 2
        return
    assert law.B == pytest.approx([5 / 11, 2 / 11, 4 / 11])
    (move,) = live
    j = move.basin.exit_state
    src, event, _sym, _rate = channels[j]
    assert src == 1  # this seed exercises a non-creating row
    assert move.num_reference_event == event
    assert move.energy_barrier == pytest.approx(0.2 + j)
    np.testing.assert_allclose(move.saddle_positions, j + 0.5)
    np.testing.assert_allclose(move.from_positions, basin.states[src].system.positions)
    np.testing.assert_allclose(
        move.final_positions, basin.states[2].system.positions[move.neighbors]
    )
