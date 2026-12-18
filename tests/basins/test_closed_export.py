"""Contracts for a basin closed by the displacement exit and written back."""

import math

import numpy as np
import pandas as pd
import pytest

from types import SimpleNamespace

from pykmc import constants
from pykmc.basins.basin import BasinsGenericEvents, StateData
from pykmc.basins.chain_solver import read_entry, write_entry
from pykmc.basins.connectivity import BasinStatesConnectivity
from pykmc.system import System
from pykmc.basins.closed_export import (
    PS_PER_S,
    BuiltState,
    DirectedHop,
    ExportRefused,
    TriggerRow,
    branch_end,
    build_entry,
    centroid_image,
    component_shift,
    defect_centroid,
    exit_problems,
    hops_from_tables,
    past_ceiling,
    prefactor_per_second,
    same_volume_state,
    settings_refusal,
    solve_gap,
    trigger_refusal,
)

_T = 800.0
_K0 = 10.0
_THR = 0.45
_D_EXIT = 1.0


def _rate(barrier: float) -> float:
    return _K0 * math.exp(-barrier / (constants.KB * _T))


def _hop(source, target, barrier, idx, table_barrier=None) -> DirectedHop:
    return DirectedHop(
        source=source,
        target=target,
        barrier=barrier,
        k_forward=_rate(barrier),
        idx_ref=idx,
        idx_backward=idx + 1,
        event_id=idx,
        id_final=idx + 1,
        table_barrier=barrier if table_barrier is None else table_barrier,
    )


def _states() -> list[BuiltState]:
    return [
        BuiltState(-100.0, "", (0.0, 0.0, 0.0)),
        BuiltState(-99.98, "", (0.2, 0.0, 0.0)),
        BuiltState(-99.5, "barrier", (0.1, 0.0, 0.0)),
        BuiltState(-99.9, "displacement", (1.0, 0.0, 0.0)),
    ]


def _hops() -> list[DirectedHop]:
    return [
        _hop(0, 1, 0.04, 1),
        _hop(1, 0, 0.02, 2),
        _hop(0, 2, 0.50, 3, table_barrier=0.48),
        _hop(1, 3, 0.20, 4),
    ]


def _entry():
    return build_entry(
        _states(),
        _hops(),
        temperature=_T,
        k0_per_ps=_K0,
        energy_thr=_THR,
        d_exit=_D_EXIT,
        entry_id="basin-step-1",
        ceiling=64,
        volume_ids=np.array([0, 1]),
        entry_centroid=np.array([0.0, 0.0, 0.0]),
    )


def test_exported_entry_passes_check():
    """The exported entry passes check: transient entry, finite energies, one saddle, constant prefactors.

    Gap: lint and the ratchet never build an entry from a basin graph, so a saddle
    below an end or a second saddle for one pair would still format.
    """
    entry = _entry()
    entry.check()
    assert entry.status == "provisional"
    assert entry.states[entry.entry_state].transient
    assert entry.states[entry.entry_state].energy == 0.0
    assert {saddle.prefactor_source for saddle in entry.saddles} == {"constant"}


def test_exported_entry_reads_back_to_the_same_graph(tmp_path):
    """The written entry reads back to the same states, saddles, exits and reasons.

    Gap: the chain round trip never builds its entry from connectivity rows, so a
    dropped displacement or a rewritten barrier would still pass that test.
    """
    frame = pd.DataFrame(
        [
            {
                "state": hop.source,
                "state_connexion": hop.target,
                "event_connexion": hop.idx_ref,
                "dE_forward": hop.barrier,
                "k_forward": hop.k_forward,
            }
            for hop in _hops()
        ]
    )
    reference = pd.DataFrame(
        [
            {
                "idx_ref": hop.idx_ref,
                "idx_backward": hop.idx_backward,
                "event_id": hop.event_id,
                "id_final": hop.id_final,
                "energy_barrier": hop.table_barrier,
            }
            for hop in _hops()
        ]
    )
    assert hops_from_tables(frame, reference) == _hops()
    entry = _entry()
    back = read_entry(write_entry(entry, tmp_path / "basin-step-1"))
    assert [(s.energy, s.transient, s.label) for s in back.states] == [
        (s.energy, s.transient, s.label) for s in entry.states
    ]
    assert [e.reason for e in back.exits] == ["barrier", "displacement"]
    np.testing.assert_allclose(
        back.exits[1].displacement, [1.0, 0.0, 0.0], rtol=0.0, atol=1e-12
    )
    assert back.saddles[0].prefactor_ab == prefactor_per_second(_K0)


def test_chain_solve_matches_the_bakeoff_rates():
    """The chain solve matches the bake-off mean exit time and exit probabilities from the entry.

    Gap: lint and the ratchet never solve an exported basin against the row rates,
    and one sampled residence time would hide a wrong mean.
    """
    tau_gap, probability_gap = solve_gap(_entry(), _hops(), _T)
    assert tau_gap < 1e-4
    assert probability_gap < 1e-5


@pytest.mark.parametrize(
    "move, energy, same",
    [
        ((0, 0.05), 0.0, True),
        ((0, 0.15), 0.0, False),
        ((0, 0.0), 0.0005, True),
        ((0, 0.0), 0.0015, False),
        ((2, 0.15), 0.0, True),
    ],
)
def test_volume_state_identity_is_either_side_of_each_tolerance(move, energy, same):
    """Two states are the same only inside 0.1 Å on the volume and inside 1 meV.

    Gap: lint and the ratchet compare whole-cell nearest atoms at 0.3 Å and never
    an energy, so a 0.15 Å move inside the volume would still count as one state.
    """
    cell = np.diag([10.0, 10.0, 10.0])
    volume = np.array([0, 1])
    base = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )
    other = base.copy()
    other[move[0], 0] += move[1]
    assert (
        same_volume_state(base, -1.0, other, -1.0 + energy, volume, cell, True) is same
    )


def _system(positions, cell):
    return System(
        types=["Fe", "Fe", "Fe"],
        positions=np.array(positions, dtype=float),
        cell=np.array(cell, dtype=float),
        pbc=np.array([True, True, True]),
        index=np.arange(3),
    )


def _basin_config(coloring="full", rate_style="constant", volume=True, d_exit=1.0):
    return SimpleNamespace(
        basin=SimpleNamespace(
            whole_defect_volume_placeholder=volume,
            d_exit=d_exit,
            explore_atoms=None,
            solver="mfpt",
            energy_thr=0.45,
            max_states=1,
        ),
        eventsearch=SimpleNamespace(refine_style="dimer", rmov=1.0),
        atomicenvironment=SimpleNamespace(
            rnei=1.5,
            rcut=4.2,
            style="coordination",
            neighbors_add=0,
            coordination_threshold=1,
            atom_coloring_mode=coloring,
        ),
        rateconstant=SimpleNamespace(style=rate_style, T=800.0, k0=10.0),
        frozen_atoms=None,
        experimental=SimpleNamespace(local_basins=True),
    )


def test_one_build_drops_a_later_state_inside_both_tolerances():
    """Within one build, no two stored states lie inside both tolerances.

    Gap: lint and the ratchet never store two basin states, so both copies would remain.
    """
    cell = np.diag([10.0, 10.0, 10.0])
    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    near = base.copy()
    near[0, 0] += 0.05
    far = base.copy()
    far[0, 0] += 0.15
    # A search worker can still hold an active volume. Only the group
    # engine and the minimized return describe the same full cell.
    manager = SimpleNamespace(
        get_total_energy=lambda positions: -float(len(positions[:2])),
        group_get_total_energy=lambda positions: -float(len(positions)),
    )
    basin = BasinsGenericEvents(_basin_config(), None, set(), manager, None, None)
    basin.defect_volume_ids = np.array([0, 1])
    basin.states = {
        0: StateData(
            system=_system(base, cell),
            environment=SimpleNamespace(noncrystal_ids=[0]),
            neighbors_list=None,
        )
    }
    basin._open_closed_export()
    basin._remember_minimized_energy(-3.0004)
    assert basin._known_volume_state(_system(near, cell)) == 0
    basin._remember_minimized_energy(-3.0)
    assert basin._known_volume_state(_system(far, cell)) == -1


def test_exit_edges_leave_and_internal_edges_stay():
    """Every exit leaves by the barrier or the displacement, and no internal edge does.

    Gap: lint and the ratchet never mark an exit, so a low-barrier edge into a far
    state would stay internal.
    """
    assert exit_problems(_states(), _hops(), _THR, _D_EXIT) == []
    far = BuiltState(-99.98, "", (1.0, 0.0, 0.0))
    states = [BuiltState(-100.0, "", (0.0, 0.0, 0.0)), far]
    hops = [_hop(0, 1, 0.04, 1), _hop(1, 0, 0.02, 2)]
    assert exit_problems(states, hops, _THR, _D_EXIT)


def test_displacement_exit_carries_its_reason_and_vector():
    """A state at least d_exit from the entry is a displacement exit and carries that vector.

    Gap: lint and the ratchet stop a basin at the cap, so a centroid one lattice
    spacing out is still expanded and no exit vector is stored.
    """
    assert branch_end(0.20, np.array([1.0, 0.0, 0.0]), _THR, _D_EXIT) == "displacement"
    assert branch_end(0.20, np.array([0.95, 0.0, 0.0]), _THR, _D_EXIT) == "transient"
    assert branch_end(0.45, np.array([2.0, 0.0, 0.0]), _THR, _D_EXIT) == "displacement"
    entry = _entry()
    displacement = next(item for item in entry.exits if item.reason == "displacement")
    assert displacement.displacement == [1.0, 0.0, 0.0]
    assert all(item.reason != "displacement" or item.state != 1 for item in entry.exits)


def test_ceiling_dissolves_only_past_the_count():
    """Exactly the ceiling stays, and one transient past it dissolves.

    Gap: lint and the ratchet turn the frontier into exits at the cap, so state 65
    is still a basin exit rather than a dissolved basin.
    """
    assert past_ceiling(64, 64) is False
    assert past_ceiling(65, 64) is True


def test_constant_prefactor_converts_picoseconds_to_per_second():
    """A prefactor of 10 ps^-1 is stored as 1e13 s^-1 with source constant.

    Gap: lint and the ratchet never write an entry prefactor, so a raw 10 would pass.
    """
    assert prefactor_per_second(10.0) == 10.0 * PS_PER_S
    assert prefactor_per_second(10.0) == 1e13
    entry = _entry()
    for saddle in entry.saddles:
        assert saddle.prefactor_ab == 1e13
        assert saddle.prefactor_ba == 1e13
        assert saddle.prefactor_source == "constant"


def test_unclosed_self_linked_grey_and_triclinic_are_refused():
    """A pair that does not close, a broken self-link, grey colouring and a triclinic cell are refused.

    Gap: lint and the ratchet build no entry, so averaging the two barriers or
    exporting a grey triclinic basin would still pass.
    """
    assert settings_refusal("grey", np.eye(3), "constant", True).startswith("grey")
    skewed = np.eye(3)
    skewed[0, 1] = 0.2
    assert "triclinic" in settings_refusal("full", skewed, "constant", True)
    assert "constant" in settings_refusal("full", np.eye(3), "htst", True)
    hops = _hops()
    hops[1] = DirectedHop(
        source=1,
        target=0,
        barrier=0.2,
        k_forward=_rate(0.2),
        idx_ref=2,
        idx_backward=3,
        event_id=2,
        id_final=3,
        table_barrier=0.2,
    )
    with pytest.raises(ExportRefused, match="do not close"):
        build_entry(
            _states(),
            hops,
            temperature=_T,
            k0_per_ps=_K0,
            energy_thr=_THR,
            d_exit=_D_EXIT,
            entry_id="refused",
            ceiling=64,
        )
    broken = _hops()
    broken[0] = DirectedHop(
        source=0,
        target=1,
        barrier=0.04,
        k_forward=_rate(0.04),
        idx_ref=7,
        idx_backward=7,
        event_id=7,
        id_final=8,
        table_barrier=0.04,
    )
    with pytest.raises(ExportRefused, match="only one direction"):
        build_entry(
            _states(),
            broken,
            temperature=_T,
            k0_per_ps=_K0,
            energy_thr=_THR,
            d_exit=_D_EXIT,
            entry_id="refused",
            ceiling=64,
        )
    extra = _hops()
    extra.append(
        DirectedHop(
            source=0,
            target=1,
            barrier=0.04,
            k_forward=_rate(0.04),
            idx_ref=7,
            idx_backward=7,
            event_id=7,
            id_final=8,
            table_barrier=0.04,
        )
    )
    dropped = build_entry(
        _states(),
        extra,
        temperature=_T,
        k0_per_ps=_K0,
        energy_thr=_THR,
        d_exit=_D_EXIT,
        entry_id="dropped-self-link",
        ceiling=64,
    )
    assert dropped.provenance["refused_self_links"] == 1
    dropped.check()
    looped = build_entry(
        _states(),
        [*_hops(), _hop(0, 0, 0.04, 9)],
        temperature=_T,
        k0_per_ps=_K0,
        energy_thr=_THR,
        d_exit=_D_EXIT,
        entry_id="no-self-loop",
        ceiling=64,
    )
    assert all(saddle.a != saddle.b for saddle in looped.saddles)
    looped.check()
    rows = [
        TriggerRow(1, 2, 1, 2, 0.1),
        TriggerRow(2, 1, 2, 1, 0.50),
    ]
    assert "own reverse" in trigger_refusal(1, rows, _THR)
    assert "self-link" in trigger_refusal(7, [TriggerRow(7, 7, 7, 8, 0.1)], _THR)


def _three_atom_system(cell):
    return _system(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        cell,
    )


@pytest.mark.parametrize(
    "coloring, rate_style, volume, cell, text",
    [
        ("grey", "constant", True, np.eye(3), "grey"),
        (
            "full",
            "constant",
            True,
            np.array([[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "triclinic",
        ),
        ("full", "htst", True, np.eye(3), "constant"),
        ("full", "constant", False, np.eye(3), "volume"),
    ],
)
def test_a_refused_setting_returns_a_basin_error(
    coloring, rate_style, volume, cell, text
):
    """A refused setting returns a basin error from execute, so the step can restore the triggering event.

    Gap: lint and the ratchet never enter a basin with the displacement exit on a grey cell,
    a triclinic cell, a non-constant rate or no volume, so a ValueError after min1 would still pass.
    """
    basin = BasinsGenericEvents(
        _basin_config(coloring, rate_style, volume), None, set(), None, None, None
    )
    result = basin.execute(_three_atom_system(cell * 10.0))
    assert result.is_ok() is False
    assert text in result.err_value().message


def test_half_cell_hop_is_not_a_displacement_exit():
    """A 0.97 Å hop of one defect, half a cell from the other, stays under 1 a0.

    Gap: lint and the ratchet never place two defects half a cell apart, so the
    joint centroid's branch cut would still make the hop an exit.
    """
    length = 40.0
    a0 = 2.855312
    cell = np.diag([length, length, length])
    entry = np.array([[5.0, 1.0, 1.0], [5.0 + length / 2.0, 1.0, 1.0]])
    hopped = entry.copy()
    hopped[0, 0] += 0.97
    basin = BasinsGenericEvents(_basin_config(d_exit=a0), None, set(), None, None, None)
    basin.trigger_atom = 0
    basin.states = {
        0: StateData(
            system=System(
                types=["Fe", "Fe"],
                positions=entry,
                cell=cell,
                pbc=np.array([True, True, True]),
                index=np.arange(2),
            ),
            environment=SimpleNamespace(noncrystal_ids=[0, 1]),
            neighbors_list=None,
        ),
        1: StateData(
            system=System(
                types=["Fe", "Fe"],
                positions=hopped,
                cell=cell,
                pbc=np.array([True, True, True]),
                index=np.arange(2),
            ),
            environment=SimpleNamespace(noncrystal_ids=[0, 1]),
            neighbors_list=None,
        ),
    }
    basin._stamp_defect(0)
    basin._stamp_defect(1)
    shift = np.asarray(basin.states[1].displacement, dtype=float)
    assert np.linalg.norm(shift) == pytest.approx(0.97)
    assert branch_end(0.31, shift, 0.45, a0) == "transient"


def test_a_real_step_across_a_periodic_face_is_an_exit():
    """A single defect that crosses a periodic face by 1 a0 is a displacement exit.

    Gap: lint and the ratchet never move a defect across a cell face, so a wrapped
    centroid could drop that step below d_exit.
    """
    length = 20.0
    a0 = 2.855312
    cell = np.diag([length, length, length])
    entry = np.array([[length - 0.4, 1.0, 1.0], [length - 0.15, 1.2, 1.0]])
    hopped = entry.copy()
    hopped[:, 0] = np.mod(hopped[:, 0] + a0, length)
    ids = np.array([0, 1])
    shift = component_shift(entry, hopped, ids, cell, True)
    assert np.linalg.norm(shift) == pytest.approx(a0)
    assert branch_end(0.2, shift, 0.45, a0) == "displacement"

    # In a twelve-cell Fe box, subtracting the periodic image can put a
    # one-lattice translation a few floating-point steps below the boundary.
    length = 12 * a0
    start = np.array([length - a0 / 2, 0.0, 0.0])
    target = (start + [a0, 0.0, 0.0]) % length
    for left, right in ((start, target), (target, start)):
        image, _ = centroid_image(left, right, np.eye(3) * length)
        assert branch_end(0.2, image, _THR, a0) == "displacement"
        state = BuiltState(-1.0, "displacement", tuple(image))
        assert not exit_problems([state], [], _THR, a0)
        assert branch_end(0.2, image * 0.9999, _THR, a0) == "transient"


def test_one_defect_shift_matches_the_centroid_image():
    """A one-defect shift matches the centroid image the T2 rows already use.

    Gap: those rows pass the vector in by hand, so a different one-defect formula
    would still pass them.
    """
    cell = np.diag([12.0, 12.0, 12.0])
    entry = np.array([[1.0, 2.0, 3.0], [1.3, 2.1, 3.2], [1.1, 2.4, 2.7]])
    moved = entry.copy()
    moved[:, 0] += 0.2
    ids = np.array([0, 1, 2])
    new = component_shift(entry, moved, ids, cell, True)
    image, _cells = centroid_image(
        defect_centroid(entry, ids, cell, True),
        defect_centroid(moved, ids, cell, True),
        cell,
    )
    assert np.allclose(new, image, atol=1e-12)
    assert branch_end(0.2, new, _THR, _D_EXIT) == "transient"


def test_unknown_topology_does_not_dissolve_a_basin_under_the_ceiling():
    """An unknown topology is an exit before the ceiling count, so it does not dissolve the basin.

    Gap: lint and the ratchet never build a state missing from the reference table, so
    counting that state toward the ceiling would still pass.
    """
    cell = np.diag([10.0, 10.0, 10.0])
    basin = BasinsGenericEvents(_basin_config(), None, set(), None, None, None)
    basin.dissolved = False
    basin.shells = []
    origin = _system([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], cell)
    basin.states = {
        0: StateData(
            system=origin,
            environment=SimpleNamespace(noncrystal_ids=[0]),
            neighbors_list=None,
            transient=True,
            energy=0.0,
            displacement=(0.0, 0.0, 0.0),
        ),
        1: StateData(
            system=_system([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.2, 0.0, 0.0]], cell),
            environment=SimpleNamespace(
                atomic_environment_list=["missing"],
                noncrystal_ids=[0],
            ),
            neighbors_list=None,
            transient=True,
            energy=-0.01,
        ),
    }
    table = BasinStatesConnectivity()
    table.add_connectivity(0, 1, 0, 0, 0, True, 0.1, 1.0, 0.1, 1.0)
    basin.connectivity_table = table
    basin._stamp_defect(0)
    assert basin._classify_built_state(1, True) == "skip"
    assert basin.dissolved is False
    assert basin.states[1].transient is False
    assert basin.states[1].exit_reason == "unvisited_topology"


def _tracking_case(x, centres, trigger=0, radius=3.0, length=20.0):
    cfg = _basin_config()
    cfg.eventsearch.rmov = radius
    cfg.basin.max_states = 64
    cfg.basin.one_event_placeholder = False
    basin = BasinsGenericEvents(cfg, None, set(), None, None)
    basin.trigger_atom = trigger
    basin.n_explored = 1
    basin.connectivity_table = BasinStatesConnectivity()
    basin.connectivity_table.add_connectivity(
        0, 1, 0, trigger, 0, True, 0.1, 1.0, 0.1, 1.0
    )
    for i, ids in enumerate(centres):
        positions = np.zeros((len(x), 3))
        positions[:, 0] = x
        system = System(
            types=["Fe"] * len(x),
            positions=positions,
            cell=np.eye(3) * length,
            pbc=np.ones(3, dtype=bool),
            index=np.arange(len(x)),
        )
        environment = SimpleNamespace(noncrystal_ids=ids, atomic_environment_list=[])
        basin.states[i] = StateData(system, environment, None, transient=True)
    return basin


@pytest.mark.parametrize(
    "step, trigger, expected, decision, other_exit",
    [
        (0.95, 0, 0.95, "explore", None),
        (1.0, 0, 1.0, "skip", None),
        (1.05, 0, 1.05, "skip", None),
        (1.05, 1, 0.0, "explore", None),
        (1.05, 0, 1.05, "skip", "barrier"),
        (1.05, 0, 1.05, "skip", "unvisited_topology"),
    ],
)
def test_current_component_crosses_a_face_with_new_atoms(
    step, trigger, expected, decision, other_exit
):
    """Use the triggering component's current membership across a periodic face.

    Gap: the periodic hop check moves the same atoms. A defect can instead
    change all its centres while those atoms hardly move.
    """
    basin = _tracking_case(
        [19.5, 10.0, step - 0.75, step - 0.25, 3.25], ([0, 1], [1, 2, 3]), trigger
    )
    basin.states[1].system.positions[0, 1] += 0.2
    basin.explorer = SimpleNamespace(explore_atoms=None)
    basin.states[0].neighbors_list = object()
    basin._hold_entry_volume()
    basin._stamp_defect(0)
    basin.states[0].release_heavy_objects()
    state = basin.states[1]
    if other_exit == "unvisited_topology":
        state.environment.atomic_environment_list = ["unknown"]
    elif other_exit == "barrier":
        basin.connectivity_table.df.loc[0, "dE_forward"] = 0.7
        basin.connectivity_table.change_state_to_absorbing(1)
        state.transient = False
    assert basin._classify_built_state(1, state.transient) == decision
    np.testing.assert_allclose(state.displacement, [expected, 0, 0], atol=1e-8)
    assert state.cell_shift == ((1, 0, 0) if trigger == 0 else (0, 0, 0))
    assert state.exit_reason == ("displacement" if decision == "skip" else "")
    assert state.transient == (decision == "explore")
    # Atom 4 would enter if the volume moved with the current centres.
    np.testing.assert_array_equal(basin.defect_volume_ids, [0, 1, 2, 3])


def test_exit_cell_shift_reconstructs_the_target_image():
    """The exit image adds a cell for forward and subtracts one for reverse crossing.

    Gap: a displacement norm cannot expose an inverted export shift or an
    accidental wrap along an open direction.
    """
    basin = _tracking_case([19.5, 0.5], ([0], [1]), radius=20.0)
    for state in basin.states.values():
        state.system.pbc[2] = False
        state.system.positions[:, 1:] = [[0.5, 19.5], [19.5, 0.5]]
    basin._stamp_defect(0)
    assert basin._classify_built_state(1, True) == "skip"
    state = basin.states[1]
    assert state.cell_shift == (1, -1, 0)
    np.testing.assert_allclose(
        basin.entry_centroid + state.displacement,
        state.system.positions[1] + state.cell_shift @ state.system.cell,
        atol=1e-8,
    )


def test_wide_component_centroid_does_not_fold_about_the_first_atom():
    """A compact component wider than half the box keeps its full extent.

    Gap: a two-atom hop cannot expose the branch cut through a wide loop.
    """
    # Entry spans 10.5 in a box of 20. The end centre is replaced by
    # another one 0.5 farther along the same chain.
    basin = _tracking_case(
        [18, 0, 2, 4, 6, 8.5, 9], ([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 6])
    )
    basin._stamp_defect(0)
    assert basin.entry_centroid[0] == pytest.approx((-2 + 0 + 2 + 4 + 6 + 8.5) / 6)
    assert basin._classify_built_state(1, True) == "explore"
    np.testing.assert_allclose(basin.states[1].displacement, [0.5 / 6, 0, 0], atol=1e-8)


@pytest.mark.parametrize(
    "x,entry,current,radius",
    [
        # Missing, merged and additional components.
        ([5, 9], [0, 1], [], 3),
        ([5, 9], [0, 1], [0], 3),
        ([5, 9, 15], [0, 1], [0, 1, 2], 3),
        # Competing candidates and two entries claiming the same target.
        ([5, 9, 3, 7], [0, 1], [2, 3], 3),
        ([5, 9, 7, 15], [0, 1], [2, 3], 3),
        # No unique minimum image or no safe periodic cut.
        ([5, 15], [0], [1], 10),
        ([0, 4, 8, 12, 16], [0], [0, 1, 2, 3, 4], 4),
    ],
)
def test_ambiguous_tracking_refuses_the_build_without_making_an_exit(
    x, entry, current, radius
):
    """Refuse a build without a unique component match and periodic image.

    Gap: the ratchet never changes component count or contests a match.
    """
    from pykmc.result import ErrorType, Ok

    basin = _tracking_case(x, (entry, current), radius=radius)
    basin._initialize = lambda system: basin._stamp_defect(0)
    basin.construct_connexion_table = lambda: Ok(basin._classify_built_state(1, True))
    result = basin._open_and_explore(basin.states[0].system)
    assert (
        not result.is_ok() and result.err_value().type == ErrorType.BASIN_NO_VIABLE_EXIT
    )
    assert not basin.cacheable and not basin.dissolved
    assert basin.states[1].displacement is None and not basin.states[1].exit_reason
    with pytest.raises(ExportRefused):
        basin.to_superbasin_entry(1)
