"""Contracts for the whole-defect union volume."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pykmc.atomic_environment import AtomicEnvironment
from pykmc.basins.basin import BasinsGenericEvents, StateData
from pykmc.basins.defect_volume import influence_zone_ids, union_atom_ids
from pykmc.basins.exploration import BasinGenericEventExplorer
from pykmc.environments.coordination import coordination
from pykmc.system import System


def _axis_wrap(positions, lengths, periodic, centres, radius):
    """Independent minimum image: wrap each periodic orthorhombic axis."""
    inside = np.zeros(len(positions), dtype=bool)
    for centre in centres:
        delta = np.array(positions, dtype=float) - positions[centre]
        for axis, (length, wrap) in enumerate(zip(lengths, periodic, strict=True)):
            if wrap and length != 0.0:
                delta[:, axis] -= length * np.round(delta[:, axis] / length)
        inside |= np.linalg.norm(delta, axis=1) <= radius
    return np.flatnonzero(inside)


# (positions, lengths, periodic, centres, radius, atom ids the union must hold)
_UNIONS = [
    (
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        [10.0, 10.0, 10.0],
        [True, True, True],
        [0],
        1.0,
        {0, 1},
    ),
    (
        [[0.0, 0.0, 0.0], [9.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
        [10.0, 10.0, 10.0],
        [True, True, True],
        [0],
        0.5,
        {0, 1},
    ),
    (
        [[0.0, 0.0, 0.0], [9.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
        [10.0, 10.0, 10.0],
        [False, False, False],
        [0],
        0.5,
        {0},
    ),
    (
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
        [20.0, 20.0, 20.0],
        [True, True, True],
        [0, 2],
        1.0,
        {0, 2},
    ),
]


@pytest.mark.parametrize(
    "positions, lengths, periodic, centres, radius, expected", _UNIONS
)
def test_union_ids_match_an_independent_minimum_image(
    positions, lengths, periodic, centres, radius, expected
):
    """The union's atom ids are every atom within the radius of a centre, by minimum image.

    Gap: lint and the ratchet never build this volume, and a count would pass a shifted set.
    """
    positions = np.array(positions, dtype=float)
    cell = np.diag(lengths).astype(float)
    oracle = _axis_wrap(positions, lengths, periodic, centres, radius)
    found = union_atom_ids(
        positions, cell, np.array(periodic), np.array(centres), radius
    )
    assert set(oracle.tolist()) == expected
    assert set(found.tolist()) == set(oracle.tolist())


def test_zone_is_the_volume_plus_one_cutoff():
    """The influence zone is every atom within one cutoff of a volume atom, by minimum image.

    Gap: lint and the ratchet never build an influence zone, and the union radius alone
    does not include an atom that only the cutoff reaches.
    """
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.6, 0.0, 0.0]])
    lengths = [10.0, 10.0, 10.0]
    periodic = [True, True, True]
    cell = np.diag(lengths)
    volume = np.array([0])
    # Atom 2 is 0.4 from atom 0 across the boundary, so a cutoff of 0.5 reaches it
    # and a cutoff of 0.3 does not. Atom 1 is 1.0 away, outside both.
    zone = influence_zone_ids(positions, cell, np.array(periodic), volume, 0.5)
    oracle = _axis_wrap(positions, lengths, periodic, volume, 0.5)
    assert set(oracle.tolist()) == {0, 2}
    assert set(zone.tolist()) == set(oracle.tolist())
    short = influence_zone_ids(positions, cell, np.array(periodic), volume, 0.3)
    assert set(short.tolist()) == {0}


_NEIGHBORS = [[1], [0, 2], [1, 3], [2]]
_ENVIRONMENT = [[0, 1], [0, 1, 2], [1, 2, 3], [2, 3]]


@pytest.mark.parametrize("neighbors_add", [0, 1])
def test_centres_are_noncrystal_ids_from_before_neighbors_add(neighbors_add):
    """The volume's centres are the classifier's noncrystal ids from before neighbors_add.

    Gap: lint and the ratchet never read the noncrystal ids, and the labels left after
    a graph style no longer say noncrystal.
    """
    environment = AtomicEnvironment(
        "coordination/graph",
        _NEIGHBORS,
        _ENVIRONMENT,
        neighbors_add,
        coordination_threshold=2,
        coloring_mode="grey",
    )
    labels = coordination(_NEIGHBORS, 2)
    independent = [i for i, label in enumerate(labels) if label == "noncrystal"]
    assert environment.noncrystal_ids == independent == [0, 3]
    if neighbors_add:
        expanded = set(independent)
        for centre in independent:
            expanded.update(_NEIGHBORS[centre])
        assert expanded > set(environment.noncrystal_ids)
        assert environment.atomic_environment_list[1] != "crystal"


def _basin_config(deck):
    return SimpleNamespace(
        basin=SimpleNamespace(
            whole_defect_volume_placeholder=True,
            d_exit=None,
            explore_atoms=deck,
            solver="mfpt",
            energy_thr=0.5,
            max_states=None,
        ),
        eventsearch=SimpleNamespace(refine_style="dimer", rmov=1.0),
        atomicenvironment=SimpleNamespace(
            rnei=1.5,
            rcut=4.2,
            style="coordination",
            neighbors_add=0,
            coordination_threshold=1,
            atom_coloring_mode="grey",
        ),
        frozen_atoms=None,
    )


def _entry_system():
    # Atom 2 is the only noncrystal atom. It is 4.0 from atom 1 and 5.0 from atom 0.
    return System(
        types=["Fe", "Fe", "Fe"],
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=np.array([True, True, True]),
        index=np.arange(3),
    )


@pytest.mark.parametrize("deck, allowed", [(None, {2}), ([0, 2], {2}), ([0], set())])
def test_entry_volume_holds_the_classifier_union(deck, allowed):
    """At entry the held volume is the union about the classifier's noncrystal ids.

    Gap: lint and the ratchet never enter a basin with the volume on, so they cannot
    see which atoms were held or which central atoms the explorer may use.
    """
    system = _entry_system()
    basin = BasinsGenericEvents(_basin_config(deck), None, set(), None, None, None)
    basin._initialize(system)
    entry = basin.states[0]
    centres = np.asarray(entry.environment.noncrystal_ids, dtype=int)
    oracle = _axis_wrap(
        entry.system.positions, [10.0, 10.0, 10.0], [True, True, True], centres, 1.0
    )
    zone = _axis_wrap(
        entry.system.positions,
        [10.0, 10.0, 10.0],
        [True, True, True],
        basin.defect_volume_ids,
        4.2,
    )
    assert list(basin.defect_centre_ids) == list(centres) == [2]
    assert set(basin.defect_volume_ids.tolist()) == set(oracle.tolist()) == {2}
    assert set(basin.influence_zone_ids.tolist()) == set(zone.tolist()) == {1, 2}
    assert basin.explorer.explore_atoms == allowed
    assert basin.defect_volume_radius == 1.0
    assert basin.influence_cutoff == 4.2


class _Table:
    def __init__(self, table):
        self.table = table

    def has_id_subset_table(self, ids):
        return self.table[self.table["event_id"].isin(ids)]


class _Labels:
    def __init__(self, labels):
        self.atomic_environment_list = labels

    def get_atoms_with_id(self, event_id):
        return [
            i
            for i, label in enumerate(self.atomic_environment_list)
            if label == event_id
        ]


def test_saved_rows_keep_their_central_atom_inside_the_volume(tmp_path):
    """Every connectivity row saved with a basin has its central atom inside the saved volume.

    Gap: lint and the ratchet never save a basin volume, so a row centred outside it
    would still pass every gate.
    """
    table = pd.DataFrame(
        {
            "event_id": ["keep", "other"],
            "id_final": ["other", "keep"],
            "energy_barrier": [0.1, 0.2],
            "k": [1.0, 1.0],
            "idx_backward": [1, 0],
            "idx_ref": [0, 1],
            "sym_matrix": [[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
        }
    )
    config = _basin_config(None)
    explorer = BasinGenericEventExplorer(config, _Table(table))
    volume = {0}
    explorer.explore_atoms = volume
    state = SimpleNamespace(environment=_Labels(["keep", "bulk", "keep"]))
    explorer.explore(state)
    rows = explorer.get_connectivity_table()
    system = _entry_system()
    basin = BasinsGenericEvents(config, _Table(table), set(), None, None, None)
    basin.states = {0: StateData(system=system, environment=None, neighbors_list=None)}
    basin.connectivity_table = explorer.connectivity_table
    basin._deferred_states = set()
    basin._exit_excluded_states = set()
    basin.n_explored = 0
    basin.was_capped = False
    basin.n_frontier_built = 0
    basin._n_failed = 0
    basin._n_reconstruction_attempts = 0
    basin.defect_centre_ids = np.array([0])
    basin.defect_volume_ids = np.array(sorted(volume))
    basin.influence_zone_ids = np.array([0, 1])
    basin.defect_volume_radius = 1.0
    basin.influence_cutoff = 4.2
    basin.connectivity_table.save(str(tmp_path / "basin_connectivity_0.pickle"))
    basin.save_states(str(tmp_path / "basin_states_0.npz"))
    saved_rows = pd.read_pickle(tmp_path / "basin_connectivity_0.pickle")
    saved = np.load(tmp_path / "basin_states_0.npz")
    centrals = set(saved_rows["central_atom"].astype(int))
    volume_ids = set(saved["defect_volume_ids"].astype(int))
    assert centrals == {0}
    assert centrals <= volume_ids
    assert set(rows["central_atom"].astype(int)) == centrals


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("affected", [0, 1])
def test_basin_expansion_refuses_unchecked_placements(monkeypatch, local, affected):
    """Refuse even an incomplete interior state before a draw or a live hold.

    Gap: smoke inputs do not expand through two labelled minima with different
    counts of symmetry copies or test a centre outside the held volume.
    """
    config = _basin_config(None)
    config.experimental = SimpleNamespace(local_basins=local)
    config.basin.one_event_placeholder = False
    frame = pd.DataFrame(
        [
            dict(
                event_id=start,
                id_final=end,
                idx_ref=i,
                idx_backward=1 - i,
                energy_barrier=0.1,
                k=1.0,
                sym_native=1,
                sym_matrix=[np.eye(3)] * (2 if affected == i else 1),
            )
            for i, (start, end) in enumerate([("a", "b"), ("b", "a")])
        ]
    )
    basin = BasinsGenericEvents(config, _Table(frame), set(), None, None)
    init = basin._initialize

    def start(system):
        init(system)
        # First exercise the legitimate native-only subvolume.
        off_site = _Labels(["ab"[affected], "bulk", "ab"[1 - affected]])
        assert basin.explorer.explore(SimpleNamespace(environment=off_site)) is None
        assert list(basin.explorer.get_connectivity_table().central_atom) == [2]
        basin.explorer.clear()
        basin.states[0].environment = _Labels(["bulk", "bulk", "a"])
        basin.states[1] = StateData(
            system=system,
            environment=_Labels(["bulk", "bulk", "b"]),
            neighbors_list=basin.states[0].neighbors_list,
        )

    monkeypatch.setattr(basin, "_initialize", start)
    system = _entry_system()
    before = system.positions.copy()
    result = basin.execute(system)
    assert not result.is_ok()
    assert f"state {affected} reference {affected}" in result.err_value().message
    assert basin.explored_states == list(range(affected))
    assert not basin.cacheable and basin.closed_entry is None
    assert basin.connectivity_table is None
    assert basin.explorer.get_connectivity_table().empty
    np.testing.assert_allclose(system.positions, before, atol=1e-12, rtol=0)
