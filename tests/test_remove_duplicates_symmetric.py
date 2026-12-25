"""``ActiveEventTable.remove_duplicates`` against the pairwise loop of develop 5d866ae.

Part 2 of ``remove_duplicates`` (symmetric copies of one reference event on
different central atoms) compared every pair of rows of the event in a Python
loop. ``_reference_remove_duplicates`` below keeps that code, with the
``_saddle_atom_ids`` it called, so the method must leave exactly the rows the
reference leaves, in the same order. The rows are built by hand on a bcc cell.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pykmc import System
from pykmc.event_table import ActiveEventTable
from pykmc.neighbors_list import NeighborsList
from pykmc.utils.geometry import compute_delr

_A = 2.855  # bcc lattice parameter
_REPEATS = 6  # 432 atoms, box 17.13 A, more than twice rcut
_RNEI, _RCUT = 2.6, 6.0
_THR = 0.3  # matching_score_thr

Bcc = tuple[System, NeighborsList]


def _reference_saddle_atom_ids(
    table: ActiveEventTable, label: int, neighbors_list: NeighborsList
) -> np.ndarray:
    """`ActiveEventTable._saddle_atom_ids` as on develop 5d866ae."""
    if "neighbors" in table.table.columns:
        ids = table.table.at[label, "neighbors"]
        if isinstance(ids, np.ndarray):
            return ids
    atom = table.table.at[label, "atom_index"]
    return np.asarray(neighbors_list.get_neighbors("rcut", atom), dtype=int)


def _reference_remove_duplicates(
    self: ActiveEventTable,
    cell: np.ndarray,
    neighbors_list: NeighborsList | None = None,
    part2: bool = True,
) -> None:
    """`ActiveEventTable.remove_duplicates` as on develop 5d866ae (comments trimmed).

    `part2=False` skips part 2, to count what part 2 removes.
    """
    duplicates = []
    # 1. Check duplicates on central atoms
    tol_energy = 0.1  # eV
    grouped = []

    for idx, row in self.table.iterrows():
        central_atom = row["atom_index"]
        dE = row["energy_barrier"]

        subset = self.table[
            (self.table["atom_index"] == central_atom)
            & (abs(self.table["energy_barrier"] - dE) < tol_energy)
        ]
        grouped.append((idx, subset))

    for idx, subset in grouped:
        pos_ref = np.array(self.table.loc[idx, "saddle_positions"])
        ids_ref = (
            None
            if neighbors_list is None
            else _reference_saddle_atom_ids(self, idx, neighbors_list)
        )
        for jdx in subset.index:
            if jdx <= idx:
                continue
            pos_comp = np.array(self.table.loc[jdx, "saddle_positions"])
            if ids_ref is not None:
                ids_comp = _reference_saddle_atom_ids(self, jdx, neighbors_list)
                if not np.array_equal(ids_ref, ids_comp):
                    if set(ids_ref.tolist()) != set(ids_comp.tolist()):
                        continue
                    pos_comp = pos_comp[pd.Index(ids_comp).get_indexer(ids_ref)]
            delr = compute_delr(pos_ref, pos_comp, cell)
            if delr < self.config.psr.matching_score_thr:
                duplicates.append(jdx)

    # 2. Check duplicates due to symmetric events applied on different central atoms.
    if neighbors_list is not None and part2:
        counts = self.table.groupby(["atom_index", "num_reference_event"]).size()
        symmetric_num_ref = counts[counts > 1].index.get_level_values(1).unique()

        for num_ref in symmetric_num_ref:
            subset = self.table[self.table["num_reference_event"] == num_ref]
            indices = subset.index.to_list()

            for i, idx in enumerate(indices):
                central_atom1 = subset.loc[idx, "atom_index"]
                env1 = _reference_saddle_atom_ids(self, idx, neighbors_list)

                for jdx in indices[i + 1 :]:
                    central_atom2 = subset.loc[jdx, "atom_index"]
                    if central_atom1 != central_atom2:
                        env2 = _reference_saddle_atom_ids(self, jdx, neighbors_list)
                        common = set(env1) & set(env2)

                        if not common:
                            continue

                        if central_atom1 not in env2:
                            continue

                        sad_pos1 = subset.loc[idx, "saddle_positions"]
                        sad_pos2 = subset.loc[jdx, "saddle_positions"]

                        map1 = {a: k for k, a in enumerate(env1)}
                        map2 = {a: k for k, a in enumerate(env2)}

                        index1 = [map1[a] for a in common]
                        index2 = [map2[a] for a in common]

                        sad_pos1 = sad_pos1[index1]
                        sad_pos2 = sad_pos2[index2]

                        delr = compute_delr(sad_pos1, sad_pos2, cell)
                        if delr < self.config.psr.matching_score_thr:
                            duplicates.append(jdx)

    self.remove(duplicates)


@pytest.fixture(scope="module")
def bcc_cell() -> Bcc:
    """Perfect bcc cell and its neighbors list."""
    grid = np.arange(_REPEATS) * _A
    corners = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    positions = np.concatenate([corners, corners + _A / 2])
    box = _REPEATS * _A
    system = System(
        types=["Fe"] * len(positions),
        positions=positions,
        cell=np.diag([box, box, box]),
        pbc=np.array([True, True, True]),
        index=np.arange(len(positions)),
    )
    return system, NeighborsList(system, _RNEI, _RCUT)


def _table(rows: list[dict], index: np.ndarray | None = None) -> ActiveEventTable:
    frame = pd.DataFrame(rows)
    if index is not None:
        frame.index = index
    return ActiveEventTable(
        SimpleNamespace(psr=SimpleNamespace(matching_score_thr=_THR)),
        event_dataframe=frame,
        rate_constant=Mock(),
    )


def _row(
    system: System,
    center: int,
    ids: np.ndarray,
    mover: int,
    hop: np.ndarray,
    ref: int = 0,
    barrier: float = 1.0,
    noise: np.ndarray | None = None,
    stored: bool = True,
) -> dict:
    """Row on `center`: atom `mover` displaced by `hop` at the saddle, in the order `ids`."""
    ids = np.asarray(ids, dtype=int)
    saddle = system.positions[ids].copy()
    saddle[ids == mover] += hop
    if noise is not None:
        saddle += noise[: len(ids)]
    return {
        "atom_index": center,
        "saddle_positions": saddle,
        "final_positions": saddle.copy(),
        "neighbors": ids if stored else None,
        "energy_barrier": barrier,
        "k": 1.0,
        "num_reference_event": ref,
        "refined": "T",
    }


def _rcut(nl: NeighborsList, atom: int) -> np.ndarray:
    return np.asarray(nl.get_neighbors("rcut", atom), dtype=int)


def _first_shell(system: System, atom: int) -> np.ndarray:
    d = system.positions - system.positions[atom]
    d -= np.diag(system.cell) * np.round(d / np.diag(system.cell))
    r = np.linalg.norm(d, axis=1)
    return np.flatnonzero((r > 0.1) & (r < 2.6))


def _apply_both(
    rows: list[dict],
    cell: np.ndarray,
    nl: NeighborsList | None,
    index: np.ndarray | None = None,
) -> tuple[list, list]:
    """Kept rows (atom, ref, saddle bytes) after the method and after the reference."""
    new, ref = _table(rows, index), _table(rows, index)
    new.remove_duplicates(cell, nl)
    _reference_remove_duplicates(ref, cell, nl)

    def kept(t: ActiveEventTable) -> list:
        return [
            (int(a), int(r), np.asarray(s).tobytes())
            for a, r, s in zip(
                t.table["atom_index"],
                t.table["num_reference_event"],
                t.table["saddle_positions"],
                strict=True,
            )
        ]

    return kept(new), kept(ref)


def test_neighbouring_and_distant_copies(bcc_cell: Bcc) -> None:
    """A hop found from two neighbouring centres is one row; a copy far away is not."""
    system, nl = bcc_cell
    m = 100
    c1, c2 = _first_shell(system, m)[:2]
    far = int(np.argmax(np.linalg.norm(system.positions - system.positions[m], axis=1)))
    hop = np.array([0.7, 0.7, 0.0])
    other_hop = np.array([0.0, -0.7, 0.7])
    rows = [
        _row(system, c1, _rcut(nl, c1), m, hop),
        _row(system, c1, _rcut(nl, c1), m, other_hop),  # 2 rows on c1: part 2 runs
        _row(system, c2, _rcut(nl, c2), m, hop),  # copy of row 0: removed
        _row(system, c2, _rcut(nl, c2), m, -hop),  # another hop: kept
        _row(system, far, _rcut(nl, far), far, hop),  # same shape far away: kept
    ]
    new, ref = _apply_both(rows, system.cell, nl)
    assert new == ref
    assert [a for a, _, _ in new] == [c1, c1, c2, far]


def test_copy_of_a_removed_row_is_removed(bcc_cell: Bcc) -> None:
    """Row C matches only row B, which matches row A: B and C both go, as in the loop."""
    system, nl = bcc_cell
    m = 200
    c1, c2, c3 = _first_shell(system, m)[:3]
    hop = np.array([0.7, 0.0, 0.7])
    step = np.array([0.2, 0.0, 0.0])  # 0.2 A per row: B-A and C-B match, C-A does not
    rows = [
        _row(system, c1, _rcut(nl, c1), m, hop),
        _row(system, c1, _rcut(nl, c1), m, -hop),
        _row(system, c2, _rcut(nl, c2), m, hop + step),
        _row(system, c3, _rcut(nl, c3), m, hop + 2 * step),
    ]
    new, ref = _apply_both(rows, system.cell, nl)
    assert new == ref
    assert [a for a, _, _ in new] == [c1, c1]


def test_pair_is_compared_one_way(bcc_cell: Bcc) -> None:
    """Row j is compared with an earlier row i only if i's centre is in j's environment.

    Row 0's stored environment lacks row 2's centre, row 2's holds row 0's: row 2 (later) is
    removed. With the rows the other way round, nothing is removed.
    """
    system, nl = bcc_cell
    m = 300
    c1, c2 = _first_shell(system, m)[:2]
    hop = np.array([-0.7, 0.7, 0.0])
    env1 = _rcut(nl, c1)
    env1 = env1[env1 != c2]  # c2 left out of c1's stored order (recycled row)
    first = _row(system, c1, env1, m, hop)
    second = _row(system, c2, _rcut(nl, c2), m, hop)
    pad = _row(system, c1, env1, m, -hop)  # second row on c1: part 2 runs
    new, ref = _apply_both([first, pad, second], system.cell, nl)
    assert new == ref
    assert [a for a, _, _ in new] == [c1, c1]
    new, ref = _apply_both([second, pad, first], system.cell, nl)
    assert new == ref
    assert len(new) == 3


def test_without_neighbors_list_part_2_is_skipped(bcc_cell: Bcc) -> None:
    """Without a neighbors list part 2 does not run: the copy on c2 stays."""
    system, nl = bcc_cell
    m = 50
    c1, c2 = _first_shell(system, m)[:2]
    hop = np.array([0.7, 0.7, 0.0])
    rows = [
        _row(system, c1, _rcut(nl, c1), m, hop),
        _row(system, c1, _rcut(nl, c1), m, -hop),
        _row(system, c2, _rcut(nl, c2), m, hop),
    ]
    new, ref = _apply_both(rows, system.cell, None)
    assert new == ref
    assert len(new) == 3


def _random_rows(
    system: System, nl: NeighborsList, seed: int, neighbors_column: bool
) -> list[dict]:
    """Several events, each copied on many centres near and far, with carried rows.

    Noise up to 0.12 A per coordinate puts many pairs near the threshold. Carried rows store their
    environment in another order, some with one atom missing or one atom added.
    """
    rng = np.random.default_rng(seed)
    n_atoms = len(system.positions)
    rows = []
    for ref in range(4):
        movers = rng.choice(n_atoms, size=6, replace=False)
        hops = [rng.normal(size=3) * 0.6 for _ in range(2)]
        for mover in movers:
            centres = list(_first_shell(system, mover)) + list(
                rng.choice(n_atoms, size=3, replace=False)
            )
            for centre in rng.choice(centres, size=7):
                hop = hops[rng.integers(2)]
                ids = _rcut(nl, centre)
                kind = rng.integers(4) if neighbors_column else 0
                if kind == 1:  # carried, another order
                    ids = rng.permutation(ids)
                elif kind == 2:  # carried, one atom fewer
                    ids = rng.permutation(np.delete(ids, rng.integers(len(ids))))
                elif kind == 3:  # carried, one atom more
                    extra = rng.integers(n_atoms)
                    if extra not in ids:
                        ids = rng.permutation(np.append(ids, extra))
                noise = rng.uniform(-0.12, 0.12, size=(len(ids), 3))
                noise[rng.random(len(ids)) < 0.7] = 0.0
                rows.append(
                    _row(
                        system,
                        int(centre),
                        ids,
                        mover,
                        hop,
                        ref=ref,
                        barrier=1.0 + 0.05 * ref + rng.uniform(0, 0.02),
                        noise=noise,
                        stored=kind > 0 and neighbors_column,
                    )
                )
    order = rng.permutation(len(rows))
    rows = [rows[k] for k in order]
    if not neighbors_column:
        for r in rows:
            del r["neighbors"]
    return rows


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("neighbors_column", [True, False], ids=["carried", "fresh"])
def test_random_tables_match_the_loop(
    bcc_cell: Bcc, seed: int, neighbors_column: bool
) -> None:
    """Random tables: the same rows as the loop, and part 2 removes some."""
    system, nl = bcc_cell
    rows = _random_rows(system, nl, seed, neighbors_column)
    new, ref = _apply_both(rows, system.cell, nl)
    assert new == ref
    # part 2 removed rows that part 1 alone keeps
    part1 = _table(rows)
    _reference_remove_duplicates(part1, system.cell, nl, part2=False)
    assert len(ref) < len(part1.table)


def test_unordered_index_matches_the_loop(bcc_cell: Bcc) -> None:
    """Table order, not label order, decides which copy is earlier."""
    system, nl = bcc_cell
    rows = _random_rows(system, nl, 7, True)
    index = np.random.default_rng(7).permutation(len(rows)) * 3 + 5
    new, ref = _apply_both(rows, system.cell, nl, index=index)
    assert new == ref


def test_the_pairs_that_can_repeat_do_not_depend_on_the_order(bcc_cell: Bcc) -> None:
    """`possible_repeats` gives the pairs that `remove_duplicates` compares, whichever row comes first.

    One event placed once at each of two atoms is no such pair. A second placement at
    one of them makes the engine compare all of its rows. A pair of which only one row
    has the other's centre in its environment counts in both orders.

    Gap: the counts of an example do not tell which rows were compared.
    """
    system, nl = bcc_cell
    m = 300
    c1, c2 = map(int, _first_shell(system, m)[:2])
    hop = np.array([-0.7, 0.7, 0.0])
    env = _rcut(nl, c1)
    once = [_row(system, c1, env[env != c2], m, hop), _row(system, c2, _rcut(nl, c2), m, hop)]  # fmt: skip
    pad = _row(system, c1, env[env != c2], m, -hop)
    live = (system.positions, system.cell, True)
    assert _table(once).possible_repeats(live) == set()
    assert len(_apply_both(once, system.cell, nl)[0]) == 2
    for rows, pair in (([*once, pad], (0, 1)), ([once[1], pad, once[0]], (0, 2))):
        assert _table(rows).possible_repeats(live) == {pair}
