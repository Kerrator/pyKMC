"""Tests for ``pykmc.refinement``."""

import concurrent.futures
from types import SimpleNamespace

import ase.geometry
import numpy as np
import pandas as pd
import pytest

from pykmc import System
from pykmc.config import EventCacheConfig, IraConfig
from pykmc.event_cache import REVERSE_KEYS, EventCache
from pykmc.kmc import KMC
from pykmc.refinement import Refinement, map_reference_event

A = 2.5  # simple cubic lattice parameter, A
CELLS = 6  # 6 x 6 x 6 cells: 216 atoms, 15 A


@pytest.mark.parametrize("active_volume", [False, True], ids=["av_off", "av_on"])
@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
@pytest.mark.parametrize(
    "where", ["min1_positions", "min2_positions", "saddle_positions", "dE_forward"]
)
def test_a_search_with_a_value_that_is_not_finite_claims_no_copy_and_is_not_stored(
    where: str, bad: float, active_volume: bool
) -> None:
    """With `[EventCache] search`, a search whose minima, saddle or barrier hold a NaN or inf is counted `not_finite` once, stored nowhere, and claims no copy.

    Two searches of one hop at one atom are handed over: the broken one
    first, then the same search with every value finite. A NaN compares
    False with every tolerance, so the broken search used to pass the copy
    checks, claim the copy (`used`), and be offered with the copy's finite
    displacements (stored), or count as `unmatched`. Now it is dropped when
    handed over: the finite search is the only one left to claim the copy,
    and is stored. With the active volume on, two more searches centred on
    another atom are handed over: the broken one is still `not_finite`
    (not `centre`), the finite one `centre`. The search counts add up to the
    searches handed over.

    Gap: no examples-ratchet cell produces a NaN or inf; nothing else feeds
    one to a search.
    """
    grid = np.array(
        [[i, j, k] for i in range(CELLS) for j in range(CELLS) for k in range(CELLS)],
        dtype=float,
    )
    positions = grid * A
    cell = np.eye(3) * CELLS * A
    types = np.array(["Fe"] * len(positions))
    atom = int(np.argmin(np.linalg.norm(positions - 2 * A, axis=1)))
    hop = np.array([1.0, 0.0, 0.0])
    neighbors = np.flatnonzero(np.linalg.norm(positions - positions[atom], axis=1) < 4)

    cache = EventCache(
        EventCacheConfig(enabled=True, radius=6.0, search=True),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    config = SimpleNamespace(
        eventsearch=SimpleNamespace(
            active_volume=active_volume,
            refined_energy_thr=0.05,
            refine_style="partn",
        )
    )
    system = SimpleNamespace(cell=cell, types=types)
    refinement = Refinement(config, None, system, None, None, None, event_cache=cache)  # type: ignore[arg-type]

    def search(broken: bool, central: int = atom) -> SimpleNamespace:
        values = {
            "min1_positions": positions.copy(),
            "min2_positions": positions.copy(),
            "saddle_positions": positions.copy(),
            "dE_forward": 0.65,
        }
        values["min2_positions"][atom] += hop
        values["saddle_positions"][atom] += 0.5 * hop
        if broken and where == "dE_forward":
            values["dE_forward"] = bad
        elif broken:
            values[where][atom, 0] = bad
        return SimpleNamespace(
            move_atom_index=atom, central_atom_index=central, **values
        )

    searches = [search(broken=True), search(broken=False)]
    if active_volume:
        other = int(neighbors[neighbors != atom][0])
        searches += [search(True, central=other), search(False, central=other)]
    cache.searched = list(searches)
    refinement._take_searches()
    assert [s.used for s in refinement._searched[atom]] == [False]
    copy_final = np.zeros((len(neighbors), 3))
    copy_final[neighbors == atom] = hop
    refinement._store_searched(
        atom,
        {"idx_ref": 7, "energy_barrier": 0.65},
        neighbors,
        copy_final,
        0.5 * copy_final,
        positions,
        copy=0,
    )
    assert [s.used for s in refinement._searched[atom]] == [True]

    info = cache.take_step_info()
    assert (info["search_not_stored_not_finite"], info["search_stored"]) == (
        1 + active_volume,
        1,
    )
    assert (info["search_not_stored_centre"], info["search_not_stored_unmatched"]) == (
        int(active_volume),
        0,
    )
    stored = cache.entries[7]
    assert len(stored) == 1 and stored[0].barrier == 0.65
    counted = info["search_stored"] + sum(
        n for key, n in info.items() if key.startswith("search_not_stored_")
    )
    assert counted == len(searches)


BCC = 2.855  # bcc Fe lattice parameter, A
BCC_CELLS = 4  # 4 x 4 x 4 cubic cells: 128 sites, 11.42 A
RCUT = 3.0  # first and second shells
# Reference frame of the reference events: a turn and a shift of the site
FRAME_TURN = np.array(
    [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]]
)  # orthonormal, det +1
FRAME_SHIFT = np.array([0.3, -1.1, 0.7])


def _bcc_hop() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Return a bcc cell with one vacancy and noise: its minimum, the minimum after a hop, the cell, the hopping atom and its hop.

    Every atom is moved up to 0.03 A at random (fixed seed), so a site
    registers onto a reference event one way only. The vacancy is in the
    middle of the cell, and the hopping atom is its first neighbour. The
    positions are wrapped into the cell.
    """
    grid = np.array(
        [
            [i, j, k]
            for i in range(BCC_CELLS)
            for j in range(BCC_CELLS)
            for k in range(BCC_CELLS)
        ],
        dtype=float,
    )
    sites = np.concatenate([grid, grid + 0.5]) * BCC
    vacancy = np.array([2.0, 2.0, 2.0]) * BCC
    sites = sites[np.linalg.norm(sites - vacancy, axis=1) > 1e-6]
    cell = np.eye(3) * BCC_CELLS * BCC
    positions = ase.geometry.wrap_positions(
        sites + np.random.default_rng(3).uniform(-0.03, 0.03, sites.shape),
        cell=cell,
        pbc=True,
    )
    atom = int(np.argmin(np.linalg.norm(sites - (vacancy - 0.5 * BCC), axis=1)))
    hop = vacancy - positions[atom]
    after = positions.copy()
    after[atom] = vacancy
    return positions, after, cell, atom, hop


def _rcut_neighbors(positions: np.ndarray, cell: np.ndarray, atom: int) -> np.ndarray:
    """Return the rcut atoms of `atom`, itself included, as `KMC` finds them."""
    distances = np.linalg.norm(
        ase.geometry.find_mic(positions - positions[atom], cell, pbc=True)[0], axis=1
    )
    return np.flatnonzero(distances < RCUT)


def _in_frame(site_positions: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Return site positions in the reference frame, atoms in `order`."""
    return site_positions[order] @ FRAME_TURN.T + FRAME_SHIFT


def _reference_row(
    idx_ref: int,
    initial: np.ndarray,
    final: np.ndarray,
    move_atom: int,
    copies: list[tuple[np.ndarray, np.ndarray]],
    barrier: float,
    idx_backward: int,
) -> dict:
    """Return a reference-table row; the saddle is halfway."""
    return {
        "idx_ref": idx_ref,
        "idx_backward": idx_backward,
        "event_id": "env",
        "initial_positions": initial,
        "final_positions": final,
        "saddle_positions": 0.5 * (initial + final),
        "types": ["Fe"] * len(initial),
        "move_atom_idx": move_atom,
        "sym_matrix": [sym for sym, _ in copies],
        "sym_perm": [perm for _, perm in copies],
        "energy_barrier": barrier,
        "k": 1.0,
    }


def _mapping_config() -> SimpleNamespace:
    return SimpleNamespace(
        eventsearch=SimpleNamespace(
            refined_energy_thr=0.1, refine_style="partn", active_volume=False
        ),
        psr=SimpleNamespace(style="ira", matching_score_thr=0.1),
        ira=IraConfig(),
        atomicenvironment=SimpleNamespace(atom_coloring_mode="full", rcut=RCUT),
    )


def _site_event(
    positions: np.ndarray, cell: np.ndarray, atom: int, hop: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Return the rcut atoms of `atom` and a reference row of its hop, in the reference frame.

    The row's atoms are the site's in reverse order. It has two copies: as
    it stands, and mirrored through the plane normal to the hop with its
    atoms permuted, so each copy's final positions differ on the site.
    """
    neighbors = _rcut_neighbors(positions, cell, atom)
    site = ase.geometry.find_mic(positions[neighbors] - positions[atom], cell)[0]
    order = np.arange(len(neighbors))[::-1]
    initial = _in_frame(site, order)
    final_site = site.copy()
    final_site[neighbors == atom] += hop
    final = _in_frame(final_site, order)
    normal = FRAME_TURN @ hop / np.linalg.norm(hop)
    mirror = np.eye(3) - 2 * np.outer(normal, normal)
    permuted = np.roll(np.arange(len(neighbors)), 1)
    copies = [(np.eye(3), np.arange(len(neighbors))), (mirror, permuted)]
    move = int(np.flatnonzero(neighbors[order] == atom)[0])
    return neighbors, _reference_row(3, initial, final, move, copies, 0.65, 4)


class _Manager:
    """Engine pool that refines nothing: every refinement fails."""

    def partn_refine(self, **kwargs: object) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(None)
        return future


def test_map_reference_event_maps_each_copy_as_refine_single_does() -> None:
    """`map_reference_event` gives the mapped initial and final positions `refine_single` uses, copy by copy.

    The reverse store (`KMC._store_reverse_event`) identifies the copy of a
    backward row with `map_reference_event`, and the refinement looks that
    copy up with its own mapping, inside `refine_single`. Both register the
    row onto the site with the real IRA and apply each copy's symmetry; if
    the two drift apart, a stored reverse entry no longer matches the
    lookup of its own copy. The site is a noisy bcc vacancy neighbour, the
    row its hop in a turned, shifted and reordered frame, with a mirrored,
    permuted second copy. For each copy, the final displacements (final
    positions less the mapped initial ones) handed to the cache lookup, and
    the wrapped final positions kept for the reconstruction, agree.
    """
    positions, _, cell, atom, hop = _bcc_hop()
    types = np.array(["Fe"] * len(positions))
    config = _mapping_config()
    neighbors, row = _site_event(positions, cell, atom, hop)
    dfevent = pd.Series(row)

    mapped = map_reference_event(
        config, positions, types, cell, neighbors, atom, dfevent
    )
    assert mapped is not None
    mapped_initial, finals = mapped
    np.testing.assert_allclose(
        mapped_initial,
        positions[atom]
        + ase.geometry.find_mic(positions[neighbors] - positions[atom], cell)[0],
        atol=1e-6,
    )
    assert np.abs(finals[0] - finals[1]).max() > 0.5  # the copies differ

    system = System(
        types=types,
        positions=positions.copy(),
        cell=cell.copy(),
        pbc=np.array([True, True, True]),
        index=np.arange(len(positions)),
    )
    neighbors_list = SimpleNamespace(get_neighbors=lambda cutoff, idx: neighbors)
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=4.0),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    refinement = Refinement(
        config, None, system, neighbors_list, None, _Manager(), event_cache=cache
    )  # type: ignore[arg-type]
    context: dict = {}
    futures = refinement.refine_single(atom, dfevent, -100.0, context, 0.0)
    assert len(futures) == len(finals) == 2
    for future, final in zip(futures, finals, strict=True):
        np.testing.assert_allclose(
            context[future]["final_displacements"], final - mapped_initial, atol=1e-9
        )
        np.testing.assert_allclose(
            context[future]["min2_positions"],
            ase.geometry.wrap_positions(final, cell=cell, pbc=True),
            atol=1e-9,
        )
    np.testing.assert_array_equal(system.positions, positions)  # restored


@pytest.mark.parametrize(
    "case",
    [
        "stored",
        "hit",
        "hit_without_from_hits",
        "recycled",
        "recycled_from_hits",
        "unrefined",
        "unrefined_from_hits",
        "no_row",
        "no_backward_row",
        "energy",
        "no_match",
        "no_registration",
        "ambiguous",
    ],
)
def test_store_reverse_event_stores_the_one_copy_that_leads_back_or_counts_why_not(
    case: str,
) -> None:
    """`KMC._store_reverse_event` stores the reverse of the executed hop, or counts the reason it does not, with the real IRA and no engine.

    The executed event is a noisy bcc vacancy hop, refined (``T``) or a
    cache hit (``C``); the backward row is the hop back from the new
    minimum, in a turned, shifted, reordered frame. Its barrier is the
    executed one less the energy difference, 0.65 - (-0.05) = 0.70 eV.

    - ``stored``: the copy that leads back is stored as `reverse`, under the
      backward row, at the hopped atom, and a lookup of it there (as the
      next step's refinement would map it) is a hit with that barrier;
    - ``hit``: a cache hit with `reverse_from_hits` is stored as
      `reverse_hit`; without the option, it counts as a refused `hit`;
    - recycled (``RT``) and unrefined (``F``) rows count separately with
      either setting of `reverse_from_hits`;
    - ``no_row`` / ``no_backward_row``: the executed or backward row is not
      in the table;
    - ``energy``: the backward row's barrier is 0.2 eV off (over
      `refined_energy_thr`);
    - ``no_match``: its only copy is mirrored, so none leads back;
      ``no_registration``: its atoms do not register (one short);
    - ``ambiguous``: two copies lead back.

    Gap: the basin branch (`reverse_not_stored("basin")` in `KMC.run`) runs
    only inside a step; the examples ratchet's reverse variants explore no
    basin.
    """
    positions, after, cell, atom, hop = _bcc_hop()
    types = np.array(["Fe"] * len(positions))
    config = _mapping_config()
    forward_neighbors, forward = _site_event(positions, cell, atom, hop)
    backward_neighbors, backward = _site_event(after, cell, atom, -hop)
    backward.update(idx_ref=4, idx_backward=3, energy_barrier=0.70)
    identity = (np.eye(3), np.arange(len(backward_neighbors)))
    backward["sym_matrix"], backward["sym_perm"] = [identity[0]], [identity[1]]
    refined, from_hits = "T", False
    if case == "hit":
        refined, from_hits = "C", True
    elif case == "hit_without_from_hits":
        refined = "C"
    elif case in ("recycled", "recycled_from_hits"):
        refined, from_hits = "RT", case == "recycled_from_hits"
    elif case in ("unrefined", "unrefined_from_hits"):
        refined, from_hits = "F", case == "unrefined_from_hits"
    elif case == "no_row":
        forward["idx_ref"] = 9
    elif case == "no_backward_row":
        backward["idx_ref"] = 9
    elif case == "energy":
        backward["energy_barrier"] = 0.90
    elif case == "no_match":
        backward["sym_matrix"] = [-np.eye(3)]
    elif case == "no_registration":
        for key in ("initial_positions", "final_positions", "saddle_positions"):
            backward[key] = backward[key][1:]
        backward["move_atom_idx"] -= 1
    elif case == "ambiguous":
        backward["sym_matrix"], backward["sym_perm"] = (
            [identity[0]] * 2,
            [identity[1]] * 2,
        )
    saddle = positions.copy()
    saddle[atom] += 0.5 * hop
    executed = pd.Series(
        {
            "refined": refined,
            "num_reference_event": 3,
            "energy_barrier": 0.65,
            "neighbors": forward_neighbors,
            "saddle_positions": saddle[forward_neighbors],
            "outer_atoms": np.array([], dtype=int),
        }
    )
    cache = EventCache(
        EventCacheConfig(
            enabled=True, radius=4.0, reverse=True, reverse_from_hits=from_hits
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    kmc = SimpleNamespace(
        event_cache=cache,
        reference_table=SimpleNamespace(table=pd.DataFrame([forward, backward])),
        total_energy=-100.05,
        config=config,
        system=SimpleNamespace(positions=after, cell=cell, types=types),
    )
    KMC._store_reverse_event(kmc, executed, positions, -100.0)  # type: ignore[arg-type]

    info = cache.take_step_info()
    source = "reverse_hit" if case == "hit" else "reverse"
    if case in ("stored", "hit"):
        assert info[f"{source}_stored"] == 1 and len(cache) == 1
        assert sum(info[key] for key in REVERSE_KEYS if "not_stored" in key) == 0
        entry = cache.entries[4][0]
        assert (entry.source, entry.barrier) == (source, pytest.approx(0.70))
        mapped = map_reference_event(
            config, after, types, cell, backward_neighbors, atom, pd.Series(backward)
        )
        assert mapped is not None
        mapped_initial, (final,) = mapped
        hit = cache.lookup(
            4,
            cache.sphere(after, types, atom),
            backward_neighbors,
            final - mapped_initial,
            copy=0,
        )
        assert (hit.source, hit.barrier) == (source, pytest.approx(0.70))
        np.testing.assert_array_equal(hit.atoms, [atom])
        np.testing.assert_allclose(hit.displacements, [-0.5 * hop], atol=1e-9)
        return
    reason = {
        "hit_without_from_hits": "hit",
        "recycled_from_hits": "recycled",
        "unrefined_from_hits": "unrefined",
        "no_backward_row": "no_row",
        "no_registration": "no_match",
    }.get(case, case)
    assert info[f"reverse_not_stored_{reason}"] == 1
    assert sum(info[key] for key in REVERSE_KEYS if "not_stored" in key) == 1
    assert info["reverse_stored"] == 0 and len(cache) == 0
