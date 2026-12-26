"""Tests for ``pykmc.refinement``."""

import concurrent.futures
import re
import math
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ase.geometry
import numpy as np
import pandas as pd
import pytest

from pykmc import System, constants
from pykmc.config import Config, EventCacheConfig, IraConfig, ReconstructionConfig
from pykmc.event_cache import REVERSE_KEYS, EventCache
from pykmc.initializer import Initializer
from pykmc.kmc import KMC
from pykmc.py_artn import RefineAttempt, RefineResult
from pykmc.refinement import (
    Refinement,
    map_reference_event,
    py_artn_refine_result,
)
from pykmc.result import Err, ErrorInfo, ErrorType, EventRefinementOutput, Ok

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
            move1_atom_index=atom,
            move2_atom_index=atom,
            central_atom_index=central,
            **values,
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


@pytest.mark.parametrize(
    ("options", "fallback", "full"),
    [
        ("defect_volume_radius = 1", [0], False),
        ("rmov = 1\npy_artn_forces = av", [0], False),
        (
            "active_volume = True\nrmov = 2.1\ndefect_volume_radius = 1\npy_artn_forces = full",
            [0, 1, 2, 3],
            True,
        ),
    ],
)
def test_union_refines_on_the_destination_defect(
    tmp_path: Path, options: str, fallback: list[int], full: bool
) -> None:
    """A mapped event shares the destination's search domain and holds its exterior fixed.

    Gap: the examples never map a hop between distinct union groups, or
    distinguish a defect centre from a site included only by neighbors_add.
    """
    from tests.eventsearch.test_dimer_strategy import StubLoggers, _raw
    from tests.test_py_artn_refine import RecordingManager

    class Manager(RecordingManager):
        def submit(self, op: str, **kwargs: Any) -> concurrent.futures.Future:
            future = concurrent.futures.Future()
            if op == "py_artn_cutoff":
                future.set_result(1.5)
            else:
                self.calls.append((op, kwargs))
                future.set_result(_raw(kwargs["positions"], seed=kwargs["seed"]))
            return future

    input_file = tmp_path / "input.in"
    original = (Path(__file__).parent / "data" / "input.in").read_text()
    input_file.write_text(
        original.replace(
            "style = partn", f"style = py_artn\ndefect_volume_mode = union\n{options}"
        )
        .replace(
            "style = cna/graph",
            "style = coordination/graph\ncoordination_threshold = 2\nneighbors_add = 1",
        )
        .replace("rnei = 2.8", "rnei = 2.1")
        + "\n[frozen_atoms]\nindices = 7\n"
    )
    # Two translated stars. Only their singly coordinated tips are centres.
    star = np.vstack((np.zeros(3), np.diag([1.9, 2.0, 2.05])))
    positions = np.vstack((star + 10, star + 40))
    kmc = KMC(Config.from_ini_file(str(input_file)))
    kmc.system = System(
        positions=positions.copy(),
        types=np.array(["Fe"] * 8),
        cell=80 * np.eye(3),
        pbc=np.ones(3, dtype=bool),
        index=np.arange(8),
    )
    manager = Manager()
    kmc.manager = manager
    kmc.loggers = StubLoggers()
    kmc.total_energy = -100.0
    kmc.rng = np.random.default_rng(1)
    init = Initializer(kmc)
    init.initialize_neighbors_list()
    init.initialize_atomic_environments()
    init.initialize_event_search()
    kmc.execute_event_searches([1])
    kmc.execute_event_searches([2, 0, 5])
    searches = {job["central_atom"]: job for _, job in manager.calls}
    source = searches[1]["options"]["defect_selection"]
    destination = searches[5]["options"]["defect_selection"]
    assert searches[2]["options"]["defect_selection"] is source
    np.testing.assert_array_equal(source.movable, [1, 2, 3])
    np.testing.assert_array_equal(destination.movable, [5, 6])
    np.testing.assert_array_equal(searches[0]["movable"], fallback)
    assert "defect_selection" not in searches[0]["options"]
    assert searches[5]["options"].get("defect_full", False) is full
    assert all("av_radii" not in job["options"] for job in searches.values())

    row = _reference_row(
        3,
        positions[:4],
        positions[:4] + [0.1, 0, 0],
        1,
        [(np.eye(3), np.arange(4))],
        0.6,
        4,
    )
    env = kmc.atomic_environment
    assert env is not None and env.atomic_environment_list is not None
    row["event_id"] = env.atomic_environment_list[5]
    refinement = kmc.execute_refinements(
        pd.DataFrame([row]), existing_pairs={(i, 3) for i in range(8) if i != 5}
    )
    (result,) = refinement.get_successes_results()
    assert result.neighbors is not None and result.min2_positions is not None
    refined = manager.calls[-1][1]
    assert refined["options"]["defect_selection"] is destination
    assert refined["options"].get("defect_full", False) is full
    np.testing.assert_array_equal(refined["movable"], [5, 6])
    held = np.isin(result.neighbors, [4, 7])
    expected = positions[result.neighbors[held]]
    np.testing.assert_allclose(refined["saddle_positions"][held], expected)
    np.testing.assert_allclose(result.min2_positions[held], expected)
    displacement = result.min2_positions - positions[result.neighbors]
    np.testing.assert_allclose(np.linalg.norm(displacement[~held], axis=1), 0.1)
    assert result.dE_forward == pytest.approx(0.6)

    # A new relaxed state still needs fresh selections with no new searches.
    kmc.system.update_positions(positions + 0.2)
    init.initialize_neighbors_list()
    init.initialize_atomic_environments()
    kmc.execute_event_searches([])
    assert kmc.defect_volumes is not None
    next_group = kmc.defect_volumes.for_site(5)
    assert next_group is not None
    np.testing.assert_allclose(next_group.centres, destination.centres + 0.2)


def _mapping_config() -> SimpleNamespace:
    return SimpleNamespace(
        eventsearch=SimpleNamespace(
            refined_energy_thr=0.1, refine_style="partn", active_volume=False
        ),
        psr=SimpleNamespace(style="ira", matching_score_thr=0.1),
        ira=IraConfig(),
        atomicenvironment=SimpleNamespace(atom_coloring_mode="full", rcut=RCUT),
        frozen_atoms=None,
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


class _FailingManager:
    """Engine pool whose every refinement fails with an `Err`, as `Refinement.execute` reads it."""

    def partn_refine(self, **kwargs: object) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(
            Err(ErrorInfo(type=ErrorType.EVENT_NOT_FOUND, message="not refined"))
        )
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


# A stored entry of each source, finite, and a lookup of a row whose barrier
# is not finite: ``held_search`` is the step's own search, not yet released.
STALE_BARRIER_SOURCES = (
    "refined",
    "reverse",
    "reverse_hit",
    "held_search",
    "released_search",
)


@pytest.mark.parametrize("active_volume", [False, True], ids=["av_off", "av_on"])
@pytest.mark.parametrize(
    "via",
    ["search", "entry", "barrier"]
    + [f"barrier_{source}" for source in STALE_BARRIER_SOURCES],
)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize(
    ("orientation", "centre", "lookup_centre"),
    [
        ("same", "move_atom", "stored"),
        ("any", "move_atom", "stored"),
        ("same", "midpoint", "stored"),
        ("same", "move_atom", "mapped"),
        ("same", "midpoint", "mapped"),
    ],
    ids=["same", "any", "same-midpoint", "same-mapped", "same-midpoint-mapped"],
)
def test_a_copy_whose_mapped_saddle_is_not_finite_is_a_miss_and_claims_no_search(
    orientation: str,
    centre: str,
    lookup_centre: str,
    bad: float,
    via: str,
    active_volume: bool,
) -> None:
    """A reference copy whose mapped saddle (or row barrier) holds a NaN or inf is a miss in `refine_single`: no search claims it, no entry serves it, and the refused search counts `search_not_stored_not_finite`.

    The site is a noisy bcc vacancy hop, mapped with the real IRA. In the
    ``search``, ``entry``, ``barrier`` and search-source cases a finite
    search of the hop at its move atom is handed over, and with the row's
    saddle finite copy 0 is a `search` hit (the control); the ``refined``,
    ``reverse`` and ``reverse_hit`` cases hand over no search and seed their
    entry with :meth:`EventCache.store` instead.
    The row's saddle is then broken on one atom that does not move.
    ``search``: a NaN saddle distance compares False with `position_tol`,
    so a fresh search used to claim the broken copy, store its own finite
    saddle and come back as a hit; now it is refused as `not_finite`
    (counted once, nothing stored) and the lookup misses. ``entry``: the
    control's entry, released, used to serve the broken copy, as a lookup
    pairs on the minimum and final displacements alone; now it misses. A
    missed copy is refined. ``barrier``: the saddle is finite and the
    row's barrier is broken; a NaN passed the search's `refined_energy_thr`
    check and was stored (an inf was counted ``energy``); now it is
    refused as `not_finite`. In ``search`` and ``barrier`` the broken row is
    refined through `Refinement.execute`, so the step-end count of unclaimed
    searches (``unmatched``) runs: the refused search is counted once,
    `not_finite`, never also `unmatched`; with a broken saddle it is left
    unclaimed for a later copy and counted at the step's end, with a broken
    barrier it is claimed (`used`) when its saddle is the copy's.
    ``barrier_<source>``: the saddle is finite,
    a finite entry of copy 0 is stored (``refined``, ``reverse``,
    ``reverse_hit``, or the control's search, still held or released) and
    serves the finite row (a control hit); the row's barrier is then
    broken, and the lookup used to come back as a hit of the stored entry,
    hiding the broken row; now both lookups are refused and counted
    `lookup_refused_barrier_not_finite` (not misses), and both copies are
    refined; ``barrier`` counts the same. The same
    holds with `centre = midpoint`, `lookup_centre = mapped`, both,
    `orientation = any`, and the active volume on.

    Gap: no examples-ratchet cell produces a NaN or inf reference saddle or
    barrier; nothing else feeds one to the cache.
    """
    positions, after, cell, atom, hop = _bcc_hop()
    types = np.array(["Fe"] * len(positions))
    config = _mapping_config()
    config.eventsearch.active_volume = active_volume
    config.eventsearch.rmov = 3.0
    config.eventsearch.rbuff = 1.0
    neighbors, row = _site_event(positions, cell, atom, hop)
    broken_row = dict(row)
    broken_row["saddle_positions"] = row["saddle_positions"].copy()
    still = 0 if row["move_atom_idx"] != 0 else 1  # an atom that does not move
    if via.startswith("barrier"):
        broken_row["energy_barrier"] = bad
    else:
        broken_row["saddle_positions"][still, 1] = bad
    search_saddle = positions.copy()
    search_saddle[atom] += 0.5 * hop

    def search() -> SimpleNamespace:
        return SimpleNamespace(
            move1_atom_index=atom,
            move2_atom_index=atom,
            central_atom_index=atom,
            min1_positions=positions.copy(),
            min2_positions=after.copy(),
            saddle_positions=search_saddle.copy(),
            dE_forward=0.65,
        )

    def refine(
        cache: EventCache, dfevent: dict, searches: list, same_step: bool = False
    ) -> list:
        """Refine the row's two copies; `same_step` keeps the last step's `Refinement`."""
        if not same_step:
            system = System(
                types=types,
                positions=positions.copy(),
                cell=cell.copy(),
                pbc=np.array([True, True, True]),
                index=np.arange(len(positions)),
            )
            neighbors_list = SimpleNamespace(
                get_neighbors=lambda cutoff, idx: neighbors
            )
            refine.refinement = Refinement(  # type: ignore[attr-defined]
                config,
                None,
                system,
                neighbors_list,
                None,
                _Manager(),
                event_cache=cache,
            )  # type: ignore[arg-type]
        refinement = refine.refinement  # type: ignore[attr-defined]
        cache.searched = searches
        refinement._take_searches()
        context: dict = {}
        n_run = refinement.n_run
        futures = refinement.refine_single(
            atom, pd.Series(dfevent), -100.0, context, 0.0
        )
        assert len(futures) == 2
        refine.finals = [context[f]["final_displacements"] for f in futures]  # type: ignore[attr-defined]
        refine.sphere = refinement._sphere(atom, positions)  # type: ignore[attr-defined]
        refine.n_run = refinement.n_run - n_run  # type: ignore[attr-defined]
        # A hit is an `Ok` marked ``C``; a refinement, the pool's `None` here.
        return [f.result() for f in futures]

    def new_cache() -> EventCache:
        return EventCache(
            EventCacheConfig(
                enabled=True,
                radius=4.0,
                search=True,
                orientation=orientation,
                centre=centre,
                lookup_centre=lookup_centre,
            ),
            saddle_disp_thr=0.001,
            cell=cell,
            pbc=np.array([True, True, True]),
        )

    source = via.removeprefix("barrier_") if via.startswith("barrier_") else None
    if source in ("refined", "reverse", "reverse_hit"):
        # Control: an entry of copy 0 of this source serves the finite row.
        cache = new_cache()
        assert refine(cache, row, []) == [None, None]
        cache.take_step_info()
        saddle = ase.geometry.find_mic(search_saddle - positions, cell, pbc=True)[0]
        cache.store(
            int(row["idx_ref"]),
            refine.sphere,  # type: ignore[attr-defined]
            neighbors,
            refine.finals[0],  # type: ignore[attr-defined]
            saddle,
            0.65,
            source=source,
        )
        stored = "stored" if source == "refined" else f"{source}_stored"
        # Not `take_step_info`: it reports `reverse_stored` only with
        # `[EventCache] reverse` on and `reverse_hit_stored` only with
        # `reverse_from_hits` too; this cache has both off.
        assert cache.counts[stored] == 1
        cache.take_step_info()
        results = refine(cache, row, [])
        assert results[0] is not None and results[0].ok_value().refined == "C"
        assert results[1] is None
        info = cache.take_step_info()
        assert (info["hits"], info["misses"]) == (1, 1)
    else:
        # Control: the finite row, copy 0 is the search's hit.
        cache = new_cache()
        results = refine(cache, row, [search()])
        assert results[0] is not None and results[0].ok_value().refined == "C"
        assert results[1] is None
        info = cache.take_step_info()
        assert (info["hits"], info["hits_search"], info["search_stored"]) == (1, 1, 1)

    if source is not None:
        # The stored entry pairs with copy 0 of the broken row: a miss. A
        # held search pairs only at its own site (sphere) in its own step.
        if source != "held_search":
            cache.release()
        results = refine(cache, broken_row, [], same_step=source == "held_search")
        assert results == [None, None], (
            f"a {source} entry served a row whose barrier is {bad}"
        )
        assert refine.n_run == 2  # type: ignore[attr-defined]  # no refinement skipped
        info = cache.take_step_info()
        # Refused for the row's barrier, counted as such and not as misses
        assert (info["hits"], info["misses"]) == (0, 0)
        assert info["lookup_refused_barrier_not_finite"] == 2
        return

    if via == "entry":
        # The control's entry, released, pairs with the broken copy too.
        cache.release()
        results = refine(cache, broken_row, [])
        assert results == [None, None], "an entry served a copy with a broken saddle"
        info = cache.take_step_info()
        assert (info["hits"], info["misses"]) == (0, 2)
        return

    # A search of the broken copy (or row) claims nothing and is counted
    # once, through a whole `execute` step so its end counts `unmatched`.
    cache = new_cache()
    config.rateconstant = SimpleNamespace(T=500.0, k0=1e-3)  # k_thr << k = 1
    config.control = SimpleNamespace(refine_thr=0.0)
    # A wrongly served hit is processed as a result, which reads this
    config.reconstruction = SimpleNamespace(saddle_disp_thr=0.001)
    refinement = Refinement(
        config,
        SimpleNamespace(info=lambda *a, **k: None, progress_bar=lambda *a, **k: None),
        System(
            types=types,
            positions=positions.copy(),
            cell=cell.copy(),
            pbc=np.array([True, True, True]),
            index=np.arange(len(positions)),
        ),
        SimpleNamespace(get_neighbors=lambda cutoff, idx: neighbors),
        SimpleNamespace(get_atoms_with_id=lambda event_id: [atom]),
        _FailingManager(),
        event_cache=cache,
    )  # type: ignore[arg-type]
    cache.searched = [search()]
    refinement.execute(pd.DataFrame([broken_row]), -100.0)
    broken = "barrier" if via == "barrier" else "saddle"
    assert [r.is_ok() for r in refinement.results] == [False, False], (
        f"a search claimed a copy with a broken {broken}"
    )
    assert refinement.n_run == 2
    info = cache.take_step_info()
    # A broken barrier refuses both lookups (counted, not misses); a broken
    # saddle misses them
    refused = 2 if via == "barrier" else 0
    assert (info["hits"], info["misses"], info["search_stored"]) == (0, 2 - refused, 0)
    assert info.get("lookup_refused_barrier_not_finite", 0) == refused
    assert info["search_not_stored_not_finite"] == 1
    assert info["search_not_stored_unmatched"] == 0
    assert len(cache) == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("order", ["broken_first", "broken_second", "broken_only"])
@pytest.mark.parametrize(
    ("broken_part", "misses", "refused", "unclaimed"),
    [
        # A NaN or inf on an atom that does not move: the copy's saddle is broken.
        ("saddle", 3, 0, "not_finite"),
        # A NaN or inf barrier: row 5's two lookups are refused, not misses.
        ("barrier", 1, 2, "unmatched"),
    ],
)
def test_a_copy_whose_mapped_saddle_is_not_finite_leaves_the_search_for_a_later_row(
    order: str,
    bad: float,
    broken_part: str,
    misses: int,
    refused: int,
    unclaimed: str,
) -> None:
    """A search that is not a copy of a row with a NaN or inf saddle or barrier stays unclaimed for a later row, and is counted once at the step's end only if no copy claims it.

    Two reference rows of the same hop at one atom are refined in one
    `Refinement.execute` step with one finite search of the hop handed over:
    row 5 has its saddle 0.3 A off the search's on the move atom, and a NaN
    or inf either on an atom that does not move or in its barrier; row 3 is
    finite, its saddle the search's. In either order row 3's copy 0 is the
    search's hit, the search is stored once and nothing is counted
    `not_finite`. ``broken_only``: row 5 alone; the search stays unclaimed
    and is counted once at the step's end, `not_finite` when the copy's
    saddle is broken and `unmatched` when its barrier is.

    Gap: no examples-ratchet cell produces a NaN or inf reference saddle or barrier.
    """
    positions, after, cell, atom, hop = _bcc_hop()
    types = np.array(["Fe"] * len(positions))
    config = _mapping_config()
    config.rateconstant = SimpleNamespace(T=500.0, k0=1e-3)  # k_thr << k = 1
    config.control = SimpleNamespace(refine_thr=0.0)
    config.reconstruction = SimpleNamespace(saddle_disp_thr=0.001)
    neighbors, row = _site_event(positions, cell, atom, hop)
    broken = dict(row)
    broken["idx_ref"] = 5
    broken["saddle_positions"] = row["saddle_positions"].copy()
    move = row["move_atom_idx"]
    side = np.cross(FRAME_TURN @ hop, [0.0, 0.0, 1.0])
    broken["saddle_positions"][move] += 0.3 * side / np.linalg.norm(side)
    if broken_part == "barrier":
        broken["energy_barrier"] = bad
    else:
        still = 0 if move != 0 else 1  # an atom that does not move
        broken["saddle_positions"][still, 1] = bad
    search_saddle = positions.copy()
    search_saddle[atom] += 0.5 * hop
    search = SimpleNamespace(
        move1_atom_index=atom,
        move2_atom_index=atom,
        central_atom_index=atom,
        min1_positions=positions.copy(),
        min2_positions=after.copy(),
        saddle_positions=search_saddle,
        dE_forward=0.65,
    )
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=4.0, search=True),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    refinement = Refinement(
        config,
        SimpleNamespace(info=lambda *a, **k: None, progress_bar=lambda *a, **k: None),
        System(
            types=types,
            positions=positions.copy(),
            cell=cell.copy(),
            pbc=np.array([True, True, True]),
            index=np.arange(len(positions)),
        ),
        SimpleNamespace(get_neighbors=lambda cutoff, idx: neighbors),
        SimpleNamespace(get_atoms_with_id=lambda event_id: [atom]),
        _FailingManager(),
        event_cache=cache,
    )  # type: ignore[arg-type]
    rows = {
        "broken_first": [broken, row],
        "broken_second": [row, broken],
        "broken_only": [broken],
    }[order]
    cache.searched = [search]
    refinement.execute(pd.DataFrame(rows), -100.0)

    info = cache.take_step_info()
    assert info.get("lookup_refused_barrier_not_finite", 0) == refused
    left = {
        reason: info.get(f"search_not_stored_{reason}", 0)
        for reason in ("not_finite", "unmatched")
    }
    if order == "broken_only":
        assert not refinement._searched[atom][0].used, "a broken copy claimed it"
        assert left == {"not_finite": 0, "unmatched": 0, unclaimed: 1}
        assert (info["hits"], info["search_stored"], len(cache)) == (0, 0, 0)
        return
    assert left == {"not_finite": 0, "unmatched": 0}
    hits = [r.ok_value().num_reference_event for r in refinement.results if r.is_ok()]
    assert hits == [3], "the broken row claimed the finite row's search"
    assert (info["hits"], info["hits_search"], info["misses"]) == (1, 1, misses)
    assert refinement.n_run == 3
    # `not_finite` is in the step's counts only when not zero.
    assert (info["search_stored"], info.get("search_not_stored_not_finite")) == (
        1,
        None,
    )
    assert [len(cache.entries.get(ref, ())) for ref in (3, 5)] == [1, 0]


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
        "not_finite_minimum",
        "not_finite_saddle",
        "hit_not_finite_minimum",
        "not_finite_old_minimum_forward_atom",
        "not_finite_old_minimum_move_atom",
        "not_finite_backward_final_nan",
        "not_finite_backward_final_inf",
        "not_finite_backward_initial_nan",
        "not_finite_backward_initial_inf",
        "energy_not_finite_backward_final_nan",
        "energy_not_finite_backward_final_inf",
        "energy_not_finite_backward_initial_nan",
        "energy_not_finite_backward_initial_inf",
        "hit_energy_not_finite_backward_final_nan",
        "hit_energy_not_finite_backward_final_inf",
        "hit_energy_not_finite_backward_initial_nan",
        "hit_energy_not_finite_backward_initial_inf",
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
    - ``ambiguous``: two copies lead back;
    - ``not_finite_minimum`` / ``not_finite_saddle``: the new minimum or the
      executed row's saddle holds a NaN: `reverse_not_stored_not_finite`,
      with no exception and no numpy warning (the minimum's NaN used to
      raise ValueError from the neighbour search, before the cache's own
      guard); ``hit_not_finite_minimum``: the same for a cache hit with
      `reverse_from_hits`, `reverse_hit_not_stored_not_finite`;
      ``not_finite_old_minimum_forward_atom``: the old minimum holds a NaN on
      an atom only the forward event moves, which the finite executed
      saddle used to overwrite, so the reverse was stored;
      ``not_finite_old_minimum_move_atom``: an inf on the move atom of the
      old minimum, which used to reach `compute_delr` (a numpy warning) and
      count `no_match`. Both: one `reverse_not_stored_not_finite`, nothing
      stored; ``not_finite_backward_<minimum>_<value>``: the backward row's
      final or initial positions hold a NaN or inf on its first atom, which
      the mapping registers and transforms: a NaN used to count `no_match`,
      an inf the same with a numpy warning (raised here); now one
      `reverse_not_stored_not_finite`, no `no_match`, nothing stored;
      ``[hit_]energy_not_finite_backward_<minimum>_<value>``: the same with
      the backward row's barrier 0.90 eV against the reverse's 0.70 eV, for
      a refined event and a cache hit: the energy check came first and
      counted `energy`; now one `reverse[_hit]_not_stored_not_finite` and
      no `energy`.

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
    if case in ("hit", "hit_not_finite_minimum") or case.startswith("hit_energy_"):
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
    if "not_finite_backward_" in case:
        minimum, value = case.split("not_finite_backward_")[1].split("_")
        key = f"{minimum}_positions"
        backward[key] = np.array(backward[key], dtype=float)
        backward[key][0, 0] = np.nan if value == "nan" else np.inf
        if "energy" in case:
            backward["energy_barrier"] = 0.90
    saddle = positions.copy()
    saddle[atom] += 0.5 * hop
    if case == "not_finite_saddle":
        saddle[forward_neighbors[1], 2] = np.nan
    elif "not_finite_minimum" in case:
        after = after.copy()
        after[backward_neighbors[1], 2] = np.nan
    initial = positions.copy()
    if case == "not_finite_old_minimum_forward_atom":
        (only_forward, *_) = sorted(set(forward_neighbors) - set(backward_neighbors))
        initial[only_forward, 1] = np.nan
    elif case == "not_finite_old_minimum_move_atom":
        initial[atom, 0] = np.inf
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
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        KMC._store_reverse_event(kmc, executed, initial, -100.0)  # type: ignore[arg-type]

    info = cache.take_step_info()
    source = "reverse_hit" if case.startswith("hit") else "reverse"
    if "not_finite" in case:
        assert info[f"{source}_not_stored_not_finite"] == 1
        assert sum(info[key] for key in REVERSE_KEYS if "not_stored" in key) == 0
        assert info[f"{source}_stored"] == 0 and len(cache) == 0
        return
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


# ------------------------------------------------------- the refine threshold

K0, TEMPERATURE = 10.0, 500.0
MARGIN = math.exp(-0.1 / (constants.KB * TEMPERATURE))


def _rate(dE: float, prefactor: float = K0) -> float:
    return prefactor * math.exp(-dE / (constants.KB * TEMPERATURE))


def _threshold_refinement(refine_thr: float, run_id: int | None = 0) -> Refinement:
    """Build the refinement of a Cu pair run, or of an ordinary one if `run_id` is None."""
    config = SimpleNamespace(
        control=SimpleNamespace(refine_thr=refine_thr, cu_pair_run_id=run_id),
        eventsearch=SimpleNamespace(refine_style="partn"),
        rateconstant=SimpleNamespace(k0=K0, T=TEMPERATURE),
        reconstruction=ReconstructionConfig(),
    )
    return Refinement(config, None, None, None, None, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("refine_thr", "barriers", "prefactors", "placements", "last", "skipped"),
    [
        # A prefactor per event: the higher barrier has the higher rate and
        # carries half of the total alone. The 0.50 eV event is skipped.
        (0.5, (0.50, 0.55), (0.01, 1000.0), (1, 1), 1, 1),
        # A lone event carries the whole rate, whatever its barrier.
        (0.9999, (0.55,), (K0,), (1,), 0, 0),
        # 0.23 eV rotations beside 0.098 eV hops at 500 K: 1.1 % each of eight
        # hops. A 0.9 eV event is not worth refining.
        (0.9999, (0.098, 0.23, 0.9), (K0,) * 3, (8, 4, 4), 1, 1),
        # One slow event on 200 placements outweighs a fast one.
        (0.9, (0.40, 0.55), (K0,) * 2, (1, 200), 1, 0),
        # 0.35 eV is within the 0.1 eV margin of the last event, 0.45 eV is not.
        (0.9, (0.30, 0.35, 0.45), (K0,) * 3, (100, 1, 1), 0, 1),
        # The whole rate asks for every event.
        (1.0, (0.05, 0.3, 0.5), (K0,) * 3, (1, 1, 1), 2, 0),
    ],
)
def test_refined_events_carry_refine_thr_of_the_rate(
    refine_thr: float,
    barriers: tuple,
    prefactors: tuple,
    placements: tuple,
    last: int,
    skipped: int,
) -> None:
    """The events under the threshold carry at most `1 - refine_thr` of the rate of every placement.

    Gap: a run cannot show an exit it left at its stored barrier.
    """
    table = pd.DataFrame(
        {
            "energy_barrier": barriers,
            "k": [_rate(dE, k0) for dE, k0 in zip(barriers, prefactors, strict=True)],
        }
    )
    refinement = _threshold_refinement(refine_thr)
    got = refinement.get_rate_thr_refine(table, np.array(placements))

    assert got == pytest.approx(table.at[last, "k"] * MARGIN, rel=1e-12)
    under = table["k"] < got
    assert int(under.sum()) == skipped
    rate = table["k"] * placements
    assert rate[under].sum() <= (1 - refine_thr) * rate.sum() + 1e-15
    refinement.config.control.refine_all = True
    assert refinement.get_rate_thr_refine(table, np.array(placements)) == 0.0


LADDER = (0.05, 0.3, 0.42, 0.55, 0.9, 1.4)
RATE26 = 0.023950492193103266  # 0.26 eV
FAST_AND_SLOW = (0.20, 1.81, 1.82, 1.83, 1.84, 1.85, 1.86, 1.87)


@pytest.mark.parametrize(
    ("refine_thr", "barriers", "prefactors", "placements", "cut", "skipped"),
    [
        # The higher barrier has the higher rate. Only the slower event is under the cut
        (0.5, (0.50, 0.55), (0.1, 1000.0), (1, 1), 0, 0),
        # No rate under the cut: `k0` takes its place
        (1e-12, (0.50, 0.55), (K0, K0), (1, 1), None, 2),
        (0.9999, (0.55,), (K0,), (1,), None, 1),
        # The largest rate under the cut, 0.3 eV, sets the threshold
        (0.5, LADDER, (K0,) * 6, (1,) * 6, 1, 4),
        (1e-12, LADDER, (K0,) * 6, (1,) * 6, 5, 0),
        (0.9999, LADDER, (K0,) * 6, (1,) * 6, 0, 5),
        # Eight hops put the hop itself under the cut, so the 0.23 eV rotations stay
        # unrefined although they carry 2 % of the rate
        (0.9999, (0.098, 0.23, 0.9), (K0,) * 3, (8, 4, 4), 0, 2),
    ],
)
def test_an_ordinary_run_compares_single_rates_with_refine_thr(
    refine_thr: float,
    barriers: tuple,
    prefactors: tuple,
    placements: tuple,
    cut: int | None,
    skipped: int,
) -> None:
    """Without `cu_pair_run_id` the threshold is the largest rate under `refine_thr` times the total, else `k0`, times exp(-0.1 eV/kT).

    `refine_all` and `preselect_directions` refine every event all the same.
    Gap: the smoke examples do not tell this rule from that of a Cu pair run.
    """
    rates = [_rate(dE, k0) for dE, k0 in zip(barriers, prefactors, strict=True)]
    table = pd.DataFrame({"energy_barrier": barriers, "k": rates})
    refinement = _threshold_refinement(refine_thr, None)
    got = refinement.get_rate_thr_refine(table, np.array(placements))
    expected = K0 if cut is None else rates[cut]
    assert got == pytest.approx(expected * MARGIN, rel=1e-12)
    assert int((table["k"] < got).sum()) == skipped
    for section, key in (
        ("control", "refine_all"),
        ("reconstruction", "preselect_directions"),
    ):
        refinement = _threshold_refinement(refine_thr, None)
        setattr(getattr(refinement.config, section), key, True)
        assert refinement.get_rate_thr_refine(table, np.array(placements)) == 0.0


@pytest.mark.parametrize(
    ("refine_thr", "barriers", "rates", "cut"),
    [
        # The total is over eight times the rate, so every rate is under the cut. The
        # rate is written out, as a change in its last digit can hide the difference
        (0.125, (0.26,) * 8, (RATE26,) * 8, 0),
        # Each slow rate is lost when it is added to the fast one. The total is then
        # the fast rate itself, which is not under the cut
        (1.0, FAST_AND_SLOW, tuple(map(_rate, FAST_AND_SLOW)), 1),
    ],
    ids=["equal rates", "one fast rate"],
)
def test_an_ordinary_run_adds_the_rates_in_table_order(
    refine_thr: float, barriers: tuple, rates: tuple, cut: int
) -> None:
    """Rates at the strict cut are judged by the total added in table order, so all eight events are refined.

    A pairwise sum rounds otherwise. It leaves out all events of the first table and
    seven of the second.
    Gap: no example has a rate this near to the cut.
    """
    assert rates == pytest.approx([_rate(dE) for dE in barriers], rel=1e-12)
    table = pd.DataFrame({"energy_barrier": barriers, "k": rates})
    refinement = _threshold_refinement(refine_thr, None)
    got = refinement.get_rate_thr_refine(table, np.ones(8, dtype=int))
    assert got == pytest.approx(rates[cut] * MARGIN, rel=1e-12)
    assert int((table["k"] >= got).sum()) == 8


@pytest.mark.parametrize("run_id", [None, 0, 3])
@pytest.mark.parametrize("fast_fails", [False, True])
def test_failed_placements_do_not_hide_slower_exits(
    fast_fails: bool, run_id: int | None
) -> None:
    """In a Cu pair run, an event whose placements all fail takes no share of the rate that `refine_thr` covers. An ordinary run makes one pass.

    A 0.05 eV event on 40 atoms counts for so much that a 0.30 eV exit falls
    under the first cut. If those placements fail, the exit must be refined and
    must stay in the results once.
    Gap: the examples hold no reference that fails on every atom it is tried on.
    """
    barriers = {1: 0.05, 2: 0.25, 3: 0.40, 4: 1.2}
    sites = {"fast": list(range(40)), "slow": [50]}
    table = pd.DataFrame(
        {
            "event_id": ["fast", "slow", "slow", "slow"],
            "idx_ref": list(barriers),
            "k": [_rate(dE) for dE in barriers.values()],
            "sym_matrix": [[np.eye(3)]] * 4,
        }
    )
    refinement = _threshold_refinement(0.999, run_id)
    refinement.loggers = SimpleNamespace(info=lambda *_: None)
    refinement.atomic_environment = SimpleNamespace(get_atoms_with_id=sites.get)
    refinement.config.frozen_atoms = None

    passes = []

    def place(rows, energy, pairs, k_thr, total):
        passes.append(total)
        for _, row in rows.iterrows():
            for atom in sites[row["event_id"]]:
                ref = int(row["idx_ref"])
                if ref == 1 and fast_fails:
                    error = ErrorInfo(ErrorType.EVENT_NOT_FOUND, "no saddle")
                    error.variables = {"n_ref_event": ref}
                    refinement.results.append(Err(error))
                    continue
                out = EventRefinementOutput(
                    central_atom_index=atom,
                    saddle_positions=np.zeros((1, 3)),
                    E_saddle=0.0,
                    refined="F" if row["k"] < k_thr else "T",
                )
                out.num_reference_event = ref
                refinement.results.append(Ok(out))

    refinement._refine_rows = place
    refinement.execute(table, 0.0)
    refined = {
        r.ok_value().num_reference_event: r.ok_value().refined
        for r in refinement.results
        if r.is_ok()
    }
    assert len(refinement.results) == 43
    again = fast_fails and run_id is not None
    assert (len(passes) > 1) == again
    slow = "T" if again else "F"
    assert {ref: refined[ref] for ref in (2, 3, 4)} == {2: slow, 3: slow, 4: "F"}


@pytest.mark.parametrize("run_id", [None, 0])
def test_directed_selection_refines_a_reverse_below_the_rate_cut(
    run_id: int | None,
) -> None:
    """Under `preselect_directions`, a much slower reverse is still refined.

    Gap: only fresh saddles can be compared during directional selection, so
    a generic rate alone must not skip a slow reverse at the live source.
    """
    barriers = (0.50, 0.55, 1.5)
    prefactors = (0.1, 1000.0, K0)
    table = pd.DataFrame(
        {
            "energy_barrier": barriers,
            "k": [_rate(dE, k0) for dE, k0 in zip(barriers, prefactors, strict=True)],
        }
    )
    total = np.ones(3, dtype=int)
    ref = _threshold_refinement(0.5, run_id)
    assert table.at[2, "k"] < ref.get_rate_thr_refine(table, total)
    ref.config.reconstruction.preselect_directions = True
    assert table.at[2, "k"] >= ref.get_rate_thr_refine(table, total)


# ------------------------------------------------- the refined barrier check

STUB_ATOMS = 4
TOTAL_ENERGY = -100.0


def _stub_refinement(
    outcomes: dict[int, object], atom_limit: float | None = None
) -> tuple[Refinement, list[str]]:
    """Build a Refinement whose refinements return ``outcomes[reference event]``, and its log."""
    config = SimpleNamespace(
        eventsearch=SimpleNamespace(
            refined_energy_thr=0.05, refine_style="partn", active_volume=False
        ),
        partn=SimpleNamespace(r_delr_sad_thr=0.4, r_delr_sad_max_thr=atom_limit),
        reconstruction=SimpleNamespace(saddle_disp_thr=0.001),
        frozen_atoms=None,
    )
    lines = []
    loggers = SimpleNamespace(
        info=lambda name, line: lines.append(line), progress_bar=lambda *a: None
    )
    atomic_environment = SimpleNamespace(get_atoms_with_id=lambda event_id: [2])
    # Every atom is an rcut neighbour, so the saddle keeps no outer atoms.
    system = SimpleNamespace(
        positions=np.zeros((STUB_ATOMS, 3)),
        cell=np.eye(3) * 10.0,
        pbc=np.array([True, True, True]),
    )
    refinement = Refinement(config, loggers, system, None, atomic_environment, None)
    refinement.get_total_refinements_todo = lambda df: (len(df), np.ones(len(df)))
    refinement.get_rate_thr_refine = lambda df, k: 0.0

    def refine_single(at_idx, dfevent, total_energy, future_context, k_thr):
        future = concurrent.futures.Future()
        future.set_result(outcomes[int(dfevent["idx_ref"])])
        future_context[future] = {
            "min2_positions": np.zeros((STUB_ATOMS, 3)),
            "num_reference_event": dfevent["idx_ref"],
            "reference_energy_barrier": 0.60,
            "neighbors": np.arange(STUB_ATOMS),
        }
        return future

    refinement.refine_single = refine_single
    return refinement, lines


def _refined(barrier: float) -> Ok:
    return Ok(
        EventRefinementOutput(
            central_atom_index=2,
            saddle_positions=np.zeros((STUB_ATOMS, 3)),
            E_saddle=TOTAL_ENERGY + barrier,
            refined="T",
        )
    )


def _moved(norm: float, atom: float | None = None) -> Err:
    return Err(
        ErrorInfo(
            type=ErrorType.EVENT_NOT_FOUND,
            message="no event found",
            variables={"central_atom": 2, "delr_sad": norm, "delr_sad_max": atom},
        )
    )


def _moved_in_python(norm: float) -> Err:
    """Return the same failure from Python ARTn, which reports no farthest atom."""
    return py_artn_refine_result(
        RefineResult(
            success=False, reason="non_finite_force", saddle_positions=None,
            e_saddle=None, e_start=None, barrier=None, curvature=None, delr_sad=norm,
            attempts=(RefineAttempt(11, None, norm, 80),), force_calls=81,
        ), 2
    )  # fmt: skip


def _no_saddle() -> Err:
    return Err(
        ErrorInfo(
            type=ErrorType.EVENT_NOT_FOUND,
            message="no event found",
            details=(4, "pARTn failed"),
            variables={"central_atom": 2, "delr_sad": None},
        )
    )


_BARRIER = ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER
_NOT_FOUND = ErrorType.EVENT_NOT_FOUND


@pytest.mark.parametrize(
    ("outcome", "atom_limit", "error", "sizes"),
    [
        # Within refined_energy_thr 0.05 eV of the row's 0.60 eV, and 0.10 eV off
        (_refined(0.62), None, None, None),
        (_refined(0.70), None, _BARRIER, (0.70, 0.60, 0.10, 0.05)),
        # The refined saddle moved 0.55 A (r_delr_sad_thr 0.4 A)
        (_moved(0.55), None, _NOT_FOUND, (0.55, 0.4)),
        # pARTn failed before a saddle (distance present but unset)
        (_no_saddle(), None, _NOT_FOUND, None),
        (_moved_in_python(0.1), None, _NOT_FOUND, None),
        (_moved_in_python(0.55), None, _NOT_FOUND, (0.55, 0.4)),
        (_moved(0.1), None, _NOT_FOUND, None),
        (_moved(0.35, 0.3), 0.2, _NOT_FOUND, (0.3, 0.2)),
        (_moved(0.35, 0.1), 0.2, _NOT_FOUND, None),
    ],
    ids=[
        "barrier within", "barrier beyond", "saddle beyond", "no saddle",
        "python within", "python beyond", "native within", "atom beyond", "atom within",
    ],
)  # fmt: skip
def test_a_refinement_off_its_reference_is_refused_and_logged_with_its_size(
    outcome: object,
    atom_limit: float | None,
    error: ErrorType | None,
    sizes: tuple[float, ...] | None,
) -> None:
    """A refined barrier more than `refined_energy_thr` from its reference row's is `REFINEMENT_INVALID_ENERGY_BARRIER`; it, or a saddle that moved beyond a distance limit, is logged with the row, the atom, the size and the limit, and each failed refinement returned keeps its own reference event.

    Reference event 3 is refined first in every case and fails before a
    saddle, so two refinements are in flight and its error must keep 3. A
    refinement that fails with its saddle within the limits, as over a start
    energy that is not finite, is a miss without a mismatch line. Python ARTn
    reports the norm but no farthest atom, and `r_delr_sad_max_thr` is unset by
    default.

    Gap: a 3-step ratchet run rarely refines a mismatch or fails after it found
    a saddle, no other test checks these errors, and the ratchet reads no log line.
    """
    refinement, lines = _stub_refinement({3: _no_saddle(), 7: outcome}, atom_limit)

    refinement.execute(
        pd.DataFrame({"event_id": ["e", "e"], "idx_ref": [3, 7]}), TOTAL_ENERGY
    )

    first, result = refinement.results
    assert first.err_value().variables["n_ref_event"] == 3
    logged = [line for line in lines if "mismatch" in line]
    assert len(logged) == (sizes is not None)
    if sizes is not None:  # the row, the atom, what was measured and its limit
        number = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
        found = [float(text) for text in re.findall(number, logged[0])]
        assert {7, 2} <= set(found)
        tolerance = 0.005 if error is _BARRIER else 1e-3  # eV, or Angstrom
        for size in sizes:  # wherever the line gives it
            assert min(abs(value - size) for value in found) <= tolerance
    if error is None:
        assert result.is_ok()
        return
    assert result.err_value().type == error
    if error is _NOT_FOUND:  # the worker's error keeps its row
        assert result.err_value().variables["n_ref_event"] == 7
