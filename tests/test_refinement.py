"""Tests for ``pykmc.refinement``."""

from types import SimpleNamespace

import numpy as np
import pytest

from pykmc.config import EventCacheConfig
from pykmc.event_cache import EventCache
from pykmc.refinement import Refinement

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
