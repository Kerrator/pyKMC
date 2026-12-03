"""Tests for ``pykmc.event_cache``."""

import numpy as np

from pykmc.config import EventCacheConfig
from pykmc.event_cache import EventCache

A = 2.855  # bcc Fe lattice parameter, A
CELLS = 8  # 8 x 8 x 8 cubic cells: 1024 sites, 22.84 A, two vacancies 11.42 A apart


def _bcc_with_two_vacancies() -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray]:
    """Return positions, cell, the two moving atoms and their hop vector.

    Vacancy 2 is vacancy 1 translated by four cells along x; each moving atom
    is the first neighbour of its vacancy at -(a/2)(1, 1, 1), so the second
    site is a lattice translation of the first.
    """
    grid = np.array(
        [[i, j, k] for i in range(CELLS) for j in range(CELLS) for k in range(CELLS)],
        dtype=float,
    )
    sites = np.concatenate([grid, grid + 0.5]) * A
    vacancies = [np.array([2.0, 2.0, 2.0]) * A, np.array([6.0, 2.0, 2.0]) * A]
    hop = 0.5 * A * np.ones(3)
    keep = np.ones(len(sites), dtype=bool)
    for vacancy in vacancies:
        keep &= np.linalg.norm(sites - vacancy, axis=1) > 1e-6
    positions = sites[keep]
    movers = [
        int(np.argmin(np.linalg.norm(positions - (vacancy - hop), axis=1)))
        for vacancy in vacancies
    ]
    return positions, np.eye(3) * CELLS * A, movers, hop


def test_failed_cached_event_is_purged_and_counted() -> None:
    """A cached event that fails endpoint validation leaves the cache and is counted.

    Before: the event stored at one vacancy is a hit at the lattice-translated
    vacancy, and its symmetric copy (the hop to another neighbour) is not.
    After `execution_failed`: the same lookup misses.

    Gap: no examples-ratchet run executes a cached event that fails endpoint
    validation, so nothing else reaches the purge.
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    types = np.array(["Fe"] * len(positions))
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=6.0),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    reference = 7

    def lookup(atom: int, direction: np.ndarray):
        sphere = cache.sphere(positions, types, atom)
        final = np.zeros_like(sphere.positions)
        final[sphere.local([atom])[0]] = direction
        return cache.lookup(reference, sphere, sphere.indices, final)

    first = cache.sphere(positions, types, movers[0])
    final = np.zeros_like(first.positions)
    final[first.local([movers[0]])[0]] = hop
    saddle = np.zeros_like(positions)
    saddle[movers[0]] = 0.5 * hop
    cache.store(reference, first, first.indices, final, saddle, barrier=0.65)

    hit = lookup(movers[1], hop)
    assert hit is not None
    assert hit.barrier == 0.65
    assert hit.atoms.tolist() == [movers[1]]
    np.testing.assert_allclose(hit.displacements, [0.5 * hop])
    assert lookup(movers[1], hop * np.array([1.0, 1.0, -1.0])) is None

    cache.execution_failed(reference)

    assert lookup(movers[1], hop) is None
    info = cache.take_step_info()
    assert (info["failed_cached"], info["purged"], info["entries"]) == (1, 1, 0)


def test_search_entry_serves_only_its_own_site_until_released() -> None:
    """An entry stored from a search is a hit at its own site only, until `release`.

    Within the step it is stored in, the lattice-translated site misses, so
    the step's hits from searches equal the searches stored. After `release`
    that site hits too, and both hits are counted as hits from a search.

    Gap: the ratchet's search variant has one vacancy, so no second site
    matches within a step; the two-vacancy cell would, at 25 minutes a run.
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    types = np.array(["Fe"] * len(positions))
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=6.0, search=True),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    reference = 7
    spheres = [cache.sphere(positions, types, atom) for atom in movers]

    def lookup(site: int):
        sphere = spheres[site]
        final = np.zeros_like(sphere.positions)
        final[sphere.local([movers[site]])[0]] = hop
        return cache.lookup(reference, sphere, sphere.indices, final)

    final = np.zeros_like(spheres[0].positions)
    final[spheres[0].local([movers[0]])[0]] = hop
    saddle = np.zeros_like(positions)
    saddle[movers[0]] = 0.5 * hop
    cache.store(
        reference,
        spheres[0],
        spheres[0].indices,
        final,
        saddle,
        barrier=0.65,
        source="search",
    )

    own = lookup(0)
    assert (own.source, own.barrier, own.atoms.tolist()) == (
        "search",
        0.65,
        [movers[0]],
    )
    assert lookup(1) is None

    cache.release()

    assert lookup(1).atoms.tolist() == [movers[1]]
    info = cache.take_step_info()
    assert (info["hits"], info["misses"], info["stored"]) == (2, 1, 0)
    assert (info["hits_search"], info["search_stored"], info["entries"]) == (2, 1, 1)
