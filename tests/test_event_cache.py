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


def test_any_orientation_serves_turned_copies_where_the_surroundings_turn_too() -> None:
    """With `orientation = any` a rotated or mirrored copy of a stored event is a hit, its saddle turned the same way.

    A third vacancy 4.7 A from the move atom, off every mirror plane through
    the hop, leaves one turn that maps the stored surroundings onto each
    turned crystal. The copy in a crystal turned by a rotation, and by a
    mirror, is a hit whose saddle displacements are the stored ones turned
    by that operation. With the third vacancy at another site the same
    distance from the move atom, no turn maps the surroundings and the
    lookup misses. With `orientation = same` the turned copy misses.

    Gap: the examples ratchet's `any` variant is a lone vacancy. Every turned
    copy there has a proper rotation and surroundings with the full symmetry,
    so a wrong mirror, or a turn accepted against surroundings it does not
    map, passes it.
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    vacancy = positions[movers[0]] + hop
    types = np.array(["Fe"] * (len(positions) - 1))
    reference = 7

    def without(site: np.ndarray) -> np.ndarray:
        return positions[np.linalg.norm(positions - vacancy - site, axis=1) > 1e-6]

    def nearest(where: np.ndarray, point: np.ndarray) -> int:
        return int(np.argmin(np.linalg.norm(where - point, axis=1)))

    def lookup(cache: EventCache, crystal: np.ndarray, turn: np.ndarray):
        there = ((crystal - vacancy) @ turn + vacancy) % (CELLS * A)
        sphere = cache.sphere(there, types, nearest(there, vacancy - hop @ turn))
        final = np.zeros_like(sphere.positions)
        final[np.argmin(np.linalg.norm(sphere.positions, axis=1))] = hop @ turn
        return there, cache.lookup(reference, sphere, sphere.indices, final)

    stored = without(A * np.array([1.0, 0.0, -1.0]))
    mover = nearest(stored, vacancy - hop)
    helper = nearest(stored, vacancy - hop + A * np.array([0.5, 0.5, -0.5]))
    saddle = np.zeros_like(stored)
    saddle[mover] = 0.5 * hop
    saddle[helper] = [0.011, -0.007, 0.004]
    caches = {}
    for orientation in ("any", "same"):
        caches[orientation] = cache = EventCache(
            EventCacheConfig(enabled=True, radius=6.0, orientation=orientation),
            saddle_disp_thr=0.001,
            cell=cell,
            pbc=np.array([True, True, True]),
        )
        sphere = cache.sphere(stored, types, mover)
        final = np.zeros_like(sphere.positions)
        final[sphere.local([mover])[0]] = hop
        cache.store(reference, sphere, sphere.indices, final, saddle, barrier=0.65)

    quarter_turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mirror = np.diag([-1.0, 1.0, 1.0])
    for turn in (quarter_turn, mirror):
        there, hit = lookup(caches["any"], stored, turn)
        assert hit is not None
        assert hit.barrier == 0.65
        found = dict(zip(hit.atoms.tolist(), hit.displacements, strict=True))
        for atom in (mover, helper):
            image = nearest(
                there, ((stored[atom] - vacancy) @ turn + vacancy) % (CELLS * A)
            )
            np.testing.assert_allclose(found.pop(image), saddle[atom] @ turn, atol=1e-9)
        assert not found
        assert lookup(caches["same"], stored, turn)[1] is None

    elsewhere = without(A * np.array([1.0, -1.0, -1.0]))
    assert lookup(caches["any"], elsewhere, mirror)[1] is None
    assert caches["any"].take_step_info()["turned_hits"] == 2
