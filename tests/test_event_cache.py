"""Tests for ``pykmc.event_cache``."""

import numpy as np
import pytest

from pykmc.config import EventCacheConfig
from pykmc.event_cache import EventCache, Sphere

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
    turned crystal. Rows, each in a crystal turned by a rotation and by a
    mirror unless it says otherwise:

    - the copy is a hit whose saddle displacements are the stored ones
      turned by that operation, and a miss with `orientation = same`;
    - a registered final displacement off by 0.008 A a component (inside
      `COPY_ATOL`) still hits: the turn is re-fitted over the sphere;
    - one atom at the edge of the sphere moved 0.01 A still hits, moved
      0.03 A misses: `position_tol` holds after the re-fit;
    - with the third vacancy at another site the same distance from the move
      atom, no turn maps the surroundings and the lookup misses;
    - without the third vacancy six turns map the surroundings, and the one
      that also carries a second atom's final displacement puts the saddle
      on that atom's image.

    One more row, rotation only: an event whose largest final displacement is
    0.05 A gets no turns. Its entry is counted in `entries_without_turns`,
    hits as it stands, misses in the turned crystal, and leaves the count
    when its reference row is purged.

    Gap: the examples ratchet's `any` variant is a lone vacancy. Every turned
    copy there has a proper rotation and surroundings with the full symmetry,
    and its audit compares barriers only: a wrong mirror, a turn accepted
    against surroundings it does not map, or a saddle put on a symmetric
    twin of the right atom passes it. No ratchet cell stores an entry that
    gets no turns, so the ratchet reads that count as 0 whether or not it
    counts.
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    vacancy = positions[movers[0]] + hop
    side = np.array([0.5, 0.5, -0.5]) * A  # from the move atom to a first neighbour
    reference = 7

    def without(site: np.ndarray) -> np.ndarray:
        return positions[np.linalg.norm(positions - vacancy - site, axis=1) > 1e-6]

    def nearest(where: np.ndarray, point: np.ndarray) -> int:
        return int(np.argmin(np.linalg.norm(where - point, axis=1)))

    def image(point: np.ndarray, turn: np.ndarray) -> np.ndarray:
        return ((point - vacancy) @ turn + vacancy) % (CELLS * A)

    def site(cache: EventCache, crystal: np.ndarray, turn: np.ndarray, second=None):
        """Sphere and final displacements of the hop, turned; `second` moves the helper too."""
        types = np.array(["Fe"] * len(crystal))
        mover = nearest(crystal, image(vacancy - hop, turn))
        sphere = cache.sphere(crystal, types, mover)
        final = np.zeros_like(sphere.positions)
        final[sphere.local([mover])[0]] = hop @ turn
        if second is not None:
            helper = nearest(crystal, image(vacancy - hop + side, turn))
            final[sphere.local([helper])[0]] = second @ turn
        return sphere, final

    def store(cache: EventCache, crystal: np.ndarray, row: int, second=None):
        mover = nearest(crystal, vacancy - hop)
        helper = nearest(crystal, vacancy - hop + side)
        saddle = np.zeros_like(crystal)
        saddle[mover] = 0.5 * hop
        saddle[helper] = [0.011, -0.007, 0.004]
        sphere, final = site(cache, crystal, np.eye(3), second)
        cache.store(row, sphere, sphere.indices, final, saddle, barrier=0.65)
        return {mover: saddle[mover], helper: saddle[helper]}

    def check_saddle(hit, crystal: np.ndarray, turn: np.ndarray, saddle: dict) -> None:
        there = image(crystal, turn)
        found = dict(zip(hit.atoms.tolist(), hit.displacements, strict=True))
        for atom, vector in saddle.items():
            turned_atom = nearest(there, image(crystal[atom], turn))
            np.testing.assert_allclose(found.pop(turned_atom), vector @ turn, atol=1e-6)
        assert not found

    caches = {
        orientation: EventCache(
            EventCacheConfig(enabled=True, radius=6.0, orientation=orientation),
            saddle_disp_thr=0.001,
            cell=cell,
            pbc=np.array([True, True, True]),
        )
        for orientation in ("any", "same")
    }
    stored = without(A * np.array([1.0, 0.0, -1.0]))
    elsewhere = without(A * np.array([1.0, -1.0, -1.0]))
    for cache in caches.values():
        saddle = store(cache, stored, reference)
    cache = caches["any"]
    second = np.array([0.05, -0.03, 0.02])
    twin_saddle = store(cache, positions, reference + 1, second)

    quarter_turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mirror = np.diag([-1.0, 1.0, 1.0])
    for turn in (quarter_turn, mirror):
        there = image(stored, turn)
        sphere, final = site(cache, there, turn)
        hit = cache.lookup(reference, sphere, sphere.indices, final)
        assert hit is not None and hit.barrier == 0.65
        check_saddle(hit, stored, turn, saddle)
        assert caches["same"].lookup(reference, sphere, sphere.indices, final) is None

        off = final + (np.linalg.norm(final, axis=1) > 0)[:, None] * [
            0.008,
            -0.008,
            0.0,
        ]
        check_saddle(
            cache.lookup(reference, sphere, sphere.indices, off), stored, turn, saddle
        )

        edge = sphere.indices[np.argmax(np.linalg.norm(sphere.positions, axis=1))]
        along = np.cross(there[edge] - there[sphere.indices[0]], [0.3, 0.5, 0.8])
        for shift, served in ((0.01, True), (0.03, False)):
            moved = there.copy()
            moved[edge] += shift * along / np.linalg.norm(along)
            sphere, final = site(cache, moved, turn)
            hit = cache.lookup(reference, sphere, sphere.indices, final)
            assert (hit is not None) == served

        sphere, final = site(cache, image(elsewhere, turn), turn)
        assert cache.lookup(reference, sphere, sphere.indices, final) is None

        sphere, final = site(cache, image(positions, turn), turn, second)
        hit = cache.lookup(reference + 1, sphere, sphere.indices, final)
        check_saddle(hit, positions, turn, twin_saddle)

    still = reference + 2
    small = 0.05 * hop / np.linalg.norm(hop)
    types = np.array(["Fe"] * len(stored))
    for turn, served in ((np.eye(3), True), (quarter_turn, False)):
        there = image(stored, turn)
        mover = nearest(there, image(vacancy - hop, turn))
        sphere = cache.sphere(there, types, mover)
        final = np.zeros_like(sphere.positions)
        final[sphere.local([mover])[0]] = small @ turn
        if served:
            small_saddle = np.zeros_like(there)
            small_saddle[mover] = 0.5 * small
            cache.store(still, sphere, sphere.indices, final, small_saddle, barrier=0.3)
        hit = cache.lookup(still, sphere, sphere.indices, final)
        assert (hit is not None) == served
    info = cache.take_step_info()
    assert (info["turned_hits"], info["entries_without_turns"]) == (8, 1)
    cache.purge([still])
    assert cache.take_step_info()["entries_without_turns"] == 0


QUARTER_TURN = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize(
    ("hop", "anchor", "on_axis", "site_tilt"),
    [
        # A site atom lies on the turn axis at the stored anchor's distance,
        # and comes first: it fixes no frame.
        pytest.param([1.2, 0, 0], [9.5, 1.2, 0], True, 0.0, id="atom_on_the_axis"),
        # The site's final displacement differs from the stored one by
        # 0.0085 A (within COPY_ATOL), which tilts its axis so that the true
        # anchor lies 0.881 A from it: still the anchor.
        pytest.param([0.55, 0, 0], [9.0, 1.02, 0], False, -0.0085, id="tilted_axis"),
    ],
)
def test_any_orientation_takes_site_anchors_by_their_part_off_the_turn_axis(
    hop: list, anchor: list, on_axis: bool, site_tilt: float
) -> None:
    """With `orientation = any` a site atom fixes a turn exactly when its part normal to the site's axis is more than rounding.

    The stored anchor sits off the hop axis near the edge of the sphere. In a
    quarter-turned copy, the lookup is a hit with the stored saddle turned,
    and storing the copy is refused as a duplicate.

    Gap: the examples ratchet's `any` variant is a lone bcc vacancy. Its
    anchor is a first neighbour 2.5 A from the move atom and 2.3 A off the
    <111> hop axis: the only on-axis atom at that distance (the opposite
    first neighbour) fails the height test, and a tilt of the axis within
    COPY_ATOL moves the anchor by hundredths of an A, not to within 1 A of it.
    """
    hop = np.array(hop, dtype=float)
    anchor = np.array(anchor, dtype=float)
    around = [[1.0, 9.9, 0.3], [-3.0, 2.0, 9.2], [-9.8, -1.5, -0.7]]
    rows = [[0.0, 0.0, 0.0]]  # move atom
    if on_axis:
        rows.append(np.linalg.norm(anchor) * hop / np.linalg.norm(hop))
    positions = np.array(rows + [anchor] + around)
    types = np.array(["Fe"] * len(positions))
    saddle = np.zeros_like(positions)
    saddle[0] = 0.5 * hop
    saddle[-2] = [0.011, -0.007, 0.004]
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=10.0, orientation="any"),
        saddle_disp_thr=0.001,
        cell=np.eye(3) * 40.0,
        pbc=np.array([False, False, False]),
    )
    for turn, first, tilt in ((np.eye(3), 0, 0.0), (QUARTER_TURN, 100, site_tilt)):
        sphere = Sphere(
            indices=np.arange(len(positions)) + first,
            positions=positions @ turn,
            species=types,
        )
        final = np.zeros_like(sphere.positions)
        final[0] = hop @ turn + [tilt, 0.0, 0.0]
        full = np.zeros((first + len(positions), 3))  # full-system saddle
        full[first:] = saddle @ turn
        cache.store(7, sphere, sphere.indices, final, full, barrier=0.65)
    hit = cache.lookup(7, sphere, sphere.indices, final)
    assert hit is not None
    moved = [0, len(positions) - 2]
    assert hit.atoms.tolist() == [100 + i for i in moved]
    # The turn is re-fitted on the positions alone, which are turned exactly.
    np.testing.assert_allclose(
        hit.displacements, saddle[moved] @ QUARTER_TURN, atol=1e-9
    )
    info = cache.take_step_info()
    assert (info["stored"], info["not_stored_duplicate"], info["turned_hits"]) == (
        1,
        1,
        1,
    )


def test_any_orientation_gives_no_turns_to_an_entry_with_no_atom_off_its_axis_at_any_radius() -> (
    None
):
    """With `orientation = any` an entry whose atoms all lie on its turn axis gets no turns, however far out they lie.

    At a radius of 1e9 A, r**2 - h**2 for a point on the axis cancels to a
    16 A remainder; its part normal to the axis is zero. The entry is counted
    as getting no turns, and a lookup at a quarter-turned site whose axis is
    tilted by about 1e-5 rad is a miss.

    Gap: the examples ratchet's spheres are a few A wide, where r**2 - h**2
    does not cancel.
    """
    hop = np.array([1.0, 8.0, 3.0])
    positions = np.array([[0.0, 0.0, 0.0], 1e8 * hop])
    types = np.array(["Fe", "Fe"])
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=1e9, orientation="any"),
        saddle_disp_thr=0.001,
        cell=np.eye(3) * 4e9,
        pbc=np.array([False, False, False]),
    )
    full = np.zeros((2, 3))
    full[0] = 0.5 * hop
    sphere = Sphere(indices=np.arange(2), positions=positions, species=types)
    cache.store(7, sphere, sphere.indices, np.array([hop, [0.0] * 3]), full, 0.65)
    turned = Sphere(
        indices=np.arange(2) + 100, positions=positions @ QUARTER_TURN, species=types
    )
    final = np.zeros((2, 3))
    final[0] = hop @ QUARTER_TURN + [1e-4, 0.0, 0.0]
    assert cache.lookup(7, turned, turned.indices, final) is None
    info = cache.take_step_info()
    assert (info["stored"], info["entries_without_turns"], info["misses"]) == (1, 1, 1)
