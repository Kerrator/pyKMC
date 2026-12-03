"""Tests for ``pykmc.event_cache``."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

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
      `COPY_ATOL`) still hits: the turn is re-fitted over the sphere and
      the final displacements, which tilts the saddle by under 1e-3 A;
    - one atom at the edge of the sphere moved 0.01 A still hits, moved
      0.03 A misses: `position_tol` holds after the re-fit;
    - with the third vacancy at another site the same distance from the move
      atom, no turn maps the surroundings and the lookup misses;
    - without the third vacancy six turns map the surroundings, and the one
      that also carries a second atom's final displacement puts the saddle
      on that atom's image.

    One more row, rotation only: an event whose largest final displacement is
    0.05 A hits as it stands and in the turned crystal: its turns come from
    the atom positions, however small the displacements.

    Gap: the examples ratchet's `any` variant is a lone vacancy. Every turned
    copy there has a proper rotation and surroundings with the full symmetry,
    and its audit compares barriers only: a wrong mirror, a turn accepted
    against surroundings it does not map, or a saddle put on a symmetric
    twin of the right atom passes it.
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

    def check_saddle(hit, crystal, turn, saddle: dict, atol: float = 1e-6) -> None:
        there = image(crystal, turn)
        found = dict(zip(hit.atoms.tolist(), hit.displacements, strict=True))
        for atom, vector in saddle.items():
            turned_atom = nearest(there, image(crystal[atom], turn))
            np.testing.assert_allclose(found.pop(turned_atom), vector @ turn, atol=atol)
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
        hit = cache.lookup(reference, sphere, sphere.indices, off)
        check_saddle(hit, stored, turn, saddle, atol=1e-3)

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
    for turn in (np.eye(3), quarter_turn):
        there = image(stored, turn)
        mover = nearest(there, image(vacancy - hop, turn))
        sphere = cache.sphere(there, types, mover)
        final = np.zeros_like(sphere.positions)
        final[sphere.local([mover])[0]] = small @ turn
        if turn is not quarter_turn:
            small_saddle = np.zeros_like(there)
            small_saddle[mover] = 0.5 * small
            cache.store(still, sphere, sphere.indices, final, small_saddle, barrier=0.3)
        hit = cache.lookup(still, sphere, sphere.indices, final)
        assert hit is not None and hit.atoms.tolist() == [mover]
        np.testing.assert_allclose(hit.displacements, [0.5 * small @ turn], atol=1e-6)
    info = cache.take_step_info()
    assert (info["turned_hits"], info["entries_without_turns"]) == (9, 0)


NI = 3.52  # fcc Ni lattice parameter, A
THIRD = Rotation.from_rotvec(np.deg2rad(120) * np.ones(3) / np.sqrt(3)).as_matrix().T
QUARTER = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
MIRROR_Z = np.diag([1.0, 1.0, -1.0])
TILT = Rotation.from_rotvec([0.0, np.deg2rad(2.0), 0.0]).as_matrix().T @ QUARTER
OBLIQUE = Rotation.from_rotvec(np.deg2rad(50) * np.array([1, 2, 3]) / np.sqrt(14))
OBLIQUE = OBLIQUE.as_matrix().T
ABOUT_X = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def _crystal(a: float, fcc: bool) -> np.ndarray:
    """Return the fcc or bcc sites within 10 A of a site, nearest first."""
    n = int(20.0 / a) + 1
    grid = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3), axis=-1).reshape(-1, 3)
    if fcc:
        keep = grid.sum(axis=1) % 2 == 0
    else:
        keep = np.all(grid % 2 == grid[:, :1] % 2, axis=1)
    points = grid[keep] * a / 2
    points = points[np.argsort(np.linalg.norm(points, axis=1), kind="stable")]
    return points[np.linalg.norm(points, axis=1) < 10.0]


def _entry(kind: str) -> tuple:
    """Return positions, species, final displacements and saddle of a stored event.

    The first atom sits at the centre and hops; the saddle is half the hop.
    Shapes from the IRA-hybrid benchmark of `orientation = any`.
    """
    hop = np.array([NI / 2, NI / 2, 0.0])
    if kind in ("ni", "nicr", "small"):
        positions = _crystal(NI, fcc=True)
        hop = [0.11, 0.0, 0.0] if kind == "small" else hop
    elif kind == "fe":
        positions = _crystal(A, fcc=False)
        hop = 0.5 * A * np.ones(3)
    elif kind == "plane":  # one (001) plane; the hop leaves it by 0.04 A
        positions = _crystal(NI, fcc=True)
        positions = positions[np.abs(positions[:, 2]) < 1e-9]
        hop = [NI / 2, NI / 2, 0.04]
    elif kind == "boundary":  # the nearest atom off the hop axis is 1.0 A off it
        angles = [(5.0, 0.3), (5.0, 1.1), (5.0, 2.2), (6.5, 0.8), (6.5, 2.6)]
        angles += [(8.0, 1.7), (8.0, 4.0), (9.2, 0.5)]
        positions = np.array(
            [[0, 0, 0], [0, 0, 2.5], [1, 0, 2], [-2.4, 0.3, 1.1], [0.4, 2.3, -1.2]]
            + [[1.8, 1.6, 1.7], [-1.1, -2, 0.8], [0.6, -1.7, -2.1], [3.1, 0.2, 0.4]]
            + [[-0.5, 3, 0.6], [2, -2.2, 2.4], [-2.6, 1.8, -1.5]]
            + [[r * np.cos(t), r * np.sin(t), 0.7 * np.sin(2 * t)] for r, t in angles]
        )
        hop = [0.0, 0.0, 2.5]
    elif kind == "line":  # every atom on the hop axis
        positions = np.array([[0, 0, 0], [0, 0, 2.5], [0, 0, -2.5], [0, 0, 5.0]])
        hop = [0.0, 0.0, 2.5]
    else:  # "degenerate": a site candidate on the hop axis ("+axis": in both)
        positions = [[0, 0, 0], [0, 0, 2.4], [1.6, 0, 0.8], [-0.7, 1.5, 1.1]]
        positions = np.array(positions + [[0.5, -1.8, -0.9]])
        if kind == "degenerate+axis":
            positions = np.vstack([positions, [0, 0, np.hypot(1.6, 0.8)]])
        hop = [0.0, 0.0, 2.4]
    positions = np.asarray(positions, dtype=float)
    species = np.array(["Ni"] * len(positions))
    if kind == "nicr":  # 20% Cr: no turn but the planted one fits
        species[np.random.default_rng(0).random(len(positions)) < 0.2] = "Cr"
        species[0] = "Ni"
    field = np.zeros_like(positions)
    field[0] = hop
    saddle = 0.5 * field
    if kind == "nicr":
        saddle[1] = [0.011, -0.007, 0.004]
    return positions, species, field, saddle


def _cache_with(stored: tuple) -> EventCache:
    """Return an `orientation = any` cache holding one stored event (row 7)."""
    positions, species, field, saddle = stored
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=10.0, orientation="any"),
        saddle_disp_thr=0.001,
        cell=np.eye(3) * 40.0,
        pbc=np.array([False, False, False]),
    )
    sphere = Sphere(
        indices=np.arange(len(positions)), positions=positions, species=species
    )
    cache.store(7, sphere, sphere.indices, field, saddle, barrier=0.65)
    return cache


@pytest.mark.parametrize(
    ("kind", "turn", "change", "served", "without_turns"),
    [
        # Noisy crystals: every site atom moved 0.008 A from the turned entry.
        pytest.param("ni", THIRD, "noise", True, 0, id="ni_fcc_third_noisy"),
        pytest.param("fe", THIRD, "noise", True, 0, id="fe_bcc_third_noisy"),
        pytest.param("nicr", THIRD, "noise", True, 0, id="nicr_fcc_third_noisy"),
        pytest.param("nicr", QUARTER @ MIRROR_Z, None, True, 0, id="roto_reflection"),
        pytest.param("ni", QUARTER, "shift", False, 0, id="edge_atom_shifted_0.03"),
        pytest.param("ni", QUARTER, "wrong_field", False, 0, id="field_not_a_turn"),
        # A flat sphere: only the hop's 0.04 A out of the plane tells the
        # mirror image from the sphere.
        pytest.param("plane", MIRROR_Z, None, True, 0, id="coplanar_mirror"),
        pytest.param("plane", np.eye(3), None, True, 0, id="coplanar_identity"),
        pytest.param("boundary", TILT, None, True, 0, id="boundary_anchor_tilted"),
        pytest.param("small", THIRD, "noise", True, 0, id="small_displacement_0.11"),
        # The site has an atom more than the entry: unpaired, so a miss.
        pytest.param(
            "degenerate", np.eye(3), "axis_atom", False, 0, id="site_atom_on_axis"
        ),
        pytest.param(
            "degenerate+axis", OBLIQUE, None, True, 0, id="atom_on_axis_in_both"
        ),
        # No two atoms out of line: no turns. A turn about the line leaves
        # the entry as it stands; a turn off the line misses.
        pytest.param("line", QUARTER, None, True, 1, id="all_on_axis_turned_about_it"),
        pytest.param("line", ABOUT_X, None, False, 1, id="all_on_axis_turned_off_it"),
    ],
)
def test_any_orientation_serves_a_copy_when_a_turn_fits_the_sphere_and_the_final_displacements(
    kind: str, turn: np.ndarray, change: str, served: bool, without_turns: int
) -> None:
    """With `orientation = any` a lookup hits when some turn maps the stored sphere onto the site's within `position_tol` and the final displacements within `COPY_ATOL`, with the stored saddle turned by it.

    The saddle of a hit is the planted turn applied to the stored saddle, on
    the site atoms the turn carries the moved atoms to, within 1e-3 A. The
    entry is counted in `entries_without_turns` exactly when no two of its
    atoms are out of line with the centre, and leaves the count when purged.

    Gap: the examples ratchet's `any` variant is a lone bcc vacancy with a
    proper rotation and full symmetry, and its audit compares barriers only.
    No ratchet cell has a flat sphere, an atom near the old single-anchor
    cutoff, a 0.1 A displacement, an atom on the hop axis or an all-on-axis
    entry.
    """
    stored = _entry(kind)
    cache = _cache_with(stored)
    positions, species, field, saddle = stored
    there, final = positions @ turn, field @ turn
    if change == "noise":
        noise = np.random.default_rng(1).normal(size=there.shape)
        noise *= 0.008 / np.linalg.norm(noise, axis=1, keepdims=True)
        there = there + noise * (np.arange(len(there)) > 0)[:, None]
    elif change == "shift":
        there[-1] += [0.03, 0.0, 0.0]
    elif change == "wrong_field":
        final[0] = [0.0, 0.0, 2.5]
    elif change == "axis_atom":
        there = np.vstack([there, [0.0, 0.0, np.linalg.norm(there[2])]])
        species = np.append(species, species[0])
        final = np.vstack([final, np.zeros(3)])
    sphere = Sphere(
        indices=np.arange(len(there)) + 100, positions=there, species=species
    )
    hit = cache.lookup(7, sphere, sphere.indices, final)
    assert (hit is not None) == served
    if served:
        moved = np.flatnonzero(np.linalg.norm(saddle, axis=1) > 0.001)
        atoms = [
            100 + int(np.argmin(np.linalg.norm(there - point, axis=1)))
            for point in positions[moved] @ turn
        ]
        assert hit.atoms.tolist() == atoms
        np.testing.assert_allclose(hit.displacements, saddle[moved] @ turn, atol=1e-3)
    assert cache.take_step_info()["entries_without_turns"] == without_turns
    cache.purge([7])
    assert cache.take_step_info()["entries_without_turns"] == 0


def test_any_orientation_picks_one_turn_whatever_the_atom_order() -> None:
    """With `orientation = any`, when several turns fit the sphere and the final displacements, the hit's saddle does not depend on the order of the atoms.

    A vacancy hop in a perfect fcc Ni sphere, turned by 120 degrees about
    [111]: four turns map the sphere and the hop onto the site (the hop's own
    symmetry), and as the saddle also moves a first neighbour, each puts a
    different saddle there. Over eight orders of the non-centre atoms, of the
    entry and of the site together, the lookup gives one saddle: the same
    atoms, by position, with the same displacements.

    Gap: the examples ratchet runs one atom order, and its audit compares
    barriers only.
    """
    positions, species, field, saddle = _entry("ni")
    saddle[1] = [0.011, -0.007, 0.004]
    there = positions @ THIRD
    saddles = set()
    for seed in range(8):
        order = np.concatenate(
            [[0], 1 + np.random.default_rng(seed).permutation(len(positions) - 1)]
        )
        cache = _cache_with((positions[order], species, field[order], saddle[order]))
        sphere = Sphere(
            indices=np.arange(len(there)), positions=there[order[::-1]], species=species
        )
        hit = cache.lookup(7, sphere, sphere.indices, (field @ THIRD)[order[::-1]])
        saddles.add(
            tuple(
                sorted(
                    (tuple(np.round(sphere.positions[atom], 6)), tuple(np.round(d, 9)))
                    for atom, d in zip(hit.atoms, hit.displacements, strict=True)
                )
            )
        )
    assert len(saddles) == 1
