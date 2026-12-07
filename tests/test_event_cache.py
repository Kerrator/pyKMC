"""Tests for ``pykmc.event_cache``."""

import itertools
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pykmc.config import EventCacheConfig
from pykmc.event_cache import (
    COPY_ATOL,
    REVERSE_HIT_KEYS,
    REVERSE_KEYS,
    SEARCH_KEYS,
    WHEN_NONZERO,
    EventCache,
    Sphere,
)
from pykmc.event_table import ActiveEventTable
from pykmc.kmc import KMC
from pykmc.refinement import Refinement
from pykmc.result import Err, ErrorInfo, ErrorType, Ok
from .conftest import make_rate_constant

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


@pytest.mark.parametrize(
    ("source", "identified"), [(None, False), ("refined", False), ("refined", True)]
)
def test_failed_cached_event_is_purged_and_counted(
    source: str | None, identified: bool
) -> None:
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

    cache.execution_failed(reference, source, hit.entry_id if identified else None)

    assert lookup(movers[1], hop) is None
    info = cache.take_step_info()
    assert (info["failed_cached"], info["purged"], info["entries"]) == (1, 1, 0)
    by_source = {k: v for k, v in info.items() if k.startswith("failed_cached_")}
    assert by_source == ({"failed_cached_refined": 1} if source else {})
    assert info.get("purged_collateral") == (0 if identified else None)
    assert info.get("purged_unattributed") == (None if identified else 1)


@pytest.mark.parametrize(
    ("source", "replaced"),
    [
        ("refined", False),
        ("search", False),
        ("reverse", False),
        ("reverse_hit", False),
        ("search", True),
    ],
)
def test_failed_cached_row_counts_the_entry_that_served_it(
    config_Cu, monkeypatch, source, replaced
) -> None:
    """Failure counts the selected hit's source and purges every entry of its reference.

    Gap: the examples ratchet has no failed cached event. Two copies at one
    atom and reference are served by different entries; the first lookup
    fails validation after the second lookup has already succeeded.
    """
    positions, _, movers, _ = _bcc_with_two_vacancies()
    cache, (site, _), (field, _), saddle = _reverse_cache(search=True)
    config_Cu.eventcache = EventCacheConfig(
        enabled=True, radius=6.0, search=True, reverse=True, reverse_from_hits=True
    )
    sim = KMC(config_Cu)
    sim.event_cache = cache
    sim.loggers = SimpleNamespace(info=lambda *args: None)
    sim.active_table = ActiveEventTable(config_Cu, make_rate_constant(config_Cu))
    sim.reference_table = SimpleNamespace(
        table=pd.DataFrame({"idx_ref": [7], "event_id": ["vacancy"], "k_pref": [1.0]})
    )
    refinement = Refinement(config_Cu, None, None, None, None, None, event_cache=cache)
    sibling = "search" if source == "refined" else "refined"
    events = []
    for origin, direction, barrier in [(source, 1, 0.65), (sibling, -1, 0.70)]:
        final = direction * field
        cache.store(7, site, site.indices, final, direction * saddle, barrier, origin)
        hit = cache.lookup(7, site, site.indices, final)
        assert hit is not None and hit.source == origin
        event = refinement._hit_output(movers[0], hit, positions, 0.0)
        event.num_reference_event = 7
        event.dE_forward = hit.barrier
        events.append(event)
    active = sim.add_active_events(events)
    if replaced:
        # The active rows still hold their original saddles. Even an identical
        # search stored after a purge is a different entry from the one that served.
        cache.purge([7])
        cache.store(7, site, site.indices, field, saddle, 0.65, source)
    monkeypatch.setattr(sim, "_select_event", lambda table: (0, 1.0, 1.0))

    def validate(idx, table):
        barrier = table.table.at[idx, "energy_barrier"]
        if barrier == 0.65:
            return Err(
                ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "wrong minimum")
            )
        return Ok(barrier)

    monkeypatch.setattr(sim, "_reconstruction_active_event", validate)
    result, _, _, idx, refs, topologies = sim.reconstruction(active)
    assert (result.ok_value(), idx, refs, topologies) == (0.70, 0, [7], ["vacancy"])
    info = cache.take_step_info()
    assert (info["failed_cached"], info["purged"], info["entries"]) == (
        1,
        3 if replaced else 2,
        0,
    )
    assert info["purged_collateral"] == 1
    assert "purged_unattributed" not in info
    by_source = {k: v for k, v in info.items() if k.startswith("failed_cached_")}
    assert by_source == {f"failed_cached_{source}": 1}


def test_any_orientation_serves_turned_copies_where_the_surroundings_turn_too() -> None:
    """With `orientation = any` a rotated or mirrored copy of a stored event is a hit, its saddle turned the same way.

    A third vacancy 4.7 A from the move atom, off every mirror plane through
    the hop, leaves one turn that maps the stored surroundings onto each
    turned crystal. Rows, each in a crystal turned by a rotation and by a
    mirror unless it says otherwise:

    - the copy is a hit whose saddle displacements are the stored ones
      turned by that operation, and a miss with `orientation = same`;
    - storing the copy is refused as a duplicate, where `orientation =
      same` stores it as a new entry;
    - a registered final displacement off by 0.008 A a component (inside
      `COPY_ATOL`) still hits: the turn is re-fitted over the sphere and
      the final displacements, which tilts the saddle by under 1e-3 A;
    - one atom at the edge of the sphere moved 0.01 A still hits; moved
      0.03 A it hits too, by a minimax turn that shares the 0.03 A out
      (0.018 A, inside `position_tol`), and moved 0.05 A it misses (a
      weighted fit puts every turn at least 0.026 A off);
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
        copy = np.zeros_like(there)
        copy[nearest(there, image(vacancy - hop, turn))] = 0.5 * hop @ turn
        for each in caches.values():
            each.store(reference, sphere, sphere.indices, final, copy, barrier=0.65)

        off = final + (np.linalg.norm(final, axis=1) > 0)[:, None] * [
            0.008,
            -0.008,
            0.0,
        ]
        hit = cache.lookup(reference, sphere, sphere.indices, off)
        check_saddle(hit, stored, turn, saddle, atol=1e-3)

        edge = sphere.indices[np.argmax(np.linalg.norm(sphere.positions, axis=1))]
        along = np.cross(there[edge] - there[sphere.indices[0]], [0.3, 0.5, 0.8])
        for shift, served in ((0.01, True), (0.03, True), (0.05, False)):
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
    assert (info["turned_hits"], info["entries_without_turns"]) == (11, 0)
    assert (info["not_stored_duplicate"], info["entries"]) == (2, 3)
    info = caches["same"].take_step_info()
    assert (info["not_stored_duplicate"], info["entries"]) == (0, 3)


NI = 3.52  # fcc Ni lattice parameter, A
THIRD = Rotation.from_rotvec(np.deg2rad(120) * np.ones(3) / np.sqrt(3)).as_matrix().T
QUARTER = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
MIRROR_Z = np.diag([1.0, 1.0, -1.0])
TILT = Rotation.from_rotvec([0.0, np.deg2rad(2.0), 0.0]).as_matrix().T @ QUARTER
OBLIQUE = Rotation.from_rotvec(np.deg2rad(50) * np.array([1, 2, 3]) / np.sqrt(14))
OBLIQUE = OBLIQUE.as_matrix().T
ABOUT_X = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
ODD = Rotation.from_rotvec([0.74, -0.86, 0.41]).as_matrix().T
TWOFOLD = np.diag([-1.0, -1.0, 1.0])


def _unit_noise(seed: int, shape: tuple, amplitude: float) -> np.ndarray:
    """Return random vectors of length `amplitude`, none on the first row."""
    noise = np.random.default_rng(seed).normal(size=shape)
    noise *= amplitude / np.linalg.norm(noise, axis=1, keepdims=True)
    noise[0] = 0.0
    return noise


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
    species = None
    if kind in ("ni", "nicr", "small", "weak"):
        positions = _crystal(NI, fcc=True)
        hop = {"small": [0.11, 0.0, 0.0], "weak": [0.009, 0.0, 0.0]}.get(kind, hop)
    elif kind == "fe":
        positions = _crystal(A, fcc=False)
        hop = 0.5 * A * np.ones(3)
    elif kind == "fe_vacancy":  # the hop's target empty; distorted 0.004 A
        hop = 0.5 * A * np.ones(3)
        positions = _crystal(A, fcc=False)
        positions = positions[np.linalg.norm(positions - hop, axis=1) > 1e-6]
        positions = positions + _unit_noise(3, positions.shape, 0.004)
    elif kind == "twofold":  # a twofold axis along the hop, distorted 0.001 A
        half = [[1.2, 0.01, 0.4], [0.13, 1.25, 0.4], [1.1, 1.1, 0.6]]
        half = np.array(half + [[8.7, 1.2, 0.19], [8.7, 1.26, 0.19]])
        positions = np.vstack([np.zeros(3), half, half @ TWOFOLD])
        positions = positions + _unit_noise(13, positions.shape, 0.001)
        hop = [0.0, 0.0, 0.7]
    elif kind == "cross":  # four atoms 2 A out, in a plane
        positions = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [-2, 0, 0], [0, -2, 0]])
        species = np.array(list("ABCDE"))
        hop = [0.4, -0.1, 0.2]
    elif kind == "flow":  # every atom moves 3 A along x
        positions = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]])
        positions = np.vstack([positions, [[3, 0, 0], [0, 3, 0]]])
        species = np.array(list("ABCDEF"))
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
    if species is None:
        species = np.array(["Ni"] * len(positions))
    if kind == "nicr":  # 20% Cr: no turn but the planted one fits
        species[np.random.default_rng(0).random(len(positions)) < 0.2] = "Cr"
        species[0] = "Ni"
    field = np.zeros_like(positions)
    field[0] = hop
    if kind == "flow":
        field[:] = [3.0, 0.0, 0.0]
    saddle = 0.5 * field
    if kind == "nicr":
        saddle[1] = [0.011, -0.007, 0.004]
    elif kind == "twofold":
        saddle[1] = [0.25, 0.13, 0.0]
    elif kind == "fe_vacancy":  # a second neighbour
        saddle[np.argmin(np.linalg.norm(positions - [A, 0, 0], axis=1))] = [
            0.08,
            -0.02,
            0.03,
        ]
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


@pytest.mark.parametrize("source", ["refined", "search", "reverse", "reverse_hit"])
def test_audits_identify_the_source_and_turn_of_each_hit(source: str) -> None:
    """Two hits with the same audit triple retain their individual match orientations.

    Gap: the examples ratchet checks the number of turns and worst error separately.
    """
    positions, species, field, saddle = _entry("cross")
    cache = EventCache(
        EventCacheConfig(
            enabled=True,
            orientation="any",
            audit=True,
            search=True,
            reverse=True,
            reverse_from_hits=True,
        ),
        saddle_disp_thr=0.001,
        cell=np.eye(3) * 40.0,
        pbc=np.zeros(3, dtype=bool),
    )
    atoms = np.arange(len(positions))
    site = Sphere(atoms, positions, species)
    cache.store(7, site, atoms, field, saddle, barrier=0.65, source=source)
    cache.release()
    for turn, refined in ((np.eye(3), 0.653), (QUARTER, None), (QUARTER, 0.653)):
        hit = cache.lookup(
            7, Sphere(atoms, positions @ turn, species), atoms, field @ turn
        )
        assert hit is not None
        cache.record_audit(
            0, 7, hit.barrier, refined, source=hit.source, turned=hit.turned
        )

    info = cache.take_step_info()
    triple = [0, 7, 0.003]
    assert info["audit_errors"] == [triple, triple]
    assert info["audit_records"] == [[*triple, source, False], [*triple, source, True]]
    assert (info["turned_hits"], info["audited"], info["audit_failed"]) == (2, 2, 1)
    assert "audit_records" not in cache.take_step_info()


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
        pytest.param(
            "small", THIRD, "tilted_field", True, 0, id="small_displacement_0.11"
        ),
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
        # A hit needs only some turn within the tolerances: no least-squares
        # fit is, but the minimax fit is (0.019 A) ...
        pytest.param("cross", QUARTER, "tangential", True, 0, id="minimax_fit_0.019"),
        # ... and the fit of the positions alone is (0.009 A a component).
        pytest.param("flow", QUARTER, "skewed_field", True, 0, id="positions_fit"),
        # Two hits; the planted turn fits better (0.008 against 0.009 A) and
        # puts the saddle on another atom: the unturned entry pairs too ...
        pytest.param("fe_vacancy", THIRD, "noise", True, 0, id="unturned_fits_worse"),
        # ... and only a later seed gives the planted turn.
        pytest.param("twofold", ODD, "noise", True, 0, id="later_seed_fits_better"),
        # A 0.009 A hop in a perfect crystal: every turn of the crystal pairs
        # the atoms, and many the final displacements.
        pytest.param("weak", OBLIQUE, None, True, 0, id="weak_field_oblique"),
    ],
)
def test_any_orientation_serves_a_copy_when_a_turn_fits_the_sphere_and_the_final_displacements(
    kind: str, turn: np.ndarray, change: str, served: bool, without_turns: int
) -> None:
    """With `orientation = any` a lookup hits when some turn maps the stored sphere onto the site's within `position_tol` and the final displacements within `COPY_ATOL`, with the stored saddle turned by it.

    The saddle of a hit is the planted turn applied to the stored saddle, on
    the site atoms the turn carries the moved atoms to, within 1e-3 A; where
    other turns, or the entry as it stands, fit too, the planted turn fits
    best. The entry is counted in `entries_without_turns` exactly when no
    two of its atoms are out of line with the centre, and leaves the count
    when purged.

    Rows earlier matchers got wrong: turns seeded from the largest final
    displacement missed the flat sphere's mirror, the 0.11 A hop leaning
    0.0085 A across, and the 0.009 A hop; the least-squares re-fit alone
    missed `minimax_fit_0.019` and `positions_fit`; taking the unturned
    entry, or the first seed's turns, as soon as they fit put the saddle of
    `unturned_fits_worse` and `later_seed_fits_better` on the wrong atom.
    The boundary-anchor and on-axis rows keep shapes that broke older
    seedings.

    Gap: the examples ratchet's `any` variant is a lone bcc vacancy with a
    proper rotation and full symmetry, and its audit compares barriers only.
    No ratchet cell has a flat sphere, an atom near the old single-anchor
    cutoff, a 0.1 A displacement, an atom on the hop axis, an all-on-axis
    entry, a copy only a minimax fit maps, or two turns that both fit.
    """
    stored = _entry(kind)
    cache = _cache_with(stored)
    positions, species, field, saddle = stored
    there, final = positions @ turn, field @ turn
    if change == "noise":
        noise = np.random.default_rng(1).normal(size=there.shape)
        noise *= 0.008 / np.linalg.norm(noise, axis=1, keepdims=True)
        there = there + noise * (np.arange(len(there)) > 0)[:, None]
    elif change == "tilted_field":  # across the 0.11 A hop, within COPY_ATOL
        final[0] += [0.0, 0.0085, 0.0085]
    elif change == "tangential":  # 0.019 A round the axis, one atom back
        tangent = there @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0, 0, 0]])
        there = there + 0.019 * tangent / 2.0 * np.array([[1], [1], [1], [1], [-1]])
    elif change == "skewed_field":
        final = final + 0.009 * np.array([[1, 0, 0]] * 5 + [[-1, 0, 0]])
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


def _tie_turn(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the turn with these first two columns (made orthonormal)."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float) - (first @ second) * first
    second /= np.linalg.norm(second)
    return np.column_stack([first, second, np.cross(first, second)])


@pytest.mark.parametrize("shape", ["triangle", "twofold", "ni"])
@pytest.mark.parametrize("permuted", ["site", "stored", "both"])
def test_any_orientation_picks_one_turn_whatever_the_atom_order(
    shape: str, permuted: str
) -> None:
    """With `orientation = any`, when several turns fit the sphere and the final displacements, the hit's saddle does not depend on the order of the atoms in the site, in the stored entry, or in either independently.

    Each shape has several turns that fit equally, and a saddle that also
    moves a neighbour of the centre, so each puts a different saddle on the
    site:

    - a centre and an equilateral triangle 2 A out, the hop normal to its
      plane (six turns);
    - eight random atoms and their copies half a turn about the hop (two
      turns);
    - the fcc Ni sphere turned 120 degrees about [111] (four turns).

    The first two are turned so that the fitting turns' matrix elements
    differ by about 1e-6, where a pick that compared them pairwise within
    1e-6 depended on the order they came in. Over six orders of the atoms
    (all of the triangle's; twelve of the twofold shape's), the lookup gives
    one saddle: the same atoms, by position, with the same displacements.

    Gap: the examples ratchet runs one atom order, and its audit compares
    barriers only.
    """
    if shape == "ni":
        positions, species, field, saddle = _entry("ni")
        saddle[1] = [0.011, -0.007, 0.004]
        turn = THIRD
    else:
        if shape == "triangle":
            angles = 2 * np.pi * np.arange(3) / 3
            ring = 2.0 * np.column_stack([np.cos(angles), np.sin(angles), 0 * angles])
            positions = np.vstack([np.zeros(3), ring])
            out = np.array([np.cos(np.pi / 6), np.sin(np.pi / 6), 0.0])
            delta, up = 0.9e-6, np.array([0.0, 0.0, 1.0])
            turn = _tie_turn(
                delta * out + np.sqrt(1 - delta**2) * up,
                -np.sqrt(1 - delta**2) * out + delta * up,
            )
        else:
            side = 2.0 * np.random.default_rng(19).normal(size=(8, 3))
            positions = np.vstack([np.zeros(3), side, side @ TWOFOLD])
            delta = 0.5e-6 - 1e-16
            turn = _tie_turn(
                [delta, 0.6, np.sqrt(1 - delta**2 - 0.36)], [-1.0, 0.0, 0.0]
            )
        species = np.array(["Ni"] * len(positions))
        field = np.zeros_like(positions)
        field[0] = [0.0, 0.0, 1.0]
        saddle = 0.5 * field
        saddle[1] = [0.12, 0.24, 0.36]
    if shape == "triangle":
        orders = [np.array([0, *rest]) for rest in itertools.permutations([1, 2, 3])]
    else:
        orders = [
            np.random.default_rng(seed).permutation(len(positions))
            for seed in range(12 if shape == "twofold" else 6)
        ]
    plain = np.arange(len(positions))
    saddles = set()
    for i, order in enumerate(orders):
        stored = order if permuted != "site" else plain
        site = {"site": order, "stored": plain}.get(permuted, orders[i - 1])
        cache = _cache_with(
            (positions[stored], species[stored], field[stored], saddle[stored])
        )
        sphere = Sphere(
            indices=plain, positions=(positions @ turn)[site], species=species[site]
        )
        hit = cache.lookup(7, sphere, sphere.indices, (field @ turn)[site])
        saddles.add(
            tuple(
                sorted(
                    (int(site[atom]), tuple(np.round(d, 6)))
                    for atom, d in zip(hit.atoms, hit.displacements, strict=True)
                )
            )
        )
    assert len(saddles) == 1


def _cache(
    orientation: str,
    tol: float = 0.02,
    centre: str = "move_atom",
    lookup_centre: str = "stored",
) -> EventCache:
    """Return an empty cache of the given orientation, 10 A sphere, no periodicity."""
    return EventCache(
        EventCacheConfig(
            enabled=True,
            radius=10.0,
            orientation=orientation,
            position_tol=tol,
            centre=centre,
            lookup_centre=lookup_centre,
        ),
        saddle_disp_thr=0.001,
        cell=np.eye(3) * 40.0,
        pbc=np.array([False, False, False]),
    )


def _sphere(positions: np.ndarray, species: np.ndarray) -> Sphere:
    """Return a site whose atoms are indexed 0, 1, ..."""
    positions = np.asarray(positions, dtype=float)
    return Sphere(
        indices=np.arange(len(positions)), positions=positions, species=species
    )


# The finite tests' caches: (orientation, centre, lookup_centre). `any` comes
# with `centre = move_atom` and `lookup_centre = stored` only.
FINITE_VARIANTS = pytest.mark.parametrize(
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


def test_any_orientation_refuses_a_midpoint_or_mapped_centre() -> None:
    """`orientation = any` with `centre = midpoint` or `lookup_centre = mapped` raises NotImplementedError naming both; every other combination constructs.

    `EventCacheConfig` refuses the combination first; the refused configs
    here skip its validation, so the constructor's own refusal is checked.

    Gap: every examples-ratchet variant runs a cache that constructs; a
    ratchet cannot expect a construction refusal.
    """
    for centre, lookup_centre in [
        ("midpoint", "stored"),
        ("move_atom", "mapped"),
        ("midpoint", "mapped"),
    ]:
        with pytest.raises(
            NotImplementedError,
            match=f"orientation = any with centre = {centre}, "
            f"lookup_centre = {lookup_centre}$",
        ):
            EventCache(
                EventCacheConfig.model_construct(
                    enabled=True,
                    radius=10.0,
                    orientation="any",
                    centre=centre,
                    lookup_centre=lookup_centre,
                ),
                saddle_disp_thr=0.001,
                cell=np.eye(3) * 40.0,
                pbc=np.array([False, False, False]),
            )
    for orientation, centre, lookup_centre in [
        ("any", "move_atom", "stored"),
        ("same", "midpoint", "stored"),
        ("same", "move_atom", "mapped"),
        ("same", "midpoint", "mapped"),
    ]:
        cache = _cache(orientation, centre=centre, lookup_centre=lookup_centre)
        assert (cache.orientation, cache.centre, cache.lookup_centre) == (
            orientation,
            centre,
            lookup_centre,
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("where", ["final_displacement", "position"])
@FINITE_VARIANTS
def test_a_value_that_is_not_finite_is_a_miss_and_is_not_stored(
    orientation: str, centre: str, lookup_centre: str, where: str, bad: float
) -> None:
    """A lookup whose site has a NaN or inf position or final displacement misses, and an event with one (or a NaN or inf saddle displacement) is not stored, with no numpy warning.

    The site is the stored sphere itself (a hit) with one value broken. A
    NaN compared with a tolerance is False, so a NaN final-displacement
    error passed the `COPY_ATOL` check and the broken site was a hit. The
    refused stores are counted in `not_stored_not_finite`, which the step's
    counts leave out while it is zero. A refused search's
    `search_not_stored_not_finite` is written only with `search` on, so with
    it off (here) the step's counts have no search key. The same holds with
    `centre = midpoint`, `lookup_centre = mapped` and both.

    Gap: no examples-ratchet cell produces a NaN or inf; nothing else feeds
    one to the cache, and a ratchet cannot inject one.
    """
    positions = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]])
    species = np.array(list("ABCD"))
    field = 0.1 * positions
    saddle = 0.5 * field
    cache = _cache(orientation, centre=centre, lookup_centre=lookup_centre)
    site = _sphere(positions, species)
    cache.store(7, site, site.indices, field, saddle, barrier=0.65)
    assert cache.lookup(7, site, site.indices, field) is not None
    broken, broken_field = positions.copy(), field.copy()
    if where == "position":
        broken[1, 0] = bad
    else:
        broken_field[1, 0] = bad
    broken_site = _sphere(broken, species)
    broken_saddle = saddle.copy()
    broken_saddle[1, 2] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cache.lookup(7, broken_site, site.indices, broken_field) is None
        info = cache.take_step_info()
        assert (info["hits"], info["misses"]) == (1, 1)
        assert "not_stored_not_finite" not in info
        assert "search_not_stored_not_finite" not in info
        cache.store(8, broken_site, site.indices, broken_field, saddle, barrier=0.65)
        cache.store(8, site, site.indices, field, broken_saddle, barrier=0.65)
        cache.store(
            9, broken_site, site.indices, broken_field, saddle, 0.65, "search", 0
        )
    info = cache.take_step_info()
    assert (info["not_stored_not_finite"], info["stored"], info["entries"]) == (2, 0, 1)
    assert not any(key.startswith("search_") for key in info)  # `search` is off
    assert 8 not in cache.entries and 9 not in cache.entries


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("where", ["inside", "outside", "centre"])
@FINITE_VARIANTS
def test_a_system_position_that_is_not_finite_is_a_miss_and_is_not_stored(
    orientation: str, centre: str, lookup_centre: str, where: str, bad: float
) -> None:
    """A full system with a NaN or inf position, built into a sphere by `sphere`, misses at lookup and is refused at store, with no exception and no numpy warning.

    A NaN distance is never below the radius, so `sphere` used to leave a
    NaN or inf neighbour out and the site, one atom short, was a hit (and a
    store of it was accepted). A NaN or inf centre left the sphere empty and
    lookup and store raised IndexError. An atom outside the radius counts
    too: with a NaN or inf position it could be anywhere. The finite control
    (the same system, all finite) still hits. The same holds with `centre =
    midpoint`, `lookup_centre = mapped` and both.

    Gap: no examples-ratchet cell produces a NaN or inf position, and a
    ratchet cannot inject one.
    """
    positions = np.array(
        [[20.0, 20, 20], [22, 20, 20], [20, 22, 20], [20, 20, 22], [35, 20, 20]]
    )
    species = np.array(list("ABCDE"))
    field = np.zeros_like(positions)
    field[1, 0] = 0.2
    saddle = 0.5 * field
    neighbors = np.arange(4)
    cache = _cache(orientation, centre=centre, lookup_centre=lookup_centre)
    site = cache.sphere(positions, species, 0)
    # With `midpoint` the atoms held reach twice the radius: the fifth atom,
    # 15 A out, is held but outside every event's sphere.
    held = [0, 1, 2, 3] if centre == "move_atom" else [0, 1, 2, 3, 4]
    assert site.finite and site.indices.tolist() == held
    cache.store(7, site, neighbors, field[:4], saddle, barrier=0.65)
    assert cache.lookup(7, site, neighbors, field[:4]) is not None
    broken = positions.copy()
    broken[{"inside": 1, "outside": 4, "centre": 0}[where], 1] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        broken_site = cache.sphere(broken, species, 0)
        assert cache.lookup(7, broken_site, neighbors, field[:4]) is None
        cache.store(8, broken_site, neighbors, field[:4], saddle, barrier=0.65)
    assert not broken_site.finite
    info = cache.take_step_info()
    assert (info["hits"], info["misses"]) == (1, 1)
    assert (info["not_stored_not_finite"], info["stored"], info["entries"]) == (1, 1, 1)
    assert 8 not in cache.entries


def _twofold_noisy(seed: int) -> tuple:
    """Return the stored event and site of the early-stop row (seed 6).

    A centre, 22 random atoms 1 to 8 A out and their copies half a turn
    about z, all moved 0.0005 A; the site is that turned by ODD, every atom
    but the centre moved 0.013 A. The hop is 0.7 A along z; the saddle also
    moves the first random atom.
    """
    rng = np.random.default_rng(seed)
    side = rng.normal(size=(22, 3))
    side *= np.linspace(1.0, 8.0, len(side))[:, None] / np.linalg.norm(
        side, axis=1, keepdims=True
    )
    positions = np.vstack([np.zeros(3), side, side @ TWOFOLD])

    def noise(amplitude: float) -> np.ndarray:
        step = rng.normal(size=positions.shape)
        step *= amplitude / np.linalg.norm(step, axis=1, keepdims=True)
        step[0] = 0.0
        return step

    positions = positions + noise(0.0005)
    there = positions @ ODD + noise(0.013)
    field = np.zeros_like(positions)
    field[0, 2] = 0.7
    saddle = 0.5 * field
    saddle[1] = [0.25, 0.13, 0.0]
    return positions, field, saddle, there


def test_any_orientation_picks_the_best_hit_when_a_whole_sphere_fit_gives_it() -> None:
    """With `orientation = any` the hit picked is the best of every group of turns, also when only a whole-sphere fit, not ranked by the inner atoms, gives it.

    Two groups of turns map the site, one per twofold copy, and put the
    saddle's second atom on site atom 1 or on its copy, 23. Group 23's
    candidates are the better on the inner atoms (0.0154 against 0.0156 A)
    and its least-squares fit over the whole sphere is a hit at 0.014641 A;
    group 1's is a hit at 0.014443 A. The search stopped after group 23, as
    its hit was ahead of every remaining candidate's inner errors, though a
    fit is a new turn that those do not bound. Each group's floors
    (`Floors`) bound every turn that keeps its inner pairing, the fits
    included, and keep group 1 in the search.

    Gap: the examples ratchet's `any` variant is a lone vacancy whose turned
    copies fit exactly; it has no two groups within 0.0002 A of each other.
    """
    positions, field, saddle, there = _twofold_noisy(6)
    species = np.array(["Ni"] * len(positions))
    cache = _cache("any")
    stored = _sphere(positions, species)
    cache.store(7, stored, stored.indices, field, saddle, barrier=0.65)
    site = _sphere(there, species)
    hit = cache.lookup(7, site, site.indices, field @ ODD)
    assert hit is not None
    assert hit.atoms.tolist() == [0, 1]
    np.testing.assert_allclose(hit.displacements, saddle[[0, 1]] @ ODD, atol=2e-3)


def _tolerance_edge(seed: int) -> tuple:
    """Return the nine-atom stored event and site of the minimax rows.

    Nine atoms of nine species, 2 A random spreads, with random final
    displacements; the site is that turned by ODD, every atom but the centre
    moved 0.018 A in a random direction and every final-displacement
    component 0.0099 A either way: the planted turn is within both
    tolerances.
    """
    rng = np.random.default_rng(seed)
    positions = rng.normal(size=(9, 3)) * 2.0
    positions[0] = 0.0
    field = rng.normal(size=(9, 3)) * 2.0
    shift = rng.normal(size=positions.shape)
    shift *= 0.018 / np.linalg.norm(shift, axis=1, keepdims=True)
    shift[0] = 0.0
    there = positions @ ODD + shift
    final = field @ ODD + rng.choice([-1.0, 1.0], size=field.shape) * 0.0099
    return positions, field, there, final


@pytest.mark.parametrize("mirrored", [False, True], ids=["rotation", "mirror"])
@pytest.mark.parametrize("seed", [0, 2, 5])
def test_any_orientation_serves_a_copy_only_a_minimax_turn_maps(
    seed: int, mirrored: bool
) -> None:
    """With `orientation = any` a copy that some turn maps within the tolerances is a hit, though every least-squares fit misses, on the inner atoms or on the whole sphere.

    Nine atoms (all inner), each moved 0.018 A and each final-displacement
    component 0.0099 A: the least-squares fits miss by 1.28 to 2.33 times
    the tolerances, and Lawson's re-weighting stalled outside them (seed
    2), needed over a hundred steps (seed 5) or more than the eight it had
    (seed 0).
    The minimax fit is now linear programs on the largest error, tried on
    any pairing that re-weighted fits do not show to have no hit. The site
    is also mirrored through z. The hit's saddle is the stored one turned
    by a turn within `COPY_ATOL` of the planted one on every component.

    Gap: the examples ratchet's copies fit exactly; none is at the edge of
    both tolerances.
    """
    positions, field, there, final = _tolerance_edge(seed)
    turn = ODD @ MIRROR_Z if mirrored else ODD
    if mirrored:
        there, final = there @ MIRROR_Z, final @ MIRROR_Z
    species = np.arange(len(positions))
    cache = _cache("any")
    stored = _sphere(positions, species)
    cache.store(7, stored, stored.indices, field, 0.5 * field, barrier=0.65)
    site = _sphere(there, species)
    hit = cache.lookup(7, site, site.indices, final)
    assert hit is not None
    assert hit.atoms.tolist() == list(range(len(positions)))
    np.testing.assert_allclose(
        hit.displacements, 0.5 * field @ turn, atol=COPY_ATOL + 1e-6
    )


def test_any_orientation_serves_a_copy_only_a_whole_sphere_minimax_turn_maps() -> None:
    """With `orientation = any` a copy whose inner atoms pass but whose whole sphere only a minimax turn maps is a hit.

    35 atoms of 35 species, 1 to 8 A out; the site is that turned, each atom
    moved 0.019 A round the z axis, the 18 nearest the centre one way and
    the rest the other. The inner atoms pass a least-squares fit, but on the
    whole sphere no least-squares fit is within 0.02 A; the planted turn is
    (0.019 A). The whole-sphere check tried the least-squares fits only.

    Gap: the examples ratchet's copies fit exactly; none is at the edge of
    `position_tol` on the whole sphere.
    """
    turn = Rotation.from_rotvec([0.43, -0.32, 0.61]).as_matrix().T
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(35, 3))
    positions *= np.linspace(1.0, 8.0, 35)[:, None] / np.linalg.norm(
        positions, axis=1, keepdims=True
    )
    positions[0] = 0.0
    field = np.zeros_like(positions)
    field[0] = [0.4, 0.1, -0.2]
    planted = positions @ turn
    round_z = np.cross(planted, [0.0, 0.0, 1.0])
    round_z[0] = [0.0, 1.0, 0.0]
    round_z /= np.linalg.norm(round_z, axis=1, keepdims=True)
    round_z[0] = 0.0
    round_z[:18] *= -1.0
    species = np.arange(len(positions))
    cache = _cache("any")
    stored = _sphere(positions, species)
    cache.store(7, stored, stored.indices, field, 0.5 * field, barrier=0.65)
    site = _sphere(planted + 0.019 * round_z, species)
    hit = cache.lookup(7, site, site.indices, field @ turn)
    assert hit is not None
    assert hit.atoms.tolist() == [0]
    np.testing.assert_allclose(hit.displacements, 0.5 * field[[0]] @ turn, atol=1e-3)


@pytest.mark.parametrize(
    ("orientation", "turn"),
    [("same", np.eye(3)), ("any", np.eye(3)), ("any", QUARTER)],
    ids=["same", "any_unturned", "any_quarter"],
)
def test_an_atom_exactly_position_tol_from_its_partner_is_a_miss(
    orientation: str, turn: np.ndarray
) -> None:
    """A site atom exactly `position_tol` (1/32 A, exact in binary) farther from the centre than its stored partner misses, and 1/64 A farther hits, with either orientation.

    A hit pairs every atom closer than `position_tol`. With `any`, the site
    atoms are first screened by their distance from the centre (the radial
    pre-check, the lead atom's and the seed atoms' candidates), and every
    screen keeps only differences below `position_tol`, as the pairing
    does; with `same` the pairing alone decides.

    Gap: the examples ratchet's copies fit to 1e-6 A; none sits on the
    tolerance.
    """
    positions = np.array([[0.0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
    species = np.array(list("ABCD"))
    field = np.zeros_like(positions)
    field[0] = [0.4, -0.1, 0.2]
    cache = _cache(orientation, tol=1 / 32)
    stored = _sphere(positions, species)
    cache.store(7, stored, stored.indices, field, 0.5 * field, barrier=0.65)
    for shift, served in ((1 / 32, False), (1 / 64, True)):
        there = positions @ turn
        there[1] *= 1.0 + shift / 2.0
        site = _sphere(there, species)
        hit = cache.lookup(7, site, site.indices, field @ turn)
        assert (hit is not None) == served


@pytest.mark.parametrize("geometry", ["axis", "ulp"])
@FINITE_VARIANTS
def test_an_rcut_atom_exactly_rcut_from_the_move_atom_is_stored_and_compared(
    orientation: str, centre: str, lookup_centre: str, geometry: str
) -> None:
    """An atom the rcut neighbour list keeps at exactly `rcut` from the move atom is in the stored entry, so a site where it is another species misses.

    `rcut` = `radius` = 2 A, the move atom hops 1 A (a midpoint centre
    0.5 A out, a floored radius of 2.5 A) and one stationary Ni atom sits
    2 A from it on the far side, so 2.5 A from the midpoint. The neighbour
    list (`cKDTree.query_ball_point`, as `NeighborsList` builds it) keeps
    it; the cache cut with a strict `<` at `rcut` (`move_atom`) or `rcut`
    plus the offset (`midpoint`), left it out, and the same site with Cu
    there was a hit. ``axis``: along x, as in the review. ``ulp``: along
    (2, 3, 5), where the distance from the midpoint rounds one ulp above
    the floor, so a `<=` cut would still leave it out. The Ni site is the
    control (a hit). The same holds with `centre = midpoint`, `lookup_centre
    = mapped`, both, and `orientation = any`.

    Gap: no examples-ratchet cell puts an atom at exactly `rcut`.
    """
    rcut = 2.0
    direction = np.array([1.0, 0, 0] if geometry == "axis" else [2.0, 3, 5])
    direction /= np.linalg.norm(direction)
    move = np.array([10.0, 10, 10])
    positions = np.array([move, move - rcut * direction])
    cell = np.eye(3) * 20.0
    neighbors = np.asarray(
        cKDTree(positions, boxsize=np.diag(cell)).query_ball_point(move, rcut)
    )
    assert neighbors.tolist() == [0, 1]  # both are rcut atoms
    field = np.array([1.0 * direction, np.zeros(3)])
    saddle = 0.5 * field
    if geometry == "ulp" and centre == "midpoint":
        assert np.linalg.norm(positions[1] - (move + 0.5 * direction)) > rcut + 0.5
    cache = EventCache(
        EventCacheConfig(
            enabled=True,
            radius=rcut,
            orientation=orientation,
            centre=centre,
            lookup_centre=lookup_centre,
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
        rcut=rcut,
    )
    nickel = np.array(["Ni", "Ni"])
    cache.store(7, cache.sphere(positions, nickel, 0), neighbors, field, saddle, 0.65)
    assert cache.take_step_info()["stored"] == 1
    for species, served in ((nickel, True), (np.array(["Ni", "Cu"]), False)):
        site = cache.sphere(positions, species, 0)
        hit = cache.lookup(7, site, neighbors, field)
        assert (hit is not None) == served, f"{species.tolist()}: hit {served}"
    (entry,) = cache.entries[7]
    assert len(entry.species) == 2, "the rcut atom was left out of the entry"


@pytest.mark.parametrize("orientation", ["same", "any"])
def test_search_entry_serves_only_its_own_site_until_released(orientation: str) -> None:
    """An entry stored from a search is a hit at its own site and copy only, until `release`.

    Within the step it is stored in, the lattice-translated site misses, and
    so do other copies of the event at its own atom, each then stored as a
    search entry of its own, not refused as a duplicate. Rows:

    - copy 1, the hop with a neighbour's move turned a third of a turn about
      the hop axis (a turned match);
    - copy 2, a mirror image whose final displacements differ from copy 0's
      by 0.012 A in the reference frame, so the catalogue keeps both, and by
      0.0085 A a component on the site, turned 45 degrees, under `COPY_ATOL`
      (an unturned match by tolerance), with a saddle 0.18 A away: it gets
      its own barrier and saddle, not copy 0's;
    - copy 1's final displacements looked up under copy 0's index: only a
      turn of copy 0's entry fits them, and a held entry is not turned, so
      it misses (and hits once released);
    - copy 0's search offered a second time while held: refused as a
      duplicate, once; the other copies' searches are not.

    So the step's hits from searches equal the searches stored, with either
    orientation. After `release` the other site and copy 1 miss no more,
    and every hit is counted as a hit from a search.

    Gap: the ratchet's search variant has one vacancy, so no second site
    matches within a step (the two-vacancy cell would, at 25 minutes a run),
    it runs with `orientation = same` (the `any` variant has no search), and
    its records show no copies that close.
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    types = np.array(["Fe"] * len(positions))
    cache = EventCache(
        EventCacheConfig(
            enabled=True, radius=6.0, search=True, orientation=orientation
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    reference = 7
    spheres = [cache.sphere(positions, types, atom) for atom in movers]
    side = np.array([0.5, 0.5, -0.5]) * A  # from a move atom to a first neighbour
    second = np.array([0.05, -0.03, 0.02])  # that neighbour's final move
    third = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # about hop
    apart = np.array([0.012, 0.0, 0.0])  # copies 0 and 2, reference frame
    nudge = Rotation.from_euler("z", 45, degrees=True).apply(apart)  # on the site
    assert np.abs(apart).max() > 1e-2 > np.abs(nudge).max()  # 1e-2: catalogue's
    assert np.abs(nudge).max() < COPY_ATOL
    copies = (np.eye(3), third, np.eye(3))
    nudges = (np.zeros(3), np.zeros(3), nudge)

    def final(site: int, copy: int) -> np.ndarray:
        turn = copies[copy]
        sphere = spheres[site]
        helper = np.linalg.norm(
            positions - positions[movers[site]] - side @ turn, axis=1
        ).argmin()
        field = np.zeros_like(sphere.positions)
        field[sphere.local([movers[site], helper])] = [
            hop @ turn,
            second @ turn + nudges[copy],
        ]
        return field

    def lookup(site: int, copy: int = 0, index: int | None = None):
        """Look up `copy`'s final displacements, under `index` (default: `copy`)."""
        sphere = spheres[site]
        index = copy if index is None else index
        return cache.lookup(
            reference, sphere, sphere.indices, final(site, copy), copy=index
        )

    off_hop = 0.18 * np.array([1.0, -1.0, 0.0]) / np.sqrt(2)  # copy 2's saddle

    def store(copy: int, barrier: float) -> None:
        saddle = np.zeros_like(positions)
        saddle[movers[0]] = 0.5 * hop + (off_hop if copy == 2 else 0.0)
        cache.store(
            reference,
            spheres[0],
            spheres[0].indices,
            final(0, copy),
            saddle,
            barrier=barrier,
            source="search",
            copy=copy,
        )

    store(0, 0.65)
    own = lookup(0)
    assert (own.source, own.barrier, own.atoms.tolist()) == (
        "search",
        0.65,
        [movers[0]],
    )
    store(0, 0.65)  # the same search again: a duplicate of the held entry
    assert lookup(0, copy=1) is None
    assert lookup(0, copy=1, index=0) is None  # a turn would fit; held: none
    assert lookup(1) is None
    store(1, 0.651)
    assert lookup(0, copy=2) is None
    store(2, 0.652)
    mirrored = lookup(0, copy=2)
    assert mirrored.barrier == 0.652
    np.testing.assert_allclose(mirrored.displacements, [0.5 * hop + off_hop])

    cache.release()

    assert lookup(1).atoms.tolist() == [movers[1]]
    assert lookup(0, copy=1).atoms.tolist() == [movers[0]]
    assert lookup(0).barrier == 0.65
    assert lookup(0, copy=1, index=0) is not None
    info = cache.take_step_info()
    assert (info["hits"], info["misses"], info["stored"]) == (6, 4, 0)
    assert (info["hits_search"], info["search_stored"], info["entries"]) == (6, 3, 3)
    assert info["search_not_stored_duplicate"] == 1
    assert "search_not_stored_not_finite" not in info  # zero: not written


@pytest.mark.parametrize("orientation", ["same", "any"])
def test_a_held_search_entry_matches_only_a_caller_with_its_copy_argument(
    orientation: str,
) -> None:
    """A held search entry serves only a lookup or offer with the `copy` it was stored with, None only None; released, it serves any.

    One site, one final-displacement field, both orientations. Rows, while
    held:

    - reference 7, stored with no `copy`: a lookup with copy 0 misses and an
      offer with copy 0 is stored, not refused as a duplicate; a lookup with
      no `copy` takes the first entry, a lookup with copy 0 the second;
    - reference 8, stored with copy 0: a lookup with no `copy` misses and an
      offer with no `copy` is stored.

    After `release`, every lookup hits the first entry of its row.

    Gap: the refinement always gives a search's copy index, so no run
    stores or looks up a held entry with no `copy`.
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    types = np.array(["Fe"] * len(positions))
    cache = EventCache(
        EventCacheConfig(
            enabled=True, radius=6.0, search=True, orientation=orientation
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    sphere = cache.sphere(positions, types, movers[0])
    field = np.zeros_like(sphere.positions)
    field[sphere.local([movers[0]])[0]] = hop
    saddle = np.zeros_like(positions)
    saddle[movers[0]] = 0.5 * hop

    def store(reference: int, copy: int | None, barrier: float) -> None:
        cache.store(
            reference, sphere, sphere.indices, field, saddle, barrier, "search", copy
        )

    def barrier(reference: int, copy: int | None) -> float | None:
        hit = cache.lookup(reference, sphere, sphere.indices, field, copy=copy)
        return None if hit is None else hit.barrier

    store(7, None, 0.65)
    assert barrier(7, 0) is None
    store(7, 0, 0.651)
    assert (barrier(7, None), barrier(7, 0)) == (0.65, 0.651)
    store(8, 0, 0.66)
    assert barrier(8, None) is None
    store(8, None, 0.661)
    assert (barrier(8, 0), barrier(8, None)) == (0.66, 0.661)

    cache.release()

    assert [barrier(r, c) for r in (7, 8) for c in (None, 0)] == [0.65] * 2 + [0.66] * 2
    info = cache.take_step_info()
    assert (info["search_stored"], info["search_not_stored_duplicate"]) == (4, 0)
    assert (info["hits"], info["misses"], info["entries"]) == (8, 2, 4)


def _reverse_cache(
    orientation: str = "same", search: bool = False, from_hits: bool = True
) -> tuple[EventCache, list[Sphere], list[np.ndarray], np.ndarray]:
    """Return a cache with `reverse` on the two-vacancy cell, and its two sites.

    Each site is a move atom's sphere with its final displacements (the hop);
    the saddle moves the first move atom half the hop. The second site is a
    lattice translation of the first.
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    types = np.array(["Fe"] * len(positions))
    cache = EventCache(
        EventCacheConfig(
            enabled=True,
            radius=6.0,
            orientation=orientation,
            search=search,
            reverse=True,
            reverse_from_hits=from_hits,
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    spheres = [cache.sphere(positions, types, atom) for atom in movers]
    fields = []
    for sphere, atom in zip(spheres, movers, strict=True):
        field = np.zeros_like(sphere.positions)
        field[sphere.local([atom])[0]] = hop
        fields.append(field)
    saddle = np.zeros_like(positions)
    saddle[movers[0]] = 0.5 * hop
    return cache, spheres, fields, saddle


@pytest.mark.parametrize("orientation", ["same", "any"])
@pytest.mark.parametrize("source", ["reverse", "reverse_hit"])
def test_a_reverse_entry_does_not_refuse_a_later_search_as_a_duplicate(
    source: str, orientation: str
) -> None:
    """A search offered at a site where a reverse entry pairs is stored, not counted a duplicate.

    A second reverse and a refinement are duplicates of the reverse entry.
    A search is stored alongside it. Once released, that search counts as
    a duplicate of later searches of the same event.

    Gap: no examples-ratchet variant runs `search` and `reverse` together.
    """
    cache, spheres, fields, saddle = _reverse_cache(orientation, search=True)
    site, field = spheres[0], fields[0]

    def store(barrier: float, source: str, copy: int | None = None) -> None:
        cache.store(7, site, site.indices, field, saddle, barrier, source, copy)

    store(0.70, source)
    assert cache.entries[7][0].site is None
    store(0.71, source)
    store(0.72, "refined")
    assert [e.source for e in cache.entries[7]] == [source]
    store(0.65, "search", 0)
    assert [e.source for e in cache.entries[7]] == [source, "search"]
    cache.release()
    store(0.66, "search", 0)
    info = cache.take_step_info()
    assert (info["search_stored"], info["search_not_stored_duplicate"]) == (1, 1)
    assert (info[f"{source}_stored"], info[f"{source}_not_stored_duplicate"]) == (1, 1)
    assert (info["stored"], info["not_stored_duplicate"], info["entries"]) == (0, 1, 2)


@pytest.mark.parametrize("orientation", ["same", "any"])
@pytest.mark.parametrize("source", ["reverse", "reverse_hit"])
def test_a_held_search_serves_its_site_and_copy_before_a_reverse_entry(
    source: str, orientation: str
) -> None:
    """While a search entry is held, a lookup at its site and copy takes it over a reverse entry stored before it.

    The reverse serves until a search is stored. The held search serves its
    own site and copy. Once released, it also serves a matching copy at a
    translated site. With search switched off, the reverse continues to serve.

    Gap: no examples-ratchet variant runs `search` and `reverse` together.
    """
    cache, spheres, fields, saddle = _reverse_cache(orientation, search=True)

    def barrier(site: int, copy: int | None = 0) -> tuple[float, str] | None:
        hit = cache.lookup(
            7, spheres[site], spheres[site].indices, fields[site], copy=copy
        )
        return None if hit is None else (hit.barrier, hit.source)

    first = spheres[0]
    cache.store(7, first, first.indices, fields[0], saddle, 0.70, source)
    assert barrier(0) == (0.70, source)
    cache.store(7, first, first.indices, fields[0], saddle, 0.65, "search", 0)
    assert barrier(0) == (0.65, "search")
    assert barrier(0, copy=1) == barrier(0, copy=None) == (0.70, source)
    assert barrier(1) == (0.70, source)
    cache.release()
    assert barrier(0) == barrier(1, copy=1) == (0.65, "search")
    info = cache.take_step_info()
    assert (info["hits"], info["misses"]) == (7, 0)
    assert (info["hits_search"], info[f"hits_{source}"]) == (3, 4)

    off, spheres, fields, saddle = _reverse_cache(orientation, search=False)
    first = spheres[0]
    off.store(7, first, first.indices, fields[0], saddle, 0.70, source)
    off.store(7, first, first.indices, fields[0], saddle, 0.65, "search", 0)
    hit = off.lookup(7, first, first.indices, fields[0], copy=0)
    assert (hit.barrier, hit.source) == (0.70, source)


@pytest.mark.parametrize("orientation", ["same", "any"])
@pytest.mark.parametrize("source", ["reverse", "reverse_hit"])
def test_a_released_search_serves_before_a_reverse_and_refuses_duplicate_searches(
    source: str, orientation: str
) -> None:
    """A released search keeps serving its barrier when later searches are duplicates.

    A reverse is stored in step one. A search of the same event is stored
    in step two, then released. In step three both sites use that search
    and a new search at either site costs no extra entry.

    Gap: no examples-ratchet variant runs `search` and `reverse` together.
    """
    cache, spheres, fields, saddle = _reverse_cache(orientation, search=True)
    saddles = [saddle, np.zeros_like(saddle)]  # the second site's: translated
    mover = spheres[1].indices[np.flatnonzero(np.any(fields[1] != 0, axis=1))]
    saddles[1][mover] = saddle[np.any(saddle != 0, axis=1)]

    def store(site: int, barrier: float, source: str, copy: int | None) -> None:
        sphere = spheres[site]
        cache.store(
            7,
            sphere,
            sphere.indices,
            fields[site],
            saddles[site],
            barrier,
            source,
            copy,
        )

    def barrier(site: int) -> tuple[float, str] | None:
        sphere = spheres[site]
        hit = cache.lookup(7, sphere, sphere.indices, fields[site], copy=0)
        return None if hit is None else (hit.barrier, hit.source)

    store(0, 0.70, source, None)
    cache.release()
    store(0, 0.65, "search", 0)
    cache.release()
    store(0, 0.64, "search", 0)
    store(1, 0.63, "search", 0)
    assert [e.source for e in cache.entries[7]] == [source, "search"]
    assert barrier(0) == barrier(1) == (0.65, "search")
    cache.release()
    info = cache.take_step_info()
    assert (info["search_stored"], info["search_not_stored_duplicate"]) == (1, 2)
    assert (info[f"{source}_stored"], info["entries"]) == (1, 2)
    assert (info["hits"], info[f"hits_{source}"], info["hits_search"]) == (2, 0, 2)
    assert info["misses"] == 0


DEFAULT_STEP_KEYS = {
    "hits",
    "misses",
    "stored",
    "stored_outer_dropped",
    "not_stored_outside",
    "not_stored_duplicate",
    "not_stored_full",
    "failed_cached",
    "purged",
    "audited",
    "audit_failed",
    "entries",
    "largest_outside_displacement",
}


@pytest.mark.parametrize("search", [False, True], ids=["search_off", "search_on"])
@pytest.mark.parametrize("from_hits", [False, True], ids=["hits_off", "hits_on"])
def test_without_reverse_the_step_counts_have_no_reverse_key(
    from_hits: bool, search: bool
) -> None:
    """With `reverse` off (the default), the step's counts hold no reverse key, whatever `reverse_from_hits` says.

    A refined event and a search are stored and looked up, one refused for a
    NaN barrier each, and one audited hit recorded. The keys are the ones a
    run had before `reverse` existed: with `search` off, exactly
    `DEFAULT_STEP_KEYS` plus `not_stored_not_finite` and the audit lists;
    with it on, the search counts too. `reverse_from_hits` alone is dropped
    (it needs `reverse`).
    """
    positions, cell, movers, hop = _bcc_with_two_vacancies()
    types = np.array(["Fe"] * len(positions))
    cache = EventCache(
        EventCacheConfig(
            enabled=True, radius=6.0, search=search, reverse_from_hits=from_hits
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=np.array([True, True, True]),
    )
    assert (cache.reverse, cache.reverse_from_hits) == (False, False)
    site = cache.sphere(positions, types, movers[0])
    field = np.zeros_like(site.positions)
    field[site.local([movers[0]])[0]] = hop
    saddle = np.zeros_like(positions)
    saddle[movers[0]] = 0.5 * hop
    cache.store(7, site, site.indices, field, saddle, 0.65)
    cache.store(8, site, site.indices, field, saddle, 0.65, "search", 0)
    cache.store(9, site, site.indices, field, saddle, np.nan)
    cache.store(9, site, site.indices, field, saddle, np.nan, "search", 0)
    assert cache.lookup(7, site, site.indices, field).source == "refined"
    assert cache.lookup(8, site, site.indices, field, copy=0).source == "search"
    cache.record_audit(movers[0], 7, 0.65, 0.651)
    info = cache.take_step_info()
    assert not any("reverse" in key for key in info)
    extra = {"not_stored_not_finite", "worst_audit_error", "audit_errors"}
    if search:
        extra |= set(SEARCH_KEYS)
    assert set(info) == DEFAULT_STEP_KEYS | extra


def test_reverse_alone_does_not_store_the_reverse_of_a_hit() -> None:
    """`reverse_from_hits` is off unless it is set: `reverse = True` alone stores no reverse of an executed cache hit.

    Neither config passes `reverse_from_hits`, so a change of its default
    fails here. The cache built with `reverse` alone has `reverse` on and
    `reverse_from_hits` off, and its step counts hold the `reverse` keys
    but no `reverse_hit` one.
    """
    assert EventCacheConfig().reverse_from_hits is False
    config = EventCacheConfig(enabled=True, radius=6.0, reverse=True)
    assert config.reverse_from_hits is False
    _, cell, _, _ = _bcc_with_two_vacancies()
    cache = EventCache(
        config, saddle_disp_thr=0.001, cell=cell, pbc=np.array([True, True, True])
    )
    assert (cache.reverse, cache.reverse_from_hits) == (True, False)
    info = cache.take_step_info()
    assert set(REVERSE_KEYS) <= set(info)
    assert not any(key in info for key in REVERSE_HIT_KEYS)


@pytest.mark.parametrize("from_hits", [False, True], ids=["hits_off", "hits_on"])
def test_reverse_entries_are_counted_under_their_own_names(from_hits: bool) -> None:
    """A reverse entry's store, refusals and hits are counted under `reverse_*` (`reverse_hit_*`), apart from the refined ones.

    Rows, for each source (`reverse_hit` only with `reverse_from_hits`):

    - stored; offered again: a duplicate; with an atom outside the sphere
      displaced 0.5 A: outside; 0.01 A (below `position_tol`): stored (in
      `<source>_stored` too) with it dropped; with a NaN barrier: `<source>_not_stored_not_finite`,
      written only when not zero; the store full: full;
    - looked up: a hit, counted in `hits` and `hits_<source>`;
    - an audited hit of the source: in the audit lists and the source's own;
    - every reason of `reverse_not_stored`, counted once.

    The refined counts and `largest_outside_displacement` stay at zero, and
    the refined `not_stored_not_finite` is not written. With
    `reverse_from_hits` off the `reverse_hit` keys are not written; on, they
    all are, zeros included. A step with no refusal for a NaN leaves the
    not-finite keys out.
    """
    positions, _, movers, _ = _bcc_with_two_vacancies()
    cache, spheres, fields, saddle = _reverse_cache(from_hits=from_hits)
    assert (cache.reverse, cache.reverse_from_hits) == (True, from_hits)
    site, field = spheres[0], fields[0]
    far = int(np.argmin(np.linalg.norm(positions - positions[movers[1]], axis=1)))
    assert site.local([far])[0] < 0  # outside the sphere
    sources = ("reverse", "reverse_hit") if from_hits else ("reverse",)
    for reference, source in enumerate(sources, start=7):

        def store(
            barrier: float,
            outer: float = 0.0,
            where: int = reference,
            source: str = source,
        ) -> None:
            moved = saddle.copy()
            moved[far] = [outer, 0.0, 0.0]
            cache.store(where, site, site.indices, field, moved, barrier, source)

        store(0.70)
        store(0.70)
        store(0.70, outer=0.5, where=10 * reference)
        store(0.70, outer=0.01, where=10 * reference + 1)
        store(np.nan, where=10 * reference + 2)
        cache.max_entries = len(cache)
        store(0.70, where=10 * reference + 3)
        cache.max_entries = 10000
        hit = cache.lookup(reference, site, site.indices, field)
        assert (hit.barrier, hit.source) == (0.70, source)
        cache.record_audit(movers[0], reference, 0.70, 0.703, source=source)
        entry = cache.entries[reference][0]
        assert (entry.source, entry.site, entry.copy) == (source, None, None)
    reasons = (
        "no_row",
        "no_match",
        "ambiguous",
        "energy",
        "hit",
        "recycled",
        "unrefined",
        "basin",
    )
    for reason in reasons:
        cache.reverse_not_stored(reason)
    info = cache.take_step_info()
    for source in sources:
        assert info[f"{source}_stored"] == 2  # one of them with an atom dropped
        assert info[f"{source}_stored_outer_dropped"] == 1
        assert info[f"{source}_not_stored_duplicate"] == 1
        assert info[f"{source}_not_stored_outside"] == 1
        assert info[f"{source}_not_stored_full"] == 1
        assert info[f"{source}_not_stored_not_finite"] == 1
        assert info[f"hits_{source}"] == 1
        assert info[f"worst_{source}_audit_error"] == pytest.approx(0.003)
        assert info[f"{source}_audit_errors"] == [pytest.approx(0.003)]
    for reason in reasons:
        assert info[f"reverse_not_stored_{reason}"] == 1
    assert (info["hits"], info["audited"], len(info["audit_errors"])) == (
        len(sources),
        len(sources),
        len(sources),
    )
    assert (info["stored"], info["not_stored_duplicate"]) == (0, 0)
    assert info["largest_outside_displacement"] == 0.0
    assert "not_stored_not_finite" not in info
    assert set(REVERSE_KEYS) <= set(info)
    assert (set(REVERSE_HIT_KEYS) <= set(info)) == from_hits
    assert any(key in info for key in REVERSE_HIT_KEYS) == from_hits
    assert info["entries"] == 2 * len(sources)

    info = cache.take_step_info()
    assert not any(key in info for key in WHEN_NONZERO)
    assert set(REVERSE_KEYS) <= set(info)
    assert all(info[key] == 0 for key in REVERSE_KEYS)


@pytest.mark.parametrize("lookup_centre", ["stored", "mapped"])
@pytest.mark.parametrize("centre", ["move_atom", "midpoint"])
def test_an_atom_exactly_rcut_from_the_move_atom_is_in_the_stored_sphere(
    centre: str, lookup_centre: str
) -> None:
    """An atom exactly `rcut` from the move atom is held, stored with the event, and a site with another species there misses.

    The neighbour list keeps an atom at exactly `rcut`. The move atom's final
    displacement of 1 A puts the midpoint centre 0.5 A from it, so the radius
    is raised to `rcut` + 0.5 A = 2.5 A, exactly the centre's distance from
    the second atom, 2 A the other way. A strict less-than at the raised
    radius (and, with `centre = move_atom`, at `rcut` itself) left that atom
    out, and the site with Cu in its place was a hit.

    Gap: no examples-ratchet cell has an atom exactly `rcut` from a move atom,
    and a ratchet cannot place one.
    """
    cache = EventCache(
        EventCacheConfig(
            enabled=True,
            radius=2.0,
            position_tol=0.02,
            centre=centre,
            lookup_centre=lookup_centre,
        ),
        saddle_disp_thr=0.001,
        cell=np.eye(3) * 40.0,
        pbc=np.array([False, False, False]),
        rcut=2.0,
    )
    positions = np.array([[20.0, 20, 20], [18, 20, 20]])
    field = np.array([[1.0, 0, 0], [0, 0, 0]])
    neighbors = np.arange(2)
    site = cache.sphere(positions, np.array(["Ni", "Ni"]), 0)
    assert site.indices.tolist() == [0, 1]
    cache.store(7, site, neighbors, field, 0.5 * field, barrier=0.65)
    (entry,) = cache.entries[7]
    assert entry.species.tolist() == ["Ni", "Ni"]
    assert cache.lookup(7, site, neighbors, field) is not None
    other = cache.sphere(positions, np.array(["Ni", "Cu"]), 0)
    assert cache.lookup(7, other, neighbors, field) is None


@pytest.mark.parametrize(
    ("rcut", "hop"),
    [(1.0, 3.0), (None, 2 * 1.9999999998)],
    ids=["rcut 1, hop 3 A", "no rcut, offset 1.9999999998 A"],
)
def test_a_midpoint_event_whose_floored_sphere_reaches_past_the_held_atoms_is_refused(
    rcut: float | None, hop: float
) -> None:
    """A midpoint event whose radius, raised by RCUT_SLACK, puts its sphere past the atoms held around the move atom is not stored (``not_stored_outside``).

    `radius` = 2 A, so the atoms held reach 2 x 2 = 4 A. With `rcut` = 1 A
    and a 3 A hop the centre is 1.5 A out and the radius rcut + offset +
    RCUT_SLACK = 2.500000001 A: the sphere reaches 4.000000001 A. With no
    rcut and the centre 1.9999999998 A out the radius is 2.0000000008 A and
    the sphere reaches 4.0000000006 A. Before RCUT_SLACK both reached 4 A
    or less and were stored; the refusal is intended (the slack keeps an
    atom at exactly rcut in the sphere).

    Gap: no examples-ratchet cell puts a midpoint sphere at the reach.
    """
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=2.0, centre="midpoint"),
        saddle_disp_thr=0.001,
        cell=np.eye(3) * 20.0,
        pbc=np.array([True, True, True]),
        rcut=rcut,
    )
    positions = np.array([[10.0, 10, 10], [10.0, 11.5, 10]])
    field = np.array([[hop, 0, 0], [0, 0, 0]])
    site = cache.sphere(positions, np.array(["Ni", "Ni"]), 0)
    cache.store(7, site, np.arange(2), field, 0.5 * field, barrier=0.5)
    info = cache.take_step_info()
    assert (len(cache), info["stored"], info["not_stored_outside"]) == (0, 0, 1)
