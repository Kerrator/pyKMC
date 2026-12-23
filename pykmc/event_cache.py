"""Cache of refined events, keyed by the atoms around them (`[EventCache]`).

Positions are relative to the move atom, and a turn acts on row vectors:
site = entry @ turn. The matching rules are on the Event Cache docs page.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import cached_property
from itertools import count
from typing import Any, Iterable, NamedTuple, Optional

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from .config import EventCacheConfig
from .utils.geometry import minimum_image

# Two copies of one reference event are the same copy when no component of
# their final displacements differs by more than this, in A: the tolerance
# `pykmc.symmetries.unique_symmetries` tells copies apart with.
COPY_ATOL = 1e-2
# `lookup_centre = mapped`: a site's own centre further than this, in A, from an
# entry's centre does not pair with it. Copies of one event at matching sites
# have centres a few thousandths of an angstrom apart; other symmetric copies
# of the event, about an angstrom.
EDGE_CENTRE_LIMIT = 0.1
# `orientation = any` takes a turned entry's pairing from the nearest site
# atoms, which needs the site atoms well over twice `position_tol` apart.
# It is meant for `position_tol` up to about 0.25 A; above that two stored
# atoms can claim one site atom or a neighbour, and hits can be missed.
#
# A seed atom lies at least SEED_TOLS `position_tol` from the centre, and its
# partner at least SEED_TOLS `position_tol` off the line through the centre
# and the first atom: noise within `position_tol` then turns the frame they fix
# by a bounded angle (`Seed.angle`). The seeds come from the atoms out to the
# SEED_POOL-th nearest the centre (and the rest of that shell); partners with
# a sine above SEED_GOOD_SINE (30 degrees) come first. An entry keeps up to
# SEEDS seeds, each from a different first atom.
SEED_TOLS = 5.0
SEED_POOL = 40
SEED_GOOD_SINE = 0.5
SEEDS = 3
# A starting turn is checked first on the INNER atoms nearest the centre (and
# the rest of that shell), and the atoms the final positions move.
INNER = 18
# The minimax fit is tried on a pairing (the inner atoms', or the whole
# sphere's) that no other candidate fits, unless CERTIFY_STEPS re-weighted
# fits show that no turn does: up to MINIMAX_STEPS linear programs, the first
# within MINIMAX_TURN rad of the least-squares turn.
CERTIFY_STEPS = 8
MINIMAX_STEPS = 8
MINIMAX_TURN = 0.05
# The lower bounds on the errors of a group's hits (`Floors`): FLOOR_STEPS
# re-weighted fits of the inner positions, and fits of the inner positions
# with the final displacements weighted FLOOR_WEIGHTS times
# (`position_tol` / `COPY_ATOL`)^2. FLOOR_SLACK (A) covers rounding.
FLOOR_STEPS = 3
FLOOR_WEIGHTS = (1.0, 1e2, 1e4)
FLOOR_SLACK = 1e-12
# The spheres reach RCUT_SLACK (A) past `rcut`: the neighbour list keeps an
# atom at exactly `rcut`, and its distance here may round a little above it.
RCUT_SLACK = 1e-9
# The grids the pick rounds to: errors and the saddle in A, the turn bare.
ERROR_GRID = 1e-4
KEY_GRID = 1e-4
TURN_GRID = 1e-6


def _grid(values: np.ndarray, step: float) -> np.ndarray:
    """Round `values` to the nearest multiple of `step`, as integer multiples."""
    return np.rint(np.asarray(values, dtype=float) / step).astype(np.int64)


def _finite(*arrays: np.ndarray) -> bool:
    """Return whether every value of every array is finite (no NaN or inf)."""
    return all(np.all(np.isfinite(np.asarray(a, dtype=float))) for a in arrays)


def _cross(vectors: np.ndarray) -> np.ndarray:
    """Return the matrices (..., 3, 3) with ``_cross(v) @ w`` = v x w."""
    x, y, z = np.moveaxis(vectors, -1, 0)
    zero = np.zeros_like(x)
    return np.stack(
        [
            np.stack([zero, -z, y], -1),
            np.stack([z, zero, -x], -1),
            np.stack([-y, x, zero], -1),
        ],
        -2,
    )


def _rotation(axis: np.ndarray) -> np.ndarray:
    """Return the turn (row vectors) rotating by |axis| rad about `axis`."""
    angle = float(np.linalg.norm(axis))
    if angle == 0.0:
        return np.eye(3)
    k = _cross(axis / angle)
    column = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)
    return column.T


def _prefixes(
    turns: np.ndarray, position_errors: np.ndarray, field_errors: np.ndarray
) -> np.ndarray:
    """Return the first part of the pick's key per turn, (t, 4): both errors, 1 for a mirror, turn size."""
    return np.column_stack(
        [
            _grid(position_errors, ERROR_GRID),
            _grid(field_errors, ERROR_GRID),
            np.linalg.det(turns) < 0,
            _grid(np.linalg.norm(turns - np.eye(3), axis=(1, 2)), TURN_GRID),
        ]
    ).astype(np.int64)


def _radial_key(positions: np.ndarray, species: np.ndarray) -> tuple:
    """Return the species and the distances from the centre, sorted by both."""
    radii = np.linalg.norm(positions, axis=1)
    order = np.lexsort((radii, species))
    return species[order], radii[order]


def _frames(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the right-handed frames (rows) of point pairs, (k, 3, 3): first axis at `first`, second in their plane."""
    e1 = first / np.linalg.norm(first, axis=-1, keepdims=True)
    normal = second - np.sum(second * e1, axis=-1, keepdims=True) * e1
    e2 = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=-2)


def _offsets(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the distance of each `second` from the line through the centre and its `first`."""
    return np.linalg.norm(np.cross(first, second), axis=-1) / np.linalg.norm(
        first, axis=-1
    )


def _handed_fit(overlap: np.ndarray, hands: np.ndarray) -> np.ndarray:
    """Return the turns (y = x @ turn) of `hands` (+1 or -1) that best fit `overlap`, the sum of x^T y, (k, 3, 3)."""
    u, _, vt = np.linalg.svd(overlap)
    flip = hands * np.sign(np.linalg.det(u @ vt))
    return u @ (
        vt * np.stack([np.ones_like(flip), np.ones_like(flip), flip], -1)[..., None]
    )


def _ordered_first(keys: tuple, points: np.ndarray) -> np.ndarray:
    """Return the indices sorted by `keys`, then by the coordinates (to 1e-6 A)."""
    rounded = np.round(points, 6)
    return np.lexsort((*rounded.T[::-1], *keys[::-1]))


@dataclass
class Seed:
    """Two stored atoms whose site partners fix a starting turn.

    `first` and `second` are rows of the entry and `frame` (3, 3) the frame they fix
    (:func:`_frames`); `distance` is their distance apart, A. `angle` (rad) bounds how
    far a starting turn from site atoms within `position_tol` of the turned seed atoms
    may be from that turn. `offset` (A) is the least distance of a site partner of
    `second` from the line through the centre and the partner of `first`, under a hit.
    """

    first: int
    second: int
    frame: np.ndarray
    distance: float
    angle: float
    offset: float


def _seeds(positions: np.ndarray, species: np.ndarray, tol: float) -> list[Seed]:
    """Pick an entry's seeds (`orientation = any`), [] if none qualifies.

    Ties go to the nearer atom, then the species, then the coordinates, never the atom
    order.
    """
    radii = np.linalg.norm(positions, axis=1)
    if len(radii) < 2:
        return []
    reach = np.sort(radii)[min(SEED_POOL, len(radii)) - 1] + tol
    pool = np.flatnonzero((radii <= reach) & (radii >= SEED_TOLS * tol))
    if len(pool) < 2:
        return []
    points, near, kinds = positions[pool], radii[pool], species[pool]
    # Atoms of the same species at the same distance, over the whole sphere
    mates = np.zeros(len(pool), dtype=int)
    for kind in np.unique(kinds):
        others = np.sort(radii[species == kind])
        mine = kinds == kind
        mates[mine] = np.searchsorted(others, near[mine] + tol, "right")
        mates[mine] -= np.searchsorted(others, near[mine] - tol, "left")
    shell = (kinds[:, None] == kinds[None, :]) & (
        np.abs(near[:, None] - near[None, :]) <= tol
    )

    def order(*first: np.ndarray, atoms: np.ndarray) -> np.ndarray:
        """Sort `atoms` by the `first` keys, then distance, species, coordinates."""
        keys = (*first, np.round(near[atoms], 3), kinds[atoms].astype(str))
        return atoms[_ordered_first(keys, points[atoms])]

    seeds = []
    for first in order(mates, atoms=np.arange(len(pool))):
        offsets = _offsets(points[first][None, :], points)
        partners = np.flatnonzero(offsets >= SEED_TOLS * tol)
        if len(partners) == 0:
            continue
        sines = offsets / near
        # Candidate pairs per partner: atoms of its shell at its distance
        # from the first atom.
        apart = np.linalg.norm(points - points[first], axis=1)
        pairs = (
            shell[partners]
            & (np.abs(apart[None, :] - apart[partners][:, None]) <= 2 * tol)
        ).sum(axis=1)
        second = int(order(sines[partners] < SEED_GOOD_SINE, pairs, atoms=partners)[0])
        sine = float(sines[second])
        seeds.append(
            Seed(
                first=int(pool[first]),
                second=int(pool[second]),
                frame=_frames(points[first], points[second]),
                distance=float(apart[second]),
                angle=2.0
                * tol
                * (1.0 / near[first] + (1.0 / near[first] + 1.0 / near[second]) / sine),
                # Each site atom within `tol` of its turned seed atom: the
                # line turns by up to tol / r1, which moves the second
                # atom's offset by up to tol r2 / r1, and the second by tol.
                offset=max(
                    float(offsets[second]) - tol * (1.0 + near[second] / near[first]),
                    0.0,
                ),
            )
        )
        if len(seeds) == SEEDS:
            break
    return seeds


@dataclass
class Turns:
    """What an entry's turns need, set when it is stored (`orientation = any`).

    `seeds` is empty when the entry gets no turns. `lead` is the atom with the largest
    final displacement (ties by position) and `reach` the largest distance from the
    centre, A. `inner` holds the atoms a starting turn is checked on first: the INNER
    nearest the centre with the rest of their shell, and every atom the final positions
    move. `stiffness` (A) is the square root of the least eigenvalue of the sum of x^T x
    over the inner positions x.
    """

    key: tuple
    seeds: list
    lead: int
    reach: float
    inner: np.ndarray
    stiffness: float = 0.0


@dataclass
class Solution:
    """A turn that maps an entry onto a site (site = entry @ turn).

    `turned` is False for the entry as it stands. `prefix` (:func:`_prefixes`) and
    :attr:`key` order the solutions.
    """

    turn: np.ndarray
    pairing: np.ndarray
    entry: Entry
    prefix: tuple
    turned: bool = True

    @cached_property
    def key(self) -> tuple:
        """The prefix, the turned saddle (moved atoms' positions and displacements, sorted) and the turn, on grids."""
        entry, turn = self.entry, self.turn
        moved = entry.positions[entry.saddle_atoms] @ turn
        pushed = entry.saddle_displacements @ turn
        rows = np.concatenate([_grid(moved, KEY_GRID), _grid(pushed, KEY_GRID)], 1)
        rows = rows[np.lexsort(rows.T[::-1])] if len(rows) else rows
        return (
            *self.prefix,
            tuple(map(tuple, rows.tolist())),
            tuple(_grid(turn.ravel(), TURN_GRID).tolist()),
        )

    def __lt__(self, other: Solution) -> bool:
        """Order by key, computing the saddle part only when the prefixes tie."""
        if self.prefix != other.prefix:
            return self.prefix < other.prefix
        return self.key < other.key


def _distinct(starts: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the starting turns that differ on TURN_GRID, with the widest bound of each.

    Of the turns that round alike, the smallest by its elements is kept.
    """
    flat = starts.reshape(len(starts), 9)
    bins = _grid(flat, TURN_GRID)
    order = np.lexsort((*flat.T[::-1], *bins.T[::-1]))
    flat, bins, bounds = flat[order], bins[order], bounds[order]
    new = np.ones(len(flat), dtype=bool)
    new[1:] = np.any(bins[1:] != bins[:-1], axis=1)
    groups = np.cumsum(new) - 1
    widest = np.zeros(groups[-1] + 1)
    np.maximum.at(widest, groups, bounds)
    return flat[new].reshape(-1, 3, 3), widest


class Floors:
    """Lower bounds on the prefixes of the hits of groups of starting turns.

    A group's hits are the turns of its hand that keep its pairing of the inner atoms
    (`Turns.inner`). The inner atoms' positions and final displacements are (m, 3), the
    site's under each group's pairing (g, m, 3). The bounds are derived on the Event
    Cache docs page.
    """

    def __init__(self, found: Candidates, tol: float) -> None:
        inner = found.entry.turns.inner
        points = found.entry.positions[inner]
        pushes = found.entry.final_displacements[inner]
        targets = found.sphere.positions[found.pairs]
        pulls = found.field[found.pairs]
        hands, fits = found.hands, found.fits
        self.points, self.pushes = points, pushes
        self.targets, self.pulls, self.hands, self.fits = targets, pulls, hands, fits
        self.stiffness = found.entry.turns.stiffness
        self.atoms = len(points)
        self.weights = np.array(FLOOR_WEIGHTS) * (tol / COPY_ATOL) ** 2
        apart = np.linalg.norm(points @ fits[0] - targets, axis=2)
        self.residual = np.sqrt(np.square(apart).sum(axis=1))
        self.position = self.residual / np.sqrt(self.atoms)
        self.turn = np.linalg.norm(fits[0] - np.eye(3), axis=(1, 2))
        self.mirror = hands < 0
        moving = np.any(pushes != 0.0, axis=1)[None, :] | np.any(pulls != 0.0, axis=2)
        self.moving = moving.sum(axis=1)

    def _refine(self, groups: np.ndarray) -> None:
        """Raise the bound on the position error of `groups` by re-weighted fits."""
        points, targets = self.points, self.targets[groups]
        apart = np.linalg.norm(points @ self.fits[0][groups] - targets, axis=2)
        weights = np.full(apart.shape, 1.0 / self.atoms)
        position = self.position[groups]
        for _ in range(FLOOR_STEPS - 1):
            weights = weights * apart
            total = weights.sum(axis=1, keepdims=True)
            weights = np.where(
                total > 0.0, weights / np.where(total > 0.0, total, 1.0), 0.0
            )
            overlap = np.einsum("gm,ma,gmb->gab", weights, points, targets)
            fit = _handed_fit(overlap, self.hands[groups])
            apart = np.linalg.norm(points @ fit - targets, axis=2)
            position = np.maximum(position, np.sqrt((weights * apart**2).sum(axis=1)))
        self.position[groups] = position

    def _fill(self, groups: np.ndarray) -> np.ndarray:
        """Return J of `groups`, one column per FLOOR_WEIGHTS, (k, w)."""
        combined = np.empty((len(groups), len(self.weights)))
        points, pushes = self.points, self.pushes
        targets, pulls = self.targets[groups], self.pulls[groups]
        overlap = np.einsum("ma,gmb->gab", points, targets)
        overlap_field = np.einsum("ma,gmb->gab", pushes, pulls)
        for i, weight in enumerate(self.weights):
            fit = (
                self.fits[1][groups]
                if i == 0
                else _handed_fit(overlap + weight * overlap_field, self.hands[groups])
            )
            value = np.square(points @ fit - targets).sum(axis=(1, 2))
            value += weight * np.square(pushes @ fit - pulls).sum(axis=(1, 2))
            combined[:, i] = value
        return combined

    def _rows(self, prefix: tuple, groups: np.ndarray, field: bool) -> np.ndarray:
        """Return the bounds on the prefixes of `groups`' hits, (k, 4) integers."""
        # A hit whose position error rounds to `prefix`'s or less is at most half a
        # grid step above it, which bounds F (with `field`) and |R - 1|
        reach = (prefix[0] + 0.5) * ERROR_GRID + FLOOR_SLACK
        position = _grid(
            np.maximum(self.position[groups] - FLOOR_SLACK, 0.0), ERROR_GRID
        )
        bound = np.zeros(len(groups))
        moving = self.moving[groups]
        # F matters only where the bound on P rounds to `prefix`'s
        needed = field & (position == prefix[0]) & (moving > 0)
        if np.any(needed):
            spare = self._fill(groups[needed]) - self.atoms * reach**2
            squared = spare / (3.0 * moving[needed][:, None] * self.weights)
            bound[needed] = np.sqrt(np.clip(squared.max(axis=1), 0.0, None))
        turn = np.zeros(len(groups))
        if self.stiffness > 0.0:
            spread = np.sqrt(self.atoms) * reach + self.residual[groups]
            turn = self.turn[groups] - spread / self.stiffness
        return np.column_stack(
            [
                position,
                _grid(np.maximum(bound - FLOOR_SLACK, 0.0), ERROR_GRID),
                self.mirror[groups],
                _grid(np.maximum(turn - FLOOR_SLACK, 0.0), TURN_GRID),
            ]
        ).astype(np.int64)

    def above(self, prefix: tuple, groups: np.ndarray) -> np.ndarray:
        """Return, per group, whether every hit it can give has a prefix above `prefix`."""

        def check(groups: np.ndarray, field: bool) -> np.ndarray:
            rows = self._rows(prefix, groups, field)
            return np.array([tuple(prefix) < tuple(row) for row in rows.tolist()])

        above = check(groups, False)
        if not np.all(above):
            self._refine(groups[~above])
            above[~above] = check(groups[~above], True)
        return above


@dataclass
class Candidates:
    """The candidate turns that pass a site's inner atoms, by group (:meth:`EventCache._inner`).

    Per candidate: `turns` (c, 3, 3), its group `owners`, and its `position_errors` and
    `field_errors` on the inner atoms, A. Per group: its inner pairing `pairs` (g, m),
    widest starting-turn bound `bounds` (A), `hands` (+1 or -1), and `fits`, the
    least-squares turns of the inner positions alone and with the final displacements,
    (g, 3, 3) each. `entry`, `sphere` and `field` are the pair being matched.
    """

    turns: np.ndarray
    owners: np.ndarray
    position_errors: np.ndarray
    field_errors: np.ndarray
    pairs: np.ndarray
    bounds: np.ndarray
    hands: np.ndarray
    fits: tuple
    entry: Entry
    sphere: Sphere
    field: np.ndarray


# Per-step counts of the search entries, written only with `[EventCache] search`
# (those in WHEN_NONZERO only when not zero). Every successful search the step
# hands over ends in exactly one of `search_stored` and `search_not_stored_*`.
SEARCH_KEYS = (
    "hits_search",
    "search_stored",
    "search_stored_outer_dropped",
    "search_not_stored_outside",
    "search_not_stored_duplicate",
    "search_not_stored_full",
    "search_not_stored_centre",
    "search_not_stored_null",
    "search_not_stored_minimum",
    "search_not_stored_energy",
    "search_not_stored_unmatched",
    "search_not_stored_not_finite",
)
# Counts written only when not zero (the search ones only with `search`), so a
# run with none keeps the step record it had before they existed. The reverse
# ones can be counted only with `reverse` (`reverse_from_hits`).
WHEN_NONZERO = (
    "not_stored_not_finite",
    # lookups refused because the reference row's barrier is NaN or inf
    "lookup_refused_barrier_not_finite",
    # lookups refused because the hit would move a `[frozen_atoms]` atom
    "lookup_refused_frozen",
    "search_not_stored_not_finite",
    "reverse_not_stored_not_finite",
    "reverse_hit_not_stored_not_finite",
    "failed_cached_refined",
    "failed_cached_search",
    "failed_cached_reverse",
    "failed_cached_reverse_hit",
)

# Per-step counts written only with `[EventCache] reverse`
REVERSE_KEYS = (
    "hits_reverse",
    "reverse_stored",
    "reverse_stored_outer_dropped",
    "reverse_not_stored_outside",
    "reverse_not_stored_duplicate",
    "reverse_not_stored_full",
    "reverse_not_stored_no_row",
    "reverse_not_stored_no_match",
    "reverse_not_stored_ambiguous",
    "reverse_not_stored_energy",
    "reverse_not_stored_hit",
    "reverse_not_stored_recycled",
    "reverse_not_stored_unrefined",
    "reverse_not_stored_basin",
)
# Per-step counts written only with `reverse_from_hits` as well: the reverses
# of executed cache hits. Those not stored for a reason of the event itself
# (no row, no match, ambiguous, energy) are in the `reverse_not_stored_*`
# counts above.
REVERSE_HIT_KEYS = (
    "hits_reverse_hit",
    "reverse_hit_stored",
    "reverse_hit_stored_outer_dropped",
    "reverse_hit_not_stored_outside",
    "reverse_hit_not_stored_duplicate",
    "reverse_hit_not_stored_full",
)
# These barriers are inferred from an executed event. A matching search
# can be stored alongside them and supplies the barrier whenever it pairs.
REVERSE_SOURCES = ("reverse", "reverse_hit")


@dataclass
class Sphere:
    """Atoms around a move atom, at the current minimum.

    `indices` are full-system indices, increasing. `positions` (n, 3) are relative to
    the move atom: the minimum image or, in a sphere cut around another centre, the
    image nearest that centre. A sphere that is not `finite` (a full-system position or
    minimum-image distance was NaN or inf) is empty: a lookup with it misses and a store
    is refused.
    """

    indices: np.ndarray
    positions: np.ndarray
    species: np.ndarray
    finite: bool = True
    # centre = midpoint: the spheres cut from these atoms, by centre
    cuts: dict = dataclass_field(default_factory=dict)

    @cached_property
    def tree(self) -> cKDTree:
        """A k-d tree of `positions`, built on first use."""
        return cKDTree(self.positions)

    @cached_property
    def radii(self) -> np.ndarray:
        """The distances from the move atom, computed on first use."""
        return np.linalg.norm(self.positions, axis=1)

    def local(self, atoms: np.ndarray) -> np.ndarray:
        """Return the sphere positions of full-system `atoms`, -1 for those outside."""
        atoms = np.asarray(atoms, dtype=int)
        if len(self.indices) == 0:
            return np.full(len(atoms), -1)
        where = np.searchsorted(self.indices, atoms)
        where = np.minimum(where, len(self.indices) - 1)
        return np.where(self.indices[where] == atoms, where, -1)


@dataclass
class Entry:
    """A stored event.

    `positions` and `species` are the sphere at the initial minimum it was refined from.
    `final_displacements` (n, 3) are the final positions the active row carries less the
    reference's initial positions mapped onto the site (zero beyond `rcut`); they tell
    the symmetric copies of one reference event apart. `saddle_atoms` are the sphere
    rows the saddle displaces by more than `saddle_disp_thr`, and `saddle_displacements`
    (k, 3) their minimum-image displacements from the initial minimum. `barrier` is the
    forward barrier, eV: refined, a search's, or for a reverse entry the executed
    barrier less the energy difference of the two minima.

    `source` is ``"refined"``, ``"search"``, ``"reverse"`` (the reverse of an executed
    event refined in its step) or ``"reverse_hit"`` (the reverse of an executed cache
    hit). While `site` is set, only a lookup of that very sphere with the same `copy`
    (None only None) takes the entry: a search's entry is held so until
    :meth:`EventCache.release`. `centre` (3,) is relative to the move atom, zero with
    `centre = move_atom`. `radius` (A) is `radius`, or `rcut` plus the length of
    `centre` plus `RCUT_SLACK` if larger; 0 means not set, and such an entry pairs only
    through :meth:`EventCache._pair`. `entry_id` is unique for the life of the cache.
    """

    num_reference_event: int
    positions: np.ndarray
    species: np.ndarray
    final_displacements: np.ndarray
    saddle_atoms: np.ndarray
    saddle_displacements: np.ndarray
    barrier: float
    turns: Optional[Turns] = None
    source: str = "refined"
    site: Optional[Sphere] = None
    copy: Optional[int] = None
    centre: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(3))
    radius: float = 0.0
    entry_id: Optional[int] = None


@dataclass
class Hit:
    """A cached event mapped onto a site.

    `barrier` is the cached forward barrier, eV. `atoms` are the full-system indices of
    the atoms the saddle displaces (with `lookup_centre = mapped`, less those with no
    partner at the site), and `displacements` (k, 3) their displacements from the
    current minimum to the saddle. `source` and `entry_id` name the entry that gave the
    hit; `turned` says whether a turn was applied to its saddle displacements.
    """

    barrier: float
    atoms: np.ndarray
    displacements: np.ndarray
    source: str = "refined"
    turned: bool = False
    entry_id: Optional[int] = None


class AuditError(NamedTuple):
    """The barrier error (eV) and winning match for one successful audit."""

    atom: int
    reference: int
    error: float
    source: str
    turned: bool


class EventCache:
    """Store refined events and look them up at other sites.

    `saddle_disp_thr` is `[Reconstruction] saddle_disp_thr`: an atom displaced by more
    than this, at the saddle or in the final positions, is moved by the event. `cell` is
    (3, 3), with periodicity `pbc` per axis. `rcut` is `[AtomicEnvironment] rcut`, None
    taken as 0: no entry's sphere is smaller than `rcut` plus its centre's distance from
    the move atom plus `RCUT_SLACK`.

    Raises
    ------
    ValueError
        If a sphere of `radius` is not below half the cell width along a periodic
        axis, so an atom could pair with two of its images.
    NotImplementedError
        If `orientation = any` comes with `centre = midpoint` or
        `lookup_centre = mapped`.

    """

    def __init__(
        self,
        config: EventCacheConfig,
        saddle_disp_thr: float,
        cell: np.ndarray,
        pbc: np.ndarray,
        rcut: Optional[float] = None,
    ) -> None:
        self.radius = config.radius
        self.position_tol = config.position_tol
        self.centre = config.centre
        self.lookup_centre = config.lookup_centre
        self.rcut = 0.0 if rcut is None else float(rcut)
        # The atoms held around a move atom (:meth:`sphere`) lie within this of it
        self.reach = max(self.radius, self.rcut + RCUT_SLACK)
        if self.centre != "move_atom":
            self.reach *= 2
        self.orientation = config.orientation
        if self.orientation == "any" and (
            self.centre != "move_atom" or self.lookup_centre != "stored"
        ):
            raise NotImplementedError(
                f"[EventCache] orientation = any with centre = {self.centre}, "
                f"lookup_centre = {self.lookup_centre}"
            )
        self.audit = config.audit
        self.max_entries = config.max_entries
        self.search = config.search
        self.reverse = config.reverse
        self.reverse_from_hits = config.reverse and config.reverse_from_hits
        self.saddle_disp_thr = saddle_disp_thr
        self.cell = np.asarray(cell, dtype=float)
        self.pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,)).copy()
        volume = abs(np.linalg.det(self.cell))
        # Smallest width of the cell along a periodic axis
        self.narrowest = np.inf
        for axis in range(3):
            width = volume / np.linalg.norm(
                np.cross(self.cell[(axis + 1) % 3], self.cell[(axis + 2) % 3])
            )
            if self.pbc[axis] and 2 * self.radius >= width:
                raise ValueError(
                    f"[EventCache] radius {self.radius} A is not below half the cell "
                    f"width {width:.3f} A along periodic axis {axis}"
                )
            if self.pbc[axis]:
                self.narrowest = min(self.narrowest, width)
        self.entries: dict[int, list[Entry]] = {}
        self._entry_ids = count()
        # Per reference row, the entries that get no turns (`orientation = any`)
        self.without_turns: Counter = Counter()
        self.counts: Counter = Counter()
        self.audit_errors: list[AuditError] = []
        # With `search`: the step's successful event searches
        # (`EventSearchOutput`), set by the step and taken by its refinement
        self.searched: list = []
        # Largest saddle displacement of an atom outside the sphere, this step
        self.largest_outside = 0.0

    def __len__(self) -> int:
        """Return the number of stored entries."""
        return sum(len(entries) for entries in self.entries.values())

    def sphere(
        self, positions: np.ndarray, types: np.ndarray, central_atom: int
    ) -> Sphere:
        """Return the atoms around a move atom, relative to it.

        `positions` (N, 3) and `types` (N,) are the full system at the initial minimum,
        and `central_atom` the move atom. With `centre = move_atom` these are the atoms
        within `radius` of it (within `rcut` plus `RCUT_SLACK` if larger); with
        `midpoint`, within twice that. The sphere is empty and not `finite` if a
        full-system position or minimum-image distance is not finite.
        """
        if _finite(positions):
            relative, distances = minimum_image(
                positions - positions[central_atom], self.cell, self.pbc
            )
            if _finite(relative, distances):
                inside = np.flatnonzero(distances < self.reach)
                return Sphere(
                    indices=inside,
                    positions=relative[inside],
                    species=np.asarray(types)[inside],
                )
        return Sphere(
            indices=np.empty(0, dtype=int),
            positions=np.empty((0, 3)),
            species=np.asarray(types)[:0],
            finite=False,
        )

    def _cut(self, around: Sphere, centre: np.ndarray, radius: float) -> Sphere:
        """Return the atoms of `around` within `radius` of `centre`; `around` itself with `centre = move_atom`."""
        if self.centre == "move_atom":
            return around
        key = (centre.tobytes(), float(radius))
        if key not in around.cuts:
            positions = around.positions
            from_centre = positions - centre
            if 2 * (radius + np.linalg.norm(centre)) >= self.narrowest:
                # An atom's nearest image to the centre may not be its nearest
                # image to the move atom.
                from_centre = minimum_image(from_centre, self.cell, self.pbc)[0]
                positions = from_centre + centre
            inside = np.flatnonzero(np.linalg.norm(from_centre, axis=1) < radius)
            around.cuts[key] = Sphere(
                indices=around.indices[inside],
                positions=positions[inside],
                species=around.species[inside],
            )
        return around.cuts[key]

    def _own(
        self, around: Sphere, neighbors: np.ndarray, final_displacements: np.ndarray
    ) -> Optional[tuple[Sphere, Optional[np.ndarray], np.ndarray, float]]:
        """Return a site's own sphere, field, centre and radius for an event; None if they are out of reach."""
        centre = np.zeros(3)
        if self.centre != "move_atom":
            # The moved rcut atoms' halfway points, weighted by displacement length
            weights = np.linalg.norm(final_displacements, axis=1)
            moved = weights > self.saddle_disp_thr
            if np.any(moved):
                where = around.local(np.asarray(neighbors)[moved])
                if np.any(where < 0):
                    return None
                centre = np.average(
                    around.positions[where] + 0.5 * final_displacements[moved],
                    axis=0,
                    weights=weights[moved],
                )
                if not np.linalg.norm(centre) < self.radius:
                    return None
        offset = float(np.linalg.norm(centre))
        radius = max(self.radius, self.rcut + offset + RCUT_SLACK)
        if radius + offset > self.reach or 2 * radius >= self.narrowest:
            return None
        sphere = self._cut(around, centre, radius)
        field = self._final_field(sphere, neighbors, final_displacements)
        return sphere, field, centre, radius

    def _final_field(
        self, sphere: Sphere, neighbors: np.ndarray, final_displacements: np.ndarray
    ) -> Optional[np.ndarray]:
        """Spread the rcut atoms' final displacements over the sphere; None if a moved one is outside."""
        field = np.zeros_like(sphere.positions)
        where = sphere.local(neighbors)
        inside = where >= 0
        moved = np.linalg.norm(final_displacements, axis=1) > self.saddle_disp_thr
        if np.any(moved & ~inside):
            return None
        field[where[inside]] = final_displacements[inside]
        return field

    def _pair(
        self, entry: Entry, sphere: Sphere, field: np.ndarray
    ) -> Optional[np.ndarray]:
        """Pair an entry's atoms one to one with the sphere's; return the pairing or None.

        Each pair has one species and is closer than `position_tol`, and no final
        displacement component differs by more than `COPY_ATOL`.
        """
        if len(entry.species) != len(sphere.species):
            return None
        distances, pairing = sphere.tree.query(
            entry.positions, distance_upper_bound=self.position_tol
        )
        if not np.all(np.isfinite(distances)):
            return None
        if len(np.unique(pairing)) != len(pairing):
            return None
        if np.any(sphere.species[pairing] != entry.species):
            return None
        if np.any(np.abs(entry.final_displacements - field[pairing]) > COPY_ATOL):
            return None
        return pairing

    def _turns(self, entry: Entry) -> Turns:
        """Return what an entry's turns need (`orientation = any`)."""
        lengths = np.linalg.norm(entry.final_displacements, axis=1)
        radii = np.linalg.norm(entry.positions, axis=1)
        cut = np.sort(radii)[min(INNER, len(radii)) - 1] + self.position_tol
        inner = np.flatnonzero((radii <= cut) | (lengths > self.saddle_disp_thr))
        points = entry.positions[inner]
        least = float(np.linalg.eigvalsh(points.T @ points)[0])
        return Turns(
            key=_radial_key(entry.positions, entry.species),
            seeds=_seeds(entry.positions, entry.species, self.position_tol),
            lead=int(_ordered_first((-np.round(lengths, 9),), entry.positions)[0]),
            reach=float(radii.max()),
            inner=inner,
            stiffness=float(np.sqrt(max(least, 0.0))),
        )

    def _leads(self, entry: Entry, sphere: Sphere, field: np.ndarray) -> np.ndarray:
        """Return the site atoms that could pair with the entry's lead atom."""
        lead = entry.turns.lead
        length = np.linalg.norm(entry.final_displacements[lead])
        return np.flatnonzero(
            (sphere.species == entry.species[lead])
            & (
                np.abs(sphere.radii - np.linalg.norm(entry.positions[lead]))
                < self.position_tol
            )
            & (
                np.abs(np.linalg.norm(field, axis=1) - length)
                <= np.sqrt(3.0) * COPY_ATOL
            )
        )

    def _starting_turns(
        self,
        entry: Entry,
        seed: Seed,
        sphere: Sphere,
        field: np.ndarray,
        leads: np.ndarray,
    ) -> np.ndarray:
        """Return the starting turns (k, 3, 3) one seed gives at a site, less those `leads` rule out."""
        tol = self.position_tol
        candidates = []
        for atom in (seed.first, seed.second):
            radius = np.linalg.norm(entry.positions[atom])
            candidates.append(
                np.flatnonzero(
                    (sphere.species == entry.species[atom])
                    & (np.abs(sphere.radii - radius) < tol)
                    & (sphere.radii >= (SEED_TOLS - 1.0) * tol)
                )
            )
        firsts, seconds = (sphere.positions[c] for c in candidates)
        apart = np.linalg.norm(firsts[:, None, :] - seconds[None, :, :], axis=2)
        rows, cols = np.nonzero(np.abs(apart - seed.distance) <= 2 * tol)
        firsts, seconds = firsts[rows], seconds[cols]
        upright = _offsets(firsts, seconds) > seed.offset
        frames = _frames(firsts[upright], seconds[upright])
        mirrored = frames * np.array([[1.0], [1.0], [-1.0]])
        starts = seed.frame.T @ np.concatenate([frames, mirrored])
        if len(starts) == 0:
            return starts

        lead = entry.turns.lead
        length = float(np.linalg.norm(entry.final_displacements[lead]))
        reach = float(np.linalg.norm(entry.positions[lead]))
        moved = entry.positions[lead] @ starts  # (k, 3)
        turned = entry.final_displacements[lead] @ starts
        near = (
            np.linalg.norm(
                moved[:, None, :] - sphere.positions[leads][None, :, :], axis=2
            )
            <= seed.angle * reach + tol
        )
        alike = np.all(
            np.abs(turned[:, None, :] - field[leads][None, :, :])
            <= seed.angle * length + COPY_ATOL,
            axis=2,
        )
        return starts[np.any(near & alike, axis=1)]

    def _nearest(
        self, entry: Entry, sphere: Sphere, turn: np.ndarray, bound: float
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Pair each turned stored atom with the nearest site atom within `bound`; None unless one to one by species."""
        distances, pairing = sphere.tree.query(
            entry.positions @ turn, distance_upper_bound=bound
        )
        if not np.all(np.isfinite(distances)):
            return None
        if np.bincount(pairing, minlength=len(sphere.species)).max() > 1:
            return None
        if np.any(sphere.species[pairing] != entry.species):
            return None
        return distances, pairing

    def _minimax(
        self,
        points: np.ndarray,
        pushes: np.ndarray,
        targets: np.ndarray,
        pulls: np.ndarray,
        start: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Return a turn near `start` within the tolerances, by linear programs on the largest error, or None."""
        tol = self.position_tol

        def measure(turn: np.ndarray) -> tuple:
            moved, turned = points @ turn, pushes @ turn
            residuals, off = moved - targets, turned - pulls
            apart = np.linalg.norm(residuals, axis=1)
            worst = max(apart.max() / tol, np.abs(off).max() / COPY_ATOL)
            hit = apart.max() < tol and np.abs(off).max() <= COPY_ATOL
            return moved, turned, residuals, off, apart, worst, hit

        turn, radius = start, MINIMAX_TURN
        moved, turned, residuals, off, apart, worst, hit = measure(turn)
        for _ in range(MINIMAX_STEPS):
            if hit:
                return turn
            # d(apart)/d(axis) = moved x unit residual; d(off)/d(axis) = -[turned]x
            unit = residuals / np.where(apart > 0.0, apart, 1.0)[:, None]
            slopes = np.concatenate(
                [
                    np.cross(moved, unit) / tol,
                    -_cross(turned).reshape(-1, 3) / COPY_ATOL,
                    _cross(turned).reshape(-1, 3) / COPY_ATOL,
                ]
            )
            values = np.concatenate(
                [apart / tol, off.ravel() / COPY_ATOL, -off.ravel() / COPY_ATOL]
            )
            # Rows that cannot reach the largest within the region are left out and
            # the rest sorted, so the atom order matters only for ties to 1e-12
            spread = np.abs(slopes).sum(axis=1) * radius
            keep = values + spread >= (values - spread).max()
            slopes, values = slopes[keep], values[keep]
            rows = np.lexsort(np.round(np.column_stack([values, slopes]), 12).T[::-1])
            result = linprog(
                [0.0, 0.0, 0.0, 1.0],
                A_ub=np.column_stack([slopes[rows], -np.ones(len(rows))]),
                b_ub=-values[rows],
                bounds=[(-radius, radius)] * 3 + [(None, None)],
                method="highs",
            )
            if result.status != 0:
                return None
            trial = turn @ _rotation(result.x[:3])
            measured = measure(trial)
            if measured[5] < worst:
                turn = trial
                moved, turned, residuals, off, apart, worst, hit = measured
                radius = min(2.0 * radius, 4.0 * MINIMAX_TURN)
            else:
                radius /= 4.0
        return turn if hit else None

    def _infeasible(
        self,
        points: np.ndarray,
        pushes: np.ndarray,
        targets: np.ndarray,
        pulls: np.ndarray,
        hands: np.ndarray,
    ) -> np.ndarray:
        """Return, per pairing (`targets`, `pulls`: (g, n, 3)), whether no turn of its hand is within the tolerances."""
        tol, field_tol = self.position_tol, np.sqrt(3.0) * COPY_ATOL
        weights = np.ones((len(targets), 2, len(points)))
        weights /= weights.sum(axis=(1, 2), keepdims=True)
        beyond = np.zeros(len(targets), dtype=bool)
        for _ in range(CERTIFY_STEPS):
            overlap = np.einsum("gn,na,gnb->gab", weights[:, 0], points, targets)
            overlap /= tol**2
            overlap += np.einsum("gn,na,gnb->gab", weights[:, 1], pushes, pulls) / (
                field_tol**2
            )
            fit = _handed_fit(overlap, hands)
            terms = np.stack(
                [
                    np.linalg.norm(points @ fit - targets, axis=2) / tol,
                    np.linalg.norm(pushes @ fit - pulls, axis=2) / field_tol,
                ],
                axis=1,
            )
            beyond |= (weights * terms**2).sum(axis=(1, 2)) > 1.0 + 1e-9
            weights = weights * terms
            total = weights.sum(axis=(1, 2), keepdims=True)
            if np.all(beyond | (total[:, 0, 0] == 0.0)):
                break
            weights = np.where(
                total > 0.0, weights / np.where(total > 0.0, total, 1.0), 0.0
            )
        return beyond

    def _rescue(
        self,
        points: np.ndarray,
        pushes: np.ndarray,
        targets: np.ndarray,
        pulls: np.ndarray,
        hands: np.ndarray,
        starts: np.ndarray,
        groups: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the groups and minimax turns of the open groups not shown infeasible."""
        if len(groups):
            groups = groups[
                ~self._infeasible(
                    points, pushes, targets[groups], pulls[groups], hands[groups]
                )
            ]
        extra = [
            (group, turn)
            for group in groups
            if (
                turn := self._minimax(
                    points, pushes, targets[group], pulls[group], starts[group]
                )
            )
            is not None
        ]
        return np.array([group for group, _ in extra]), np.array(
            [turn for _, turn in extra]
        )

    def _inner(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        starts: np.ndarray,
        bounds: np.ndarray,
    ) -> Optional[Candidates]:
        """Check starting turns on the inner atoms; return the candidates that pass, by pairing and hand, or None."""
        tol = self.position_tol
        inner = entry.turns.inner
        points = entry.positions[inner]
        pushes = entry.final_displacements[inner]
        distances, pairs = sphere.tree.query(
            (points @ starts).reshape(-1, 3), distance_upper_bound=float(bounds.max())
        )
        distances = distances.reshape(len(starts), -1)
        pairs = np.minimum(pairs.reshape(len(starts), -1), len(sphere.species) - 1)
        ok = np.all(distances <= bounds[:, None], axis=1)
        ok &= np.all(sphere.species[pairs] == entry.species[inner], axis=1)
        ranked = np.sort(pairs, axis=1)
        ok &= np.all(ranked[:, 1:] != ranked[:, :-1], axis=1)
        if not np.any(ok):
            return None
        starts, bounds, pairs = starts[ok], bounds[ok], pairs[ok]
        hands = np.sign(np.linalg.det(starts))
        rows = np.column_stack([pairs, hands.astype(int)])
        order = np.lexsort(rows.T[::-1])
        new = np.ones(len(rows), dtype=bool)
        new[1:] = np.any(rows[order[1:]] != rows[order[:-1]], axis=1)
        owner = np.empty(len(rows), dtype=int)
        owner[order] = np.cumsum(new) - 1
        first = order[new]
        widest = np.zeros(len(first))
        np.maximum.at(widest, owner, bounds)
        group_pairs, group_hands = pairs[first], hands[first]
        targets, pulls = sphere.positions[group_pairs], field[group_pairs]
        overlap = np.einsum("ma,gmb->gab", points, targets)
        weight = (tol / COPY_ATOL) ** 2
        combined = _handed_fit(
            overlap + weight * np.einsum("ma,gmb->gab", pushes, pulls), group_hands
        )
        fitted = _handed_fit(overlap, group_hands)
        turns = np.concatenate([starts, fitted, combined])
        owners = np.concatenate([owner, np.arange(len(first)), np.arange(len(first))])

        def errors(turns: np.ndarray, owners: np.ndarray) -> tuple:
            apart = np.linalg.norm(points @ turns - targets[owners], axis=2)
            off = np.abs(pushes @ turns - pulls[owners])
            return apart.max(axis=1), off.max(axis=(1, 2))

        position_errors, field_errors = errors(turns, owners)
        passed = (position_errors < tol) & (field_errors <= COPY_ATOL)
        open_groups = np.ones(len(first), dtype=bool)
        open_groups[owners[passed]] = False
        groups, more = self._rescue(
            points,
            pushes,
            targets,
            pulls,
            group_hands,
            combined,
            np.flatnonzero(open_groups),
        )
        if len(groups):
            position_more, field_more = errors(more, groups)
            turns = np.concatenate([turns[passed], more])
            owners = np.concatenate([owners[passed], groups])
            position_errors = np.concatenate([position_errors[passed], position_more])
            field_errors = np.concatenate([field_errors[passed], field_more])
        else:
            turns, owners = turns[passed], owners[passed]
            position_errors, field_errors = (
                position_errors[passed],
                field_errors[passed],
            )
        if len(turns) == 0:
            return None
        return Candidates(
            turns=turns,
            owners=owners,
            position_errors=position_errors,
            field_errors=field_errors,
            pairs=group_pairs,
            bounds=widest,
            hands=group_hands,
            fits=(fitted, combined),
            entry=entry,
            sphere=sphere,
            field=field,
        )

    def _accept(
        self,
        checked: Candidates,
        pairings: np.ndarray,
        turns: np.ndarray,
        owners: np.ndarray,
        hands: np.ndarray,
    ) -> tuple[list[Solution], np.ndarray, np.ndarray]:
        """Check turns on whole-sphere pairings; return the best hits, the pairings with a hit, and the fits.

        `owners` (t,) gives each of `turns` (t, 3, 3) its row of `pairings` (h, n), and
        `hands` (h,) each pairing's hand. A hit pairs every atom closer than
        `position_tol` and every final displacement component within `COPY_ATOL`.
        """
        entry, sphere, field = checked.entry, checked.sphere, checked.field
        tol = self.position_tol
        count = len(pairings)
        targets, pulls = sphere.positions[pairings], field[pairings]
        overlap = np.einsum("na,hnb->hab", entry.positions, targets)
        weight = (tol / COPY_ATOL) ** 2
        combined = _handed_fit(
            overlap
            + weight * np.einsum("na,hnb->hab", entry.final_displacements, pulls),
            hands,
        )
        turns = np.concatenate([turns, _handed_fit(overlap, hands), combined])
        owners = np.concatenate([owners, np.arange(count), np.arange(count)])
        # Atoms with no final displacement on either side add no error
        moving = np.flatnonzero(
            np.any(entry.final_displacements != 0.0, axis=1)
            | np.any(pulls != 0.0, axis=(0, 2))
        )
        size = len(entry.species)
        # Component-major (h, 3, n): one product turns every candidate
        lined = np.ascontiguousarray(np.swapaxes(targets, 1, 2))

        def errors(turns: np.ndarray, owners: np.ndarray) -> tuple:
            moved = np.swapaxes(turns, 1, 2).reshape(-1, 3) @ entry.positions.T
            apart = moved.reshape(len(turns), 3, size) - lined[owners]
            apart *= apart
            apart = np.sqrt((apart[:, 0] + apart[:, 1] + apart[:, 2]).max(axis=1))
            off = np.zeros(len(turns))
            if len(moving):
                off = np.abs(
                    entry.final_displacements[moving] @ turns - pulls[owners][:, moving]
                ).max(axis=(1, 2))
            return apart, off

        apart, off = errors(turns, owners)
        passed = (apart < tol) & (off <= COPY_ATOL)
        found = np.zeros(count, dtype=bool)
        found[owners[passed]] = True
        groups, more = self._rescue(
            entry.positions,
            entry.final_displacements,
            targets,
            pulls,
            hands,
            combined,
            np.flatnonzero(~found),
        )
        if len(groups):
            apart_more, off_more = errors(more, groups)
            hit = (apart_more < tol) & (off_more <= COPY_ATOL)
            found[groups[hit]] = True
            turns = np.concatenate([turns, more])
            owners = np.concatenate([owners, groups])
            apart = np.concatenate([apart, apart_more])
            off = np.concatenate([off, off_more])
            passed = np.concatenate([passed, hit])
        hits = np.flatnonzero(passed)
        if len(hits) == 0:
            return [], found, combined
        # Only the hits with the smallest prefix can be picked
        prefixes = _prefixes(turns[hits], apart[hits], off[hits])
        least = prefixes[np.lexsort(prefixes.T[::-1])[0]]
        solutions = [
            Solution(turns[i], pairings[owners[i]], entry, tuple(prefix.tolist()))
            for i, prefix in zip(hits, prefixes, strict=True)
            if np.array_equal(prefix, least)
        ]
        return solutions, found, combined

    def _verify(
        self, found: Candidates, order: np.ndarray, groups: np.ndarray
    ) -> list[Solution]:
        """Check some groups' candidate turns on the whole sphere, re-pairing a group with no hit once; return the best hits."""
        entry, sphere = found.entry, found.sphere
        inner = entry.turns.inner
        size = len(entry.species)
        local = np.full(len(found.pairs), -1)
        local[groups] = np.arange(len(groups))
        mine = order[local[found.owners[order]] >= 0]
        owner = local[found.owners[mine]]
        firsts = mine[np.unique(owner, return_index=True)[1]]
        outer = np.ones(size, dtype=bool)
        outer[inner] = False
        pairings = np.empty((len(groups), size), dtype=int)
        pairings[:, inner] = found.pairs[groups]
        ok = np.ones(len(groups), dtype=bool)
        if np.any(outer):
            bounds = found.bounds[groups]
            distances, near = sphere.tree.query(
                (entry.positions[outer] @ found.turns[firsts]).reshape(-1, 3),
                distance_upper_bound=float(bounds.max()),
            )
            ok &= np.all(distances.reshape(len(groups), -1) < bounds[:, None], axis=1)
            near = np.minimum(near, len(sphere.species) - 1)
            pairings[:, outer] = near.reshape(len(groups), -1)
        ranked = np.sort(pairings, axis=1)
        ok &= np.all(ranked[:, 1:] != ranked[:, :-1], axis=1)
        ok &= np.all(sphere.species[pairings] == entry.species, axis=1)
        if not np.any(ok):
            return []
        live = np.flatnonzero(ok)
        renumber = np.full(len(groups), -1)
        renumber[live] = np.arange(len(live))
        kept = renumber[owner] >= 0
        hands = found.hands[groups[live]]
        solutions, hit, combined = self._accept(
            found,
            pairings[live],
            found.turns[mine[kept]],
            renumber[owner[kept]],
            hands,
        )
        for i in np.flatnonzero(~hit):
            repaired = self._nearest(entry, sphere, combined[i], self.position_tol)
            if repaired is None:
                continue
            pairing = repaired[1]
            if np.array_equal(pairing, pairings[live[i]]) or not np.array_equal(
                pairing[inner], pairings[live[i], inner]
            ):
                continue
            solutions += self._accept(
                found,
                pairing[None],
                combined[i][None],
                np.zeros(1, dtype=int),
                hands[i : i + 1],
            )[0]
        return solutions

    def _pair_turned(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        site_key: tuple,
        unturned: Optional[Solution] = None,
    ) -> Optional[Solution]:
        """Return the best hit of a rotated, mirrored or unturned entry, or None.

        `unturned` is the entry as it stands, if it pairs, and `site_key` the sphere's
        :func:`_radial_key`.
        """
        best = unturned
        turns = entry.turns
        if (
            turns is None
            or not turns.seeds
            # No turn has smaller errors, and one with the same errors that
            # is no further from no turn is the unturned entry within the grids.
            or (best is not None and best.prefix[:2] == (0, 0))
            or len(entry.species) != len(sphere.species)
            or np.any(turns.key[0] != site_key[0])
            # A hit pairs each atom closer than `position_tol`, as :meth:`_pair`
            or np.any(np.abs(turns.key[1] - site_key[1]) >= self.position_tol)
        ):
            return best
        leads = self._leads(entry, sphere, field)
        found = [
            (self._starting_turns(entry, seed, sphere, field, leads), seed)
            for seed in turns.seeds
        ]
        starts = np.concatenate([starts for starts, _ in found])
        if len(starts) == 0:
            return best
        bounds = np.concatenate(
            [
                np.full(len(starts), seed.angle * turns.reach + self.position_tol)
                for starts, seed in found
            ]
        )
        checked = self._inner(entry, sphere, field, *_distinct(starts, bounds))
        if checked is None:
            return best
        flat = checked.turns.reshape(-1, 9)
        prefixes = _prefixes(
            checked.turns, checked.position_errors, checked.field_errors
        )
        order = np.lexsort(
            (*flat.T[::-1], *_grid(flat, TURN_GRID).T[::-1], *prefixes.T[::-1])
        )
        owners = checked.owners[order]
        pending = owners[np.sort(np.unique(owners, return_index=True)[1])]
        # The first group alone (it often holds the hit picked), then the rest
        floors = None
        for groups in (pending[:1], pending[1:]):
            if best is not None and len(groups):
                if floors is None:
                    floors = Floors(checked, self.position_tol)
                groups = groups[~floors.above(best.prefix, groups)]
            if len(groups) == 0:
                continue
            for solution in self._verify(checked, order, groups):
                if best is None or solution < best:
                    best = solution
        return best

    def _pair_edge(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        centre: np.ndarray,
        radius: float,
    ) -> Optional[np.ndarray]:
        """Pair an entry's atoms with a sphere cut around the site's own centre; -1 marks an unpaired entry atom.

        As :meth:`_pair`, but an atom within `position_tol` plus the distance between
        the centres plus the difference of the radii of its own sphere's surface may go
        unpaired if no component of its final displacement exceeds `COPY_ATOL` and, for
        an entry atom, its saddle displacement does not exceed `position_tol`. Centres
        more than `EDGE_CENTRE_LIMIT` apart do not pair.
        """
        if len(entry.species) == 0 or len(sphere.species) == 0:
            return None
        apart = np.linalg.norm(centre - entry.centre)
        if apart > EDGE_CENTRE_LIMIT or entry.radius <= 0:
            return None
        band = self.position_tol + apart + abs(radius - entry.radius)
        distances, pairing = sphere.tree.query(
            entry.positions, distance_upper_bound=self.position_tol
        )
        found = np.isfinite(distances)
        depth = entry.radius - np.linalg.norm(entry.positions - entry.centre, axis=1)
        if np.any(~found & (depth > band)):
            return None
        partners = pairing[found]
        if len(np.unique(partners)) != len(partners) or np.any(
            sphere.species[partners] != entry.species[found]
        ):
            return None
        taken = np.zeros(len(sphere.species), dtype=bool)
        taken[partners] = True
        depth = radius - np.linalg.norm(sphere.positions - centre, axis=1)
        if (
            np.any(~taken & (depth > band))
            or np.any(
                np.abs(entry.final_displacements[found] - field[partners]) > COPY_ATOL
            )
            or np.any(np.abs(entry.final_displacements[~found]) > COPY_ATOL)
            or np.any(np.abs(field[~taken]) > COPY_ATOL)
            or np.any(
                np.linalg.norm(
                    entry.saddle_displacements[~found[entry.saddle_atoms]], axis=1
                )
                > self.position_tol
            )
        ):
            return None
        return np.where(found, pairing, -1)

    def _match(
        self,
        entry: Entry,
        around: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        memo: dict,
    ) -> Optional[tuple[Sphere, np.ndarray, Optional[np.ndarray]]]:
        """Pair one entry with the site, unturned: return the site's sphere, field and pairing (or None).

        None if the site has no own sphere or field. `memo` keeps the site's spheres and
        fields over one lookup.
        """
        if self.lookup_centre == "mapped":
            if "own" not in memo:
                memo["own"] = self._own(around, neighbors, final_displacements)
            own = memo["own"]
            if own is None or own[1] is None:
                return None
            sphere, field, centre, radius = own
            return sphere, field, self._pair_edge(entry, sphere, field, centre, radius)
        sphere = self._cut(around, entry.centre, entry.radius)
        if id(sphere) not in memo:
            memo[id(sphere)] = self._final_field(sphere, neighbors, final_displacements)
        field = memo[id(sphere)]
        if field is None:
            return None
        return sphere, field, self._pair(entry, sphere, field)

    def _find(
        self,
        reference: int,
        around: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        copy: Optional[int] = None,
        skip: tuple[str, ...] = (),
        search_only: bool = False,
        own: Optional[tuple] = None,
    ) -> Optional[tuple[Entry, Sphere, np.ndarray, Optional[np.ndarray]]]:
        """Return the first entry that pairs with the site, its sphere, pairing and turn (None unturned).

        An entry still held at its site pairs only as it stands, and only for the `copy`
        it was stored as (None only None); with `any`, a released entry's unturned
        pairing competes with its turns. `skip` excludes sources and `search_only` keeps
        search entries only.
        """
        memo: dict = {} if own is None else {"own": own}
        site_key = None
        for entry in self.entries.get(reference, []):
            if entry.source in skip or (search_only and entry.source != "search"):
                continue
            if entry.site is not None and (
                entry.site is not around or entry.copy != copy
            ):
                continue
            found = self._match(entry, around, neighbors, final_displacements, memo)
            if found is None:
                continue
            sphere, field, pairing = found
            if self.orientation != "any" or entry.site is not None:
                if pairing is not None:
                    return entry, sphere, pairing, None
                continue
            # `any` comes with `centre = move_atom` and `lookup_centre = stored`
            # only (`__init__`), so the site's sphere is `around` itself.
            unturned = None
            if pairing is not None:
                errors = (
                    np.linalg.norm(
                        entry.positions - around.positions[pairing], axis=1
                    ).max(),
                    np.abs(entry.final_displacements - field[pairing]).max(),
                )
                prefix = _prefixes(np.eye(3)[None], *np.array(errors)[:, None])[0]
                unturned = Solution(
                    np.eye(3), pairing, entry, tuple(prefix.tolist()), turned=False
                )
            if site_key is None:
                site_key = _radial_key(around.positions, around.species)
            best = self._pair_turned(entry, around, field, site_key, unturned)
            if best is not None:
                return entry, around, best.pairing, best.turn if best.turned else None
        return None

    def lookup(
        self,
        reference: int,
        sphere: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        copy: Optional[int] = None,
        saddle_displacements: Optional[np.ndarray] = None,
        barrier: Optional[float] = None,
        frozen: Optional[np.ndarray] = None,
    ) -> Optional[Hit]:
        """Look up an event of the reference row `reference` at a site, before its refinement.

        `sphere` is :meth:`sphere` of the site's move atom and `neighbors` its rcut
        atoms, full-system indices. `final_displacements` and `saddle_displacements` (or
        None) are the copy's final and saddle positions less the reference's mapped
        initial positions, (len(neighbors), 3). The saddle displacements and `barrier`
        (eV, or None) are only checked to be finite. An entry held at its site serves
        only the same `copy` (None only None). If the first match is a reverse entry and
        search is on, a matching search entry takes precedence.

        Returns the hit, or None on a miss, also when a value is not finite or the
        sphere is not `finite`. A barrier that is not finite
        (``lookup_refused_barrier_not_finite``) and a hit that would move one of the
        `frozen` atoms (full-system indices, ``lookup_refused_frozen``) are refused and
        counted, not missed.
        """
        if barrier is not None and not _finite(barrier):
            # Refused, not missed: no entry serves a row whose barrier is broken
            self.counts["lookup_refused_barrier_not_finite"] += 1
            return None
        found = None
        given: list[Any] = [sphere.positions, final_displacements]
        if saddle_displacements is not None:
            given.append(saddle_displacements)
        if sphere.finite and _finite(*given):
            found = self._find(reference, sphere, neighbors, final_displacements, copy)
        if self.search and found is not None and found[0].source in REVERSE_SOURCES:
            searched = self._find(
                reference,
                sphere,
                neighbors,
                final_displacements,
                copy,
                search_only=True,
            )
            if searched is not None:
                found = searched
        if found is None:
            self.counts["misses"] += 1
            return None
        entry, cut, pairing, turn = found
        # -1: an atom near the sphere's surface with no partner (`_pair_edge`)
        partners = pairing[entry.saddle_atoms]
        kept = partners >= 0
        atoms = cut.indices[partners[kept]]
        if frozen is not None and np.any(np.isin(atoms, frozen)):
            # Refused, not missed: the hit would move a frozen atom
            self.counts["lookup_refused_frozen"] += 1
            return None
        self.counts["hits"] += 1
        if entry.source != "refined":
            self.counts[f"hits_{entry.source}"] += 1
        displacements = entry.saddle_displacements[kept].copy()
        if turn is not None:
            self.counts["turned_hits"] += 1
            displacements = displacements @ turn
        return Hit(
            barrier=entry.barrier,
            atoms=atoms,
            displacements=displacements,
            source=entry.source,
            turned=turn is not None,
            entry_id=entry.entry_id,
        )

    def store(
        self,
        reference: int,
        sphere: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        saddle_displacements: np.ndarray,
        barrier: float,
        source: str = "refined",
        copy: Optional[int] = None,
    ) -> None:
        """Store an event, unless it moves an atom outside the site's own sphere.

        Arguments are as for :meth:`lookup`, but `saddle_displacements` is the full
        system's minimum-image displacement to the saddle, (N, 3), `barrier` the forward
        barrier (eV) and `source` as for :class:`Entry`. Outside the sphere an atom
        displaced by more than `position_tol` refuses the event (``not_stored_outside``)
        and smaller ones are left out (``stored_outer_dropped``). A value that is not
        finite refuses it (``not_stored_not_finite``), and a duplicate is refused before
        a full cache. Another `source` counts under its own prefix (``search_stored``,
        ...) and leaves the step's largest outside displacement alone. A search's entry
        is held at `sphere`, for its `copy`, until :meth:`release`.
        """
        prefix = "" if source == "refined" else f"{source}_"
        if not sphere.finite or not _finite(
            sphere.positions, final_displacements, saddle_displacements, barrier
        ):
            self.counts[f"{prefix}not_stored_not_finite"] += 1
            return
        site = self._own(sphere, neighbors, final_displacements)
        if site is None:
            self.counts[f"{prefix}not_stored_outside"] += 1
            return
        own, field, centre, radius = site
        lengths = np.linalg.norm(saddle_displacements, axis=1)
        moved = np.flatnonzero(lengths > self.saddle_disp_thr)
        local = own.local(moved)
        outside = local < 0
        largest = float(lengths[moved[outside]].max()) if np.any(outside) else 0.0
        if source == "refined":
            self.largest_outside = max(self.largest_outside, largest)
        if field is None or largest > self.position_tol:
            self.counts[f"{prefix}not_stored_outside"] += 1
            return
        skip = REVERSE_SOURCES if source == "search" else ()
        if (
            self._find(
                reference, sphere, neighbors, final_displacements, copy, skip, own=site
            )
            is not None
        ):
            self.counts[f"{prefix}not_stored_duplicate"] += 1
            return
        if len(self) >= self.max_entries:
            self.counts[f"{prefix}not_stored_full"] += 1
            return
        if np.any(outside):
            self.counts[f"{prefix}stored_outer_dropped"] += 1
            moved, local = moved[~outside], local[~outside]
        entry = Entry(
            num_reference_event=int(reference),
            positions=own.positions.copy(),
            species=own.species.copy(),
            final_displacements=field,
            saddle_atoms=local,
            saddle_displacements=saddle_displacements[moved].copy(),
            barrier=float(barrier),
            source=source,
            site=sphere if source == "search" else None,
            copy=copy if source == "search" else None,
            centre=centre,
            radius=radius,
            entry_id=next(self._entry_ids),
        )
        if self.orientation == "any":
            entry.turns = self._turns(entry)
            if not entry.turns.seeds:
                self.without_turns[int(reference)] += 1
        self.entries.setdefault(int(reference), []).append(entry)
        self.counts[f"{prefix}stored"] += 1

    def search_not_stored(self, reason: str) -> None:
        """Count a successful event search of the step that is not stored, by `reason`.

        ``"centre"``: the active volume is on and the search was not centred on its move
        atom. ``"not_finite"``: its minima, saddle or barrier, or the saddle
        displacements or barrier of the reference copy it found, hold a NaN or inf.
        ``"null"``: it moves no rcut atom of its site by more than `position_tol`.
        ``"minimum"``: an atom of its initial minimum is further than `position_tol`
        from the step's minimum. ``"energy"``: its barrier is further from the row's
        than `refined_energy_thr`. ``"unmatched"``: no row and copy refined at its move
        atom this step has its final positions and saddle. With :meth:`store`'s counts,
        each search the step hands over ends in exactly one count.
        """
        self.counts[f"search_not_stored_{reason}"] += 1

    def release(self) -> None:
        """Let the entries stored from this step's searches serve every site."""
        for entries in self.entries.values():
            for entry in entries:
                entry.site = None

    def reverse_not_stored(self, reason: str, source: str = "reverse") -> None:
        """Count an executed event whose reverse is not stored, by `reason`.

        The backward row is ``"no_row"`` (not in the table), ``"no_match"`` (does not
        lead back from the new minimum) or ``"ambiguous"`` (more than one copy does). Or
        ``"energy"`` (reverse barrier further from the row's than `refined_energy_thr`),
        ``"hit"`` (C row, `reverse_from_hits` off), ``"recycled"`` (RT), ``"unrefined"``
        (F), ``"added"`` (an added copy), ``"basin"``, or ``"not_finite"`` under the
        eligible `source` (``"reverse"``
        or ``"reverse_hit"``).
        """
        self.counts[f"{source}_not_stored_{reason}"] += 1

    def purge(self, references: Iterable[int]) -> int:
        """Remove the entries of purged reference rows; return how many went."""
        removed = 0
        for reference in references:
            removed += len(self.entries.pop(int(reference), []))
            self.without_turns.pop(int(reference), None)
        self.counts["purged"] += removed
        return removed

    def execution_failed(
        self, reference: int, source: str | None = None, entry_id: int | None = None
    ) -> None:
        """Count a cached event that failed endpoint validation; drop its row's entries.

        `source` also counts ``failed_cached_<source>``. Removed entries other than the
        one `entry_id` names count as ``purged_collateral``; with no `entry_id`, all of
        them count as ``purged_unattributed``.
        """
        self.counts["failed_cached"] += 1
        if isinstance(source, str):
            self.counts[f"failed_cached_{source}"] += 1
        entries = self.entries.get(int(reference), [])
        removed = self.purge([reference])
        if isinstance(entry_id, (int, np.integer)):
            self.counts["purged_collateral"] += sum(
                entry.entry_id != entry_id for entry in entries
            )
        else:
            self.counts["purged_unattributed"] += removed

    def record_audit(
        self,
        atom: int,
        reference: int,
        cached: float,
        refined: Optional[float],
        source: str = "refined",
        turned: bool = False,
    ) -> None:
        """Record an audited hit: its cached barrier and the fresh refinement's, eV.

        `refined` is None when the audit refinement did not converge. `source` and
        `turned` describe the winning :class:`Hit`.
        """
        if refined is None:
            self.counts["audit_failed"] += 1
            return
        self.counts["audited"] += 1
        self.audit_errors.append(
            AuditError(
                int(atom), int(reference), float(abs(cached - refined)), source, turned
            )
        )

    def take_step_info(self) -> dict:
        """Return this step's counts and audit results, and reset them.

        With audit and `orientation = any`, `audit_records` lists [atom, reference,
        error in eV, source, turned] per successful audit.
        """
        info = {
            key: int(self.counts[key])
            for key in (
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
            )
        }
        info.update(
            {
                key: int(self.counts[key])
                for key in ("purged_collateral", "purged_unattributed")
                if key in self.counts
            }
        )
        if self.orientation == "any":
            # Hits that needed a turn. Not a `same` run's misses: that run
            # stores the turned copies this one refuses as duplicates.
            info["turned_hits"] = int(self.counts["turned_hits"])
            # Entries now in the store that get no turns (no seeds: no two
            # atoms out of line with the centre): served as they stand only.
            info["entries_without_turns"] = sum(self.without_turns.values())
        for key in WHEN_NONZERO:
            if key not in SEARCH_KEYS and self.counts[key]:
                info[key] = int(self.counts[key])
        info["entries"] = len(self)
        info["largest_outside_displacement"] = round(self.largest_outside, 6)
        self.largest_outside = 0.0
        if self.audit_errors:
            info["worst_audit_error"] = max(row.error for row in self.audit_errors)
            # [atom, reference event, |cached - refined| eV], one per audited hit
            info["audit_errors"] = [
                [row.atom, row.reference, round(row.error, 7)]
                for row in self.audit_errors
            ]
            if self.audit and self.orientation == "any":
                info["audit_records"] = [
                    [*triple, row.source, row.turned]
                    for triple, row in zip(
                        info["audit_errors"], self.audit_errors, strict=True
                    )
                ]
        for source, switch, keys in (
            ("search", self.search, SEARCH_KEYS),
            ("reverse", self.reverse, REVERSE_KEYS),
            ("reverse_hit", self.reverse_from_hits, REVERSE_HIT_KEYS),
        ):
            if not switch:
                continue
            # `hits` and the audit lists above cover every source; these are
            # this source's share (its WHEN_NONZERO keys only when not zero).
            info.update(
                {
                    key: int(self.counts[key])
                    for key in keys
                    if key not in WHEN_NONZERO or self.counts[key]
                }
            )
            errors = [row.error for row in self.audit_errors if row.source == source]
            if errors:
                info[f"worst_{source}_audit_error"] = max(errors)
                info[f"{source}_audit_errors"] = [round(e, 7) for e in errors]
        self.counts.clear()
        self.audit_errors = []
        return info
