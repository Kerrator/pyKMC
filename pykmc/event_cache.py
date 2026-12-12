"""Cache of refined events, keyed by the atoms around them (`[EventCache]`).

When a refinement converges an event at a site, the cache keeps the species
and positions of every atom within the event's radius of its centre, relative
to the move atom, with the saddle displacements and the barrier. Before a later
refinement of the same reference event is submitted, the cache is asked for an
entry whose atoms pair one to one with the atoms around the new site. On a hit
the event goes into the active table with the cached saddle and barrier, and no
refinement runs.

With `search`, an event search of the step also gives an entry, at its own
move atom (:meth:`EventCache.store` with ``source="search"``): the refinement
of that atom in the same step is then a hit.

With `reverse`, an executed event also gives an entry: its reverse, at the
state it leads to, under the backward reference row (:meth:`EventCache.store`
with ``source="reverse"``). With `reverse_from_hits` too, so does an executed
event that was a cache hit (``source="reverse_hit"``).

The entries live in memory for one run. The centre is `move_atom` (the move
atom at the initial minimum) or `midpoint` (the mean, weighted by displacement,
of the initial and final positions of the atoms the event moves). The
orientation (`same`: translation and periodic wrap only, or `any`: rotated and
mirrored copies as well) is the matcher's other argument. `any` is built for
`centre = move_atom` and `lookup_centre = stored` only; with `midpoint` or
`mapped` it raises ``NotImplementedError``.

Positions are always compared relative to the move atom, so a hit is a
translation that brings the two move atoms together. The centre only decides
which atoms are compared. An entry keeps its centre relative to its move atom
and the radius of its sphere: `radius`, raised to `rcut` plus the centre's
distance from the move atom (plus `RCUT_SLACK`) when that is larger, so no
rcut atom is outside, one at exactly `rcut` included.

A lookup takes the site's sphere in one of two ways (`lookup_centre`).
`stored`: around each entry's own centre, with the entry's radius, so the two
spheres cannot differ by how the centre was worked out at each site, and every
atom must pair. `mapped`: around the site's own centre, worked out from the
reference event mapped onto it as at the store; the two centres then differ a
little, and atoms near the surface of either sphere may go unpaired
(:meth:`EventCache._pair_edge`).

With `any`, an entry may also be turned about the centre (a rotation, a
mirror, or both). The turns come from the atom positions, as in SOFI (Gunde
et al., J. Chem. Phys. 161, 062503 (2024)): when an entry is stored, up to
three pairs of its atoms near the centre, not in line with it, are kept as
seeds. At a lookup, every pair of site atoms with the species, the distances
from the centre and the distance apart of a seed's atoms gives two starting
turns, a rotation and its mirror image. A starting turn that carries the
entry's largest final displacement onto no site displacement like it is
dropped, and starting turns of all the seeds that agree to `TURN_GRID` are
tried once.

Each starting turn is checked on the atoms nearest the centre first. It
pairs them with the nearest site atoms, and gives a few candidate turns: the
starting turn itself, the least-squares fits (Kabsch, the starting turn's
hand kept) of the positions alone and of the positions with the final
displacements, and, when none of those fits, a minimax fit (linear
programs on the largest error), unless re-weighted fits show that no turn
fits. A candidate that pairs the inner atoms within `position_tol` and
their final displacements within `COPY_ATOL` is checked on the whole
sphere, with the least-squares fits over the whole sphere (and, when none
of those fits, a minimax fit over it) as further candidates. A turn is a
hit under the conditions of an unturned one, and the unturned entry is a
candidate too.

Of all the hits, one is picked by a key that is a function of the geometry
only, never of the order of the atoms: the largest position error, then the
largest final-displacement component error (both rounded to `ERROR_GRID`),
rotations before mirrors, the turn's distance from no turn, the turned
saddle (the moved atoms' turned positions and turned saddle displacements,
rounded to `KEY_GRID` and sorted), then the turn (rounded to `TURN_GRID`).
The candidates that share a pairing of the inner atoms and a hand form a
group. The group of the best candidate (by its errors on the inner atoms,
then hand and distance from no turn) is checked on the whole sphere first,
then the others together, less those whose lower bounds (`Floors`: on the
errors and the distance from no turn of any turn that keeps the group's
inner pairing, the fits over the whole sphere included) put every hit
they can give behind the best so far. So the hit picked is the best of all
the groups'. An unturned pairing whose errors round to zero is picked at
once, as no turn can beat it. Every step depends on the geometry only, so
the pick does too; a value within rounding of half a grid step can still
round either way.

A non-finite position, final displacement or supplied saddle displacement
makes a lookup miss. A non-finite reference row barrier counts as
`lookup_refused_barrier_not_finite`. Neither case serves a cached event.

The saddle displacements of a hit are the stored ones turned by it. An entry
with no two atoms out of line with the centre has no seeds and gets no turns;
the step record counts those entries (`entries_without_turns`).

With `[frozen_atoms]`, a lookup is given the step's frozen atoms. A hit moves
exactly the site atoms its saddle displacements are mapped onto; when one of
them is frozen, the lookup is refused and counted
(`lookup_refused_frozen`), and the event is refined, which never moves a
frozen atom. Frozen atoms the hit leaves at the minimum do not refuse it:
like any other difference between two sites, a frozen atom at one site and a
free one at the other changes the barrier only as far as the audit shows.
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
    """Return the first part of the pick's key per turn, (t, 4) integers.

    The largest position error and final-displacement error (ERROR_GRID),
    1 for a mirror, and the turn's distance from no turn (TURN_GRID).
    """
    return np.column_stack(
        [
            _grid(position_errors, ERROR_GRID),
            _grid(field_errors, ERROR_GRID),
            np.linalg.det(turns) < 0,
            _grid(np.linalg.norm(turns - np.eye(3), axis=(1, 2)), TURN_GRID),
        ]
    ).astype(np.int64)


def _radial_key(positions: np.ndarray, species: np.ndarray) -> tuple:
    """Return the species and the distances from the centre, sorted by both.

    Two spheres that pair atom by atom within a tolerance, under any turn
    about the centre, have equal species here and distances within it.
    """
    radii = np.linalg.norm(positions, axis=1)
    order = np.lexsort((radii, species))
    return species[order], radii[order]


def _frames(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the right-handed frames (rows) fixed by pairs of points, (k, 3, 3).

    The first axis points at `first`, the second lies in the plane of both
    points. The points (rows of `first` and `second`) are not in line with
    the centre.
    """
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
    """Return the turns of the given hands that best fit, (k, 3, 3).

    `overlap` is the sum over the pairs of x^T y, (k, 3, 3), for rows x to be
    turned onto rows y (y = x @ turn); `hands` is +1 (rotation) or -1
    (mirror) per turn.
    """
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

    Attributes
    ----------
    first, second : int
        The atoms, as rows of the entry.
    frame : np.ndarray
        The frame they fix (:func:`_frames`), (3, 3).
    distance : float
        Their distance apart, A.
    angle : float
        How far, in rad, a starting turn from site atoms within
        `position_tol` of the turned seed atoms may be from that turn: twice
        the first-order bound.
    offset : float
        The least distance of a site partner of `second` from the line
        through the centre and the partner of `first`, under a hit, A.

    """

    first: int
    second: int
    frame: np.ndarray
    distance: float
    angle: float
    offset: float


def _seeds(positions: np.ndarray, species: np.ndarray, tol: float) -> list[Seed]:
    """Pick an entry's seeds (`orientation = any`).

    A first atom with the fewest atoms of its species at its distance from
    the centre (within `tol`) comes first, as in SOFI: it has the fewest site
    candidates. Its partner is the atom that leaves the fewest candidate
    pairs, preferring a sine above SEED_GOOD_SINE. Ties go to the nearer atom,
    then the species, then the coordinates, never the atom order. Only the
    atoms out to the SEED_POOL-th nearest the centre (and the rest of that
    shell) are looked at. Returns [] when no two of them at least SEED_TOLS
    `tol` from the centre are SEED_TOLS `tol` out of line with it.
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

    Attributes
    ----------
    key : tuple
        The entry's :func:`_radial_key`.
    seeds : list of Seed
        Empty when the entry gets no turns.
    lead : int
        The atom with the largest final displacement (ties by position).
    reach : float
        The entry's largest distance from the centre, A.
    inner : np.ndarray
        The atoms a starting turn is checked on first: the INNER nearest the
        centre with the rest of their shell, and every atom the final
        positions move.
    stiffness : float
        The square root of the least eigenvalue of the sum of x^T x over the
        inner atoms' positions x, A (:class:`Floors`).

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

    `turned` is False for the entry as it stands. `prefix` (:func:`_prefixes`)
    and :attr:`key` order the solutions; see the module docstring.
    """

    turn: np.ndarray
    pairing: np.ndarray
    position_error: float
    field_error: float
    entry: Entry
    prefix: tuple
    turned: bool = True

    @cached_property
    def key(self) -> tuple:
        """The prefix, the turned saddle (sorted) and the turn, on their grids.

        Every part is a function of the geometry. The saddle part is the
        moved atoms' turned positions, each with its turned saddle
        displacement.
        """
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


def _pick(solutions: list[Solution]) -> Solution:
    """Pick the solution with the smallest key, whatever the atom order."""
    return min(solutions)


def _distinct(starts: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the starting turns that differ on TURN_GRID, with the widest bound of each.

    Of the turns that round alike, the smallest by its elements is kept: the
    choice depends on the turns, not on the order they come in.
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

    A group's hits are turns of its hand that keep its pairing of the inner
    atoms (`Turns.inner`), whatever pairs the other atoms: the candidates,
    the least-squares and minimax fits over the whole sphere, and a re-fit
    after pairing again. Over the m inner atoms (positions x, final
    displacements f) and their site partners (y, g), a hit R with position
    error P and final-displacement (component) error F has:

    - P at least the weighted root mean square of |x R - y| under any
      weights summing to one, so at least its least value over the turns,
      which the weighted least-squares fit gives (uniform weights, then
      FLOOR_STEPS - 1 of Lawson's re-weightings);
    - J, the least value over the turns of the sum of |x R - y|^2 +
      w |f R - g|^2, at most m P^2 + 3 k w F^2, where k inner atoms have a
      final displacement in the entry or at the site (w: FLOOR_WEIGHTS
      times (`position_tol` / `COPY_ATOL`)^2);
    - R within (sqrt(m) P + sqrt(S)) / sqrt(l) (Frobenius) of the
      least-squares turn R0 of the positions, whose sum of squares is S,
      where l is the least eigenvalue of the sum of x^T x (`Turns.stiffness`
      is sqrt(l)); so |R - 1| is at least |R0 - 1| less that.

    The cheap bounds come first; the re-weighted fits and J only for the
    groups those leave open.

    Parameters
    ----------
    points, pushes : np.ndarray
        The inner atoms' positions and final displacements, (m, 3).
    targets, pulls : np.ndarray
        The site's under each group's pairing, (g, m, 3).
    hands : np.ndarray
        +1 or -1 per group, (g,).
    fits : tuple
        The least-squares turns of the positions, and of the positions with
        the final displacements weighted (`position_tol` / `COPY_ATOL`)^2,
        (g, 3, 3) each.
    stiffness : float
        sqrt(l), A.
    tol : float
        `position_tol`, A.

    """

    def __init__(
        self,
        points: np.ndarray,
        pushes: np.ndarray,
        targets: np.ndarray,
        pulls: np.ndarray,
        hands: np.ndarray,
        fits: tuple,
        stiffness: float,
        tol: float,
    ) -> None:
        self.points, self.pushes = points, pushes
        self.targets, self.pulls, self.hands, self.fits = targets, pulls, hands, fits
        self.stiffness = stiffness
        self.atoms = len(points)
        self.weights = np.array(FLOOR_WEIGHTS) * (tol / COPY_ATOL) ** 2
        apart = np.linalg.norm(points @ fits[0] - targets, axis=2)
        self.residual = np.sqrt(np.square(apart).sum(axis=1))
        self.position = self.residual / np.sqrt(self.atoms)
        self.refined = np.zeros(len(targets), dtype=bool)
        self.turn = np.linalg.norm(fits[0] - np.eye(3), axis=(1, 2))
        self.mirror = hands < 0
        moving = np.any(pushes != 0.0, axis=1)[None, :] | np.any(pulls != 0.0, axis=2)
        self.moving = moving.sum(axis=1)
        self.combined = np.full((len(targets), len(self.weights)), np.nan)

    def _refine(self, groups: np.ndarray) -> None:
        """Raise the bound on P of `groups` by re-weighted fits."""
        groups = groups[~self.refined[groups]]
        if len(groups) == 0:
            return
        self.refined[groups] = True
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

    def _fill(self, groups: np.ndarray) -> None:
        """Compute J for `groups`."""
        groups = groups[np.isnan(self.combined[groups, 0])]
        if len(groups) == 0:
            return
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
            self.combined[groups, i] = value

    def _rows(self, prefix: tuple, groups: np.ndarray, field: bool) -> np.ndarray:
        """Return the bounds on the prefixes of `groups`' hits, (k, 4) integers.

        A hit whose position error rounds to `prefix`'s or less has P at
        most half a grid step above it, which bounds F (when `field`) and
        |R - 1|; a hit with a larger P is above `prefix` anyway.
        """
        reach = (prefix[0] + 0.5) * ERROR_GRID + FLOOR_SLACK
        position = _grid(
            np.maximum(self.position[groups] - FLOOR_SLACK, 0.0), ERROR_GRID
        )
        bound = np.zeros(len(groups))
        moving = self.moving[groups]
        # F matters only where the bound on P rounds to `prefix`'s
        needed = field & (position == prefix[0]) & (moving > 0)
        if np.any(needed):
            self._fill(groups[needed])
            spare = self.combined[groups[needed]] - self.atoms * reach**2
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

    Attributes
    ----------
    turns : np.ndarray
        (c, 3, 3).
    owners : np.ndarray
        Each candidate's group, (c,).
    position_errors, field_errors : np.ndarray
        On the inner atoms, A, (c,).
    pairs : np.ndarray
        Each group's pairing of the inner atoms, (g, m).
    bounds : np.ndarray
        Each group's widest starting-turn bound, A, (g,).
    hands : np.ndarray
        +1 or -1 per group, (g,).
    fits : tuple
        Each group's least-squares turns of the inner positions, and of
        the inner positions with the final displacements, (g, 3, 3) each.

    """

    turns: np.ndarray
    owners: np.ndarray
    position_errors: np.ndarray
    field_errors: np.ndarray
    pairs: np.ndarray
    bounds: np.ndarray
    hands: np.ndarray
    fits: tuple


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

    Attributes
    ----------
    indices : np.ndarray
        Full-system indices, increasing.
    positions : np.ndarray
        Positions relative to the move atom, (n, 3): the minimum image, or in
        a sphere cut around another centre, the image nearest that centre.
    species : np.ndarray
        Atom types, (n,).
    finite : bool
        False when a full-system position or minimum-image distance was not
        finite (NaN or inf); the sphere is then empty, a lookup with it
        misses and a store is refused.

    """

    indices: np.ndarray
    positions: np.ndarray
    species: np.ndarray
    finite: bool = True
    central_atom: int = -1
    _tree: Optional[cKDTree] = None
    _radii: Optional[np.ndarray] = None
    # centre = midpoint: the spheres cut from these atoms, by centre
    cuts: dict = dataclass_field(default_factory=dict)

    @property
    def tree(self) -> cKDTree:
        """A k-d tree of `positions`, built on first use."""
        if self._tree is None:
            self._tree = cKDTree(self.positions)
        return self._tree

    @property
    def radii(self) -> np.ndarray:
        """The distances from the move atom, computed on first use."""
        if self._radii is None:
            self._radii = np.linalg.norm(self.positions, axis=1)
        return self._radii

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

    Attributes
    ----------
    num_reference_event : int
        The reference row the event came from.
    positions, species : np.ndarray
        The sphere at the initial minimum the event was refined from.
    final_displacements : np.ndarray
        (n, 3), per sphere atom: the final positions the active row carries,
        less the reference's initial positions as mapped onto the site (zero
        beyond `rcut`). It tells the symmetric copies of one reference event
        apart.
    saddle_atoms : np.ndarray
        Sphere positions of the atoms the saddle displaces by more than
        `[Reconstruction] saddle_disp_thr`.
    saddle_displacements : np.ndarray
        Their minimum-image displacement from the initial minimum, (k, 3).
    barrier : float
        The forward barrier, eV: refined, a search's, or for a reverse entry
        the executed barrier less the energy difference of the two minima.
    turns : Turns or None
        What its turns need, with `orientation = any`.
    source : str
        Where the entry came from: ``"refined"`` (a refinement at this site),
        ``"search"`` (an event search that found the event at this site),
        ``"reverse"`` (the reverse of an executed event that was refined in
        the step it was executed in) or ``"reverse_hit"`` (the reverse of an
        executed event that was a cache hit).
    site : Optional[Sphere]
        While set, only a lookup of this very sphere takes the entry: the
        site it was stored at. A search's entry has it until
        :meth:`EventCache.release`, so within the step it is stored in it
        serves its own site only.
    copy : Optional[int]
        For a search's entry: the symmetric copy of the reference event it
        was stored as (its index in the row's `sym_matrix`), or None. While
        the entry is held at its site, only a lookup or offer with the same
        `copy` takes it (None only None).
    centre : np.ndarray
        The sphere's centre relative to the move atom, (3,): zero with
        `centre = move_atom`.
    radius : float
        The sphere's radius, A: `radius`, or `rcut` plus the length of
        `centre` plus `RCUT_SLACK` if that is larger. 0 = not set: such an
        entry pairs only through :meth:`EventCache._pair`, which does not use
        it.
    entry_id : Optional[int]
        Identifier assigned on storage, unique for the lifetime of this cache.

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
    canon_op: Optional[np.ndarray] = None
    entry_id: Optional[int] = None


@dataclass
class Hit:
    """A cached event mapped onto a site.

    Attributes
    ----------
    barrier : float
        The cached forward barrier, eV.
    atoms : np.ndarray
        Full-system indices of the atoms the saddle displaces. With
        `lookup_centre = mapped`, less those with no partner at the site
        (:meth:`EventCache._pair_edge`).
    displacements : np.ndarray
        Their displacement from the current minimum to the saddle, (k, 3).
    source : str
        The source of the entry that gave the hit (:class:`Entry`).
    turned : bool
        Whether lookup applied a turn to the stored saddle displacements.
    entry_id : Optional[int]
        Identifier of the entry that supplied this hit.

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

    Parameters
    ----------
    config : EventCacheConfig
        The `[EventCache]` settings.
    saddle_disp_thr : float
        `[Reconstruction] saddle_disp_thr`: an atom displaced by more than
        this, at the saddle or in the final positions, is moved by the event.
    cell : np.ndarray
        The simulation cell, (3, 3).
    pbc : np.ndarray
        Periodicity per axis.
    rcut : float, optional
        `[AtomicEnvironment] rcut`, the radius of the atoms a reference event
        carries. An entry's sphere is never smaller than `rcut` plus its
        centre's distance from the move atom, plus `RCUT_SLACK`. None is
        taken as 0, so the radius is still floored at that distance plus
        `RCUT_SLACK`; with a midpoint centre that floor can put the sphere
        past the atoms held around the move atom, and the event is then
        refused (``not_stored_outside``), as intended.

    Raises
    ------
    ValueError
        If a sphere of `radius` is wider than half the cell along a periodic
        axis, so an atom could pair with two of its images. An event whose
        raised radius is that wide is not stored (:meth:`_own`).
    NotImplementedError
        If `orientation = any` comes with `centre = midpoint` or
        `lookup_centre = mapped`: the turns are built about the move atom on
        the sphere around it, and paired with :meth:`_pair` only.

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
        self.symmetry = config.symmetry
        self.sofi_sym_thr = config.sofi_sym_thr
        self.sofi_cut_radius = config.sofi_cut_radius
        if self.symmetry == "sofi":
            if self.orientation != "same":
                raise ValueError(
                    f"[EventCache] symmetry = sofi requires orientation = same "
                    f"(got {self.orientation})"
                )
            if self.lookup_centre != "stored":
                raise ValueError(
                    f"[EventCache] symmetry = sofi requires lookup_centre = stored "
                    f"(got {self.lookup_centre})"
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
            if (
                self.symmetry == "sofi"
                and self.pbc[axis]
                and 2 * self.sofi_cut_radius >= width
            ):
                raise ValueError(
                    f"[EventCache] sofi_cut_radius {self.sofi_cut_radius} A is not "
                    f"below half the cell width {width:.3f} A along periodic axis {axis}"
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
        # Volume-level SOFI state (populated only when `symmetry = sofi`)
        self._atom_sofi_ops: dict[int, np.ndarray] = {}
        self._sofi_calls: int = 0
        self._sofi_group_sizes: list[int] = []
        self._sofi_point_groups: list[str] = []
        self._sofi_time_s: float = 0.0
        self._sofi_refusals: Counter = Counter()
        self.last_sofi_refusals: dict[str, int] = {}

    def __len__(self) -> int:
        """Return the number of stored entries."""
        return sum(len(entries) for entries in self.entries.values())

    def sphere(
        self, positions: np.ndarray, types: np.ndarray, central_atom: int
    ) -> Sphere:
        """Return the atoms around a move atom, relative to it.

        With `centre = move_atom` these are the atoms within `radius` of the
        move atom (within `rcut` plus `RCUT_SLACK` if that is larger, so an
        atom at exactly `rcut` is held). With `centre = midpoint`
        they are the atoms within twice that: an event's sphere is cut from
        them around its centre, and an event whose sphere would reach further
        is not stored (:meth:`_own`).

        Parameters
        ----------
        positions : np.ndarray
            Full-system positions at the initial minimum, (N, 3).
        types : np.ndarray
            Atom types, (N,).
        central_atom : int
            The event's move atom.

        Returns
        -------
        Sphere
            Empty and not `finite` when any full-system position or
            minimum-image distance is not finite: a NaN or inf atom could be
            anywhere, so it is neither left out nor kept.

        """
        if not _finite(positions):
            return self._not_finite_sphere(types)
        relative, distances = minimum_image(
            positions - positions[central_atom], self.cell, self.pbc
        )
        if not _finite(relative, distances):
            return self._not_finite_sphere(types)
        inside = np.flatnonzero(distances < self.reach)
        return Sphere(
            indices=inside,
            positions=relative[inside],
            species=np.asarray(types)[inside],
            central_atom=int(central_atom),
        )

    @staticmethod
    def _not_finite_sphere(types: np.ndarray) -> Sphere:
        """Return the empty sphere of a system with a position that is not finite."""
        return Sphere(
            indices=np.empty(0, dtype=int),
            positions=np.empty((0, 3)),
            species=np.asarray(types)[:0],
            finite=False,
        )

    def event_centre(
        self, around: Sphere, neighbors: np.ndarray, final_displacements: np.ndarray
    ) -> Optional[np.ndarray]:
        """Return an event's centre relative to its move atom, (3,).

        Zero with `centre = move_atom`. With `centre = midpoint`: over the rcut
        atoms the mapped reference event moves by more than `saddle_disp_thr`,
        the mean of the points halfway along their final displacements,
        weighted by the length of the displacement. Each atom starts from its
        position at the current minimum.

        None if the centre is out of reach: a radius or more from the move
        atom, or set by an atom outside the atoms held around the site.

        Parameters
        ----------
        around : Sphere
            The atoms around the site (:meth:`sphere`).
        neighbors, final_displacements
            As for :meth:`lookup`.

        """
        if self.centre == "move_atom":
            return np.zeros(3)
        weights = np.linalg.norm(final_displacements, axis=1)
        moved = weights > self.saddle_disp_thr
        if not np.any(moved):
            return np.zeros(3)
        where = around.local(np.asarray(neighbors)[moved])
        if np.any(where < 0):
            return None
        centre = np.average(
            around.positions[where] + 0.5 * final_displacements[moved],
            axis=0,
            weights=weights[moved],
        )
        return centre if np.linalg.norm(centre) < self.radius else None

    def _cut(self, around: Sphere, centre: np.ndarray, radius: float) -> Sphere:
        """Return the atoms of `around` within `radius` of `centre`.

        `centre` is relative to the move atom, and so are the positions
        returned. With `centre = move_atom`, `around` is that sphere already.
        """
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
        """Return a site's own sphere for an event, its field, centre and radius.

        The centre is :meth:`event_centre`. The radius is `radius`, raised to
        `rcut` plus the centre's distance from the move atom plus `RCUT_SLACK`
        when that is larger, so no rcut atom is outside the sphere, one at
        exactly `rcut` included. None if the centre is
        out of reach, or the sphere would reach past the atoms held around the
        site or across half the cell.
        """
        centre = self.event_centre(around, neighbors, final_displacements)
        if centre is None:
            return None
        offset = float(np.linalg.norm(centre))
        radius = max(self.radius, self.rcut + offset + RCUT_SLACK)
        if radius + offset > self.reach or 2 * radius >= self.narrowest:
            return None
        sphere = self._cut(around, centre, radius)
        field = self.final_field(sphere, neighbors, final_displacements)
        return sphere, field, centre, radius

    def final_field(
        self, sphere: Sphere, neighbors: np.ndarray, final_displacements: np.ndarray
    ) -> Optional[np.ndarray]:
        """Spread the rcut atoms' final displacements over the sphere.

        Returns None if an rcut atom the final positions move lies outside it.
        """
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
        """Pair an entry's atoms with the sphere's; return the pairing or None.

        A pairing exists when every stored atom has a current atom of the same
        species within `position_tol` (after the translation that brings the
        move atoms together), no current atom is left unpaired, and no component
        of the final displacements differs by more than `COPY_ATOL`.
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
        """Return the site atoms that could pair with the entry's lead atom.

        Its species, a distance from the centre less than `position_tol` from
        the lead's (a hit pairs it closer than that), and a final
        displacement whose length is within sqrt(3) `COPY_ATOL` of the lead's.
        """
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
        leads: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return the starting turns one seed gives at a site, (k, 3, 3).

        Each pair of site atoms with the species of the seed's atoms, their
        distances from the centre less than `position_tol` from theirs (so
        never the centre itself), their distance apart within twice it, and
        the second far
        enough off the line through the centre and the first, gives a
        rotation and its mirror image. A turn is a (3, 3) orthogonal matrix
        applied to row vectors: site = entry @ turn. A turn is dropped unless
        it carries the entry's lead atom near a site atom of its species
        whose final displacement is, component by component, within
        `COPY_ATOL` and the seed's `angle` of the turned lead displacement:
        a hit within `angle` of the starting turn has such an atom.
        `leads` is :meth:`_leads`, if the caller has it.
        """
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
        if leads is None:
            leads = self._leads(entry, sphere, field)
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

    def _refit(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        pairing: np.ndarray,
        start: np.ndarray,
    ) -> np.ndarray:
        """Re-fit a turn over the paired positions and final displacements.

        The least-squares turn (Kabsch) of the stacked positions and final
        displacements, the latter weighted by `position_tol` / `COPY_ATOL`: an
        error at either tolerance weighs the same. The fit keeps the starting
        turn's hand, a rotation or a mirror image: each pair of site atoms
        gives both, so a hand the positions leave open (a flat sphere) is
        settled by the final displacements, not by rounding or noise.
        """
        weight = (self.position_tol / COPY_ATOL) ** 2
        overlap = entry.positions.T @ sphere.positions[pairing] + weight * (
            entry.final_displacements.T @ field[pairing]
        )
        return _handed_fit(overlap[None], np.sign(np.linalg.det(start))[None])[0]

    def _nearest(
        self, entry: Entry, sphere: Sphere, turn: np.ndarray, bound: float
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Pair each turned stored atom with the nearest site atom within `bound`.

        Returns the distances and the pairing, or None unless every stored
        atom has a site atom of its species and no site atom is taken twice.
        """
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

    def _solution(
        self,
        entry: Entry,
        turn: np.ndarray,
        pairing: np.ndarray,
        errors: tuple,
        turned: bool = True,
        prefix: Optional[np.ndarray] = None,
    ) -> Solution:
        """Return a hit (`errors`: position, final displacement)."""
        if prefix is None:
            prefix = _prefixes(turn[None], *np.array(errors)[:, None])[0]
        return Solution(
            turn=turn,
            pairing=pairing,
            position_error=float(errors[0]),
            field_error=float(errors[1]),
            entry=entry,
            prefix=tuple(prefix.tolist()),
            turned=turned,
        )

    def _unturned(
        self, entry: Entry, sphere: Sphere, field: np.ndarray, pairing: np.ndarray
    ) -> Solution:
        """Return the entry as it stands as a hit (`orientation = any`)."""
        errors = (
            np.linalg.norm(entry.positions - sphere.positions[pairing], axis=1).max(),
            np.abs(entry.final_displacements - field[pairing]).max(),
        )
        return self._solution(entry, np.eye(3), pairing, errors, turned=False)

    def _minimax(
        self,
        points: np.ndarray,
        pushes: np.ndarray,
        targets: np.ndarray,
        pulls: np.ndarray,
        hand: float,
        start: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Return a turn of the given hand within the tolerances, or None.

        The turn makes the largest error least, by linear programs: about the
        current turn, each distance of `points` from `targets` (over
        `position_tol`, to first order) and each component difference of
        `pushes` from `pulls` (over `COPY_ATOL`) is linear in a small
        rotation, and the rotation within a trust region that makes the
        largest least is taken if it lowers the largest exact error; if not,
        the region shrinks. It stops at the first turn that is a hit, or after
        MINIMAX_STEPS programs. Rows that cannot reach the largest within the
        region are left out, and the rest are sorted by value, so the order
        of the atoms matters only where rows tie to 1e-12. Starts from
        `start`, or the least-squares fit of the positions with the final
        displacements.
        """
        tol = self.position_tol
        if start is None:
            overlap = points.T @ targets + (tol / COPY_ATOL) ** 2 * (pushes.T @ pulls)
            start = _handed_fit(overlap[None], np.array([hand]))[0]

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
        """Return, per pairing, whether no turn of its hand is within the tolerances.

        Under a hit every distance over `position_tol` is below 1, and every
        final-displacement difference, over sqrt(3) `COPY_ATOL`, at most 1;
        so is any weighted mean of their squares (weights summing to one),
        and so the least of that mean over the turns, which the weighted
        least-squares fit gives. Lawson's re-weighting (each weight times its
        term) over CERTIFY_STEPS fits looks for a mean above 1. `points` and
        `pushes` are (n, 3); `targets` and `pulls` (g, n, 3); `hands` (g,).
        """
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

    def _floors(
        self, entry: Entry, sphere: Sphere, field: np.ndarray, found: Candidates
    ) -> Floors:
        """Return the lower bounds on the prefixes of the groups' hits (:class:`Floors`)."""
        inner = entry.turns.inner
        return Floors(
            entry.positions[inner],
            entry.final_displacements[inner],
            sphere.positions[found.pairs],
            field[found.pairs],
            found.hands,
            found.fits,
            entry.turns.stiffness,
            self.position_tol,
        )

    def _inner(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        starts: np.ndarray,
        bounds: np.ndarray,
    ) -> Optional[Candidates]:
        """Check starting turns on the entry's inner atoms (`Turns.inner`).

        Each starting turn pairs the inner atoms with the nearest site atoms
        within its bound; the starting turns that give the same pairing and
        hand form a group, whose fits are the same. Candidates: the starting
        turns, each group's least-squares fits of the positions alone and of
        the positions with the final displacements, and its minimax fit
        (:meth:`_minimax`) when none of those passes and the group is not
        shown to have no hit (:meth:`_infeasible`).

        Returns None, or the candidates that pair the inner atoms within
        `position_tol` and `COPY_ATOL`, with their groups' pairings, bounds,
        hands and fits (:class:`Candidates`).
        """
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
        open_groups = np.flatnonzero(open_groups)
        if len(open_groups):
            open_groups = open_groups[
                ~self._infeasible(
                    points,
                    pushes,
                    targets[open_groups],
                    pulls[open_groups],
                    group_hands[open_groups],
                )
            ]
        extra = [
            (group, turn)
            for group in open_groups
            if (
                turn := self._minimax(
                    points,
                    pushes,
                    targets[group],
                    pulls[group],
                    group_hands[group],
                    combined[group],
                )
            )
            is not None
        ]
        if extra:
            groups = np.array([group for group, _ in extra])
            more = np.array([turn for _, turn in extra])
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
        )

    def _accept(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        pairings: np.ndarray,
        turns: np.ndarray,
        owners: np.ndarray,
        hands: np.ndarray,
    ) -> tuple[list[Solution], np.ndarray, np.ndarray]:
        """Check turns on whole-sphere pairings; return the best hits.

        `pairings` (h, n) pair every stored atom; `turns` (t, 3, 3) are
        checked on the pairing `owners` (t,) gives, together with each
        pairing's least-squares fits (of the positions alone, and of the
        positions with the final displacements, :meth:`_refit`), which keep
        its hand `hands` (h,). A turn is a hit when every pair is closer than
        `position_tol` and no component of the final displacements differs
        by more than `COPY_ATOL`. A pairing with no hit gets a minimax fit
        (:meth:`_minimax`), unless it is shown to have none
        (:meth:`_infeasible`).

        Returns the hits with the smallest prefix (:func:`_prefixes`), whether
        each pairing has a hit (h,), and the fits of the positions with the
        final displacements (h, 3, 3).
        """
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
        open_groups = np.flatnonzero(~found)
        if len(open_groups):
            open_groups = open_groups[
                ~self._infeasible(
                    entry.positions,
                    entry.final_displacements,
                    targets[open_groups],
                    pulls[open_groups],
                    hands[open_groups],
                )
            ]
        rescued = [
            (group, turn)
            for group in open_groups
            if (
                turn := self._minimax(
                    entry.positions,
                    entry.final_displacements,
                    targets[group],
                    pulls[group],
                    hands[group],
                    combined[group],
                )
            )
            is not None
        ]
        if rescued:
            groups = np.array([group for group, _ in rescued])
            more = np.array([turn for _, turn in rescued])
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
            self._solution(
                entry, turns[i], pairings[owners[i]], (apart[i], off[i]), True, prefix
            )
            for i, prefix in zip(hits, prefixes, strict=True)
            if np.array_equal(prefix, least)
        ]
        return solutions, found, combined

    def _verify(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        found: Candidates,
        order: np.ndarray,
        groups: np.ndarray,
    ) -> list[Solution]:
        """Check some groups' candidate turns on the whole sphere.

        The inner atoms keep each group's pairing, so a candidate's errors
        there are its inner errors; the other atoms pair with the nearest
        site atoms within the group's bound under its first candidate in
        `order`. A group with no hit (:meth:`_accept`) is paired again within
        `position_tol` from its fit of the positions and final displacements
        and fitted once more, if the inner atoms keep their pairing (so the
        group's floors hold). Returns the best hits.
        """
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
            entry,
            sphere,
            field,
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
                entry,
                sphere,
                field,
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
        site_key: Optional[tuple] = None,
        unturned: Optional[Solution] = None,
    ) -> Optional[Solution]:
        """Return the hit of a rotated, mirrored or unturned entry, or None.

        `unturned` is the entry as it stands, if it pairs. Every seed's
        starting turns are checked on the inner atoms (:meth:`_inner`); the
        groups are taken in the order of their best candidate (its prefix,
        :attr:`Solution.prefix`, with the inner errors), and checked on the
        whole sphere (:meth:`_verify`): the first group, then the others
        together. A group is skipped when its floors (:class:`Floors`) put
        every hit it can give above the best hit so far, so the hit picked
        is the best of all the groups', a function of the geometry.
        `site_key` is the sphere's :func:`_radial_key`, if the caller has
        it.
        """
        best = unturned
        turns = entry.turns
        if turns is None or not turns.seeds:
            return best
        if best is not None and best.prefix[:2] == (0, 0):
            # No turn has smaller errors, and one with the same errors that
            # is no further from no turn is the unturned entry within the grids.
            return best
        if len(entry.species) != len(sphere.species):
            return best
        if site_key is None:
            site_key = _radial_key(sphere.positions, sphere.species)
        species, radii = turns.key
        if np.any(species != site_key[0]):
            return best
        # A hit pairs each atom closer than `position_tol`, as :meth:`_pair`
        if np.any(np.abs(radii - site_key[1]) >= self.position_tol):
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
                    floors = self._floors(entry, sphere, field, checked)
                groups = groups[~floors.above(best.prefix, groups)]
            if len(groups) == 0:
                continue
            for solution in self._verify(entry, sphere, field, checked, order, groups):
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
        """Pair an entry's atoms with a sphere cut around the site's own centre.

        As :meth:`_pair`, but the two spheres have different centres, so an
        atom near the surface of one may lie outside the other. An atom of
        either sphere may go unpaired if it lies within an edge band of its
        own sphere's surface. The band is `position_tol`, plus the distance
        between the two centres, plus the difference of the two radii: an atom
        deeper than that has its partner inside the other sphere whatever the
        offset between the centres. Centres more than `EDGE_CENTRE_LIMIT`
        apart do not pair, so the band stays thin. An unpaired atom counts as
        not moved on the other side: its final displacement may not exceed
        `COPY_ATOL`, and an unpaired atom the saddle displaces by more than
        `position_tol` refuses the pairing (below that, a hit leaves it at the
        minimum, as for an atom outside the sphere at the store).

        Returns the pairing, with -1 for the unpaired atoms of the entry.
        """
        if self.orientation != "same":
            raise NotImplementedError(f"[EventCache] orientation = {self.orientation}")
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
        if len(np.unique(partners)) != len(partners):
            return None
        if np.any(sphere.species[partners] != entry.species[found]):
            return None
        taken = np.zeros(len(sphere.species), dtype=bool)
        taken[partners] = True
        depth = radius - np.linalg.norm(sphere.positions - centre, axis=1)
        if np.any(~taken & (depth > band)):
            return None
        if np.any(
            np.abs(entry.final_displacements[found] - field[partners]) > COPY_ATOL
        ):
            return None
        if np.any(np.abs(entry.final_displacements[~found]) > COPY_ATOL):
            return None
        if np.any(np.abs(field[~taken]) > COPY_ATOL):
            return None
        lost = ~found[entry.saddle_atoms]
        if np.any(
            np.linalg.norm(entry.saddle_displacements[lost], axis=1) > self.position_tol
        ):
            return None
        return np.where(found, pairing, -1)

    def _field(
        self,
        sphere: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        memo: dict,
    ) -> Optional[np.ndarray]:
        """Return :meth:`final_field` of a sphere, kept in `memo` by the sphere."""
        if id(sphere) not in memo:
            memo[id(sphere)] = self.final_field(sphere, neighbors, final_displacements)
        return memo[id(sphere)]

    def _match(
        self,
        entry: Entry,
        around: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        memo: Optional[dict] = None,
    ) -> Optional[tuple[Sphere, np.ndarray]]:
        """Pair one entry with a site, unturned; return its sphere and the pairing.

        `lookup_centre = stored`: the site's sphere is cut around the entry's
        own centre with the entry's radius, and every atom must pair
        (:meth:`_pair`). `mapped`: it is the site's own sphere (:meth:`_own`),
        paired with the edge rule (:meth:`_pair_edge`). `memo` keeps the
        site's spheres and fields over the entries of one lookup.
        """
        memo = {} if memo is None else memo
        if self.lookup_centre == "mapped":
            if "own" not in memo:
                memo["own"] = self._own(around, neighbors, final_displacements)
            own = memo["own"]
            if own is None or own[1] is None:
                return None
            sphere, field, centre, radius = own
            pairing = self._pair_edge(entry, sphere, field, centre, radius)
        else:
            sphere = self._cut(around, entry.centre, entry.radius)
            field = self._field(sphere, neighbors, final_displacements, memo)
            if field is None:
                return None
            pairing = self._pair(entry, sphere, field)
        return None if pairing is None else (sphere, pairing)

    def set_volume_symmetry(
        self,
        positions: np.ndarray,
        types: list | np.ndarray,
        env_ids: Optional[Iterable[str]] = None,
        defect_atoms: Optional[np.ndarray] = None,
    ) -> list[Any]:
        """Compute and attach volume-level SOFI symmetries for the current state.

        No-op when ``symmetry == "none"``. When ``symmetry == "sofi"``, extracts
        connected defect clusters from non-``"crystal"`` entries in ``env_ids``
        (or explicit ``defect_atoms``), computes each cluster's point group via
        :func:`pykmc.symmetries.compute_volume_symmetries`, and indexes its
        orthogonal matrices by full-system atom index.

        Parameters
        ----------
        positions : np.ndarray
            Full-system atomic positions at the current minimum, (N, 3), A.
        types : list or np.ndarray
            Per-atom species labels, length N.
        env_ids : Iterable[str], optional
            Per-atom environment IDs from :class:`AtomicEnvironment`; atoms with
            ``id != "crystal"`` are treated as defect atoms.
        defect_atoms : np.ndarray, optional
            Explicit full-system indices of defect atoms (overrides ``env_ids``).

        Returns
        -------
        list[VolumeSymmetry]
            Computed volume symmetry records (empty when ``symmetry != "sofi"``
            or when refused before clustering).

        """
        if self.symmetry != "sofi":
            return []
        from .symmetries import compute_volume_symmetries

        self._atom_sofi_ops = {}
        call_refusals: Counter = Counter()
        self.last_sofi_refusals = {}

        if defect_atoms is not None:
            defects = np.asarray(defect_atoms, dtype=int)
        elif env_ids is not None:
            env_list = list(env_ids)
            defects = np.array(
                [i for i, eid in enumerate(env_list) if eid != "crystal"], dtype=int
            )
            if len(defects) == len(env_list) and len(env_list) > 0:
                self._sofi_refusals["all_atoms_noncrystal"] += 1
                self.last_sofi_refusals = {"all_atoms_noncrystal": 1}
                return []
        else:
            self._sofi_refusals["no_defect_atoms"] += 1
            self.last_sofi_refusals = {"no_defect_atoms": 1}
            return []

        if len(defects) == 0:
            self._sofi_refusals["no_defect_atoms"] += 1
            self.last_sofi_refusals = {"no_defect_atoms": 1}
            return []

        volumes = compute_volume_symmetries(
            positions,
            types,
            defects,
            self.cell,
            self.pbc,
            cut_radius=self.sofi_cut_radius,
            sym_thr=self.sofi_sym_thr,
        )
        for vol in volumes:
            if vol.elapsed_s > 0.0 or vol.refusal is None:
                self._sofi_calls += 1
                self._sofi_time_s += vol.elapsed_s
            if vol.refusal is not None:
                self._sofi_refusals[vol.refusal] += 1
                call_refusals[vol.refusal] += 1
                continue
            self._sofi_group_sizes.append(vol.n_sym)
            self._sofi_point_groups.append(vol.point_group)
            for atom in vol.cut_atoms:
                self._atom_sofi_ops[int(atom)] = vol.matrices
            for atom in vol.defect_atoms:
                self._atom_sofi_ops[int(atom)] = vol.matrices
        self.last_sofi_refusals = dict(call_refusals)
        return volumes

    def _ops_for_sphere(self, sphere: Sphere) -> np.ndarray:
        """Return the active SOFI matrices for ``sphere``'s own defect volume."""
        eye = np.eye(3, dtype=float)[None, :, :]
        if sphere.central_atom >= 0:
            return self._atom_sofi_ops.get(sphere.central_atom, eye)
        return eye

    def _canonical_sofi_op(
        self,
        positions: np.ndarray,
        field: np.ndarray,
        ops: np.ndarray,
    ) -> np.ndarray:
        """Pick a deterministic canonical SOFI matrix from ``ops`` for an entry."""
        if len(ops) <= 1:
            return np.eye(3, dtype=float)
        lengths = np.linalg.norm(field, axis=1)
        moved = np.flatnonzero(lengths > self.saddle_disp_thr)
        sel = moved if len(moved) > 0 else np.arange(len(positions))
        pos_sel = positions[sel]
        fld_sel = field[sel]
        eye = np.eye(3, dtype=float)
        best_key: Optional[tuple] = None
        best_op = eye
        for op in ops:
            rows = np.concatenate(
                [_grid(fld_sel @ op, KEY_GRID), _grid(pos_sel @ op, KEY_GRID)], axis=1
            )
            if len(rows):
                rows = rows[np.lexsort(rows.T[::-1])]
            key = (
                tuple(map(tuple, rows.tolist())),
                int(np.linalg.det(op) < 0),
                int(_grid(np.linalg.norm(op - eye), TURN_GRID)),
                tuple(_grid(op.ravel(), TURN_GRID).tolist()),
            )
            if best_key is None or key < best_key:
                best_key = key
                best_op = op
        return best_op

    def _pair_sofi(
        self,
        entry: Entry,
        around: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        memo: dict,
    ) -> Optional[tuple[Sphere, np.ndarray, Optional[np.ndarray]]]:
        """Match ``entry`` against ``around`` over the site's own volume SOFI group."""
        ops = self._ops_for_sphere(around)
        # Never mix op sets across clusters: only add the entry's single inverse
        # canonicalizer when absent, so a canonicalized entry still matches its
        # own original (unrotated) orientation if a later state falls back to C1.
        if entry.canon_op is not None:
            inv_canon = entry.canon_op.T
            if not any(np.max(np.abs(inv_canon - mat)) <= 1e-4 for mat in ops):
                ops = np.concatenate([ops, inv_canon[None, :, :]], axis=0)
        tol = self.position_tol
        eye = np.eye(3, dtype=float)

        # Fast check of unturned match first
        unturned_cut = self._cut(around, entry.centre, entry.radius)
        unturned_field = self._field(unturned_cut, neighbors, final_displacements, memo)
        solutions: list[tuple[Solution, Sphere]] = []
        if unturned_field is not None:
            pairing = self._pair(entry, unturned_cut, unturned_field)
            if pairing is not None:
                sol = self._unturned(entry, unturned_cut, unturned_field, pairing)
                if sol.prefix[:2] == (0, 0):
                    return unturned_cut, sol.pairing, None
                solutions.append((sol, unturned_cut))

        if len(ops) <= 1:
            if not solutions:
                return None
            best_sol, best_cut = solutions[0]
            return best_cut, best_sol.pairing, None

        # Pre-filter candidate ops by lead final displacement for move_atom centre
        candidate_ops = ops[1:]
        if self.centre == "move_atom":
            if unturned_field is None:
                return None
            if len(entry.species) != len(around.species):
                return None
            lengths = np.linalg.norm(entry.final_displacements, axis=1)
            lead_idx = int(np.argmax(lengths)) if len(lengths) else 0
            lead_len = float(lengths[lead_idx]) if len(lengths) else 0.0
            if lead_len > self.saddle_disp_thr:
                site_moved = np.flatnonzero(
                    np.linalg.norm(unturned_field, axis=1) > self.saddle_disp_thr
                )
                if len(site_moved) == 0:
                    return None
                margin = COPY_ATOL + max(
                    0.05,
                    self.sofi_sym_thr * lead_len / max(self.sofi_cut_radius, 1.0),
                )
                turned_leads = entry.final_displacements[lead_idx] @ candidate_ops
                diff = np.abs(
                    turned_leads[:, None, :] - unturned_field[site_moved][None, :, :]
                )
                keep = np.any(np.all(diff <= margin, axis=2), axis=1)
                candidate_ops = candidate_ops[keep]

        search_bound = max(tol, self.sofi_sym_thr)
        for op in candidate_ops:
            cut = self._cut(around, entry.centre @ op, entry.radius)
            if len(cut.species) != len(entry.species):
                continue
            field = self._field(cut, neighbors, final_displacements, memo)
            if field is None:
                continue
            turned_pos = entry.positions @ op
            distances, pairing = cut.tree.query(
                turned_pos, distance_upper_bound=search_bound
            )
            if not np.all(np.isfinite(distances)):
                continue
            if len(np.unique(pairing)) != len(pairing):
                continue
            if np.any(cut.species[pairing] != entry.species):
                continue

            use_op = op
            pos_err = float(distances.max())
            fld_err = float(
                np.abs(entry.final_displacements @ use_op - field[pairing]).max()
            )
            if not (pos_err < tol and fld_err <= COPY_ATOL):
                if search_bound <= tol:
                    continue
                fitted = self._refit(entry, cut, field, pairing, op)
                pos_err = float(
                    np.linalg.norm(
                        entry.positions @ fitted - cut.positions[pairing], axis=1
                    ).max()
                )
                fld_err = float(
                    np.abs(entry.final_displacements @ fitted - field[pairing]).max()
                )
                if not (pos_err < tol and fld_err <= COPY_ATOL):
                    continue
                use_op = fitted

            is_identity = bool(np.allclose(use_op, eye, atol=1e-6))
            sol = self._solution(
                entry,
                eye if is_identity else use_op,
                pairing,
                (pos_err, fld_err),
                turned=not is_identity,
            )
            solutions.append((sol, cut))

        if not solutions:
            return None
        best_sol, best_cut = min(solutions, key=lambda item: item[0])
        return (
            best_cut,
            best_sol.pairing,
            best_sol.turn if best_sol.turned else None,
        )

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
        """Return the first entry that pairs with the site, its sphere, pairing and turn.

        The site's sphere is the one the pairing indexes (:meth:`_match`):
        `around` itself with `centre = move_atom`. `own` is the site's own
        sphere if the caller has it (:meth:`_own`).

        The turn is None when the entry pairs as it stands. With `any`, an
        entry's unturned pairing competes with its turns (:meth:`_pair_turned`),
        except for an entry still held at its site (:meth:`release`): it pairs
        as it stands or not at all, and only for the `copy` it was stored as,
        so it serves only that copy; one stored with no `copy` (None) serves
        only callers that give none. Two copies of a reference event can
        differ by less than `COPY_ATOL` on the site, so the copy's index
        decides, not the final displacements.

        `skip` excludes the listed sources. `search_only` considers only
        entries stored from a search.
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
            if self.symmetry == "sofi" and entry.site is None:
                sofi_found = self._pair_sofi(
                    entry, around, neighbors, final_displacements, memo
                )
                if sofi_found is not None:
                    return entry, sofi_found[0], sofi_found[1], sofi_found[2]
                continue
            if self.orientation != "any" or entry.site is not None:
                found = self._match(entry, around, neighbors, final_displacements, memo)
                if found is not None:
                    return entry, found[0], found[1], None
                continue
            # `any` comes with `centre = move_atom` and `lookup_centre = stored`
            # only (`__init__`), so the site's sphere is `around` itself.
            field = self._field(around, neighbors, final_displacements, memo)
            if field is None:
                return None
            pairing = self._pair(entry, around, field)
            unturned = None
            if pairing is not None:
                unturned = self._unturned(entry, around, field, pairing)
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
        """Look up an event of `reference` at a site, before its refinement.

        Parameters
        ----------
        reference : int
            The reference row (`idx_ref`).
        sphere : Sphere
            The atoms around the site's move atom (:meth:`sphere`).
        neighbors : np.ndarray
            The site's rcut atoms, full-system indices.
        final_displacements : np.ndarray
            Their final positions less the reference's mapped initial
            positions, (len(neighbors), 3).
        copy : Optional[int]
            The symmetric copy of the reference event looked up (its index in
            the row's `sym_matrix`), or None. An entry held at its site
            (:meth:`release`) serves only the same `copy` (None only None).
            If the first match is a reverse entry and search is enabled, a
            matching search takes precedence. A held search must match this
            site and copy. A released search uses the ordinary geometry and
            final-displacement checks.
        saddle_displacements : Optional[np.ndarray]
            The copy's saddle positions less the reference's mapped initial
            positions, (len(neighbors), 3), or None. Only checked to be
            finite: an entry pairs on the minimum and the final displacements
            alone, so a hit would hide a copy whose saddle is NaN or inf.
        barrier : Optional[float]
            The reference row's barrier, eV, or None. Only checked to be
            finite: a hit serves the entry's own barrier, so it would hide a
            row whose barrier is NaN or inf. Such a lookup is refused and
            counted ``lookup_refused_barrier_not_finite``, not as a miss.
        frozen : Optional[np.ndarray]
            Full-system indices of the step's `[frozen_atoms]`, or None. A hit
            that would move one of them is refused and counted
            ``lookup_refused_frozen``, not as a hit or a miss.

        Returns
        -------
        Hit or None
            None when the reference row's barrier is not finite or the hit
            would move a frozen atom (refusals, counted as above), or a miss,
            also when a position, final displacement or saddle displacement
            is not finite, or the sphere is not `finite`.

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
            if self.symmetry == "sofi":
                self.counts["sofi_hits"] += 1
            else:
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
        """Store an event, unless it moves an atom outside the sphere.

        The sphere is the site's own (:meth:`_own`); an event whose centre or
        sphere is out of reach is not stored either (``not_stored_outside``).
        Inside the sphere, every atom the saddle displaces by more than
        `saddle_disp_thr` is kept. Outside it, an atom displaced by more than
        `position_tol` refuses the event; smaller displacements there are
        below what the cache resolves and are left out (``stored_outer_dropped``
        counts the entries that left some out). A hit leaves those atoms at the
        minimum. The largest displacement outside the sphere is kept for the
        step's counts. An event with a position, displacement or barrier that
        is not finite (NaN or inf), or with a sphere that is not `finite`, is
        refused (``not_stored_not_finite``, in the step's counts when not
        zero).

        An entry of another ``source`` than ``"refined"`` is counted under its
        own names (``search_stored``, ``reverse_not_stored_outside``, ...), so
        the counts of refined events keep their meaning, and it leaves the
        largest displacement alone (one refused for a value that is not
        finite: ``search_not_stored_not_finite``, ``reverse_not_stored_not_finite``
        or ``reverse_hit_not_stored_not_finite``, in the step's counts when not
        zero). A search's entry is held at ``sphere`` until :meth:`release`.
        A search can be stored alongside a matching reverse entry if there
        is room. While held, it serves its own site and copy. After release
        it serves wherever it pairs, ahead of the reverse entry, and later
        searches that pair with it count as duplicates.

        Parameters
        ----------
        reference, sphere, neighbors, final_displacements
            As for :meth:`lookup`.
        saddle_displacements : np.ndarray
            Full system, minimum-image displacement from the initial minimum
            to the refined saddle, (N, 3).
        barrier : float
            The forward barrier, eV (refined, a search's, or a reverse
            entry's).
        source : str
            Where the event came from (:class:`Entry`).
        copy : Optional[int]
            The symmetric copy the event is, as for :meth:`lookup`. A search's
            entry records it; while held, an offer is a duplicate of a held
            entry only with the same `copy` (None only None).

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
        entry_positions = own.positions.copy()
        entry_field = field
        entry_saddle = saddle_displacements[moved].copy()
        entry_centre = centre
        entry_canon_op: Optional[np.ndarray] = None
        if self.symmetry == "sofi":
            site_ops = self._ops_for_sphere(sphere)
            if source != "search" and len(site_ops) > 1:
                canon_op = self._canonical_sofi_op(
                    entry_positions, entry_field, site_ops
                )
                entry_positions = entry_positions @ canon_op
                entry_field = entry_field @ canon_op
                entry_saddle = entry_saddle @ canon_op
                entry_centre = entry_centre @ canon_op
                entry_canon_op = canon_op
        entry = Entry(
            num_reference_event=int(reference),
            positions=entry_positions,
            species=own.species.copy(),
            final_displacements=entry_field,
            saddle_atoms=local,
            saddle_displacements=entry_saddle,
            barrier=float(barrier),
            source=source,
            site=sphere if source == "search" else None,
            copy=copy if source == "search" else None,
            centre=entry_centre,
            radius=radius,
            canon_op=entry_canon_op,
            entry_id=next(self._entry_ids),
        )
        if self.orientation == "any":
            entry.turns = self._turns(entry)
            if not entry.turns.seeds:
                self.without_turns[int(reference)] += 1
        self.entries.setdefault(int(reference), []).append(entry)
        self.counts[f"{prefix}stored"] += 1

    def search_not_stored(self, reason: str) -> None:
        """Count an event search of the step that is not stored, by ``reason``.

        ``"centre"``: the active volume is on and the search was not centred
        on its move atom. ``"not_finite"``: its minima, saddle or barrier hold
        a NaN or inf, or so do the saddle displacements of the reference copy
        it found or that row's barrier (also counted by :meth:`store` for a
        value it is handed).
        ``"null"``: it moves no rcut atom of its site by more
        than `position_tol` between its two minima, so it is not an event (a
        refinement of such a row fails). ``"minimum"``: an atom of its initial minimum is
        further than `position_tol` from the step's minimum. ``"energy"``: its
        barrier is further from the reference row's than `refined_energy_thr`,
        so a hit would be refused. ``"unmatched"``: no reference row and copy
        refined at its move atom in this step has its final positions and
        saddle (a row above the refine threshold, a row carried by recycling,
        an event not in the table).

        With the counts of :meth:`store`, every successful search the
        step hands over (those left after the `[inactive_atoms]` filter) ends
        in exactly one count.
        """
        self.counts[f"search_not_stored_{reason}"] += 1

    def release(self) -> None:
        """Let the entries stored from this step's searches serve every site."""
        for entries in self.entries.values():
            for entry in entries:
                entry.site = None

    def reverse_not_stored(self, reason: str, source: str = "reverse") -> None:
        """Count an executed event whose reverse is not stored, by ``reason``.

        Its backward reference row was not identified: ``"no_row"`` (the row is
        not in the table), ``"no_match"`` (it does not lead back from the new
        minimum) or ``"ambiguous"`` (more than one of its copies does). Or:
        ``"energy"`` (the reverse barrier is further from the row's than
        `refined_energy_thr`, so a hit would be refused), ``"hit"`` (executed
        cache hit, C, with `reverse_from_hits` off), ``"recycled"`` (recycled
        refinement, RT), ``"unrefined"`` (unrefined row, F), or ``"basin"``
        (the step explored a basin, whichever event it executed in the end).
        A coordinate check that finds a NaN or inf in either system minimum,
        the executed saddle, or the backward row's minima counts
        ``"not_finite"`` under the eligible source (``"reverse"`` or
        ``"reverse_hit"``).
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
        """Count a cached event that failed endpoint validation; drop its entries.

        A row carrying its lookup source also increments `failed_cached_<source>`.
        The entries of its reference row go at once: the row is purged after
        the selection loop, and no entry may outlive it.

        `purged_collateral` counts removed entries other than the one that
        served the failed row. With no serving ID, all removals from that
        failure count separately as `purged_unattributed`.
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
        """Record an audited hit: its cached barrier and the fresh refinement's.

        ``refined`` is None when the audit refinement did not converge.
        ``source`` and ``turned`` describe the winning :class:`Hit`.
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

        With audit enabled and `orientation = any`, each successful audit also
        appears in `audit_records` as [atom, reference, error in eV, source, turned].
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
        for key in ("purged_collateral", "purged_unattributed"):
            if key in self.counts:
                info[key] = int(self.counts[key])
        if self.orientation == "any":
            # Hits that needed a turn. Not a `same` run's misses: that run
            # stores the turned copies this one refuses as duplicates.
            info["turned_hits"] = int(self.counts["turned_hits"])
            # Entries now in the store that get no turns (no seeds: no two
            # atoms out of line with the centre): served as they stand only.
            info["entries_without_turns"] = sum(self.without_turns.values())
        if self.symmetry == "sofi":
            info["sofi_hits"] = int(self.counts["sofi_hits"])
            info["sofi_calls"] = int(self._sofi_calls)
            info["sofi_group_sizes"] = list(self._sofi_group_sizes)
            info["sofi_point_groups"] = list(self._sofi_point_groups)
            info["sofi_time_ms"] = round(self._sofi_time_s * 1000.0, 3)
            if self._sofi_refusals:
                info["sofi_refusals"] = dict(self._sofi_refusals)
            self._sofi_calls = 0
            self._sofi_group_sizes = []
            self._sofi_point_groups = []
            self._sofi_time_s = 0.0
            self._sofi_refusals = Counter()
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
        if self.search:
            # `hits` and the audit lists above cover every source; these are
            # the search entries' share.
            info.update(
                {
                    key: int(self.counts[key])
                    for key in SEARCH_KEYS
                    if key not in WHEN_NONZERO
                }
            )
            for key in WHEN_NONZERO:
                if key in SEARCH_KEYS and self.counts[key]:
                    # Searches refused for a NaN or inf value
                    info[key] = int(self.counts[key])
            errors = [row.error for row in self.audit_errors if row.source == "search"]
            if errors:
                info["worst_search_audit_error"] = max(errors)
                info["search_audit_errors"] = [round(e, 7) for e in errors]
        if self.reverse:
            # `hits` and the audit lists above cover every source; these are
            # the reverse entries' share.
            info.update({key: int(self.counts[key]) for key in REVERSE_KEYS})
            errors = [row.error for row in self.audit_errors if row.source == "reverse"]
            if errors:
                info["worst_reverse_audit_error"] = max(errors)
                info["reverse_audit_errors"] = [round(e, 7) for e in errors]
        if self.reverse_from_hits:
            info.update({key: int(self.counts[key]) for key in REVERSE_HIT_KEYS})
            errors = [
                row.error for row in self.audit_errors if row.source == "reverse_hit"
            ]
            if errors:
                info["worst_reverse_hit_audit_error"] = max(errors)
                info["reverse_hit_audit_errors"] = [round(e, 7) for e in errors]
        self.counts.clear()
        self.audit_errors = []
        return info
