"""Cache of refined events, keyed by the atoms around them (`[EventCache]`).

When a refinement converges an event at a site, the cache keeps the species
and positions of every atom within `radius` of the event's centre, relative to
the centre, with the saddle displacements and the barrier. Before a later
refinement of the same reference event is submitted, the cache is asked for an
entry whose atoms pair one to one with the atoms around the new site. On a hit
the event goes into the active table with the cached saddle and barrier, and no
refinement runs.

The entries live in memory for one run. The centre (`move_atom`: the move atom
at the initial minimum) and the orientation (`same`: translation and periodic
wrap only, or `any`: rotated and mirrored copies as well) are the matcher's
arguments; another centre raises ``NotImplementedError``.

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
displacements, and, when those miss by a little, a minimax fit (Lawson's
re-weighting). A candidate that pairs the inner atoms within `position_tol`
and their final displacements within `COPY_ATOL` is checked on the whole
sphere, with the least-squares fits over the whole sphere as further
candidates. A turn is a hit under the conditions of an unturned one, and
the unturned entry is a candidate too.

Of all the hits, one is picked by a key that is a function of the geometry
only, never of the order of the atoms: the largest position error, then the
largest final-displacement component error (both rounded to `ERROR_GRID`),
rotations before mirrors, the turn's distance from no turn, the turned
saddle (the moved atoms' turned positions and turned saddle displacements,
rounded to `KEY_GRID` and sorted), then the turn (rounded to `TURN_GRID`).
The candidates are checked on the whole sphere in the order of their
errors on the inner atoms (then hand and distance from no turn), which the
inner atoms keep on the whole sphere, and the search stops once the best
hit is ahead of every unchecked candidate on those; the least-squares fits
over the whole sphere come only with the candidates checked. An unturned
pairing whose errors round to zero is picked at once, as no turn can beat
it. Every step depends on the geometry only, so the pick does too; a value
within rounding of half a grid step can still round either way.

The saddle displacements of a hit are the stored ones turned by it. An entry
with no two atoms out of line with the centre has no seeds and gets no turns;
the step record counts those entries (`entries_without_turns`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from typing import Iterable, Optional

import ase.geometry
import numpy as np
from scipy.spatial import cKDTree

from .config import EventCacheConfig

# Two copies of one reference event are the same copy when no component of
# their final displacements differs by more than this, in A: the tolerance
# `pykmc.symmetries.unique_symmetries` tells copies apart with.
COPY_ATOL = 1e-2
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
# The minimax fit is tried when the least-squares candidates miss the inner
# atoms by less than LAWSON_REACH times the tolerances, for up to LAWSON_STEPS
# re-weightings.
LAWSON_REACH = 1.5
LAWSON_STEPS = 8
# The grids the pick rounds to: errors and the saddle in A, the turn bare.
ERROR_GRID = 1e-4
KEY_GRID = 1e-4
TURN_GRID = 1e-6


def _grid(values: np.ndarray, step: float) -> np.ndarray:
    """Round `values` to the nearest multiple of `step`, as integer multiples."""
    return np.rint(np.asarray(values, dtype=float) / step).astype(np.int64)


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

    """

    key: tuple
    seeds: list
    lead: int
    reach: float
    inner: np.ndarray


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


@dataclass
class Sphere:
    """The atoms within the cache radius of a centre, at the current minimum.

    Attributes
    ----------
    indices : np.ndarray
        Full-system indices, increasing.
    positions : np.ndarray
        Minimum-image positions relative to the centre, (n, 3).
    species : np.ndarray
        Atom types, (n,).

    """

    indices: np.ndarray
    positions: np.ndarray
    species: np.ndarray
    _tree: Optional[cKDTree] = None
    _radii: Optional[np.ndarray] = None

    @property
    def tree(self) -> cKDTree:
        """A k-d tree of `positions`, built on first use."""
        if self._tree is None:
            self._tree = cKDTree(self.positions)
        return self._tree

    @property
    def radii(self) -> np.ndarray:
        """The distances from the centre, computed on first use."""
        if self._radii is None:
            self._radii = np.linalg.norm(self.positions, axis=1)
        return self._radii

    def local(self, atoms: np.ndarray) -> np.ndarray:
        """Return the sphere positions of full-system `atoms`, -1 for those outside."""
        atoms = np.asarray(atoms, dtype=int)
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
        The refined forward barrier, eV.
    turns : Turns or None
        What its turns need, with `orientation = any`.

    """

    num_reference_event: int
    positions: np.ndarray
    species: np.ndarray
    final_displacements: np.ndarray
    saddle_atoms: np.ndarray
    saddle_displacements: np.ndarray
    barrier: float
    turns: Optional[Turns] = None


@dataclass
class Hit:
    """A cached event mapped onto a site.

    Attributes
    ----------
    barrier : float
        The cached forward barrier, eV.
    atoms : np.ndarray
        Full-system indices of the atoms the saddle displaces.
    displacements : np.ndarray
        Their displacement from the current minimum to the saddle, (k, 3).

    """

    barrier: float
    atoms: np.ndarray
    displacements: np.ndarray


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

    Raises
    ------
    ValueError
        If the sphere is wider than half the cell along a periodic axis, so an
        atom could pair with two of its images.

    """

    def __init__(
        self,
        config: EventCacheConfig,
        saddle_disp_thr: float,
        cell: np.ndarray,
        pbc: np.ndarray,
    ) -> None:
        self.radius = config.radius
        self.position_tol = config.position_tol
        self.centre = config.centre
        self.orientation = config.orientation
        self.audit = config.audit
        self.max_entries = config.max_entries
        self.saddle_disp_thr = saddle_disp_thr
        self.cell = np.asarray(cell, dtype=float)
        self.pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,)).copy()
        volume = abs(np.linalg.det(self.cell))
        for axis in range(3):
            width = volume / np.linalg.norm(
                np.cross(self.cell[(axis + 1) % 3], self.cell[(axis + 2) % 3])
            )
            if self.pbc[axis] and 2 * self.radius >= width:
                raise ValueError(
                    f"[EventCache] radius {self.radius} A is not below half the cell "
                    f"width {width:.3f} A along periodic axis {axis}"
                )
        self.entries: dict[int, list[Entry]] = {}
        # Per reference row, the entries that get no turns (`orientation = any`)
        self.without_turns: Counter = Counter()
        self.counts: Counter = Counter()
        self.audit_errors: list[tuple[int, int, float]] = []
        # Largest saddle displacement of an atom outside the sphere, this step
        self.largest_outside = 0.0

    def __len__(self) -> int:
        """Return the number of stored entries."""
        return sum(len(entries) for entries in self.entries.values())

    def sphere(
        self, positions: np.ndarray, types: np.ndarray, central_atom: int
    ) -> Sphere:
        """Return the atoms within `radius` of an event's centre.

        Parameters
        ----------
        positions : np.ndarray
            Full-system positions at the initial minimum, (N, 3).
        types : np.ndarray
            Atom types, (N,).
        central_atom : int
            The event's move atom.

        """
        if self.centre != "move_atom":
            raise NotImplementedError(f"[EventCache] centre = {self.centre}")
        relative, distances = ase.geometry.find_mic(
            positions - positions[central_atom], self.cell, pbc=self.pbc
        )
        inside = np.flatnonzero(distances < self.radius)
        return Sphere(
            indices=inside,
            positions=relative[inside],
            species=np.asarray(types)[inside],
        )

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
        centres together), no current atom is left unpaired, and no component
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
        return Turns(
            key=_radial_key(entry.positions, entry.species),
            seeds=_seeds(entry.positions, entry.species, self.position_tol),
            lead=int(_ordered_first((-np.round(lengths, 9),), entry.positions)[0]),
            reach=float(radii.max()),
            inner=np.flatnonzero((radii <= cut) | (lengths > self.saddle_disp_thr)),
        )

    def _leads(self, entry: Entry, sphere: Sphere, field: np.ndarray) -> np.ndarray:
        """Return the site atoms that could pair with the entry's lead atom.

        Its species, its distance from the centre within `position_tol`, and a
        final displacement whose length is within sqrt(3) `COPY_ATOL` of the
        lead's.
        """
        lead = entry.turns.lead
        length = np.linalg.norm(entry.final_displacements[lead])
        return np.flatnonzero(
            (sphere.species == entry.species[lead])
            & (
                np.abs(sphere.radii - np.linalg.norm(entry.positions[lead]))
                <= self.position_tol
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
        distances from the centre within `position_tol` (so never the centre
        itself), their distance apart within twice it, and the second far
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
                    & (np.abs(sphere.radii - radius) <= tol)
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
    ) -> Optional[np.ndarray]:
        """Return a turn of the given hand within the tolerances, or None.

        Lawson's algorithm: the least-squares fit of `points` onto `targets`
        and `pushes` onto `pulls`, each residual over its tolerance, with
        each weight multiplied by its residual after every fit. The fits tend
        to the turn with the smallest largest residual, which the plain least
        squares of :meth:`_inner` can miss.
        """
        tol = self.position_tol
        weights = np.ones((2, len(points)))
        for _ in range(LAWSON_STEPS):
            overlap = (points * weights[0][:, None]).T @ targets / tol**2
            overlap += (pushes * weights[1][:, None]).T @ pulls / COPY_ATOL**2
            turn = _handed_fit(overlap[None], np.array([hand]))[0]
            apart = np.linalg.norm(points @ turn - targets, axis=1)
            off = pushes @ turn - pulls
            if apart.max() < tol and np.abs(off).max() <= COPY_ATOL:
                return turn
            weights *= np.stack([apart / tol, np.linalg.norm(off, axis=1) / COPY_ATOL])
            total = weights.sum()
            if total == 0.0:
                return None
            weights /= total
        return None

    def _inner(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        starts: np.ndarray,
        bounds: np.ndarray,
    ) -> Optional[tuple]:
        """Check starting turns on the entry's inner atoms (`Turns.inner`).

        Each starting turn pairs the inner atoms with the nearest site atoms
        within its bound; the starting turns that give the same pairing and
        hand form a group, whose fits are the same. Candidates: the starting
        turns, each group's least-squares fits of the positions alone and of
        the positions with the final displacements, and its minimax fit
        (:meth:`_minimax`) when none of those passes but one misses by less
        than LAWSON_REACH times the tolerances.

        Returns None, or the candidates that pair the inner atoms within
        `position_tol` and `COPY_ATOL`: their turns (c, 3, 3), groups (c,) and
        inner position and final-displacement errors (c,), (c,), with each
        group's inner pairing (g, m) and bound (g,).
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
        turns = np.concatenate(
            [
                starts,
                _handed_fit(overlap, group_hands),
                _handed_fit(
                    overlap + weight * np.einsum("ma,gmb->gab", pushes, pulls),
                    group_hands,
                ),
            ]
        )
        owners = np.concatenate([owner, np.arange(len(first)), np.arange(len(first))])

        def errors(turns: np.ndarray, owners: np.ndarray) -> tuple:
            apart = np.linalg.norm(points @ turns - targets[owners], axis=2)
            off = np.abs(pushes @ turns - pulls[owners])
            return apart.max(axis=1), off.max(axis=(1, 2))

        position_errors, field_errors = errors(turns, owners)
        passed = (position_errors < tol) & (field_errors <= COPY_ATOL)
        missed = np.full(len(first), np.inf)
        np.minimum.at(
            missed, owners, np.maximum(position_errors / tol, field_errors / COPY_ATOL)
        )
        missed[owners[passed]] = np.inf
        extra = [
            (group, turn)
            for group in np.flatnonzero(missed < LAWSON_REACH)
            if (
                turn := self._minimax(
                    points, pushes, targets[group], pulls[group], group_hands[group]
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
        return turns, owners, position_errors, field_errors, group_pairs, widest

    def _accept(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        pairing: np.ndarray,
        turns: np.ndarray,
        hand: float,
    ) -> list[Solution]:
        """Return the best hits among `turns` and the least-squares fits on a pairing.

        The fits (of the positions alone, and of the positions with the final
        displacements, :meth:`_refit`) keep the given hand. A turn is a hit
        when every pair is closer than `position_tol` and no component of the
        final displacements differs by more than `COPY_ATOL`. Of the hits,
        those with the smallest prefix (:func:`_prefixes`) are returned.
        """
        targets, pulls = sphere.positions[pairing], field[pairing]
        overlap = entry.positions.T @ targets
        weight = (self.position_tol / COPY_ATOL) ** 2
        fits = _handed_fit(
            np.stack(
                [overlap, overlap + weight * (entry.final_displacements.T @ pulls)]
            ),
            np.array([hand, hand]),
        )
        turns = np.concatenate([turns, fits])
        apart = np.sqrt(
            np.square(entry.positions @ turns - targets).sum(axis=2).max(axis=1)
        )
        # Atoms with no final displacement on either side add no error
        moving = np.flatnonzero(
            np.any(entry.final_displacements != 0.0, axis=1)
            | np.any(pulls != 0.0, axis=1)
        )
        off = np.zeros(len(turns))
        if len(moving):
            off = np.abs(entry.final_displacements[moving] @ turns - pulls[moving]).max(
                axis=(1, 2)
            )
        hits = np.flatnonzero((apart < self.position_tol) & (off <= COPY_ATOL))
        if len(hits) == 0:
            return []
        # Only the hits with the smallest prefix can be picked
        prefixes = _prefixes(turns[hits], apart[hits], off[hits])
        least = prefixes[np.lexsort(prefixes.T[::-1])[0]]
        return [
            self._solution(entry, turns[i], pairing, (apart[i], off[i]), True, prefix)
            for i, prefix in zip(hits, prefixes, strict=True)
            if np.array_equal(prefix, least)
        ]

    def _verify(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        turns: np.ndarray,
        pairs: np.ndarray,
        bound: float,
    ) -> list[Solution]:
        """Check one group's candidate turns on the whole sphere.

        The inner atoms keep the group's pairing `pairs`, so a candidate's
        errors there are its inner errors; the other atoms pair with the
        nearest site atoms within `bound` under the first of `turns`. If no
        turn passes (:meth:`_accept`), the entry is paired again within
        `position_tol` from the fit of the positions and final displacements,
        and fitted once more.
        """
        inner = entry.turns.inner
        outer = np.ones(len(entry.species), dtype=bool)
        outer[inner] = False
        pairing = np.empty(len(entry.species), dtype=int)
        pairing[inner] = pairs
        if np.any(outer):
            distances, found = sphere.tree.query(
                entry.positions[outer] @ turns[0], distance_upper_bound=bound
            )
            if not np.all(np.isfinite(distances)):
                return []
            pairing[outer] = found
        if np.bincount(pairing, minlength=len(sphere.species)).max() > 1:
            return []
        if np.any(sphere.species[pairing] != entry.species):
            return []
        hand = float(np.sign(np.linalg.det(turns[0])))
        solutions = self._accept(entry, sphere, field, pairing, turns, hand)
        if solutions:
            return solutions
        turn = self._refit(entry, sphere, field, pairing, turns[0])
        repaired = self._nearest(entry, sphere, turn, self.position_tol)
        if repaired is None or np.array_equal(repaired[1], pairing):
            return []
        return self._accept(entry, sphere, field, repaired[1], turn[None], hand)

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
        candidates are taken in the order of their prefix (:attr:`Solution.prefix`)
        with the inner errors, which no hit of theirs can beat, as the inner
        atoms keep their pairing on the whole sphere. Each candidate's group
        is checked on the whole sphere (:meth:`_verify`) until the best hit's
        prefix is below the next candidate's. The order is a function of the
        geometry, so the hit picked is too. `site_key` is the sphere's
        :func:`_radial_key`, if the caller has it.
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
        candidates, owners, position_errors, field_errors, pairs, widest = checked
        flat = candidates.reshape(-1, 9)
        prefixes = _prefixes(candidates, position_errors, field_errors)
        order = np.lexsort(
            (*flat.T[::-1], *_grid(flat, TURN_GRID).T[::-1], *prefixes.T[::-1])
        )
        checked_groups = np.zeros(len(widest), dtype=bool)
        for i in order:
            if best is not None and best.prefix < tuple(prefixes[i].tolist()):
                break
            group = owners[i]
            if checked_groups[group]:
                continue
            checked_groups[group] = True
            mine = order[owners[order] == group]
            for solution in self._verify(
                entry, sphere, field, candidates[mine], pairs[group], widest[group]
            ):
                if best is None or solution < best:
                    best = solution
        return best

    def _find(
        self, reference: int, sphere: Sphere, field: np.ndarray
    ) -> Optional[tuple[Entry, np.ndarray, Optional[np.ndarray]]]:
        """Return the first entry that pairs with the site, its pairing and its turn.

        The turn is None when the entry pairs as it stands. With `any`, an
        entry's unturned pairing competes with its turns (:meth:`_pair_turned`).
        """
        site_key = None
        for entry in self.entries.get(reference, []):
            pairing = self._pair(entry, sphere, field)
            if self.orientation != "any":
                if pairing is not None:
                    return entry, pairing, None
                continue
            unturned = None
            if pairing is not None:
                unturned = self._unturned(entry, sphere, field, pairing)
            if site_key is None:
                site_key = _radial_key(sphere.positions, sphere.species)
            best = self._pair_turned(entry, sphere, field, site_key, unturned)
            if best is not None:
                return entry, best.pairing, best.turn if best.turned else None
        return None

    def lookup(
        self,
        reference: int,
        sphere: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
    ) -> Optional[Hit]:
        """Look up an event of `reference` at a site, before its refinement.

        Parameters
        ----------
        reference : int
            The reference row (`idx_ref`).
        sphere : Sphere
            The atoms around the site (:meth:`sphere`).
        neighbors : np.ndarray
            The site's rcut atoms, full-system indices.
        final_displacements : np.ndarray
            Their final positions less the reference's mapped initial
            positions, (len(neighbors), 3).

        Returns
        -------
        Hit or None

        """
        field = self.final_field(sphere, neighbors, final_displacements)
        found = None if field is None else self._find(reference, sphere, field)
        if found is None:
            self.counts["misses"] += 1
            return None
        self.counts["hits"] += 1
        entry, pairing, turn = found
        displacements = entry.saddle_displacements.copy()
        if turn is not None:
            self.counts["turned_hits"] += 1
            displacements = displacements @ turn
        return Hit(
            barrier=entry.barrier,
            atoms=sphere.indices[pairing[entry.saddle_atoms]],
            displacements=displacements,
        )

    def store(
        self,
        reference: int,
        sphere: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        saddle_displacements: np.ndarray,
        barrier: float,
    ) -> None:
        """Store a refined event, unless it moves an atom outside the sphere.

        Inside the sphere, every atom the saddle displaces by more than
        `saddle_disp_thr` is kept. Outside it, an atom displaced by more than
        `position_tol` refuses the event; smaller displacements there are
        below what the cache resolves and are left out (``stored_outer_dropped``
        counts the entries that left some out). A hit leaves those atoms at the
        minimum. The largest displacement outside the sphere is kept for the
        step's counts.

        Parameters
        ----------
        reference, sphere, neighbors, final_displacements
            As for :meth:`lookup`.
        saddle_displacements : np.ndarray
            Full system, minimum-image displacement from the initial minimum
            to the refined saddle, (N, 3).
        barrier : float
            The refined forward barrier, eV.

        """
        field = self.final_field(sphere, neighbors, final_displacements)
        lengths = np.linalg.norm(saddle_displacements, axis=1)
        moved = np.flatnonzero(lengths > self.saddle_disp_thr)
        local = sphere.local(moved)
        outside = local < 0
        largest = float(lengths[moved[outside]].max()) if np.any(outside) else 0.0
        self.largest_outside = max(self.largest_outside, largest)
        if field is None or largest > self.position_tol:
            self.counts["not_stored_outside"] += 1
            return
        if self._find(reference, sphere, field) is not None:
            self.counts["not_stored_duplicate"] += 1
            return
        if len(self) >= self.max_entries:
            self.counts["not_stored_full"] += 1
            return
        if np.any(outside):
            self.counts["stored_outer_dropped"] += 1
            moved, local = moved[~outside], local[~outside]
        entry = Entry(
            num_reference_event=int(reference),
            positions=sphere.positions.copy(),
            species=sphere.species.copy(),
            final_displacements=field,
            saddle_atoms=local,
            saddle_displacements=saddle_displacements[moved].copy(),
            barrier=float(barrier),
        )
        if self.orientation == "any":
            entry.turns = self._turns(entry)
            if not entry.turns.seeds:
                self.without_turns[int(reference)] += 1
        self.entries.setdefault(int(reference), []).append(entry)
        self.counts["stored"] += 1

    def purge(self, references: Iterable[int]) -> int:
        """Remove the entries of purged reference rows; return how many went."""
        removed = 0
        for reference in references:
            removed += len(self.entries.pop(int(reference), []))
            self.without_turns.pop(int(reference), None)
        self.counts["purged"] += removed
        return removed

    def execution_failed(self, reference: int) -> None:
        """Count a cached event that failed endpoint validation; drop its entries.

        The entries of its reference row go at once: the row is purged after
        the selection loop, and no entry may outlive it.
        """
        self.counts["failed_cached"] += 1
        self.purge([reference])

    def record_audit(
        self, atom: int, reference: int, cached: float, refined: Optional[float]
    ) -> None:
        """Record an audited hit: its cached barrier and the fresh refinement's.

        ``refined`` is None when the audit refinement did not converge.
        """
        if refined is None:
            self.counts["audit_failed"] += 1
            return
        self.counts["audited"] += 1
        self.audit_errors.append(
            (int(atom), int(reference), float(abs(cached - refined)))
        )

    def take_step_info(self) -> dict:
        """Return this step's counts, and reset them."""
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
        if self.orientation == "any":
            # Hits that needed a turn. Not a `same` run's misses: that run
            # stores the turned copies this one refuses as duplicates.
            info["turned_hits"] = int(self.counts["turned_hits"])
            # Entries now in the store that get no turns (no seeds: no two
            # atoms out of line with the centre): served as they stand only.
            info["entries_without_turns"] = sum(self.without_turns.values())
        info["entries"] = len(self)
        info["largest_outside_displacement"] = round(self.largest_outside, 6)
        self.largest_outside = 0.0
        if self.audit_errors:
            info["worst_audit_error"] = max(e for _, _, e in self.audit_errors)
            # [atom, reference event, |cached - refined| eV], one per audited hit
            info["audit_errors"] = [
                [a, r, round(e, 7)] for a, r, e in self.audit_errors
            ]
        self.counts.clear()
        self.audit_errors = []
        return info
