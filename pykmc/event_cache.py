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

With `any`, an entry that does not pair as it stands is turned about the
centre (a rotation, a mirror, or both). The turns come from the atom positions,
as in SOFI (Gunde et al., J. Chem. Phys. 161, 062503 (2024)): when an entry is
stored, a few pairs of its atoms near the centre, not in line with it, are
kept as seeds. At a lookup, every pair of site atoms with the species, the
distances from the centre and the distance apart of a seed's atoms gives two
starting turns, a rotation and its mirror image. A starting turn whose
largest stored final displacement lands on no site displacement like it is
dropped. The others pair the turned entry's atoms with the nearest site
atoms, and the turn is re-fitted over the sphere and the final displacements
together, so a flat sphere's mirror image is told from the sphere by the
displacements. A turn is a hit under the conditions of an unturned one. The
later seeds are tried only when the first gives no hit. All the turns that
pass are collected, and one is picked by fit and then by the turn itself,
never by the order of the atoms. The saddle displacements of a hit are the
stored ones turned by it. An entry with no two atoms out of line with the
centre has no seeds and gets no turns; the step record counts those entries
(`entries_without_turns`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cmp_to_key
from typing import Iterable, Optional

import ase.geometry
import numpy as np
from scipy.spatial import cKDTree

from .config import EventCacheConfig

# Two copies of one reference event are the same copy when no component of
# their final displacements differs by more than this, in A: the tolerance
# `pykmc.symmetries.unique_symmetries` tells copies apart with.
COPY_ATOL = 1e-2
# `orientation = any`. A seed atom lies at least SEED_MIN_RADIUS (A) from the
# centre, well beyond rounding and `position_tol`. The sine of the angle
# between a seed's two atoms, seen from the centre, is at least SEED_MIN_SINE
# (about 6 degrees); seeds above SEED_GOOD_SINE (30 degrees) come first. An
# entry keeps up to SEEDS seeds, each from a different first atom.
SEED_MIN_RADIUS = 1.0
SEED_MIN_SINE = 0.1
SEED_GOOD_SINE = 0.5
SEEDS = 3
# Turns that fit equally, within TIE_ATOL (A, and per turn-matrix element),
# are told apart by the turn itself.
TIE_ATOL = 1e-6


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


def _sines(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the sine of the angle between paired points seen from the centre."""
    return np.linalg.norm(np.cross(first, second), axis=-1) / (
        np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    )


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

    """

    first: int
    second: int
    frame: np.ndarray
    distance: float
    angle: float


def _seeds(positions: np.ndarray, species: np.ndarray, tol: float) -> list[Seed]:
    """Pick an entry's seeds (`orientation = any`).

    A first atom with the fewest atoms of its species at its distance from
    the centre (within `tol`) comes first, as in SOFI: it has the fewest site
    candidates. Its partner is the atom that leaves the fewest candidate
    pairs, preferring a sine above SEED_GOOD_SINE. Ties go to the nearer atom,
    then the species, then the coordinates, never the atom order. Returns []
    when no two atoms SEED_MIN_RADIUS or more from the centre are out of line
    with it by SEED_MIN_SINE.
    """
    radii = np.linalg.norm(positions, axis=1)
    eligible = np.flatnonzero(radii >= SEED_MIN_RADIUS)
    if len(eligible) < 2:
        return []
    points, radii, kinds = positions[eligible], radii[eligible], species[eligible]
    shell = (kinds[:, None] == kinds[None, :]) & (
        np.abs(radii[:, None] - radii[None, :]) <= tol
    )

    def order(*first: np.ndarray, atoms: np.ndarray) -> np.ndarray:
        """Sort `atoms` by the `first` keys, then distance, species, coordinates."""
        rounded = np.round(points[atoms], 6)
        keys = (*first, np.round(radii[atoms], 3), kinds[atoms].astype(str))
        return atoms[np.lexsort((*rounded.T[::-1], *keys[::-1]))]

    everyone = np.arange(len(points))
    seeds = []
    for first in order(shell.sum(axis=1), atoms=everyone):
        sines = _sines(points[first][None, :], points)
        partners = np.flatnonzero(sines >= SEED_MIN_SINE)
        if len(partners) == 0:
            continue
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
                first=int(eligible[first]),
                second=int(eligible[second]),
                frame=_frames(points[first], points[second]),
                distance=float(apart[second]),
                angle=2.0
                * tol
                * (
                    1.0 / radii[first]
                    + (1.0 / radii[first] + 1.0 / radii[second]) / sine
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
        The atom with the largest final displacement.
    reach : float
        The entry's largest distance from the centre, A.

    """

    key: tuple
    seeds: list
    lead: int
    reach: float


@dataclass
class Solution:
    """A turn that maps an entry onto a site (site = entry @ turn)."""

    turn: np.ndarray
    pairing: np.ndarray
    position_error: float
    field_error: float


def _turn_order(a: Solution, b: Solution) -> int:
    """Order turns that fit equally: rotations first, then by matrix element."""
    proper_a, proper_b = np.linalg.det(a.turn) > 0, np.linalg.det(b.turn) > 0
    if proper_a != proper_b:
        return -1 if proper_a else 1
    for x, y in zip(a.turn.ravel(), b.turn.ravel(), strict=True):
        if abs(x - y) > TIE_ATOL:
            return -1 if x < y else 1
    return 0


def _pick(solutions: list[Solution]) -> Solution:
    """Pick one turn, whatever the atom order.

    The smallest largest position error first, then the smallest largest
    final-displacement error, each within TIE_ATOL, then :func:`_turn_order`.
    """
    best = min(s.position_error for s in solutions)
    solutions = [s for s in solutions if s.position_error <= best + TIE_ATOL]
    best = min(s.field_error for s in solutions)
    solutions = [s for s in solutions if s.field_error <= best + TIE_ATOL]
    return min(solutions, key=cmp_to_key(_turn_order))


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
        return Turns(
            key=_radial_key(entry.positions, entry.species),
            seeds=_seeds(entry.positions, entry.species, self.position_tol),
            lead=int(np.argmax(lengths)),
            reach=float(np.linalg.norm(entry.positions, axis=1).max()),
        )

    def _starting_turns(
        self, entry: Entry, seed: Seed, sphere: Sphere, field: np.ndarray
    ) -> np.ndarray:
        """Return the starting turns one seed gives at a site, (k, 3, 3).

        Each pair of site atoms with the species of the seed's atoms, their
        distances from the centre within `position_tol`, and their distance
        apart within twice it, gives a rotation and its mirror image. A turn
        is a (3, 3) orthogonal matrix applied to row vectors: site = entry @
        turn. A turn is dropped unless it carries the entry's largest final
        displacement onto a site atom's of the same species and length, within
        the seed's `angle` of it: the site's final displacements are a turn of
        the entry's within `COPY_ATOL`.
        """
        tol = self.position_tol
        radii = np.linalg.norm(entry.positions[[seed.first, seed.second]], axis=1)
        candidates = [
            np.flatnonzero(
                (sphere.species == entry.species[atom])
                & (np.abs(sphere.radii - radius) <= tol)
            )
            for atom, radius in zip((seed.first, seed.second), radii, strict=True)
        ]
        firsts, seconds = (sphere.positions[c] for c in candidates)
        apart = np.linalg.norm(firsts[:, None, :] - seconds[None, :, :], axis=2)
        rows, cols = np.nonzero(np.abs(apart - seed.distance) <= 2 * tol)
        firsts, seconds = firsts[rows], seconds[cols]
        # A pair in line with the centre fixes no frame. Under a hit the site
        # pair's sine is within a few `position_tol` / SEED_MIN_RADIUS of the
        # seed's, which is SEED_MIN_SINE or more.
        upright = _sines(firsts, seconds) >= 0.5 * SEED_MIN_SINE
        frames = _frames(firsts[upright], seconds[upright])
        mirrored = frames * np.array([[1.0], [1.0], [-1.0]])
        starts = seed.frame.T @ np.concatenate([frames, mirrored])

        lead = entry.turns.lead
        length = float(np.linalg.norm(entry.final_displacements[lead]))
        if len(starts) == 0 or length <= np.sqrt(3.0) * COPY_ATOL:
            return starts
        site_lengths = np.linalg.norm(field, axis=1)
        leads = np.flatnonzero(
            (sphere.species == entry.species[lead])
            & (np.abs(site_lengths - length) <= np.sqrt(3.0) * COPY_ATOL)
            & (np.abs(sphere.radii - np.linalg.norm(entry.positions[lead])) <= tol)
        )
        moved = entry.positions[lead] @ starts  # (k, 3)
        turned = entry.final_displacements[lead] @ starts
        near = (
            np.linalg.norm(
                moved[:, None, :] - sphere.positions[leads][None, :, :], axis=2
            )
            <= seed.angle * np.linalg.norm(entry.positions[lead]) + tol
        )
        alike = (
            np.linalg.norm(turned[:, None, :] - field[leads][None, :, :], axis=2)
            <= seed.angle * length + np.sqrt(3.0) * COPY_ATOL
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
        u, _, vt = np.linalg.svd(overlap)
        hand = np.sign(np.linalg.det(u @ vt) * np.linalg.det(start))
        return u @ (vt * np.array([[1.0], [1.0], [hand]]))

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

    def _solve(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        start: np.ndarray,
        bound: float,
    ) -> Optional[Solution]:
        """Turn a starting turn into a hit, or None.

        The turned entry is paired with the site atoms within `bound` and the
        turn is re-fitted (:meth:`_refit`). If a pair is then `position_tol`
        or more apart, the entry is paired again from the re-fitted turn,
        within `position_tol`, and re-fitted once more. The conditions of a
        hit are those of :meth:`_pair`, on the turned entry.
        """
        paired = self._nearest(entry, sphere, start, bound)
        if paired is None:
            return None
        pairing = paired[1]
        for again in (False, True):
            turn = self._refit(entry, sphere, field, pairing, start)
            apart = np.linalg.norm(
                entry.positions @ turn - sphere.positions[pairing], axis=1
            )
            if np.all(apart < self.position_tol):
                break
            repaired = self._nearest(entry, sphere, turn, self.position_tol)
            if again or repaired is None or np.array_equal(repaired[1], pairing):
                return None
            pairing = repaired[1]
        field_error = np.abs(entry.final_displacements @ turn - field[pairing])
        if np.any(field_error > COPY_ATOL):
            return None
        return Solution(
            turn=turn,
            pairing=pairing,
            position_error=float(apart.max()),
            field_error=float(field_error.max()),
        )

    def _pair_turned(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        site_key: Optional[tuple] = None,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Pair a rotated or mirrored entry with the sphere (`orientation = any`).

        Returns the pairing and the turn (site = entry @ turn), or None. The
        seeds are tried in order, and the first that gives any hit gives all
        its hits; :func:`_pick` picks one. `site_key` is the sphere's
        :func:`_radial_key`, if the caller has it.
        """
        turns = entry.turns
        if turns is None or not turns.seeds:
            return None
        if len(entry.species) != len(sphere.species):
            return None
        if site_key is None:
            site_key = _radial_key(sphere.positions, sphere.species)
        species, radii = turns.key
        if np.any(species != site_key[0]):
            return None
        if np.any(np.abs(radii - site_key[1]) >= self.position_tol):
            return None
        for seed in turns.seeds:
            bound = seed.angle * turns.reach + self.position_tol
            solutions = {}
            for start in self._starting_turns(entry, seed, sphere, field):
                solution = self._solve(entry, sphere, field, start, bound)
                if solution is not None:
                    # One pairing and hand re-fits to one turn.
                    hand = bool(np.linalg.det(solution.turn) > 0)
                    solutions.setdefault((solution.pairing.tobytes(), hand), solution)
            if solutions:
                chosen = _pick(list(solutions.values()))
                return chosen.pairing, chosen.turn
        return None

    def _find(
        self, reference: int, sphere: Sphere, field: np.ndarray
    ) -> Optional[tuple[Entry, np.ndarray, Optional[np.ndarray]]]:
        """Return the first entry that pairs with the site, its pairing and its turn.

        The turn is None when the entry pairs as it stands.
        """
        site_key = None
        for entry in self.entries.get(reference, []):
            pairing = self._pair(entry, sphere, field)
            if pairing is not None:
                return entry, pairing, None
            if self.orientation == "any":
                if site_key is None:
                    site_key = _radial_key(sphere.positions, sphere.species)
                turned = self._pair_turned(entry, sphere, field, site_key)
                if turned is not None:
                    return entry, turned[0], turned[1]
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
