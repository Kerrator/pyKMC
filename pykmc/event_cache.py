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
centre. The site's registered copy of the reference event gives the starting
turns: the largest final displacement fixes an axis, and each site atom that
could be the entry's nearest atom off that axis fixes the turn about it, with
and without a mirror. Each turn is re-fitted over the whole sphere before the
tolerance test, and the saddle displacements of a hit are turned with it. An
entry whose largest final displacement is `TURN_SLACK` or less, or with no
atom off that axis, gets no turns; the step record counts those entries
(`entries_without_turns`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Optional

import ase.geometry
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial import cKDTree

from .config import EventCacheConfig

# Two copies of one reference event are the same copy when no component of
# their final displacements differs by more than this, in A: the tolerance
# `pykmc.symmetries.unique_symmetries` tells copies apart with.
COPY_ATOL = 1e-2
# `orientation = any`, in A. A starting turn comes from two vectors about
# 2.5 A long, so it can be off by a few tenths of an A at the edge of the
# sphere: a turned atom is first paired with the site atom within
# TURN_PAIR_RADIUS of it, then the turn is re-fitted and the pairing held to
# `position_tol`. TURN_SLACK is how far the site atoms that fix a starting
# turn may sit from where the entry has them. Both grow with a
# `position_tol` above TURN_SLACK. The atom that fixes the turn about the
# axis lies at least TURN_OFF_AXIS from it.
TURN_PAIR_RADIUS = 0.5
TURN_SLACK = 0.1
TURN_OFF_AXIS = 1.0
# The part of a point normal to a unit axis carries the rounding of a few ulp
# of the point's distance from the centre (about 1e-15 of it). A part no longer
# than FRAME_RTOL of that distance is rounding: it has no direction to fix a
# frame by, and zero gives none at all. A longer part is at least ~1000 times
# its rounding, so the frame it fixes is orthonormal to ~1e-3, well within what
# a starting turn needs before it is re-fitted.
FRAME_RTOL = 1e-12


def _radial_key(positions: np.ndarray, species: np.ndarray) -> tuple:
    """Return the species and the distances from the centre, sorted by both.

    Two spheres that pair atom by atom within a tolerance, under any turn
    about the centre, have equal species here and distances within it.
    """
    radii = np.linalg.norm(positions, axis=1)
    order = np.lexsort((radii, species))
    return species[order], radii[order]


def _off_axis(axis: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the parts of `points` (rows) normal to a unit axis, and their lengths.

    A length is 0 where the part is no longer than `FRAME_RTOL` times the
    point's distance from the centre: that part is rounding and fixes no frame.
    """
    normal = points - np.outer(points @ axis, axis)
    lengths = np.linalg.norm(normal, axis=1)
    lengths[lengths <= FRAME_RTOL * np.linalg.norm(points, axis=1)] = 0.0
    return normal, lengths


def _frame(axis: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Return the right-handed frame (rows) of a unit axis and a part normal to it.

    `normal` is a row of :func:`_off_axis` whose length there is not 0.
    """
    second = normal / np.linalg.norm(normal)
    return np.array([axis, second, np.cross(axis, second)])


def _turn_atoms(
    entry: Entry,
) -> Optional[tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return what fixes an entry's turns, or None if the entry gets none.

    The atom with the largest final displacement gives the axis, and the
    nearest atom more than TURN_OFF_AXIS from that axis (by its part normal
    to it, :func:`_off_axis`) gives the turn about it. An entry whose largest
    final displacement is TURN_SLACK or less, or with no atom off the axis,
    gets no turns: with `orientation = any` it is still tried as it stands, in
    the lab frame only.

    Returns
    -------
    tuple or None
        (mover, anchor, frame, lengths, radii, heights): the two atoms, the
        frame they fix (:func:`_frame`), and per atom the length of the final
        displacement, the distance from the centre and the height along the
        axis.

    """
    lengths = np.linalg.norm(entry.final_displacements, axis=1)
    mover = int(np.argmax(lengths))
    if lengths[mover] <= TURN_SLACK:
        return None
    axis = entry.final_displacements[mover] / lengths[mover]
    radii = np.linalg.norm(entry.positions, axis=1)
    heights = entry.positions @ axis
    normal, distances = _off_axis(axis, entry.positions)
    off_axis = np.flatnonzero(distances > TURN_OFF_AXIS)
    if len(off_axis) == 0:
        return None
    anchor = int(off_axis[np.argmin(radii[off_axis])])
    frame = _frame(axis, normal[anchor])
    return mover, anchor, frame, lengths, radii, heights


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

    @property
    def tree(self) -> cKDTree:
        """A k-d tree of `positions`, built on first use."""
        if self._tree is None:
            self._tree = cKDTree(self.positions)
        return self._tree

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

    """

    num_reference_event: int
    positions: np.ndarray
    species: np.ndarray
    final_displacements: np.ndarray
    saddle_atoms: np.ndarray
    saddle_displacements: np.ndarray
    barrier: float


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

    def _starting_turns(
        self, entry: Entry, sphere: Sphere, field: np.ndarray
    ) -> list[np.ndarray]:
        """List the turns that carry the entry's event onto the site's.

        The entry's largest final displacement must go onto a site atom's of
        the same length, and the entry's nearest atom off that axis onto a
        site atom at the same distance from the centre and the same height
        along the axis. Each such pair of site atoms gives a rotation and its
        mirror image. A turn is a (3, 3) orthogonal matrix applied to row
        vectors: site = entry @ turn.
        """
        slack = max(TURN_SLACK, self.position_tol)
        fixed = _turn_atoms(entry)
        if fixed is None:
            return []
        mover, anchor, frame, lengths, radii, heights = fixed

        site_lengths = np.linalg.norm(field, axis=1)
        site_radii = np.linalg.norm(sphere.positions, axis=1)
        movers = np.flatnonzero(
            (np.abs(site_lengths - lengths[mover]) <= np.sqrt(3.0) * COPY_ATOL)
            & (np.abs(site_radii - radii[mover]) < slack)
            & (sphere.species == entry.species[mover])
        )
        near = (np.abs(site_radii - radii[anchor]) < slack) & (
            sphere.species == entry.species[anchor]
        )
        turns = []
        for site_mover in movers:
            site_axis = field[site_mover] / site_lengths[site_mover]
            site_heights = sphere.positions @ site_axis
            # A site atom on the axis (its normal part is rounding) fixes no
            # frame. One near it may: the site's axis can tilt from the
            # entry's by the `COPY_ATOL` its final displacement may differ by.
            site_normal, site_distances = _off_axis(site_axis, sphere.positions)
            for site_anchor in np.flatnonzero(
                near
                & (np.abs(site_heights - heights[anchor]) < slack)
                & (site_distances > 0.0)
            ):
                site_frame = _frame(site_axis, site_normal[site_anchor])
                turns.append(frame.T @ site_frame)
                turns.append(frame.T @ (site_frame * [[1.0], [1.0], [-1.0]]))
        return turns

    def _pair_turned(
        self,
        entry: Entry,
        sphere: Sphere,
        field: np.ndarray,
        site_key: Optional[tuple] = None,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Pair a rotated or mirrored entry with the sphere (`orientation = any`).

        Returns the pairing and the turn (site = entry @ turn), or None. The
        conditions are those of :meth:`_pair`, on the turned entry: one site
        atom of the same species within `position_tol` of each stored atom,
        after the turn is re-fitted over every atom of the sphere, and final
        displacements that agree within `COPY_ATOL` once turned. `site_key`
        is the sphere's :func:`_radial_key`, if the caller has it.
        """
        if len(entry.species) != len(sphere.species):
            return None
        if site_key is None:
            site_key = _radial_key(sphere.positions, sphere.species)
        species, radii = _radial_key(entry.positions, entry.species)
        if np.any(species != site_key[0]):
            return None
        if np.any(np.abs(radii - site_key[1]) >= self.position_tol):
            return None
        pair_radius = TURN_PAIR_RADIUS + max(0.0, self.position_tol - TURN_SLACK)
        for start in self._starting_turns(entry, sphere, field):
            distances, pairing = sphere.tree.query(
                entry.positions @ start, distance_upper_bound=pair_radius
            )
            if not np.all(np.isfinite(distances)):
                continue
            if len(np.unique(pairing)) != len(pairing):
                continue
            if np.any(sphere.species[pairing] != entry.species):
                continue
            paired = sphere.positions[pairing]
            turn, _ = orthogonal_procrustes(entry.positions, paired)
            apart = np.linalg.norm(entry.positions @ turn - paired, axis=1)
            if np.any(apart >= self.position_tol):
                continue
            turned_field = entry.final_displacements @ turn
            if np.any(np.abs(turned_field - field[pairing]) > COPY_ATOL):
                continue
            return pairing, turn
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
        self.entries.setdefault(int(reference), []).append(entry)
        if self.orientation == "any" and _turn_atoms(entry) is None:
            self.without_turns[int(reference)] += 1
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
            # Entries now in the store that get no turns (`_turn_atoms` is
            # None for them): served in the lab frame only.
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
