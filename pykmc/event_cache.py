"""Cache of refined events, keyed by the atoms around them (`[EventCache]`).

When a refinement converges an event at a site, the cache keeps the species
and positions of every atom within `radius` of the event's centre, relative to
the move atom, with the saddle displacements and the barrier. Before a later
refinement of the same reference event is submitted, the cache is asked for an
entry whose atoms pair one to one with the atoms around the new site. On a hit
the event goes into the active table with the cached saddle and barrier, and no
refinement runs.

The entries live in memory for one run. The centre is `move_atom` (the move
atom at the initial minimum) or `midpoint` (the mean, weighted by displacement,
of the initial and final positions of the atoms the event moves). The
orientation (`same`: translation and periodic wrap only) is the matcher's
argument; other choices raise ``NotImplementedError``.

Positions are always compared relative to the move atom, so a hit is a
translation that brings the two move atoms together. The centre only decides
which atoms are compared. With `midpoint` an entry keeps its centre relative
to its move atom, and a lookup cuts the site's sphere around that same point:
the two spheres cannot differ by how the centre was worked out at each site.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Iterable, Optional

import ase.geometry
import numpy as np
from scipy.spatial import cKDTree

from .config import EventCacheConfig

# Two copies of one reference event are the same copy when no component of
# their final displacements differs by more than this, in A: the tolerance
# `pykmc.symmetries.unique_symmetries` tells copies apart with.
COPY_ATOL = 1e-2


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

    """

    indices: np.ndarray
    positions: np.ndarray
    species: np.ndarray
    _tree: Optional[cKDTree] = None
    # centre = midpoint: the spheres cut from these atoms, by centre
    cuts: dict = dataclass_field(default_factory=dict)

    @property
    def tree(self) -> cKDTree:
        """A k-d tree of `positions`, built on first use."""
        if self._tree is None:
            self._tree = cKDTree(self.positions)
        return self._tree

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
        The refined forward barrier, eV.
    centre : np.ndarray
        The sphere's centre relative to the move atom, (3,): zero with
        `centre = move_atom`.

    """

    num_reference_event: int
    positions: np.ndarray
    species: np.ndarray
    final_displacements: np.ndarray
    saddle_atoms: np.ndarray
    saddle_displacements: np.ndarray
    barrier: float
    centre: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(3))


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
        """Return the atoms around a move atom, relative to it.

        With `centre = move_atom` these are the atoms within `radius` of the
        move atom. With `centre = midpoint` they are the atoms within two
        radii: an event's centre lies less than a radius from its move atom
        (:meth:`event_centre`), and its sphere is cut from them around it.

        Parameters
        ----------
        positions : np.ndarray
            Full-system positions at the initial minimum, (N, 3).
        types : np.ndarray
            Atom types, (N,).
        central_atom : int
            The event's move atom.

        """
        relative, distances = ase.geometry.find_mic(
            positions - positions[central_atom], self.cell, pbc=self.pbc
        )
        reach = self.radius if self.centre == "move_atom" else 2 * self.radius
        inside = np.flatnonzero(distances < reach)
        return Sphere(
            indices=inside,
            positions=relative[inside],
            species=np.asarray(types)[inside],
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
        atom, or set by an atom two radii or more from it.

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

    def _cut(self, around: Sphere, centre: np.ndarray) -> Sphere:
        """Return the atoms of `around` within `radius` of `centre`.

        `centre` is relative to the move atom, and so are the positions
        returned. With `centre = move_atom`, `around` is that sphere already.
        """
        if self.centre == "move_atom":
            return around
        key = centre.tobytes()
        if key not in around.cuts:
            positions = around.positions
            from_centre = positions - centre
            if 2 * (self.radius + np.linalg.norm(centre)) >= self.narrowest:
                # An atom's nearest image to the centre may not be its nearest
                # image to the move atom.
                from_centre = ase.geometry.find_mic(
                    from_centre, self.cell, pbc=self.pbc
                )[0]
                positions = from_centre + centre
            inside = np.flatnonzero(np.linalg.norm(from_centre, axis=1) < self.radius)
            around.cuts[key] = Sphere(
                indices=around.indices[inside],
                positions=positions[inside],
                species=around.species[inside],
            )
        return around.cuts[key]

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
        if self.orientation != "same":
            raise NotImplementedError(f"[EventCache] orientation = {self.orientation}")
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

    def _find(
        self,
        reference: int,
        around: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
    ) -> Optional[tuple[Entry, Sphere, np.ndarray]]:
        """Return the first entry that pairs with the site, its sphere and the pairing.

        The site's sphere is cut around each entry's own centre.
        """
        fields: dict[int, Optional[np.ndarray]] = {}
        for entry in self.entries.get(reference, []):
            sphere = self._cut(around, entry.centre)
            if id(sphere) not in fields:
                fields[id(sphere)] = self.final_field(
                    sphere, neighbors, final_displacements
                )
            field = fields[id(sphere)]
            if field is None:
                continue
            pairing = self._pair(entry, sphere, field)
            if pairing is not None:
                return entry, sphere, pairing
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
            The atoms around the site's move atom (:meth:`sphere`).
        neighbors : np.ndarray
            The site's rcut atoms, full-system indices.
        final_displacements : np.ndarray
            Their final positions less the reference's mapped initial
            positions, (len(neighbors), 3).

        Returns
        -------
        Hit or None

        """
        found = self._find(reference, sphere, neighbors, final_displacements)
        if found is None:
            self.counts["misses"] += 1
            return None
        self.counts["hits"] += 1
        entry, cut, pairing = found
        return Hit(
            barrier=entry.barrier,
            atoms=cut.indices[pairing[entry.saddle_atoms]],
            displacements=entry.saddle_displacements.copy(),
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

        The sphere is the one around the event's centre (:meth:`event_centre`);
        an event whose centre is out of reach is not stored either.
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
        centre = self.event_centre(sphere, neighbors, final_displacements)
        if centre is None:
            self.counts["not_stored_outside"] += 1
            return
        own = self._cut(sphere, centre)
        field = self.final_field(own, neighbors, final_displacements)
        lengths = np.linalg.norm(saddle_displacements, axis=1)
        moved = np.flatnonzero(lengths > self.saddle_disp_thr)
        local = own.local(moved)
        outside = local < 0
        largest = float(lengths[moved[outside]].max()) if np.any(outside) else 0.0
        self.largest_outside = max(self.largest_outside, largest)
        if field is None or largest > self.position_tol:
            self.counts["not_stored_outside"] += 1
            return
        if self._find(reference, sphere, neighbors, final_displacements) is not None:
            self.counts["not_stored_duplicate"] += 1
            return
        if len(self) >= self.max_entries:
            self.counts["not_stored_full"] += 1
            return
        if np.any(outside):
            self.counts["stored_outer_dropped"] += 1
            moved, local = moved[~outside], local[~outside]
        self.entries.setdefault(int(reference), []).append(
            Entry(
                num_reference_event=int(reference),
                positions=own.positions.copy(),
                species=own.species.copy(),
                final_displacements=field,
                saddle_atoms=local,
                saddle_displacements=saddle_displacements[moved].copy(),
                barrier=float(barrier),
                centre=centre,
            )
        )
        self.counts["stored"] += 1

    def purge(self, references: Iterable[int]) -> int:
        """Remove the entries of purged reference rows; return how many went."""
        removed = 0
        for reference in references:
            removed += len(self.entries.pop(int(reference), []))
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
