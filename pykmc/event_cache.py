"""Cache of refined events, keyed by the atoms around them (`[EventCache]`).

When a refinement converges an event at a site, the cache keeps the species
and positions of every atom within the event's radius of its centre, relative
to the move atom, with the saddle displacements and the barrier. Before a later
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
which atoms are compared. An entry keeps its centre relative to its move atom
and the radius of its sphere: `radius`, raised to `rcut` plus the centre's
distance from the move atom when that is larger, so no rcut atom is outside.

A lookup takes the site's sphere in one of two ways (`lookup_centre`).
`stored`: around each entry's own centre, with the entry's radius, so the two
spheres cannot differ by how the centre was worked out at each site, and every
atom must pair. `mapped`: around the site's own centre, worked out from the
reference event mapped onto it as at the store; the two centres then differ a
little, and atoms near the surface of either sphere may go unpaired
(:meth:`EventCache._pair_edge`).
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
# `lookup_centre = mapped`: a site's own centre further than this, in A, from an
# entry's centre does not pair with it. Copies of one event at matching sites
# have centres a few thousandths of an angstrom apart; other symmetric copies
# of the event, about an angstrom.
EDGE_CENTRE_LIMIT = 0.1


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
    radius : float
        The sphere's radius, A: `radius`, or `rcut` plus the length of
        `centre` if that is larger. 0 = not set: such an entry pairs only
        through :meth:`EventCache._pair`, which does not use it.

    """

    num_reference_event: int
    positions: np.ndarray
    species: np.ndarray
    final_displacements: np.ndarray
    saddle_atoms: np.ndarray
    saddle_displacements: np.ndarray
    barrier: float
    centre: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(3))
    radius: float = 0.0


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
    rcut : float, optional
        `[AtomicEnvironment] rcut`, the radius of the atoms a reference event
        carries. An entry's sphere is never smaller than `rcut` plus its
        centre's distance from the move atom. None: no such floor.

    Raises
    ------
    ValueError
        If a sphere of `radius` is wider than half the cell along a periodic
        axis, so an atom could pair with two of its images. An event whose
        raised radius is that wide is not stored (:meth:`_own`).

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
        self.reach = max(self.radius, self.rcut)
        if self.centre != "move_atom":
            self.reach *= 2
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
        move atom (within `rcut` if that is larger). With `centre = midpoint`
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

        """
        relative, distances = ase.geometry.find_mic(
            positions - positions[central_atom], self.cell, pbc=self.pbc
        )
        inside = np.flatnonzero(distances < self.reach)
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
                from_centre = ase.geometry.find_mic(
                    from_centre, self.cell, pbc=self.pbc
                )[0]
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
        `rcut` plus the centre's distance from the move atom when that is
        larger, so no rcut atom is outside the sphere. None if the centre is
        out of reach, or the sphere would reach past the atoms held around the
        site or across half the cell.
        """
        centre = self.event_centre(around, neighbors, final_displacements)
        if centre is None:
            return None
        offset = float(np.linalg.norm(centre))
        radius = max(self.radius, self.rcut + offset)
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
        apart do not pair, so the band stays thin. An unpaired atom counts as not moved on
        the other side: its final displacement may not exceed `COPY_ATOL`,
        and an unpaired atom the saddle displaces by more than `position_tol`
        refuses the pairing (below that, a hit leaves it at the minimum, as
        for an atom outside the sphere at the store).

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

    def _match(
        self,
        entry: Entry,
        around: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        memo: Optional[dict] = None,
    ) -> Optional[tuple[Sphere, np.ndarray]]:
        """Pair one entry with a site; return the site's sphere and the pairing.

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
            if id(sphere) not in memo:
                memo[id(sphere)] = self.final_field(
                    sphere, neighbors, final_displacements
                )
            field = memo[id(sphere)]
            if field is None:
                return None
            pairing = self._pair(entry, sphere, field)
        return None if pairing is None else (sphere, pairing)

    def _find(
        self,
        reference: int,
        around: Sphere,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        own: Optional[tuple] = None,
    ) -> Optional[tuple[Entry, Sphere, np.ndarray]]:
        """Return the first entry that pairs with the site, its sphere and the pairing.

        `own` is the site's own sphere if the caller has it (:meth:`_own`).
        """
        memo: dict = {} if own is None else {"own": own}
        for entry in self.entries.get(reference, []):
            found = self._match(entry, around, neighbors, final_displacements, memo)
            if found is not None:
                return entry, found[0], found[1]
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
        # -1: an atom near the sphere's surface with no partner (`_pair_edge`)
        partners = pairing[entry.saddle_atoms]
        return Hit(
            barrier=entry.barrier,
            atoms=cut.indices[partners[partners >= 0]],
            displacements=entry.saddle_displacements[partners >= 0].copy(),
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

        The sphere is the site's own (:meth:`_own`); an event whose centre or
        sphere is out of reach is not stored either.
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
        site = self._own(sphere, neighbors, final_displacements)
        if site is None:
            self.counts["not_stored_outside"] += 1
            return
        own, field, centre, radius = site
        lengths = np.linalg.norm(saddle_displacements, axis=1)
        moved = np.flatnonzero(lengths > self.saddle_disp_thr)
        local = own.local(moved)
        outside = local < 0
        largest = float(lengths[moved[outside]].max()) if np.any(outside) else 0.0
        self.largest_outside = max(self.largest_outside, largest)
        if field is None or largest > self.position_tol:
            self.counts["not_stored_outside"] += 1
            return
        if (
            self._find(reference, sphere, neighbors, final_displacements, site)
            is not None
        ):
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
                radius=radius,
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
