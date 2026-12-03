"""Cache of refined events, keyed by the atoms around them (`[EventCache]`).

When a refinement converges an event at a site, the cache keeps the species
and positions of every atom within `radius` of the event's centre, relative to
the centre, with the saddle displacements and the barrier. Before a later
refinement of the same reference event is submitted, the cache is asked for an
entry whose atoms pair one to one with the atoms around the new site. On a hit
the event goes into the active table with the cached saddle and barrier, and no
refinement runs.

With `reverse`, an executed event also gives an entry: its reverse, at the
state it leads to, under the backward reference row (:meth:`EventCache.store`
with ``source="reverse"``). With `reverse_from_hits` too, so does an executed
event that was a cache hit (``source="reverse_hit"``).

The entries live in memory for one run. The centre (`move_atom`: the move atom
at the initial minimum) and the orientation (`same`: translation and periodic
wrap only) are the matcher's arguments; other choices raise
``NotImplementedError``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Optional

import ase.geometry
import numpy as np
from scipy.spatial import cKDTree

from .config import EventCacheConfig

# Two copies of one reference event are the same copy when no component of
# their final displacements differs by more than this, in A: the tolerance
# `pykmc.symmetries.unique_symmetries` tells copies apart with.
COPY_ATOL = 1e-2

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
        The forward barrier, eV: refined, or for a reverse entry the executed
        barrier less the energy difference of the two minima.
    source : str
        Where the entry came from: ``"refined"`` (a refinement at this site),
        ``"reverse"`` (the reverse of an executed event that was refined in
        the step it was executed in) or ``"reverse_hit"`` (the reverse of an
        executed event that was a cache hit).

    """

    num_reference_event: int
    positions: np.ndarray
    species: np.ndarray
    final_displacements: np.ndarray
    saddle_atoms: np.ndarray
    saddle_displacements: np.ndarray
    barrier: float
    source: str = "refined"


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
    source : str
        The source of the entry that gave the hit (:class:`Entry`).

    """

    barrier: float
    atoms: np.ndarray
    displacements: np.ndarray
    source: str = "refined"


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
        self.reverse = config.reverse
        self.reverse_from_hits = config.reverse and config.reverse_from_hits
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
        self.counts: Counter = Counter()
        self.audit_errors: list[tuple[int, int, float, str]] = []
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
        self, reference: int, sphere: Sphere, field: np.ndarray
    ) -> Optional[tuple[Entry, np.ndarray]]:
        for entry in self.entries.get(reference, []):
            pairing = self._pair(entry, sphere, field)
            if pairing is not None:
                return entry, pairing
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
        entry, pairing = found
        if entry.source != "refined":
            self.counts[f"hits_{entry.source}"] += 1
        return Hit(
            barrier=entry.barrier,
            atoms=sphere.indices[pairing[entry.saddle_atoms]],
            displacements=entry.saddle_displacements.copy(),
            source=entry.source,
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
    ) -> None:
        """Store an event, unless it moves an atom outside the sphere.

        Inside the sphere, every atom the saddle displaces by more than
        `saddle_disp_thr` is kept. Outside it, an atom displaced by more than
        `position_tol` refuses the event; smaller displacements there are
        below what the cache resolves and are left out (``stored_outer_dropped``
        counts the entries that left some out). A hit leaves those atoms at the
        minimum. The largest displacement outside the sphere is kept for the
        step's counts.

        An entry of another ``source`` than ``"refined"`` is counted under its
        own names (``reverse_stored``, ``reverse_not_stored_outside``, ...), so
        the counts of refined events keep their meaning, and it leaves the
        largest displacement alone.

        Parameters
        ----------
        reference, sphere, neighbors, final_displacements
            As for :meth:`lookup`.
        saddle_displacements : np.ndarray
            Full system, minimum-image displacement from the initial minimum
            to the refined saddle, (N, 3).
        barrier : float
            The forward barrier, eV (refined, or a reverse entry's).
        source : str
            Where the event came from (:class:`Entry`).

        """
        prefix = "" if source == "refined" else f"{source}_"
        field = self.final_field(sphere, neighbors, final_displacements)
        lengths = np.linalg.norm(saddle_displacements, axis=1)
        moved = np.flatnonzero(lengths > self.saddle_disp_thr)
        local = sphere.local(moved)
        outside = local < 0
        largest = float(lengths[moved[outside]].max()) if np.any(outside) else 0.0
        if source == "refined":
            self.largest_outside = max(self.largest_outside, largest)
        if field is None or largest > self.position_tol:
            self.counts[f"{prefix}not_stored_outside"] += 1
            return
        if self._find(reference, sphere, field) is not None:
            self.counts[f"{prefix}not_stored_duplicate"] += 1
            return
        if len(self) >= self.max_entries:
            self.counts[f"{prefix}not_stored_full"] += 1
            return
        if np.any(outside):
            self.counts[f"{prefix}stored_outer_dropped"] += 1
            moved, local = moved[~outside], local[~outside]
        self.entries.setdefault(int(reference), []).append(
            Entry(
                num_reference_event=int(reference),
                positions=sphere.positions.copy(),
                species=sphere.species.copy(),
                final_displacements=field,
                saddle_atoms=local,
                saddle_displacements=saddle_displacements[moved].copy(),
                barrier=float(barrier),
                source=source,
            )
        )
        self.counts[f"{prefix}stored"] += 1

    def reverse_not_stored(self, reason: str) -> None:
        """Count an executed event whose reverse is not stored, by ``reason``.

        Its backward reference row was not identified: ``"no_row"`` (the row is
        not in the table), ``"no_match"`` (it does not lead back from the new
        minimum) or ``"ambiguous"`` (more than one of its copies does). Or:
        ``"energy"`` (the reverse barrier is further from the row's than
        `refined_energy_thr`, so a hit would be refused), ``"unrefined"`` (the
        event was not refined in this step; with `reverse_from_hits`, nor was
        it a cache hit), ``"basin"`` (the step explored a basin, whichever
        event it executed in the end).
        """
        self.counts[f"reverse_not_stored_{reason}"] += 1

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
        self,
        atom: int,
        reference: int,
        cached: float,
        refined: Optional[float],
        source: str = "refined",
    ) -> None:
        """Record an audited hit: its cached barrier and the fresh refinement's.

        ``refined`` is None when the audit refinement did not converge.
        ``source`` is the hit's (:class:`Hit`).
        """
        if refined is None:
            self.counts["audit_failed"] += 1
            return
        self.counts["audited"] += 1
        self.audit_errors.append(
            (int(atom), int(reference), float(abs(cached - refined)), source)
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
            info["worst_audit_error"] = max(e for _, _, e, _ in self.audit_errors)
            # [atom, reference event, |cached - refined| eV], one per audited hit
            info["audit_errors"] = [
                [a, r, round(e, 7)] for a, r, e, _ in self.audit_errors
            ]
        if self.reverse:
            # `hits` and the audit lists above cover every source; these are
            # the reverse entries' share.
            info.update({key: int(self.counts[key]) for key in REVERSE_KEYS})
            errors = [e for _, _, e, source in self.audit_errors if source == "reverse"]
            if errors:
                info["worst_reverse_audit_error"] = max(errors)
                info["reverse_audit_errors"] = [round(e, 7) for e in errors]
        if self.reverse_from_hits:
            info.update({key: int(self.counts[key]) for key in REVERSE_HIT_KEYS})
            errors = [
                e for _, _, e, source in self.audit_errors if source == "reverse_hit"
            ]
            if errors:
                info["worst_reverse_hit_audit_error"] = max(errors)
                info["reverse_hit_audit_errors"] = [round(e, 7) for e in errors]
        self.counts.clear()
        self.audit_errors = []
        return info
