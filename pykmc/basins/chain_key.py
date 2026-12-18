"""Chain key: find a stored chain at a site with the event cache's matcher.

A :class:`ChainStore` holds `superbasin-entry/1` entries in memory for one
run, bucketed by the trigger event's reference row (`num_reference_event`),
as the event cache buckets events. Verification is the event cache's own
matcher (:class:`pykmc.event_cache.EventCache`, `orientation = any`,
`centre = move_atom`, `lookup_centre = stored`), not a copy of it: the store
keeps one private ``EventCache`` whose entries are the chains' key spheres.

The key is state level: it pairs the atoms of the sphere about the trigger
event's move atom (the anchor) and carries no event displacements. It is
stored through ``EventCache.store`` and looked up through
``EventCache._find`` with the anchor as the only rcut atom and a zero final
displacement, so the cache's final-displacement checks hold trivially and its
turn search runs on positions alone (the stored-sphere pairing is reached
through the cache's private ``_find``, documented limit 1 of the report).

A hit then checks the entry's footprint (R_valid: the atoms displaced in any
of its states, by more than ``disp_thr``, and every atom within ``margin`` of
one of them), which may reach past the key sphere. Every footprint atom,
turned by the hit, must pair with a site atom of its species within
`position_tol` (the cache's ``_nearest``), and no other site atom may sit
deeper than ``margin - position_tol`` inside the footprint. Otherwise the
lookup is refused, with the reason counted.

:meth:`ChainStore.map_field` applies a stored displacement field (over the
footprint atoms) at the site through the hit's turn and pairing.

Positions turn as row vectors: a stored vector v sits at the site as
``v @ turn``, as in the event cache.

:func:`record_build_site` writes the build anchor's position and the build
cell into the entry before ``write_entry``. A hit then carries
t = r_site(anchor) - r_build(anchor) @ turn, reduced by the site cell.
An entry with no recorded build site leaves t unknown. :meth:`ChainStore.store`
and :meth:`ChainStore.store_saved` do not overwrite those two fields.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..config import EventCacheConfig
from ..event_cache import EventCache, Sphere, _handed_fit
from ..utils.geometry import minimum_image
from .chain_solver import SuperbasinEntry
from .truncated import UNCACHEABLE, chain_is_cacheable

KEY_RADIUS = 10.0  # A, ruled by Stephen, 7 Dec 2026
# A cubic starting turn pairs the key within this (A) before it is refitted:
# well under half a nearest-neighbour distance in a metal (about 1.2 A).
TURN_SEARCH_BOUND = 0.5
# core_depth works on at most this many difference vectors at a time.
DEPTH_CHUNK = 65536
# A recomputed validity centre matches a stored one within this (A).
CENTRE_TOL = 1e-6
# A refusal is named by the first check the site fails.
MISS_REASONS = ("no_entry_for_row", "not_finite", "key_unpaired")
REFUSAL_REASONS = (
    "footprint_unpaired",
    "footprint_extra_atom",
    "footprint_boundary_ambiguous",
)


def _signed_permutations() -> np.ndarray:
    """Return the 48 signed permutation matrices (the cubic group O_h)."""
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            op = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs, strict=True)):
                op[row, col] = sign
            ops.append(op)
    return np.array(ops)


CUBIC_OPS = _signed_permutations()


def _refit(
    stored: Any, sphere: Sphere, pairing: np.ndarray, start: np.ndarray
) -> np.ndarray:
    """Return the least-squares turn (Kabsch) of a pairing, with `start`'s hand.

    This was ``EventCache._refit`` until the event cache dropped it. That one
    also fitted final displacements, weighted by `position_tol` / `COPY_ATOL`;
    a chain key's final displacements are all zero, so the term added nothing.
    """
    overlap = stored.positions.T @ sphere.positions[pairing]
    return _handed_fit(overlap[None], np.sign(np.linalg.det(start))[None])[0]


def cubic_index(turn: Optional[np.ndarray]) -> tuple[int, float]:
    """Return the nearest cubic operation's index in `CUBIC_OPS` and the distance.

    The distance is the largest component difference. Index 0 is the identity;
    None (no turn) is index 0 at distance 0.
    """
    if turn is None:
        return 0, 0.0
    diffs = np.abs(CUBIC_OPS - np.asarray(turn)[None]).max(axis=(1, 2))
    best = int(np.argmin(diffs))
    return best, float(diffs[best])


class ReferenceMissing(ValueError):
    """A dependency row of an entry is absent from the reference table, or repeated."""


def entry_dependencies(entry: SuperbasinEntry) -> list[int]:
    """Return the reference rows an entry depends on, sorted.

    Its trigger row (``provenance["trigger_row"]``), every saddle's
    ``reference_row`` and every row it declares (``reference["rows"]``).
    """
    rows = {int(r) for r in entry.reference.get("rows", [])}
    if entry.provenance.get("trigger_row") is not None:
        rows.add(int(entry.provenance["trigger_row"]))
    rows.update(
        int(sd.reference_row) for sd in entry.saddles if sd.reference_row is not None
    )
    return sorted(rows)


def reference_identity(table: pd.DataFrame, rows: Iterable[int]) -> str:
    """Return a sha256 over the reference rows an entry depends on.

    PROPOSED identity (pyKMC's reference table has no version field): every
    row must appear exactly once in `idx_ref` (else :class:`ReferenceMissing`);
    rows are taken in sorted order and every column hashed in name order, an
    array cell by its dtype, shape and bytes, any other cell by ``repr``.
    """
    rows = sorted({int(r) for r in rows})
    counts = table["idx_ref"].value_counts()
    bad = [r for r in rows if counts.get(r, 0) != 1]
    if bad:
        raise ReferenceMissing(f"rows not present exactly once: {bad}")
    digest = hashlib.sha256()
    digest.update(repr(rows).encode())
    chosen = table[table["idx_ref"].isin(rows)].sort_values("idx_ref")
    for _, row in chosen.iterrows():
        for column in sorted(chosen.columns):
            value = row[column]
            digest.update(str(column).encode())
            if isinstance(value, np.ndarray):
                digest.update(f"{value.dtype}{value.shape}".encode())
                digest.update(np.ascontiguousarray(value).tobytes())
            else:
                digest.update(repr(value).encode())
    return "sha256:" + digest.hexdigest()


def relative_positions(
    positions: np.ndarray, anchor: int, cell: np.ndarray, pbc: np.ndarray
) -> np.ndarray:
    """Return every atom's minimum-image position relative to the anchor, (N, 3)."""
    return minimum_image(positions - positions[anchor], cell, pbc)[0]


def core_depth(
    points: np.ndarray, cores: np.ndarray, cell: np.ndarray, pbc: np.ndarray
) -> np.ndarray:
    """Return each point's minimum-image distance to the nearest core, (n,).

    Points are taken in chunks so the temporary difference array holds at
    most `DEPTH_CHUNK` vectors (about 1.5 MiB), whatever the core count.
    """
    points = np.asarray(points, dtype=float)
    cores = np.asarray(cores, dtype=float)
    if len(cores) == 0:
        return np.full(len(points), np.inf)
    depth = np.empty(len(points))
    step = max(1, DEPTH_CHUNK // len(cores))
    for start in range(0, len(points), step):
        block = points[start : start + step]
        diff = (block[:, None, :] - cores[None, :, :]).reshape(-1, 3)
        distances = np.asarray(minimum_image(diff, cell, pbc)[1])
        depth[start : start + step] = distances.reshape(len(block), len(cores)).min(1)
    return depth


def footprint_geometry(
    positions: np.ndarray,
    types: np.ndarray,
    anchor: int,
    state_positions: Iterable[np.ndarray],
    cell: np.ndarray,
    pbc: np.ndarray,
    disp_thr: float,
    margin: float,
    band: float = 0.06,
    transient: Optional[Iterable[bool]] = None,
) -> dict[str, np.ndarray]:
    """Return the footprint of an entry built at a site, as geometry arrays.

    Parameters
    ----------
    positions : np.ndarray
        Full-system positions of the entry state, (N, 3).
    types : np.ndarray
        Atom types, (N,).
    anchor : int
        The trigger event's move atom.
    state_positions : iterable of np.ndarray
        Full-system positions of every other state of the entry (transient and
        absorbing), (N, 3) each, in state order after the entry state.
    cell, pbc
        The simulation cell and periodicity.
    disp_thr : float
        An atom displaced by more than this (A) in any state is a core atom.
    margin : float
        Every atom within this (A) of a core atom, in the entry state or in
        any represented transient state (both where that state puts them),
        is in the footprint.
    band : float
        Atoms up to `margin` + `band` from a core are stored too, so the
        boundary band a lookup refuses on (`margin` + `position_tol`) holds
        no unstored atom of an identical site. Default 0.06 A: three times
        the default `position_tol`, which covers an atom and a core each
        moving by `position_tol`.
    transient : Optional[Iterable[bool]]
        Which of `state_positions` are transient (their core positions join
        the validity region); None = all.

    Returns
    -------
    dict
        ``footprint_positions`` (f, 3) relative to the anchor,
        ``footprint_species`` (f,), ``footprint_core`` (f,) bool,
        ``footprint_indices`` (f,) full-system indices (build-site only),
        ``validity_cores`` (c, 3) the core positions, relative to the anchor,
        in the entry state and in each transient state (the validity region
        is every point within `margin` of one), ``transient_fields`` the
        names of the transient states' fields, and
        ``field_state_<k>`` (f, 3): each state's minimum-image displacement
        from the entry state over the footprint atoms, k counting the states
        given (the entry state itself has none).

    """
    relative = relative_positions(positions, anchor, cell, pbc)
    displacements = [
        minimum_image(np.asarray(s) - positions, cell, pbc)[0] for s in state_positions
    ]
    if transient is None:
        transient = [True] * len(displacements)
    transient = list(transient)
    if len(transient) != len(displacements):
        raise ValueError("one transient flag per state given")
    moved = np.zeros(len(positions), dtype=bool)
    for d in displacements:
        moved |= np.linalg.norm(d, axis=1) > disp_thr
    core = np.flatnonzero(moved)
    # The validity region: the core neighbourhoods in the entry state and in
    # every represented transient state (cores where that state puts them).
    cores = [relative[core]] + [
        relative[core] + d[core]
        for d, keep in zip(displacements, transient, strict=True)
        if keep
    ]
    validity = np.vstack(cores) if core.size else np.zeros((1, 3))
    # Shell membership state by state: an atom is in the footprint when, in
    # the entry state or in any represented transient state, it lies within
    # `margin` + `band` of a core where that same state puts both (minimum
    # image from each core, not coordinates wrapped about the anchor).
    states = [relative] + [
        relative + d for d, keep in zip(displacements, transient, strict=True) if keep
    ]
    # Also every atom the lookup rule reaches: an entry-state position within
    # `margin` + `band` of any validity centre (else an identical site would
    # hold an atom near a transient centre that the footprint does not).
    member = core_depth(relative, validity, cell, pbc) < margin + band
    for where in states:
        centres = where[core] if core.size else np.zeros((1, 3))
        member |= core_depth(where, centres, cell, pbc) < margin + band
    inside = np.flatnonzero(member)
    geometry = {
        "footprint_positions": relative[inside],
        "footprint_species": np.asarray(types)[inside],
        "footprint_core": moved[inside],
        "footprint_indices": inside,
        "validity_cores": validity,
    }
    for k, d in enumerate(displacements):
        geometry[f"field_state_{k}"] = d[inside]
    # The fields whose core centres the validity region must hold
    geometry["transient_fields"] = np.array(
        [f"field_state_{k}" for k, keep in enumerate(transient) if keep], dtype=str
    )
    return geometry


COVERAGES = ("full", "partial")


def validity_centres(entry: SuperbasinEntry) -> tuple[np.ndarray, bool]:
    """Return the validity centres to check against, and whether they were complete.

    The stored ``validity_cores`` together with the centres recomputed from
    the footprint core atoms in the entry state and moved by each of the
    ``transient_fields``. Complete when every recomputed centre is already
    stored (within `CENTRE_TOL`) and ``transient_fields`` is recorded.
    """
    g = entry.geometry
    stored = np.asarray(g["validity_cores"], dtype=float).reshape(-1, 3)
    core = np.asarray(g["footprint_core"], dtype=bool)
    base = np.asarray(g["footprint_positions"], dtype=float)[core]
    names = [str(n) for n in np.atleast_1d(g.get("transient_fields", []))]
    recomputed = [base] + [base + np.asarray(g[n], dtype=float)[core] for n in names]
    extra = np.vstack(recomputed) if core.any() else np.zeros((0, 3))
    if len(extra) == 0:
        return stored, "transient_fields" in g
    gap = cKDTree(stored).query(extra)[0]
    missing = extra[gap > CENTRE_TOL]
    complete = "transient_fields" in g and len(missing) == 0
    return np.vstack([stored, missing]), complete


def footprint_coverage(entry: SuperbasinEntry) -> str:
    """Return ``"full"``, ``"partial"`` or ``"unknown"``.

    ``"full"`` only when the entry records ``footprint["coverage"] = "full"``,
    leaves no state out, records its ``transient_fields`` and stores the core
    centres of each (:func:`validity_centres`); ``"partial"`` when it records
    partial coverage or states left out; anything else is ``"unknown"``.
    """
    fp = entry.footprint
    if (
        fp.get("partial")
        or fp.get("states_left_out")
        or fp.get("coverage") == "partial"
    ):
        return "partial"
    if fp.get("coverage") != "full" or geometry_problem(entry):
        return "unknown"
    return "full" if validity_centres(entry)[1] else "unknown"


def geometry_problem(entry: SuperbasinEntry) -> str:
    """Return why an entry's footprint geometry cannot be checked, or empty.

    Needs ``footprint_positions`` (f, 3) with f >= 1, ``footprint_species``
    (f,), ``footprint_core`` (f,), ``validity_cores`` (c, 3) with c >= 1, every
    ``field_*`` array (f, 3), every exit field and every name in
    ``transient_fields`` a present ``field_*`` array, all finite, and a
    finite positive ``footprint["margin_A"]``.
    """
    g = entry.geometry
    for key in (
        "footprint_positions",
        "footprint_species",
        "footprint_core",
        "validity_cores",
    ):
        if key not in g:
            return f"{key} missing"
    pos = np.asarray(g["footprint_positions"])
    f = len(pos)
    if f == 0 or pos.shape != (f, 3) or not np.all(np.isfinite(pos)):
        return "footprint_positions not a non-empty finite (f, 3) array"
    for key in ("footprint_species", "footprint_core"):
        if np.asarray(g[key]).shape != (f,):
            return f"{key} not ({f},)"
    cores = np.asarray(g["validity_cores"])
    if cores.ndim != 2 or cores.shape[1:] != (3,) or len(cores) == 0:
        return "validity_cores not a non-empty (c, 3) array"
    if not np.all(np.isfinite(cores)):
        return "validity_cores not finite"
    for key, value in g.items():
        if key.startswith("field_"):
            value = np.asarray(value)
            if value.shape != (f, 3) or not np.all(np.isfinite(value)):
                return f"{key} not a finite ({f}, 3) array"
    for name in np.atleast_1d(g.get("transient_fields", [])):
        if not str(name).startswith("field_") or str(name) not in g:
            return f"transient field {name} not a field_ array of the entry"
    for e in entry.exits:
        if e.field is None:
            continue
        value = np.asarray(g.get(e.field)) if e.field in g else None
        if (
            not e.field.startswith("field_")
            or value is None
            or value.shape != (f, 3)
            or not np.all(np.isfinite(value))
        ):
            return f"exit field {e.field} not a finite ({f}, 3) field_ array"
    margin = entry.footprint.get("margin_A")
    if not (isinstance(margin, (int, float)) and math.isfinite(margin) and margin > 0):
        return "footprint margin_A not a finite positive number"
    return ""


# Provenance written by record_build_site and never replaced by the store.
BUILD_ANCHOR_KEY = "build_anchor_A"
BUILD_CELL_KEY = "build_cell_A"


def _float_list(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.asarray(values, dtype=float).reshape(-1)]


def _saved_build_site(entry: SuperbasinEntry) -> dict[str, Any]:
    """Return the recorded build-site fields, if the entry has them."""
    return {
        key: entry.provenance[key]
        for key in (BUILD_ANCHOR_KEY, BUILD_CELL_KEY)
        if key in entry.provenance
    }


def record_build_site(
    entry: SuperbasinEntry, anchor_position: np.ndarray, cell: np.ndarray
) -> None:
    """Record the build anchor's position and the build cell on `entry`.

    Writes ``provenance["build_anchor_A"]`` and ``provenance["build_cell_A"]``
    as JSON lists. Called before ``write_entry``. :meth:`ChainStore.store` and
    :meth:`ChainStore.store_saved` do not overwrite these fields.

    Parameters
    ----------
    entry : SuperbasinEntry
        The entry about to be written.
    anchor_position : np.ndarray
        The anchor's Cartesian position in the build cell, shape (3,).
    cell : np.ndarray
        The build cell, shape (3, 3), row-wise lattice vectors.

    Raises
    ------
    ValueError
        If the position or the cell is not finite.

    """
    anchor = np.asarray(anchor_position, dtype=float).reshape(3)
    box = np.asarray(cell, dtype=float).reshape(3, 3)
    if not (np.all(np.isfinite(anchor)) and np.all(np.isfinite(box))):
        raise ValueError("the build anchor and cell must be finite")
    entry.provenance[BUILD_ANCHOR_KEY] = _float_list(anchor)
    entry.provenance[BUILD_CELL_KEY] = [_float_list(row) for row in box]


def site_translation(
    entry: SuperbasinEntry,
    site_anchor: np.ndarray,
    turn: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> Optional[np.ndarray]:
    """Return t = r_site(anchor) - r_build(anchor) @ g, reduced by the site cell.

    Parameters
    ----------
    entry : SuperbasinEntry
        The stored entry. With no recorded build anchor or cell, t is unknown.
    site_anchor : np.ndarray
        The anchor's position at the site, shape (3,).
    turn : np.ndarray
        The hit's turn g, shape (3, 3). Row vectors transform as ``v @ g``.
    cell : np.ndarray
        The site cell, shape (3, 3).
    pbc : np.ndarray
        Periodicity of the site cell.

    Returns
    -------
    np.ndarray or None
        The translation reduced by the site cell, shape (3,), or None when
        the entry records no build site.

    """
    anchor = entry.provenance.get(BUILD_ANCHOR_KEY)
    box = entry.provenance.get(BUILD_CELL_KEY)
    if anchor is None or box is None:
        return None
    raw = np.asarray(site_anchor, dtype=float).reshape(3) - np.asarray(
        anchor, dtype=float
    ).reshape(3) @ np.asarray(turn, dtype=float).reshape(3, 3)
    return np.asarray(minimum_image(raw, cell, pbc)[0], dtype=float)


def translation_residual(
    reported: np.ndarray,
    applied: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> float:
    """Return the minimum-image length of `reported` minus `applied`, in A.

    Parameters
    ----------
    reported : np.ndarray
        A translation the find reported, shape (3,).
    applied : np.ndarray
        The translation to compare with, shape (3,).
    cell : np.ndarray
        The cell the comparison is reduced by, shape (3, 3).
    pbc : np.ndarray
        Periodicity of `cell`.

    Returns
    -------
    float
        Length of the shortest periodic image of the difference, in A.

    """
    delta = np.asarray(reported, dtype=float).reshape(3) - np.asarray(
        applied, dtype=float
    ).reshape(3)
    return float(minimum_image(delta, cell, pbc)[1])


@dataclass
class ChainHit:
    """A stored chain found at a site.

    Attributes
    ----------
    entry : SuperbasinEntry
        The stored chain.
    row : int
        The trigger reference row (the bucket).
    turn : np.ndarray
        Turn from stored to site vectors, (3, 3); the identity when unturned.
    turned : bool
        Whether the matcher applied a turn.
    key_atoms : np.ndarray
        Full-system index of the site atom paired with each stored key atom.
    footprint_atoms : np.ndarray
        Full-system index of the site atom paired with each footprint atom.
    turn_index : int
        Index of the nearest cubic operation (:func:`cubic_index`).
    turn_deviation : float
        Its largest component difference from the turn.
    translation : Optional[np.ndarray]
        t = r_site(anchor) - r_build(anchor) @ turn, reduced by the site
        cell, or None when the entry records no build site.

    """

    entry: SuperbasinEntry
    row: int
    turn: np.ndarray
    turned: bool
    key_atoms: np.ndarray
    footprint_atoms: np.ndarray
    turn_index: int = 0
    turn_deviation: float = 0.0
    translation: Optional[np.ndarray] = None


class ChainStore:
    """Chains in memory for one run, found with the event cache's matcher.

    Parameters
    ----------
    cell : np.ndarray
        The simulation cell, (3, 3).
    pbc : np.ndarray
        Periodicity per axis.
    radius : float
        Key sphere radius, A (ruled 10 A).
    position_tol : float
        Pairing tolerance, A (the event cache's default 0.02 A).
    max_entries : int
        Largest number of chains held.

    Raises
    ------
    ValueError
        If the key sphere is not below half the cell width along a periodic
        axis (raised by the event cache, as it refuses its own radius).

    """

    def __init__(
        self,
        cell: np.ndarray,
        pbc: np.ndarray,
        radius: float = KEY_RADIUS,
        position_tol: float = 0.02,
        max_entries: int = 10000,
    ) -> None:
        config = EventCacheConfig(
            enabled=True,
            radius=radius,
            position_tol=position_tol,
            centre="move_atom",
            lookup_centre="stored",
            orientation="any",
            max_entries=max_entries,
        )
        # saddle_disp_thr = 0 and no rcut: only the anchor carries a (zero)
        # final displacement, so the key is the sphere's positions and species.
        self.cache = EventCache(config, 0.0, cell, pbc, rcut=None)
        self.config = config
        self.cell = self.cache.cell
        self.pbc = self.cache.pbc
        self.radius = radius
        self.position_tol = position_tol
        self.buckets: dict[int, list[tuple[Any, SuperbasinEntry]]] = {}
        self.counts: Counter = Counter()
        # Why the last entry refused for its geometry was refused
        self.last_problem = ""

    def __len__(self) -> int:
        """Return the number of stored chains."""
        return sum(len(b) for b in self.buckets.values())

    @staticmethod
    def _key(anchor: int, n_atoms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the cache arguments of a state-level key.

        The anchor as the only rcut atom, its zero final displacement, and a
        zero saddle displacement for every atom of the system.
        """
        return (
            np.array([anchor]),
            np.zeros((1, 3)),
            np.zeros((n_atoms, 3)),
        )

    def _record_key(self, entry: SuperbasinEntry, stored: Any, row: int) -> None:
        """Write the key geometry and provenance, keeping a recorded build site."""
        kept = _saved_build_site(entry)
        entry.geometry["key_positions"] = stored.positions.copy()
        entry.geometry["key_species"] = stored.species.copy()
        entry.provenance["trigger_row"] = int(row)
        entry.provenance["key_radius_A"] = float(self.radius)
        entry.provenance["position_tol_A"] = float(self.position_tol)
        entry.provenance.update(kept)

    def store(
        self,
        entry: SuperbasinEntry,
        row: int,
        positions: np.ndarray,
        types: np.ndarray,
        anchor: int,
    ) -> bool:
        """Store a chain built at a site; return whether it was stored.

        The key sphere is taken from the site (the entry state, about the
        trigger event's move atom `anchor`) and written to the entry's
        geometry (``key_positions``, ``key_species``) with the trigger row and
        key radius in its provenance. A build anchor and cell already recorded
        (:func:`record_build_site`) are not overwritten. The entry's geometry
        must hold the footprint (:func:`footprint_geometry`). Not stored (counted): geometry
        that fails :func:`geometry_problem` (``not_stored_bad_geometry``), an
        ``entry_id`` already in the store (``not_stored_duplicate_id``), a
        footprint wider than half the cell less `position_tol`
        (``not_stored_footprint_too_wide``), a sphere the cache refuses
        (``not_stored_outside``, ``not_stored_not_finite``), a key that pairs
        with a chain already in the bucket (``not_stored_duplicate``), or a
        full store (``not_stored_full``). A truncated basin
        (``provenance["cacheable"]`` false) is refused before any of those
        (``not_stored_truncated``).
        """
        if not chain_is_cacheable(entry.provenance):
            self.counts["not_stored_truncated"] += 1
            self.last_problem = UNCACHEABLE
            return False
        entry.check()
        if any(
            e.entry_id == entry.entry_id for b in self.buckets.values() for _, e in b
        ):
            self.counts["not_stored_duplicate_id"] += 1
            return False
        bad = geometry_problem(entry)
        if bad:
            self.counts["not_stored_bad_geometry"] += 1
            self.last_problem = bad
            return False
        footprint = np.asarray(entry.geometry["footprint_positions"])
        reach = float(np.linalg.norm(footprint, axis=1).max())
        if 2 * (reach + self.position_tol) >= self.cache.narrowest:
            self.counts["not_stored_footprint_too_wide"] += 1
            return False
        sphere = self.cache.sphere(positions, types, anchor)
        neighbors, field, saddle = self._key(anchor, len(positions))
        before = Counter(self.cache.counts)
        self.cache.store(int(row), sphere, neighbors, field, saddle, 0.0)
        for key, value in self.cache.counts.items():
            if key.startswith("not_stored") and value > before[key]:
                self.counts[key] += 1
                return False
        stored = self.cache.entries[int(row)][-1]
        self._record_key(entry, stored, int(row))
        self.buckets.setdefault(int(row), []).append((stored, entry))
        self.counts["stored"] += 1
        return True

    def store_saved(self, entry: SuperbasinEntry) -> bool:
        """Store a chain read back from disk, from its own key geometry.

        The key sphere (``key_positions``, ``key_species``) is placed about
        the cell's centre as a system of its own and stored under the entry's
        recorded trigger row, so the stored key is the saved one. The recorded
        build anchor and cell are left as they were read.
        """
        key = np.asarray(entry.geometry["key_positions"], dtype=float)
        species = np.asarray(entry.geometry["key_species"])
        anchor = int(np.argmin(np.linalg.norm(key, axis=1)))
        centre = 0.5 * self.cell.sum(axis=0)
        return self.store(
            entry, int(entry.provenance["trigger_row"]), key + centre, species, anchor
        )

    def lookup(
        self,
        row: int,
        positions: np.ndarray,
        types: np.ndarray,
        anchor: int,
    ) -> tuple[Optional[ChainHit], str]:
        """Look a chain up at a site; return the hit (or None) and the outcome.

        The outcome is ``"match"`` (a geometric match of key and footprint,
        not a verified hit), ``"miss <reason>"`` (`MISS_REASONS`) or
        ``"refused <reason>"`` (`REFUSAL_REASONS`), and is counted. A match
        carries the translation from the recorded build anchor
        (:func:`site_translation`), or none when the entry has no build site.
        """
        self.counts["lookups"] += 1
        if not self.buckets.get(int(row)):
            return self._miss("no_entry_for_row")
        sphere = self.cache.sphere(positions, types, anchor)
        if not sphere.finite:
            return self._miss("not_finite")
        neighbors, field, _ = self._key(anchor, 0)
        found = self.cache._find(int(row), sphere, neighbors, field)
        if found is None:
            return self._miss("key_unpaired")
        relative = relative_positions(positions, anchor, self.cell, self.pbc)
        site = Sphere(
            indices=np.arange(len(positions)),
            positions=relative,
            species=np.asarray(types),
        )
        first_reason = None
        for stored, pairing, turn in self._turns(int(row), sphere, found):
            entry = next(e for s, e in self.buckets[int(row)] if s is stored)
            footprint_atoms, reason = self._footprint(entry, site, turn)
            if footprint_atoms is None:
                first_reason = first_reason or reason
                continue
            index, deviation = cubic_index(turn)
            turned = not np.allclose(turn, np.eye(3), atol=1e-12)
            translation = site_translation(
                entry, positions[int(anchor)], turn, self.cell, self.pbc
            )
            self.counts["geometric_matches"] += 1
            if turned:
                self.counts["turned_geometric_matches"] += 1
            return (
                ChainHit(
                    entry=entry,
                    row=int(row),
                    turn=turn,
                    turned=turned,
                    key_atoms=sphere.indices[pairing],
                    footprint_atoms=footprint_atoms,
                    turn_index=index,
                    turn_deviation=deviation,
                    translation=translation,
                ),
                "match",
            )
        return self._refuse(first_reason)

    def _turns(
        self, row: int, sphere: Sphere, found: tuple
    ) -> Iterator[tuple[Any, np.ndarray, np.ndarray]]:
        """Yield (stored key, pairing, turn) for each admissible turn of each key.

        First the shared matcher's own pick T0. Then, so that the footprint can
        decide between turns the key alone cannot tell apart, every key in the
        bucket is tried from the starting turns g (each cubic operation, in the
        stored frame) and g T0 (each cubic operation composed with the
        matcher's pick, so a key symmetry is found in any site orientation),
        with the cache's ``_nearest`` and this module's ``_refit``:
        ``_nearest`` pairs the turned key within `TURN_SEARCH_BOUND`, ``_refit``
        gives the least-squares turn of that pairing (hand kept), and each of the start and the refit is admissible
        when ``_nearest`` pairs every key atom one to one within
        `position_tol`, the matcher's own acceptance for a turn. Each turn
        keeps its own key's pairing and is yielded once per key.
        """
        first_key, _, pairing, turn = found
        first = np.eye(3) if turn is None else np.asarray(turn)
        seen: dict[int, list[np.ndarray]] = {id(first_key): [first]}
        yield first_key, pairing, first
        starts = list(CUBIC_OPS) + [g @ first for g in CUBIC_OPS[1:]]
        for stored, _ in list(self.buckets.get(row, [])):
            if len(stored.species) != len(sphere.species):
                continue
            tried = seen.setdefault(id(stored), [])
            for start in starts:
                near = self.cache._nearest(stored, sphere, start, TURN_SEARCH_BOUND)
                if near is None:
                    continue
                refit = _refit(stored, sphere, near[1], start)
                for turn in (start, refit):
                    paired = self.cache._nearest(
                        stored, sphere, turn, self.position_tol
                    )
                    if paired is None:
                        continue
                    if any(np.allclose(turn, t, atol=1e-9) for t in tried):
                        continue
                    tried.append(turn)
                    yield stored, paired[1], turn

    def _footprint(
        self, entry: SuperbasinEntry, site: Sphere, turn: np.ndarray
    ) -> tuple[Optional[np.ndarray], str]:
        """Pair the entry's footprint at the site under `turn`.

        Returns the site atom paired with each footprint atom, or None and the
        refusal reason. Every footprint atom must pair (`position_tol`, the
        cache's ``_nearest``). Every other site atom must lie further than
        `margin` + `position_tol` from each turned validity core (the cores
        in the entry state and every represented transient state), by
        minimum-image distance: one inside `margin` is an extra atom, one in the band
        beyond it is an ambiguous boundary; both refuse.
        """
        footprint = _Footprint(
            np.asarray(entry.geometry["footprint_positions"]),
            np.asarray(entry.geometry["footprint_species"]),
        )
        paired = self.cache._nearest(footprint, site, turn, self.position_tol)
        if paired is None:
            return None, "footprint_unpaired"
        footprint_atoms = paired[1]
        margin = float(entry.footprint["margin_A"])
        cores = validity_centres(entry)[0]
        if margin > 0:
            depth = core_depth(site.positions, cores @ turn, self.cell, self.pbc)
            near = np.flatnonzero(depth < margin + self.position_tol)
            unpaired = np.setdiff1d(near, footprint_atoms)
            if unpaired.size:
                if np.any(depth[unpaired] < margin):
                    return None, "footprint_extra_atom"
                return None, "footprint_boundary_ambiguous"
        return footprint_atoms, ""

    def _miss(self, reason: str) -> tuple[None, str]:
        self.counts[f"misses_{reason}"] += 1
        return None, f"miss {reason}"

    def _refuse(self, reason: str) -> tuple[None, str]:
        self.counts[f"refused_{reason}"] += 1
        return None, f"refused {reason}"

    @staticmethod
    def map_field(hit: ChainHit, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the site atoms and displacements of a stored footprint field.

        `field` holds one displacement per footprint atom, (f, 3); it is
        turned by the hit and placed on the paired site atoms.
        """
        return hit.footprint_atoms, np.asarray(field) @ hit.turn

    def purge(self, rows: Iterable[int]) -> int:
        """Remove every chain that depends on a purged reference row.

        A chain depends on its bucket and on :func:`entry_dependencies` (trigger
        row, saddle rows, declared rows). Its key goes from the cache too.
        Returns how many chains went.
        """
        gone = {int(r) for r in rows}
        removed = 0
        for bucket in list(self.buckets):
            keep = []
            for stored, entry in self.buckets[bucket]:
                if bucket in gone or set(entry_dependencies(entry)) & gone:
                    cached = self.cache.entries.get(bucket, [])
                    self.cache.entries[bucket] = [e for e in cached if e is not stored]
                    removed += 1
                else:
                    keep.append((stored, entry))
            if keep:
                self.buckets[bucket] = keep
            else:
                del self.buckets[bucket]
                self.cache.entries.pop(bucket, None)
        self.counts["purged"] += removed
        return removed

    def same_state(
        self,
        a: tuple[np.ndarray, np.ndarray, int, float],
        b: tuple[np.ndarray, np.ndarray, int, float],
        energy_tol: float,
    ) -> tuple[bool, str, Optional[np.ndarray]]:
        """Return whether two states are the same, why, and the turn from a to b.

        Each state is (positions, types, anchor, energy in eV). They are the
        same when their energies agree within `energy_tol` and the key sphere
        about a's anchor pairs one to one, in any orientation, with the
        sphere about b's anchor at `position_tol`: the shared matcher on a
        throw-away cache of this store's settings (the builders' state
        identity, C2). The reason is ``"same"``, ``"energy"``,
        ``"not_finite"``, ``"not_stored <count>"`` or ``"unpaired"``.
        """
        pos_a, types_a, anchor_a, energy_a = a
        pos_b, types_b, anchor_b, energy_b = b
        if not abs(float(energy_a) - float(energy_b)) <= energy_tol:
            return False, "energy", None
        probe = EventCache(self.config, 0.0, self.cell, self.pbc, rcut=None)
        sphere_a = probe.sphere(pos_a, types_a, int(anchor_a))
        sphere_b = probe.sphere(pos_b, types_b, int(anchor_b))
        if not (sphere_a.finite and sphere_b.finite):
            return False, "not_finite", None
        neighbors, field, saddle = self._key(int(anchor_a), len(pos_a))
        probe.store(0, sphere_a, neighbors, field, saddle, 0.0)
        if not probe.entries.get(0):
            refused = ",".join(k for k, v in probe.counts.items() if v)
            return False, f"not_stored {refused}", None
        neighbors, field, _ = self._key(int(anchor_b), 0)
        found = probe._find(0, sphere_b, neighbors, field)
        if found is None:
            return False, "unpaired", None
        turn = found[3]
        return True, "same", np.eye(3) if turn is None else np.asarray(turn)

    def remove(self, entry: SuperbasinEntry) -> bool:
        """Remove one chain (and its key); return whether it was stored."""
        for bucket, pairs in list(self.buckets.items()):
            for k, (stored, held) in enumerate(pairs):
                if held is entry:
                    # by position, never by value (entries hold arrays)
                    del pairs[k]
                    cached = self.cache.entries.get(bucket, [])
                    self.cache.entries[bucket] = [e for e in cached if e is not stored]
                    if not pairs:
                        del self.buckets[bucket]
                    self.counts["removed"] += 1
                    return True
        return False

    def take_step_info(self) -> dict[str, int]:
        """Return this step's counts: lookups, geometric matches, misses, refusals."""
        info = {key: int(value) for key, value in sorted(self.counts.items())}
        self.counts.clear()
        return info


@dataclass
class _Footprint:
    """The fields of a stored footprint the cache's ``_nearest`` reads."""

    positions: np.ndarray
    species: np.ndarray
