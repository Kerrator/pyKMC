"""Whole-defect geometry shared by independent basin and search selections."""

from __future__ import annotations

from dataclasses import dataclass, fields
import logging
from typing import Iterable, Sequence

import numpy as np

from ..utils.geometry import minimum_image
from .defect_surface import DefectSurface, fit_surface
from .labels import Label
from .strategies.union_core_shell import (
    UnionCoreShell,
    UnionCoreShellParams,
    surface_distance,
)


def centre_components(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
    centres: np.ndarray,
    radius: float,
) -> tuple[frozenset[int], ...]:
    """Group noncrystal centres that a union-radius chain joins into one defect.

    Two centres are linked when their minimum-image distance is at most
    `radius`. The link is transitive. Groups follow the order of `centres`.
    """
    ids = [int(i) for i in np.asarray(centres, dtype=int).reshape(-1)]
    points = np.asarray(positions, dtype=float)[ids]

    def links() -> Iterable[tuple[int, int]]:
        for i, point in enumerate(points[:-1]):
            _, distances = minimum_image(points[i + 1 :] - point, cell, pbc)
            for j in np.flatnonzero(np.asarray(distances) <= radius) + i + 1:
                yield i, int(j)

    return _connected(ids, links())


def _connected(
    ids: Sequence[int], links: Iterable[tuple[int, int]]
) -> tuple[frozenset[int], ...]:
    """Return connected sets of IDs in first-encounter order."""
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    order: list[int] = []
    for i, centre in enumerate(ids):
        root = find(i)
        if root not in groups:
            order.append(root)
            groups[root] = []
        groups[root].append(centre)
    return tuple(frozenset(groups[root]) for root in order)


def union_atom_ids(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
    centres: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Return the atom indices within `radius` of any centre, minimum image.

    An atom at distance `radius` is included. The centres themselves are
    included. An empty centre list returns an empty index array.

    Parameters
    ----------
    positions : np.ndarray
        Cartesian positions, shape (N, 3).
    cell : np.ndarray
        3x3 cell, row-wise lattice vectors.
    pbc : np.ndarray or bool
        Which cell vectors are periodic.
    centres : np.ndarray
        Integer indices of the sphere centres.
    radius : float
        Sphere radius, in the same length unit as `positions`.

    Returns
    -------
    np.ndarray
        Sorted unique atom indices, dtype int.

    """
    centres = np.asarray(centres, dtype=int).reshape(-1)
    points = np.asarray(positions, dtype=float)
    return np.flatnonzero(
        surface_distance(points, points[centres], radius, cell, pbc) <= 0
    )


def influence_zone_ids(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
    volume_ids: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Return the volume plus one cutoff.

    An atom is in the zone when its minimum-image distance to any volume atom
    is at most `cutoff`. Every volume atom is in the zone.

    Parameters
    ----------
    positions : np.ndarray
        Cartesian positions, shape (N, 3).
    cell : np.ndarray
        3x3 cell, row-wise lattice vectors.
    pbc : np.ndarray or bool
        Which cell vectors are periodic.
    volume_ids : np.ndarray
        Atom indices of the whole-defect volume.
    cutoff : float
        The one interaction cutoff, in the same length unit as `positions`.

    Returns
    -------
    np.ndarray
        Sorted unique atom indices, dtype int.

    """
    return union_atom_ids(positions, cell, pbc, volume_ids, cutoff)


def _distance(  # noqa: PLR0913
    x: np.ndarray,
    centres: np.ndarray,
    radius: float,
    surfaces: tuple[DefectSurface, ...],
    cell: np.ndarray,
    pbc: np.ndarray | bool,
) -> np.ndarray:
    """Evaluate the same group envelope for selection and excursion checks."""
    if not surfaces:
        return surface_distance(x, centres, radius, cell, pbc)
    nearest = np.full(len(x), np.inf)
    for surface in surfaces:
        np.minimum(nearest, surface.distances(x, cell, pbc), out=nearest)
    return nearest - radius


@dataclass(frozen=True, eq=False)
class DefectSelection:
    """A single execution group's selection in one relaxed state.

    All indices are global and sorted. The atom map includes fixed atoms
    within a margin plus two force cutoffs. The centres never follow the
    moving atoms. A key identifies this selection within the state.
    """

    atom_map: np.ndarray
    frozen: np.ndarray
    movable: np.ndarray
    centres: np.ndarray
    radius: float
    margin: float
    cutoff: float
    group_id: int
    component_ids: tuple[int, ...]
    _slack2: np.ndarray
    mode: str = "union"
    surfaces: tuple[DefectSurface, ...] = ()

    @property
    def fallback_reason(self) -> str | None:
        """Identify components that reverted to the union and why."""
        return (
            ", ".join(
                f"component {i} {s.fallback_reason}"
                for i, s in zip(self.component_ids, self.surfaces, strict=False)
                if s.fallback_reason
            )
            or None
        )

    def __post_init__(self) -> None:
        """Snapshot all arrays on immutable buffers, independent of the source."""
        for name in ("atom_map", "frozen", "movable", "centres", "_slack2"):
            a = getattr(self, name)
            snapshot = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
            object.__setattr__(self, name, snapshot)

    def __reduce__(self) -> tuple:
        """Restore the same read-only arrays after MPI serialization."""
        return type(self), tuple(getattr(self, f.name) for f in fields(self))

    @property
    def key(self) -> tuple:
        """Identify the domain by its fixed geometry and held atoms."""
        return (
            self.mode,
            self.group_id,
            self.surfaces,
            self.radius,
            self.margin,
            self.cutoff,
            self.centres.tobytes(),
            self.atom_map.tobytes(),
            self.frozen.tobytes(),
        )

    def within_margin(
        self,
        x: np.ndarray,
        start: np.ndarray,
        cell: np.ndarray,
        pbc: bool | np.ndarray,
    ) -> bool:
        """Check the current movable rows against the fixed excursion surface.

        The triangle inequality proves acceptance for short displacements.
        For all other rows, including wrapped, inward or tangential motion,
        test the fixed surfaces of all components in the group.
        """
        delta = x - start
        safe = np.einsum("ij,ij->i", delta, delta) <= self._slack2
        if safe.all():
            return True
        distance = _distance(
            x[~safe], self.centres, self.radius, self.surfaces, cell, pbc
        )
        return bool(np.all(distance <= self.margin))


@dataclass(frozen=True)
class DefectVolumes:
    """Physical components and the execution groups that cover them."""

    components: tuple[frozenset[int], ...]
    groups: tuple[DefectSelection, ...]

    def for_site(self, atom: int) -> DefectSelection | None:
        """Resolve a defect atom or return None for the per-site fallback."""
        for group in self.groups:
            if any(atom in self.components[i] for i in group.component_ids):
                return group
        return None


def build_defect_volumes(  # noqa: PLR0913
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: bool | np.ndarray,
    centres: Sequence[int] | np.ndarray,
    *,
    radius: float,
    margin: float,
    cutoff: float,
    component_radius: float,
    frozen: Sequence[int] | np.ndarray = (),
    mode: str = "union",
) -> DefectVolumes:
    """Build shared domains from the pre-expansion noncrystal indices.

    Fit each physical component before merging touching excursion regions.
    Overlapping fixed shells alone cannot join separate defects.
    """
    if (
        not all(0 < r < np.inf for r in (radius, cutoff, component_radius))
        or not 0 <= margin < np.inf
    ):
        raise ValueError("Invalid defect volume radius, margin or cutoff")
    if mode not in ("union", "centred", "shaped"):
        raise ValueError(f"Unknown defect volume mode {mode!r}")
    cell = np.asarray(cell, dtype=float)
    points = np.asarray(positions, dtype=float)
    ids = np.unique(np.asarray(centres, dtype=int))
    held = np.zeros(len(points), dtype=bool)
    fixed = np.asarray(frozen, dtype=int)
    if np.any(ids < 0) or np.any(ids >= len(points)) or np.any(fixed < 0):
        raise IndexError("defect centre or frozen atom outside the system")
    held[fixed] = True
    components = centre_components(points, cell, pbc, ids, component_radius)
    reach = 2 * (radius + margin)
    fits = ()
    if mode == "union":
        merged = centre_components(points, cell, pbc, ids, max(component_radius, reach))
        grouping = [
            tuple(i for i, c in enumerate(components) if c <= group) for group in merged
        ]
    else:
        fits = tuple(
            fit_surface(points[sorted(c)], cell, pbc, component_radius, mode)
            for c in components
        )
        links = (
            (i, j)
            for i, surface in enumerate(fits)
            for j in range(i + 1, len(fits))
            if surface.overlaps(fits[j], cell, pbc, reach)
        )
        grouping = [tuple(sorted(c)) for c in _connected(range(len(fits)), links)]
    groups = []
    for j, members in enumerate(grouping):
        group = frozenset().union(*(components[i] for i in members))
        surfaces = tuple(fits[i] for i in members) if fits else ()
        shape = UnionCoreShell(
            UnionCoreShellParams(
                centres=points[sorted(group)],
                core_radius=radius,
                shell_thickness=margin + 2 * cutoff,
            )
        )
        distance = _distance(points, shape.centres, radius, surfaces, cell, pbc)
        zones = shape.zones(distance)
        inside = zones != Label.OUTSIDE
        moving = (zones == Label.CORE) & ~held
        groups.append(
            DefectSelection(
                atom_map=np.flatnonzero(inside),
                frozen=np.flatnonzero(inside & ~moving),
                movable=np.flatnonzero(moving),
                centres=shape.centres,
                radius=radius,
                margin=margin,
                cutoff=cutoff,
                group_id=j,
                component_ids=members,
                mode=mode if any(s.kind != "union" for s in surfaces) else "union",
                surfaces=surfaces,
                _slack2=np.square(margin - distance[moving]),
            )
        )
        if reason := groups[-1].fallback_reason:
            logging.getLogger("log").warning(
                "Defect volume %s fell back to union for %s", mode, reason
            )
    return DefectVolumes(components, tuple(groups))
