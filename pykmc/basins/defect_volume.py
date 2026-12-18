"""Whole-defect union volume for one basin step.

The volume is the union of spheres of one radius about the atoms the classifier
labels noncrystal, taken before ``neighbors_add``. A basin computes it once, at
entry, and holds it. It limits which central atoms get connectivity rows. It
does not limit relaxation. The influence zone is that volume plus one cutoff:
every atom within the cutoff of a volume atom, by the minimum image.
"""

from __future__ import annotations

import numpy as np

from pykmc.utils.geometry import minimum_image, minimum_image_distance

# Centres per minimum-image batch. A batch of this size on a 235,335-atom cell
# is a few tens of megabytes.
_CENTRE_BATCH = 8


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
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    points = np.asarray(positions, dtype=float)
    for i, left in enumerate(ids):
        for j in range(i + 1, len(ids)):
            distance = minimum_image_distance(points[left], points[ids[j]], cell, pbc)
            if distance <= radius:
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
    n_atoms = len(positions)
    if centres.size == 0:
        return np.array([], dtype=int)
    inside = np.zeros(n_atoms, dtype=bool)
    points = np.asarray(positions, dtype=float)
    for start in range(0, centres.size, _CENTRE_BATCH):
        block = centres[start : start + _CENTRE_BATCH]
        delta = points[None, :, :] - points[block, None, :]
        distances = np.asarray(
            minimum_image(delta.reshape(-1, 3), cell, pbc)[1], dtype=float
        ).reshape(block.size, n_atoms)
        inside |= np.any(distances <= radius, axis=0)
    return np.flatnonzero(inside)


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
