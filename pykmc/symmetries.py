"""Module for detecting unique symmetry of an atomic environment based on atomic displacements."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import ira_mod
import numpy as np
from scipy.spatial import cKDTree

from .utils.geometry import minimum_image

# All 32 3D crystallographic point groups have order in this set.
VALID_POINT_GROUP_ORDERS: frozenset[int] = frozenset({1, 2, 3, 4, 6, 8, 12, 16, 24, 48})
# Hard upper cap on SOFI Hausdorff tolerance (A) to avoid merging distinct
# structures or overflowing IRA's 400-operation static buffer.
MAX_SOFI_SYM_THR: float = 0.5
ORTHO_TOL: float = 1e-4


@dataclass
class VolumeSymmetry:
    """Point-group symmetry found by IRA SOFI on one defect volume.

    Attributes
    ----------
    origin : np.ndarray
        Defect-cluster centroid used as SOFI origin, (3,), A.
    defect_atoms : np.ndarray
        Sorted full-system indices of the non-crystal atoms in the cluster.
    cut_atoms : np.ndarray
        Sorted full-system indices of atoms in the union-of-spheres cut.
    matrices : np.ndarray
        Unique orthogonal symmetry matrices, (n_sym, 3, 3), identity first.
    point_group : str
        Schoenflies point-group symbol returned by SOFI (or ``"C1"`` on refusal).
    n_sym : int
        Number of operations in ``matrices``.
    max_dhausdorff : float
        Largest Hausdorff distance (A) reported by SOFI across its operations.
    elapsed_s : float
        Wall time (s) spent inside ``ira_mod.SOFI().compute``.
    refusal : Optional[str]
        None if SOFI succeeded and passed self-checks; otherwise a named
        refusal reason and ``matrices`` falls back to ``[I]``.

    """

    origin: np.ndarray
    defect_atoms: np.ndarray
    cut_atoms: np.ndarray
    matrices: np.ndarray
    point_group: str
    n_sym: int
    max_dhausdorff: float
    elapsed_s: float
    refusal: Optional[str] = None


def _narrowest_periodic_width(cell: np.ndarray, pbc: np.ndarray) -> float:
    """Return the smallest perpendicular width (A) along any periodic cell axis."""
    volume = abs(float(np.linalg.det(cell)))
    narrowest = float(np.inf)
    for axis in range(3):
        if pbc[axis]:
            area = float(
                np.linalg.norm(np.cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3]))
            )
            narrowest = min(narrowest, volume / area)
    return narrowest


def _cluster_defect_atoms(
    positions: np.ndarray,
    defect_atoms: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    link_radius: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group defect atoms into PBC-connected clusters and unwrap each via BFS."""
    ordered = np.unique(np.asarray(defect_atoms, dtype=int))
    if len(ordered) == 0:
        return []
    pos = positions[ordered]
    visited = np.zeros(len(ordered), dtype=bool)
    clusters: list[tuple[np.ndarray, np.ndarray]] = []
    for start in range(len(ordered)):
        if visited[start]:
            continue
        visited[start] = True
        queue = [start]
        members = [start]
        unwrapped = {start: pos[start].copy()}
        while queue:
            u = queue.pop(0)
            rel, dists = minimum_image(pos - pos[u], cell, pbc)
            for v in np.flatnonzero((dists <= link_radius) & ~visited):
                vi = int(v)
                visited[vi] = True
                unwrapped[vi] = unwrapped[u] + rel[vi]
                members.append(vi)
                queue.append(vi)
        members.sort()
        idx_arr = ordered[members]
        pts_arr = np.array([unwrapped[m] for m in members], dtype=float)
        clusters.append((idx_arr, pts_arr))
    return clusters


def _identity_first_unique(matrices: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Return deduplicated orthogonal matrices with the identity at index 0."""
    unique = [np.eye(3, dtype=float)]
    for mat in matrices:
        if any(np.max(np.abs(mat - prev)) <= tol for prev in unique):
            continue
        unique.append(np.asarray(mat, dtype=float))
    return np.asarray(unique, dtype=float)


def _maps_cut_within_tol(
    rel_cut: np.ndarray,
    cut_types: np.ndarray,
    tree: cKDTree,
    mat: np.ndarray,
    tol: float,
) -> bool:
    """Return whether ``mat`` maps ``rel_cut`` bijectively onto itself within ``tol``."""
    dists, idx = tree.query(rel_cut @ mat.T, distance_upper_bound=tol + 1e-6)
    if not np.all(np.isfinite(dists)):
        return False
    if len(np.unique(idx)) != len(rel_cut):
        return False
    return bool(np.all(cut_types[idx] == cut_types))


def _refused_volume(
    origin: np.ndarray,
    defect_atoms: np.ndarray,
    cut_atoms: np.ndarray,
    reason: str,
    elapsed_s: float = 0.0,
) -> VolumeSymmetry:
    """Construct a C1 fallback VolumeSymmetry carrying a named refusal."""
    return VolumeSymmetry(
        origin=np.asarray(origin, dtype=float),
        defect_atoms=np.asarray(defect_atoms, dtype=int),
        cut_atoms=np.asarray(cut_atoms, dtype=int),
        matrices=np.eye(3, dtype=float)[None, :, :],
        point_group="C1",
        n_sym=1,
        max_dhausdorff=0.0,
        elapsed_s=float(elapsed_s),
        refusal=reason,
    )


def compute_volume_symmetries(
    positions: np.ndarray,
    types: list | np.ndarray,
    defect_atoms: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cut_radius: float = 4.4,
    sym_thr: float = 0.1,
) -> list[VolumeSymmetry]:
    """Compute volume-level SOFI point groups for each connected defect cluster.

    Non-crystal ``defect_atoms`` are clustered into PBC-connected components
    within ``cut_radius``. Each cluster is unwrapped by BFS, centred on its
    defect centroid (which lies on every mirror plane of a symmetric defect),
    cut as the union of spheres of radius ``cut_radius`` around its defect
    atoms, and passed to ``ira_mod.SOFI().compute``. Any cluster failing
    geometry or group-order self-checks returns a safe ``C1`` fallback with a
    named ``refusal``.

    Parameters
    ----------
    positions : np.ndarray
        Full-system atomic positions, (N, 3), A.
    types : list or np.ndarray
        Per-atom species labels, length N.
    defect_atoms : np.ndarray
        Full-system indices of non-crystal (defect) atoms.
    cell : np.ndarray
        Simulation cell, (3, 3), A.
    pbc : np.ndarray
        Boolean periodicity per axis, (3,).
    cut_radius : float, optional
        Radius (A) of the union-of-spheres cut around each defect atom.
    sym_thr : float, optional
        Hausdorff tolerance (A) for SOFI, in ``(0, 0.5]``.

    Returns
    -------
    list[VolumeSymmetry]
        One :class:`VolumeSymmetry` per connected defect cluster.

    Raises
    ------
    ValueError
        If ``cut_radius <= 0`` or ``sym_thr`` is outside ``(0, 0.5]``.

    """
    if cut_radius <= 0.0 or not np.isfinite(cut_radius):
        raise ValueError(
            f"sofi cut_radius must be positive and finite, got {cut_radius}"
        )
    if sym_thr <= 0.0 or sym_thr > MAX_SOFI_SYM_THR or not np.isfinite(sym_thr):
        raise ValueError(
            f"sofi sym_thr must be in (0, {MAX_SOFI_SYM_THR}], got {sym_thr}"
        )

    pos = np.asarray(positions, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,)).copy()
    defect_arr = np.asarray(defect_atoms, dtype=int)

    if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(cell_arr)):
        return [
            _refused_volume(
                np.zeros(3), defect_arr, np.empty(0, dtype=int), "not_finite"
            )
        ]

    narrowest = _narrowest_periodic_width(cell_arr, pbc_arr)
    # Link at 2 * cut_radius so any two defect atoms whose cut spheres could
    # share an atom merge into one volume, guaranteeing disjoint cluster cuts.
    clusters = _cluster_defect_atoms(
        pos, defect_arr, cell_arr, pbc_arr, 2.0 * cut_radius
    )
    if not clusters:
        return []

    types_arr = np.asarray(types)
    sofi = ira_mod.SOFI()
    results: list[VolumeSymmetry] = []

    for cl_idx, cl_unwrapped in clusters:
        origin = cl_unwrapped.mean(axis=0)
        cl_rel = cl_unwrapped - origin
        max_cl_r = float(np.linalg.norm(cl_rel, axis=1).max())
        if 2.0 * max_cl_r >= narrowest:
            results.append(
                _refused_volume(
                    origin, cl_idx, np.empty(0, dtype=int), "cluster_spans_cell"
                )
            )
            continue
        if 2.0 * (max_cl_r + cut_radius) >= narrowest:
            results.append(
                _refused_volume(
                    origin, cl_idx, np.empty(0, dtype=int), "volume_spans_cell"
                )
            )
            continue

        rel_all, dist_origin = minimum_image(pos - origin, cell_arr, pbc_arr)
        cand = np.flatnonzero(dist_origin <= max_cl_r + cut_radius + 1e-6)
        if len(cand) < 2:
            results.append(_refused_volume(origin, cl_idx, cand, "too_few_atoms"))
            continue

        cand_rel = rel_all[cand]
        min_d = np.linalg.norm(cand_rel[:, None, :] - cl_rel[None, :, :], axis=2).min(
            axis=1
        )
        inside = min_d <= cut_radius + 1e-9
        cut_atoms = cand[inside]
        rel_cut = cand_rel[inside]
        if len(cut_atoms) < 2:
            results.append(_refused_volume(origin, cl_idx, cut_atoms, "too_few_atoms"))
            continue

        cut_types_arr = types_arr[cut_atoms]
        cut_types = cut_types_arr.tolist()
        t0 = time.perf_counter()
        try:
            sym = sofi.compute(
                len(cut_atoms),
                cut_types,
                rel_cut,
                float(sym_thr),
                origin=np.zeros(3, dtype=float),
            )
        except ValueError as err:
            msg = str(err).lower()
            reason = (
                "sofi_overflow"
                if any(tok in msg for tok in ("exceed", "400", "list size", "overflow"))
                else "sofi_failed"
            )
            results.append(
                _refused_volume(
                    origin,
                    cl_idx,
                    cut_atoms,
                    reason,
                    elapsed_s=time.perf_counter() - t0,
                )
            )
            continue
        elapsed = time.perf_counter() - t0

        n_sym = int(sym.n_sym)
        if n_sym not in VALID_POINT_GROUP_ORDERS:
            results.append(
                _refused_volume(
                    origin, cl_idx, cut_atoms, "invalid_group_order", elapsed_s=elapsed
                )
            )
            continue

        mats = np.asarray(sym.matrix, dtype=float)
        if mats.ndim != 3 or mats.shape[1:] != (3, 3) or not np.all(np.isfinite(mats)):
            results.append(
                _refused_volume(
                    origin, cl_idx, cut_atoms, "non_orthogonal", elapsed_s=elapsed
                )
            )
            continue

        eye = np.eye(3, dtype=float)
        ortho_err = float(
            np.max(np.abs(np.matmul(np.swapaxes(mats, 1, 2), mats) - eye))
        )
        if ortho_err > ORTHO_TOL:
            results.append(
                _refused_volume(
                    origin, cl_idx, cut_atoms, "non_orthogonal", elapsed_s=elapsed
                )
            )
            continue

        unique_mats = _identity_first_unique(mats)
        if (
            len(unique_mats) != n_sym
            or len(unique_mats) not in VALID_POINT_GROUP_ORDERS
        ):
            results.append(
                _refused_volume(
                    origin, cl_idx, cut_atoms, "invalid_group_order", elapsed_s=elapsed
                )
            )
            continue

        cut_tree = cKDTree(rel_cut)
        if not all(
            _maps_cut_within_tol(rel_cut, cut_types_arr, cut_tree, mat, float(sym_thr))
            for mat in unique_mats
        ):
            results.append(
                _refused_volume(
                    origin, cl_idx, cut_atoms, "cut_mapping_failed", elapsed_s=elapsed
                )
            )
            continue

        max_dh = float(np.max(sym.dHausdorff)) if len(sym.dHausdorff) else 0.0
        results.append(
            VolumeSymmetry(
                origin=origin,
                defect_atoms=cl_idx,
                cut_atoms=cut_atoms,
                matrices=unique_mats,
                point_group=str(sym.pg),
                n_sym=n_sym,
                max_dhausdorff=max_dh,
                elapsed_s=elapsed,
                refusal=None,
            )
        )

    # Guard against any floating-point boundary overlap between accepted cuts.
    atom_owner: dict[int, int] = {}
    overlapping: set[int] = set()
    for idx, vol in enumerate(results):
        if vol.refusal is not None:
            continue
        for atom in vol.cut_atoms:
            key = int(atom)
            if key in atom_owner:
                overlapping.add(atom_owner[key])
                overlapping.add(idx)
            else:
                atom_owner[key] = idx
    for idx in overlapping:
        vol = results[idx]
        results[idx] = _refused_volume(
            vol.origin,
            vol.defect_atoms,
            vol.cut_atoms,
            "overlapping_cuts",
            elapsed_s=vol.elapsed_s,
        )

    return results


def unique_symmetries(
    initial_positions: np.ndarray,
    final_positions: np.ndarray,
    sym_thr: float,
    types: list = None,
    origin: np.ndarray = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Identify the unique symmetry operations of an event based on atomic displacements.

    This function computes all the symmetry operations of the initial configuration using `ira_mod`,
    then filters out equivalent operations by comparing the associated atomic displacements after applying the symmetries.

    Parameters
    ----------
    initial_positions : np.ndarray
        Initial atomic positions (N, 3).
    final_positions : np.ndarray
        Final atomic positions (N, 3).
    sym_thr : float
        Symmetry tolerance threshold for the `ira_mod` symmetry detection.
    types : list, optional
        Element types for each atom. When provided, symmetry detection respects
        element types (fewer symmetries for multi-element systems).
    origin : np.ndarray, optional
        Point (3,) used by SOFI as the origin of the symmetry operations,
        typically the position of the central atom. When None, SOFI uses the
        geometric center of `initial_positions`.

    Returns
    -------
    sym_matrix : list[np.ndarray]
        Arrays of unique 3,3 symmetry rotation matrices, including the identity. Shape: (M, 3, 3).
    sym_perm : list[np.ndarray]
        Arrays of corresponding atom index permutations for each symmetry. Shape: (M, N),
        where M is the number of unique symmetries and N the number of atoms.

    """
    # Find all symmetries of initial_positions
    nat = len(initial_positions)
    typ = list(types) if types is not None else nat * [1]

    sofi = ira_mod.SOFI()
    sym = sofi.compute(
        nat, typ, initial_positions, sym_thr, origin=origin
    )  # sym data ira object

    # Find unique symmetries
    # Displacment event matrix
    displacements = initial_positions - final_positions

    unique_displacements = [displacements]
    unique_sym_index = []

    for i in range(len(sym.matrix)):  # Loop over all symmetries
        is_duplicated = False
        # Apply symmetry to displacements event matrix
        new_displacements = displacements @ sym.matrix[i].T
        new_displacements = new_displacements[sym.perm[i]]

        for disp in unique_displacements:  # Check if alreay in unique_displacements
            if np.allclose(disp, new_displacements, atol=1e-2, rtol=0):
                is_duplicated = True
                break

        if not is_duplicated:  # if new unique symmetry
            unique_sym_index.append(i)  # add symmtry to unique
            unique_displacements.append(new_displacements)

    # unique symetries and add identity :
    sym_matrix = np.concatenate(
        [[np.eye(3)]] + [[sym.matrix[i]] for i in unique_sym_index], axis=0
    )
    # associated permutation :
    sym_perm = np.array([np.arange(nat)] + [sym.perm[i] for i in unique_sym_index])
    return sym_matrix, sym_perm
