"""Module containing function to apply geometric transformations."""

__all__ = [
    "transform_positions",
    "translate",
    "push_towards",
    "compute_delr",
    "per_atom_displacement",
    "minimum_image",
    "minimum_image_distance",
    "minimum_image_vector",
    "unwrap_relative_to",
]
import functools
import itertools
from collections.abc import Sequence
from fractions import Fraction

import ase.geometry
import numpy as np


def transform_positions(
    positions: np.ndarray,
    transformation_matrix: np.ndarray,
    translation_matrix: np.ndarray,
    permutation_matrix: np.ndarray,
) -> np.ndarray:
    """Apply rotation, translation and permutation to all positions.

    Parameters
    ----------
    positions : np.ndarray
        positions to transform.
    transformation_matrix : np.ndarray
        transformation matrix (e.g. rotation).
    translation_matrix : np.ndarray
        translation matrix
    permutation_matrix : np.ndarray
        permutation matrix.

    Returns
    -------
    np.ndarray
        The transformed positions.

    """
    transform_positions = positions @ transformation_matrix.T + translation_matrix
    return transform_positions[permutation_matrix]


def translate(
    positions: np.ndarray, displacement: np.ndarray, cell: np.ndarray
) -> np.ndarray:
    """Translate atomic positions by a displacement vector and apply periodic wrapping.

    Parameters
    ----------
    positions : np.ndarray
        Array of atomic positions with shape (N, 3), where N is the number of atoms.
    displacement : np.ndarray
        Displacement vector of shape (3,) to be added to each position.
    cell : np.ndarray
        Simulation cell (3x3 matrix) defining the periodic boundaries.

    Returns
    -------
    np.ndarray
        Translated and wrapped atomic positions, same shape as the input `positions`.

    """
    positions += displacement
    positions = ase.geometry.wrap_positions(positions=positions, cell=cell, pbc=True)
    positions[positions < 0] = 0
    return positions


def push_towards(
    current_positions,
    target_positions,
    fraction=0.1,
    cell=None,
    pbc: bool | Sequence[bool] | np.ndarray = True,
):
    displacement = target_positions - current_positions

    if cell is not None:
        displacement, _ = minimum_image(displacement, cell, pbc)
        # unwrap target
        target_positions_unwrapped = current_positions + displacement
    else:
        target_positions_unwrapped = target_positions

    new_positions = current_positions + fraction * (
        target_positions_unwrapped - current_positions
    )

    if cell is not None:
        new_positions = ase.geometry.wrap_positions(
            positions=new_positions, cell=cell, pbc=pbc
        )
    return new_positions


def compute_delr(
    positions_1, positions_2, cell=None, pbc: bool | Sequence[bool] | np.ndarray = True
):
    displacements = positions_2 - positions_1

    if cell is not None:
        # apply pbc
        _, distances = minimum_image(displacements, cell, pbc)
    else:
        distances = np.linalg.norm(displacements, axis=1)

    # Retour du déplacement maximum
    delr = np.max(distances)

    return delr


def per_atom_displacement(
    positions_pre: np.ndarray,
    positions_post: np.ndarray,
    cell: np.ndarray,
    pbc: bool | Sequence[bool] | np.ndarray = True,
) -> np.ndarray:
    """Per-atom minimum-image displacement magnitude, for any cell.

    Same distances as `compute_delr`, but returns the full per-atom array
    instead of just the maximum.

    Parameters
    ----------
    positions_pre : np.ndarray
        Shape (N, 3) positions before the displacement.
    positions_post : np.ndarray
        Shape (N, 3) positions after the displacement.
    cell : np.ndarray
        3x3 simulation cell (row-wise lattice vectors).
    pbc : bool or sequence of 3 bool
        Which cell vectors are periodic.

    Returns
    -------
    np.ndarray
        Shape (N,) of per-atom displacement magnitudes in Angstroms.

    """
    _, distances = minimum_image(positions_post - positions_pre, cell, pbc)
    return distances


def minimum_image(
    vectors: np.ndarray,
    cell: np.ndarray,
    pbc: bool | Sequence[bool] | np.ndarray = True,
) -> tuple[np.ndarray, np.ndarray | float]:
    """Return the shortest periodic image of each separation vector.

    Exact for every cell pyKMC accepts: orthorhombic or triclinic, in any
    orientation and with any tilt, periodic along three, two, one or none of
    the cell vectors. Same call and return as `ase.geometry.find_mic`.

    Parameters
    ----------
    vectors : np.ndarray
        Shape (3,) or (N, 3) separation vectors, e.g. ``positions - center``.
        Not modified.
    cell : np.ndarray
        3x3 simulation cell (row-wise lattice vectors).
    pbc : bool or sequence of 3 bool
        Which cell vectors are periodic. A zero cell vector is never periodic.

    Returns
    -------
    images : np.ndarray
        Shape of `vectors`. Each vector moved by a sum of periodic cell
        vectors to its shortest image. The component outside the span of the
        periodic cell vectors is unchanged.
    lengths : np.ndarray or float
        Shape (N,), or a float for a single vector. Length of each image.

    Notes
    -----
    A vector exactly halfway between two images has two shortest images; either
    one may be returned.

    Periodic cell vectors that lie along Cartesian axes are wrapped axis by
    axis. Any other cell is first reduced to its shortest basis (done once per
    cell and cached). Rounding the coordinates in that basis gives the shortest
    image of every vector shorter than half the shortest lattice vector. The
    others are compared with their neighbouring images until none is shorter:
    for a reduced basis those neighbours are enough.

    """
    cell = np.ascontiguousarray(cell, dtype=float)
    periodic = np.logical_and(pbc, cell.any(axis=1))
    images = np.array(vectors, dtype=float, ndmin=2)

    axes = np.flatnonzero(periodic)
    if axes.size:
        rows = cell[axes]
        box = rows[np.arange(axes.size), axes]
        if box.all() and np.count_nonzero(rows) == axes.size:
            for axis, length in zip(axes, box, strict=True):
                images[:, axis] -= length * np.round(images[:, axis] / length)
        else:
            _wrap_to_reduced_lattice(images, cell.tobytes(), tuple(periodic.tolist()))

    lengths = np.linalg.norm(images, axis=1)
    if np.ndim(vectors) == 1:
        return images[0], float(lengths[0])
    return images, lengths


@functools.lru_cache(maxsize=32)
def _reduced_lattice(
    cell_bytes: bytes, periodic: tuple[bool, bool, bool]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the reduced periodic basis of a cell and its neighbour vectors.

    Parameters
    ----------
    cell_bytes : bytes
        The 3x3 float64 cell as bytes, so that the result can be cached.
    periodic : tuple of 3 bool
        Which cell vectors are periodic.

    Returns
    -------
    basis : np.ndarray
        Shape (d, 3). Minkowski-reduced basis of the d periodic cell vectors.
    to_coordinates : np.ndarray
        Shape (3, d). ``vectors @ to_coordinates`` are the coordinates, in
        `basis`, of the part of each vector that lies in the span of `basis`.
    neighbours : np.ndarray
        Shape (3**d - 1, 3). Sums of the basis vectors with coefficients
        -1, 0 or 1, without the zero vector.
    neighbours_norm2 : np.ndarray
        Shape (3**d - 1,). Squared lengths of `neighbours`.
    transform : np.ndarray
        Integer coefficients of the reduced basis in the original periodic basis.

    """
    cell = np.frombuffer(cell_bytes).reshape(3, 3)
    mask = np.array(periodic)
    basis = cell[mask]
    transform = np.eye(len(basis), dtype=int)
    if len(basis) > 1:
        reduced, operation = ase.geometry.minkowski_reduce(
            ase.geometry.complete_cell(cell), pbc=mask
        )
        basis = np.asarray(reduced)[mask]
        transform = operation[np.ix_(mask, mask)]
    coefficients = np.array(
        [c for c in itertools.product((-1, 0, 1), repeat=len(basis)) if any(c)]
    )
    neighbours = coefficients @ basis
    return (
        basis,
        np.linalg.pinv(basis),
        neighbours,
        np.einsum("ij,ij->i", neighbours, neighbours),
        transform,
    )


def _wrap_to_reduced_lattice(
    images: np.ndarray, cell_bytes: bytes, periodic: tuple[bool, bool, bool]
) -> None:
    """Move each vector to its shortest image, in place, for any cell.

    Parameters
    ----------
    images : np.ndarray
        Shape (N, 3) float vectors, overwritten with their shortest images.
    cell_bytes : bytes
        The 3x3 float64 cell as bytes.
    periodic : tuple of 3 bool
        Which cell vectors are periodic.

    """
    basis, to_coordinates, neighbours, neighbours_norm2, _ = _reduced_lattice(
        cell_bytes, periodic
    )
    images -= np.round(images @ to_coordinates) @ basis

    shortest2 = neighbours_norm2.min()
    todo = np.flatnonzero(np.einsum("ij,ij->i", images, images) >= 0.25 * shortest2)
    while todo.size:
        # |v - n|^2 - |v|^2 for each neighbour n: negative where v - n is shorter
        change = neighbours_norm2 - 2.0 * (images[todo] @ neighbours.T)
        best = np.argmin(change, axis=1)
        shorter = change[np.arange(todo.size), best] < -1e-12 * shortest2
        todo, best = todo[shorter], best[shorter]
        images[todo] -= neighbours[best]


def unwrap_relative_to(
    positions: np.ndarray,
    reference_position: np.ndarray,
    cell: np.ndarray,
    pbc: bool | Sequence[bool] | np.ndarray = True,
) -> np.ndarray:
    """Unwrap positions into the periodic image closest to a reference position.

    Catalogue registration compares Cartesian point clouds. When several
    images are equally close, preserve the image used by ASE catalogues.

    Parameters
    ----------
    positions : np.ndarray
        Shape (N, 3) positions to unwrap.
    reference_position : np.ndarray
        Shape (3,) position each unwrapped position is placed closest to.
    cell : np.ndarray
        3x3 simulation cell (row-wise lattice vectors).
    pbc : bool or sequence of 3 bool
        Which cell vectors are periodic.

    Returns
    -------
    np.ndarray
        Shape (N, 3) unwrapped positions.

    """
    offsets = np.asarray(positions - reference_position, dtype=float)
    images, distances = minimum_image(offsets, cell, pbc)
    cell = np.asarray(cell, dtype=float)
    periodic = np.logical_and(pbc, cell.any(axis=1))
    if not periodic.any():
        return reference_position + images

    vectors = offsets.reshape(-1, 3)
    rows = images.reshape(-1, 3)
    diagonal = cell.diagonal()
    if np.count_nonzero(cell) == np.count_nonzero(diagonal):
        # Subtracting several cell lengths can round a near miss onto the
        # boundary. Check the signed remainder of the original displacement.
        remainder = np.fmod(vectors, diagonal, where=periodic, out=np.zeros_like(rows))
        half = np.abs(diagonal) / 2
        tied = (np.abs(remainder) == half) & periodic
        which = tied.any(axis=1)
        if which.any():
            legacy, _ = ase.geometry.find_mic(vectors[which], cell, periodic)
            rows[which] = np.where(tied[which], np.copysign(half, legacy), rows[which])
    else:
        _restore_skew_catalogue_ties(
            vectors, rows, np.atleast_1d(distances), cell, periodic
        )
    return reference_position + images


def _restore_skew_catalogue_ties(
    offsets: np.ndarray,
    images: np.ndarray,
    lengths: np.ndarray,
    cell: np.ndarray,
    periodic: np.ndarray,
) -> None:
    """Make near-tied skew-cell images exactly shortest, in place; ASE wins ties."""
    basis, reciprocal, neighbours, neighbours_norm2, transform = _reduced_lattice(
        cell.tobytes(), tuple(periodic.tolist())
    )
    # Below half the shortest lattice translation the nearest image is unique.
    inradius = np.linalg.norm(basis, axis=1).min() / 2
    scale = max(np.abs(cell).max(), np.abs(offsets).max(initial=0))
    margin = 16 * np.finfo(float).eps * scale
    candidates = np.flatnonzero(lengths >= inradius - margin)
    if not candidates.size:
        return

    # |v - n|^2 - |v|^2 near zero for a neighbour n: an exact tie, or a near
    # tie that rounding may have sent to the longer image. minimum_image's
    # choice there depends on the LAPACK build, and ASE's on its own rounding.
    change = neighbours_norm2 - 2.0 * (images[candidates] @ neighbours.T)
    slack = 4 * margin * np.sqrt(neighbours_norm2.max())
    indices = candidates[(change <= slack).any(axis=1)]
    if not indices.size:
        return

    # Decide those from the original floats in exact arithmetic.
    legacy, _ = ase.geometry.find_mic(offsets[indices], cell, periodic)
    exact_basis = transform.astype(object) @ np.array(
        [[Fraction(x) for x in row] for row in cell[periodic]]
    )
    steps = np.rint(neighbours @ reciprocal).astype(int).astype(object) @ exact_basis
    steps_norm2 = np.einsum("ij,ij->i", steps, steps)
    shifts = np.rint((offsets[indices] - images[indices]) @ reciprocal).astype(int)
    old_shifts = np.rint((offsets[indices] - legacy) @ reciprocal).astype(int)
    for index, shift, old_shift in zip(indices, shifts, old_shifts, strict=True):
        vector = np.array([Fraction(x) for x in offsets[index]])
        image = vector - shift.astype(object) @ exact_basis
        while True:
            exact_change = steps_norm2 - 2 * (steps @ image)
            best = np.argmin(exact_change)
            if exact_change[best] >= 0:
                break
            image = image - steps[best]
        old = vector - old_shift.astype(object) @ exact_basis
        images[index] = old if old @ old == image @ image else image


def minimum_image_distance(
    position_a: np.ndarray,
    position_b: np.ndarray,
    cell: np.ndarray,
    pbc: bool | Sequence[bool] | np.ndarray = True,
) -> float:
    """Minimum-image distance between two positions, for any cell.

    Single-pair counterpart of `per_atom_displacement`.

    Parameters
    ----------
    position_a : np.ndarray
        Shape (3,) first position.
    position_b : np.ndarray
        Shape (3,) second position.
    cell : np.ndarray
        3x3 simulation cell (row-wise lattice vectors).
    pbc : bool or sequence of 3 bool
        Which cell vectors are periodic.

    Returns
    -------
    float
        Minimum-image distance in Angstroms.

    """
    _, distance = minimum_image(
        np.asarray(position_b) - np.asarray(position_a), cell, pbc
    )
    return distance


def minimum_image_vector(
    position_a: np.ndarray,
    position_b: np.ndarray,
    cell: np.ndarray,
    pbc: bool | Sequence[bool] | np.ndarray = True,
) -> np.ndarray:
    """Minimum-image displacement vector position_b - position_a, for any cell.

    Vector counterpart of `minimum_image_distance`.

    Parameters
    ----------
    position_a : np.ndarray
        Shape (3,) first position.
    position_b : np.ndarray
        Shape (3,) second position.
    cell : np.ndarray
        3x3 simulation cell (row-wise lattice vectors).
    pbc : bool or sequence of 3 bool
        Which cell vectors are periodic.

    Returns
    -------
    np.ndarray
        Shape (3,) minimum-image displacement vector in Angstroms.

    """
    vector, _ = minimum_image(
        np.asarray(position_b) - np.asarray(position_a), cell, pbc
    )
    return vector
