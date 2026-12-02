"""Tests for PBC-aware helpers in pykmc.utils.geometry."""

import itertools

import numpy as np
import pytest

from pykmc.utils.geometry import (
    minimum_image,
    minimum_image_distance,
    per_atom_displacement,
)

CELL = np.diag([10.0, 10.0, 10.0])

TRICLINIC = [[8.0, 0.0, 0.0], [3.0, 10.0, 0.0], [-4.0, 2.0, 12.0]]
# name: (cell, pbc)
MINIMUM_IMAGE_CASES = {
    "orthorhombic": (np.diag([8.0, 10.0, 12.0]), (True, True, True)),
    "triclinic": (TRICLINIC, (True, True, True)),
    # the TRICLINIC lattice, described by longer cell vectors
    "triclinic, long cell vectors": (
        [[8.0, 0.0, 0.0], [19.0, 10.0, 0.0], [15.0, 12.0, 12.0]],
        (True, True, True),
    ),
    "fcc primitive cell": (
        [[0.0, 7.0, 7.0], [7.0, 0.0, 7.0], [7.0, 7.0, 0.0]],
        (True, True, True),
    ),
    "orthorhombic, rotated": (
        [[4.8, 6.4, 0.0], [-8.0, 6.0, 0.0], [0.0, 0.0, 12.0]],
        (True, True, True),
    ),
    # vacuum vectors shorter than the test vectors: they must not be wrapped
    "slab": (np.diag([8.0, 10.0, 9.0]), (True, True, False)),
    "slab, tilted vacuum vector": (
        [[8.0, 0.0, 0.0], [3.0, 10.0, 0.0], [5.0, -4.0, 9.0]],
        (True, True, False),
    ),
    "slab, periodic in a and c": (TRICLINIC, (True, False, True)),
    "slab, no vacuum vector": (
        [[8.0, 0.0, 0.0], [3.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
        (True, True, True),
    ),
    "wire": (TRICLINIC, (False, False, True)),
    "cluster": (TRICLINIC, (False, False, False)),
}


def _shortest_by_search(vectors: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Length of the shortest image, trying every shift that could be shorter."""
    # A shift t that leaves v no longer than before has |t| <= 2 |v|, so its
    # coefficient along basis vector i is at most 2 |v| |dual vector i|.
    duals = np.linalg.pinv(basis)
    longest = np.linalg.norm(vectors, axis=1).max()
    reach = np.ceil(2 * longest * np.linalg.norm(duals, axis=0)).astype(int)
    coefficients = itertools.product(*[range(-r, r + 1) for r in reach])
    shifts = np.array(list(coefficients)) @ basis
    return np.linalg.norm(vectors[:, None] - shifts[None], axis=2).min(axis=1)


@pytest.mark.parametrize(
    ("cell", "pbc"), MINIMUM_IMAGE_CASES.values(), ids=MINIMUM_IMAGE_CASES.keys()
)
def test_minimum_image_returns_shortest_image(
    cell: list[list[float]], pbc: tuple[bool, bool, bool]
) -> None:
    """minimum_image returns the shortest periodic image for every kind of cell.

    Gap: every example is orthorhombic and periodic along x, y and z, so the
    ratchets cannot see an error in a triclinic or partly periodic cell.
    """
    cell = np.array(cell, dtype=float)
    basis = cell[np.array(pbc) & cell.any(axis=1)]
    vectors = np.random.default_rng(0).uniform(-12.0, 12.0, (40, 3))
    given = vectors.copy()

    images, lengths = minimum_image(vectors, cell, pbc)

    np.testing.assert_array_equal(vectors, given)
    # each image is the vector moved by whole periodic cell vectors only
    moved = np.round((images - vectors) @ np.linalg.pinv(basis)) @ basis
    np.testing.assert_allclose(images - vectors, moved, atol=1e-9)
    np.testing.assert_allclose(lengths, np.linalg.norm(images, axis=1))
    np.testing.assert_allclose(lengths, _shortest_by_search(vectors, basis), atol=1e-9)

    image, length = minimum_image(vectors[0], cell, pbc)
    np.testing.assert_allclose(image, images[0])
    assert length == pytest.approx(lengths[0])


def test_minimum_image_distance_no_wrap() -> None:
    """Pair well inside the box: plain Euclidean distance."""
    a = np.array([1.0, 1.0, 1.0])
    b = np.array([4.0, 5.0, 1.0])
    assert minimum_image_distance(a, b, CELL) == pytest.approx(5.0)


def test_minimum_image_distance_wraps_across_boundary() -> None:
    """Pair straddling the boundary: wrapped distance beats the naive one."""
    a = np.array([0.5, 5.0, 5.0])
    b = np.array([9.5, 5.0, 5.0])
    naive = float(np.linalg.norm(b - a))
    wrapped = minimum_image_distance(a, b, CELL)
    assert wrapped == pytest.approx(1.0)
    assert wrapped < naive


def test_minimum_image_distance_matches_per_atom_displacement() -> None:
    """Single-pair helper agrees with the vectorized one on a (1, 3) pair."""
    a = np.array([0.5, 9.7, 2.0])
    b = np.array([9.5, 0.3, 2.4])
    expected = per_atom_displacement(a[None, :].copy(), b[None, :].copy(), CELL)[0]
    assert minimum_image_distance(a, b, CELL) == pytest.approx(float(expected))
