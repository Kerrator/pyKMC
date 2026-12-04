"""Tests for PBC-aware helpers in pykmc.utils.geometry."""

import itertools

import numpy as np
import pytest

from pykmc.utils.geometry import (
    compute_delr,
    minimum_image,
    minimum_image_distance,
    minimum_image_vector,
    per_atom_displacement,
    push_towards,
    unwrap_relative_to,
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


@pytest.mark.parametrize(
    ("cell", "pbc", "offset", "expected"),
    [
        (np.diag([10, 7, 12]), True, [5, 0, 0], [-5, 0, 0]),
        (CELL, [False, False, False], [-5, 0, 0], [-5, 0, 0]),
        (
            CELL,
            [True, True, False],
            [-5, np.nextafter(5.0, np.inf), -15],
            [5, np.nextafter(-5.0, 0.0), -15],
        ),
        ([[4, 4, 0], [-4, 4, 0], [0, 0, 8]], True, [-2, -2, 0], [2, 2, 0]),
        # The same cubic lattice written with a long, nearly parallel second row.
        ([[10, 0, 0], [1e9, 10, 0], [0, 0, 10]], True, [1005, 0, 0], [-5, 0, 0]),
        # The long tilted vacuum vector makes ASE select a longer periodic image.
        (
            [[4, 0, 0], [0, 6, 0], [11, 0, 2]],
            [True, True, False],
            [0, 0, 20],
            [0, 0, 20],
        ),
        # One representable step toward the centre breaks the skew-cell tie.
        (
            [[10, 0, 0], [3, 12, 0], [0, 0, 13]],
            True,
            [np.nextafter(-5.0, 0.0), 0, 1],
            [np.nextafter(-5.0, 0.0), 0, 1],
        ),
        # The same near tie one cell further out, where ASE also rounds to the
        # longer image.
        (
            [[10, 0, 0], [3, 12, 0], [0, 0, 13]],
            True,
            [np.nextafter(-15.0, 0.0), 0, 1],
            [np.nextafter(-15.0, 0.0) + 10, 0, 1],
        ),
    ],
    ids=[
        "rectangular",
        "no-pbc",
        "mixed-pbc",
        "rotated",
        "unreduced",
        "tilted-vacuum",
        "near-tie",
        "near-tie-far",
    ],
)
def test_unwrap_preserves_catalogue_ties_and_unique_shortest_images(
    cell: np.ndarray, pbc: bool | list[bool], offset: list[float], expected: list[float]
) -> None:
    """Catalogue ties follow ASE while unique shortest images keep their sign.

    Gap: the example environments fit strictly inside half their box lengths.
    """
    unwrapped = unwrap_relative_to(np.array(offset), np.zeros(3), cell, pbc)
    np.testing.assert_array_equal(unwrapped, expected)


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


@pytest.mark.parametrize("case", ["triclinic", "slab"])
def test_helpers_use_shortest_image(case: str) -> None:
    """The distance and displacement helpers use the shortest image in any cell.

    Gap: every example is orthorhombic and periodic along x, y and z, so the
    ratchets cannot see a helper that wraps each axis by the cell length.
    """
    cell, pbc = MINIMUM_IMAGE_CASES[case]
    cell = np.array(cell, dtype=float)
    rng = np.random.default_rng(1)
    start = rng.uniform(-12.0, 12.0, (40, 3))
    end = rng.uniform(-12.0, 12.0, (40, 3))
    images, lengths = minimum_image(end - start, cell, pbc)

    np.testing.assert_allclose(per_atom_displacement(start, end, cell, pbc), lengths)
    assert compute_delr(start, end, cell, pbc) == pytest.approx(lengths.max())
    assert minimum_image_distance(start[0], end[0], cell, pbc) == pytest.approx(
        lengths[0]
    )
    np.testing.assert_allclose(
        minimum_image_vector(start[0], end[0], cell, pbc), images[0]
    )
    # push_towards moves a fraction of the way along the shortest image
    pushed = push_towards(start, end, 0.25, cell, pbc)
    moved, _ = minimum_image(pushed - start, cell, pbc)
    np.testing.assert_allclose(moved, 0.25 * images, atol=1e-9)
