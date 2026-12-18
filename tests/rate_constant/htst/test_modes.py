"""Tests for the Hessian spectrum and Vineyard kernels."""

from collections.abc import Callable

import numpy as np
import pytest

from pykmc._core.result import Err, ErrorInfo
from pykmc.constants import H, HBAR_OMEGA_EV
from pykmc.rate_constant.strategies._htst.errors import PrefactorError
from pykmc.rate_constant.strategies._htst.modes import (
    Spectrum,
    _classify,
    minimum_error,
    saddle_error,
    spectrum,
    vineyard_thz,
)

from ._helpers import expect_ok


def test_vineyard_diagonal_spectrum_gives_known_nu0() -> None:
    """Recover the analytic frequency ratio in THz."""
    a = np.array([0.5, 1.0, 2.0, 4.0])
    c = np.array([0.8, 1.5, 3.0])
    min_spec = expect_ok(spectrum(np.diag(a)))
    sad_spec = expect_ok(spectrum(np.diag(np.concatenate(([-0.3], c)))))

    assert minimum_error(min_spec) is None
    assert saddle_error(sad_spec) is None
    nu0 = expect_ok(vineyard_thz(min_spec, sad_spec))

    expected = HBAR_OMEGA_EV * np.prod(np.sqrt(a)) / np.prod(np.sqrt(c)) / H
    assert isinstance(nu0, float)
    assert nu0 == pytest.approx(expected, rel=1e-12)


_NAN_PAIR = np.array([[0.5, np.nan, 0.0], [np.nan, 1.0, 0.0], [0.0, 0.0, 2.0]])


@pytest.mark.parametrize(
    ("h", "check", "expected"),
    [
        (
            np.diag([-0.3, -0.1, 1.0, 2.0]),
            saddle_error,
            PrefactorError.SADDLE_NOT_FIRST_ORDER,
        ),
        (
            np.diag([0.5, 1.0, 2.0, 4.0]),
            saddle_error,
            PrefactorError.SADDLE_NOT_FIRST_ORDER,
        ),
        (
            np.diag([-0.3, 0.5, 1.0, 2.0]),
            minimum_error,
            PrefactorError.UNSTABLE_MINIMUM,
        ),
        (
            np.diag([0.0, 0.5, 1.0, 2.0]),
            minimum_error,
            PrefactorError.NONFINITE_PREFACTOR,
        ),
        # a non-finite Hessian entry is refused by spectrum itself
        (_NAN_PAIR, None, PrefactorError.NONFINITE_PREFACTOR),
    ],
)
def test_a_spectrum_that_is_not_a_saddle_or_minimum_is_rejected(
    h: np.ndarray,
    check: Callable[[Spectrum], ErrorInfo | None] | None,
    expected: PrefactorError,
) -> None:
    """Reject bad mode counts and non-finite Hessians with the correct reason."""
    result = spectrum(h.copy())
    if check is None:
        assert isinstance(result, Err)
        error = result.err_value()
    else:
        error = check(expect_ok(result))
    assert isinstance(error, ErrorInfo) and error.type == expected


def test_translations_are_projected_in_full_mode() -> None:
    """Remove translational noise without changing the other mode frequencies."""
    # A chain of five atoms with isotropic springs has three translations.
    n = 5
    laplacian = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    laplacian[0, 0] = laplacian[-1, -1] = 1.0
    sqrt_masses = np.sqrt(np.array([1.0, 12.0, 16.0, 58.69, 55.85]))
    inv = np.repeat(1.0 / sqrt_masses, 3)
    exact = np.kron(laplacian, np.eye(3)) * np.outer(inv, inv)
    # Finite-difference noise pushes the 3 translations below -ZERO_MODE_TOL.
    t = np.kron(sqrt_masses[:, None], np.eye(3)) / np.linalg.norm(sqrt_masses)
    h = exact - 1e-5 * t @ t.T

    unprojected = expect_ok(spectrum(h.copy()))
    projected = expect_ok(spectrum(h.copy(), n_zero_modes=3, sqrt_masses=sqrt_masses))
    reference = expect_ok(spectrum(exact, n_zero_modes=3, sqrt_masses=sqrt_masses))

    assert unprojected.n_negative == 3
    assert minimum_error(projected) is None
    assert projected.n_positive == 3 * n - 3
    # The translations are removed, and the other modes are those without noise.
    assert np.all(np.abs(projected.lowest[:3]) < 1e-12)
    assert projected.log_hbar_omega == pytest.approx(
        reference.log_hbar_omega, rel=1e-12
    )


def test_classify_drops_projected_modes_below_zero() -> None:
    """A projected mode just below zero is still a translation."""
    spec = _classify(np.array([-1e-15, 1e-16, 2e-16, 0.5, 1.0, 2.0]), 3)

    assert spec.n_negative == 0
    assert spec.n_zero == 0
    assert spec.n_positive == 3


def _pair_hessian(positions: np.ndarray, along_bond: bool) -> np.ndarray:
    """Hessian of unit springs between every pair of unit-mass atoms.

    With `along_bond` each spring acts along its bond, so the body can rotate
    freely. Otherwise it acts on the full relative displacement, and a rotation
    stretches it.
    """
    n = len(positions)
    h = np.zeros((3 * n, 3 * n))
    for i in range(n):
        for j in range(i + 1, n):
            bond = positions[j] - positions[i]
            bond /= np.linalg.norm(bond)
            block = np.outer(bond, bond) if along_bond else np.eye(3)
            a, b = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            h[a, a] += block
            h[b, b] += block
            h[a, b] -= block
            h[b, a] -= block
    return h


def test_free_rotations_of_an_isolated_body_give_no_prefactor() -> None:
    """Distinguish a freely rotating molecule from a restrained one."""
    positions = np.array(
        [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.3, 2.4, 0.0], [0.7, 0.9, 2.2]]
    )
    masses = np.ones(4)

    free = spectrum(_pair_hessian(positions, True), 3, masses, positions)
    assert isinstance(free, Err)
    error = free.err_value()
    assert (
        isinstance(error, ErrorInfo)
        and error.type == PrefactorError.NONFINITE_PREFACTOR
    )

    held = expect_ok(spectrum(_pair_hessian(positions, False), 3, masses, positions))
    assert held.n_zero == 0
    assert held.n_positive == 9
    # Without the positions the rotations are not looked for.
    assert expect_ok(spectrum(_pair_hessian(positions, True), 3, masses)).n_zero == 3


def test_zero_curvature_along_a_rotation_is_not_a_free_rotation() -> None:
    """A rotation is free only if the full Hessian annihilates it."""
    # Two atoms on x. In the relative coordinates the Hessian couples x and y: its
    # modes are -1, +1 and +2, a first-order saddle, and the curvature along the
    # rotation about z (relative y) is zero although the Hessian responds to it.
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    relative = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    h = 0.5 * np.block([[relative, -relative], [-relative, relative]])

    spec = expect_ok(spectrum(h, 3, np.ones(2), positions))

    assert (spec.n_negative, spec.n_zero, spec.n_positive) == (1, 0, 2)
    assert saddle_error(spec) is None
