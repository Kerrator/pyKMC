"""Predicted forces in Python ARTn's perpendicular relaxation.

With ``[EventSearch] py_artn_force_predictor`` set to ``reuse`` or ``chemgp``,
:func:`pykmc.py_artn.py_artn_search` replaces some exact force calls of its
perpendicular relaxation (the ``"perp"`` FIRE steps) with a prediction from
:class:`PerpendicularPredictor`. Every other call stays exact: the start, the
initial pushes, every Lanczos probe, every uphill move, the relaxations to the
minima, and every check at the exit of a perpendicular relaxation, which the
core repeats with an exact force whenever the force it stopped on was
predicted.

``reuse`` returns the last exact force again. ``chemgp`` fits a Gaussian
process to the last three exact energies and the forces on the movable atoms
and predicts at the new positions, with ChemGP's Cartesian kernel, through a
shared library built at install time with ``PYKMC_BUILD_CHEMGP=1``
(``native/chemgp-predictor``, ChemGP pinned in its ``Cargo.lock``).
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import numpy as np

__all__ = [
    "PREDICTORS",
    "PerpendicularPredictor",
    "chemgp_fit_predict",
    "chemgp_library_path",
    "chemgp_library_problem",
    "check_force_predictor",
]

PREDICTORS = ("exact", "reuse", "chemgp")
Predictor = Literal["exact", "reuse", "chemgp"]

# Must match the library setup.py builds from native/chemgp-predictor.
LIBRARY_NAMES = {
    "darwin": "libpykmc_chemgp_predictor.dylib",
    "win32": "pykmc_chemgp_predictor.dll",
}
BUILD_VARIABLE = "PYKMC_BUILD_CHEMGP"
SETTING = "[EventSearch] py_artn_force_predictor = chemgp"

# Exact anchors at the start of each perpendicular relaxation, the exact
# points the predictors use, and their gates.
_ANCHORS = 3
_HISTORY = 3
_STEP_GROWTH = 1.5  # largest step, as a multiple of the last exact step
_FORCE_CHANGE = 0.5  # largest predicted change, as a fraction of the last force
_FORCE_FLOOR = 2.0  # smallest force predicted, in units of forc_thr


def chemgp_library_path() -> Path:
    """Return where the ChemGP predictor library sits in this pyKMC install."""
    name = LIBRARY_NAMES.get(sys.platform, "libpykmc_chemgp_predictor.so")
    return Path(__file__).resolve().parent / name


def missing_library_message() -> str:
    """Name the setting, the library and the build variable that makes it."""
    path = chemgp_library_path()
    return (
        f"{SETTING} needs the ChemGP predictor library {path.name}, which is not "
        f"built in this pyKMC install ({path.parent}). Install pyKMC with "
        f"{BUILD_VARIABLE}=1 and Rust's cargo on PATH (user guide, 'Predicted "
        "forces in Python ARTn')."
    )


def chemgp_library_problem() -> Optional[str]:
    """Return why the ChemGP library cannot be used, or None if it can."""
    path = chemgp_library_path()
    if not path.is_file():
        return missing_library_message()
    try:
        exported = hasattr(ctypes.CDLL(str(path)), "pykmc_chemgp_fit_predict")
    except OSError as error:
        reason = f"does not load ({error})"
    else:
        if exported:
            return None
        reason = "lacks pykmc_chemgp_fit_predict"
    return (
        f"{SETTING}: the ChemGP predictor library {path} {reason}; rebuild pyKMC "
        f"with {BUILD_VARIABLE}=1"
    )


def check_force_predictor(config: object) -> None:
    """Stop at start-up if ``chemgp`` is chosen and its library cannot be used.

    Raises
    ------
    ValueError
        Naming the library and :data:`BUILD_VARIABLE`.

    """
    es = getattr(config, "eventsearch", None)
    if getattr(es, "py_artn_force_predictor", "exact") != "chemgp":
        return
    problem = chemgp_library_problem()
    if problem is not None:
        raise ValueError(problem)


@lru_cache(maxsize=1)
def _chemgp_library() -> ctypes.CDLL:
    path = chemgp_library_path()
    if not path.is_file():
        raise RuntimeError(missing_library_message())
    # ChemGP's linear algebra runs on rayon's pool; one search is one core,
    # unless RAYON_NUM_THREADS is already set.
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    lib = ctypes.CDLL(str(path))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.pykmc_chemgp_fit_predict.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        array,
        array,
        array,
        array,
        array,
    ]
    lib.pykmc_chemgp_fit_predict.restype = ctypes.c_int
    return lib


def chemgp_fit_predict(
    x: np.ndarray, energy: np.ndarray, gradients: np.ndarray, query: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return ChemGP's energy and gradient at ``query``, from n training points.

    ``x`` and ``gradients`` are (n, d), ``energy`` is (n,) and ``query`` (d,),
    all in one dimensionless chart: the gradients are derivatives with respect
    to those coordinates. The kernel is ChemGP's squared exponential with unit
    signal variance and inverse length scale, conditioned exactly on every
    energy and gradient component, with the first energy as the prior mean.

    Raises
    ------
    ValueError
        If the arrays have other shapes or a value that is not finite.
    RuntimeError
        If ChemGP rejects a point, its prediction is not finite or its fit fails.

    """
    x, e, g, q = (
        np.ascontiguousarray(a, dtype=np.float64) for a in (x, energy, gradients, query)
    )
    if x.ndim != 2 or 0 in x.shape:
        raise ValueError("x must have shape (n, d) with n and d positive")
    n, d = x.shape
    if e.shape != (n,) or g.shape != (n, d) or q.shape != (d,):
        raise ValueError("energy, gradients and query must be (n,), (n, d) and (d,)")
    if not all(np.all(np.isfinite(a)) for a in (x, e, g, q)):
        raise ValueError("every coordinate, energy and gradient must be finite")
    out = np.empty(d + 1)
    status = _chemgp_library().pykmc_chemgp_fit_predict(n, d, x, e, g, q, out)
    if status:
        raise RuntimeError(
            {
                1: "ChemGP rejected a training point",
                2: "ChemGP returned a non-finite prediction",
            }.get(status, "the ChemGP fit failed")
        )
    return float(out[0]), out[1:]


def _span_fit_predict(
    x: np.ndarray, energy: np.ndarray, gradients: np.ndarray, query: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return the same prediction as :func:`chemgp_fit_predict`, for n < d.

    The training and query differences span at most n directions. ChemGP fits
    in that span; every gradient component perpendicular to it is independent
    of the others under the isotropic kernel, with one shared covariance, so it
    is predicted with that covariance's weights.
    """
    n, d = x.shape
    if n >= d:
        return chemgp_fit_predict(x, energy, gradients, query)
    centered = x - x[-1]
    at_query = query - x[-1]
    differences = np.vstack((centered[:-1], at_query))
    if np.any(differences):
        _, singular, directions = np.linalg.svd(differences, full_matrices=False)
        basis = directions[singular > 0]
    else:
        basis = np.zeros((1, d))
        basis[0, 0] = 1.0
    z = centered @ basis.T
    z_query = at_query @ basis.T
    grad_span = gradients @ basis.T
    predicted_e, reduced_gradient = chemgp_fit_predict(z, energy, grad_span, z_query)
    delta = z[:, None, :] - z[None, :, :]
    kernel = 2.0 * np.exp(-np.einsum("ijk,ijk->ij", delta, delta))
    # As ChemGP's covariance: gradient noise and jitter on the diagonal, and
    # entries below machine epsilon dropped.
    kernel.flat[:: n + 1] += 1e-9 + 1e-10
    kernel[np.abs(kernel) < np.finfo(np.float64).eps] = 0.0
    to_query = z - z_query
    cross = 2.0 * np.exp(-np.einsum("ij,ij->i", to_query, to_query))
    weights = np.linalg.solve(kernel, cross)
    complement = gradients - grad_span @ basis
    return predicted_e, reduced_gradient @ basis + weights @ complement


class PerpendicularPredictor:
    """Predict forces for one search's perpendicular relaxations.

    The core calls :meth:`estimate` before each callback call and
    :meth:`learn` after each exact one. A prediction is offered only in a
    ``"perp"`` call, after the first three exact calls of that relaxation,
    never twice in a row and never for an exit check, and only while the step
    is at most 1.5 times the last exact step and the last exact force is at
    least ``2 * forc_thr``. It is kept only if it is finite, changes the force
    by at most half the last exact force, is itself at least ``2 * forc_thr``,
    and stays within the core's energy limit. Any other call is left exact,
    and so is a call whose ChemGP fit fails.

    Parameters
    ----------
    kind : {"reuse", "chemgp"}
        The predictor.
    movable : np.ndarray
        The core's movable atoms, (N,) booleans.
    forc_thr : float
        The search's force threshold, eV/Å.
    energy_limit : float
        Largest energy above the start the core accepts, eV.

    """

    def __init__(
        self,
        kind: Predictor,
        movable: np.ndarray,
        forc_thr: float,
        energy_limit: float,
    ) -> None:
        if kind not in ("reuse", "chemgp"):
            raise ValueError(f"unknown force predictor {kind!r}")
        if kind == "chemgp":
            _chemgp_library()
        self.kind = kind
        self.ids = np.flatnonzero(np.asarray(movable, dtype=bool))
        self.floor = _FORCE_FLOOR * forc_thr
        self.energy_limit = energy_limit
        self.history: deque[tuple[np.ndarray, float, np.ndarray]] = deque(
            maxlen=_HISTORY
        )
        self.block_step = 0
        self.last_predicted = False
        self.e_start: Optional[float] = None

    def estimate(
        self, move: str, positions: np.ndarray, exit_check: bool
    ) -> Optional[tuple[float, np.ndarray]]:
        """Return a predicted energy and (N, 3) forces, or None for an exact call."""
        if move != "perp":
            self.history.clear()
            self.block_step = 0
            return None
        if exit_check:
            return None
        self.block_step += 1
        if (
            self.block_step <= _ANCHORS
            or self.last_predicted
            or len(self.history) < _HISTORY
        ):
            return None
        x = positions[self.ids].ravel()
        latest, energy, force = self.history[-1]
        step = x - latest
        largest = float(np.max(np.abs(force)))
        if (
            np.linalg.norm(step)
            > _STEP_GROWTH * np.linalg.norm(latest - self.history[-2][0])
            or largest < self.floor
        ):
            return None
        if self.kind == "reuse":
            predicted_e, predicted = energy - float(force @ step), force
        else:
            try:
                predicted_e, predicted = self._chemgp(x)
            except (RuntimeError, np.linalg.LinAlgError):
                return None
            # No force on an atom the exact force leaves at zero (the active
            # volume's buffer); reuse keeps those zeros by itself.
            held = np.all(force.reshape(-1, 3) == 0.0, axis=1)
            predicted = np.where(np.repeat(held, 3), 0.0, predicted)
        assert self.e_start is not None
        if not (
            np.isfinite(predicted_e)
            and np.all(np.isfinite(predicted))
            and np.max(np.abs(predicted - force)) <= _FORCE_CHANGE * largest
            and np.max(np.abs(predicted)) >= self.floor
            and predicted_e - self.e_start <= self.energy_limit
        ):
            return None
        forces = np.zeros_like(positions)
        forces[self.ids] = predicted.reshape(-1, 3)
        return float(predicted_e), forces

    def learn(
        self,
        move: str,
        positions: np.ndarray,
        energy: float,
        forces: np.ndarray,
        predicted: bool,
    ) -> None:
        """Record a call's outcome; exact ``"eigen"`` and ``"perp"`` calls train."""
        self.last_predicted = predicted
        if predicted:
            return
        if self.e_start is None:
            self.e_start = energy
        if move in ("eigen", "perp"):
            self.history.append(
                (positions[self.ids].ravel(), energy, forces[self.ids].ravel())
            )

    def _chemgp(self, query: np.ndarray) -> tuple[float, np.ndarray]:
        """Predict in a chart centred on the last exact point, about a linear prior."""
        x, e, f = (np.asarray(column) for column in zip(*self.history, strict=True))
        dx, dq = x - x[-1], query - x[-1]
        ell = max(4.0 * float(np.linalg.norm(np.vstack([dx, dq]), axis=1).max()), 1e-5)
        scale = max(ell * float(np.linalg.norm(f - f[-1], axis=1).max()), 1e-9)
        residual_e = ((e - e[-1]) + dx @ f[-1]) / scale
        residual_g = (f[-1] - f) * (ell / scale)
        er, gr = _span_fit_predict(dx / ell, residual_e, residual_g, dq / ell)
        return float(e[-1] - f[-1] @ dq + scale * er), f[-1] - (scale / ell) * gr
