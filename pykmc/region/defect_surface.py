"""Periodic fits and distances for one physical defect, before adding the search radius."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterator

import numpy as np

from ..utils.geometry import minimum_image
from .strategies.union_core_shell import surface_distance


def _roundoff(length: float) -> float:
    """Allow a few ulps for projection and cancellation at a closed boundary."""
    return 32 * np.finfo(float).eps * max(1.0, length)


def _translations(
    cell: np.ndarray, pbc: np.ndarray | bool, limit: float
) -> Iterator[np.ndarray]:
    """Enumerate nonzero periodic translations up to a Cartesian length bound."""
    basis = cell[np.logical_and(pbc, cell.any(axis=1))]
    if len(basis):
        # A dual vector bounds the integer coefficient even for a skew cell.
        bounds = np.floor(
            limit * np.linalg.norm(np.linalg.pinv(basis), axis=0) + 1e-10
        ).astype(int)
        for coeff in product(*(range(-n, n + 1) for n in bounds)):
            shift = coeff @ basis
            if any(coeff) and np.linalg.norm(shift) <= limit + 1e-10:
                yield shift


def _unwrap(
    points: np.ndarray, cell: np.ndarray, pbc: np.ndarray | bool, link: float
) -> np.ndarray | None:
    """Walk neighbour bonds. Winding cycles and tied images have no unique fit."""
    if not np.any(pbc) or len(points) < 2:
        return points
    out = np.empty_like(points)
    out[0] = points[0]
    seen = np.zeros(len(points), bool)
    seen[0] = True
    pending = [0]
    ties = tuple(_translations(cell, pbc, 2 * link))
    while pending:
        i = pending.pop()
        delta, lengths = minimum_image(points - points[i], cell, pbc)
        lengths = np.asarray(lengths)
        near = np.flatnonzero(lengths <= link)
        for shift in ties:
            if np.any(
                np.abs(np.linalg.norm(delta[near] + shift, axis=1) - lengths[near])
                < 1e-10
            ):
                return None
        known = near[seen[near]]
        if not np.allclose(out[known], out[i] + delta[known], atol=1e-8, rtol=0):
            return None
        new = near[~seen[near]]
        out[new] = out[i] + delta[new]
        seen[new] = True
        pending.extend(new)
    return out if seen.all() else None


@dataclass(frozen=True)
class DefectSurface:
    """An immutable core to dilate by R, R + margin or R + margin + 2 cutoffs.

    A fitted disc is the circumball restricted to the PCA slab containing
    all sites. A capsule uses the corresponding axial tube. Both contain
    every site and stay in the ball, including for nonplanar, noisy data.
    For exactly planar or linear inputs the cores are a disc or segment.
    """

    kind: str
    origin: tuple[float, ...]
    extent: float = 0.0
    axis: tuple[float, ...] = ()
    width: float = 0.0
    fallback_reason: str | None = None
    sites: tuple[tuple[float, ...], ...] = ()

    def _project(self, delta: np.ndarray) -> np.ndarray:
        """Project onto the core in centroid coordinates, for a single image."""
        if not self.extent:
            return np.zeros_like(delta)
        length = np.linalg.norm(delta, axis=-1, keepdims=True)
        ball = delta * (self.extent / np.maximum(length, self.extent))
        if self.kind == "sphere":
            return ball
        # In the axial cross section project onto a disk clipped by a
        # straight edge. If projection onto the ball violates the edge,
        # clamp to the edge segment, including its two end points.
        axial = (delta @ self.axis)[..., None] * self.axis
        thin = axial if self.kind == "disc" else delta - axial
        wide = delta - thin
        transverse = np.linalg.norm(thin, axis=-1, keepdims=True)
        end = np.sqrt(max(0.0, self.extent**2 - self.width**2))
        edge = thin * (self.width / np.where(transverse == 0, 1, transverse))
        span = np.linalg.norm(wide, axis=-1, keepdims=True)
        edge += wide * np.minimum(1, end / np.where(span == 0, 1, span))
        clipped = transverse * self.extent > self.width * np.maximum(
            length, self.extent
        )
        return np.where(clipped, edge, ball)

    def distances(
        self, x: np.ndarray, cell: np.ndarray, pbc: np.ndarray | bool
    ) -> np.ndarray:
        """Return distance to the closest periodic copy of the fitted core."""
        if self.kind == "union":
            return surface_distance(x, np.asarray(self.sites), 0.0, cell, pbc)
        delta, lengths = minimum_image(x - self.origin, cell, pbc)
        error = _roundoff(self.extent)
        if self.kind == "sphere":
            return np.asarray(lengths) - self.extent - error
        best = np.linalg.norm(delta - self._project(delta), axis=1)
        # For a tilted body the nearest *centroid* need not give the nearest
        # surface. A better image must be closer than best + extent.
        bound = float(np.max(lengths + best, initial=0)) + self.extent
        for shift in _translations(cell, pbc, bound):
            rows = np.flatnonzero(
                np.linalg.norm(delta + shift, axis=1) < best + self.extent
            )
            if rows.size:
                trial = delta[rows] + shift
                best[rows] = np.minimum(
                    best[rows], np.linalg.norm(trial - self._project(trial), axis=1)
                )
        return best - error

    def overlaps(
        self,
        other: DefectSurface,
        cell: np.ndarray,
        pbc: np.ndarray | bool,
        reach: float,
    ) -> bool:
        """Check for touching dilated convex cores, including across cell faces."""
        if self.kind == "union":
            return bool(
                np.any(other.distances(np.asarray(self.sites), cell, pbc) <= reach)
            )
        if other.kind == "union":
            return other.overlaps(self, cell, pbc, reach)
        delta, length = minimum_image(np.subtract(other.origin, self.origin), cell, pbc)
        limit = self.extent + other.extent + reach
        limit += _roundoff(limit)
        if length > limit:
            return False
        if self.kind == other.kind == "sphere":
            return True
        if self._gap(other, delta) <= reach + 1e-9:
            return True
        return any(
            np.linalg.norm(delta + shift) <= limit
            and self._gap(other, delta + shift) <= reach + 1e-9
            for shift in _translations(cell, pbc, float(length) + limit)
        )

    def _gap(self, other: DefectSurface, delta: np.ndarray) -> float:
        """Minimize the sum of squared distances at the closest pair's midpoint."""
        from scipy.optimize import minimize

        def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
            a = x - self._project(x)
            b = x - delta - other._project(x - delta)
            return float(a @ a + b @ b), 2 * (a + b)

        result = minimize(
            objective, delta / 2, jac=True, method="BFGS", options={"gtol": 1e-10}
        )
        if not result.success and np.linalg.norm(result.jac) > 1e-8:
            raise RuntimeError(f"Defect overlap fit failed: {result.message}")
        return float(np.sqrt(2 * result.fun))


def fit_surface(
    points: np.ndarray, cell: np.ndarray, pbc: np.ndarray | bool, link: float, mode: str
) -> DefectSurface:
    """Fit the best-separated PCA plane or axis to one connected component."""
    unwrapped = _unwrap(points, cell, pbc, link)
    if unwrapped is None:
        return DefectSurface(
            "union",
            (),
            fallback_reason="ambiguous periodic images",
            sites=tuple(map(tuple, points)),
        )
    origin = unwrapped.mean(axis=0)
    offsets = unwrapped - origin
    extent = float(np.linalg.norm(offsets, axis=1).max())
    if mode == "centred":
        return DefectSurface("sphere", tuple(origin), extent)
    values, vectors = np.linalg.eigh(offsets.T @ offsets)
    gaps = np.diff(values)
    if gaps.max() <= 1e-8 * values[-1]:
        return DefectSurface(
            "union",
            (),
            fallback_reason="degenerate PCA fit",
            sites=tuple(map(tuple, points)),
        )
    disc = gaps[0] >= gaps[1]
    axis = vectors[:, 0 if disc else 2]
    axial = (offsets @ axis)[:, None] * axis
    residual = axial if disc else offsets - axial
    width = float(np.linalg.norm(residual, axis=1).max())
    return DefectSurface(
        "disc" if disc else "capsule", tuple(origin), extent, tuple(axis), width
    )
