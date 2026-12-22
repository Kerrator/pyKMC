"""Core and fixed shell of a union of equal-radius balls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ...utils.geometry import minimum_image
from ..labels import Label
from .base import RegionStrategy


def surface_distance(
    positions: np.ndarray,
    centres: np.ndarray,
    radius: float,
    cell: np.ndarray | None,
    pbc: bool | Sequence[bool] | np.ndarray,
) -> np.ndarray:
    """Return minimum centre distance minus radius, including periodic images.

    Its non-positive level set is the union. Outside the union this is the
    exact distance to its boundary. Inside overlapping balls the negative
    value is a conservative bound for the displacement fast path.
    """
    x = np.asarray(positions, dtype=float)
    nearest = np.full(len(x), np.inf)
    # Bound temporary memory on large cells.
    for i in range(0, len(centres), 8):
        delta = (x[None, :, :] - centres[i : i + 8, None, :]).reshape(-1, 3)
        lengths = (
            np.linalg.norm(delta, axis=1)
            if cell is None
            else np.asarray(minimum_image(delta, cell, pbc)[1])
        )
        if len(x):
            np.minimum(nearest, lengths.reshape(-1, len(x)).min(axis=0), out=nearest)
    return nearest - radius


@dataclass(frozen=True, kw_only=True)
class UnionCoreShellParams:
    """Fixed Cartesian centres and widths in angstroms."""

    centres: np.ndarray
    core_radius: float
    shell_thickness: float


class UnionCoreShell(RegionStrategy):
    """One shape whose nearest centre decides the label, independent of order."""

    name = "union_core_shell"

    def __init__(self, config: UnionCoreShellParams) -> None:
        if (
            not 0 < config.core_radius < np.inf
            or not 0 <= config.shell_thickness < np.inf
        ):
            raise ValueError(
                "union_core_shell requires a positive radius and nonnegative shell"
            )
        centres = np.asarray(config.centres, dtype=float)
        if centres.ndim != 2 or centres.shape[1] != 3 or not np.isfinite(centres).all():
            raise ValueError("union_core_shell requires finite (n, 3) centres")
        self.config = config
        self.centres = centres

    def distances(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None = None,
        pbc: bool | Sequence[bool] | np.ndarray = True,
    ) -> np.ndarray:
        """Evaluate the union's signed distance field."""
        return surface_distance(
            positions, self.centres, self.config.core_radius, cell, pbc
        )

    def contains(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None = None,
        pbc: bool | Sequence[bool] | np.ndarray = True,
    ) -> np.ndarray:
        """Include both the core and its fixed shell."""
        return self.distances(positions, cell, pbc) <= self.config.shell_thickness

    def zones(self, distance: np.ndarray) -> np.ndarray:
        """Label an already evaluated field, giving CORE priority everywhere."""
        labels = np.full(len(distance), Label.OUTSIDE, dtype=np.int8)
        labels[distance <= self.config.shell_thickness] = Label.SHELL
        labels[distance <= 0] = Label.CORE
        return labels

    def labels(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None = None,
        *,
        pbc: bool | Sequence[bool] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the most mobile zone occupied by each atom."""
        return self.zones(self.distances(positions, cell, True if pbc is None else pbc))
