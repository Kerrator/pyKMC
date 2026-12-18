"""Atoms present and displaced in an HTST Hessian calculation."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pykmc.region import CoreShellParams, Region


if TYPE_CHECKING:
    from pykmc.system import System


def _check_cell(system: "System") -> None:
    if not system.cell.orthorhombic:
        raise RuntimeError(
            "HTST: style = htst needs an orthogonal cell; this cell has "
            "off-diagonal terms. Use an orthogonal cell or set [RateConstant] "
            "style = constant."
        )
    if not all(system.pbc):
        raise RuntimeError(
            "HTST: style = htst needs a cell that is periodic in every "
            "direction: the atoms of a Hessian are selected with periodic "
            "images on every axis. Use a periodic cell with a vacuum gap or "
            "set [RateConstant] style = constant."
        )


def _shell_width(rbuff: float | None, force_cutoff: float | None) -> float:
    if rbuff is not None:
        return rbuff
    if force_cutoff is None or force_cutoff <= 0:
        raise RuntimeError(
            "HTST: the force cutoff could not be read from LAMMPS "
            "('Communication cutoff' missing or not positive in info "
            "communication); set [RateConstant] rbuff."
        )
    return 2.0 * force_cutoff


@dataclass(frozen=True)
class HessianRegion:
    """Atom sets of one Hessian calculation.

    `present` holds the sorted global indices of the atoms built into the scratch
    engine. `displaced` holds the sorted positions within `present` of the atoms the
    Hessian displaces (global indices `present[displaced]`); the other present atoms
    stay fixed. `n_zero_modes` is 3 (the translations) when every atom of the system
    is displaced, else 0.
    """

    present: np.ndarray
    displaced: np.ndarray
    n_zero_modes: int


def build_region(
    positions: np.ndarray,
    cell: np.ndarray,
    center_index: int,
    r_displaced: float,
    r_present: float,
) -> HessianRegion:
    """Select the atoms present and displaced in a Hessian calculation.

    The core extends to `r_displaced` and the fixed shell to `r_present`.
    Both use minimum-image distances from atom `center_index` in `cell`.
    """
    region = Region.create(
        "core_shell",
        config=CoreShellParams(
            center_atom=center_index,
            core_radius=r_displaced,
            shell_thickness=r_present - r_displaced,
        ),
    ).compute(positions, cell=cell)
    present = np.asarray(region.select("inside"), dtype=np.int64)
    displaced = np.searchsorted(present, region.select("core")).astype(np.int64)
    return HessianRegion(
        present, displaced, 3 if displaced.size == len(positions) else 0
    )


def frozen_overlap(region: HessianRegion, frozen_ids: np.ndarray) -> int:
    """Count the frozen atoms among the displaced atoms of `region`.

    Frozen atoms that are only present (never displaced) do not count.
    """
    return int(np.intersect1d(region.present[region.displaced], frozen_ids).size)
