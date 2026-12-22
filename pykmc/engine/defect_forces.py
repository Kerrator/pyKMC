"""Guarded serial EAM calls for a whole-defect Python ARTn search or refinement.

ARTn works in the same atom order for local and full-cell forces. Only the
movable atoms enter the vector space, plus the push centre if it is held.
LAMMPS additionally holds a two-cutoff shell or the entire fixed background.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ..dimer import DimerResult, SearchStart, _fire
from ..py_artn import RefineResult, py_artn_refine, py_artn_search
from ..search_rules import map_to_full_system
from .dimer_forces import ForceQuery, LeftActiveVolume
from .dimer_search import LEFT_ACTIVE_VOLUME

if TYPE_CHECKING:
    from ..region.defect_volume import DefectSelection


@dataclass(eq=False)
class DefectForces:
    """Map mobile coordinates into the fixed background of one private engine."""

    selection: DefectSelection
    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    central_atom: int
    force_ids: np.ndarray
    masses: np.ndarray
    evaluate: ForceQuery

    def __post_init__(self) -> None:
        """Resolve the mappings once, including any explicitly frozen centre."""
        selection = self.selection
        positions = self.positions
        force_ids = self.force_ids
        central_atom = self.central_atom
        self.ids = np.union1d(selection.movable, [central_atom])
        self.central = int(np.searchsorted(self.ids, central_atom))
        self.mask = np.isin(self.ids, selection.movable, assume_unique=True)
        self.start = positions[self.ids]
        self._minimum = positions[selection.movable]
        self._background = positions[force_ids]
        rows = np.searchsorted(force_ids, self.ids)
        if np.any(rows >= len(force_ids)) or not np.array_equal(
            force_ids[rows], self.ids
        ):
            raise ValueError(
                "Defect volume must retain the centre and every movable atom"
            )
        self._mobile = rows[self.mask]
        self.masses = self.masses[rows]
        self.calls = 0

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate a permitted trial. The fixed atoms always stay at the minimum."""
        self.calls += 1
        mobile = x[self.mask]
        if not self.selection.within_margin(mobile, self._minimum, self.cell, self.pbc):
            raise LeftActiveVolume
        self._background[self._mobile] = mobile
        energy, forces = self.evaluate(self._background)
        result = np.zeros_like(x)
        result[self.mask] = forces[self._mobile]
        return energy, result

    def _options(self, options: dict[str, Any]) -> dict[str, Any]:
        """Restrict explicitly supplied full-cell launch vectors to the mobile rows."""

        def project(vector: np.ndarray) -> np.ndarray:
            vector = np.asarray(vector, dtype=float)
            if vector.shape != self.positions.shape:
                raise ValueError(
                    "Defect-volume launch vectors must be full-system (N, 3)"
                )
            local = vector[self.ids]
            local[~self.mask] = 0.0
            return local

        local = dict(options)
        if local.get("force_predictor", "exact") != "exact":
            raise ValueError("Defect volumes require exact forces on each trial")
        for name in ("initial_push", "first_lanczos_vector"):
            if local.get(name) is not None:
                local[name] = project(local[name])
        if local.get("new_chance_pushes") is not None:
            local["new_chance_pushes"] = [
                project(v) for v in local["new_chance_pushes"]
            ]
        if local.get("attempt_options") is not None:
            local["attempt_options"] = [
                self._options(o) for o in local["attempt_options"]
            ]
        return local

    def _expand(
        self, local: Optional[np.ndarray], *, mode: bool = False
    ) -> Optional[np.ndarray]:
        """Map mobile rows back to the minimum, or to zeros for a mode."""
        if local is None:
            return None
        base = np.zeros_like(self.positions) if mode else self.positions
        return map_to_full_system(local[self.mask], self.selection.movable, base)

    def search(self, seed: int, options: dict[str, Any]) -> DimerResult:
        """Search one launch, measuring all three energies on the same cell."""
        try:
            result = py_artn_search(
                SearchStart(self.start, self.cell, self.pbc, self.mask, self.central),
                seed,
                self,
                masses=self.masses,
                **self._options(options),
            )
        except LeftActiveVolume:
            fields: dict = dict.fromkeys(DimerResult._fields)
            fields.update(
                success=False,
                reason=LEFT_ACTIVE_VOLUME,
                seed=seed,
                force_calls_saddle=self.calls,
                force_calls_total=self.calls,
                force_calls_predicted=0,
            )
            return DimerResult(**fields)
        return result._replace(
            saddle_positions=self._expand(result.saddle_positions),
            min1_positions=self._expand(result.min1_positions),
            min2_positions=self._expand(result.min2_positions),
            mode=self._expand(result.mode, mode=True),
        )

    def _prerelax(
        self,
        saddle_idx: list[int] | np.ndarray,
        saddle_positions: np.ndarray,
        frz_min: str,
    ) -> tuple[np.ndarray, bool]:
        """Place movable saddle IDs and relax the other movable atoms under the guard.

        Dimer FIRE exposes every force probe to the guard. A single LAMMPS
        minimize command would hide any excursions during pre-relaxation.
        Use the frozen-core force tolerance and both work limits.
        """
        idx = np.asarray(saddle_idx, dtype=int).ravel()
        coords = np.asarray(saddle_positions, dtype=float)
        if (
            coords.shape != (len(idx), 3)
            or np.any((idx < 0) | (idx >= len(self.positions)))
            or len(np.unique(idx)) != len(idx)
        ):
            raise ValueError("Expected distinct saddle IDs and one position per ID")
        start = self.start.copy()
        _, held, given = np.intersect1d(self.ids, idx, return_indices=True)
        placed = self.mask[held]
        start[held[placed]] = coords[given[placed]]
        free = self.mask.copy()
        free[held] = False
        if not np.any(free):
            return start, True

        def relaxed_forces(x: np.ndarray) -> tuple[float, np.ndarray]:
            energy, force = self(x)
            force[~free] = 0.0
            return energy, force

        _, ftol, maxiter, maxeval = frz_min.split()
        iterations, evaluations = int(maxiter), int(maxeval)
        if iterations < 0 or evaluations < 0 or not 0 <= float(ftol) < np.inf:
            raise ValueError("Invalid frz_min force tolerance or work limits")
        if not iterations or not evaluations:
            return start, False
        steps = min(iterations, evaluations - 1)
        start, _, converged = _fire(
            relaxed_forces, start, np.linalg.norm, float(ftol), steps
        )
        return start, converged

    def refine(
        self,
        saddle: tuple[list[int] | np.ndarray, np.ndarray],
        seeds: list[int],
        delr_sad_thr: float,
        frz_min: str,
        options: dict[str, Any],
    ) -> RefineResult:
        """Refine with the minimum's selection, reference energy and guard."""
        pre_calls = None
        try:
            start, converged = self._prerelax(*saddle, frz_min)
            pre_calls = self.calls
            if not converged:
                # This is only a bounded preconditioner. As on the full path,
                # ARTn must still converge to a saddle within delr_sad_thr.
                logging.getLogger("log").debug(
                    "Defect pre-relaxation reached its limit after %d force calls",
                    pre_calls,
                )
            result = py_artn_refine(
                SearchStart(start, self.cell, self.pbc, self.mask, self.central),
                seeds,
                self,
                delr_sad_thr=delr_sad_thr,
                minimum=self.start,
                masses=self.masses,
                **self._options(options),
            )
            return result._replace(
                saddle_positions=self._expand(result.saddle_positions),
                prerelax_iterations=max(0, pre_calls - 1),
            )
        except LeftActiveVolume:
            if pre_calls is None:
                pre_calls = self.calls
        return RefineResult(
            success=False,
            reason=LEFT_ACTIVE_VOLUME,
            saddle_positions=None,
            e_saddle=None,
            e_start=None,
            barrier=None,
            curvature=None,
            delr_sad=None,
            attempts=(),
            force_calls=self.calls - pre_calls,
            prerelax_iterations=max(0, pre_calls - 1),
        )
