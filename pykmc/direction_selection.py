"""Opt-in directional selection before an ordinary KMC draw.

With ``Reconstruction.preselect_directions`` every freshly refined placement
is reconstructed on the live source before sampling. Placements that fail
are dropped for this step only. Copies of one directed path are merged so
that each path contributes one rate, and the draw then uses the measured
endpoints of the chosen path without a second reconstruction.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from pykmc.config import ReconstructionConfig
from pykmc.event_table import ActiveEventTable
from pykmc.result import Err, Ok, ReconstructionOutput, Result
from pykmc.system import System
from pykmc.utils.geometry import compute_delr

Decision = tuple[Ok[ReconstructionOutput], float, float, int, list, list]


@dataclass(frozen=True)
class DirectionInputs:
    """Callbacks, live state and limits for one directional selection."""

    reconstruct: Callable[[int, ActiveEventTable], Result]
    select: Callable[[ActiveEventTable], tuple[int, float, float]]
    system: System
    energy: float | None
    limits: ReconstructionConfig
    log: Callable[[str], None]


@dataclass(frozen=True)
class _Source:
    """The live source every directed path must start from."""

    system: System
    cell: np.ndarray
    energy: float


def direction_problem(
    path: ReconstructionOutput,
    live: _Source,
    barrier: float,
    limits: ReconstructionConfig,
) -> str | None:
    """Check a locally reconstructed path in the live atom order before sampling."""
    source, cell, energy = live.system.positions, live.cell, live.energy
    if (
        path.min1_etot is None
        or not np.isfinite([path.min1_etot, path.min2_etot, energy, barrier]).all()
        or not np.isfinite(path.saddle_positions).all()
    ):
        raise ValueError("Non-finite energy or saddle during directional selection")
    tol = limits.direction_position_thr
    if not np.isfinite(path.min1_positions).all() or not np.isfinite(source).all():
        raise ValueError("Non-finite source during directional selection")
    if compute_delr(source, path.min1_positions, cell) > tol:
        return "wrong source"
    if abs(path.min1_etot - energy) > limits.direction_energy_thr:
        return "source energy mismatch"
    if not np.isfinite(path.min2_positions).all():
        raise ValueError("Non-finite product during directional selection")
    if any(
        compute_delr(x, path.min2_positions, cell) <= tol
        for x in (source, path.min1_positions)
    ):
        return "same minimum on both sides"
    if energy + barrier <= max(path.min1_etot, path.min2_etot) or barrier <= 0:
        return "nonpositive energy drop"
    return None


def _same_geometry(
    a: ReconstructionOutput, b: ReconstructionOutput, cell: np.ndarray, tol: float
) -> bool:
    """Return whether two paths share their saddle and both ends."""
    for x, y in (
        (a.saddle_positions, b.saddle_positions),
        (a.min2_positions, b.min2_positions),
        (a.min1_positions, b.min1_positions),
    ):
        if compute_delr(x, y, cell) > tol:
            return False
    return True


def _check_copies(
    i: int,
    j: int,
    paths: dict[int, ReconstructionOutput],
    rows: pd.DataFrame,
    limits: ReconstructionConfig,
) -> None:
    """Refuse two copies of one path whose energy drops or rates disagree."""
    a, b = paths[i], paths[j]
    assert a.min1_etot is not None and b.min1_etot is not None
    gap = float(rows.at[i, "energy_barrier"]) - float(rows.at[j, "energy_barrier"])
    if (
        max(
            abs(gap),
            abs(gap - (a.min1_etot - b.min1_etot)),
            abs(gap - (a.min2_etot - b.min2_etot)),
        )
        > limits.direction_energy_thr
    ):
        raise ValueError(f"Conflicting energy drops for direction rows {i} and {j}")
    for key in ("k_pref", "k"):
        if not math.isclose(
            rows.at[i, key], rows.at[j, key], rel_tol=limits.direction_rate_rtol
        ):
            raise ValueError(f"Conflicting {key} for direction rows {i} and {j}")


def _complete_groups(
    order: Iterable[int], match: Callable[[int, int], bool]
) -> list[list[int]]:
    """Group rows in order; a row must match all of one group and no other."""
    groups: list[list[int]] = []
    for i in order:
        found = None
        for group in groups:
            matches = [match(i, j) for j in group]
            if not any(matches):
                continue
            if not all(matches) or found is not None:
                raise ValueError(
                    f"Ambiguous direction at row {i}: non-transitive geometry matches"
                )
            found = group
        if found is None:
            groups.append([i])
        else:
            found.append(i)
    return groups


def _draw_key(rows: pd.DataFrame, i: int) -> tuple:
    """Order copies of one path to pick its representative."""
    return (
        int(rows.at[i, "num_reference_event"]),
        int(rows.at[i, "atom_index"]),
        float(rows.at[i, "energy_barrier"]),
        float(rows.at[i, "k"]),
    )


def direction_groups(
    paths: dict[int, ReconstructionOutput],
    rows: pd.DataFrame,
    cell: np.ndarray,
    limits: ReconstructionConfig,
) -> dict[int, list[int]]:
    """Map one physical row to its copies in each direction, or refuse ambiguity.

    All paths start at the same live energy. Subtracting it cancels in
    comparisons of the two drops. No alignment or interchange of ends
    is allowed. The relation must be a union of complete groups.
    """

    def match(i: int, j: int) -> bool:
        if not _same_geometry(paths[i], paths[j], cell, limits.direction_position_thr):
            return False
        _check_copies(i, j, paths, rows, limits)
        return True

    groups = _complete_groups(paths, match)
    # Keep the first occurrence's place in the draw but use one actual
    # representation, including its own rate, saddle, ends and ancestry.
    return {min(group, key=lambda i: _draw_key(rows, i)): group for group in groups}


def _check_cell(system: System) -> np.ndarray:
    cell = np.asarray(system.cell)
    if (
        not np.all(system.pbc)
        or not np.isfinite(cell).all()
        or np.any(np.diag(cell) <= 0)
        or not np.allclose(cell, np.diag(np.diag(cell)))
    ):
        raise ValueError("preselect_directions requires a periodic orthorhombic cell")
    return cell


def _live_source(system: System, energy: float | None) -> _Source:
    """Check the cell and source energy that every path is compared with."""
    cell = _check_cell(system)
    if energy is None:
        raise ValueError("Missing source energy during directional selection")
    return _Source(system, cell, energy)


def _underflows(row: pd.Series) -> bool:
    """Return whether a valid prefactor gives a rate that rounds to zero."""
    k_pref = float(row["k_pref"])
    return float(row["k"]) == 0.0 and math.isfinite(k_pref) and k_pref > 0


def _placement_path(
    i: int,
    row: pd.Series,
    active_table: ActiveEventTable,
    inputs: DirectionInputs,
    live: _Source,
) -> ReconstructionOutput | None:
    """Reconstruct one placement, or log why it is excluded and return None."""
    label = f"Placement {i} (site {row['atom_index']}, reference {row['num_reference_event']})"
    if row["refined"] != "T":
        raise ValueError(f"{label} requires a fresh refinement")
    if _underflows(row):
        # A zero rate cannot be drawn and adds nothing to the clock.
        inputs.log(f"{label} excluded before selection: rate underflows to zero")
        return None
    result = inputs.reconstruct(i, active_table)
    if isinstance(result, Err):
        error = result.err_value()
        reason = f"{error.type.name}: {error.message}"
    else:
        path = result.ok_value()
        reason = direction_problem(path, live, row["energy_barrier"], inputs.limits)
        if reason is None:
            if any(not np.isfinite(row[k]) or row[k] <= 0 for k in ("k_pref", "k")):
                raise ValueError(f"{label} has invalid rate or prefactor")
            return path
    inputs.log(f"{label} excluded before selection: {reason}")
    return None


def _check_total(rows: pd.DataFrame, kept: list[int]) -> None:
    """Refuse a kept set whose summed rate is non-finite or not positive."""
    try:
        total = math.fsum(float(rows.at[i, "k"]) for i in kept)
    except OverflowError:
        total = math.inf
    if not math.isfinite(total):
        raise ValueError("Non-finite total rate during directional selection")
    if total <= 0:
        raise RuntimeError(
            "No directed path with a positive rate survived reconstruction "
            "before selection"
        )


def _draw(
    select: Callable[[ActiveEventTable], tuple[int, float, float]],
    active_table: ActiveEventTable,
) -> tuple[int, float, float]:
    """Draw once and refuse a non-finite total rate or time increment."""
    chosen, dt, total = select(active_table)
    # The sampler sums the rates itself and can overflow where fsum did not.
    if not (math.isfinite(total) and total > 0):
        raise ValueError(
            f"Non-finite total rate {total} from the sampler during directional "
            "selection"
        )
    if not math.isfinite(dt):
        # A positive but subnormal total rate gives an infinite wait.
        raise ValueError(
            f"Non-finite time increment {dt} from total rate {total} "
            "during directional selection"
        )
    return chosen, dt, total


def select_direction(
    active_table: ActiveEventTable, inputs: DirectionInputs
) -> Decision:
    """Reconstruct the untouched table, draw once and use that very path.

    ``active_table`` keeps only one representative per directed path. The
    returned tuple has the shape of ``KMC.reconstruction``. Its failure
    lists are empty: a rejection here concerns one placement on this
    source, not the shared catalogue entry.
    """
    live = _live_source(inputs.system, inputs.energy)
    log = inputs.log
    rows = active_table.table
    paths: dict[int, ReconstructionOutput] = {}
    for i, row in rows.iterrows():
        path = _placement_path(i, row, active_table, inputs, live)
        if path is not None:
            paths[i] = path

    groups = direction_groups(paths, rows, live.cell, inputs.limits)
    kept = list(groups)
    _check_total(rows, kept)
    for j, i in enumerate(kept):
        log(f"Direction {j} uses placement {i} from {groups[i]}")
    active_table.table = rows.loc[kept].reset_index(drop=True)
    log(f"{len(kept)} directed events from {len(rows)} placements before selection")
    chosen, dt, total = _draw(inputs.select, active_table)
    # Output only. Each representative has its own saddle and relaxed
    # product, even when several share the same catalogue partner.
    active_table.table["measured_backward_barrier"] = [
        live.energy + rows.at[i, "energy_barrier"] - paths[i].min2_etot for i in kept
    ]
    return Ok(paths[kept[chosen]]), dt, total, chosen, [], []
