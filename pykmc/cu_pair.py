"""Record a run of one Frenkel pair in cubic periodic fcc Cu, and audit each draw.

The observer changes no rate, no draw and no clock. On request, `remove_repeats` drops
verified copies of one path before the rates are summed. See docs/cu_frenkel_pairs.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import numpy as np
import pandas as pd
import scipy.spatial

from .constants import KB
from .result import ErrorInfo, ErrorType, ReconstructionOutput, Result
from .symmetries import native_copies

if TYPE_CHECKING:
    from .config import Config
    from .event_table import ActiveEventTable
    from .refinement import Refinement
    from .system import System

FAST_EV = 0.16  # barriers under this are translations (0.10 eV) or captures
ROTATION_EV = 0.35  # and from there up to this, on-site rotations (0.23 eV)
FAR_A = 18.0  # from this separation on, all eight translations are expected
FAR_ENVIRONMENTS = 6  # labels of a cell whose two defects do not overlap
SAME_A = 0.01  # largest atom distance between two copies of one path
SAME_EV = 0.001  # and largest difference of their barriers
RETURN_A = 0.05  # largest atom distance between a hop and its way back
LAMMPS_SKIN_A = 2.0  # neighbour skin of LAMMPS in metal units, if none is set
RETURN_EV = 0.05  # and largest difference of the way back from its expected barrier


class Draw(NamedTuple):
    """The accepted draw in native pyKMC units."""

    step: int
    selected: int
    dt_ps: float
    total_rate: float
    time_s: float


class FCC:
    """Assign atoms to ideal Wigner-Seitz cells in the fixed cubic reference."""

    def __init__(self, system: System) -> None:
        """Assume cubic axes and an fcc lattice site at the origin."""
        if system.cell is None or system.types is None or system.pbc is None:
            raise ValueError("Cu pair requires species, cell and periodic boundaries")
        count = len(np.asarray(system.positions))
        n = round((count / 4) ** (1 / 3))
        self.length = float(system.cell[0, 0])
        if (
            n < 2
            or count != 4 * n**3
            or set(system.types) != {"Cu"}
            or not np.all(system.pbc)
            or self.length <= 0
            or not np.allclose(system.cell, self.length * np.eye(3))
        ):
            raise ValueError("Cu pair needs periodic cubic fcc Cu with 4 n³ atoms")
        self.a = self.length / n
        grid = np.indices((2 * n,) * 3).reshape(3, -1).T
        self.sites = grid[grid.sum(axis=1) % 2 == 0] * (self.a / 2)
        self.tree = scipy.spatial.KDTree(self.sites, boxsize=self.length)

    def wrap(self, vector: np.ndarray) -> np.ndarray:
        """Return the cubic minimum image."""
        return vector - self.length * np.rint(vector / self.length)

    def gap(self, a: np.ndarray, b: np.ndarray) -> float:
        """Return the largest distance between two frames, atom by atom."""
        return float(np.linalg.norm(self.wrap(a - b), axis=1).max())

    def assign(self, positions: np.ndarray) -> tuple[str, np.ndarray, dict]:
        """Count empty and doubly occupied sites, without choosing between ties."""
        distances, sites = self.tree.query(positions % self.length, k=2)
        ids = sites[:, 0]
        counts = np.bincount(ids, minlength=len(self.sites))
        empty = np.flatnonzero(counts == 0)
        double = np.flatnonzero(counts == 2)
        if np.any(np.isclose(distances[:, 0], distances[:, 1])):
            return "ambiguous", ids, {}
        if not len(empty):
            return "perfect", ids, {}
        if len(empty) != 1 or len(double) != 1:
            return "ambiguous", ids, {}
        atoms = np.flatnonzero(ids == double[0])
        u, v = positions[atoms]
        axis = self.wrap(v - u)
        separation = self.wrap(u + axis / 2 - self.sites[empty[0]])
        return (
            "pair",
            ids,
            dict(
                vacancy_site=int(empty[0]),
                sia_site=int(double[0]),
                sia_atoms=atoms.tolist(),
                sia_orientation="xyz"[int(np.argmax(np.abs(axis)))],
                sia_vacancy_displacement_A=separation.tolist(),
                recombination_distance_A=float(np.linalg.norm(separation)),
            ),
        )

    def rotation(self, start: dict, product: np.ndarray) -> str | None:
        """Sign the new split axis by the lower atom ID, preserving site and identity."""
        end = self.assign(product)[2]
        if (
            not end
            or not start
            or any(
                end[k] != start[k] for k in ("vacancy_site", "sia_site", "sia_atoms")
            )
        ):
            return None
        axis = end["sia_orientation"]
        if axis == start["sia_orientation"]:
            return None
        i, j = start["sia_atoms"]
        delta = self.wrap(product[i] - product[j])
        return ("+" if delta["xyz".index(axis)] > 0 else "-") + axis

    def direction(self, start: dict, end: dict) -> str | None:
        """Identify a one-site translation and change of split axis in half-lattice units."""
        if not start or not end or start["vacancy_site"] != end["vacancy_site"]:
            return None
        i, j = ("xyz".index(q["sia_orientation"]) for q in (start, end))
        delta = self.wrap(self.sites[end["sia_site"]] - self.sites[start["sia_site"]])
        d = np.rint(delta / (self.a / 2)).astype(int)
        if i == j or d @ d != 2 or not (abs(d[i]) == abs(d[j]) == 1):
            return None
        return (
            "".join("+" if a > 0 else "-" if a < 0 else "0" for a in d) + "/" + "xyz"[j]
        )


def expected_directions(axis: str) -> set[str]:
    """Two new axes times the four sign choices on the involved axes."""
    return {
        "".join(a if c == axis else b if c == new else "0" for c in "xyz") + "/" + new
        for new in "xyz"
        if new != axis
        for a in "+-"
        for b in "+-"
    }


def code_digest() -> str:
    """Return a SHA-256 of the pykmc sources, so runs of different codes are not pooled."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class CuPairRun:
    """Record accepted steps, and classify the outcome apart from the exit code."""

    summary = Path("cu_pair.json")
    steps = Path("cu_pair_steps.jsonl")
    transition = Path("cu_pair_transition.npz")

    def __init__(self, config: Config, system: System) -> None:
        """Start a fresh record after the initial minimization, on the driver."""
        if any(p.exists() for p in (self.summary, self.transition, self.steps)):
            raise FileExistsError("Use a fresh run directory for Cu pair outputs")
        from . import __version__

        c, rate, partn = config.control, config.rateconstant, config.partn
        assert partn is not None
        self.fcc = FCC(system)
        self.check_paths = c.cu_check_paths
        self.check_rotations = c.cu_check_rotations
        self.unique_fast = c.cu_unique_fast
        self.unique_all = c.cu_unique_all
        self.rejected: list[dict] = []
        self.filters: list[dict[str, Any]] = []
        # The last hop: its start, its saddle and the barrier of its way back
        self.last_hop: tuple[np.ndarray, np.ndarray, float] | None = None
        self.placements: dict[str, Any] = {}
        self.review: dict[str, Any] = {}
        self.state, _, self.geometry = self.fcc.assign(np.asarray(system.positions))
        self.data: dict[str, Any] = dict(
            run_number=c.cu_pair_run_id,
            pykmc_version=__version__,
            code_sha256=code_digest(),
            seed=c.seed,
            temperature_K=rate.T,
            k0_ps_inv=rate.k0,
            kb_eV_K=KB,
            mpi_sessions=c.n_sessions,
            searches_per_label=config.eventsearch.nsearch,
            fire_mode=partn.fire_mode,
            neighbor_skin_A=partn.neighbor_skin or LAMMPS_SKIN_A,
            refine_attempts=partn.r_max_attempts,
            refine_thr=c.refine_thr,
            refine_all=c.refine_all,
            check_paths=self.check_paths,
            check_rotations=self.check_rotations,
            unique_fast=self.unique_fast,
            unique_all=self.unique_all,
            sites=len(self.fcc.sites),
            a_A=self.fcc.a,
            steps=0,
            T_last_ps=0.0,
            far_checks=0,
            flagged_draws=0,
            warned_draws=0,
            rejected_placements=0,
            failed_placements=0,
            removed_paths=0,
            initial_pair=self.geometry,
        )
        self.steps.touch(exist_ok=False)
        self.finish("running")

    def outcome(self, crystal: bool) -> str | None:
        """Confirm a closed pair only if the site occupancy and the environments agree."""
        if self.state == "perfect" and crystal:
            return "recombined" if self.data["steps"] else "initially_perfect"
        if self.state != "pair" or crystal:
            return "ambiguous"
        return None

    def finish(self, status: str) -> None:
        """Write the summary, whose status stays ``running`` until a classified exit."""
        if self.rejected:
            self.data["unresolved_rejections"] = self.rejected
        tmp = self.summary.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(dict(self.data, status=status), allow_nan=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.summary)

    def note_placements(
        self, refinement: Refinement, subset: pd.DataFrame, active: ActiveEventTable
    ) -> None:
        """Record which placements gave no candidate, and the rate that was not refined.

        A failure is an event that does not apply at the site, or an exit that was
        lost. The record cannot tell them apart.
        """
        rows = subset.set_index(subset["idx_ref"].astype(int))
        failed = [
            dict(
                failure,
                barrier_eV=float(rows.at[failure["reference"], "energy_barrier"]),
                rate_ps_inv=float(rows.at[failure["reference"], "k"]),
            )
            for failure in refinement.failures
        ]
        unplaced, unrefined = self._not_refined(refinement, subset, active)
        self.placements = dict(
            refine_cut_ps_inv=refinement.k_thr,
            unplaced_rate_ps_inv=unplaced,
            unrefined_rate_ps_inv=unrefined,
            failed=failed,
            left_out=list(active.left_out),
        )

    @staticmethod
    def _not_refined(
        refinement: Refinement, subset: pd.DataFrame, active: ActiveEventTable
    ) -> tuple[float, float]:
        """Return the rate under the cut that the draw misses, and that it holds.

        The first is the stored rate of the added copies that were not placed. The
        second is summed over the unrefined rows of the list as it stands.
        """
        _, everything = refinement.get_total_refinements_todo(subset)
        native = [
            len(refinement.atomic_environment.get_atoms_with_id(row["event_id"]))
            * native_copies(row)
            for _, row in subset.iterrows()
        ]
        k = subset["k"].to_numpy(dtype=float)
        unplaced = (k * (everything - native))[k < refinement.k_thr].sum()
        rows = active.table
        return float(unplaced), float(rows.k[rows.refined != "T"].sum())

    def further_cut(
        self, refinement: Refinement, subset: pd.DataFrame, active: ActiveEventTable
    ) -> float | None:
        """Return a lower refinement cut if too much of the list is not refined.

        The first cut is taken from stored rates. The list can carry less once its
        events are refined and its repeats are gone, so the rest weighs more. The
        new cut leaves at most ``1 - refine_thr`` of the present list under it.
        """
        allowed = (1 - self.data["refine_thr"]) * float(active.table.k.sum())
        if sum(self._not_refined(refinement, subset, active)) <= allowed:
            return None
        k = subset["k"].to_numpy(dtype=float)
        weight = k * refinement.get_total_refinements_todo(subset)[1]
        under = np.unique(k[k < refinement.k_thr])[::-1]
        return next(float(cut) for cut in under if weight[k < cut].sum() <= allowed)

    def _is_distant(self, environments: int) -> bool:
        """Whether the two defects are far enough apart for eight free translations."""
        return (
            environments == FAR_ENVIRONMENTS
            and self.geometry.get("recombination_distance_A", 0) >= FAR_A
        )

    def _reconstruct(
        self, active: ActiveEventTable, idx: int, reconstruct: Callable
    ) -> Result[ReconstructionOutput, ErrorInfo]:
        """Reconstruct a row on the current minimum, once per step if it holds.

        The path is kept in the row's ``checked`` cell, and the draw executes it.
        """
        result = reconstruct(idx, active)
        if result.is_ok():
            if "checked" not in active.table:
                active.table["checked"] = pd.Series(
                    [None] * len(active.table), dtype=object
                )
            active.table.at[idx, "checked"] = result.ok_value()
        return result

    def _path(
        self,
        active: ActiveEventTable,
        idx: int,
        before: np.ndarray,
        reconstruct: Callable,
    ) -> tuple[ReconstructionOutput | None, str]:
        """Return a row's path if it starts at the current minimum, and its state."""
        result = self._reconstruct(active, idx, reconstruct)
        if not result.is_ok():
            return None, "unresolved"
        path = result.ok_value()
        if not self.fcc.gap(path.min1_positions, before) <= SAME_A:
            return None, "source_mismatch"
        return path, "measured"

    def remove_repeats(
        self,
        active: ActiveEventTable,
        before: np.ndarray,
        environments: int,
        reconstruct: Callable,
    ) -> None:
        """Drop verified copies of one path before the rates are summed.

        Two rows are copies if their barriers agree within 1 meV and every atom of
        the cell agrees within 0.01 A at the saddle and at the product. A doubtful
        case changes nothing and is flagged.
        """
        self.filters = []
        if not self.unique_fast:
            return
        if self._is_distant(environments):
            self._filter_distant(active, before, reconstruct)
        else:
            self._filter_failed_captures(active, before, reconstruct)
        if self.unique_all:
            self._filter_all(active, before, reconstruct)

    def _drop(
        self,
        active: ActiveEventTable,
        kind: str,
        copies: list[tuple[int, int, dict[str, float]]],
        refused: list[str],
    ) -> None:
        """Remove each (row, kept row, distances) of ``copies`` and report the rates."""
        rows = active.table
        before = float(rows.k.sum())

        def label(idx: int, prefix: str = "") -> dict[str, Any]:
            row = rows.loc[idx]
            return {
                f"{prefix}reference": int(row["num_reference_event"]),
                f"{prefix}atom": int(row["atom_index"]),
                f"{prefix}barrier_eV": float(row["energy_barrier"]),
                f"{prefix}rate_ps_inv": float(row["k"]),
            }

        removed = [label(i) | label(j, "kept_") | gaps for i, j, gaps in copies]
        if copies:
            active.remove([i for i, _, _ in copies])
        if removed or refused:
            self.filters.append(
                dict(
                    kind=kind,
                    refused=refused,
                    removed=removed,
                    total_before_ps_inv=before,
                    total_after_ps_inv=float(active.table.k.sum()),
                )
            )

    def _gaps(
        self, a: ReconstructionOutput, b: ReconstructionOutput
    ) -> dict[str, float]:
        """Return the largest atom distances between two paths."""
        return dict(
            source_max_A=self.fcc.gap(a.min1_positions, b.min1_positions),
            saddle_max_A=self.fcc.gap(a.saddle_positions, b.saddle_positions),
            product_max_A=self.fcc.gap(a.min2_positions, b.min2_positions),
        )

    def _filter_distant(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Reduce an overfull far list to its eight translations.

        All rows of the list have to be refined, valid and classified, and all
        eight directions present. Within a direction every pair must be a copy.
        """
        rows = active.table
        fast = [int(i) for i in rows.index[rows.energy_barrier < FAST_EV]]
        if len(fast) <= 8:
            return
        groups: dict[str, list[int]] = {}
        paths = {}
        reason = None
        for i in fast:
            path, kind = self._path(active, i, before, reconstruct)
            direction = None
            if path is not None:
                paths[i] = path
                end = self.fcc.assign(path.min2_positions)[2]
                direction = self.fcc.direction(self.geometry, end)
            if rows.at[i, "refined"] != "T" or direction is None:
                reason = "unclassified" if path is not None else kind
                break
            groups.setdefault(direction, []).append(i)
        expected = expected_directions(self.geometry["sia_orientation"])
        if reason is None and set(groups) != expected:
            reason = "incomplete directions"
        copies = []
        for members in groups.values():
            if reason is not None:
                break
            kept = min(members, key=lambda i: self._rank(active, i))
            for n, i in enumerate(members):
                if not all(
                    self._is_copy(active, paths, i, j) is True for j in members[:n]
                ):
                    reason = "distinct paths share a direction"
                if i != kept:
                    copies.append((i, kept, self._gaps(paths[i], paths[kept])))
        if reason is not None:
            self._drop(active, "distant", [], [reason])
        else:
            self._drop(active, "distant", copies, [])

    def _rank(self, active: ActiveEventTable, idx: int) -> tuple[int, int, int]:
        """Order the copies of a path whatever their rates, to choose the kept one."""
        row = active.table.loc[idx]
        return int(row["num_reference_event"]), int(row["atom_index"]), int(idx)

    def _is_copy(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        i: int,
        j: int,
    ) -> bool | None:
        """Whether two valid rows are one path. None if only their barriers differ."""
        if not self._same_path(paths[i], paths[j]):
            return False
        barrier = active.table["energy_barrier"]
        return True if abs(barrier.at[i] - barrier.at[j]) <= SAME_EV else None

    def _filter_failed_captures(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Drop a failed placement that repeats a capture another reference verifies.

        It misses its own product but lands on the same crystal, so its rate would
        shorten the wait. Only isolated pairs of refined native rows at one atom
        are compared.
        """
        rows = active.table
        native = rows[(rows.energy_barrier < FAST_EV) & (rows.refined == "T")]
        if "added" in native:
            native = native[~native.added.eq(True)]
        copies = []
        for _, group in native.groupby("atom_index"):
            energies = group.energy_barrier.to_numpy(dtype=float)
            close = np.abs(energies[:, None] - energies) <= SAME_EV
            for n in range(len(group)):
                partners = np.flatnonzero(close[n])
                if len(partners) != 2 or partners[0] != n or close[partners[1]].sum() != 2:  # fmt: skip
                    continue
                i, j = (int(group.index[m]) for m in partners)
                reference = rows["num_reference_event"]
                if reference.at[i] == reference.at[j]:
                    continue
                a, b = (self._reconstruct(active, m, reconstruct) for m in (i, j))
                if a.is_ok() == b.is_ok():
                    continue
                (bad, failed), (good, held) = (
                    ((j, b), (i, a)) if a.is_ok() else ((i, a), (j, b))
                )
                error, kept = failed.err_value(), held.ok_value()
                missed = (error.variables or {}).get("landing")
                if (
                    error.type != ErrorType.RECONSTRUCTION_INVALID_MIN2
                    or missed is None
                ):
                    continue
                if (
                    all(gap <= SAME_A for gap in self._gaps(kept, missed).values())
                    and all(
                        self.fcc.gap(p.min1_positions, before) <= SAME_A
                        and self.fcc.assign(p.min2_positions)[0] == "perfect"
                        for p in (kept, missed)
                    )
                ):  # fmt: skip
                    copies.append((bad, good, self._gaps(kept, missed)))
        self._drop(active, "failed_capture", copies, [])

    def _filter_all(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Keep one row of each set of valid copies, at any separation and atom.

        A set in which some pair is not a copy is left whole and flagged.
        """
        rows = active.table
        band = rows.index[(rows.energy_barrier < ROTATION_EV) & (rows.refined == "T")]
        paths: dict[int, ReconstructionOutput] = {}
        for idx in band:
            path, _ = self._path(active, idx, before, reconstruct)
            if path is not None:
                paths[int(idx)] = path
        copies, refused = [], []
        left = sorted(paths, key=lambda i: self._rank(active, i))
        while left:
            members = [left.pop(0)]
            for i in members:  # grows while linked rows are found
                linked = [
                    j for j in left if self._is_copy(active, paths, i, j) is not False
                ]
                members += linked
                left = [j for j in left if j not in linked]
            if all(
                self._is_copy(active, paths, i, j) is True
                for n, i in enumerate(members)
                for j in members[:n]
            ):
                kept = members[0]
                copies += [
                    (i, kept, self._gaps(paths[i], paths[kept])) for i in members[1:]
                ]
            else:
                refused.append(f"rows {sorted(members)} are only partly copies")
        self._drop(active, "all", copies, refused)

    def inspect(
        self,
        active: ActiveEventTable,
        before: np.ndarray,
        environments: int,
        reconstruct: Callable,
    ) -> None:
        """Check the candidates of an accepted draw. Nothing is changed.

        A far pair must have eight different translations. A repeated direction
        alone does not show a repeated saddle.
        """
        distant = self._is_distant(environments)
        rows = active.table
        fast = rows.index[rows.energy_barrier < FAST_EV]
        self.review = dict(
            distant=distant,
            environments=int(environments),
            fast_rows=len(fast),
            filters=self.filters,
            warnings=[],
            flagged=any(report["refused"] for report in self.filters),
        )
        if not self.check_paths:
            return
        directions: list[str] = []
        paths = []
        observations = []
        for idx in fast:
            path, kind = self._path(active, idx, before, reconstruct)
            direction = None
            if path is not None:
                paths.append((int(idx), path))
                end = self.fcc.assign(path.min2_positions)[2]
                direction = self.fcc.direction(self.geometry, end)
            if direction is not None:
                directions.append(direction)
            observations.append(dict(index=int(idx), direction=direction, kind=kind))
        duplicates = self._overlaps(paths)
        missing: list[str] = []
        if distant:
            expected = expected_directions(self.geometry["sia_orientation"])
            missing = sorted(expected - set(directions))
        repeated = sorted({d for d in directions if directions.count(d) > 1})
        self.review.update(
            verified_rows=len(paths),
            distinct_directions=len(set(directions)),
            missing=missing,
            repeated=repeated,
            overlapping_paths=duplicates,
            observations=observations,
            flagged=bool(
                self.review["flagged"]
                or duplicates
                or len(paths) != len(fast)
                or (distant and (missing or repeated or len(fast) != len(directions)))
            ),
        )
        self._check_return(active, before, reconstruct)
        if self.check_rotations:
            if distant:
                self._inspect_rotations(active, before, reconstruct)
            else:
                self._check_slow_exits(active, before, reconstruct)

    def _warn(self, kind: str, rate: float, flagged: bool, **details: Any) -> None:
        """Report a possible error of the total rate."""
        self.review["warnings"].append(dict(kind=kind, rate_ps_inv=rate, **details))
        self.review["flagged"] |= flagged

    def warned_rates(self) -> dict[str, float]:
        """Return the summed rate of the current warnings, by kind."""
        rates: dict[str, float] = {}
        for warning in self.review.get("warnings", ()):
            kind = warning["kind"]
            rates[kind] = rates.get(kind, 0.0) + warning["rate_ps_inv"]
        return rates

    def _check_return(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Warn if no exit undoes the last hop.

        Its way back leads through the same saddle, over the barrier that the two
        energies of the hop give. An atom that crosses the 9 A shell of an
        environment can hide that event.
        """
        if self.last_hop is None:
            return
        start, saddle, barrier = self.last_hop
        rows = active.table
        gaps = (rows.energy_barrier - barrier).abs()
        for idx in gaps[gaps <= RETURN_EV].sort_values().index:
            path, _ = self._path(active, idx, before, reconstruct)
            if (
                path is not None
                and self.fcc.gap(path.saddle_positions, saddle) <= RETURN_A
                and self.fcc.gap(path.min2_positions, start) <= RETURN_A
            ):
                return
        rate = self.data["k0_ps_inv"] * float(
            np.exp(-max(barrier, 0.0) / (KB * self.data["temperature_K"]))
        )
        # As much as refine_thr itself may leave out is no reason to hold a run
        share = rate / (float(rows.k.sum()) + rate)
        flagged = share > 1 - self.data["refine_thr"]
        self._warn("lost_return", rate, flagged, barrier_eV=float(barrier))

    def _check_slow_exits(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Warn of slower exits near the vacancy that fail.

        A row that fails its reconstruction still counts in the draw, so it is
        flagged. An event whose refinement failed may simply not apply there.
        """
        rows = active.table
        for idx in rows.index[
            rows.energy_barrier.between(FAST_EV, ROTATION_EV, "left")
        ]:
            path, kind = self._path(active, idx, before, reconstruct)
            if path is None:
                row = rows.loc[idx]
                self._warn(
                    "slow_exit_unresolved",
                    float(row["k"]),
                    True,
                    reference=int(row["num_reference_event"]),
                    atom=int(row["atom_index"]),
                    reason=kind,
                )
        for failure in self.placements.get("failed", ()):
            if FAST_EV <= failure["barrier_eV"] < ROTATION_EV:
                self._warn(
                    "slow_exit_not_placed",
                    failure["rate_ps_inv"] * failure["copies"],
                    False,
                    reference=failure["reference"],
                    atom=failure["atom"],
                    reason=failure["reason"],
                )

    def _overlaps(self, paths: list) -> list[list[int]]:
        """Return the pairs that share both the saddle and the product, atom by atom."""
        return [
            [j, i]
            for n, (i, a) in enumerate(paths)
            for j, b in paths[:n]
            if self._same_path(a, b)
        ]

    def _same_path(self, a: ReconstructionOutput, b: ReconstructionOutput) -> bool:
        """Compare the whole cell. Two saddles to one product are two paths."""
        return (
            self.fcc.gap(a.saddle_positions, b.saddle_positions) <= SAME_A
            and self.fcc.gap(a.min2_positions, b.min2_positions) <= SAME_A
        )

    def _inspect_rotations(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Check the slower band of a far pair: two signs of two new axes."""
        expected = {
            sign + axis
            for sign in "+-"
            for axis in "xyz"
            if axis != self.geometry["sia_orientation"]
        }
        rows = active.table
        band = rows.index[rows.energy_barrier.between(FAST_EV, ROTATION_EV, "left")]
        paths = []
        observations = []
        for idx in band:
            path, kind = self._path(active, idx, before, reconstruct)
            tag = None
            if path is not None:
                paths.append((int(idx), path))
                tag = self.fcc.rotation(self.geometry, path.min2_positions)
                kind = "rotation" if tag else "other"
            observations.append(dict(index=int(idx), orientation=tag, kind=kind))
        duplicates = self._overlaps(paths)
        missing = sorted(expected - {o["orientation"] for o in observations})
        flagged = bool(duplicates or missing or len(paths) != len(band))
        self.review["rotations"] = dict(
            observations=observations,
            missing=missing,
            overlapping_paths=duplicates,
            verified_rows=len(paths),
            flagged=flagged,
        )
        self.review["flagged"] |= flagged

    def accept(
        self,
        draw: Draw,
        table: pd.DataFrame,
        before: np.ndarray,
        path: ReconstructionOutput,
        after: np.ndarray,
    ) -> None:
        """Log the final BKL draw, without the rows rejected during reconstruction."""
        added = table["added"].eq(True) if "added" in table else [False] * len(table)
        candidates = [
            dict(
                atom=int(row["atom_index"]),
                reference=int(row["num_reference_event"]),
                rate_ps_inv=float(row["k"]),
                barrier_eV=float(row["energy_barrier"]),
                refined=str(row["refined"]),
                added=bool(extra),
            )
            for (_, row), extra in zip(table.iterrows(), added, strict=True)
        ]
        event = candidates[int(draw.selected)]
        record = dict(
            step=int(draw.step),
            dt_ps=float(draw.dt_ps),
            time_s=float(draw.time_s),
            total_rate_ps_inv=float(draw.total_rate),
            selected=int(draw.selected),
            candidates=candidates,
            audit=self.review,
            rejected=self.rejected,
            placements=self.placements,
            **event,
            **self.geometry,
        )
        with self.steps.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.data.update(
            steps=int(draw.step),
            T_last_ps=float(draw.time_s) * 1e12,
            Ea_prev_eV=self.data.get("Ea_last_eV"),
            Ea_last_eV=event["barrier_eV"],
            dT_prev_s=self.data.get("dT_last_s"),
            dT_last_s=float(draw.dt_ps) * 1e-12,
        )
        self.data["far_checks"] += int(self.review.get("distant", False))
        self.data["flagged_draws"] += int(self.review.get("flagged", False))
        self.data["warned_draws"] += int(bool(self.review.get("warnings")))
        self.data["rejected_placements"] += len(self.rejected)
        self.data["failed_placements"] += failed_copies(self.placements)
        self.data["removed_paths"] += sum(len(f["removed"]) for f in self.filters)
        self.review, self.placements, self.rejected = {}, {}, []
        self.filters = []
        self.last_hop = None
        if path.min1_etot is not None:
            reverse = event["barrier_eV"] + path.min1_etot - path.min2_etot
            self.last_hop = (before.copy(), path.saddle_positions, reverse)
        self.state, ids, geometry = self.fcc.assign(after)
        if self.state == "perfect":
            self._transition(
                ids, before, path.saddle_positions, after, event["refined"]
            )
        self.geometry = geometry

    def _transition(
        self,
        ids: np.ndarray,
        before: np.ndarray,
        saddle: np.ndarray,
        after: np.ndarray,
        refined: str,
    ) -> None:
        """Keep the last three frames, also when a chain of atoms fills the vacancy."""
        vacancy = self.geometry["vacancy_site"]
        atom = int(np.flatnonzero(ids == vacancy)[0])
        centre = self.fcc.sites[vacancy]
        distance = None
        if atom in self.geometry["sia_atoms"] and refined == "T":
            distance = float(np.linalg.norm(self.fcc.wrap(saddle[atom] - centre)))
        self.data.update(
            self.geometry,
            vacancy_filler=atom,
            saddle_refined=refined,
            saddle_distance_A=distance,
        )
        np.savez_compressed(
            self.transition,
            before_A=before,
            saddle_A=saddle,
            after_A=after,
            vacancy_A=centre,
            sia_atoms=self.geometry["sia_atoms"],
            vacancy_filler=atom,
            cell_A=np.eye(3) * self.fcc.length,
        )


def failed_copies(placements: dict[str, Any]) -> int:
    """Count the placements of a step whose refinement gave no candidate."""
    return sum(failure["copies"] for failure in placements.get("failed", ()))
