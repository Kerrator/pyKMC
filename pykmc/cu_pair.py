"""Record a run of one Frenkel pair in cubic periodic fcc Cu, and audit each draw.

The list is checked before the draw. `remove_repeats` drops verified copies of one path and
settles the placements that fail. A list that stays in doubt is held, and no time passes.
See docs/cu_frenkel_pairs.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import numpy as np
import pandas as pd
import scipy.spatial

from .constants import KB
from .result import Err, ErrorInfo, ErrorType, Ok, ReconstructionOutput, Result
from .symmetries import native_copies
from .utils.native import agreed, ira_library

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
CLOSE_A = (
    0.4  # nearer saddles to one product are refined further before they count apart
)
MERGE_EV = 0.005  # largest barrier difference of two close saddles of one rotation
ROTATION_BARRIER_EV = 0.23  # of the on-site rotation, to weigh one that is missing
MOVED_A = (
    0.1  # farthest a saddle may move when it is refined further, except a rotation
)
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


class Tight(NamedTuple):
    """A row whose saddle was refined further and still belongs to its path."""

    saddle: np.ndarray
    barrier: float
    moved: float
    path: ReconstructionOutput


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
    failures = Path("cu_pair_failures.jsonl")
    held = Path("cu_pair_held.npz")

    def __init__(
        self, config: Config, system: System, workers: list[dict] | None = None
    ) -> None:
        """Start a fresh record after the initial minimization, on the driver.

        ``workers`` names the libraries that each worker has loaded. The driver
        itself uses only IRA.
        """
        if any(
            p.exists()
            for p in (
                self.summary,
                self.transition,
                self.steps,
                self.failures,
                self.held,
            )
        ):
            raise FileExistsError("Use a fresh run directory for Cu pair outputs")
        from . import __version__

        c, rate, partn = config.control, config.rateconstant, config.partn
        assert partn is not None
        self.fcc = FCC(system)
        self.check_paths = c.cu_check_paths
        self.check_rotations = c.cu_check_rotations
        self.unique_fast = c.cu_unique_fast
        self.unique_all = c.cu_unique_all
        self.hold = c.cu_hold and c.cu_check_paths
        self.saddle_disp_thr = config.reconstruction.saddle_disp_thr
        self._refine: Callable | None = None
        self._reconstruct: Callable | None = None
        self._before = np.asarray(system.positions)
        self._tight: dict[int, Tight | None] = {}
        self._rerated: list[dict[str, Any]] = []
        # Drawn placements that failed, and the frames of each
        self.rejected: list[dict] = []
        self._rejected_frames: list[dict[str, np.ndarray]] = []
        # The two numbers of the last draw, for the choice and for the wait
        self.uniforms: list[float] = []
        self.filters: list[dict[str, Any]] = []
        # The failed placements of the step, and what became of each
        self.settled: list[dict[str, Any]] = []
        # Rows the engine had dropped: those that stay out, and those that return
        self.merged: list[dict[str, Any]] = []
        self.restored: list[dict[str, Any]] = []
        # The last hop: its start, its saddle and the barrier of its way back
        self.last_hop: tuple[np.ndarray, np.ndarray, float] | None = None
        self.placements: dict[str, Any] = {}
        self.review: dict[str, Any] = {}
        self.state, _, self.geometry = self.fcc.assign(np.asarray(system.positions))
        self.data: dict[str, Any] = dict(
            run_number=c.cu_pair_run_id,
            pykmc_version=__version__,
            code_sha256=code_digest(),
            libraries=agreed(workers or []) | {"ira": ira_library()},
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
            hold=self.hold,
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
            settled_placements=0,
            restored_paths=0,
            merged_paths=0,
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

    def _path(
        self,
        active: ActiveEventTable,
        idx: int,
        before: np.ndarray,
        reconstruct: Callable,
    ) -> tuple[ReconstructionOutput | None, str]:
        """Return a row's path if it starts at the current minimum, and its state.

        Each row is reconstructed once per step. A path that holds is kept in the
        row's ``checked`` cell, and the draw executes it. It is kept only once its
        start is confirmed here, because the engine accepts a start within the
        matching tolerance. A failure is kept in the ``failed`` cell.
        """
        rows = active.table
        for column in ("checked", "failed"):
            if column not in rows:
                rows[column] = pd.Series([None] * len(rows), index=rows.index, dtype=object)  # fmt: skip
        failed = rows.at[idx, "failed"]
        if isinstance(failed, dict):
            return None, failed["kind"]
        checked = rows.at[idx, "checked"]
        known = isinstance(checked, ReconstructionOutput)
        result = Ok(checked) if known else reconstruct(idx, active)
        if result.is_ok():
            path = result.ok_value()
            gap = self.fcc.gap(path.min1_positions, before)
            if gap <= SAME_A:
                rows.at[idx, "checked"] = path
                return path, "measured"
            failed = dict(kind="source_mismatch", error="SOURCE_GAP", landing=path)
            failed["message"] = f"the path starts {gap:.4g} A from the minimum"
        else:
            failed = dict(kind="unresolved") | self._report(result.err_value())
        rows.at[idx, "checked"] = None
        rows.at[idx, "failed"] = failed
        return None, failed["kind"]

    @staticmethod
    def _report(error: ErrorInfo) -> dict[str, Any]:
        """Return what a failed reconstruction says of its path."""
        details = error.variables or {}
        return dict(
            {key: details.get(key) for key in ("landing", "start", "saddle")},
            error=error.type.name,
            message=str(error.message),
        )

    def _material(self, active: ActiveEventTable) -> list[int]:
        """Return the refined rows whose path has to be verified before the draw.

        The rest are the slowest rows, which together carry at most
        ``1 - refine_thr`` of the rate.
        """
        rate = active.table.k.astype(float).sort_values()
        heavy = rate.index[rate.cumsum() > (1 - self.data["refine_thr"]) * rate.sum()]
        return sorted(int(i) for i in heavy if active.table.at[i, "refined"] == "T")

    def confirm(
        self, result: Result[ReconstructionOutput, ErrorInfo], before: np.ndarray
    ) -> Result[ReconstructionOutput, ErrorInfo]:
        """Refuse a drawn path that does not start at the current minimum."""
        if not self.check_paths or not result.is_ok():
            return result
        path = result.ok_value()
        gap = self.fcc.gap(path.min1_positions, before)
        if gap <= SAME_A:
            return result
        message = f"the path starts {gap:.4g} A from the minimum"
        kind = ErrorType.RECONSTRUCTION_INVALID_PLACEMENT
        return Err(ErrorInfo(kind, message, variables={"landing": path}))

    def remove_repeats(
        self,
        active: ActiveEventTable,
        before: np.ndarray,
        environments: int,
        reconstruct: Callable,
        refine: Callable | None = None,
    ) -> None:
        """Drop verified copies of one path, and settle failed placements.

        Two rows are copies if their barriers agree within 1 meV and every atom of
        the cell agrees within 0.01 A at the start, the saddle and the product. A
        doubtful case changes nothing and is flagged. ``refine(active, rows)``
        refines rows again from their own saddles to a tenth of the force limit, and
        gives the saddle of the whole cell and the barrier of each, or None.
        """
        self.filters, self.settled, self.merged, self.restored = [], [], [], []
        self._tight, self._refine, self._rerated = {}, refine, []
        self._before, self._reconstruct = before, reconstruct
        if not self.check_paths:
            return
        self._recheck_dropped(active, before, reconstruct)
        if self.unique_fast:
            self._settle_failed(active, before, reconstruct)
            if self._is_distant(environments):
                self._filter_distant(active, before, reconstruct)
        self._filter_all(active, before, reconstruct)
        if self.unique_fast:
            # A failed row may have matched two copies, of which one is left
            self._settle_failed(active, before, reconstruct)

    def _remove(self, active: ActiveEventTable, gone: list[int]) -> None:
        """Remove rows, and keep what is known of the others under their new labels."""
        kept = [i for i in active.table.index if i not in gone]
        self._tight = {
            n: self._tight[i] for n, i in enumerate(kept) if i in self._tight
        }
        active.remove(gone)

    def _recheck_dropped(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Take back the exits that the engine's own duplicate checks dropped.

        Those checks accept 0.4 A and, at one atom, 0.1 eV. Every refined row they
        dropped is compared again over the whole cell, whatever its rate, because
        the total it is weighed against is not final yet. A row stays out in three
        cases, each reported in ``merged`` with its evidence: it is a copy of a row
        in the list, it is a close saddle of the same on-site rotation, or it
        returns to the start. Any other row returns to the list and is judged with
        it, so a comparison that cannot be settled holds the draw.
        """
        dropped, active.dropped = active.dropped, None
        if dropped is None or not len(dropped):
            return
        dropped = dropped[dropped.refined == "T"]
        if not len(dropped):
            return
        first = len(active.table)
        active.table = pd.concat([active.table, dropped], ignore_index=True)
        rows = active.table
        for column in ("checked", "failed"):
            if column in rows:  # an absent cell is None, not NaN
                rows[column] = rows[column].astype(object).where(rows[column].notna(), None)  # fmt: skip
        known: dict[int, ReconstructionOutput] = {}
        for idx in [*self._partners(active, first), *range(first, len(rows))]:
            path, _ = self._path(active, idx, before, reconstruct)
            if path is None:
                path = self._landing(rows.at[idx, "failed"], before)
            if path is not None and (
                self.fcc.gap(path.min2_positions, before) > RETURN_A  # else no exit
            ):
                known[idx] = path
        self._tighten_close(active, known)
        gone: list[int] = []
        for idx in range(first, len(rows)):
            others = [j for j in known if j < idx and j not in gone]
            entry = (
                self._why_out(active, known, idx, others)
                if idx in known
                else self._returns(rows.loc[idx], before)
            )
            if entry is None:
                self.restored.append(self._label(rows.loc[idx]))
            else:
                self.merged.append(entry)
                gone.append(idx)
        self._remove(active, gone)

    def _partners(self, active: ActiveEventTable, first: int) -> list[int]:
        """Return the rows before ``first`` that a row from there on may repeat."""
        rows = active.table
        listed = rows.index[:first]
        barriers = rows.energy_barrier.to_numpy(dtype=float)
        near = [
            int(i)
            for i in listed
            if rows.at[i, "refined"] == "T"
            and np.abs(barriers[first:] - barriers[i]).min() <= 2 * MERGE_EV
        ]
        return sorted({i for i in self._material(active) if i < first} | set(near))

    def _why_out(
        self,
        active: ActiveEventTable,
        known: dict[int, ReconstructionOutput],
        idx: int,
        others: list[int],
    ) -> dict[str, Any] | None:
        """Say which row a dropped one repeats and why. None if it has to return."""
        rows = active.table
        found = {j: self._compare(active, known, idx, j) for j in others}
        if any(same is None for same, _ in found.values()):
            return None
        for j, (same, proof) in found.items():
            if same:
                self._resolve_rate(active, j, proof)
                kept = self._label(rows.loc[j], "kept_")
                return dict(kind="copy") | self._label(rows.loc[idx]) | kept | proof
        for j, (_, proof) in found.items():
            barriers = [float(rows.at[i, "energy_barrier"]) for i in (idx, j)]
            turns = [self._turn(known[i]) for i in (idx, j)]
            if (
                turns[0] is not None
                and turns[0] == turns[1]
                and proof["product_max_A"] <= SAME_A
                and proof["source_max_A"] <= SAME_A
                and proof["saddle_max_A"] <= CLOSE_A
                and abs(barriers[0] - barriers[1]) <= MERGE_EV
                and FAST_EV <= min(barriers)
                and max(barriers) < ROTATION_EV
            ):
                entry = dict(kind="rotation", rotation=turns[0], kept_rotation=turns[1])
                kept = self._label(rows.loc[j], "kept_")
                return entry | self._label(rows.loc[idx]) | kept | proof
        return None

    def _returns(self, row: pd.Series, before: np.ndarray) -> dict[str, Any] | None:
        """Report an added copy that starts here and comes back. It is no exit."""
        path = row["checked"]
        if not isinstance(path, ReconstructionOutput):
            path = (row["failed"] or {}).get("landing")
        if path is None or row.get("added") is not True:
            return None
        start = self.fcc.gap(path.min1_positions, before)
        end = self.fcc.gap(path.min2_positions, before)
        if start > SAME_A or end > RETURN_A:
            return None
        gaps = dict(source_max_A=start, return_max_A=end)
        return dict(kind="returns") | self._label(row) | gaps

    def _turn(self, path: ReconstructionOutput) -> str | None:
        """Name the on-site rotation a path makes, from the atoms' labels."""
        return self.fcc.rotation(self.geometry, path.min2_positions)

    @staticmethod
    def _label(row: pd.Series, prefix: str = "") -> dict[str, Any]:
        """Name a row in the record."""
        return {
            f"{prefix}reference": int(row["num_reference_event"]),
            f"{prefix}atom": int(row["atom_index"]),
            f"{prefix}barrier_eV": float(row["energy_barrier"]),
            f"{prefix}rate_ps_inv": float(row["k"]),
        }

    def _drop(
        self,
        active: ActiveEventTable,
        kind: str,
        copies: list[tuple[int, int, dict[str, float]]],
        refused: list[str],
    ) -> None:
        """Remove each (row, kept row, proof) of ``copies`` and report the rates.

        ``rerated`` lists the rows whose rate was resolved since the last report.
        The totals are those before that and after the removals.
        """
        rows = active.table
        for _, j, proof in copies:
            self._resolve_rate(active, j, proof)
        rerated, self._rerated = self._rerated, []
        change = sum(r["new_rate_ps_inv"] - r["rate_ps_inv"] for r in rerated)
        before = float(rows.k.sum()) - change
        removed = [
            self._label(rows.loc[i]) | self._label(rows.loc[j], "kept_") | proof
            for i, j, proof in copies
        ]
        if copies:
            self._remove(active, [i for i, _, _ in copies])
        if removed or refused or rerated:
            self.filters.append(
                dict(
                    kind=kind,
                    refused=refused,
                    removed=removed,
                    rerated=rerated,
                    total_before_ps_inv=before,
                    total_after_ps_inv=float(active.table.k.sum()),
                )
            )

    def _resolve_rate(
        self, active: ActiveEventTable, idx: int, proof: dict[str, float]
    ) -> None:
        """Give a kept row the barrier of its further refinement, if that differs.

        The proof then rests on a barrier that is not the listed one. Up to 1 meV
        apart, the listed barrier stands.
        """
        tight = self._tight.get(idx)
        listed = float(active.table.at[idx, "energy_barrier"])
        if "kept_refined_barrier_eV" not in proof:
            return
        assert tight is not None
        if abs(tight.barrier - listed) > SAME_EV:
            old = self._label(active.table.loc[idx])
            self._place(active.table, idx, tight.saddle, tight.barrier)
            self._adopt(active, idx, tight.path)
            self._note_rate(old, self._label(active.table.loc[idx]))
        if listed != float(active.table.at[idx, "energy_barrier"]):
            proof.setdefault("kept_listed_barrier_eV", listed)

    def _note_rate(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        """Record a resolved rate, and give it to the reports that name the row."""
        self._rerated.append(old | {f"new_{k}": new[k] for k in ("barrier_eV", "rate_ps_inv")})  # fmt: skip
        reports = [path for report in self.filters for path in report["removed"]]
        for path in self.merged + reports:
            if all(path.get(f"kept_{key}") == value for key, value in old.items()):
                path.setdefault("kept_listed_barrier_eV", old["barrier_eV"])
                path |= {f"kept_{key}": value for key, value in new.items()}

    def _place(
        self, rows: pd.DataFrame, idx: int, saddle: np.ndarray, barrier: float
    ) -> None:
        """Move a row to this saddle of the whole cell, and rate it again."""
        atoms = np.asarray(rows.at[idx, "neighbors"], dtype=int)
        shift = self.fcc.wrap(saddle - self._before)
        moved = np.linalg.norm(shift, axis=1) > self.saddle_disp_thr
        moved[atoms] = False
        outer = np.flatnonzero(moved)
        rows.at[idx, "saddle_positions"] = saddle[atoms]
        rows.at[idx, "outer_atoms"] = outer
        rows.at[idx, "outer_saddle_displacements"] = shift[outer]
        rows.at[idx, "energy_barrier"] = barrier
        kt = KB * self.data["temperature_K"]
        rows.at[idx, "k"] = self.data["k0_ps_inv"] * float(np.exp(-barrier / kt))
        rows.at[idx, "failed"] = None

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
                    self._compare(active, paths, i, j)[0] is True for j in members[:n]
                ):
                    reason = "distinct paths share a direction"
                if i != kept:
                    copies.append((i, kept, self._compare(active, paths, i, kept)[1]))
        if reason is not None:
            self._drop(active, "distant", [], [reason])
        else:
            self._drop(active, "distant", copies, [])

    def _rank(self, active: ActiveEventTable, idx: int) -> tuple[int, int, int]:
        """Order the copies of a path whatever their rates, to choose the kept one."""
        row = active.table.loc[idx]
        return int(row["num_reference_event"]), int(row["atom_index"]), int(idx)

    def _compare(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        i: int,
        j: int,
        further: bool = False,
    ) -> tuple[bool | None, dict[str, float]]:
        """Whether two paths are one, None if that cannot be told, and the evidence.

        This is the only comparison of paths. Copies agree at the start, the saddle
        and the product. At the force limit of a refinement, those of one hop stop up
        to about 0.01 A apart, so close saddles are refined further and compared
        again. The evidence then holds the first distance too, how far each saddle
        moved and both barriers.

        An on-site rotation, told by the atoms' labels, can have a direction along
        which its energy changes by some 0.01 meV over 0.1 A. More force calls do
        not always settle that, so its close saddles count apart unless
        ``further``, and `_close_saddles` lists them.
        """
        a, b = paths[i], paths[j]
        product = self.fcc.gap(a.min2_positions, b.min2_positions)
        if product > 10 * SAME_A:
            return False, dict(product_max_A=product)
        proof = self._gaps(a, b)
        gap = proof["saddle_max_A"]
        ends = max(proof["source_max_A"], proof["product_max_A"])
        barrier = active.table["energy_barrier"]
        difference = abs(float(barrier.at[i]) - float(barrier.at[j]))
        if gap > CLOSE_A:
            return False, proof
        if gap <= SAME_A and difference <= SAME_EV:
            return True if ends <= SAME_A else None, proof
        soft = self._is_soft(active, paths, i, j)
        if self._refine is None or (soft and not further):
            return False if gap > SAME_A else None, proof
        self._tighten(active, paths, [i, j])
        first, second = self._tight[i], self._tight[j]
        if first is None or second is None:
            return False if soft else None, proof
        gap = self.fcc.gap(first.saddle, second.saddle)
        difference = abs(first.barrier - second.barrier)
        proof |= dict(
            first_saddle_max_A=proof["saddle_max_A"],
            saddle_max_A=gap,
            moved_A=first.moved,
            kept_moved_A=second.moved,
            refined_barrier_eV=first.barrier,
            kept_refined_barrier_eV=second.barrier,
        )
        if gap <= SAME_A:
            same = difference <= SAME_EV and ends <= SAME_A
            return True if same else None, proof
        # Two saddles, unless they may still be moving toward each other
        apart = soft or gap > MOVED_A or difference > SAME_EV
        return False if apart else None, proof

    def _is_soft(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        i: int,
        j: int,
    ) -> bool:
        """Whether two paths make the same on-site rotation, over a slow barrier."""
        barriers = active.table["energy_barrier"]
        turn = self._turn(paths[i])
        return (
            min(float(barriers.at[i]), float(barriers.at[j])) >= FAST_EV
            and turn is not None
            and turn == self._turn(paths[j])
        )

    def _tighten(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        labels: list[int],
    ) -> None:
        """Refine these rows further, each once per step, and check each result."""
        assert self._refine is not None
        new = [i for i in labels if i not in self._tight]
        if new:
            for i, found in zip(new, self._refine(active, new), strict=True):
                self._tight[i] = self._continued(active, i, paths[i], found)

    def _continued(
        self,
        active: ActiveEventTable,
        idx: int,
        path: ReconstructionOutput,
        found: tuple[np.ndarray, float] | None,
    ) -> Tight | None:
        """Return a further refinement only if it still describes the row's path.

        The search may leave the first saddle for another one. It has to stay near
        it, in place and in energy. If it moved by more than 0.01 A, it is
        reconstructed again and has to link the same two minima.
        """
        if found is None:
            return None
        saddle, barrier = found[0], float(found[1])
        moved = self.fcc.gap(saddle, path.saddle_positions)
        listed = float(active.table.at[idx, "energy_barrier"])
        if moved > self._reach(path) or abs(barrier - listed) > MERGE_EV:
            return None
        if moved > SAME_A:
            end = path.min2_positions
            trial = self._trial(active, idx, saddle, barrier, end)
            assert self._reconstruct is not None
            again, _ = self._path(trial, idx, self._before, self._reconstruct)
            if again is None or self.fcc.gap(again.min2_positions, end) > SAME_A:
                return None
            path = again
        return Tight(saddle, barrier, moved, path)

    def _reach(self, path: ReconstructionOutput) -> float:
        """Return how far a saddle of this path may move when it is refined further."""
        return CLOSE_A if self._turn(path) is not None else MOVED_A

    def _trial(
        self,
        active: ActiveEventTable,
        idx: int,
        saddle: np.ndarray,
        barrier: float,
        end: np.ndarray | None = None,
    ) -> Any:
        """Return a table with a copy of one row, moved to another saddle."""
        rows = active.table.loc[[idx]].copy()
        for column in ("checked", "failed"):
            rows[column] = pd.Series([None], index=[idx], dtype=object)
        self._place(rows, idx, saddle, barrier)
        if end is not None:
            rows.at[idx, "final_positions"] = end[np.asarray(rows.at[idx, "neighbors"], dtype=int)]  # fmt: skip
        return SimpleNamespace(table=rows)

    def _tighten_close(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        further: bool = False,
    ) -> None:
        """Refine at once all the rows that `_compare` will ask for."""
        if self._refine is None:
            return
        wanted: set[int] = set()
        barriers = active.table["energy_barrier"]
        for n, (i, a) in enumerate(paths.items()):
            for j, b in list(paths.items())[:n]:
                gap = self.fcc.gap(a.saddle_positions, b.saddle_positions)
                difference = abs(float(barriers.at[i]) - float(barriers.at[j]))
                if (
                    gap <= CLOSE_A
                    and (gap > SAME_A or difference > SAME_EV)
                    and self.fcc.gap(a.min2_positions, b.min2_positions) <= 10 * SAME_A
                    and (further or not self._is_soft(active, paths, i, j))
                ):
                    wanted |= {i, j}
        self._tighten(active, paths, sorted(wanted))

    def _verify(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> tuple[dict[int, ReconstructionOutput], list[int]]:
        """Reconstruct every material row. Return the paths that hold, and the rest."""
        paths, failed = {}, []
        for idx in self._material(active):
            path, _ = self._path(active, idx, before, reconstruct)
            if path is None:
                failed.append(idx)
            else:
                paths[idx] = path
        return paths, failed

    def _settle_failed(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Decide what each failed placement is, before it can shorten the wait.

        A placement fails if the relaxation from its saddle misses the end that its
        event predicts. Where it went decides:

        - Exactly one verified row has the same start, saddle and product: the
          placement repeats that row and leaves the draw.
        - No verified row does, and it links the current minimum to another one: it
          is an exit of its own, and keeps the end that was measured.
        - It went nowhere known: it is refined once more from its own saddle.

        Anything else stays as it is, and holds the draw. No catalogue event is
        purged, because one failed placement does not show that its event is wrong.
        """
        rows = active.table
        paths, failed = self._verify(active, before, reconstruct)
        copies = []
        for idx in failed:
            report = rows.at[idx, "failed"]
            entry = self._label(rows.loc[idx]) | dict(
                error=report["error"], message=report["message"], outcome="unresolved"
            )
            landing = self._landing(report, before)
            if landing is None and self._refine is not None:
                landing = self._place_again(active, idx, before, reconstruct)
                entry["refined_again"] = True
            if landing is not None:
                trial = paths | {idx: landing}
                near = {idx: landing} | self._near(landing, paths)
                self._tighten_close(active, near, further=True)
                found = {j: self._compare(active, trial, idx, j, True) for j in paths}
                same = {j: copy for j, (copy, _) in found.items()}
                twins = [j for j, copy in same.items() if copy is True]
                if len(twins) == 1 and None not in same.values():
                    (kept,) = twins
                    copies.append((idx, kept, found[kept][1]))
                    entry |= dict(outcome="copy") | self._label(rows.loc[kept], "kept_")
                elif not twins and None not in same.values():
                    self._adopt(active, idx, landing)
                    paths[idx] = landing
                    entry["outcome"] = "own_exit"
            self._note_settled(entry, self._frames(report, landing), before)
        self._drop(active, "failed", copies, [])

    def _near(
        self, path: ReconstructionOutput, paths: dict[int, ReconstructionOutput]
    ) -> dict[int, ReconstructionOutput]:
        """Return the paths whose saddle is close to that of ``path``."""
        return {
            j: other
            for j, other in paths.items()
            if self.fcc.gap(path.saddle_positions, other.saddle_positions) <= CLOSE_A
        }

    def _landing(
        self, report: dict[str, Any], before: np.ndarray
    ) -> ReconstructionOutput | None:
        """Return the measured path of a failed row, if it is an exit of this minimum."""
        path = report["landing"]
        if (
            path is None
            or self.fcc.gap(path.min1_positions, before) > SAME_A
            or self.fcc.gap(path.min2_positions, before) <= CLOSE_A
            or self.fcc.assign(path.min2_positions)[0] == "ambiguous"
        ):
            return None
        return path

    def _place_again(
        self,
        active: ActiveEventTable,
        idx: int,
        before: np.ndarray,
        reconstruct: Callable,
    ) -> ReconstructionOutput | None:
        """Refine a failed row further and reconstruct it from the new saddle.

        The row changes only if that gives a path of this minimum, from a saddle
        that is still the row's own.
        """
        assert self._refine is not None
        if idx in self._tight:
            return None
        self._tight[idx] = None
        (found,) = self._refine(active, [idx])
        rows = active.table
        listed = float(rows.at[idx, "energy_barrier"])
        if found is None or abs(float(found[1]) - listed) > MERGE_EV:
            return None
        saddle, barrier = found[0], float(found[1])
        atoms = np.asarray(rows.at[idx, "neighbors"], dtype=int)
        shift = self.fcc.wrap(saddle[atoms] - rows.at[idx, "saddle_positions"])
        moved = float(np.linalg.norm(shift, axis=1).max())
        trial = self._trial(active, idx, saddle, barrier)
        path, _ = self._path(trial, idx, before, reconstruct)
        if path is None:
            path = self._landing(trial.table.at[idx, "failed"], before)
        if path is None or moved > self._reach(path):
            return None
        old = self._label(rows.loc[idx])
        self._place(rows, idx, saddle, barrier)
        for column in ("checked", "failed"):
            rows.at[idx, column] = trial.table.at[idx, column]
        self._note_rate(old, self._label(rows.loc[idx]))
        self._tight[idx] = Tight(saddle, barrier, moved, path)
        return path

    @staticmethod
    def _adopt(active: ActiveEventTable, idx: int, path: ReconstructionOutput) -> None:
        """Give a row the path that was measured, so the draw executes that one."""
        rows = active.table
        rows.at[idx, "checked"], rows.at[idx, "failed"] = path, None
        atoms = rows.loc[idx].get("neighbors")
        if isinstance(atoms, np.ndarray):
            rows.at[idx, "final_positions"] = path.min2_positions[atoms]

    @staticmethod
    def _frames(
        report: dict[str, Any], path: ReconstructionOutput | None = None
    ) -> dict[str, np.ndarray]:
        """Return what is known of a failed row's start, saddle and landing."""
        path = path or report["landing"]
        if path is None:
            return {k: report[k] for k in ("start", "saddle") if report[k] is not None}
        return dict(
            start=path.min1_positions,
            saddle=path.saddle_positions,
            landing=path.min2_positions,
        )

    def _note_settled(
        self, entry: dict[str, Any], frames: dict[str, np.ndarray], before: np.ndarray
    ) -> None:
        """Keep what a failed placement was, with the atoms its path moves."""
        entry["step"] = self.data["steps"] + 1
        self.settled = [
            e for e in self.settled
            if (e["reference"], e["atom"], e["barrier_eV"])
            != (entry["reference"], entry["atom"], entry["barrier_eV"])
        ] + [entry]  # fmt: skip
        self._keep_failure(entry, frames, before)

    def _keep_failure(
        self, entry: dict[str, Any], frames: dict[str, np.ndarray], before: np.ndarray
    ) -> None:
        """Append a failed path to its file, for the atoms it moves."""
        evidence: dict[str, Any] = dict(entry)
        if frames:
            shifts = {k: self.fcc.wrap(x - before) for k, x in frames.items()}
            moved = np.max([np.linalg.norm(s, axis=1) for s in shifts.values()], axis=0)
            atoms = np.flatnonzero(moved > 0.02)
            evidence["atoms"] = atoms.tolist()
            evidence["minimum_A"] = before[atoms].round(5).tolist()
            for name, shift in shifts.items():
                evidence[f"{name}_shift_A"] = shift[atoms].round(5).tolist()
        with self.failures.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(evidence, allow_nan=False) + "\n")

    def _filter_all(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Keep one row of each set of valid copies, at any separation and atom.

        A set in which some pair is not a copy is left whole and flagged. Without
        ``cu_unique_all`` every set is.
        """
        paths, _ = self._verify(active, before, reconstruct)
        self._tighten_close(active, paths)
        copies, refused = [], []
        left = sorted(paths, key=lambda i: self._rank(active, i))
        while left:
            members = [left.pop(0)]
            for i in members:  # grows while linked rows are found
                linked = [
                    j
                    for j in left
                    if self._compare(active, paths, i, j)[0] is not False
                ]
                members += linked
                left = [j for j in left if j not in linked]
            if len(members) == 1:
                continue
            whole = all(
                self._compare(active, paths, i, j)[0] is True
                for n, i in enumerate(members)
                for j in members[:n]
            )
            if not whole:
                refused.append(f"rows {sorted(members)} are only partly copies")
            elif self.unique_all:
                kept = members[0]
                copies += [
                    (i, kept, self._compare(active, paths, i, kept)[1])
                    for i in members[1:]
                ]
            else:
                refused.append(f"rows {sorted(members)} are copies of one path")
        self._drop(active, "all", copies, refused)

    def inspect(
        self,
        active: ActiveEventTable,
        before: np.ndarray,
        environments: int,
        reconstruct: Callable,
    ) -> None:
        """Judge the final list, before a draw is made from it. Nothing is changed.

        A far pair must have eight different translations. A repeated direction
        alone does not show a repeated saddle. A flagged list is held.
        """
        distant = self._is_distant(environments)
        rows = active.table
        fast = rows.index[rows.energy_barrier < FAST_EV]
        self.review = dict(
            distant=distant,
            environments=int(environments),
            fast_rows=len(fast),
            filters=self.filters,
            settled=self.settled,
            merged=self.merged,
            restored=self.restored,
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
        duplicates = self._overlaps(active, dict(paths))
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
        valid, failed = self._verify(active, before, reconstruct)
        self.review["close_saddles"] = self._close_saddles(active, valid)
        for idx in failed:
            row = rows.loc[idx]
            self._warn(
                "unresolved_exit",
                float(row["k"]),
                True,
                reference=int(row["num_reference_event"]),
                atom=int(row["atom_index"]),
                reason=row["failed"]["kind"],
            )
        self._check_return(active, before, reconstruct)
        if self.check_rotations:
            if distant:
                self._inspect_rotations(active, before, reconstruct)
            else:
                self._note_missing_slow_exits()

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
        environment can hide that event. If the hop turned the interstitial on its
        site, as the labels of its atoms tell, the way back may stop elsewhere on
        that flat saddle, so there a close one is enough.
        """
        if self.last_hop is None:
            return
        start, saddle, barrier = self.last_hop
        rows = active.table
        turn = self.fcc.rotation(self.geometry, start)
        near = RETURN_A if turn is None else CLOSE_A
        gaps = (rows.energy_barrier - barrier).abs()
        for idx in gaps[gaps <= RETURN_EV].sort_values().index:
            path, _ = self._path(active, idx, before, reconstruct)
            if path is None:
                continue
            apart = dict(
                saddle_max_A=self.fcc.gap(path.saddle_positions, saddle),
                product_max_A=self.fcc.gap(path.min2_positions, start),
            )
            if apart["saddle_max_A"] <= near and apart["product_max_A"] <= RETURN_A:
                label = self._label(rows.loc[idx])
                self.review["way_back"] = label | apart | dict(rotation=turn)
                return
        rate = self.data["k0_ps_inv"] * float(
            np.exp(-max(barrier, 0.0) / (KB * self.data["temperature_K"]))
        )
        # As much as refine_thr itself may leave out is no reason to hold a run
        share = rate / (float(rows.k.sum()) + rate)
        flagged = share > 1 - self.data["refine_thr"]
        self._warn("lost_return", rate, flagged, barrier_eV=float(barrier))

    def _close_saddles(
        self, active: ActiveEventTable, paths: dict[int, ReconstructionOutput]
    ) -> list[dict[str, Any]]:
        """List the rows whose saddle is close to that of another row to the same end.

        Each may be a second saddle of that hop or the same one, less converged.
        """
        found = []
        for n, (i, a) in enumerate(paths.items()):
            for j, b in list(paths.items())[:n]:
                gaps = self._gaps(a, b)
                if (
                    gaps["product_max_A"] <= SAME_A
                    and SAME_A < gaps["saddle_max_A"] <= CLOSE_A
                ):
                    rows = active.table
                    found.append(
                        self._label(rows.loc[i])
                        | self._label(rows.loc[j], "other_")
                        | gaps
                    )
                    break
        return found

    def _note_missing_slow_exits(self) -> None:
        """Warn of slower events near the vacancy that could not be refined.

        Such an event may simply not apply there.
        """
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

    def _overlaps(
        self, active: ActiveEventTable, paths: dict[int, ReconstructionOutput]
    ) -> list[list[int]]:
        """Return the pairs of rows that are one path, or that may be."""
        return [
            [j, i]
            for n, i in enumerate(paths)
            for j in list(paths)[:n]
            if self._compare(active, paths, i, j)[0] is not False
        ]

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
        duplicates = self._overlaps(active, dict(paths))
        missing = sorted(expected - {o["orientation"] for o in observations})
        # Turns that would carry less than refine_thr may leave out are no reason to hold
        lost = len(missing) * self.data["k0_ps_inv"] * float(
            np.exp(-ROTATION_BARRIER_EV / (KB * self.data["temperature_K"]))
        )  # fmt: skip
        failed = float(rows.k[[i for i in band if i not in dict(paths)]].sum())
        share = (lost + failed) / (float(rows.k.sum()) + lost)
        flagged = bool(duplicates) or share > 1 - self.data["refine_thr"]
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
        candidates = self._candidates(table)
        event = candidates[int(draw.selected)]
        record = dict(
            step=int(draw.step),
            dt_ps=float(draw.dt_ps),
            time_s=float(draw.time_s),
            total_rate_ps_inv=float(draw.total_rate),
            selected=int(draw.selected),
            uniforms=self.uniforms,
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
        self.data["settled_placements"] += len(self.settled)
        self.data["restored_paths"] += len(self.restored)
        self.data["merged_paths"] += len(self.merged)
        self.review, self.placements = {}, {}
        self.rejected, self._rejected_frames = [], []
        self.filters, self.settled, self.merged, self.restored = [], [], [], []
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

    @staticmethod
    def _candidates(table: pd.DataFrame) -> list[dict[str, Any]]:
        """Return the list as it is recorded."""
        added = table["added"].eq(True) if "added" in table else [False] * len(table)
        return [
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

    def reject(
        self,
        active: ActiveEventTable,
        idx: int,
        error: ErrorInfo,
        before: np.ndarray,
    ) -> None:
        """Keep a drawn placement that failed, and its draw, before its row goes.

        The draw was made from the whole list, so its two random numbers and that
        total are kept with the row. No time passes for it.
        """
        row, report = active.table.loc[idx], self._report(error)
        entry = self._label(row) | dict(
            index=int(idx),
            refined=str(row["refined"]),
            added=row.get("added") is True,
            reason=report["error"],
            message=report["message"],
            uniforms=self.uniforms,
            total_rate_ps_inv=float(active.table.k.sum()),
        )
        frames = self._frames(report)
        self.rejected.append(entry)
        self._rejected_frames.append(frames)
        step = self.data["steps"] + 1
        self._keep_failure(entry | dict(outcome="drawn", step=step), frames, before)

    def keep_held(self, active: ActiveEventTable, before: np.ndarray) -> None:
        """Save the list, the minimum and the failed paths of a held step.

        A drawn placement that failed has left the list. It is under ``rejected``.
        """
        rows = active.table
        if self.rejected:
            self.review["flagged"] = True
        self.data["held_step"] = dict(
            step=self.data["steps"] + 1,
            candidates=self._candidates(rows),
            audit=self.review,
            rejected=self.rejected,
            placements=self.placements,
            **self.geometry,
        )
        frames = {}
        for idx, failed in rows.get("failed", pd.Series(dtype=object)).items():
            if isinstance(failed, dict):
                for name, frame in self._frames(failed).items():
                    frames[f"row{idx}_{name}_A"] = frame
        for n, failed in enumerate(self._rejected_frames):
            for name, frame in failed.items():
                frames[f"rejected{n}_{name}_A"] = frame
        np.savez_compressed(
            self.held, minimum_A=before, cell_A=np.eye(3) * self.fcc.length, **frames
        )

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
