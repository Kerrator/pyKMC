"""Record a run of one Frenkel pair in cubic periodic fcc Cu, and audit its lists.

With `cu_check_paths`, a list is checked before the first draw of its step. `remove_repeats`
can drop verified copies and settle failed placements. `cu_hold` then ends a run in doubt.
See docs/cu_frenkel_pairs.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterator, NamedTuple

import numpy as np
import pandas as pd
import scipy.spatial

from .constants import KB
from .result import Err, ErrorInfo, ErrorType, Ok, ReconstructionOutput, Result
from .symmetries import native_copies
from .utils.native import agreed, ira_library

if TYPE_CHECKING:
    from .config import Config, PartnConfig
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
    0.4  # nearer saddles to one product can need a further refinement to count apart
)
MERGE_EV = 0.005  # largest barrier difference of two close saddles of one rotation
ROTATION_BARRIER_EV = 0.23  # of the on-site rotation, to weigh one that is missing
MOVED_A = (
    0.1  # farthest a saddle may move when it is refined further, except a rotation
)
# Largest atom distance between a hop and its way back. A path that ends no farther from
# its start returns there, and is no exit
RETURN_A = 0.05
LAMMPS_SKIN_A = 2.0  # neighbour skin of LAMMPS in metal units, if none is set
RETURN_EV = 0.05  # and largest difference of the way back from its expected barrier
# Limits of the second try of a rotation whose refinement gave no saddle, made only
# for a list that would be held. Over the flat ridge of a strained pair, one needed 429
# force calls and a norm of 0.59 A, while no atom moved more than 0.19 A. The input can
# widen the first two and tighten the last, see `retry_limits`
RETRY_LIMITS = dict(
    r_nevalf_max=600, r_delr_sad_thr=0.8, r_delr_sad_max_thr=CLOSE_A
)  # force calls per attempt, norm over all atoms and farthest atom in A
MOST_CHOICES = 64  # sets of rows that may return, before a list is flagged
MOST_ORDERS = 1024  # and orders of the rows tried to find them
MOST_PLACES = 4096  # ways tried to place close rotations on the rows that stay


def retry_limits(partn: PartnConfig) -> dict[str, Any]:
    """Return the limits of a second try: `RETRY_LIMITS`, or the input's own.

    A second try gets no fewer force calls and no smaller norm than the first one had,
    and a limit for one atom that the input sets is never widened.
    """
    evaluations, norm, atom = RETRY_LIMITS.values()
    own = partn.r_delr_sad_max_thr
    return dict(
        r_nevalf_max=max(partn.r_nevalf_max, evaluations),
        r_delr_sad_thr=max(partn.r_delr_sad_thr, norm),
        r_delr_sad_max_thr=atom if own is None else min(own, atom),
    )


def is_barrier(value: float) -> bool:
    """Whether this can be the barrier of an exit: finite, and not negative."""
    return bool(np.isfinite(value)) and value >= 0


def missing_saddle(found: tuple[np.ndarray, float] | None) -> str | None:
    """Say what a further refinement gave if it is no saddle to use, None if it is one.

    An engine can report success with a number that is not finite. That may reach
    neither the rows nor the record, which holds finite numbers only.
    """
    if found is None:
        return "no saddle"
    finite = np.isfinite(found[0]).all() and np.isfinite(found[1])
    return None if finite else "no finite saddle"


class Draw(NamedTuple):
    """The accepted draw in native pyKMC units."""

    step: int
    selected: int
    dt_ps: float
    total_rate: float
    time_s: float


class Tight(NamedTuple):
    """A row whose saddle was refined further, and its path through that saddle."""

    barrier: float
    moved: float
    path: ReconstructionOutput


class Group(NamedTuple):
    """Rows that comparisons link, with the answer and the evidence of every pair.

    ``further`` says that a pair, and in a whole group every pair, was refined further.
    """

    rows: list[int]
    pairs: dict[tuple[int, int], tuple[bool | None, dict[str, Any]]]
    further: bool

    @property
    def whole(self) -> bool:
        """Whether every pair of the group is a copy."""
        return all(same is True for same, _ in self.pairs.values())


class Plan(NamedTuple):
    """What the comparisons say of the list, before any row leaves it.

    Each dict gives the kept row of a copy: one the engine dropped, a failed one,
    one of an overfull far list, or any other. ``own`` are failed rows that are exits
    of their own. ``elsewhere`` are failed rows whose saddle belongs to another
    minimum, with the row that is this minimum's exit there, the row that leads to
    that minimum and the evidence.
    ``refused`` says why groups were left, by filter.
    """

    twins: dict[int, int]
    copies: dict[int, int]
    own: set[int]
    far: dict[int, int]
    others: dict[int, int]
    elsewhere: dict[int, tuple[int, int, dict[str, Any]]]
    refused: dict[str, list[str]]

    @property
    def kept(self) -> dict[int, int]:
        """Return the kept row of every copy."""
        return self.twins | self.copies | self.far | self.others


class Choice(NamedTuple):
    """Dropped rows that no row of the list supports, and those that returned.

    ``links`` gives, for each such row, the others that could stand for it.
    """

    links: dict[int, set[int]]
    back: frozenset[int]


class Sides(NamedTuple):
    """Where the relaxations from a failed row's saddle end, if never at the start.

    ``source`` is the minimum on the side of the start, and ``ends`` those on the
    other side of the installed saddle. The distances are over that saddle and the one
    of its further refinement, if there is one: the least of these from the current
    minimum, and between the two sides. The shorter push is in neither. ``turns`` are the
    on-site rotations that the far sides stand for, with None for one not told.
    """

    saddle: np.ndarray
    source: np.ndarray
    ends: list[np.ndarray]
    clear: float
    parted: float
    turns: set[str | None]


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

    def _split(self, pair: dict, positions: np.ndarray) -> np.ndarray:
        """Return the axis from the higher to the lower split atom, as a signed unit."""
        i, j = pair["sia_atoms"]
        k = "xyz".index(pair["sia_orientation"])
        axis = np.zeros(3, dtype=int)
        axis[k] = np.sign(self.wrap(positions[i] - positions[j])[k])
        return axis

    def ridge_turn(
        self, before: np.ndarray, near: np.ndarray, product: np.ndarray
    ) -> str | None:
        """Name the on-site rotation of ``before`` over whose ridge a product lies.

        That is the rotation the product makes, if it is still on the site. Else it
        has to be a rotation of the pair ``near``, one hop away. At the top of a
        rotation the split axis lies half way between the old and the new one, and
        the ridge follows it to the next site. So the hop, the half-way axis there and
        the one of the rotation here have to be parallel, which leaves one signed
        rotation. Return None if that does not hold.
        """
        start, beside = self.assign(before)[2], self.assign(near)[2]
        turn = self.rotation(start, product)
        if turn is not None or self.direction(start, beside) is None:
            return turn
        if self.rotation(beside, product) is None:
            return None
        end = self.assign(product)[2]
        ridge = self._split(beside, near) + self._split(end, product)
        hop = self.sites[beside["sia_site"]] - self.sites[start["sia_site"]]
        axis = self._split(start, before)
        along = int(ridge @ axis)
        if np.abs(np.cross(ridge, self.wrap(hop))).max() > 1e-6 or not along:
            return None
        new = along * ridge - axis
        k = int(np.argmax(np.abs(new)))
        return ("+" if new[k] > 0 else "-") + "xyz"[k]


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
        self.matching_thr = config.psr.matching_score_thr
        self.saddle_disp_thr = config.reconstruction.saddle_disp_thr
        self.push_fraction = config.reconstruction.push_fraction
        self._refine: Callable | None = None
        self._reconstruct: Callable | None = None
        self._relax: Callable | None = None
        # The second failure of a row that was refined again, empty without a saddle
        self._again: dict[int, dict[str, Any]] = {}
        self._stepped: set[int] = set()  # failed rows already tried for a step back
        self._sides: dict[int, Sides | None] = {}
        self._before = np.asarray(system.positions)
        # A row refined further, or why that says nothing of it
        self._tight: dict[int, Tight | str] = {}
        self._pairs: dict[tuple[int, int, bool], tuple[bool | None, dict]] = {}
        self._listed: dict[int, float] = {}  # barriers before a rate was resolved
        self._rerated: list[dict[str, Any]] = []
        # Drawn placements that failed, and the frames of each
        self.rejected: list[dict] = []
        self._rejected_frames: list[dict[str, np.ndarray]] = []
        # The two numbers of the last draw, for the choice and for the wait
        self.uniforms: list[float] = []
        self.filters: list[dict[str, Any]] = []
        # The failed placements of the step, and what became of each
        self.settled: list[dict[str, Any]] = []
        # Rows that stay out for another one, and those the engine dropped that return
        self.merged: list[dict[str, Any]] = []
        self.restored: list[dict[str, Any]] = []
        # While a list is settled, a row's label is its rank: its place by its content, and
        # by the table's order if that ties. This is the place that the engine gave it
        self._places: list[int] = []
        self._first = 0  # and those from this one on are rows that the engine dropped
        # The pairs of rows of which the engine can drop one for the other
        self._close: set[tuple[int, int]] = set()
        # The rows it would have dropped, had the table come by rank
        self._later: set[int] = set()
        # The added copies that come back here, with the evidence, and the others that fail
        self._astray: dict[int, dict[str, Any]] = {}
        self._missed: set[int] = set()
        # The rank among the rows with the same label before any is settled
        self._tied: dict[int, int] = {}
        self._returned: frozenset[int] = frozenset()
        # Why the rows that stay do not settle how many there are
        self._unsure: list[str] = []
        self._rounds: list[Choice] = []
        self._turns: dict[bytes, str | None] = {}  # by product, for this minimum
        self.choices: list[dict[str, Any]] = []
        # The last hop: its start, its saddle and the barrier of its way back
        self.last_hop: tuple[np.ndarray, np.ndarray, float] | None = None
        self.last_event: tuple[int, int] | None = None  # its event and atom
        # What was tried again because the list would have been held
        self.rescued: list[dict[str, Any]] = []
        # The content of each row before any was settled, and that of the rows whose path
        # failed while it had to be verified: in the lists of this step before the present
        # one, and in this one
        self._contents: list[tuple] = []
        self._origin: dict[int, tuple] = {}
        self._known: frozenset[tuple] = frozenset()
        self._failing: set[tuple] = set()
        # Whether a slow row was first seen to fail when it was tried as the way back
        self.failed_late = False
        self._undoing: set[int] = set()  # rows that undo the last hop
        self.placements: dict[str, Any] = {}
        self.review: dict[str, Any] = {}
        self.state, _, self.geometry = self.fcc.assign(np.asarray(system.positions))
        retry = retry_limits(partn)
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
            refine_evaluations=partn.r_nevalf_max,
            refine_norm_A=partn.r_delr_sad_thr,
            refine_atom_A=partn.r_delr_sad_max_thr,
            retry_evaluations=retry["r_nevalf_max"],
            retry_norm_A=retry["r_delr_sad_thr"],
            retry_atom_A=retry["r_delr_sad_max_thr"],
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
        """Record which placements gave no candidate, and the rates under the cut.

        This is before the first draw of a step. A failure is an event that does not
        apply at the site, or a lost exit. The record cannot tell them apart.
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

    def note_failures_again(
        self, refinement: Refinement, subset: pd.DataFrame, active: ActiveEventTable
    ) -> None:
        """Record how the placements failed last, after a second try gave no candidate.

        The list is the same, so nothing is reconstructed or refined for this.
        """
        self.note_placements(refinement, subset, active)
        self.review["warnings"] = [
            w for w in self.review["warnings"] if w["kind"] != "slow_exit_not_placed"
        ]
        if self.check_rotations and not self.review["distant"]:
            self._note_missing_slow_exits()

    @staticmethod
    def _not_refined(
        refinement: Refinement, subset: pd.DataFrame, active: ActiveEventTable
    ) -> tuple[float, float]:
        """Return the rate under the cut that the draw misses, and that it holds.

        The first is the stored rate of the added copies that were not placed. The
        second is summed over the rows marked ``F``, at the rates they have now.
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
        """Return a row's path if it is an exit of the current minimum, and its state.

        A path that holds is kept in the ``checked`` cell for a draw, unless `_resolve`
        replaces it. `_no_exit` checks it first, as the engine accepts a start and an end
        within its tolerance. The audit reuses a failure in the ``failed`` cell until the
        list is rebuilt or the row gets a new path. If drawn, the row can be tried again.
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
            fault = self._no_exit(path, before)
            if fault is None:
                rows.at[idx, "checked"] = path
                return path, "measured"
            failed = fault | dict(landing=path)
        else:
            failed = dict(kind="unresolved") | self._describe(result.err_value())
        rows.at[idx, "checked"] = None
        rows.at[idx, "failed"] = failed
        return None, failed["kind"]

    def _no_exit(
        self, path: ReconstructionOutput, before: np.ndarray
    ) -> dict[str, Any] | None:
        """Say why a path that passed its reconstruction is no exit, None if it is one.

        Every path that is verified, adopted or drawn passes this: it starts at the
        current minimum and ends at another one.
        """
        start = self.fcc.gap(path.min1_positions, before)
        if not start <= SAME_A:
            message = f"the path starts {start:.4g} A from the minimum"
            return dict(kind="source_mismatch", error="SOURCE_GAP", message=message)
        if not self.fcc.gap(path.min2_positions, before) > RETURN_A:
            message = "the path returns to the current minimum"
            return dict(kind="returns", error="NO_MOVE", message=message)
        return None

    @staticmethod
    def _describe(error: ErrorInfo) -> dict[str, Any]:
        """Return what a failed reconstruction says of its path."""
        details = error.variables or {}
        return dict(
            {key: details.get(key) for key in ("landing", "start", "saddle")},
            error=error.type.name,
            message=str(error.message),
        )

    def _material(
        self,
        active: ActiveEventTable,
        out: Collection[int] = (),
        rates: pd.Series | None = None,
    ) -> list[int]:
        """Return the refined rows whose path has to be verified before the draw.

        This skips rows marked ``F`` and, apart from that, the slowest rows of any kind,
        up to a cumulative share of ``1 - refine_thr``. Only these have that limit.
        Of rows at one rate, those of the higher rank are skipped first. A row that failed
        in this step while it had to be verified is never skipped as slow, whatever its
        rate is now. The rows in ``out`` take no part. The rates are the list's, or
        ``rates``.
        """
        rates = active.table.k if rates is None else rates
        order = sorted(rates.index.difference(list(out)), key=lambda i: self._origin.get(i, ()), reverse=True)  # fmt: skip
        rate = rates[order].astype(float).sort_values(kind="stable")
        heavy = rate.index[rate.cumsum() > (1 - self.data["refine_thr"]) * rate.sum()]
        needed = {*heavy, *(self._failed_before(active) - set(out))}
        return sorted(int(i) for i in needed if active.table.at[i, "refined"] == "T")

    def _failed_before(self, active: ActiveEventTable) -> set[int]:
        """Return the rows whose path failed in this step while it had to be verified."""
        known = self._known | self._failing
        return {i for i in active.table.index if self._origin.get(i) in known}

    def carry_failures(self, first: bool = False) -> None:
        """Remember the failed rows for the next list of this step, or none for its first.

        The next list is built from the same refinements and one that a second try added.
        Its larger total could put a failed row among the slowest, whose paths nobody
        looks at. The row would keep its rate and no longer hold the list.
        """
        self._known = frozenset() if first else self._known | self._failing

    def confirm(
        self, result: Result[ReconstructionOutput, ErrorInfo], before: np.ndarray
    ) -> Result[ReconstructionOutput, ErrorInfo]:
        """With path checks, refuse a drawn path that is no exit of the minimum."""
        if not self.check_paths or not result.is_ok():
            return result
        path = result.ok_value()
        fault = self._no_exit(path, before)
        if fault is None:
            return result
        kind = ErrorType.RECONSTRUCTION_INVALID_PLACEMENT
        return Err(ErrorInfo(kind, fault["message"], variables={"landing": path}))

    def remove_repeats(
        self,
        active: ActiveEventTable,
        before: np.ndarray,
        environments: int,
        reconstruct: Callable,
        refine: Callable | None = None,
        relax: Callable | None = None,
    ) -> None:
        """Drop verified copies of one path, and settle failed placements.

        Two rows are copies if their barriers agree within 1 meV and every atom of
        the cell agrees within 0.01 A at the start, the saddle and the product. All
        paths selected for comparison are compared before any row is removed, also those
        of dropped rows and of failed ones that link this minimum to another. A group of
        linked rows loses its copies only if every pair of it agrees. Any other group
        stays whole and is flagged. ``refine(active, rows)`` refines rows again from their
        own saddles to a tenth of the force limit, and gives the saddle of the whole
        cell and the barrier of each, or None. ``relax(positions)`` gives the
        minimum that a frame relaxes to.

        Several sets of dropped rows can be valid to return, because a row may stand
        for two others that do not stand for each other. The first set with a flagged
        list is left, else the one found first, with the rows by rank. Past
        ``MOST_CHOICES`` or ``MOST_ORDERS`` that one is left and flagged. The list is
        flagged too if sets that leave different numbers of rows change the rate (`_spread`).

        What the engine dropped depends on the order of the table. All of this starts from
        what it would have dropped with the rows by rank, so the same rows give the same
        list in every order.
        """
        self.filters, self.settled, self.merged, self.restored = [], [], [], []
        self.choices, self._listed, self._before = [], {}, before
        self._turns, self._failing = {}, set()
        if not self.check_paths:
            return
        self._remember(active, reconstruct, refine, relax)
        assert self._reconstruct is not None
        self._take_back(active)
        listed = active.table
        distant = self.unique_fast and self._is_distant(environments)
        orders, sets, flagged, many = [], set(), False, ""
        # The least and the largest, by the number of rows that a set leaves
        totals: dict[int, tuple[float, float]] = {}
        todo: list[Iterator[tuple[Choice, ...]]] = [iter([()])]
        ways = chain.from_iterable(todo)  # reads what is added to it below as well
        fixed = next(ways, None)
        while fixed is not None and not flagged:
            order = self._order(fixed)
            assert order is not None
            active.table = listed.copy()
            failures = self._settle(active, distant, order)
            sets.add(self._returned)
            if len(sets) > MOST_CHOICES:
                many = f"more than {MOST_CHOICES} ways to choose the rows that return"
            elif len(orders) == MOST_ORDERS:
                many = f"more than {MOST_ORDERS} orders of the rows to try"
            if many:
                break
            orders.append(order)
            todo += [self._others(self._rounds[:n], self._rounds[n]) for n in range(len(fixed), len(self._rounds))]  # fmt: skip
            fixed = next(ways, None)
            if fixed is not None or len(orders) > 1:
                rate, restored = float(active.table.k.sum()), self.restored
                least, largest = totals.get(len(active.table), (rate, rate))
                totals[len(active.table)] = min(least, rate), max(largest, rate)
                self.inspect(active, before, environments, self._reconstruct)
                flagged = self.review["flagged"]
                choice = dict(restored=restored, total_rate_ps_inv=rate, flagged=flagged)  # fmt: skip
                if choice not in self.choices:
                    self.choices.append(choice)
        if not flagged and (many or len(orders) > 1):
            active.table = listed.copy()
            failures = self._settle(active, distant, orders[0])
        if len(self.choices) < 2:
            self.choices = []
        unsure = [why for why in (many, self._spread(totals)) if why]
        self._report(active, set(), "choices", {}, unsure)
        for entry, frames in failures:
            self._keep_failure(entry, frames, before)

    def _spread(self, totals: dict[int, tuple[float, float]]) -> str:
        """Say that the choices of the rows leave the rate open, or return nothing.

        ``totals`` has the least and the largest rate of the choices that leave each number
        of rows. Two choices with different numbers may differ by ``1 - refine_thr`` of
        the larger rate. With one number they differ only in which row stands for others.
        """
        pairs = [
            (1 - low / high, (n, high), (m, low))
            for n, (_, high) in totals.items()
            for m, (low, _) in totals.items()
            if n != m and high > low
        ]
        limit = 1 - self.data["refine_thr"]
        if not pairs or max(pairs)[0] <= limit:
            return ""
        share, *ends = max(pairs)
        stay = " or ".join(f"{n} rows with {k:.8g} ps^-1" for n, k in ends)
        return (
            f"the rows that return can be chosen so that {stay} stay, "
            f"{share:.4g} of the larger rate apart (limit {limit:.4g})"
        )

    def _remember(
        self,
        active: ActiveEventTable,
        reconstruct: Callable,
        refine: Callable | None,
        relax: Callable | None,
    ) -> None:
        """Reuse the results of these three for equal input, until the list is rebuilt.

        Equal rows new in one batch are each refined, and the last result is reused.
        """
        paths: dict[tuple, Any] = {}
        saddles: dict[tuple, Any] = {}
        minima: dict[bytes, np.ndarray] = {}

        def once(idx: int, table: Any) -> Any:
            key = (table is active, *self._content(table.table.loc[idx]))
            if key not in paths:
                paths[key] = reconstruct(idx, table)
            return paths[key]

        def refined(table: ActiveEventTable, labels: list[int]) -> list:
            assert refine is not None
            keys = {i: self._content(table.table.loc[i]) for i in labels}
            new = [i for i in labels if keys[i] not in saddles]
            if new:
                found = zip(new, refine(table, new), strict=True)
                saddles.update({keys[i]: saddle for i, saddle in found})
            return [saddles[keys[i]] for i in labels]

        def relaxed(positions: np.ndarray) -> np.ndarray:
            assert relax is not None
            key = positions.tobytes()
            if key not in minima:
                minima[key] = relax(positions)
            return minima[key]

        self._reconstruct = once
        self._refine = None if refine is None else refined
        self._relax = None if relax is None else relaxed

    def _order(self, fixed: Collection[Choice]) -> list[int] | None:
        """Return the first order of the rows that makes all these choices, or None.

        A row that did not return comes after one that stands for it.
        """
        order: list[int] = []
        left = list(range(len(self._contents)))
        while left:
            ready = (
                i
                for i in left
                if all(
                    i not in links or i in back or links[i] & back & set(order)
                    for links, back in fixed
                )
            )
            i = next(ready, None)
            if i is None:
                return None
            order.append(i)
            left.remove(i)
        return order

    def _others(
        self, fixed: list[Choice], last: Choice
    ) -> Iterator[tuple[Choice, ...]]:
        """Yield the ``fixed`` choices with each other choice that could follow them."""
        for back in self._ways(fixed, last.links):
            if back != last.back:
                yield (*fixed, Choice(last.links, back))

    def _ways(
        self, fixed: Collection[Choice], links: dict[int, set[int]]
    ) -> Iterator[frozenset[int]]:
        """Yield each set of these rows that some order returns after ``fixed``, once.

        Rows that no chain of links joins are chosen one group after the other, so a
        choice that no order gives is not combined with those of the other groups.
        """
        if not links:
            yield frozenset()
            return
        linked = [min(links)]
        for i in linked:  # grows while linked rows are found
            linked += sorted(links[i] - set(linked))
        group = {i: links[i] for i in linked}
        rest = {i: near for i, near in links.items() if i not in group}
        for back in self._covers(group, set(group), set()):
            chosen = (*fixed, Choice(group, back))
            if self._order(chosen) is not None:
                for others in self._ways(chosen, rest):
                    yield back | others

    def _covers(
        self, links: dict[int, set[int]], left: set[int], tried: set[int]
    ) -> Iterator[frozenset[int]]:
        """Yield each set that stands for all of ``left`` and holds no linked two, once.

        The first takes the rows by their rank. The sets with a row of ``tried`` came
        before, so a set that could still take one of them is left out.
        """
        if not left:
            if not tried:
                yield frozenset()
            return
        lowest = min(left)
        for i in (lowest, *sorted(links[lowest] & left)):
            left = left - {i}
            for others in self._covers(links, left - links[i], tried - links[i]):
                yield others | {i}
            tried = tried | {i}

    def _settle(
        self, active: ActiveEventTable, distant: bool, order: list[int]
    ) -> list[tuple[dict[str, Any], dict[str, np.ndarray]]]:
        """Do what `remove_repeats` describes for one order of the rows.

        What this order leaves open is reported here, so `inspect` flags its list. Return
        the entry and the known frames of each failed placement that was judged.
        """
        self.filters, self.settled, self.merged, self.restored = [], [], [], []
        self._again, self._sides, self._stepped = {}, {}, set()
        self._tight, self._pairs, self._listed, self._rerated = {}, {}, {}, []
        self._rounds, self._unsure = [], []
        self._origin = dict(enumerate(self._contents))
        before, reconstruct = self._before, self._reconstruct
        assert reconstruct is not None
        rows = active.table
        dropped = set(self._later)
        # The rates and names before any row is refined again, the rows that have to be
        # verified at these rates or at later ones, and those whose path failed. An added
        # copy that fails has to be verified at any rate, as the engine takes none of these
        listed = rows.k.astype(float).copy()
        names = {i: self._label(rows.loc[i]) for i in self._engine_dropped()}
        needed, failing = {*self._material(active), *self._missed}, set()
        paths: dict[int, ReconstructionOutput] = {}
        judged: dict[int, tuple[dict, dict]] = {}  # failed rows: entry and report
        merged: dict[int, dict[str, Any]] = {}
        returns = self._astray  # these stay out, and nothing is compared with them
        yielded: set[int] = set()  # rows that gave their place to a dropped one
        seen = set(returns)
        wanted = {*needed, *self._partners(active), *dropped}
        if distant:
            wanted |= {int(i) for i in rows.index[rows.energy_barrier < FAST_EV]}
        while True:
            for idx in sorted(wanted - seen):
                path, _ = self._path(active, idx, before, reconstruct)
                failed = path is None
                if path is None:
                    failing.add(idx)
                    path = self._landing(rows.at[idx, "failed"], before)
                if path is not None:
                    paths[idx] = path
                if failed and self.unique_fast and (path is None or idx not in self._later):  # fmt: skip
                    judged[idx] = self._judge(active, idx, paths)
            seen |= wanted
            dropped -= judged.keys()
            groups = self._groups(active, paths, judged, dropped)
            self._undoing = self._find_undoing(active, paths, groups)
            apart = self._apart(active, groups, judged, dropped)
            if apart:
                dropped -= apart
                wanted = set()
                continue
            pair = self._exchange(active, paths, groups, judged, dropped, yielded)
            if pair:
                i, out_for = pair
                dropped = dropped - {i} | out_for
                yielded |= out_for
                for j in out_for & judged.keys():
                    del judged[j]
                if self.unique_fast and isinstance(rows.at[i, "failed"], dict):
                    judged[i] = self._judge(active, i, paths)
                wanted = set()
                continue
            merged = self._stay_out(active, paths, groups, judged, dropped, order)
            out = {*returns, *merged}
            back = dropped - out
            late = [i for i in sorted(back) if isinstance(rows.at[i, "failed"], dict)]
            if late:
                # A failed row that returns is judged like any other one
                dropped -= set(late)
                if self.unique_fast:
                    judged |= {i: self._judge(active, i, paths) for i in late}
                wanted = set()
                continue
            # The rate that has to be verified depends on what stays, and at which
            # rate. Nothing has left yet, so a row that counts now is compared with
            # every member of its group.
            twins = {i for i in merged if merged[i]["kind"] == "copy"}
            plan = self._plan(active, paths, groups, judged, out, twins, distant)
            rates = self._planned_rates(active, groups, plan)
            gone = out | plan.kept.keys() | plan.elsewhere.keys()
            final, turns = self._recheck_turns(active, paths, groups, judged, merged, plan, gone)  # fmt: skip
            lost = [i for i, entry in turns.items() if entry is None]
            if lost:
                # What they were merged into is not what the draw would hold. They
                # are listed rows from here on, and everything is judged again
                dropped -= set(lost)
                late = [i for i in lost if isinstance(rows.at[i, "failed"], dict)]
                if self.unique_fast:
                    judged |= {i: self._judge(active, i, paths) for i in late}
                wanted = set()
                continue
            merged |= {i: entry for i, entry in turns.items() if entry is not None}
            # A failed row counts at the rate that it was listed with as well
            first = rates.where(~rates.index.isin(judged), listed)
            wanted = set()
            for some in (rates, first):
                needed |= {*self._material(active, gone - judged.keys(), some)}
                wanted |= {*self._material(active, gone, some)} - seen
            if wanted:
                continue
            back = [i for i in judged if i not in paths and i not in plan.elsewhere]
            if not self._step_back(active, paths, judged, back):
                break
        kept = plan.kept
        # If the row that a failed one leaves for has no path either, that one takes over
        turns = {i: e["kept"] for i, e in merged.items() if e["kind"] == "rotation"}
        left_for = kept | turns
        for i in needed & failing & left_for.keys():
            while i in left_for:
                i = left_for[i]
            needed.add(i)
        self._failing |= {self._origin[i] for i in needed & failing}
        self._returned = frozenset(self._later - out)
        self.restored = [names[i] | self._tie(i) for i in sorted(names.keys() - out)]
        for i in plan.own:
            self._adopt(active, i, paths[i])
            judged[i][0]["outcome"] = "own_exit"
        for i in plan.copies:
            judged[i][0]["outcome"] = "copy"
        for i in plan.elsewhere:
            judged[i][0]["outcome"] = "elsewhere"
        proof = {i: self._proof(active, paths, groups[i], i, j) for i, j in kept.items()}  # fmt: skip
        resolved = sorted({j for i, j in kept.items() if groups[i].further and self._draws_further(j)})  # fmt: skip
        for j in resolved:
            self._resolve(active, j)
        for i, entry in merged.items():
            j = plan.twins[i] if i in twins else entry.pop("kept")
            entry |= self._label(rows.loc[i]) | self._kept_label(rows, j)
            entry |= proof.get(i, {})
        merged |= returns
        self.merged = [merged[i] | self._tie(i) for i in sorted(merged)]
        unsettled = {g.rows[0]: g for g in groups.values() if not g.whole}
        doubts = [self._doubt(active, g) for g in unsettled.values()]
        doubts += self._new_overlaps(active, final, resolved)
        if doubts:
            self._report(active, out, "groups", {}, [], doubts)
        for kind, found in (
            ("failed", plan.copies),
            ("distant", plan.far),
            ("all", plan.others),
        ):
            self._report(active, out, kind, {i: (j, proof[i]) for i, j in found.items()}, plan.refused.get(kind, []))  # fmt: skip
        gone_by = {i: (j, self._label(rows.loc[near], "near_") | shown) for i, (j, near, shown) in plan.elsewhere.items()}  # fmt: skip
        self._report(active, out, "elsewhere", gone_by, [])
        settled = plan.copies | {i: j for i, (j, _) in gone_by.items()}
        failures = []
        for i, (entry, report) in judged.items():
            if i in settled:
                entry |= self._label(rows.loc[settled[i]], "kept_")
            self._note_settled(entry)
            failures.append((entry, self._frames(report, paths.get(i))))
        self._remove(active, sorted(out))
        self._report(active, set(), "choices", {}, self._unsure)
        return failures

    def _plan(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        judged: Collection[int],
        out: Collection[int],
        twins: Collection[int],
        distant: bool,
    ) -> Plan:
        """Decide what every group loses, without a change to the list.

        ``out`` are the rows that the engine dropped and that stay out. Those in
        ``twins`` are copies.
        """
        first = {i: self._kept(active, groups[i], out, judged) for i in twins}
        copies, own = self._settle_failed(active, paths, groups, judged, out)
        gone = {*out, *copies}
        refused: dict[str, list[str]] = {}
        far: dict[int, int] = {}
        if distant:
            far, reason = self._filter_distant(active, paths, groups, judged, gone, own)  # fmt: skip
            refused["distant"] = [reason] if reason else []
        gone |= far.keys()
        others, refused["all"] = self._filter_all(active, groups, judged, gone, own)
        gone |= others.keys()
        plan = Plan(first, copies, own, far, others, {}, refused)
        final, barriers = self._planned_paths(active, paths, groups, plan)
        verified = {i: p for i, p in final.items() if i not in gone and i not in judged}
        for idx in judged:
            if idx not in paths:
                found = self._find_elsewhere(active, verified, barriers, idx)
                if found is not None:
                    plan.elsewhere[idx] = found
        return plan

    def _find_elsewhere(
        self,
        active: ActiveEventTable,
        verified: dict[int, ReconstructionOutput],
        barriers: pd.Series,
        idx: int,
    ) -> tuple[int, int, dict[str, Any]] | None:
        """Show that a failed row crosses a rotation's ridge from another minimum.

        The energy is nearly flat along the ridge of an on-site rotation, and the
        ridge goes on to the next site. A refinement can stop there, where the two
        sides are the neighbouring minimum and its rotation. That is no exit of the
        current minimum. ``verified`` are the rows that stay, each with the path that
        the draw would execute, and ``barriers`` are those they would have. The row
        leaves the list only if all of this holds:

        - One relaxation toward the start, by the push of a reconstruction, and two to the
          other side end in pairs over 0.4 A from the current minimum, the two sides over
          0.4 A apart. A third of that push ends within 0.01 A of the first. If its further
          refinement found a saddle, the same holds there and the barriers agree within 5 meV.
        - The near side of the installed saddle is the end of a verified row.
        - The far sides and the predicted product stand for one signed on-site rotation, told
          by `FCC.ridge_turn`. For the event's neighbours, that product is within 0.4 A of
          the installed saddle's far side, or of the kept product if it is on this site.
        - A verified row makes this rotation over the same ridge: within 0.4 A of the
          installed saddle and 5 meV of its barrier.

        Return the row of that rotation, the one that ends on the near side and the
        evidence.
        """
        sides = self._look_around(active, idx)
        if sides is None or not verified:
            return None
        source, near = min((self.fcc.gap(p.min2_positions, sides.source), i) for i, p in verified.items())  # fmt: skip
        atoms = np.asarray(active.table.at[idx, "neighbors"], dtype=int)
        predicted = self._before.copy()
        predicted[atoms] = active.table.at[idx, "final_positions"]
        turn = self.fcc.ridge_turn(self._before, sides.source, predicted)
        if turn is None or sides.turns != {turn} or source > SAME_A:
            return None
        on_site = self.fcc.rotation(self.geometry, predicted) is not None
        far = min(self.fcc.gap(end[atoms], predicted[atoms]) for end in sides.ends)
        for i in sorted(verified, key=lambda i: self.fcc.gap(verified[i].saddle_positions, sides.saddle)):  # fmt: skip
            path = verified[i]
            own = self.fcc.gap(path.min2_positions[atoms], predicted[atoms])
            proof = dict(
                clear_A=sides.clear,
                parted_A=sides.parted,
                near_side_max_A=source,
                saddle_max_A=self.fcc.gap(path.saddle_positions, sides.saddle),
                far_product_max_A=far,
                kept_product_max_A=own,
                predicted_on_site=on_site,
                predicted_rotation=turn,
                far_rotation=turn,
                kept_rotation=self._turn(path),
            )
            if (
                proof["kept_rotation"] == turn
                and FAST_EV <= barriers.at[i] < ROTATION_EV
                and abs(barriers.at[i] - barriers.at[idx]) <= MERGE_EV
                and max(proof["saddle_max_A"], own if on_site else far) <= CLOSE_A
            ):
                return i, near, proof
        return None

    def _step_back(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        judged: dict[int, tuple[dict, dict]],
        rows: list[int],
    ) -> bool:
        """Try failed rotations 0.01 A back along their ridge, each once per `_settle`.

        A refinement can slide along a rotation's flat ridge toward the next site, and
        stop just past the part leading to the current minimum. The step is 0.01 A, the
        saddle-distance tolerance for copies, straight away from the further refinement.
        The row takes it only if the path starts at this minimum and makes the signed
        turn its event predicts. Its barrier stays. Return whether a row did.
        """
        assert self._reconstruct is not None
        moved = False
        for idx in rows:
            again = self._again.get(idx)
            if idx in self._stepped or not again or again.get("saddle") is None:
                continue
            self._stepped.add(idx)
            row = active.table.loc[idx]
            first, turn = self._installed(row)
            line = self.fcc.wrap(first - again["saddle"])
            length = float(np.linalg.norm(line, axis=1).max())
            if turn is None or length <= SAME_A:
                continue
            saddle, barrier = first + SAME_A / length * line, float(row["energy_barrier"])  # fmt: skip
            trial = self._trial(active, idx, saddle, barrier)
            path, _ = self._path(trial, idx, self._before, self._reconstruct)
            if path is None or self._turn(path) != turn:
                continue
            self._place(active.table, idx, saddle, None)
            active.table.at[idx, "checked"] = path
            paths[idx] = path
            entry = judged[idx][0]
            entry |= dict(further_moved_A=entry["moved_A"], further_barrier_eV=entry["refined_barrier_eV"])  # fmt: skip
            entry |= dict(retry="one step back", rotation=turn, moved_A=SAME_A, moved_limit_A=SAME_A, refined_barrier_eV=barrier)  # fmt: skip
            moved = True
        return moved

    def _look_around(self, active: ActiveEventTable, idx: int) -> Sides | None:
        """Relax from both saddles of a failed row to all sides, once per `_settle`.

        Return None if a full push ends at the current minimum or in no pair, if a third
        of it ends elsewhere than the full one, or if the two sides are not told apart.
        """
        if idx not in self._sides:
            self._sides[idx] = self._relax_sides(active, idx)
        return self._sides[idx]

    def _relax_sides(self, active: ActiveEventTable, idx: int) -> Sides | None:
        """Do what `_look_around` describes."""
        reports = [active.table.at[idx, "failed"]]
        if idx not in self._again:
            return None
        if self._again[idx]:  # else the further refinement found no saddle
            reports.append(self._again[idx])
        if self._relax is None or any(r.get("start") is None for r in reports):
            return None
        atoms = np.asarray(active.table.at[idx, "neighbors"], dtype=int)
        push = self.push_fraction
        found, clear, parted = [], np.inf, np.inf
        turns: set[str | None] = set()
        for report in reports:
            saddle, source = report["saddle"], report["start"]
            # The reconstruction went one push toward the start. A smaller one, which
            # stays closer to the saddle, has to end at the same place
            start = self.fcc.wrap(self._before - saddle)
            if self.fcc.gap(self._relax(saddle + push / 3 * start), source) > SAME_A:
                return None
            # Toward the predicted product, and straight away from the near side
            product = np.zeros_like(saddle)
            product[atoms] = active.table.at[idx, "final_positions"] - saddle[atoms]
            steps = (self.fcc.wrap(product), -self.fcc.wrap(source - saddle))
            ends = [self._relax(saddle + push * step) for step in steps]
            minima = [source, *ends]
            if any(self.fcc.assign(x)[0] != "pair" for x in minima):
                return None
            clear = min(clear, *(self.fcc.gap(x, self._before) for x in minima))
            ends = [x for x in ends if self.fcc.gap(x, source) > CLOSE_A]
            if clear <= CLOSE_A or not ends:
                return None
            parted = min(parted, *(self.fcc.gap(x, source) for x in ends))
            found.append((saddle, source, ends))
            turns |= {self.fcc.ridge_turn(self._before, source, x) for x in ends}
        return Sides(*found[0], clear, parted, turns)

    def _planned_paths(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        plan: Plan,
    ) -> tuple[dict[int, ReconstructionOutput], pd.Series]:
        """Return every path and barrier once `_resolve` has changed the kept rows."""
        final = dict(paths)
        barriers = active.table["energy_barrier"].astype(float).copy()
        for i, j in plan.kept.items():
            tight = self._tight.get(j)
            if groups[i].further and isinstance(tight, Tight) and self._draws_further(j):  # fmt: skip
                final[j] = tight.path
                if self._is_rerated(active, j, tight):
                    barriers.at[j] = tight.barrier
        return final, barriers

    def _planned_rates(
        self, active: ActiveEventTable, groups: dict[int, Group], plan: Plan
    ) -> pd.Series:
        """Return the rate of every row once `_resolve` has rated the kept ones."""
        rates = active.table.k.astype(float).copy()
        for i, j in plan.kept.items():
            tight = self._tight.get(j)
            if groups[i].further and isinstance(tight, Tight) and self._draws_further(j):  # fmt: skip
                if self._is_rerated(active, j, tight):
                    rates.at[j] = self._rate(tight.barrier)
        return rates

    def _draws_further(self, idx: int) -> bool:
        """Whether a kept row takes the path of its further refinement.

        It does not if that came back here. Then it only shows what the row is a copy of.
        """
        tight = self._tight.get(idx)
        return isinstance(tight, Tight) and not self._no_exit(tight.path, self._before)

    @staticmethod
    def _is_rerated(active: ActiveEventTable, idx: int, tight: Tight) -> bool:
        """Whether a further refinement gives a row another barrier."""
        listed = float(active.table.at[idx, "energy_barrier"])
        return abs(tight.barrier - listed) > SAME_EV

    def _rate(self, barrier: float) -> float:
        """Return the rate over a barrier, in inverse picoseconds."""
        kt = KB * self.data["temperature_K"]
        return self.data["k0_ps_inv"] * float(np.exp(-barrier / kt))

    def _remove(self, active: ActiveEventTable, gone: list[int]) -> None:
        """Remove rows, and put the others back in the places that the engine gave them.

        Their further refinements are kept by new label.
        """
        kept = sorted(set(active.table.index) - set(gone), key=self._places.__getitem__)
        self._tight = {
            n: self._tight[i] for n, i in enumerate(kept) if i in self._tight
        }
        self._origin = {n: self._origin[i] for n, i in enumerate(kept)}
        active.table = active.table.loc[kept].reset_index(drop=True)

    def _take_back(self, active: ActiveEventTable) -> None:
        """Bring back the rows that the engine's own duplicate checks dropped, all by rank.

        Those checks accept ``matching_score_thr`` (0.4 A in a prepared input). Ordinary
        rows at one atom also need barriers within 0.1 eV. The later check of added
        copies has no barrier cutoff. Each refined row they dropped is reconstructed at
        any rate, as the total is not final yet, and compared again if it leads to
        another minimum.

        They keep the rows that come first in the table. That is decided here once more
        with the rows by rank, the refined ones and those that are no added copy first. An
        unrefined row stays out, as it does there. Its path is not looked at.

        The engine drops an added copy that fails or comes back here whatever is near it.
        So these are found first, each by its own path, and keep no other row out.
        """
        dropped, active.dropped = active.dropped, None
        first = len(active.table)
        if dropped is not None and len(dropped):
            order = sorted(range(len(dropped)), key=lambda n: self._content(dropped.iloc[n]))  # fmt: skip
            active.table = pd.concat([active.table, dropped.iloc[order]], ignore_index=True)  # fmt: skip
        rows = active.table
        for column in ("checked", "failed"):
            if column not in rows:
                rows[column] = pd.Series([None] * len(rows), index=rows.index, dtype=object)  # fmt: skip
            # An absent cell is None, not NaN
            rows[column] = rows[column].astype(object).where(rows[column].notna(), None)
        contents = [self._content(rows.loc[i]) for i in range(len(rows))]
        rank = sorted(range(len(rows)), key=contents.__getitem__)
        close: set[tuple[int, int]] = set()
        places = ("saddle_positions", "final_positions", "neighbors")
        if first < len(rows) and all(
            x in rows and rows[x].notna().all() for x in places
        ):
            cell = np.eye(3) * self.fcc.length
            close = active.possible_repeats((self._before, cell, True))
        refined, added = rows.refined == "T", rows.get("added", pd.Series(index=rows.index)).eq(True)  # fmt: skip
        assert self._reconstruct is not None
        fails = {
            i
            for i in rows.index[refined & added]
            if self._path(active, i, self._before, self._reconstruct)[0] is None
        }
        near: dict[int, set[int]] = {i: set() for i in rank}
        for i, j in close:
            if not fails & {i, j}:
                near[i].add(j)
                near[j].add(i)
        come: set[int] = set()
        later = fails | {i for i in range(first, len(rows)) if not near[i]}
        for i in sorted(rank, key=lambda i: (not refined[i], added[i])):
            later |= {i} if near[i] & come else set()
            come.add(i)
        rank = [i for i in rank if refined[i] or i not in later]
        new = {i: n for n, i in enumerate(rank)}
        active.table = rows.loc[rank].reset_index(drop=True)
        self._places, self._first = rank, first
        self._contents = [contents[i] for i in rank]
        self._later = {new[i] for i in later if i in new}
        found = {new[i]: self._returns(rows.loc[i]) for i in fails}
        self._astray = {i: entry for i, entry in found.items() if entry is not None}
        self._missed = found.keys() - self._astray.keys()
        self._close = {(new[i], new[j]) for i in new for j in near[i] if j in new}
        alike: dict[tuple, list[int]] = {}
        for i, row in active.table.iterrows():
            alike.setdefault(tuple(self._label(row).values()), []).append(i)
        self._tied = {i: n for tied in alike.values() if len(tied) > 1 for n, i in enumerate(tied)}  # fmt: skip

    def _engine_dropped(self) -> list[int]:
        """Return the rows that the engine's own duplicate checks dropped."""
        return [i for i, place in enumerate(self._places) if place >= self._first]

    def _partners(self, active: ActiveEventTable) -> list[int]:
        """Return the refined rows that one of another order of the table may repeat."""
        rows = active.table
        some = sorted(self._later | {i for i, _ in self._close})
        if not some:
            return []
        barriers = rows.energy_barrier.to_numpy(dtype=float)
        return [
            i
            for i in rows.index[rows.refined == "T"]
            if np.abs(barriers[some] - barriers[i]).min() <= 2 * MERGE_EV
        ]

    def _groups(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        judged: Collection[int],
        dropped: Collection[int],
    ) -> dict[int, Group]:
        """Return the group of each row: all rows linked to it by a comparison.

        If every pair of a group agrees and one needed the further refinement, every
        pair is compared on it, so that one path stands for each row.
        """

        def further(i: int, j: int) -> bool:
            """Whether close saddles of a rotation are refined, to judge a failed row."""
            return (i in judged and j not in dropped) or (
                j in judged and i not in dropped
            )

        def compare(i: int, j: int) -> tuple[bool | None, dict[str, Any]]:
            key = (min(i, j), max(i, j), further(i, j))
            if key not in self._pairs:
                self._pairs[key] = self._compare(active, paths, key[1], key[0], key[2])
            return self._pairs[key]

        self._tighten_close(active, paths, further)
        groups: dict[int, Group] = {}
        left = sorted(paths)
        while left:
            members = [left.pop(0)]
            for i in members:  # grows while linked rows are found
                linked = [j for j in left if compare(i, j)[0] is not False]
                members += linked
                left = [j for j in left if j not in linked]
            members.sort()
            pairs = {(i, j): compare(i, j) for n, i in enumerate(members) for j in members[:n]}  # fmt: skip
            group = Group(members, pairs, any("moved_A" in p for _, p in pairs.values()))  # fmt: skip
            if group.whole and group.further:
                self._tighten(active, paths, members)
                pairs = {(i, j): self._compare_further(active, paths, i, j) for i, j in pairs}  # fmt: skip
                group = Group(members, pairs, True)
            groups |= dict.fromkeys(members, group)
        return groups

    def _stay_out(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        judged: Collection[int],
        dropped: set[int],
        order: list[int],
    ) -> dict[int, dict[str, Any]]:
        """Say which rows that the engine dropped stay out, and why.

        A row stays out if its whole group agrees and it is a copy of a row in the
        list, or a close saddle of the same on-site rotation as one. Any other row
        returns to the list and is judged with it. A row that returns can stand
        for others, so they are taken in the given ``order``, the verified ones first. No
        failed row stands for a verified one. `_recheck_turns` looks at the rotations again
        once the paths of the draw are known.
        """
        state = {i: self._state(active, judged, i) for i in paths}

        def stands(i: int, j: int) -> dict[str, Any] | None:
            if state[j] > state[i]:
                return None
            return self._stands(active, paths, groups, i, j)

        whole = [i for i in order if i in dropped & paths.keys() and groups[i].whole]
        listed = [j for j in order if j in paths and j not in whole]
        near = {i: {j for j in paths if j != i and stands(i, j)} for i in whole}
        for i, js in near.items():
            # Rows that the engine compared it with come first. If all of these are out
            # too, it would be in the list had it come before them, so it returns
            near[i] = {j for j in js if (i, j) in self._close} or js
        back: list[int] = []
        for kind in sorted({state[i] for i in whole}):
            free = [i for i in whole if state[i] == kind and not near[i] & {*listed, *back}]  # fmt: skip
            links = {i: {j for j in free if j in near[i] or i in near[j]} for i in free}
            chosen: list[int] = []
            for i in free:
                if not links[i] & set(chosen):
                    chosen.append(i)
            if free:
                self._rounds.append(Choice(links, frozenset(chosen)))
            back += chosen
        out: dict[int, dict[str, Any]] = {}
        for i in sorted(set(whole) - set(back)):
            # As a copy, if it is one of any row in the list
            left = sorted(listed + back, key=lambda j: j not in groups[i].rows)
            out[i] = next(entry for j in left if (entry := stands(i, j)))
        return out

    def _stands(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        i: int,
        j: int,
    ) -> dict[str, Any] | None:
        """Return why row ``i`` stays out if row ``j`` is in the list."""
        if j in groups[i].rows:
            return dict(kind="copy")
        return self._same_turn(paths, active.table["energy_barrier"], i, j)

    def _find_undoing(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
    ) -> set[int]:
        """Return the verified rows that undo the last hop, as a draw would execute them.

        The path and the barrier that count are those after a further refinement, if the
        row would take these. The listed barrier alone rules out no row.
        """
        if self.last_hop is None or self.hop_returned(self._before):
            return set()
        found = set()
        for i, path in paths.items():
            if not isinstance(active.table.at[i, "checked"], ReconstructionOutput):
                continue
            barrier = float(active.table.at[i, "energy_barrier"])
            tight = self._tight.get(i)
            if groups[i].whole and groups[i].further and isinstance(tight, Tight):
                path = tight.path  # `_resolve` gives it to the row that is kept
                if self._is_rerated(active, i, tight):
                    barrier = tight.barrier
            if is_barrier(barrier) and self._undoes(path, barrier)[0]:
                found.add(i)
        return found

    def _state(self, active: ActiveEventTable, judged: Collection[int], i: int) -> int:
        """Return 0 for a verified row, 1 for a failed one that got a path, else 2."""
        if not isinstance(active.table.at[i, "checked"], ReconstructionOutput):
            return 2
        return int(i in judged)

    def _worth(
        self, active: ActiveEventTable, judged: Collection[int], i: int
    ) -> tuple[int, bool, int]:
        """Order the rows that count as one path or one rotation. The least one is kept.

        A verified row comes before a failed one, then the way back of the last hop
        before the others, and the rank decides the rest. Which row the engine kept
        plays no part.
        """
        return self._state(active, judged, i), i not in self._undoing, i

    def _apart(
        self,
        active: ActiveEventTable,
        groups: dict[int, Group],
        judged: Collection[int],
        dropped: set[int],
    ) -> set[int]:
        """Return the dropped rows that hold the list without ``cu_unique_all``.

        Those are verified copies of another verified row that the engine cannot drop for
        it (`_close`). Both are listed if no third row is there. As a third one can drop
        either of them, they return whatever the order of the rows was.
        """
        if self.unique_all:
            return set()

        def verified(i: int) -> bool:
            return self._state(active, judged, i) == 0

        return {
            i
            for i in dropped & groups.keys()
            if verified(i)
            and groups[i].whole
            and any(
                k != i and verified(k) and (i, k) not in self._close
                for k in groups[i].rows
            )
        }

    def _exchange(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        judged: Collection[int],
        dropped: set[int],
        yielded: set[int],
    ) -> tuple[int, set[int]] | None:
        """Return a dropped row that belongs in the list, and those it replaces, if any.

        The engine keeps the row that came first. A dropped row that is better (`_worth`)
        than all the listed rows that it could stay out for (`_close`) takes their place,
        as if it had come first. They are then judged as dropped rows. `_apart` returns
        those that ``cu_unique_all`` has to decide on, and `_recheck_turns` those that it
        cannot stand for together. A way back without a rival returns beside the others,
        unless one of these is better. A row gives its place up once.
        """

        def worth(i: int) -> tuple[int, bool, int]:
            return self._worth(active, judged, i)

        for i in sorted(dropped & paths.keys() - yielded, key=worth):
            if not groups[i].whole:
                continue
            near = [
                j
                for j in paths.keys() - dropped
                if self._stands(active, paths, groups, i, j) is not None
            ]
            instead = {j for j in near if (i, j) in self._close}
            if not instead and i not in self._undoing:
                continue
            if all(worth(i) < worth(j) for j in instead or near):
                return i, instead
        return None

    def _recheck_turns(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        judged: Collection[int],
        merged: dict[int, dict[str, Any]],
        plan: Plan,
        gone: Collection[int],
    ) -> tuple[dict[int, ReconstructionOutput], dict[int, dict[str, Any] | None]]:
        """Compare each merged rotation with the rows that stay, as they are drawn.

        `_resolve` can give the kept row another path and barrier, and the row can
        leave as a copy itself. One row stands for several only if these are one rotation
        with each other too, whichever of them the engine had dropped. Else it would remove
        a path that none of them repeats. `_seat` finds which row stands for which.

        Return the paths of the draw, and the new evidence of each rotation. If some
        row has to return, only the first one is given, with None. It returns first, as it
        can stand for the next.
        """
        final, barriers = self._planned_paths(active, paths, groups, plan)
        checked = active.table["checked"]
        final = {
            j: path
            for j, path in final.items()
            if j not in gone
            and (j in plan.own or isinstance(checked.at[j], ReconstructionOutput))
        }
        turns = [i for i, entry in merged.items() if entry["kind"] == "rotation"]
        turns.sort(key=lambda i: self._worth(active, judged, i))

        def stands(i: int, j: int) -> dict[str, Any] | None:
            if self._state(active, judged, j) > self._state(active, judged, i):
                return None
            return self._same_turn(final | {i: paths[i]}, barriers, i, j)

        def alike(i: int, k: int) -> int | None:
            """Return 0 if two merged rows agree, 1 if only through a third, else None."""
            if k in groups[i].rows or self._same_turn(paths, barriers, i, k):
                return 0
            return 1 if self._same_turn(paths, barriers, i, k, 2 * SAME_A) else None

        proofs = {(i, j): stands(i, j) for i in turns for j in final}
        pairs = {(i, k): alike(i, k) for n, k in enumerate(turns) for i in turns[n + 1 :]}  # fmt: skip
        seats, lost, loose = self._seat(turns, sorted(final), proofs, pairs)
        if lost:
            return final, {lost[0]: None}
        if loose:
            self._note_unsure("a row stands for rotations that agree with it, but not with each other")  # fmt: skip
        return final, {i: proofs[i, j] for i, j in seats.items()}

    def _seat(
        self,
        turns: list[int],
        kept: list[int],
        proofs: dict[tuple[int, int], dict[str, Any] | None],
        pairs: dict[tuple[int, int], int | None],
    ) -> tuple[dict[int, int], list[int], int]:
        """Find a kept row for each merged rotation, so that the fewest have to return.

        ``proofs`` says which kept row can stand for which rotation, and ``pairs`` whether
        two rotations can share one: 0 if they agree, 1 if only their common row links
        them, None if not. Every assignment is considered before a row returns, also that
        a row that returns stands for later ones. Among those with the fewest, one with
        the fewest loose pairs counts, then the first one in the order of ``turns``.
        Return the kept row of each, the rows that return and the number of loose pairs.
        """
        best: tuple[tuple[int, int], dict[int, int], list[int]] | None = None
        seats: dict[int, int] = {}
        lost: list[int] = []
        tried = 0

        def place(n: int, loose: int) -> None:
            nonlocal best, tried
            if best is not None and (len(lost), loose) >= best[0]:
                return
            if n == len(turns):
                best = (len(lost), loose), dict(seats), list(lost)
                return
            tried += 1
            if tried > MOST_PLACES and best is not None:
                return
            i = turns[n]
            for j in (*kept, *lost):
                if (pairs[i, j] if j in lost else proofs[i, j]) in (None, 1):
                    continue
                links = [pairs[i, k] for k, to in seats.items() if to == j]
                if None not in links:
                    seats[i] = j
                    place(n + 1, loose + sum(link or 0 for link in links))
                    del seats[i]
            lost.append(i)
            place(n + 1, loose)
            lost.pop()

        place(0, 0)
        assert best is not None
        if tried > MOST_PLACES:
            self._note_unsure(f"more than {MOST_PLACES} ways to place close rotations")
        return best[1], best[2], best[0][1]

    def _note_unsure(self, why: str) -> None:
        """Keep a reason to hold the list that is being settled, once."""
        if why not in self._unsure:
            self._unsure.append(why)

    def _new_overlaps(
        self,
        active: ActiveEventTable,
        final: dict[int, ReconstructionOutput],
        resolved: Collection[int],
    ) -> list[dict[str, Any]]:
        """Name the rows that stay and that a resolved row may now repeat.

        The groups were compared before `_resolve` gave these rows another path.
        """
        doubts = []
        for j in resolved:
            for i in final:
                if i == j or (i in resolved and i < j):
                    continue
                same, proof = self._compare(active, final, i, j)
                if same is not False:
                    pairs = {(i, j): (None, proof)}
                    doubts.append(self._doubt(active, Group([j, i], pairs, False)))
                    if same:
                        doubts[-1]["pairs"][0]["reason"] = "one path once it is refined further"  # fmt: skip
        return doubts

    def _same_turn(
        self,
        paths: dict[int, ReconstructionOutput],
        listed: pd.Series,
        idx: int,
        j: int,
        ends: float = SAME_A,
    ) -> dict[str, Any] | None:
        """Return the evidence that two rows are close saddles of one rotation.

        Their starts and their products agree within ``ends``.
        """
        barriers = [float(listed.at[i]) for i in (idx, j)]
        if (
            abs(barriers[0] - barriers[1]) > MERGE_EV
            or min(barriers) < FAST_EV
            or max(barriers) >= ROTATION_EV
        ):
            return None
        gaps = self._gaps(paths[idx], paths[j])
        if (
            max(gaps["product_max_A"], gaps["source_max_A"]) > ends
            or gaps["saddle_max_A"] > CLOSE_A
        ):
            return None
        turns = [self._turn(paths[i]) for i in (idx, j)]
        if turns[0] is None or turns[0] != turns[1]:
            return None
        entry = dict(kind="rotation", rotation=turns[0], kept_rotation=turns[1], kept=j)
        return entry | gaps

    def _kept(
        self,
        active: ActiveEventTable,
        group: Group,
        out: Collection[int],
        judged: Collection[int],
    ) -> int:
        """Choose which row left stands for a group, by `_worth`."""
        left = [i for i in group.rows if i not in out]
        return min(left, key=lambda i: self._worth(active, judged, i))

    def _proof(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        group: Group,
        idx: int,
        kept: int,
    ) -> dict[str, Any]:
        """Return the evidence for one copy, and the extent of its whole group."""
        compare = self._compare_further if group.further else self._compare
        proof = compare(active, paths, idx, kept)[1]
        barriers = [
            tight.barrier
            if group.further and isinstance(tight := self._tight.get(i), Tight)
            else float(active.table.at[i, "energy_barrier"])
            for i in group.rows
        ]
        extent = {
            f"group_{key}": max(p[key] for _, p in group.pairs.values())
            for key in ("source_max_A", "saddle_max_A", "product_max_A")
        }
        spread = max(barriers) - min(barriers)
        return proof | extent | dict(group_rows=len(group.rows), group_barrier_eV=spread)  # fmt: skip

    def _doubt(self, active: ActiveEventTable, group: Group) -> dict[str, Any]:
        """Name the rows of a group that is left whole, and each pair that disagrees."""
        rows = active.table
        pairs = [
            self._label(rows.loc[i])
            | self._label(rows.loc[j], "other_")
            | dict(reason=self._why_not(proof))
            | proof
            for (i, j), (same, proof) in group.pairs.items()
            if same is not True
        ]
        return dict(rows=[self._label(rows.loc[i]) for i in group.rows], pairs=pairs)

    @staticmethod
    def _why_not(proof: dict[str, Any]) -> str:
        """Say why two linked rows are no verified copies."""
        reasons = [
            f"{key.removesuffix('_max_A').replace('_', ' ')} {gap:.4g} A apart"
            for key, gap in proof.items()
            if key.endswith("_max_A") and key != "first_saddle_max_A" and gap > SAME_A
        ]
        reasons += dict.fromkeys(proof.get("not_refined", ()))
        return "; ".join(reasons or ["barriers more than 1 meV apart"])

    def _returns(self, row: pd.Series) -> dict[str, Any] | None:
        """Report a failed row that starts here and comes back. It is no exit."""
        path = row["failed"].get("landing")
        if path is None:
            return None
        start = self.fcc.gap(path.min1_positions, self._before)
        end = self.fcc.gap(path.min2_positions, self._before)
        if start > SAME_A or end > RETURN_A:
            return None
        gaps = dict(source_max_A=start, return_max_A=end)
        return dict(kind="returns") | self._label(row) | gaps

    def _turn(self, path: ReconstructionOutput) -> str | None:
        """Name the on-site rotation a path makes, from the atoms' labels."""
        key = path.min2_positions.tobytes()
        if key not in self._turns:
            self._turns[key] = self.fcc.rotation(self.geometry, path.min2_positions)
        return self._turns[key]

    @staticmethod
    def _label(row: pd.Series, prefix: str = "") -> dict[str, Any]:
        """Name a row in the record."""
        return {
            f"{prefix}reference": int(row["num_reference_event"]),
            f"{prefix}atom": int(row["atom_index"]),
            f"{prefix}barrier_eV": float(row["energy_barrier"]),
            f"{prefix}rate_ps_inv": float(row["k"]),
        }

    def _tie(self, idx: int, prefix: str = "") -> dict[str, int]:
        """Give a row's place among those with its label before any was settled."""
        if idx not in self._tied:
            return {}
        return {f"{prefix}tied_rank": self._tied[idx]}

    def _kept_label(self, rows: pd.DataFrame, idx: int) -> dict[str, Any]:
        """Name a kept row, with its listed barrier if its rate was resolved."""
        label = self._label(rows.loc[idx], "kept_") | self._tie(idx, "kept_")
        if idx in self._listed:
            label["kept_listed_barrier_eV"] = self._listed[idx]
        return label

    def _report(
        self,
        active: ActiveEventTable,
        out: set[int],
        kind: str,
        copies: dict[int, tuple[int, dict[str, Any]]],
        refused: list[str],
        doubts: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add ``copies``, each with its kept row and proof, to ``out``, and report it.

        ``rerated`` lists the rows whose rate was resolved since the last report.
        The totals are those before that and after the removals.
        """
        doubts = doubts or []
        if not (copies or refused or doubts or (kind == "all" and self._rerated)):
            return
        rows = active.table
        rerated, self._rerated = self._rerated, []
        change = sum(r["new_rate_ps_inv"] - r["rate_ps_inv"] for r in rerated)
        before = float(rows.k.drop(list(out)).sum()) - change
        removed = [
            self._label(rows.loc[i]) | self._tie(i) | self._kept_label(rows, j) | proof
            for i, (j, proof) in copies.items()
        ]
        out.update(copies)
        refused = refused + [
            f"{len(doubt['rows'])} rows are only partly copies: {doubt['pairs'][0]['reason']}"
            for doubt in doubts
        ]
        self.filters.append(
            dict(
                kind=kind,
                refused=refused,
                doubts=doubts,
                removed=removed,
                rerated=rerated,
                total_before_ps_inv=before,
                total_after_ps_inv=float(rows.k.drop(list(out)).sum()),
            )
        )

    def _resolve(self, active: ActiveEventTable, idx: int) -> None:
        """Give a kept row the path that its copies were compared with.

        The draw then executes that path. Its barrier replaces the listed one if
        they are more than 1 meV apart.
        """
        tight = self._tight[idx]
        assert isinstance(tight, Tight)
        rows = active.table
        old = self._label(rows.loc[idx])
        moved = self._is_rerated(active, idx, tight)
        self._place(rows, idx, tight.path.saddle_positions, tight.barrier if moved else None)  # fmt: skip
        self._adopt(active, idx, tight.path)
        if moved:
            self._listed[idx] = old["barrier_eV"]
            self._note_rate(old, self._label(rows.loc[idx]))

    def _note_rate(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        """Record a resolved rate for the next report."""
        self._rerated.append(old | {f"new_{k}": new[k] for k in ("barrier_eV", "rate_ps_inv")})  # fmt: skip

    def _place(
        self, rows: pd.DataFrame, idx: int, saddle: np.ndarray, barrier: float | None
    ) -> None:
        """Move a row to this saddle of the whole cell, and rate it for a new barrier."""
        atoms = np.asarray(rows.at[idx, "neighbors"], dtype=int)
        shift = self.fcc.wrap(saddle - self._before)
        moved = np.linalg.norm(shift, axis=1) > self.saddle_disp_thr
        moved[atoms] = False
        outer = np.flatnonzero(moved)
        rows.at[idx, "saddle_positions"] = saddle[atoms]
        rows.at[idx, "outer_atoms"] = outer
        rows.at[idx, "outer_saddle_displacements"] = shift[outer]
        rows.at[idx, "failed"] = None
        if barrier is not None:
            rows.at[idx, "energy_barrier"] = barrier
            rows.at[idx, "k"] = self._rate(barrier)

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
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        judged: Collection[int],
        gone: set[int],
        own: set[int],
    ) -> tuple[dict[int, int], str | None]:
        """Try to reduce an overfull far list to eight translations.

        All rows under 0.16 eV have to be refined and valid, with one whole group for each
        of the eight directions. The row that is kept can be slower. `inspect` flags a
        direction lost so. Return each copy with its kept row, or why none is removed.
        """
        rows = active.table
        fast = [int(i) for i in rows.index[rows.energy_barrier < FAST_EV] if i not in gone]  # fmt: skip
        if len(fast) <= 8:
            return {}, None
        directions: dict[str, list[int]] = {}
        for i in fast:
            if i not in own and not isinstance(
                rows.at[i, "checked"], ReconstructionOutput
            ):
                return {}, rows.at[i, "failed"]["kind"]
            end = self.fcc.assign(paths[i].min2_positions)[2]
            direction = self.fcc.direction(self.geometry, end)
            if rows.at[i, "refined"] != "T" or direction is None:
                return {}, "unclassified"
            directions.setdefault(direction, []).append(i)
        if set(directions) != expected_directions(self.geometry["sia_orientation"]):
            return {}, "incomplete directions"
        copies = {}
        for members in directions.values():
            group = groups[members[0]]
            if not group.whole or not set(members) <= set(group.rows):
                return {}, "distinct paths share a direction"
            kept = self._kept(active, group, gone, judged)
            copies |= {i: kept for i in members if i != kept}
        return copies, None

    @staticmethod
    def _content(row: pd.Series) -> tuple:
        """Return what a row holds, to order rows by that before their place in the table.

        The event number comes first, then the atom. The rest tells apart the copies
        that one event has at one atom, unless they are stored alike.
        """
        names = ("saddle_positions", "final_positions", "outer_atoms", "outer_saddle_displacements")  # fmt: skip
        arrays = [row.get(name) for name in names]
        return (
            int(row["num_reference_event"]),
            int(row["atom_index"]),
            row.get("added") is True,
            float(row["energy_barrier"]),
            *(np.asarray([] if a is None else a, float).tobytes() for a in arrays),
        )

    def _compare(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        i: int,
        j: int,
        further: bool = False,
    ) -> tuple[bool | None, dict[str, Any]]:
        """Whether two paths are one, None if that cannot be told, and the evidence.

        This is the only comparison for copies: start, saddle and product. At a
        refinement's force limit, those of one hop can stop up to about 0.01 A apart, so
        close saddles are refined further and compared again, by `_compare_further`.

        An on-site rotation, told by the atoms' labels, can have a direction along
        which its energy changes by some 0.01 meV over 0.1 A. More force calls do
        not always settle that, so its close saddles count apart unless
        ``further``. `_close_saddles` lists some of them.
        """
        a, b = paths[i], paths[j]
        product = self.fcc.gap(a.min2_positions, b.min2_positions)
        if product > 10 * SAME_A:
            return False, dict(product_max_A=product)
        proof: dict[str, Any] = self._gaps(a, b)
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
        return self._compare_further(active, paths, i, j)

    def _compare_further(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        i: int,
        j: int,
    ) -> tuple[bool | None, dict[str, Any]]:
        """Compare two paths on their further refinements, at all three places.

        The first distances stay in the evidence under ``first_``. The two starts
        and the two products have to agree before and after.
        """
        gaps = self._gaps(paths[i], paths[j])
        soft = self._is_soft(active, paths, i, j)
        first, second = self._tight[i], self._tight[j]
        if not isinstance(first, Tight) or not isinstance(second, Tight):
            lost = [why for why in (first, second) if isinstance(why, str)]
            return False if soft else None, gaps | dict(not_refined=lost)
        now = self._gaps(first.path, second.path)
        proof = {f"first_{key}": gap for key, gap in gaps.items()} | now
        proof |= dict(
            moved_A=first.moved,
            kept_moved_A=second.moved,
            rotation=self._turn(paths[i]),
            kept_rotation=self._turn(paths[j]),
            refined_barrier_eV=first.barrier,
            kept_refined_barrier_eV=second.barrier,
        )
        ends = max(p[f"{end}_max_A"] for p in (gaps, now) for end in ("source", "product"))  # fmt: skip
        gap, difference = now["saddle_max_A"], abs(first.barrier - second.barrier)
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
        """Refine these rows further, unless that is known, and check each result."""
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
    ) -> Tight | str:
        """Return a further refinement if it still describes the row's path, or why not.

        The search may leave the first saddle for another one. It has to stay near it, in
        place and in energy, and its reconstruction has to link the same two minima. The
        comparison uses this path. If the row is kept to represent copies compared on these
        refinements, a draw of the row uses it too.
        """
        missing = missing_saddle(found)
        if found is None or missing:
            return f"a further refinement gave {missing}"
        saddle, barrier = found[0], float(found[1])
        moved, reach = self.fcc.gap(saddle, path.saddle_positions), self._reach(path)
        change = abs(barrier - float(active.table.at[idx, "energy_barrier"]))
        if moved > reach:
            return f"a further refinement moved a saddle by {moved:.4g} A, limit {reach} A"  # fmt: skip
        if change > MERGE_EV:
            return f"a further refinement changed a barrier by {change:.4g} eV"
        end = path.min2_positions
        trial = self._trial(active, idx, saddle, barrier, end)
        assert self._reconstruct is not None
        again, _ = self._path(trial, idx, self._before, self._reconstruct)
        if again is None or self.fcc.gap(again.min2_positions, end) > SAME_A:
            return "a further refinement does not link the same minima"
        return Tight(barrier, moved, replace(again, saddle_positions=saddle))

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
        further: Callable[[int, int], bool],
    ) -> None:
        """Refine at once all the rows that `_compare` will ask for."""
        if self._refine is None:
            return
        wanted: set[int] = set()
        barriers = active.table["energy_barrier"]
        for n, (i, a) in enumerate(paths.items()):
            for j, b in list(paths.items())[:n]:
                if (min(i, j), max(i, j), further(i, j)) in self._pairs:
                    continue
                gap = self.fcc.gap(a.saddle_positions, b.saddle_positions)
                difference = abs(float(barriers.at[i]) - float(barriers.at[j]))
                if (
                    gap <= CLOSE_A
                    and (gap > SAME_A or difference > SAME_EV)
                    and self.fcc.gap(a.min2_positions, b.min2_positions) <= 10 * SAME_A
                    and (further(i, j) or not self._is_soft(active, paths, i, j))
                ):
                    wanted |= {i, j}
        self._tighten(active, paths, sorted(wanted))

    def _verify(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> tuple[dict[int, ReconstructionOutput], dict[int, str]]:
        """Return the path of each material row that is an exit, and why others are none."""
        paths, failed = {}, {}
        for idx in self._material(active):
            path, why = self._exit(active, idx, before, reconstruct)
            if path is None:
                report = active.table.at[idx, "failed"]
                missed = isinstance(report, dict) and report["kind"] != "returns"
                failed[idx] = report["kind"] if missed else why
            else:
                paths[idx] = path
        return paths, failed

    def _judge(
        self,
        active: ActiveEventTable,
        idx: int,
        paths: dict[int, ReconstructionOutput],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Start the entry of a failed placement, and refine it again if it has no end."""
        report = active.table.at[idx, "failed"]
        entry = self._label(active.table.loc[idx]) | dict(
            error=report["error"], message=report["message"], outcome="unresolved"
        )
        if idx not in paths and self._refine is not None:
            path, found = self._place_again(active, idx)
            entry |= dict(refined_again=True) | found
            if path is not None:
                paths[idx] = path
        return entry, report

    def _settle_failed(
        self,
        active: ActiveEventTable,
        paths: dict[int, ReconstructionOutput],
        groups: dict[int, Group],
        judged: Collection[int],
        out: Collection[int],
    ) -> tuple[dict[int, int], set[int]]:
        """Decide what each failed placement is, before it can shorten the wait.

        A placement fails if the relaxations from its saddle miss the current minimum or
        the end that its event predicts. Where they went decides:

        - Every pair of its group is a copy: it leaves, but with two or more verified rows
          listed only if ``cu_unique_all`` is on. One stays, as an exit, if none is.
        - No other row is linked to it, and it links the current minimum to another
          one: it is an exit of its own, and keeps the end that was measured.
        - It returned to the current minimum: it is no exit, and stays only to hold the list.
        - It went nowhere known: it is refined once more from its own saddle. If that
          also misses the current minimum, `_find_elsewhere` looks where it belongs.

        Anything else goes to the later filters, which can keep or remove a row with a valid
        path, and to `inspect`. No event is purged for one failed placement.
        Return each copy with its kept row, and the exits of their own.
        """
        copies: dict[int, int] = {}
        own: set[int] = set()
        for idx in judged:
            if idx not in paths or not groups[idx].whole:
                continue
            verified = [i for i in groups[idx].rows if i not in out and i not in judged]
            kept = self._kept(active, groups[idx], out, judged)
            if kept == idx:
                if self._no_exit(paths[idx], self._before) is None:
                    own.add(idx)
            elif len(verified) < 2 or self.unique_all:
                copies[idx] = kept
        return copies, own

    def _landing(
        self, report: dict[str, Any], before: np.ndarray
    ) -> ReconstructionOutput | None:
        """Return the measured path of a failed row, if it is an exit of this minimum.

        A path that returns here is given too. It shows whether the row is a copy of a
        verified one that ends just outside that limit, and is never adopted.
        """
        path = report["landing"]
        if report.get("kind") == "returns":
            return path
        if (
            path is None
            or self.fcc.gap(path.min1_positions, before) > SAME_A
            or self.fcc.gap(path.min2_positions, before) <= CLOSE_A
            or self.fcc.assign(path.min2_positions)[0] == "ambiguous"
        ):
            return None
        return path

    def _place_again(
        self, active: ActiveEventTable, idx: int
    ) -> tuple[ReconstructionOutput | None, dict[str, Any]]:
        """Refine a failed row further and reconstruct it from the new saddle.

        The row changes only if that gives a path of this minimum, from a saddle
        that is still the row's own: its barrier within 5 meV, and no atom of the cell
        farther from the installed saddle than 0.1 A, or 0.4 A if the row's event and the
        new path make the same on-site rotation. A path that returns here is given for the
        comparison only. The row keeps its saddle and its rate then. Return the path and
        the evidence.
        """
        assert self._refine is not None and self._reconstruct is not None
        (found,) = self._refine(active, [idx])
        self._tight[idx] = "a further refinement gave no path"
        missing = missing_saddle(found)
        if found is None or missing:
            self._again[idx] = {}
            return None, dict(retry=missing)
        rows, saddle, barrier = active.table, found[0], float(found[1])
        first, turn = self._installed(rows.loc[idx])
        moved = self.fcc.gap(saddle, first)
        evidence: dict[str, Any] = dict(retry="no path", rotation=None, moved_A=moved, moved_limit_A=MOVED_A, refined_barrier_eV=barrier)  # fmt: skip
        if abs(barrier - float(rows.at[idx, "energy_barrier"])) > MERGE_EV:
            return None, evidence | dict(retry="another barrier")
        trial = self._trial(active, idx, saddle, barrier)
        path, _ = self._path(trial, idx, self._before, self._reconstruct)
        if path is None:
            self._again[idx] = trial.table.at[idx, "failed"]
            evidence |= {
                f"retry_{k}": self._again[idx][k] for k in ("error", "message")
            }
            path = self._landing(self._again[idx], self._before)
        if path is None:
            return None, evidence
        if turn is not None and turn == self._turn(path):
            evidence |= dict(rotation=turn, moved_limit_A=CLOSE_A)
        if moved > evidence["moved_limit_A"]:
            return None, evidence | dict(retry="another saddle")
        path = replace(path, saddle_positions=saddle)
        self._tight[idx] = Tight(barrier, moved, path)
        if self._no_exit(path, self._before):
            rows.at[idx, "failed"] = trial.table.at[idx, "failed"]
            return path, evidence | dict(retry="returns")
        old = self._label(rows.loc[idx])
        self._place(rows, idx, saddle, barrier)
        for column in ("checked", "failed"):
            rows.at[idx, column] = trial.table.at[idx, column]
        self._note_rate(old, self._label(rows.loc[idx]))
        return path, evidence | dict(retry="same saddle")

    def _installed(self, row: pd.Series) -> tuple[np.ndarray, str | None]:
        """Return a row's saddle on the whole cell, and the rotation its event predicts."""
        atoms, outer = np.asarray(row["neighbors"], dtype=int), row["outer_atoms"]
        saddle, product = self._before.copy(), self._before.copy()
        saddle[atoms] = row["saddle_positions"]
        if isinstance(outer, np.ndarray) and len(outer):
            saddle[outer] += row["outer_saddle_displacements"]
        if row["final_positions"] is not None:
            product[atoms] = row["final_positions"]
        return saddle, self.fcc.rotation(self.geometry, product)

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

    def _note_settled(self, entry: dict[str, Any]) -> None:
        """Keep what a failed placement was."""
        entry["step"] = self.data["steps"] + 1
        self.settled = [
            e for e in self.settled
            if (e["reference"], e["atom"], e["barrier_eV"])
            != (entry["reference"], entry["atom"], entry["barrier_eV"])
        ] + [entry]  # fmt: skip

    def _keep_failure(
        self, entry: dict[str, Any], frames: dict[str, np.ndarray], before: np.ndarray
    ) -> None:
        """Append a failed placement, with its known frames for the atoms they move."""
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
        self,
        active: ActiveEventTable,
        groups: dict[int, Group],
        judged: Collection[int],
        gone: set[int],
        own: set[int],
    ) -> tuple[dict[int, int], list[str]]:
        """Keep one row of each whole group, at any separation and atom.

        Without ``cu_unique_all`` a group with two or more valid rows left is flagged.
        Return each copy with its kept row, and the groups that were flagged.
        """
        rows = active.table
        copies: dict[int, int] = {}
        refused = []
        for group in {g.rows[0]: g for g in groups.values() if g.whole}.values():
            left = [
                i
                for i in group.rows
                if i not in gone
                and (
                    i in own or isinstance(rows.at[i, "checked"], ReconstructionOutput)
                )
            ]
            if len(left) < 2:
                continue
            if self.unique_all:
                kept = self._kept(active, group, gone, judged)
                copies |= {i: kept for i in left if i != kept}
            else:
                refused.append(f"{len(left)} rows are copies of one path")
        return copies, refused

    def inspect(
        self,
        active: ActiveEventTable,
        before: np.ndarray,
        environments: int,
        reconstruct: Callable,
    ) -> None:
        """Judge the list before a step's first draw. Save paths and failures in its rows.

        No row is added or removed and no rate changes. A far pair must have eight
        different translations. A repeated direction alone does not show a repeated saddle.
        """
        distant, self._before = self._is_distant(environments), before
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
            choices=self.choices,
            rescued=self.rescued,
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
        self._failing |= {self._origin[idx] for idx in failed if idx in self._origin}
        for idx, reason in failed.items():
            row = rows.loc[idx]
            self._warn(
                "unresolved_exit",
                float(row["k"]),
                True,
                reference=int(row["num_reference_event"]),
                atom=int(row["atom_index"]),
                reason=reason,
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

    def _return_limit(self, start: np.ndarray) -> float:
        """Return how far the saddle of the way back to ``start`` may be from the hop's."""
        return RETURN_A if self.fcc.rotation(self.geometry, start) is None else CLOSE_A

    def failed_turns(self) -> list[dict[str, Any]]:
        """Return the placements of rotations for which the refinement gave no saddle."""
        return [
            failure
            for failure in self.placements.get("failed", ())
            if "copy" in failure
            and FAST_EV <= failure["barrier_eV"] < ROTATION_EV
            and failure["reason"].startswith(ErrorType.EVENT_NOT_FOUND.name)
        ]

    def hop_returned(self, before: np.ndarray) -> bool:
        """Whether the last hop ended at the minimum it started from. It has no way back."""
        assert self.last_hop is not None
        return self.fcc.gap(self.last_hop[0], before) <= RETURN_A

    def misses_way_back(self) -> bool:
        """Whether the audit flags the list because the way back of the last hop is lost."""
        limit = 1 - self.data["refine_thr"]
        return any(
            w["kind"] == "lost_return" and w["share"] > limit
            for w in self.review.get("warnings", ())
        )

    def lost_way_back(self) -> tuple[int, int, np.ndarray, np.ndarray] | None:
        """Return the event and the atom of the last hop, its saddle and its start.

        Return None unless the audit warns that no exit of the list undoes that hop.
        """
        lost = any(w["kind"] == "lost_return" for w in self.review["warnings"])
        if not lost or self.last_hop is None or self.last_event is None:
            return None
        start, saddle, _ = self.last_hop
        return (*self.last_event, saddle, start)

    def way_back_fault(
        self,
        row: pd.Series,
        saddle: np.ndarray,
        before: np.ndarray,
        reconstruct: Callable,
    ) -> str | None:
        """Say why a refined ``row`` is not the way back of the last hop, None if it is.

        ``saddle`` is the refined one, on the whole cell. The row is reconstructed by
        itself, as it would be installed, and nothing of it is in the list yet.
        """
        assert self.last_hop is not None
        start, hop, expected = self.last_hop
        barrier = float(row["energy_barrier"])
        moved, change = self.fcc.gap(saddle, hop), barrier - expected
        near = moved <= self._return_limit(start) and abs(change) <= RETURN_EV
        if is_barrier(barrier) and not near:
            return f"another saddle, {moved:.4g} A and {change:.4g} eV from the expected one"  # fmt: skip
        trial: Any = SimpleNamespace(table=row.to_frame().T)
        path, fault = self._exit(trial, row.name, before, reconstruct)
        if path is None:
            return fault
        undoes, apart = self._undoes(path, barrier)
        if undoes:
            return None
        return "it leads elsewhere, its saddle {:.4g} A and its product {:.4g} A from the hop's".format(*apart.values())  # fmt: skip

    def _exit(
        self,
        active: ActiveEventTable,
        idx: int,
        before: np.ndarray,
        reconstruct: Callable,
    ) -> tuple[ReconstructionOutput | None, str]:
        """Return a row's path if it is an exit of the current minimum, or why it is not.

        This is the one rule for each row that has to be verified before the draw, for each
        row of a second try, and for each row that may be the way back of the last hop:

        - Its barrier is finite and not negative.
        - Its path passes its reconstruction, starts at the current minimum and ends over
          0.05 A from it (`_no_exit`). A draw would execute that very path. Where a failed
          one landed does not count, unless settling the list gave the row that path.
        """
        barrier = float(active.table.at[idx, "energy_barrier"])
        if not is_barrier(barrier):
            return None, f"its barrier is {barrier:.4g} eV"
        path, _ = self._path(active, idx, before, reconstruct)
        if path is None:
            why = active.table.at[idx, "failed"]["message"]
            return None, f"its path does not link the current minimum to another one as predicted: {why}"  # fmt: skip
        return path, ""

    def refused_retries(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> dict[tuple[int, int, int], ErrorInfo]:
        """Say which rows of a second try are no exit (`_exit`) in the settled list.

        Any other one stays, also near the way back of the last hop, and counts like a row
        that was found at first. Return the reasons by atom, event and copy, and note
        them in the record.
        """
        rows = active.table
        if "retried" not in rows:
            return {}
        refused = {}
        for idx in rows.index[rows["retried"].notna()]:
            path, reason = self._exit(active, idx, before, reconstruct)
            if path is None:
                row = rows.loc[idx]
                kind = (
                    ErrorType.REFINEMENT_INVALID_MINIMA
                    if is_barrier(row["energy_barrier"])
                    else ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER
                )
                key = int(row["atom_index"]), int(row["num_reference_event"]), int(row["retried"])  # fmt: skip
                refused[key] = ErrorInfo(kind, reason)
        if refused:
            entry = next(r for r in self.rescued if r["kind"] == "retry")
            entry["found"] -= len(refused)
            entry["withdrawn"] = entry.get("withdrawn", []) + [
                dict(reference=ref, atom=atom, copy=copy, reason=error.message)
                for (atom, ref, copy), error in refused.items()
            ]
        return refused

    def drops_way_back(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> bool:
        """Whether the refined way back is in the settled list, but no longer undoes the hop.

        Settling can give a row another path or barrier. The list then has to be built
        again without that row, as its rate would stand for an exit that is still lost.
        """
        entry = next((r for r in self.rescued if r["kind"] == "way_back" and r["found"]), None)  # fmt: skip
        if entry is None:
            return False
        rows = active.table
        holds = "way_back" in self.review
        rescued = rows.get("rescued", pd.Series(False, index=rows.index))
        for idx in rows.index[rescued.eq(True)]:
            path, _ = self._exit(active, idx, before, reconstruct)
            barrier = float(rows.at[idx, "energy_barrier"])
            holds &= path is not None and self._undoes(path, barrier)[0]
        if not holds:
            entry.update(
                found=False, reason="it was no way back once the list was settled"
            )
        return not holds

    def _may_return(self, active: ActiveEventTable) -> set[int]:
        """Return the rows whose barrier is that of the way back of the last hop.

        There is none if that hop ended where it started. Another minimum within 0.05 A
        of this one would be as near to that start, so its path would count as a way back
        that does not exist.
        """
        if self.last_hop is None or self.hop_returned(self._before):
            return set()
        gaps = (active.table.energy_barrier.astype(float) - self.last_hop[2]).abs()
        return {int(i) for i in gaps.index[gaps <= RETURN_EV]}

    def _undoes(
        self, path: ReconstructionOutput, barrier: float
    ) -> tuple[bool, dict[str, float]]:
        """Whether an exit (`_exit`) undoes the last hop, and how far it is off."""
        assert self.last_hop is not None
        start, saddle, expected = self.last_hop
        apart = dict(
            saddle_max_A=self.fcc.gap(path.saddle_positions, saddle),
            product_max_A=self.fcc.gap(path.min2_positions, start),
        )
        undoes = (
            abs(barrier - expected) <= RETURN_EV
            and apart["saddle_max_A"] <= self._return_limit(start)
            and apart["product_max_A"] <= RETURN_A
        )
        return undoes, apart

    def _check_return(
        self, active: ActiveEventTable, before: np.ndarray, reconstruct: Callable
    ) -> None:
        """Warn if no exit undoes the last hop.

        Its way back leads through the same saddle, over the barrier that the two
        energies of the hop give. An atom that crosses the 9 A shell of an
        environment can hide that event. If the hop turned the interstitial on its
        site, as the labels of its atoms tell, the way back may stop elsewhere on
        that flat saddle, so the limit of the saddle alone is wider there. The share of a
        lost way back is that of the whole list with it, and is recorded. A slow row that
        is first seen to fail here is noted, as the list has to be settled again with it.
        """
        self.failed_late = False
        if self.last_hop is None:
            return
        start, _, barrier = self.last_hop
        rows = active.table
        gaps = (rows.energy_barrier - barrier).abs()
        seen = self._material(active)
        names = rows[["num_reference_event", "atom_index"]]
        for idx in sorted(self._may_return(active), key=lambda i: (gaps[i], *names.loc[i], i)):  # fmt: skip
            path, _ = self._exit(active, idx, before, reconstruct)
            if path is None:
                row = rows.loc[idx]
                if (
                    isinstance(row.get("failed"), dict)
                    and row["refined"] == "T"
                    and idx not in seen
                    and idx in self._origin
                ):
                    self._failing.add(self._origin[idx])
                    self.failed_late = True
                continue
            undoes, apart = self._undoes(path, float(rows.at[idx, "energy_barrier"]))
            if undoes:
                label = self._label(rows.loc[idx])
                turn = self.fcc.rotation(self.geometry, start)
                self.review["way_back"] = label | apart | dict(rotation=turn)
                return
        rate = self.data["k0_ps_inv"] * float(
            np.exp(-max(barrier, 0.0) / (KB * self.data["temperature_K"]))
        )
        # As much as refine_thr itself may leave out is no reason to hold a run
        share = rate / (float(rows.k.sum()) + rate)
        flagged = share > 1 - self.data["refine_thr"]
        self._warn("lost_return", rate, flagged, barrier_eV=float(barrier), share=share)

    def _close_saddles(
        self, active: ActiveEventTable, paths: dict[int, ReconstructionOutput]
    ) -> list[dict[str, Any]]:
        """Give each row of ``paths`` at most one earlier close saddle to the same end.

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
        """Warn of slower events near the vacancy that could not be placed.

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
        unplaced = [i for i in band if i not in dict(paths)]
        share = (lost + float(rows.k[unplaced].sum())) / (float(rows.k.sum()) + lost)
        doubt = share > 1 - self.data["refine_thr"]
        if doubt:  # these rows hold the list, so a larger total may not clear them
            self._failing |= {self._origin[i] for i in unplaced if i in self._origin}
        flagged = bool(duplicates) or doubt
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
        """Log the accepted draw without rejected rows, and the audit from before any draw."""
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
        self.last_event = event["reference"], event["atom"]
        if path.min1_etot is not None:
            reverse = event["barrier_eV"] + path.min1_etot - path.min2_etot
            self.last_hop = (before.copy(), path.saddle_positions, reverse)
        self.state, ids, geometry = self.fcc.assign(after)
        if self.state == "perfect":
            self._transition(
                ids, before, path.saddle_positions, after, event["refined"]
            )
        self.geometry, self._turns = geometry, {}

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
        row, report = active.table.loc[idx], self._describe(error)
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
        """Save the list, the minimum and the known frames of failed rows of a held step.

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
    """Count the placements of a step that gave no candidate."""
    return sum(failure["copies"] for failure in placements.get("failed", ()))
