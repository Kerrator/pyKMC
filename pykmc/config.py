"""Configuration models for PyKMC simulations.

This module defines Pydantic BaseModel classes to structure and validate
all input parameters required for running PyKMC simulations
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field, model_validator, ValidationError, field_validator
import configparser
import math
import shlex
import sys
from typing import Any, Literal


def parse_list(v: Any) -> Any:
    """Shared ``mode="before"`` step of the list-valued fields.

    ``"[a, b, c]"`` becomes ``["a", "b", "c"]`` (items stripped, empty items
    dropped) and ``"none"`` (any case) becomes ``None``. Pydantic then converts
    the items to the field's item type, e.g. ``"4"`` to ``4`` in a
    ``list[int]``. Any other value is returned unchanged, so each field decides
    what a string without brackets means.
    """
    if v is None or (isinstance(v, str) and v.strip().lower() == "none"):
        return None
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("[") and s.endswith("]"):
            return [x.strip() for x in s[1:-1].split(",") if x.strip()]
    return v


class ControlConfig(BaseModel):
    """Core simulation control parameters."""

    initial_config: str = Field(
        default=...,
        description="File path for the initial atomic structure. This file should be parseable by `ase.io.read()` and contain atom types, positions, simulation cell, and periodic boundary conditions.",
    )

    trajectory_output: Optional[str] = Field(
        default="./trajkmc.xyz",
        description="File path where the simulation trajectory will be saved. The file should be writable by `ase.io.write` using `append=True `",
    )

    reference_table_output: Optional[str] = Field(
        default="./reference_table.pickle",
        description="File path where the reference table will be store in pickle format.",
    )

    visited_environments_output: Optional[str] = Field(
        default="./visited_environments.pickle",
        description="File path where the list of atomic environments that have been explored will be sore in pickle format.",
    )

    reference_table: Optional[str] = Field(
        default=None,
        description="Path to a reference table generated from a previous simulation.",
    )

    visited_environments: Optional[str] = Field(
        default=None,
        description="Path to a list of visited environment generated from a previous simulation.",
    )

    restart_file: Optional[str] = Field(
        default=None, description="File with restart informations."
    )

    reconstruction: Optional[bool] = Field(
        default=True,
        description="If at each KMC step we reconstruct generic events.\n NOT WORKING",
    )

    cu_pair_run_id: Optional[int] = Field(
        default=None,
        ge=0,
        description="Record a run of one Frenkel pair in a full cubic fcc Cu cell under this number (see the Cu Frenkel pairs page). Writing the record changes no rate and no draw, but the key does more. If the list before the first draw of a step leaves more than 1 - refine_thr of its rate unrefined or, for added copies, not placed, slower events are refined as well, which can change rates and the draw. The key also makes refine_thr a share of the summed rate (see refine_thr). A drawn placement that fails is removed alone, and its catalogue event is not purged.",
    )
    cu_check_paths: bool = Field(
        default=False,
        description="With cu_pair_run_id, reconstruct before the first draw of each step every candidate below 0.16 eV, and of the others the refined ones except those among the slowest rows of the list, which together carry at most 1 - refine_thr of its rate. That exception does not hold for an added symmetry copy that fails, or for a candidate that failed earlier in the step while it had to be verified or when it was tried as the way back of the last hop. Flag repeated and unresolved paths among them, and missing translations of a distant pair (at least 18 Angstroms apart, six environment labels). Also look for the way back of the last hop, and flag the list if a missing one would carry more than 1 - refine_thr of the rate. Keep this on for runs to be collected: scripts/collect_cu_pairs.py lists a run made without it but gives no estimate from it.",
    )
    cu_check_rotations: bool = Field(
        default=False,
        description="With cu_check_paths, also check the exits from 0.16 eV up to but not including 0.35 eV: the on-site rotations of a distant pair (at least 18 Angstroms apart, six environment labels). Repeated paths in this range flag the list. Two paths can make the same signed rotation. Missing rotations and failed candidates in this range flag it if together they would carry more than 1 - refine_thr of the rate. For any other pair, warn of the events in this range that could not be placed at an atom.",
    )
    cu_unique_fast: bool = Field(
        default=False,
        description="With cu_check_paths, try to reduce the candidates below 0.16 eV of a distant pair (at least 18 Angstroms apart, six environment labels) to eight translations, if there are more than eight. All of them have to be refined and valid, all eight directions present, and the rows of each direction in one group in which every pair is a copy. Otherwise this rule removes none and flags the list. It removes no slower candidate, but the one it keeps for a direction can be at or above 0.16 eV. The final direction check of cu_check_paths flags a direction that is then missing below 0.16 eV. At any separation, also judge each placement that fails while the list is settled. It is removed if it repeats a path, every pair of its group agrees and another row is kept for the group, or if its saddle is measured to join two other minima on the ridge of a rotation that the list keeps. If two or more verified rows of the group are still listed once the rows that the engine dropped have been judged again, this step removes a repeat only with cu_unique_all. Without that key, a repeat whose further refinement gave a valid path can still take part in the attempt to reduce the list to eight translations, which can keep or remove it. A path to another minimum can come from its relaxation, a further refinement or a step of 0.01 Angstroms back along its ridge. The placement keeps that path only if it also passes the comparison with the other candidates. If all listed rows of an agreeing group failed, one of them stays with its measured path. Any other flags the list, which cu_hold then holds. One among the slowest candidates, which together carry at most 1 - refine_thr of the rate, skips this individual check, unless it is an added symmetry copy, or failed earlier in the step while it had to be verified or when it was tried as the way back of the last hop. One that skips it can still count toward others: below 0.16 eV it flags the list, and from 0.16 eV up to but not including 0.35 eV, for a distant pair with cu_check_rotations, its rate adds to that of the missing rotations, which flags the list above 1 - refine_thr.",
    )
    cu_unique_all: bool = Field(
        default=False,
        description="With cu_unique_fast, also remove copies from groups with two or more verified rows still listed once the rows that the engine dropped have been judged again, at any separation, if every pair of the group agrees. One listed row of each group stays. Without it such a group flags the list if two or more verified rows of it remain after the other rules.",
    )
    cu_hold: bool = Field(
        default=True,
        description="With cu_check_paths, end a run as `unresolved` before a draw from a flagged list. A drawn candidate that then fails its reconstruction ends the run too. If False, a flagged list is drawn from and stays flagged, and a failed draw is repeated as long as a candidate remains, without another check of the list. Without cu_check_paths this option has no effect.",
    )

    n_steps: int = Field(
        default=..., description="Total number of simulation steps to run.", gt=0
    )

    engine: Literal["lammps"] = Field(
        default=...,
        description="Which E/F Engine to use. Note : Only lammps is implemented.",
    )

    n_sessions: Optional[int] = Field(default=1, description="Number of Sessions")

    group_size: Optional[int] = Field(
        default=-1,
        description=(
            "Number of MPI worker ranks in the group communicator (replaces old global mode). "
            "-1 means all worker ranks."
        ),
    )

    engine_use_rank_0: Optional[bool] = Field(
        default=False, description="Deprecated : If use mpi rank 0 or not."
    )

    verbosity: Optional[int] = Field(
        default=1, description="Controls the level of detail in the simulation output."
    )

    seed: int = Field(
        default=0,
        ge=0,
        le=2**32 - 1,
        description=(
            "Seed of the random number generator (event selection, choice of the atoms "
            "searched, basin exit, and the pARTn zseed of each search and refinement). "
            "0 draws a random seed, which is written in the log so the run can be "
            "replayed. Repeating a run needs the same resolved seed, the same MPI "
            "layout (number of ranks, n_sessions, group_size) and the same commit, and rounding can still change the path. On a restart, 0 takes the saved seed and any other value replaces it. The seed has to be at most 2^32-1."
        ),
    )

    disp_thr: Optional[float] = Field(
        default=0.05,
        description="Angstroms. Atoms displaced by more than this between two KMC steps are counted as moved in the output file.",
    )

    refine_thr: Optional[float] = Field(
        default=0.9999,
        description="Fraction of the total rate that sets which reference events are refined on "
        "the current configuration. The total counts every placement. The cut is the largest "
        "rate of a single event below this fraction of the total, or k0 if there is none. "
        "An event is refined if its rate is at least exp(-0.1 eV / kBT) times the rate of the "
        "cut. If the prefactors are equal, that is a margin of 0.1 eV in barrier. If they "
        "differ, the rate decides, and an event with a lower barrier can be left out. "
        "The others keep the barrier of the reference event, and together they can carry more "
        "than the rest of the fraction. With cu_pair_run_id, the events are instead taken by "
        "decreasing rate, counting every placement, until they carry this fraction, and the "
        "cut is the rate of the last one, with the same factor.",
    )

    refine_all: bool = Field(
        default=False,
        description="Refine every placement of every event, whatever refine_thr. Slow. It is "
        "the reference to compare a refine_thr run with.",
    )

    basin: Optional[bool] = Field(default=False, description="Basin mode")

    recycle: Optional[bool] = Field(
        default=False,
        description="Recycle non-perturbed events from the previous KMC step instead of refining them again. Requires an [EventRecycling] section.",
    )

    bias: Optional[bool] = Field(
        default=False,
        description="Enable event selection bias. Requires a [Bias] section.",
    )

    max_physical_time: Optional[float] = Field(
        default=None,
        description="Maximum physical (simulated) time in ps. If set, the simulation stops once this value is reached. Defaults to None (no time limit).",
    )


class AtomicEnvironmentConfig(BaseModel):
    """Atomic environments parameters."""

    style: Literal[
        "cna",
        "graph",
        "cna/graph",
        "diamond/graph",
        "coordination",
        "coordination/graph",
    ] = Field(
        ...,
        description="Method used to characterize and assign an ID to an atom's local atomic environment. "
        "'coordination' classifies atoms based on nearest-neighbor count against a threshold. "
        "'coordination/graph' first filters by coordination, then computes graph IDs for non-crystal atoms.",
    )

    rnei: float = Field(
        ...,
        description="Radius cutoff (in Angstrom) for defining the first nearest neighbors of an atom. Atoms within this distance are considered direct neighbors.",
    )

    rcut: Optional[float] = Field(
        default=None,
        description="Radius cutoff (in Angstrom) for defining the local atomic environment.",
    )

    neighbors_add: Optional[int] = Field(
        default=0,
        description="When `style` is 'cna/graph', specifies the N-th shell of neighbors whose graph IDs should also be computed.",
    )

    coordination_threshold: Optional[int] = Field(
        default=None,
        description="When style is 'coordination' or 'coordination/graph', atoms with fewer neighbors "
        "(within rnei) than this value are classified as 'noncrystal'. Atoms with this many or more "
        "neighbors are classified as 'crystal'. Required when style is 'coordination' or 'coordination/graph'.",
    )

    @model_validator(mode="after")
    def validate_coordination_threshold(self) -> "AtomicEnvironmentConfig":
        """Ensure coordination_threshold is set when the style requires it."""
        if (
            self.style in ("coordination", "coordination/graph")
            and self.coordination_threshold is None
        ):
            raise ValueError(
                "coordination_threshold is required when style is '{}'. "
                "Set it in the [AtomicEnvironment] section of your INI file.".format(
                    self.style
                )
            )
        return self

    atom_coloring_mode: Literal["grey", "full"] = Field(
        default="full",
        description="Controls whether element types are used in environment matching. "
        "Defaults to 'full' (species-resolved). "
        "'grey': all atoms treated identically (grey alloy approximation). "
        "'full': element types used in graph hashing, PSR matching, and symmetry detection.",
    )


class EventSearchConfig(BaseModel):
    """Event search parameters."""

    style: Literal["partn", "dimer", "py_artn"] = Field(
        ...,
        description="Method used to find events: 'partn', 'dimer' (requires both a "
        "[Dimer] and a [pARTn] section), or 'py_artn' (Python ARTn, using the "
        "[pARTn] parameters and [Control] seed; neigen other than 1 is logged as "
        "ignored for searches). `refine_style` chooses the refiner "
        "for every search style.",
    )
    refine_style: Literal["partn", "py_artn"] = Field(
        default="partn",
        description="Event refiner for any search style. Defaults to 'py_artn' with "
        "a whole-defect volume, or when the active volume is enabled and the "
        "search instance requests a Kokkos GPU and can minimize under KOKKOS "
        "([Lammps] min_style = cg with -sf kk), "
        "and to 'partn' otherwise. Both use the [pARTn] r_* parameters. Python ARTn "
        "stops at the saddle and seeds its first attempt with the refinement's seed "
        "drawn from the step's generator ([Control] seed), and each retry with the "
        "next integer. It ignores r_neigen values other than 1 and logs them.",
    )
    nsearch: int = Field(
        ...,
        description="Number of event searches to perform per unique atomic environment.",
    )
    search_budget: Literal["legacy", "scaled"] = Field(
        default="legacy",
        description="With 'legacy', draw nsearch sites per new environment. "
        "With 'scaled', keep those requests and seeds, then supplement physical "
        "defect components containing eligible new sites. Requires an enabled "
        "defect volume, C_ref and B_max.",
    )
    C_ref: Optional[int] = Field(
        default=None,
        gt=0,
        description="Reference number of defect centres for the scaled budget. "
        "For a component of C centres the target is "
        "ceil(sqrt(nsearch**2 * max(C, C_ref) / C_ref)), never below nsearch before the cap.",
    )
    B_max: Optional[int] = Field(
        default=None,
        gt=0,
        description="Cap on the scaled target per physical component. Legacy "
        "searches are always retained, even when their count exceeds this cap.",
    )
    emax_event: float = Field(
        default=5.0,
        description="Maximum energy barrier (in eV) for an event to be added to the reference table.",
    )
    emin_event: float = Field(
        default=0.0,
        description="Minimum energy forward and backward barrier (in eV) for an event to be added to the reference table.",
    )
    backward_emin_event: float = Field(
        default=0.0,
        description="To be used with `energy_assymetry`.",
    )
    energy_asymmetry: int = Field(
        default=5,
        description="Prevent highly asymmetric event to be added to the reference table."
        "The con",
    )
    self_reverse_energy_thr: float = Field(
        default=0.25,
        description="An event with the same atomic environment ID at both ends is stored as its own backward event (one row) only if its forward and backward barriers differ by less than this value (in eV). Otherwise its backward event is stored as a second row.",
    )
    refined_minimum_delr_thr: float = Field(
        default=0.1,
        description="Refinement is accepted only if the central atom moves less than this distance between the current position and the refined minimum.",
    )
    refined_energy_thr: float = Field(
        default=0.05,
        description="Maximumallowed difference (in eV) between a reference event's initial barrier energy and its refined barrier energy.",
    )

    delr_thr: float = Field(
        default=0.5,
        description="delr threshold between one minima and the intial configuration to consider the event valid.",
    )

    active_volume: bool = Field(
        default=False,
        description="Run event searches and refinements in a sphere around the "
        "central atom. Requires `rmov` and `rbuff` unless `defect_volume_mode` overrides it.",
    )

    rmov: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Active volume: radius (in Angstrom) of the movable atoms around the central atom. "
        "Also the default defect volume radius, and the sphere radius for a site that is not one of a defect's centres.",
    )

    rbuff: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Active volume: thickness (in Angstrom) of the fixed buffer around the movable atoms. "
        "The active volume radius is `rmov + rbuff`. Only used for a per-atom active "
        "volume with `defect_volume_mode = off`.",
    )

    defect_volume_mode: Literal["off", "union", "centred", "shaped"] = Field(
        default="off",
        description="Share a fixed movable set for Python ARTn or a local Dimer search "
        "and Python ARTn refinement. Use 'union' for balls around sites labelled "
        "noncrystalline before `neighbors_add`, "
        "'centred' for a circumscribing sphere, or 'shaped' for a PCA disc or capsule. "
        "An ambiguous fit falls back to 'union'. Enabled modes override `active_volume` "
        "and require exact CPU LAMMPS EAM forces. Dimer searches require "
        "`[Dimer] local_system = True`.",
    )
    defect_volume_radius: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Outward offset in Angstrom from the fitted defect or sites. Defaults to "
        "`rmov`. If only this radius is given it also sets the per-atom fallback "
        "outside defect components. Launch settings remain independent.",
    )
    defect_volume_margin: float = Field(
        default=4.0,
        ge=0,
        allow_inf_nan=False,
        description="Allowed excursion in Angstrom beyond the movable boundary. "
        "The retained shell extends two force cutoffs beyond this margin.",
    )

    py_artn_forces: Optional[Literal["full", "av"]] = Field(
        default=None,
        description="With a whole-defect volume, 'full' keeps the selected "
        "movable set and evaluates full-cell forces. 'av' or omission selects "
        "the fixed-shell crop when useful. With a per-atom active volume, "
        "'full' uses the full system with atoms beyond "
        "`rmov` held fixed. 'av' uses pARTn's active volume, which contains the "
        "atoms within `rmov + rbuff` and applies zero force to the buffer beyond `rmov`. "
        "When omitted (None), both use 'av' on a Kokkos GPU search instance that "
        "can minimize under KOKKOS ([Lammps] min_style = cg with -sf kk) and "
        "'full' otherwise. 'av' needs an orthogonal cell with its edges along "
        "x, y and z in this per-atom mode.",
    )

    py_artn_hold_buffer: bool = Field(
        default=False,
        description="Whole-defect modes always hold the shell fixed. With Python ARTn on a per-atom "
        "active volume (`py_artn_forces = av`), keep the buffer "
        "(beyond `rmov`) out of the atoms the search moves, as pARTn's own buffer is with if_pos = 0. "
        "False moves it as pARTn's fix artn does: the random first Lanczos vector and the eigenvector "
        "pushes then displace buffer atoms that no force moves back, which can shift the start, saddle "
        "and minima together. Searches and refinements; no effect on the full force region.",
    )

    py_artn_force_backend: Literal["lammps", "rust"] = Field(
        default="lammps",
        description="Where Python ARTn searches and refinements get their forces: "
        "'lammps' (the default) or 'rust', an EAM evaluator in pyKMC (one force "
        "worker by default; the optional environment variable "
        "PYKMC_RUST_EAM_THREADS sets 1 to 1024) that must be built at install time "
        "with PYKMC_BUILD_RUST_EAM=1 (user guide, 'Python ARTn forces from Rust'). "
        "'rust' supplies forces only to the Python ARTn stages: searches with "
        "`style = py_artn` and refinements with `refine_style = py_artn`, on the "
        "full system including the refinement's minimum energy. With "
        "`refine_style = partn`, the default, refinement stays on pARTn and LAMMPS; "
        "the default is `refine_style = py_artn` instead, so refinement gets Rust "
        "forces too, when the active volume is enabled on a Kokkos GPU search "
        "instance that can minimize under KOKKOS. The refinement's pre-relaxation, "
        "the initial minimization and event execution stay on LAMMPS. It needs "
        "`style` or `refine_style` = py_artn, `pair_style eam/alloy` with one "
        "`pair_coeff * * <file> <elements>` naming every species in alphabetical "
        "order (each type takes its element's tables and mass from the file, as "
        "LAMMPS maps them), or `pair_style eam/fs` with one species and one "
        "`pair_coeff * * <file> <element>`, a fully periodic orthorhombic "
        "cell with the potential cutoff plus 0.5 A under half its shortest edge, "
        "and one MPI rank per session. With `py_artn_forces = av` the active "
        "volume, its pre-relaxation and the refinement's minimum energy (E_init) "
        "stay on LAMMPS.",
    )

    py_artn_force_predictor: Literal["exact", "reuse", "chemgp"] = Field(
        default="exact",
        description="Whether Python ARTn's perpendicular relaxation may use a "
        "predicted force in place of some exact force calls: 'exact' (the "
        "default) never does; 'reuse' returns the last exact force again; "
        "'chemgp' predicts with a Gaussian process (ChemGP) fitted to the last "
        "three exact energies and forces, and needs the ChemGP library built at "
        "install time with PYKMC_BUILD_CHEMGP=1 (user guide, 'Predicted forces "
        "in Python ARTn'). The start, the pushes, every Lanczos probe, every "
        "uphill move, the relaxations to the minima and every relaxation exit "
        "stay exact, so saddles and barriers come from exact forces; a single "
        "search may still reach another event. It needs "
        "`py_artn_force_backend = rust`; 'chemgp' is refused with `py_artn_forces = "
        "av`.",
    )

    @model_validator(mode="after")
    def check_search_budget(self) -> "EventSearchConfig":
        """Scale only on physical components with explicit calibration."""
        if self.search_budget == "scaled":
            if self.C_ref is None or self.B_max is None:
                raise ValueError("search_budget = scaled requires C_ref and B_max")
            if self.defect_volume_mode == "off":
                raise ValueError(
                    "search_budget = scaled requires an enabled defect_volume_mode"
                )
        return self

    @model_validator(mode="after")
    def check_active_volume_radii(self) -> "EventSearchConfig":
        """Check the radii required by the selected volume."""
        if self.defect_volume_mode != "off":
            if self.rmov is None and self.defect_volume_radius is None:
                raise ValueError(
                    "An enabled defect_volume_mode needs defect_volume_radius or rmov"
                )
            if self.rmov is not None and not math.isfinite(self.rmov):
                raise ValueError("An enabled defect_volume_mode needs finite rmov")
        elif self.active_volume:
            missing = [
                name for name in ("rmov", "rbuff") if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    "[EventSearch] active_volume = True requires "
                    f"{' and '.join(missing)}."
                )
        return self


# [Dimer] keys removed with the dimer's old crop path, refused by name (unknown keys
# are otherwise ignored).
_REMOVED_DIMER_KEYS = {
    "eam_force_crop": "[Dimer] eam_force_crop is no longer supported: use "
    "local_system = True, which runs each search on the movable atoms and two force "
    "cutoffs around them; delete the key.",
}


class DimerConfig(BaseModel):
    """Dimer parameters, used when `[EventSearch] style = dimer`.

    The dimer moves the selected defect volume, a sphere of radius `rmov` when
    `[EventSearch] active_volume = True`, or the whole system. Atoms in
    `[frozen_atoms]` never move. The refiner reads the `[pARTn]` section.
    """

    start: Literal["local", "region"] = Field(
        default="local",
        description="How the starting direction is drawn: 'local' on the movable atoms "
        "within `start_radius` of the central atom, 'region' on all movable atoms.",
    )
    start_radius: Optional[float] = Field(
        default=None,
        gt=0,
        description="Radius (in Angstrom) of the 'local' start, around the central atom. "
        "Required when `start = local`.",
    )
    convergence: Literal["max_component", "norm"] = Field(
        default="max_component",
        description="Force measure for convergence, over the movable atoms: "
        "'max_component', the largest absolute force component (as pARTn's `forc_thr`), "
        "or 'norm', the 3N norm of the force.",
    )
    force_tolerance: float = Field(
        default=1e-3,
        gt=0,
        description="Convergence threshold (in eV/Angstrom) on that measure, for the "
        "saddle and for both minima. A saddle also needs a negative curvature, unless "
        "`seakmc_acceptance` is set.",
    )
    separation: float = Field(
        default=0.005,
        gt=0,
        description="Distance (in Angstrom) from the dimer centre to the evaluated image.",
    )
    trial_step: float = Field(
        default=0.015,
        gt=0,
        description="Trial translation step (in Angstrom). Must be smaller than `max_step`.",
    )
    max_step: float = Field(
        default=0.05,
        gt=0,
        description="Largest translation step (in Angstrom).",
    )
    step_decay: Literal["fixed", "staircase", "exponential"] = Field(
        default="fixed",
        description="SEAKMC DecayStyle for nonnegative curvature. Use 'fixed' for constant "
        "steps, 'staircase' to decrease them every decay_steps, or 'exponential' "
        "to decrease them at every translation.",
    )
    decay_steps: int = Field(
        default=20, gt=0, description="Translation steps per decay period."
    )
    decay_rate: float = Field(
        default=0.71,
        gt=0,
        le=1,
        description="Step-size multiplier per decay period.",
    )
    min_trial_step: float = Field(
        default=0.003,
        gt=0,
        allow_inf_nan=False,
        description="Trial-step floor (in Angstrom) added to the decaying trial step. "
        "The maximum-step floor has the same maximum-to-trial ratio.",
    )
    perpendicular_relaxation: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        description="SEAKMC PerpRelax4posDC. For positive curvature, multiply the "
        "trial-point force perpendicular to the dimer by this coefficient (Angstrom²/eV) "
        "and add that displacement after the secant step, capped in the full movable space.",
    )
    trans_horizon: bool = Field(
        default=False,
        description="Enable SEAKMC's translation horizon. After the dimer leaves its "
        "initial basin, it can move along the force perpendicular to its mode when "
        "rotational curvature becomes positive again.",
    )
    horizon_energy: float = Field(
        default=0.1,
        allow_inf_nan=False,
        description="Minimum energy above the initial state (eV) at the final rotation "
        "image for the translation horizon to activate.",
    )
    seakmc_acceptance: bool = Field(
        default=False,
        description="Accept the converged dimer centre as the saddle as SEAKMC does: no "
        "final rotation, no curvature test and no saddle order check. Use it to compare "
        "with SEAKMC; the default checks reject higher-order and unverified saddles.",
    )
    order_max_iterations: int = Field(
        default=40,
        gt=0,
        description="Iterations (one force call each) the saddle order check may take to "
        "show that the converged saddle has no second negative curvature. A saddle whose "
        "check does not settle within them is rejected as `saddle_order_unverified`. The "
        "check stops once it settles, so a larger value costs calls only where needed. "
        "Large active volumes need more: the Fe interstitial loop settles in 39 to 98 "
        "iterations, and its inputs set 150. Ignored with `seakmc_acceptance`.",
    )
    measured_curvature: bool = Field(
        default=False,
        description="Translate with the curvature measured before the last rotation of "
        "each step, as SEAKMC does, instead of the value fitted along the new direction. "
        "Use it to follow SEAKMC's search path.",
    )
    negative_curvature_step: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="SEAKMC Stepsize4negDC. At negative curvature use this maximum step "
        "(in Angstrom) and scale the trial step in the original ratio. Omit to use the "
        "original trial and maximum steps in this stage.",
    )
    dav: bool = Field(
        default=True,
        description="Dynamic active volume (SEAKMC, Liang and Xu 2023): while the dimer climbs "
        "out of the basin, its direction is weighted atom by atom towards the atoms that move "
        "most. It never adds or removes atoms, and it is separate from "
        "`[EventSearch] active_volume`.",
    )
    angle_check: bool = Field(
        default=False,
        description="Stop a dimer search whose displacement points towards a "
        "saddle already found from the same state and movable atom set.",
    )
    angle_cut: float = Field(
        default=2.0,
        gt=0,
        le=180,
        description="Strict angular threshold in degrees for the dimer angle check.",
    )
    angle_check_steps: int = Field(
        default=50,
        ge=1,
        description="Check the displacement on each multiple of this many translations "
        "after the initial convergence delay. The Fe loop uses 20.",
    )
    dav_ras_ratio: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="With DAV enabled, also weight the direction by initial distance rank "
        "in the active volume (SEAKMC LOGVNRAS). The value sets the midpoint of the "
        "rank sigmoid, measured from the outermost atom toward the centre. Omit for "
        "ordinary LOGN weighting. The Fe loop benchmark uses 0.3.",
    )
    reuse_neighbor_list: bool = Field(
        default=True,
        description="Reuse the LAMMPS neighbor list between dimer force evaluations. "
        "Supported for the eam/alloy, eam/fs, mtp, mtp/small and sw pair styles and their "
        "KOKKOS (/kk) variants. With another pair style the default is off, and "
        "setting `True` is an error.",
    )
    local_system: bool = Field(
        default=False,
        description="Run on movable atoms and a fixed shell extending two force "
        "cutoffs beyond the allowed excursion, cut once per search or per volume "
        "with `angle_check`. In whole-defect modes, use the shared "
        "defect surface and `defect_volume_margin`. Crossing the excursion boundary "
        "ends the search with `left_active_volume`. Search energies are relative "
        "to the starting minimum. Supported for native eam/alloy and eam/fs.",
    )
    force_backend: Literal["lammps", "rust"] = Field(
        default="lammps",
        description="Where the dimer's force calls go: 'lammps' (the default) or "
        "'rust', the EAM evaluator of `[EventSearch] py_artn_force_backend`, built at "
        "install time with PYKMC_BUILD_RUST_EAM=1, on the same atoms (the local system "
        "with `local_system`, else the full cell with the frozen atoms as its fixed "
        "background). LAMMPS stays the fallback: where the library is not built, the "
        "pair style is not `eam/alloy` or single-element `eam/fs`, or the cell is not "
        "fully periodic and orthorhombic, the search runs on LAMMPS and a warning says "
        "why. On the first configuration of each state a worker sees, one LAMMPS call "
        "checks Rust's energy and forces; if they differ, that state's searches on the "
        "worker run on LAMMPS. The LAMMPS-side checks of `local_system` and "
        "`reuse_neighbor_list` still apply.",
    )
    local_system_margin: float = Field(
        default=0.5,
        gt=0,
        allow_inf_nan=False,
        description="With `local_system`, how far (in Angstrom) a movable atom may move "
        "beyond the movable atoms' starting radius around the central atom before the "
        "search ends with `left_active_volume`. The local system's fixed shell is "
        "widened by the same amount. Whole-defect modes use `defect_volume_margin` "
        "even for a per-site fallback.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_removed_keys(cls, data: Any) -> Any:
        """Refuse the keys removed with the dimer's old crop path."""
        if not isinstance(data, dict):
            return data
        for key, text in _REMOVED_DIMER_KEYS.items():
            if key in data:
                raise ValueError(text)
        return data

    @model_validator(mode="after")
    def check_start_and_steps(self) -> "DimerConfig":
        """Require `start_radius` for the 'local' start, and `trial_step` < `max_step`."""
        if self.start == "local" and self.start_radius is None:
            raise ValueError("start_radius is required when start is 'local'")
        if not self.trial_step < self.max_step:
            raise ValueError("trial_step must be smaller than max_step")
        return self


class PartnConfig(BaseModel):
    """pARTn parameters."""

    # Control
    fire_mode: Literal["fire", "fire/artn", "next_displ"] = Field(
        default="fire",
        description="Native pARTn only. What drives searches and refinements. `fire` is the standard LAMMPS minimizer. `fire/artn` is pARTn's single-evaluation variant and needs a plugin that has it. `next_displ` (experimental) steps pARTn's own FIRE with LAMMPS forces. It needs movable atoms of one mass, and ignores `dmax` and `r_dmax`.",
    )
    neighbor_skin: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Native pARTn only. Verlet skin (Angstroms) of the LAMMPS instances. Unset keeps the engine's own value.",
    )
    verbosity: int = Field(default=2, description="pARTn verbosity")

    delr_thr: float = Field(
        default=0.1,
        description="Threshold at which an atom is considered to have moved. This threshold affects the npart parameter in the artn.out output.",
    )

    # Exploration
    # Initial push
    push_mode: Literal["list", "rad"] = Field(
        default="rad",
        description="Determines how the initial atomic displacement (push) is generated around the central atom "
        "of the currently explored environment:\n"
        "- **'list'**: The push is applied *only* to the central atom.\n"
        "- **'rad'**: The push is applied to *all atoms* within a specified radial distance (`push_dist_thr`) "
        "from the central atom.",
    )

    push_dist_thr: float = Field(
        default=1.0,
        description="If `push_mode` is **'rad'**, this defines the radial cutoff (in Angstrom) from the central atom "
        "within which all atoms receive an initial displacement.",
    )

    push_step_size: float = Field(
        default=0.4,
        description="Maximum size of a component in the initial displacement vector.",
    )

    ninit: int = Field(
        default=2,
        description="Specify the minimal number of pushes with the initial push vector.",
    )

    # Lanczos
    lanczos_min_size: int = Field(
        default=10,
        description="Enforce Lanczos to always do at least this number of iterations.",
    )

    lanczos_max_size: int = Field(
        default=20, description="Maximum number of Lanczos iterations."
    )

    lanczos_disp: float = Field(
        default=0.0005,
        description="Scaling factor for displacement during the Lanczos algorithm",
    )

    lanczos_eval_conv_thr: float = Field(
        default=0.001,
        description="Threshold for convergence of eigenvalue in Lanczos. Once convergence is reached, the Lanczos scheme exits.",
    )

    # Eigenvector push
    eigval_thr: float = Field(
        default=-0.01,
        description="Threshold for eigenvalue, which determines when to start following the eigenvector",
    )

    eigen_step_size: float = Field(
        default=0.2,
        description="The limit to the maximum size of the displacement with eigenvector.",
    )

    nsmooth: int = Field(
        default=3,
        description="Number of smoothing steps from initial displacement to eigenvector.",
    )

    neigen: int = Field(
        default=1,
        description="Number of pushes along the eignevector before starting a perpendicular relax.",
    )

    alpha_mix_cr: float = Field(
        default=0.2,
        description="This is the mixing coefficient used to create the push vector when the system enters into a convex region, i.e. when the negative curvature is lost. ",
        ge=0.0,
        le=1.0,
    )

    nnewchance: int = Field(
        default=0,
        description="Number of times a research is allowed to cross a convex region (without counting the starting convex region).",
    )

    # Perpendicular relaxation
    nperp: Optional[int] = Field(
        default=3, description="Control the perpendicular relaxation."
    )
    nperp_limitation: Optional[list[int]] = Field(
        default=[4, 8, 12, 16, -1],
        description="Limit of perpendicular relaxation steps for each ARTn step. More ARTn goes far from the basin more perpendicular relaxation are needed. This option allows the user to customize the number of perp relax. The value -1 means no limitation and -2 represent NULL.",
    )
    # Convergence
    forc_thr: float = Field(
        default=0.001,
        description="The configuration has converged to either a saddle point, or a minimum, when the sum of the parallel and perpendicular components of the atomic forces is lower than this value.",
    )

    convergence_property: Literal["maxval", "norm"] = Field(
        default="maxval",
        description="Specify how to test convergence of the forces. 'maxval': the convergence will be tested by MAXVAL( ABS( force ) ); 'norm' the convergence will be tested by NORM2( force ).",
    )

    nevalf_max: int = Field(
        default=9999,
        description="Stop an artn search before end when the number of force evaluations by the force engine is greater to nevalf_max",
    )

    # Final push

    push_over: float = Field(
        default=1.0,
        description="Factor that scales the displacement vector used to push the system from the saddle point towards a local energy minimum. "
        "\n"
        "$$ \\text{displacement} = \\text{push_factor} \\times v_0 \\times \\text{eigen_step_size} \\times \\text{push_over} \\times 0.8 $$"
        "\n",
    )

    # Lammps
    dmax: float = Field(
        default=6.0,
        description="dmax parameter used in fix ID all artn dmax value lammps command. should be higher than push_step_size.",
    )

    # Python ARTn only
    fire_step_scale: float = Field(
        default=1.0,
        gt=0,
        description="Python ARTn searches only: factor on FIRE's step per unit force (dt0^2/m) in the "
        "perpendicular relaxation and the relaxation to the minima. 1 is LAMMPS FIRE as pARTn's fix runs it; "
        "pARTn's own FIRE (next_displ) is about 52 for Fe. pARTn searches and refinements ignore it.",
    )

    #################
    # Refinement part#
    #################

    r_nevalf_max: int = Field(
        default=300,
        description="Stop an artn refinement before end when the number of force evaluations by the force engine is greater to nevalf_max.",
    )

    # Max single refinement attempt
    r_max_attempts: int = Field(
        default=5,
        description="When adjusting the saddle energy and positions, in some rare cases partn has trouble finding the saddle point and goes back to the minium."
        "In that case, we do another attempt with a different seed.",
    )

    r_delr_sad_thr: float = Field(
        default=0.4,
        description="Acceptance threshold (in Angstrom) for a refined saddle point. "
        "A refinement run starts from the expected saddle position, and artn delr_sad "
        "measures how far the converged saddle has moved from that starting "
        "configuration. If delr_sad is strictly below this threshold "
        "(delr_sad < r_delr_sad_thr), the refined saddle stayed close to the expected "
        "saddle and is accepted; otherwise (e.g. the search fell back to the minimum), "
        "a new attempt is made, up to r_max_attempts.",
    )

    r_delr_sad_max_thr: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Upper bound (in Angstrom, finite) on the distance of any one atom "
        "from its starting position in a refined saddle point: a refinement is refused "
        "if one atom is this far away or farther. It applies on top of r_delr_sad_thr, "
        "which limits the norm over all atoms. Many small shifts add up in that norm, "
        "so a strained cell can need a larger r_delr_sad_thr, and this limit then still "
        "refuses a saddle with one large shift. It bounds displacements only: another "
        "saddle within both limits passes. None (default) sets no such limit. Native "
        "pARTn refinement only.",
    )

    # Initial_push
    r_push_mode: Literal["list", "rad"] = Field(
        default="list",
        description="Determines how the initial atomic displacement (push) is generated around the central atom "
        "of the currently explored environment:\n"
        "- **'list'**: The push is applied *only* to the central atom.\n"
        "- **'rad'**: The push is applied to *all atoms* within a specified radial distance (`r_push_dist_thr`) "
        "from the central atom.",
    )

    r_push_dist_thr: float = Field(
        default=1.0,
        description="If `r_push_mode` is **'rad'**, this defines the radial cutoff (in Angstrom) from the central atom "
        "within which all atoms receive an initial displacement.",
    )

    r_push_step_size: float = Field(
        default=0.0001,
        description="Maximum size of a component in the initial displacement vector.",
    )

    r_ninit: int = Field(
        default=0,
        description="Refinement: Specify the minimal number of pushes with the initial push vector.",
    )

    # Lanczos
    r_lanczos_min_size: int = Field(
        default=20,
        description="Refinement: Enforce Lanczos to always do at least this number of iterations.",
    )

    r_lanczos_max_size: int = Field(
        default=50, description="Refinement: Maximum number of Lanczos iterations."
    )

    r_lanczos_disp: float = Field(
        default=0.0005,
        description="Refinement: Scaling factor for displacement during the Lanczos algorithm",
    )

    r_lanczos_eval_conv_thr: float = Field(
        default=0.001,
        description="Threshold for convergence of eigenvalue in Lanczos. Once convergence is reached, the Lanczos scheme exits.",
    )

    # Eigenvector push
    r_eigval_thr: float = Field(
        default=-0.01,
        description="Refinement: threshold for eigenvalue, which determines when to start following the eigenvector",
    )

    r_eigen_step_size: float = Field(
        default=0.005,
        description="Refinement: The limit to the maximum size of the displacement with eigenvector.",
    )

    r_nsmooth: int = Field(
        default=0,
        description="Refinement: Number of smoothing steps from initial displacement to eigenvector.",
    )

    r_neigen: int = Field(
        default=1,
        description="Refinement: Number of pushes along the eignevector before starting a perpendicular relax.",
    )

    r_alpha_mix_cr: float = Field(
        default=0.2,
        description="Refinement: This is the mixing coefficient used to create the push vector when the system enters into a convex region, i.e. when the negative curvature is lost. ",
        ge=0.0,
        le=1.0,
    )

    r_nnewchance: int = Field(
        default=0,
        description="Refinement: Number of times a research is allowed to cross a convex region (without counting the starting convex region).",
    )

    # Perpendicular relaxation
    r_nperp: Optional[int] = Field(
        default=3, description="Refinement: Control the perpendicular relaxation."
    )
    r_nperp_limitation: Optional[list[int]] = Field(
        default=[100],
        description="Refinement: Limit of perpendicular relaxation steps for each ARTn step. More ARTn goes far from the basin more perpendicular relaxation are needed. This option allows the user to customize the number of perp relax. The value -1 means no limitation and -2 represent NULL.",
    )

    # Convergence
    r_forc_thr: float = Field(
        default=0.001,
        description="Refinement: The configuration has converged to either a saddle point, or a minimum, when the sum of the parallel and perpendicular components of the atomic forces is lower than this value.",
    )

    # Lammps
    r_dmax: float = Field(
        default=1.0,
        description="Refinement: dmax parameter used in fix ID all artn dmax value lammps command. should be higher than push_step_size.",
    )

    # To deal with nperp None if only using nperp_limitation :
    @field_validator("nperp", "r_nperp", mode="before")
    @classmethod
    def parse_optional_int(cls, v: Any) -> Any:
        """Parse ``None`` or ``"none"`` as None."""
        if v is None or (isinstance(v, str) and v.strip().lower() == "none"):
            return None
        return v

    # To deal with list
    @field_validator("nperp_limitation", "r_nperp_limitation", mode="before")
    @classmethod
    def parse_list_of_ints(cls, v: Any) -> Any:
        """Parse a list of integers, with or without brackets."""
        v = parse_list(v)
        if isinstance(v, str):  # also accepted without brackets: 4, 8, -1
            v = [x.strip() for x in v.strip("[]").split(",") if x.strip()]
        return v


# [RateConstant] keys of earlier HTST branches, refused by name (unknown keys are
# otherwise ignored).
_REMOVED_RATECONSTANT_KEYS = {
    "premin": "HTST: [RateConstant] premin is no longer supported: "
    "pre-minimisation was removed and Hessians use the geometries the search "
    "returns; delete the key.",
    "nu0_zone_radius": "HTST: [RateConstant] nu0_zone_radius is no longer supported: "
    "the frozen shell around rmov is two force cutoffs read from LAMMPS "
    "(rbuff overrides it); delete the key.",
    "require_one_negative_mode": "HTST: [RateConstant] require_one_negative_mode is "
    "no longer supported: exactly one negative saddle mode is always required; "
    "delete the key.",
    "nu0_min_THz": "HTST: [RateConstant] nu0_min_THz is no longer supported: "
    "there is no nu0 acceptance window; a nu0 outside 0.1-1000 THz is used and "
    "logged; delete the key.",
    "nu0_max_THz": "HTST: [RateConstant] nu0_max_THz is no longer supported: "
    "there is no nu0 acceptance window; a nu0 outside 0.1-1000 THz is used and "
    "logged; delete the key.",
    "free_radius": "HTST: [RateConstant] free_radius is now rmov; rename the key.",
    "shell_width": "HTST: [RateConstant] shell_width is now rbuff; rename the key.",
}


class RateConstantConfig(BaseModel):
    """Rate constant computation parameters."""

    style: Literal["constant", "htst"] = Field(
        default=...,
        description="Method used to compute the prefactor of the rate constant. "
        "'constant': k = k0 exp(-dE/(kb T)). "
        "'htst' (experimental, off unless selected): k = nu0 exp(-dE/(kb T)) "
        "with a harmonic (Vineyard) nu0 per "
        "reference event from LAMMPS dynamical_matrix (needs the PHONON package); "
        "a reference event without a nu0 uses k0. See the HTST prefactors page.",
    )
    k0: float = Field(
        default=1.0,
        description="When `style` is set to **'constant'**, this value is used directly as the pre-exponential factor ($k_0$) "
        "\n"
        "$$ k = k_{0} \\exp\\left(-\\frac{\\Delta E}{k_{b}T}\\right) $$"
        "\n"
        "Under 'htst', k0 (ps^-1) is the prefactor of every reference event whose "
        "nu0 could not be computed; values above 1000 ps^-1 are refused.",
    )
    T: float = Field(
        default=300,
        description="Temperature (in Kelvin) used for computing rate constants.",
    )
    rmov: float = Field(
        default=8.0,
        gt=0.0,
        allow_inf_nan=False,
        description="'htst': radius (Angstrom) of the sphere of displaced atoms around "
        "the moving atom's saddle position. It is separate from [EventSearch] rmov: "
        "the Hessian region is the same with or without the active volume. "
        "Converge it on the events of your system before a long run.",
    )
    rbuff: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description="'htst': thickness (Angstrom) of the frozen shell kept around "
        "the displaced sphere (separate from [EventSearch] rbuff); atoms beyond are "
        "left out. Default: two force cutoffs read from LAMMPS at startup.",
    )
    hessian_dir: Optional[str] = Field(
        default=None,
        description="'htst': directory for the Hessian scratch files (pykmc_htst_*, "
        "each deleted after its event). Default: the system temp directory (honours "
        "$TMPDIR). A relative path is taken from the run directory. Created if missing.",
    )
    fd_step: float = Field(
        default=0.01,
        gt=0.0,
        allow_inf_nan=False,
        description="'htst': finite-difference displacement (Angstrom) for "
        "dynamical_matrix. Do not go below 0.01 with tabulated EAM potentials.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_removed_keys(cls, data: Any) -> Any:
        """Refuse the keys and the style removed with the earlier HTST branches."""
        if not isinstance(data, dict):
            return data
        for key, text in _REMOVED_RATECONSTANT_KEYS.items():
            if key in data:
                raise ValueError(text)
        if str(data.get("style", "")).strip() == "rpa":
            raise ValueError(
                "HTST: [RateConstant] style = rpa is no longer supported: use "
                "style = htst (rpa computed the same Vineyard prefactor)."
            )
        return data

    @model_validator(mode="after")
    def check_htst_k0(self) -> "RateConstantConfig":
        """Refuse a k0 that is not positive, or given in Hz, under 'htst'."""
        if self.style == "htst" and not self.k0 > 0.0:
            raise ValueError(
                f"HTST: k0 = {self.k0:g} ps^-1 must be positive: under style = htst "
                "it is the prefactor of every event without a nu0."
            )
        if self.style == "htst" and self.k0 > 1000.0:
            raise ValueError(
                f"HTST: k0 = {self.k0:g} ps^-1 is above 1000 ps^-1. Under style = "
                "htst, k0 is in ps^-1 (not Hz) and is the prefactor of every event "
                "without a nu0; a typical value is 10 ps^-1 (1e13 Hz)."
            )
        return self


class PSRConfig(BaseModel):
    """Point set registration parameters."""

    style: Literal["ira"] = Field(
        default=...,
        description="Method used for the point set registration (shape matching) between reference events and atomic environment of an atom having the same atomic environement ID of the event. This method is also used to find atomic environment symmetries.",
    )

    matching_score_thr: float = Field(
        default=0.1,
        description="Maximum value of the registration score. Reconstruction also uses it, in Angstrom, as the largest allowed distance of an atom from the expected start (whole cell) and end (stored neighbours).",
    )


def validate_dimer_eam_style(pair_style: str, option: str) -> None:
    """Check that a dimer worker optimization supports the configured potential."""
    if pair_style.strip() not in {"eam/alloy", "eam/fs"}:
        raise ValueError(f"{option} requires pair_style eam/alloy or eam/fs")


def supports_neighbor_reuse(pair_style: str) -> bool:
    """Check neighbor reuse by the first pair style word, stripping ``/kk``."""
    words = pair_style.split()
    return bool(words) and words[0].removesuffix("/kk") in {
        "eam/alloy",
        "eam/fs",
        "mtp",
        "mtp/small",
        "sw",
    }


def search_pair_style(lammps_config: Any) -> str:
    """Return a search instance's pair_style: ``search_pair_style`` if set, else ``pair_style``."""
    style = getattr(lammps_config, "search_pair_style", None)
    return style if isinstance(style, str) and style else lammps_config.pair_style


RUST_BACKEND = "[EventSearch] py_artn_force_backend = rust"


def rust_eam_potential(lammps_config: Any) -> tuple[str, list[str], str]:
    """Return the Rust EAM file, elements in atom-type order and table layout.

    Use a single ``pair_coeff * * <file> <element> ...`` with one element per
    atom type. The search pair style selects ``setfl`` for ``eam/alloy`` or
    ``fs`` for ``eam/fs``. The latter accepts one distinct mapped element.
    An unsupported style, malformed command, directory name ending in a
    separator, ``NULL`` mapping or unsupported element mix raises ValueError.
    """
    from .engine.rust_eam import PAIR_STYLE_LAYOUTS, check_fs_elements

    style = search_pair_style(lammps_config).strip()
    if style not in PAIR_STYLE_LAYOUTS:
        raise ValueError(
            f"{RUST_BACKEND} needs pair_style eam/alloy or eam/fs with one table; "
            f"the search pair style is {style!r}"
        )
    commands = list(lammps_config.pair_coeff)
    fields = _lammps_words(commands[0]) if len(commands) == 1 else []
    if len(fields) < 4 or fields[:2] != ["*", "*"]:
        raise ValueError(
            f"{RUST_BACKEND} needs pair_style {style} with one table: a single "
            f"pair_coeff '* * <file> <element> ...', not {commands}"
        )
    if "NULL" in fields[3:]:
        raise ValueError(
            f"{RUST_BACKEND}: pair_coeff maps a type to NULL, which leaves it to "
            f"another pair style; pair_style {style} alone stops on it"
        )
    if fields[2].endswith(("/", "\\") if sys.platform == "win32" else "/"):
        raise ValueError(
            f"{RUST_BACKEND}: the pair_coeff file {fields[2]!r} ends in a path "
            "separator, so names a directory, which LAMMPS cannot read as a "
            "potential file"
        )
    layout = PAIR_STYLE_LAYOUTS[style]
    check_fs_elements(layout, fields[3:])
    return fields[2], fields[3:], layout


def _lammps_words(command: str) -> list[str]:
    """Split LAMMPS words, grouping quoted text and preserving backslashes."""
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    lexer.commenters = ""
    return list(lexer)


def validate_dimer_neighbor_reuse(pair_style: str) -> None:
    """Check that the dimer can reuse neighbor lists for this potential."""
    if not supports_neighbor_reuse(pair_style):
        raise ValueError(
            "reuse_neighbor_list requires pair_style eam/alloy, eam/fs, mtp, mtp/small or sw"
        )


class LammpsConfig(BaseModel):
    """Lammps parameters."""

    pair_style: str = Field(default=..., description="Lammps pair_style command.")
    pair_coeff: list[str] = Field(
        default=...,
        min_length=1,
        description="Lammps pair_coeff command. Several commands are written as a list, one pair_coeff command per element, in order; e.g. with pair_style = hybrid/overlay eam/alloy zbl 1.0 2.0: [* * eam/alloy ./Cu01.eam.alloy Cu, 1 1 zbl 29.0 29.0]. A value without brackets is one command, kept as written.",
    )
    min_style: Optional[str] = Field(
        default="cg", description="Lammps min_style command."
    )
    minimize: Optional[str] = Field(
        default="1.0e-6 1.0e-8 1000 1000",
        description="Lammps minimize command",
    )
    frz_min: Optional[str] = Field(
        default="1.0e-6 1.0e-8 10 10",
        description="LAMMPS minimize command with frozen core. Whole-defect "
        "refinement uses guarded FIRE for this short pre-relaxation. It uses the "
        "force tolerance, iteration limit and evaluation limit, ignoring the "
        "energy tolerance.",
    )
    verbosity: Optional[int] = Field(
        default=None,
        description="LAMMPS log verbosity. None inherits control.verbosity. 0 disables log file.",
    )
    library: Optional[str] = Field(
        default=None,
        description="Name of the LAMMPS shared library to open, the `name` argument of `lammps(...)`: `mtpkk` opens `liblammps_mtpkk.so`. None opens the default `liblammps.so`.",
    )
    cmdargs: Optional[list[str]] = Field(
        default=None,
        description="Extra LAMMPS command-line arguments for every LAMMPS instance of the run, written as on a command line and added after pyKMC's own `-screen none -log <file>`. KOKKOS arguments belong in `search_cmdargs` and `group_cmdargs`.",
    )
    search_cmdargs: Optional[list[str]] = Field(
        default=None,
        description="LAMMPS arguments added after `cmdargs` on the private force instance for dimer and Python ARTn searches. Python ARTn active-volume refinement also uses this instance for pre-relaxation and saddle refinement. For KOKKOS active-volume refinement, set `min_style = cg` and include `-sf kk` in these arguments: without them a GPU input keeps the pARTn refiner, and an explicit `py_artn_forces = av` refinement is refused.",
    )

    search_pair_style: Optional[str] = Field(
        default=None,
        description="Lammps pair_style command for the LAMMPS instance a `dimer` or `py_artn` search makes for its force calls, when it must differ from `pair_style`; `pair_coeff` is shared. E.g. `mtp/small pot.mtp chunksize 32768` with KOKKOS in `search_cmdargs`: `mtp/small/kk` is the fast style for a few hundred to a few thousand atoms and has no CPU version. None uses `pair_style`.",
    )

    group_cmdargs: Optional[list[str]] = Field(
        default=None,
        description="LAMMPS command-line arguments added, after `cmdargs`, only for the group instance (`lammps.log.0`), which does the full-cell minimizations: the first one and those of event execution. It never runs pARTn, so KOKKOS arguments can go here, e.g. `-k on g 1 -sf kk -pk kokkos newton on neigh half`; they need `-sf kk`, `min_style = cg` (the only minimizer KOKKOS has) and, on one GPU, `[Control] group_size = 1`.",
    )

    group_pair_style: Optional[str] = Field(
        default=None,
        description="Lammps pair_style command for the group instance (`lammps.log.0`, the full-cell minimizations), when it must differ from `pair_style`; `pair_coeff` is shared. E.g. `mtp/small pot.mtp chunksize 32768` with KOKKOS in `group_cmdargs`. None uses `pair_style`.",
    )

    def _search_kokkos(self) -> tuple[bool, bool, bool]:
        """Read the final KOKKOS, GPU and kk suffix flags from -k and -sf."""
        # The last -k and -sf clauses each replace the earlier choice.
        args = (self.cmdargs or []) + (self.search_cmdargs or [])
        kokkos = gpu = suffix_kk = in_kokkos_options = False
        for i, option in enumerate(args):
            value = args[i + 1] if i + 1 < len(args) else ""
            if option in ("-k", "-kokkos"):
                # LAMMPS reads the -k options until the next switch.
                kokkos = in_kokkos_options = value in ("on", "yes", "true")
                gpu = False
            elif option in ("-sf", "-suffix"):
                in_kokkos_options = False
                hybrid = value == "hybrid"
                suffix_kk = "kk" in (args[i + 2 : i + 4] if hybrid else [value])
            elif option.startswith("-"):
                in_kokkos_options = False
            elif in_kokkos_options and option in ("g", "gpus"):
                gpu = value.isdigit() and int(value) > 0
        return kokkos, gpu, suffix_kk

    @property
    def search_uses_kokkos(self) -> bool:
        """Whether the search instance runs with KOKKOS on."""
        return self._search_kokkos()[0]

    @property
    def search_uses_kokkos_gpu(self) -> bool:
        """Whether the search instance requests one or more GPUs with LAMMPS -k."""
        kokkos, gpu, _ = self._search_kokkos()
        return kokkos and gpu

    @property
    def search_minimizes_with_kokkos(self) -> bool:
        """Check whether the kk suffix maps ``min_style = cg`` to ``cg/kk`` for searches.

        Set ``cg`` in the input. CPU instances reject explicit ``cg/kk``.
        """
        return self.min_style == "cg" and self._search_kokkos()[2]

    @field_validator("cmdargs", "search_cmdargs", "group_cmdargs", mode="before")
    @classmethod
    def parse_cmdargs(cls, v: Any) -> Any:
        """Split a string of LAMMPS command-line arguments as a shell would."""
        return shlex.split(v) if isinstance(v, str) else v

    @field_validator("pair_coeff", mode="before")
    @classmethod
    def parse_pair_coeff(cls, v: Any) -> Any:
        """Parse one or several ``pair_coeff`` commands."""
        v = parse_list(v)
        # Without brackets the value is one command, kept whole even if it
        # contains a comma (e.g. in a file name).
        return [v] if isinstance(v, str) else v


class IraConfig(BaseModel):
    """IRA parameters."""

    kmax_factor: float = Field(
        default=1.8,
        description="Multiplicative factor that needs to be larger than 1.0. Larger value increases the search space of the rotations.",
    )
    sym_thr: float = Field(
        default=0.01,
        description="Threshold in terms of the Hausdorff distance. If an operation returns a distance value beyond sym_thr, then SOFI will not consider that operation as a symmetry operation.",
    )
    added_copies: bool = Field(
        default=False,
        description="Also copy each event by the symmetries SOFI finds within "
        "`[PSR] matching_score_thr`, where no copy made at `sym_thr` has both its "
        "saddle and its end within that distance. An event first found at a slightly "
        "distorted site then keeps all its directions. A loaded catalogue gets its "
        "copies again. An added copy is placed only if `[Control] refine_thr` or "
        "`refine_all` refines its event. It is refined, reconstructed on the live "
        "minimum before the draw, and dropped if that fails or if its saddle and end "
        "repeat a kept row. A stored placement of the same hop that fails its "
        "reconstruction is left out for that step without a purge. A basin whose "
        "explored states need added copies is left as an ordinary draw. "
        "`[Reconstruction] preselect_directions` leaves them out.",
    )


class ReconstructionConfig(BaseModel):
    """Reconstruction parameters."""

    push_fraction: float = Field(
        default=0.15,
        description="Fraction used to push the system from the saddle point toward each minimum during reconstruction.",
    )
    saddle_disp_thr: float = Field(
        default=0.001,
        ge=0.0,
        description="Angstroms. An atom outside rcut that the refined saddle displaces from the initial minimum by more than this is kept with the event and moved to the saddle when the event is executed.",
    )
    preselect_directions: bool = Field(
        default=False,
        description="Experimental, off unless set. Refine and reconstruct all placements "
        "before drawing one rate per distinct directed path.",
    )
    direction_position_thr: float = Field(
        default=0.05,
        gt=0,
        allow_inf_nan=False,
        description="Maximum per-atom difference in angstroms for the source, saddle and product in directional selection.",
    )
    direction_energy_thr: float = Field(
        default=0.005,
        gt=0,
        allow_inf_nan=False,
        description="Maximum difference in either energy drop (eV) between copies of a direction.",
    )
    direction_rate_rtol: float = Field(
        default=0.001,
        ge=0,
        lt=1,
        description="Relative tolerance for rates and prefactors of copies of a direction.",
    )


class BasinConfig(BaseModel):
    """Basin parameters."""

    style: Literal["global", "global/reconstruction", "chain_detect_placeholder"] = (
        Field(
            default="global",
            description="Basin style used. `chain_detect_placeholder` (placeholder "
            "name; it may change): detect only. At basin detection the "
            "stored chains of `chain_detect_entries` are looked up and the outcome "
            "is logged (`basin hit`, `basin miss`, `basin refused`) with the exit "
            "and time the chain would give; nothing in the run changes, and the "
            "basin is then explored with `chain_detect_base_style`.",
        )
    )

    energy_thr: float = Field(default=0.0, description="Energy threshold")
    chain_detect_base_style: Literal["global", "global/reconstruction"] = Field(
        default="global",
        description="With `style = chain_detect_placeholder`: the style the basin is "
        "explored with after the logged lookup.",
    )
    chain_detect_entries: Optional[list[str]] = Field(
        default=None,
        description="With `style = chain_detect_placeholder`: `superbasin-entry/1` "
        "JSON files whose chains are looked up (detection only; loading entries "
        "for use is out of scope).",
    )

    @field_validator("chain_detect_entries", mode="before")
    @classmethod
    def split_entries(cls, v: Any) -> Any:
        """Split a whitespace-separated INI value into file names."""
        if isinstance(v, str):
            return [x for x in v.split() if x]
        return v

    max_states: Optional[int] = Field(
        default=None,
        gt=0,
        description="Cap on expanded transient states. When reached, the unexplored "
        "frontier becomes absorbing without being built; a frontier state is built "
        "only if it is drawn as the exit. None means no cap.",
    )

    solver: Optional[Literal["auto", "bisection", "mfpt"]] = Field(
        default=None,
        description="Exit-time solver. Unset: 'auto' with [Experimental] "
        "local_basins, otherwise bisection. After bisection the exit state is drawn "
        "in proportion to the flux into each exit at the exit time, with or without "
        "local_basins. 'bisection' samples the first-passage time "
        "from exp(-Mt). 'mfpt' draws an exponential exit time of mean "
        "sum(Q^-1 p0) and weights exits by the occupation times. 'auto' uses mfpt "
        "when the chain is stiff (fastest transient rate over fastest absorbing "
        "rate above 1e6) and bisection otherwise, falling back to mfpt if bisection "
        "fails. mfpt solves tau directly and, when that is ill-conditioned, by GTH "
        "state reduction; a failed mfpt is final.",
    )

    max_failed_fraction: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="With [Experimental] local_basins: abort the basin (fall back "
        "to the plain KMC event) when more than this "
        "fraction of attempted state reconstructions failed. Failed states below the budget "
        "are kept as non-selectable absorbing states with their exploration barriers.",
    )

    explore_atoms: Optional[list[int]] = Field(
        default=None,
        description="0-based atom indices, e.g. [12, 40, 41]. When set, basin "
        "exploration applies events only on these central atoms; events centred "
        "elsewhere add no row. None (default) explores every atom.",
    )

    whole_defect_volume_placeholder: bool = Field(
        default=False,
        description="Placeholder name; it may change. Off by default. "
        "When True, at basin entry the whole-defect union (one sphere per atom "
        "the classifier labels noncrystal, before neighbors_add, radius "
        "[EventSearch] rmov) is computed once and held. It limits which central "
        "atoms get connectivity rows, including when explore_atoms is also set "
        "(the intersection). It does not limit relaxation. The influence zone "
        "is that volume plus one cutoff, [AtomicEnvironment] rcut.",
    )

    d_exit: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Off by default. When set (Angstrom), stop a branch when "
        "the triggering defect's current centroid moves at least this far "
        "from entry under periodic wrapping (reason displacement). The entry "
        "volume stays fixed. Components must match uniquely within rmov or "
        "the build is refused. max_states is then a safety ceiling: "
        "one more transient state dissolves the basin back to ordinary KMC, and "
        "a basin that closes at or under the ceiling is exported as "
        "superbasin-entry/1. Requires whole_defect_volume_placeholder, full atom "
        "colouring, an orthorhombic cell and [RateConstant] style = constant.",
    )

    one_event_placeholder: bool = Field(
        default=False,
        description="Placeholder name; it may change. Off by default. "
        "When True, each basin the trigger selects is drawn once and held as "
        "one live event. A trigger on a separate defect holds another basin; "
        "the earliest fires and the others keep their draw. A basin is not "
        "executed inside the step that forms it: that step's BKL increment "
        "is not added, and the basin forms at the current time. Refused with "
        "[Control] bias or a restart_file: the live selection applies no bias, "
        "and a restart file does not carry a held basin.",
    )
    one_event_clock_placeholder: Optional[Literal["rate", "queue"]] = Field(
        default=None,
        description="Placeholder name and values; they may change. "
        "No default. Required when one_event_placeholder is True, and the run "
        "refuses to start without it. 'rate': the basin is a BKL row of rate "
        "1/tau. 'queue': the basin holds the absolute exit time formed_at + tau.",
    )
    one_event_truncate_cap: Optional[int] = Field(
        default=None,
        gt=0,
        description="Off by default. With one_event_placeholder, once this many "
        "transient states have been explored and the frontier is still open, "
        "build the frontier. Returns stay internal, duplicate geometries "
        "share an exit, and failed reconstructions are excluded. Hold the "
        "truncated basin live without caching or exporting it. A basin "
        "that closes before the cap is exported as usual. None leaves the "
        "max_states ceiling dissolve unchanged. Requires one_event_placeholder. "
        "Must be below max_states when that ceiling is set: the ceiling "
        "dissolves the next transient state, so a cap that is not smaller "
        "never runs.",
    )

    @model_validator(mode="after")
    def one_event_names_its_clock(self) -> "BasinConfig":
        """Refuse a one-event basin that does not name its clock."""
        if self.one_event_placeholder and self.one_event_clock_placeholder is None:
            raise ValueError(
                "one_event_placeholder needs one_event_clock_placeholder "
                "('rate' or 'queue'); it has no default"
            )
        return self

    @model_validator(mode="after")
    def d_exit_needs_the_volume(self) -> "BasinConfig":
        """Refuse a displacement exit without the whole-defect volume it tracks."""
        if self.d_exit is not None and not self.whole_defect_volume_placeholder:
            raise ValueError(
                "d_exit needs the whole-defect volume: "
                "set whole_defect_volume_placeholder = True"
            )
        return self

    @model_validator(mode="after")
    def truncate_cap_needs_one_event(self) -> "BasinConfig":
        """Refuse a truncate cap on an in-step basin, which cannot hold one."""
        if self.one_event_truncate_cap is not None and not self.one_event_placeholder:
            raise ValueError(
                "one_event_truncate_cap needs one_event_placeholder; "
                "it does not apply to an in-step basin"
            )
        if (
            self.one_event_truncate_cap is not None
            and self.max_states is not None
            and self.one_event_truncate_cap >= self.max_states
        ):
            raise ValueError(
                "one_event_truncate_cap must be below max_states; "
                "at the ceiling the next transient state dissolves "
                "and the cap never runs"
            )
        return self

    @field_validator("explore_atoms", mode="before")
    @classmethod
    def _parse_explore_atoms(cls, v: Any) -> Any:
        return parse_list(v)


class EventRecyclingConfig(BaseModel):
    """Event recycling parameters. Required when control.recycle = True."""

    style: Literal["displacement", "shell_displacement"] = Field(
        ...,
        description=(
            "Method used to decide which events can be recycled. "
            "'displacement' = central atom moved less than movement_thr AND is "
            "farther than distance_thr from the executed event. "
            "'shell_displacement' = no atom within rcut of the central atom has "
            "moved more than shell_thr since the event was refined."
        ),
    )
    movement_thr: float = Field(
        default=0.02,
        description="Angstroms. Central atoms whose displacement from pre- to post-execution is below this are considered 'unmoved'.",
        gt=0.0,
    )
    distance_thr: float = Field(
        default=10.0,
        description="Angstroms. Candidate events whose central atom is farther than this (PBC-aware minimum-image) from the executed event's central atom pass the distance check.",
        gt=0.0,
    )
    shell_thr: float = Field(
        default=0.005,
        description="Angstroms. Used by style = shell_displacement: an event can be recycled while every atom within rcut of its central atom is closer than this (PBC-aware minimum-image) to where it was when the event was refined.",
        gt=0.0,
    )


def _check_cache_section(
    parser: configparser.ConfigParser, config_dict: dict[str, dict[str, Any]]
) -> None:
    """Check the case-folded cache section after resolving INI interpolation."""
    sections = [s for s in parser.sections() if s.lower() == "eventcache"]
    if len(sections) > 1:
        raise ValueError("Use a single [EventCache] section")
    if sections:
        # Remove unrelated inherited keys. Keep explicit keys, even those
        # with the same value as a default, for strict validation.
        for key in tuple(parser.defaults()):
            if key not in EventCacheConfig.model_fields:
                parser.remove_option(parser.default_section, key)
                if not parser.has_option(sections[0], key):
                    config_dict["eventcache"].pop(key, None)

    # Other sections can ignore unknown keys. Reject a misplaced cache
    # selector before it can enable direct reuse by omission.
    for section, options in config_dict.items():
        if section != "eventcache" and any(
            key.lower() == "strategy"
            and ("eventcache" in config_dict or value.lower().startswith("adaptive"))
            for key, value in options.items()
        ):
            raise ValueError("Put strategy in [EventCache]")


class EventCacheConfig(BaseModel, extra="forbid"):
    """Event cache parameters (`pykmc.event_cache`)."""

    strategy: Literal["direct", "adaptive_check", "adaptive_refine"] = Field(
        default="direct",
        description="With enabled = True, direct uses a cached saddle and barrier. "
        "Experimental adaptive_check compares fresh warm and ordinary Python ARTn refinements "
        "and keeps the ordinary result. Experimental adaptive_refine can use the fresh "
        "warm result after path and endpoint checks. It checks each entry's first hit "
        "in each orientation "
        "and samples 10% thereafter with basins off. With [Experimental] "
        "adaptive_basins and basins on it pairs every warm start with an ordinary "
        "refinement and checks trigger and outer atom membership. "
        "With audit = True both adaptive strategies keep the ordinary result on every hit.",
    )

    enabled: bool = Field(
        default=False,
        description="Enable the selected strategy. With direct, store each refined event with the atoms around it, and put it "
        "into the active table with no refinement when the same reference event "
        "meets the same atoms at another site. With `[frozen_atoms]`, a hit that "
        "would move a frozen atom is refused and the event is refined.",
    )
    radius: float = Field(
        default=10.0,
        gt=0.0,
        description="Direct strategy only. Leave this at its default with adaptive strategies. "
        "Angstroms. The atoms within this distance of the event's centre "
        "are stored and compared. An event's own radius is raised to "
        "[AtomicEnvironment] rcut plus the distance of its centre from the move "
        "atom when that is larger, so no rcut atom is outside its sphere.",
    )
    position_tol: float = Field(
        default=0.02,
        gt=0.0,
        description="Angstroms. A hit pairs every stored atom with a current atom of "
        "the same species within this distance, and leaves no current atom unpaired "
        "(with lookup_centre = stored; 'mapped' lets atoms near a sphere's surface "
        "go unpaired).",
    )
    centre: Literal["move_atom", "midpoint"] = Field(
        default="move_atom",
        description="Centre of the compared sphere: 'move_atom' = the move atom at "
        "the initial minimum; 'midpoint' = the mean, weighted by displacement, of the "
        "initial and final positions of the atoms the reference event moves, as "
        "mapped onto the site.",
    )
    lookup_centre: Literal["stored", "mapped"] = Field(
        default="stored",
        description="Where a lookup centres the site's sphere: 'stored' = on each "
        "stored event's own centre, and every atom must pair; 'mapped' = on the "
        "site's own centre, from the reference event mapped onto it. The two "
        "centres differ a little, so an atom within position_tol, plus the distance "
        "between the two centres, plus the difference of the two radii, of its own "
        "sphere's surface may go unpaired, if the event's final positions do not "
        "move it and its saddle does not move it by more than position_tol. Centres "
        "over 0.1 A apart do not pair.",
    )
    orientation: Literal["same", "any"] = Field(
        default="same",
        description="Copies that match: 'same' = translation and periodic wrap only; "
        "'any' = rotated and mirrored copies as well. 'any' needs centre = "
        "move_atom and lookup_centre = stored.",
    )
    audit: bool = Field(
        default=False,
        description="With either adaptive strategy, always compare both starts and keep the ordinary result. "
        "With direct, attempt a fresh refinement on each hit. Successful audits record "
        "the absolute barrier error. Failed audits increment `audit_failed`. "
        "The run still uses the cached event.",
    )
    max_entries: int = Field(
        default=10000,
        gt=0,
        description="Stored events at most; later events are not stored.",
    )
    search: bool = Field(
        default=False,
        description="Also store each event search of the step at its own move atom, "
        "under the reference row and copy it is, so the refinement of that row "
        "at that atom in the same step is a hit: the search's saddle and "
        "barrier are used as they are. Needs [EventSearch] style = py_artn and "
        "refine_style = py_artn with [pARTn] forc_thr <= r_forc_thr, so the "
        "search is converged as a refinement would be. With the active volume "
        "on, only a search centred on its move atom is stored: another search "
        "moved other atoms than the refinement of that atom would.",
    )
    reverse: bool = Field(
        default=False,
        description="Also store the reverse of each executed event, at the state it "
        "leads to: the same saddle, and the forward barrier less the energy "
        "difference of the two minima. Only an event refined in the step it is "
        "executed in gives one, unless `reverse_from_hits` is set. The step's "
        "`reverse_not_stored_hit`, `reverse_not_stored_recycled` and "
        "`reverse_not_stored_unrefined` count refused cache hits (C), recycled "
        "refinements (RT) and unrefined rows (F), respectively. With the "
        "active volume on, the barrier is an active-volume one and the energy "
        "difference a full-system one, so the stored barrier is off by the "
        "difference of the active volume's error on the two barriers. No bound "
        "on it is known: on Fe with two vacancies and `py_artn_forces = av` it "
        "measured 2.84 to 2.87 meV, over the 2.5 meV audit tolerance of the "
        "examples ratchet (a test tolerance, not a pyKMC setting). `audit` "
        "reports the error of each successfully audited hit.",
    )
    reverse_from_hits: bool = Field(
        default=False,
        description="With `reverse`: an executed event that was itself a cache hit "
        "gives a reverse too. Its barrier is the cached barrier less the energy "
        "difference of the two minima, so the error of the hit goes into it. No "
        "effect without `reverse`.",
    )

    @model_validator(mode="after")
    def check_orientation_and_centre(self) -> "EventCacheConfig":
        """Refuse `orientation = any` with a midpoint or mapped centre, as `EventCache` does."""
        if (
            self.enabled
            and self.orientation == "any"
            and (self.centre != "move_atom" or self.lookup_centre != "stored")
        ):
            raise ValueError(
                f"[EventCache] orientation = any with centre = {self.centre}, "
                f"lookup_centre = {self.lookup_centre}"
            )
        return self


class RegionConfig(BaseModel):
    """Selects atoms by type, index, or geometric region (union semantics).

    Used for ``inactive_atoms`` and ``frozen_atoms`` config sections.
    The selection itself is done by :class:`pykmc.region.Region`.
    """

    region_type: Optional[Literal["sphere", "shell", "box", "plane"]] = Field(
        default=None, description="Shape of the geometric region."
    )
    center: Optional[list[float]] = Field(
        default=None,
        description="Fixed center [x, y, z] for sphere or shell regions. "
        "Mutually exclusive with center_atom.",
    )
    center_atom: Optional[int] = Field(
        default=None,
        ge=0,
        description="0-based index of the atom used as center for sphere or shell "
        "regions; the region follows that atom. Mutually exclusive with center.",
    )
    radius: Optional[float] = Field(
        default=None, description="Outer radius for sphere or shell regions."
    )
    inner_radius: Optional[float] = Field(
        default=None, description="Inner (hollow) radius for shell regions."
    )
    lo: Optional[list[float]] = Field(
        default=None, description="Lower corner [xlo, ylo, zlo] for box regions."
    )
    hi: Optional[list[float]] = Field(
        default=None, description="Upper corner [xhi, yhi, zhi] for box regions."
    )
    normal: Optional[Literal["x", "y", "z"]] = Field(
        default=None, description="Axis normal to the cutting plane."
    )
    threshold: Optional[float] = Field(
        default=None, description="Position along the normal axis defining the plane."
    )
    side: Literal["inside", "outside", "above", "below"] = Field(
        default="inside",
        description=(
            "Membership side: 'inside'/'outside' for sphere/shell/box, "
            "'above'/'below' for plane."
        ),
    )
    types: list[str] = Field(
        default_factory=list,
        description="Chemical symbols of atom types to select (e.g. ['Fe', 'O']).",
    )
    indices: list[int] = Field(
        default_factory=list,
        description="0-based atom indices to select.",
    )

    @model_validator(mode="before")
    @classmethod
    def collect_region_keys(cls, data: Any) -> Any:
        """Strip ``region_`` prefix from flat INI keys."""
        if not isinstance(data, dict):
            return data
        region_keys = {k: v for k, v in data.items() if k.startswith("region_")}
        if not region_keys:
            return data
        result = {k: v for k, v in data.items() if not k.startswith("region_")}
        for k, v in region_keys.items():
            field_name = k if k == "region_type" else k[len("region_") :]
            result[field_name] = v
        return result

    @field_validator("center", "lo", "hi", mode="before")
    @classmethod
    def parse_float3(cls, v: Any) -> Any:
        """Parse three floats separated by spaces."""
        if isinstance(v, str):
            parts = v.split()
            if len(parts) != 3:
                raise ValueError(f"Expected exactly 3 values, got: {v!r}")
            return [float(x) for x in parts]
        return v

    @field_validator("types", mode="before")
    @classmethod
    def parse_types(cls, v: Any) -> Any:
        """Parse a space separated list of types."""
        if isinstance(v, str):
            return [x.strip() for x in v.split() if x.strip()]
        return v

    @field_validator("indices", mode="before")
    @classmethod
    def parse_indices(cls, v: Any) -> Any:
        """Parse a space separated list of atom indices."""
        if isinstance(v, str):
            try:
                return [int(x.strip()) for x in v.split() if x.strip()]
            except ValueError as err:
                raise ValueError(
                    f"Invalid list of integers for indices: {v!r}"
                ) from err
        return v

    @model_validator(mode="after")
    def check_fields(self) -> "RegionConfig":
        """Validate required fields per region_type."""
        if self.region_type is None:
            return self
        t = self.region_type
        if t in ("sphere", "shell"):
            if (self.center is None) == (self.center_atom is None):
                raise ValueError(
                    f"region_type='{t}' requires exactly one of region_center "
                    "and region_center_atom."
                )
            if self.radius is None:
                raise ValueError(f"region_type='{t}' requires region_radius.")
            if t == "shell" and self.inner_radius is None:
                raise ValueError("region_type='shell' requires region_inner_radius.")
            if self.side not in ("inside", "outside"):
                raise ValueError(
                    f"region_type='{t}' requires side 'inside' or 'outside'."
                )
        elif t == "box":
            if self.lo is None or self.hi is None:
                raise ValueError("region_type='box' requires region_lo and region_hi.")
            if len(self.lo) != 3 or len(self.hi) != 3:
                raise ValueError(
                    "region_lo and region_hi must each have exactly 3 values."
                )
            if self.side not in ("inside", "outside"):
                raise ValueError(
                    "region_type='box' requires side 'inside' or 'outside'."
                )
        elif t == "plane":
            if self.normal is None or self.threshold is None:
                raise ValueError(
                    "region_type='plane' requires region_normal and region_threshold."
                )
            if self.side not in ("above", "below"):
                raise ValueError(
                    "region_type='plane' requires side 'above' or 'below'."
                )
        return self


class BiasConfig(BaseModel):
    """Event selection bias parameters."""

    style: Literal["direction", "point", "topo"] = Field(
        default=...,
        description="Bias style: 'direction' (DirectionBias), 'point' (PointBias), or 'topo' (TopoBias).",
    )
    mode: Literal["filter", "boost"] = Field(
        default="filter",
        description=(
            "Selection mode. 'filter': rejection-loop removes non-accepted events. "
            "'boost': multiplies desired event rates by a dynamic factor so they fire "
            "with probability bias_weight, without blocking other events."
        ),
    )
    bias_weight: float = Field(
        default=0.5,
        description=(
            "Target probability in (0, 1) that a desired event is selected at each step. "
            "Only used in boost mode."
        ),
    )
    pass_unlisted: bool = Field(
        default=False,
        description=(
            "Whether atoms not in atom_indices pass through the bias predicate unchanged. "
            "False (default): non-listed atoms are rejected/undesired. "
            "True: non-listed atoms always pass; only valid in filter mode."
        ),
    )
    require_center: bool = Field(
        default=False,
        description=(
            "Whether only the central atom of an event is tested against the bias predicate. "
            "False (default): the predicate is satisfied by any atom of atom_indices found "
            "in the event neighbourhood. Only meaningful when atom_indices is set."
        ),
    )
    thr_boost: Optional[float] = Field(
        default=None,
        description=(
            "Barrier cutoff in eV above which a desired event is excluded from the boost, "
            "keeping its unmodified rate. None (default) disables the cutoff. "
            "Only used in boost mode."
        ),
    )
    direction: Optional[list[float]] = Field(
        default=None, description="Direction vector [x, y, z] for 'direction' bias."
    )
    target_point: Optional[list[float]] = Field(
        default=None, description="Target point [x, y, z] for 'point' bias."
    )
    atom_indices: Optional[list[int]] = Field(
        default=None, description="Global atom indices to bias. None means all atoms."
    )
    threshold: float = Field(
        default=0.0,
        description="Minimum projection onto the bias direction for acceptance.",
    )
    atom_source_idx: Optional[int] = Field(
        default=None,
        description=(
            "Atom index for 'topo' bias. The topology ID of this atom at initialisation "
            "is used as the source topology for the remainder of the simulation."
        ),
    )
    atom_target_idx: Optional[int] = Field(
        default=None,
        description=(
            "Atom index for 'topo' bias (two-index mode). The topology ID of this atom "
            "at initialisation is used as the target topology. When absent, direction mode "
            "is active and a direction vector must be provided."
        ),
    )

    @field_validator("direction", "target_point", mode="before")
    @classmethod
    def parse_float_list(cls, v: Any) -> Any:
        """Parse a list of floats, or None."""
        if v is None or isinstance(v, list):
            return v
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.lower() == "none" or stripped == "":
                return None
            stripped = stripped.strip("[]")
            parts = [p for p in stripped.replace(",", " ").split() if p]
            try:
                return [float(x) for x in parts]
            except ValueError as err:
                raise ValueError(f"Invalid float list: {v!r}") from err
        return v

    @field_validator("atom_indices", mode="before")
    @classmethod
    def parse_int_list(cls, v: Any) -> Any:
        """Parse a list of integers, or None."""
        if v is None or isinstance(v, list):
            return v
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.lower() == "none" or stripped == "":
                return None
            stripped = stripped.strip("[]")
            parts = [p for p in stripped.replace(",", " ").split() if p]
            try:
                return [int(x) for x in parts]
            except ValueError as err:
                raise ValueError(f"Invalid integer list: {v!r}") from err
        return v


class ExperimentalConfig(BaseModel, extra="forbid"):
    """Opt-in keys of experimental features. All are off unless set true.

    Each key is listed in :data:`pykmc.experimental.REGISTRY` with what turning it
    on requires. An unknown key is refused. The adaptive event cache, HTST,
    directional selection and whole-defect volumes are experimental too, chosen
    by their own selectors with no key here (:data:`pykmc.experimental.DOCUMENTED`).
    """

    local_basins: bool = Field(
        default=False,
        description="Permit the local-basin keys of [Basin]: chain lookup "
        "(style = chain_detect_placeholder, chain_detect_base_style), max_states, solver, "
        "max_failed_fraction, explore_atoms, whole_defect_volume_placeholder, "
        "d_exit, one_event_placeholder and one_event_truncate_cap. Without it a [Control] basin run "
        "explores and solves as it did before local basins, except that the backward barrier is that of the event's own stored reverse. Its bisection solver draws "
        "the exit state from the flux at the exit time, with or without the key.",
    )
    adaptive_basins: bool = Field(
        default=False,
        description="Permit an adaptive [EventCache] strategy in a run with "
        "[Control] basin = True, for ordinary events and the exits of live "
        "displacement basins. Needs local_basins.",
    )


class Config(BaseModel):
    """Config for the KMC simulations."""

    control: ControlConfig = Field(
        default_factory=ControlConfig, description="Core simulation control parameters."
    )

    atomicenvironment: AtomicEnvironmentConfig = Field(
        default_factory=AtomicEnvironmentConfig,
        description="Parameters defining the local atomic environments and the method used to define them.",
    )

    eventsearch: EventSearchConfig = Field(
        default_factory=EventSearchConfig,
        description="Parameter controling the event searches.",
    )

    psr: PSRConfig = Field(
        default=PSRConfig,
        description="Parameter controlling the point set registration algorithm.",
    )
    rateconstant: RateConstantConfig = Field(
        default_factory=RateConstantConfig,
        description="Parameters used to compute rate constants.",
    )

    lammps: Optional[LammpsConfig] = Field(
        default=None,
        description="LAMMPS-specific parameters. Required if engine == lammps.",
    )

    partn: Optional[PartnConfig] = Field(
        default=None, description="pARTn parameters controling the event searches"
    )

    dimer: Optional[DimerConfig] = Field(
        default=None,
        description="Dimer parameters. Required when eventsearch.style = dimer.",
    )

    ira: Optional[IraConfig] = Field(default=None, description="IRA parameters.")

    basin: Optional[BasinConfig] = Field(default=None, description="Basin parameters")

    experimental: ExperimentalConfig = Field(
        default_factory=ExperimentalConfig,
        description="Opt-in keys of experimental features, all off by default.",
    )

    reconstruction: ReconstructionConfig = Field(
        default_factory=ReconstructionConfig, description="Reconstruction parameters"
    )

    eventrecycling: Optional[EventRecyclingConfig] = Field(
        default=None,
        description="Event recycling parameters. Required when control.recycle = True.",
    )

    eventcache: EventCacheConfig = Field(
        default_factory=EventCacheConfig,
        description="Event cache parameters. Off unless enabled = True.",
    )

    inactive_atoms: Optional[RegionConfig] = Field(
        default=None,
        description="Atoms on which no event search can be centered. "
        "Applies both at search time (central atom selection) and at result time "
        "(events whose forward or backward key atom, the atom that moves the most "
        "from the initial or the final state to the saddle, is inactive are discarded).",
    )

    frozen_atoms: Optional[RegionConfig] = Field(
        default=None,
        description="Atoms that cannot move during event search or refinement. "
        "Implemented via 'fix setforce 0.0 0.0 0.0' in LAMMPS wrapping fix artn.",
    )

    bias: Optional[BiasConfig] = Field(
        default=None, description="Event selection bias parameters."
    )

    @property
    def gpu_av_default(self) -> bool:
        """Check whether refinement defaults to Python ARTn on the active volume.

        Requires an active volume, a KOKKOS GPU request and search minimization
        with ``cg`` and the ``kk`` suffix. Python ARTn forces then default to the
        active volume for both search and refinement. Search style is explicit.
        """
        lammps = self.lammps
        return bool(
            self.eventsearch.active_volume
            and lammps is not None
            and lammps.search_uses_kokkos_gpu
            and lammps.search_minimizes_with_kokkos
        )

    @property
    def py_artn_force_region(self) -> Literal["full", "av"]:
        """Effective force region for Python ARTn searches and refinements."""
        es = self.eventsearch
        if es.defect_volume_mode != "off":
            return es.py_artn_forces or "av"
        if not es.active_volume:
            return "full"
        if es.py_artn_forces is not None:
            return es.py_artn_forces
        return "av" if self.gpu_av_default else "full"

    @classmethod
    def from_ini_file(cls, ini_path: str) -> Config:
        """Load and validates simulation configuration from an INI file.

        Parses the INI file, ensuring all mandatory sections (e.g., `control`,
        `atomicenvironment`, etc.) are present. It then validates the parameters
        against the Pydantic `Config` model, providing clear error messages for
        missing or invalid entries.

        Parameters
        ----------
        ini_path : str
            The file path to the INI configuration file.

        Returns
        -------
        Config
            A validated `Config` instance containing all simulation parameters.

        Raises
        ------
        ValueError
            If the specified INI file does not exist or cannot be read.
        ValueError
        If the INI file has parsing errors, a mandatory section is missing,
        or Pydantic validation fails.

        """
        parser = configparser.ConfigParser()
        parser.optionxform = str
        parser.read(ini_path)

        config_dict: dict[str, dict[str, Any]] = {
            section.lower(): dict(parser.items(section))
            for section in parser.sections()
        }
        _check_cache_section(parser, config_dict)

        # Check sections required
        required_sections = [
            "control",
            "atomicenvironment",
            "eventsearch",
            "rateconstant",
            "psr",
        ]
        for sec in required_sections:
            if sec not in config_dict:
                raise ValueError(f"Section [{sec}] mandatory in the INI file.")

        try:
            return cls.model_validate(config_dict)
        except ValidationError as e:
            user_msg = format_pydantic_errors(e)
            raise ValueError(
                f"Error while reading configuration file :\n{user_msg}"
            ) from None

    @model_validator(mode="after")
    def validate_dependencies(self) -> Config:
        """Validate conditional dependencies between configuration sections or fields.

        Ensures that when a specific configuration option is chosen (e.g., a certain
        'engine' or 'style'), its dependent sections or parameters are also provided.

        Validation rules are defined as a dictionary:
            - Key: A tuple `(condition_field_path, condition_value)`
                - `condition_field_path` (str): Dot-separated path to the field that triggers the dependency (e.g., "control.engine").
                - `condition_value` (Any): The specific value of the `condition_field` that activates the dependency.
            - Value: A list of `required_field_paths` (str)
                - `required_field_paths`: Dot-separated paths to the fields or sections that become mandatory (e.g., "lammps").

        Returns
        -------
        Self
            The validated `Config` instance.

        Raises
        ------
        ValueError
            If a required section or parameter is missing based on the validation rules.

        """
        if "refine_style" not in self.eventsearch.model_fields_set and (
            self.eventsearch.defect_volume_mode != "off" or self.gpu_av_default
        ):
            self.eventsearch = self.eventsearch.model_copy(
                update={"refine_style": "py_artn"}
            )

        if self.eventsearch.defect_volume_mode != "off":
            self._check_defect_volume()

        validation_rules = {
            ("control.engine", "lammps"): ["lammps"],
            ("eventsearch.style", "partn"): ["partn"],
            ("eventsearch.style", "dimer"): ["dimer", "partn"],
            ("eventsearch.style", "py_artn"): ["partn"],
            ("eventsearch.refine_style", "py_artn"): ["partn"],
            ("psr.style", "ira"): ["ira"],
            ("control.basin", True): ["basin"],
            ("control.recycle", True): ["eventrecycling"],
            ("control.bias", True): ["bias"],
        }

        for (field_path, condition_value), required_fields in validation_rules.items():
            actual_value = get_nested_attr(self, field_path)
            if actual_value is not None:  # check if it required
                if actual_value == condition_value:
                    missing_fields = [
                        f for f in required_fields if get_nested_attr(self, f) is None
                    ]
                    if missing_fields:
                        raise ValueError(
                            "The following section or/and parameters are required when {} is {} : {}".format(
                                field_path, condition_value, missing_fields
                            )
                        )
        if (
            self.eventsearch.refine_style == "py_artn"
            and self.py_artn_force_region == "av"
            and self.lammps is not None
            and self.lammps.search_uses_kokkos
            and not self.lammps.search_minimizes_with_kokkos
        ):
            raise ValueError(
                "[EventSearch] refine_style = py_artn on the active volume minimizes on "
                "the KOKKOS search instance: set [Lammps] min_style = cg with -sf kk "
                "in search_cmdargs, or [EventSearch] py_artn_forces = full"
            )
        if (
            self.partn is not None
            and (self.partn.fire_mode != "fire" or self.partn.neighbor_skin is not None)
            and "partn" not in (self.eventsearch.style, self.eventsearch.refine_style)
        ):
            raise ValueError("fire_mode and neighbor_skin apply only to native pARTn")
        if (
            self.partn is not None
            and self.partn.r_delr_sad_max_thr is not None
            and self.eventsearch.refine_style != "partn"
        ):
            raise ValueError(
                "r_delr_sad_max_thr applies only to native pARTn refinement"
            )
        if (
            self.partn is not None
            and self.partn.fire_mode == "next_displ"
            and min(self.partn.nevalf_max, self.partn.r_nevalf_max) < 2
        ):
            raise ValueError(
                "next_displ needs at least two force evaluations per attempt"
            )
        if self.reconstruction.preselect_directions:
            if (
                self.control.basin
                or self.control.recycle
                or self.control.bias
                or self.eventcache.enabled
            ):
                raise ValueError(
                    "preselect_directions requires ordinary unbiased selection with "
                    "basin, recycling and event cache disabled"
                )
            if self.reconstruction.saddle_disp_thr != 0.0:
                raise ValueError(
                    "preselect_directions requires saddle_disp_thr = 0 to retain the full saddle"
                )
        if self.eventcache.enabled and self.eventcache.strategy != "direct":
            self._check_adaptive_starts()
        if self.eventcache.enabled and self.eventcache.search:
            # A stored search stands for the refinement of its own site, so
            # both must be the same calculation.
            if (
                self.eventsearch.style != "py_artn"
                or self.eventsearch.refine_style != "py_artn"
            ):
                raise ValueError(
                    "[EventCache] search = True needs [EventSearch] style = py_artn "
                    "and refine_style = py_artn"
                )
            if self.partn.forc_thr > self.partn.r_forc_thr:
                raise ValueError(
                    "[EventCache] search = True needs [pARTn] forc_thr <= r_forc_thr: "
                    "a search converged less than a refinement cannot stand for one"
                )
        if (
            self.eventsearch.style == "dimer"
            and self.dimer is not None
            and self.lammps is not None
        ):
            if "reuse_neighbor_list" not in self.dimer.model_fields_set:
                # The default is on only where the option is supported.
                self.dimer.reuse_neighbor_list = supports_neighbor_reuse(
                    search_pair_style(self.lammps)
                )
            elif self.dimer.reuse_neighbor_list:
                validate_dimer_neighbor_reuse(search_pair_style(self.lammps))
            if self.dimer.local_system:
                validate_dimer_eam_style(search_pair_style(self.lammps), "local_system")
        return self

    def _check_defect_volume(self) -> None:
        es = self.eventsearch
        if es.style not in ("py_artn", "dimer") or es.refine_style != "py_artn":
            raise ValueError(
                "Defect volumes require style = py_artn or dimer "
                "with refine_style = py_artn"
            )
        if es.style == "dimer":
            if self.dimer is None or not self.dimer.local_system:
                raise ValueError("Defect volumes require [Dimer] local_system = True")
            if self.dimer.force_backend != "lammps":
                raise ValueError(
                    "Defect volumes require [Dimer] force_backend = lammps"
                )
        if self.eventcache.enabled or self.control.recycle:
            raise ValueError(
                "An enabled defect_volume_mode requires [EventCache] enabled = False "
                "and [Control] recycle = False"
            )
        from .experimental import enabled

        if enabled(self, "local_basins"):
            # Local basins hold their own entry volume and refine live exits;
            # neither has been run with a whole-defect search volume.
            raise ValueError(
                "An enabled defect_volume_mode cannot run with "
                "[Experimental] local_basins"
            )
        if (
            self.control.engine != "lammps"
            or self.lammps is None
            or self.lammps.search_uses_kokkos
            or "gpu" in (self.lammps.cmdargs or []) + (self.lammps.search_cmdargs or [])
            or es.py_artn_force_backend != "lammps"
            or es.py_artn_force_predictor != "exact"
        ):
            raise ValueError(
                "An enabled defect_volume_mode needs exact CPU LAMMPS forces"
            )
        validate_dimer_eam_style(search_pair_style(self.lammps), "defect_volume_mode")
        if self.atomicenvironment.rnei <= 0 or not math.isfinite(
            self.atomicenvironment.rnei
        ):
            raise ValueError("An enabled defect_volume_mode needs finite positive rnei")

    def _check_adaptive_starts(self) -> None:
        cache, es = self.eventcache, self.eventsearch
        env = self.atomicenvironment
        if env.rcut is None or not (
            0 < env.rcut < float("inf") and 0 < env.rnei < float("inf")
        ):
            raise ValueError("Adaptive cache needs finite positive rcut and rnei")
        if (
            cache.centre != "move_atom"
            or cache.lookup_centre != "stored"
            or cache.search
            or cache.reverse
            or cache.reverse_from_hits
        ):
            raise ValueError(
                "Adaptive cache requires the move-atom centre, stored lookup, "
                "and no search or reverse entries"
            )
        if self.frozen_atoms is not None and self.frozen_atoms.region_type is not None:
            raise ValueError("Adaptive cache requires fixed frozen indices or species")
        if (
            cache.position_tol > 0.02
            or cache.radius != EventCacheConfig.model_fields["radius"].default
        ):
            raise ValueError(
                "Adaptive cache chooses its own radius and needs position_tol <= 0.02"
            )
        from .experimental import enabled

        if (
            (self.control.basin and not enabled(self, "adaptive_basins"))
            or self.control.recycle
            or self.control.bias
            or self.rateconstant.style != "constant"
        ):
            raise ValueError(
                "Adaptive cache needs constant rates without basins, recycling or bias"
            )
        if (
            es.refine_style != "py_artn"
            or self.py_artn_force_region != "full"
            or es.py_artn_force_backend != "lammps"
            or es.py_artn_force_predictor != "exact"
            or self.control.engine != "lammps"
        ):
            raise ValueError(
                "Adaptive cache needs refine_style = py_artn with exact full-system LAMMPS forces"
            )

    @model_validator(mode="after")
    def check_py_artn_force_backend(self) -> "Config":
        """Validate the Python ARTn predictor, Rust backend and potential settings.

        Startup checks the structure, table contents, ranks and built library
        in :func:`pykmc.engine.rust_eam.check_force_backend`.
        """
        es = self.eventsearch
        if es.py_artn_force_predictor != "exact" and es.py_artn_force_backend != "rust":
            raise ValueError(
                f"[EventSearch] py_artn_force_predictor = {es.py_artn_force_predictor} "
                "predicts Rust EAM forces and needs py_artn_force_backend = rust"
            )
        if es.py_artn_force_predictor == "chemgp" and self.py_artn_force_region == "av":
            raise ValueError(
                "[EventSearch] py_artn_force_predictor = chemgp is not validated on the "
                "active volume, whose buffer atoms move with zero force: use "
                "py_artn_forces = full, or py_artn_force_predictor = reuse"
            )
        if es.py_artn_force_backend != "rust":
            return self
        if "py_artn" not in (es.style, es.refine_style):
            raise ValueError(
                f"{RUST_BACKEND} sets the forces of Python ARTn, and neither style "
                "nor refine_style is py_artn"
            )
        if self.lammps is None:
            raise ValueError(f"{RUST_BACKEND} reads the potential from [Lammps]")
        rust_eam_potential(self.lammps)
        return self

    @model_validator(mode="after")
    def check_event_search_active_volume(self) -> "Config":
        """Check that ``rmov + rbuff`` is larger than ``rcut``."""
        es = self.eventsearch
        rcut = self.atomicenvironment.rcut
        if (
            es.defect_volume_mode == "off"
            and es.active_volume
            and rcut is not None
            and es.rmov + es.rbuff <= rcut
        ):
            raise ValueError(
                "Active Volume radius (rmov + rbuff) is smaller than cutoff radius. "
                "Please increase rmov or rbuff, or decrease rcut"
            )
        return self

    @model_validator(mode="after")
    def set_lammps_verbosity_default(self) -> "Config":
        """Propagate control.verbosity to lammps.verbosity when not explicitly set."""
        if self.lammps is not None and self.lammps.verbosity is None:
            self.lammps.verbosity = self.control.verbosity
        return self

    @model_validator(mode="after")
    def check_cu_pair(self) -> "Config":
        """Check the Cu pair options. A recorded run refuses, for example, bias and recycling."""
        c, search = self.control, self.eventsearch
        if c.cu_pair_run_id is None:
            if c.cu_check_paths:
                raise ValueError("The Cu path checks need cu_pair_run_id")
        if (c.cu_check_rotations or c.cu_unique_fast) and not c.cu_check_paths:
            raise ValueError(
                "cu_check_rotations and cu_unique_fast need cu_check_paths"
            )
        if c.cu_unique_all and not c.cu_unique_fast:
            raise ValueError("cu_unique_all needs cu_unique_fast")
        if c.cu_pair_run_id is None:
            return self
        if c.refine_thr is None or not 0 < c.refine_thr <= 1:
            raise ValueError("cu_pair_run_id needs 0 < refine_thr <= 1")
        if not c.seed:
            raise ValueError("cu_pair_run_id needs a nonzero seed")
        refused = {
            "[Control] basin": c.basin,
            "[Control] bias": c.bias,
            "[Control] recycle": c.recycle,
            "[Control] reference_table": c.reference_table,
            "[Control] visited_environments": c.visited_environments,
            "[Control] restart_file": c.restart_file,
            "[EventCache]": self.eventcache.enabled,
            "[EventSearch] active_volume": search.active_volume,
            "[EventSearch] defect_volume_mode": search.defect_volume_mode != "off",
            "[Reconstruction] preselect_directions": self.reconstruction.preselect_directions,
            "[RateConstant] style": self.rateconstant.style != "constant",
            "[EventSearch] style": (search.style, search.refine_style)
            != ("partn", "partn"),
            "[AtomicEnvironment] style": self.atomicenvironment.style != "cna/graph",
            "[IRA] added_copies = False": self.ira is None or not self.ira.added_copies,
            "[pARTn] r_delr_sad_thr = inf or nan": self.partn is not None
            and not math.isfinite(self.partn.r_delr_sad_thr),
        }
        used = [name for name, value in refused.items() if value]
        if used:
            raise ValueError(f"cu_pair_run_id cannot be used with {', '.join(used)}")
        return self

    @model_validator(mode="after")
    def check_experimental(self) -> "Config":
        """Refuse an experimental selection without its ``[Experimental]`` key."""
        from .experimental import check

        check(self)
        return self

    @model_validator(mode="after")
    def check_live_basins(self) -> "Config":
        """Refuse what a run holding live basins cannot honour.

        A live basin is raced in its own selection, which does not apply
        ``[Control] bias``, and a restart file does not carry a held draw.
        """
        if self.basin is None or not self.basin.one_event_placeholder:
            return self
        if self.control.bias:
            raise ValueError(
                "[Control] bias cannot be used with [Basin] one_event_placeholder: "
                "the live-basin selection does not apply the bias"
            )
        if self.control.restart_file is not None:
            raise ValueError(
                "[Control] restart_file cannot be used with [Basin] "
                "one_event_placeholder: a restart file does not carry held basins"
            )
        return self


def check_pypartn(config: Config) -> None:
    """Check for pypARTn at startup, separately from configuration validation.

    Raise ValueError if either search or refinement uses pARTn and the
    import fails. Python ARTn refinement with dimer or Python ARTn search
    can run without pypARTn.
    """
    needs = []
    if config.eventsearch.style == "partn":
        needs.append("style = partn")
    if config.eventsearch.refine_style == "partn":
        default = "refine_style" not in config.eventsearch.model_fields_set
        needs.append("refine_style = partn" + (" (the default)" if default else ""))
    if not needs:
        return
    try:
        import pypARTn  # noqa: F401
    except ImportError as err:
        raise ValueError(
            f"[EventSearch] {' and '.join(needs)} runs pARTn, which needs the pypARTn "
            f"module, and it does not import ({err}). Install pARTn (README), or set "
            "style = py_artn (or dimer) and refine_style = py_artn."
        ) from None


def get_nested_attr(obj: BaseModel, attr_path: str) -> Optional[Any]:
    """Retrieve a nested attribute from a Pydantic BaseModel.

    Parameters
    ----------
    obj : BaseModel
        The Pydantic BaseModel instance from which to retrieve the attribute.
    attr_path : str
        The dot-separated path to the nested attribute.

    Returns
    -------
    Optional[Any]
        The value of the nested attribute, or None if the attribute
        (or any part of its path) does not exist or is None.

    """
    for part in attr_path.split("."):
        if obj is None:
            return None
        obj = getattr(obj, part, None)
    return obj


def format_pydantic_errors(e: ValidationError) -> str:
    """Format Pydantic errors to be more readable.

    Parameters
    ----------
    e : ValidationError
        The pydantic error.

    Returns
    -------
    str
        Formatted error message.

    """
    messages = []
    for err in e.errors():
        # Find error informations
        location = ".".join(str(loc_part) for loc_part in err["loc"])
        msg = err.get("msg", "")
        typ = err.get("type", "")
        if "missing" in typ:
            # find section and field in error message
            parts = location.split(".")
            section = parts[0]
            field = parts[1]
            messages.append(f"Section '{section}' : field '{field}' is mandatory.")
        else:
            # brut error
            messages.append(f"{location} : {msg}")
    return "\n".join(messages)
