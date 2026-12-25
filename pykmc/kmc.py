"""Module for executing off-lattice kinetic Monte Carlo (KMC) simulations.

This module defines the `KMC` class.
"""

from pykmc import (
    NeighborsList,
    AtomicEnvironment,
    ActiveEventTable,
    Config,
    Reconstruction,
)
from collections import Counter
from functools import partial
from math import ceil, sqrt
from typing import TYPE_CHECKING
from .result import (
    Err,
    Ok,
    EventSearchOutput,
    KMCLoopInfo,
    ErrorInfo,
    ErrorType,
    Result,
    AtomicEnvironmentInfo,
    ReferenceEventSearchInfo,
    ReferenceValidEventsInfo,
    RefinementsInfo,
    EventRefinementOutput,
    ReconstructionOutput,
)
import ase.geometry
import numpy as np
from ase.io import write
from ase.io.trajectory import Trajectory
from ase import Atoms
from .algorithms import rejection_free
from .rng import draw_seed, resolve_seed, step_rng
import sys
import pandas as pd
import pickle
from scipy.spatial import cKDTree
from .initializer import Initializer
from .info_simulation import (
    event_search_log_line,
    info_atomic_environments,
    info_event_search_records,
    info_reference_event_searches,
    info_is_valid_reference_events,
    info_refinements,
    info_active_events,
    info_basin_events,
)
from .eventsearch import EventSearch, state_defect_volumes
from .refinement import (
    Refinement,
    displaced_outer_atoms,
    event_makes_hop,
    is_adaptive_cache,
    map_reference_event,
)
from .log import Colors
from .search_rules import move_atom
import time
from .utils import compute_delr, per_atom_displacement
import copy
from .basins.detection import DetectorThreshold
from .basins import BasinsGenericEvents
from .event_recycling import (
    DistanceRecycling,
    Recycling,
    ShellDisplacementRecycling,
)
from .bias import Bias
from .cu_pair import CuPairRun, Draw, retry_limits
from .experimental import in_use as experiments_in_use
from .experimental import step_hooks
from .step_hooks import HookChain

if TYPE_CHECKING:
    from .adaptive_cache import AdaptiveCache
    from .direction_selection import Decision
    from .event_cache import EventCache
    from .region.defect_volume import DefectVolumes


# NOTE can maybe reimplment tries if empty catalog
# TODO: Add reconstruction info


class KMC:
    """Manage and execute the Kinetic Monte Carlo (KMC) simulation.

    This class acts as the central controller coordinating all phases of the simulation:
    initialization, event search, event refinement, event selection, system updates,
    minimization, logging, and termination.

    Attributes
    ----------
    config : Config
        The parameters of the simulation.
    loggers : LogKMC
        Handle logging of simulation progress.
    system : System
        The atomic system.
    engine : Engine
        The E/F engine used.
    neighbors_list : NeighborsList
        Store neighbors of atoms in the system.
    atomic_environment : AtomicEnvironment
        Store atomic environment of atoms in the system
    reference_table : ReferenceEventTable
        Store generic events that can be apply to the system.
    visited_environment : set[str]
        Track atomic environments already explored. Those for which event searches as been previously done.
    total_energy : float
        The total energy of the system.

    """

    # No experimental hooks unless __init__ installs some.
    hooks = HookChain([])
    # No Cu record unless [Control] cu_pair_run_id is set
    cu_pair: CuPairRun | None = None

    def __init__(self, config: Config) -> None:
        self.config = config
        self.loggers = None
        self.system = None
        self.manager = None
        self.engine = None
        self.neighbors_list = None
        self.atomic_environment = None
        self.rate_constant = None
        self.event_search: EventSearch | None = None
        self._defect_volumes: "DefectVolumes | None" = None
        self._defect_environment: AtomicEnvironment | None = None
        self.reference_table = None
        self.visited_environments = None
        self.total_energy = None
        self.potential_energy = None
        self.active_table: ActiveEventTable | None = None
        self._pre_exec_positions: np.ndarray | None = None
        self.bias: Bias | None = None
        # Seed of the run (resolved in `run()`) and generator of the current step
        self.seed: int | None = None
        self.rng: np.random.Generator | None = None
        # Built in run() once the cell is known, if [EventCache] enabled.
        self.event_cache: EventCache | AdaptiveCache | None = None
        # Hooks of the experimental features turned on; none by default.
        self.hooks = HookChain(step_hooks(config))
        # Basin checks that found a low forward barrier but no known reverse.
        self.basin_reverse_not_known = 0
        self.hooks.attach(self)
        # The recycler decides what to carry over between KMC steps at
        # end-of-step; with no recycler the active table is cleared each
        # step (same observable behavior as prior releases).
        self.recycler: Recycling | None = None
        if self.config.control.recycle:
            if self.config.eventrecycling.style == "displacement":
                self.recycler = DistanceRecycling(
                    movement_thr=self.config.eventrecycling.movement_thr,
                    distance_thr=self.config.eventrecycling.distance_thr,
                )
            elif self.config.eventrecycling.style == "shell_displacement":
                self.recycler = ShellDisplacementRecycling(
                    shell_thr=self.config.eventrecycling.shell_thr,
                )

    def run(self) -> None:
        """Run the simulation."""
        # Initialize the simulation, KMC attributes and minimize the system
        # self._initialize()
        self.minimize_system()
        self.neighbors_list = NeighborsList(
            self.system,
            self.config.atomicenvironment.rnei,
            self.config.atomicenvironment.rcut,
        )
        self.atomic_environment = AtomicEnvironment(
            self.config.atomicenvironment.style,
            self.neighbors_list.neighbors_list["rnei"],
            self.neighbors_list.neighbors_list["rcut"],
            self.config.atomicenvironment.neighbors_add,
            coordination_threshold=self.config.atomicenvironment.coordination_threshold,
            types=self.system.types,
            coloring_mode=self.config.atomicenvironment.atom_coloring_mode,
        )
        self.inactive_ae = (
            AtomicEnvironment(
                style="region",
                region=self.config.inactive_atoms,
                positions=self.system.positions,
                atom_types=self.system.types,
            )
            if self.config.inactive_atoms is not None
            else None
        )
        self.frozen_ae = (
            AtomicEnvironment(
                style="region",
                region=self.config.frozen_atoms,
                positions=self.system.positions,
                atom_types=self.system.types,
            )
            if self.config.frozen_atoms is not None
            else None
        )
        if (
            self.config.eventcache.enabled
            and self.config.eventcache.strategy != "direct"
        ):
            from .adaptive_cache import AdaptiveCache

            self.event_cache = AdaptiveCache(
                self.config, self.system.cell, self.system.pbc
            )
        elif self.config.eventcache.enabled:
            from .event_cache import EventCache

            self.event_cache = EventCache(
                self.config.eventcache,
                self.config.reconstruction.saddle_disp_thr,
                self.system.cell,
                self.system.pbc,
                self.config.atomicenvironment.rcut,
            )
        if self.config.eventcache.enabled:
            options = self.config.eventcache
            self.loggers.info("log", f"Event cache strategy = {options.strategy}")
            if (
                options.strategy == "direct"
                and "strategy" not in options.model_fields_set
            ):
                message = (
                    "[EventCache] strategy omitted. Direct reuse is active and can "
                    "supply stored barriers. Set strategy explicitly to confirm this choice."
                )
                self.loggers.warning("log", message)
                print(f"WARNING {message}", file=sys.stderr)
        if (
            self.config.ira is not None
            and self.config.ira.added_copies
            and self.config.reconstruction.preselect_directions
        ):
            self.loggers.warning(
                "log", "[IRA] added_copies: left out with preselect_directions"
            )
        experiments = experiments_in_use(self.config)
        if experiments:
            self.loggers.warning(
                "log", "Experimental features active: " + ", ".join(experiments)
            )
        self.hooks.setup()
        # Set new positions to all sessions/engine :
        self.manager.broadcast("set_positions", positions=self.system.positions)

        if self.config.control.cu_pair_run_id is not None:
            workers = self.manager.broadcast("native_libraries")
            self.cu_pair = CuPairRun(self.config, self.system, workers)

        if self.config.control.restart_file is None:
            # Write initial step to file
            self._append_snapshot_to_trajectory()
            self._check_cu_pair()
            last_step = 0
            total_time = 0.0

        else:  # read restart file
            self.loggers.info("log", ":=> Reading restart file")
            restart_info = np.load(self.config.control.restart_file)
            last_step = restart_info["last_step"]
            total_time = restart_info["last_time"]
            # Shift the logger start time so that Wall(s) and CPU(s) continue
            self.loggers._start_wall_time -= restart_info["total_wall_time"]
            self.loggers.info(
                "log",
                ":=> last step = {}, last_end_time = {}ps".format(
                    last_step, total_time
                ),
            )

        # Random seed: every random draw of step N comes from step_rng(seed, N)
        self.seed = self._get_seed()
        self.loggers.info("log", ":=> Random seed = {}".format(self.seed))

        # LOOP KMC PARAMETERS
        nkmc_steps = self.config.control.n_steps
        last_step += 1
        if is_adaptive_cache(self.event_cache):
            self.event_cache.step = int(last_step)

        # Build the persistent active event table once, with the recycler
        # plugin (built in __init__) attached.
        self.active_table = ActiveEventTable(
            self.config, recycler=self.recycler, rate_constant=self.rate_constant
        )

        # KMC LOOP
        # Set when a hook refuses a step: that step did not complete.
        refused = False
        for step in range(last_step, nkmc_steps + last_step):
            start_real = time.time()
            self.rng = step_rng(self.seed, step)
            # The refinements of added copies draw from their own stream
            self.added_rng = np.random.default_rng([self.seed, step, 1])
            if is_adaptive_cache(self.event_cache):
                # The adaptive cache's comparison sampling has its own stream of
                # the step, so it shifts none of the step's other draws.
                self.event_cache.sampling = step_rng(self.seed, step).spawn(1)[0]
            # Positions at the end of the previous step, for the displacement output
            step_start_positions = self.system.positions.copy()

            self.loggers.info(
                "log",
                "{}{}Step : {}{}".format(
                    Colors.BOLD.value, Colors.YELLOW.value, step, Colors.RESET.value
                ),
            )

            # == Find Current atomic environments that has not been visited ==
            new_environments = self.get_new_environments()

            if self.config.control.recycle and len(self.active_table.table) > 0:
                self.loggers.info(
                    "log",
                    "\t :=> Recycling {} events from the previous step".format(
                        len(self.active_table.table)
                    ),
                )

            # == FIND NEW GENERIC EVENTS ==
            central_atoms, event_search = self.search_new_environments(new_environments)
            event_search_records = self.log_event_searches(
                central_atoms, event_search.results
            )

            # == ADD NEW GENERIC EVENTS TO REFERENCE EVENT TABLE ==
            ##=>Check if the event is valid, ie if not already present and has a valid energy barrier if yes add it to the reference table
            search_results = event_search.get_successes_results()
            if self.inactive_ae is not None:
                # discard events whose forward or backward key atom is inactive
                inactive_set = set(self.inactive_ae.get_atoms_with_id("in"))
                search_results = [
                    r
                    for r in search_results
                    if r.move1_atom_index not in inactive_set
                    and r.move2_atom_index not in inactive_set
                ]
            results_is_valid_events = self.add_reference_events(search_results)
            if (
                self.event_cache is not None
                and not is_adaptive_cache(self.event_cache)
                and self.event_cache.search
            ):
                # The refinement stores each at its own move atom.
                self.event_cache.searched = search_results

            ##=>Close simulation if no events in the reference table
            if len(self.reference_table.table) == 0:
                self.loggers.error(
                    "log",
                    "No events have been found, empty reference events table. \n \tTry to increase nsearch or saddle point search algorithm's parameters. \n \tClosing the simulation.",
                )
                self._close("no_events")

            # == Update variables ==
            l_ids = list(set(self.atomic_environment.atomic_environment_list))
            self.visited_environments.update(
                set(l_ids).difference(self.visited_environments)
            )
            # == Refinement ==
            ##=>Subset of reference_event_table with generic event that can be apply to the current step (ie event_id in atomic environment)
            subset_reference_event_table = self.reference_table.has_id_subset_table(
                self.atomic_environment.atomic_environment_list
            )
            ##=>Refines all event in subset (skipping (atom, ref_event) pairs already carried over)
            refinement = self.execute_refinements(
                subset_reference_event_table,
                existing_pairs=self.active_table.existing_pairs(),
            )

            # == ADD ACTIVE EVENT TO ACTIVE EVENT TABLE ==
            # The persistent self.active_table is extended in place; recycled
            # rows from the previous step are already present.
            self.add_active_events(refinement.get_successes_results())
            active_table = self.active_table
            active_table.incomplete |= getattr(refinement, "added_pairs", set())

            self.hooks.before_selection(total_time)
            if self.config.reconstruction.preselect_directions:
                # Local duplicate removal can discard a distinct outer saddle
                # or the valid copy of a placement before either is checked.
                decision = self._select_direction(active_table)
            else:
                self._deduplicate(active_table)
                if self.cu_pair is not None:
                    self._settle_cu_pair(refinement, subset_reference_event_table)
                decision = self.reconstruction(active_table)

            # == Update System ==
            (
                result_reconstruction,
                delta_t,
                ktot,
                idx_selected_event,
                err_reference,
                err_ae,
            ) = decision
            if self.hooks.stopped():
                refused = True
                break
            events_info = info_active_events(
                self.system.types, self.reference_table, active_table
            )
            # Refs purged this step; the orphan eviction is deferred until after
            # the recycling prune below (see the drop_orphans call there).
            removed_refs: set[int] = set()
            if len(err_reference) != 0:
                self.loggers.info(
                    "log",
                    "\t :=> Removing reference event from which reconstruction failed.",
                )
                removed_refs = self.reference_table.remove(list(set(err_reference)))
                if self.event_cache is not None:
                    self.event_cache.purge(removed_refs)
                self.hooks.purge(removed_refs)
                self.loggers.info(
                    "log",
                    "\t :=> Removing topology from known environments from which reconstruction failed.",
                )
                self.visited_environments = self.visited_environments.difference(
                    set(err_ae)
                )
            sorted_selected_event, events_info = events_info.output_msg(
                idx_selected_event
            )

            # INFO :
            self.loggers.events_file_step_first_line("events", step)
            self.loggers.events_applicable_info_line("events", sorted_selected_event)
            self.loggers.info("events", events_info)

            # TODO: Temporary, need to unified kmc main loop and basin operations
            detector = DetectorThreshold()
            # Pre-execution snapshot for event recycling (needed before update_positions below)
            if self.config.control.recycle:
                self._pre_exec_positions = self.system.positions.copy()
                # IF selected event shows we are in a basin
            triggered = bool(
                self.config.control.basin
                and self.hooks.basin_detection_allowed()
                and detector.detect(
                    active_table.table.iloc[idx_selected_event],
                    self.reference_table.table,
                    self.config.basin.energy_thr,
                    True,
                )
            )
            if getattr(detector, "reverse_not_known", 0):
                self._note_reverse_not_known()
            hooked_dt = self.hooks.basin_step(
                step,
                total_time,
                delta_t,
                (idx_selected_event, result_reconstruction, active_table),
                triggered,
            )
            if hooked_dt is not None:
                # A hook moved the system through a basin. Recycling and the
                # reverse cache stay off, as on the loop's own basin step.
                delta_t = hooked_dt
                prune_detach_recycler = True
                if self.event_cache is not None and self.event_cache.reverse:
                    self.event_cache.reverse_not_stored("basin")
            elif triggered:
                self.loggers.info("log", "\t :=> System is in a Basin.")
                self.hooks.basin_observed(
                    step,
                    active_table.table.iloc[idx_selected_event],
                    result_reconstruction,
                )
                self.loggers.info("log", "\t :=> Exploring the Basin.")
                # get basin info/explore
                basin = BasinsGenericEvents(
                    self.config,
                    self.reference_table,
                    self.visited_environments,
                    self.manager,
                    rate_constant=self.rate_constant,
                    loggers=self.loggers,
                    rng=self.rng,
                )
                self.hooks.basin_built(
                    basin, active_table.table.iloc[idx_selected_event]
                )
                self.system.update_positions(
                    result_reconstruction.ok_value().min1_positions
                )
                result_basin = basin.execute(self.system)
                self.hooks.basin_executed(basin, step, result_basin)
                if result_basin.is_ok():  # Basin did no fail
                    # move system to a state connected to the exit_state
                    self.system.update_positions(
                        result_basin.ok_value().initial_system_positions
                    )
                    self.neighbors_list = basin.states[
                        result_basin.ok_value().from_state
                    ].neighbors_list
                    # construct new active table with only event : new_actual_state - > exit_state
                    tmp_active_table = ActiveEventTable(
                        self.config, rate_constant=self.rate_constant
                    )
                    tmp_event = EventRefinementOutput(
                        central_atom_index=result_basin.ok_value().central_atom,
                        saddle_positions=result_basin.ok_value().saddle_positions,
                        E_saddle=-1,
                        min2_positions=result_basin.ok_value().final_positions,
                        dE_forward=result_basin.ok_value().energy_barrier,
                        num_reference_event=result_basin.ok_value().num_reference_event,
                    )
                    tmp_active_table.add_events(tmp_event, self.reference_table)
                    # reconstruct event
                    result_basin_reconstruction = self._reconstruction_active_event(
                        0, tmp_active_table
                    )
                    if result_basin_reconstruction.is_ok():
                        self.system.update_positions(
                            result_basin_reconstruction.ok_value().min2_positions
                        )
                        self.total_energy = (
                            result_basin_reconstruction.ok_value().min2_etot
                        )
                        delta_t = result_basin.ok_value().t_exit
                        ktot = result_basin.ok_value().k_tot
                        self._record_adaptive_draw(active_table, idx_selected_event)
                        idx_selected_event = 0
                        active_table.table = tmp_active_table.table

                        # INFO
                        idx_exit_event, basin_info = info_basin_events(
                            self.system.types,
                            self.reference_table,
                            basin.connectivity_table,
                            result_basin.ok_value().exit_state,
                        )
                        idx_exit_event, basin_info = basin_info.output_msg(
                            idx_exit_event
                        )
                        self.loggers.events_basin_info_line("events", idx_exit_event)
                        self.loggers.info("events", basin_info)

                    else:
                        self.loggers.info(
                            "log",
                            "\t :=> Reconstruction Exit State Basin fails with error {}, back to original event".format(
                                result_basin_reconstruction.err_value()
                            ),
                        )
                        self.system.update_positions(basin.states[0].system.positions)
                        self.system.update_positions(
                            result_reconstruction.ok_value().min2_positions
                        )
                        self.total_energy = result_reconstruction.ok_value().min2_etot
                else:
                    self.loggers.info(
                        "log",
                        "\t :=> Basin fails with error : {}, back to original event".format(
                            result_basin.err_value()
                        ),
                    )
                    self.system.update_positions(
                        result_reconstruction.ok_value().min2_positions
                    )
                    self.total_energy = result_reconstruction.ok_value().min2_etot
                if basin.connectivity_table is not None:
                    basin.connectivity_table.save(
                        "basin_connectivity_" + str(step) + ".pickle"
                    )
                    self.hooks.basin_saved(basin, step)
                # Basin super-event spans many atoms; recycling is deferred (the
                # prune below runs with the recycler detached).
                prune_detach_recycler = True
                if (
                    self.event_cache is not None
                    and not is_adaptive_cache(self.event_cache)
                    and self.event_cache.reverse
                ):
                    self.event_cache.reverse_not_stored("basin")
            else:
                initial_energy = self.total_energy
                self.system.update_positions(
                    result_reconstruction.ok_value().min2_positions
                )
                self.total_energy = result_reconstruction.ok_value().min2_etot
                prune_detach_recycler = False
                if (
                    self.event_cache is not None
                    and not is_adaptive_cache(self.event_cache)
                    and self.event_cache.reverse
                ):
                    self._store_reverse_event(
                        active_table.table.loc[idx_selected_event],
                        step_start_positions,
                        initial_energy,
                    )
            if self.hooks.stopped():
                refused = True
                break
            total_time += delta_t * 10**-12  # time is in seconds

            # Atomic displacements since the previous step
            step_disp = per_atom_displacement(
                step_start_positions,
                self.system.positions,
                self.system.cell,
                self.system.pbc,
            )
            moved = step_disp > self.config.control.disp_thr

            ###=> Synchronise all lammps instances with new positions
            self.manager.broadcast("set_positions", positions=self.system.positions)
            ##=>Minimize

            # == Log informations ==
            atomic_environment_info = self.get_info_atomic_environments(
                new_environments
            )
            reference_event_searches_info = self.get_info_reference_event_searches(
                event_search.results
            )
            is_valid_events_info = self.get_info_is_valid_reference_events(
                results_is_valid_events
            )
            refinements_info = self.get_info_refinements(refinement.results)
            refinements_info.n_run = refinement.n_run
            kmc_loop_info = KMCLoopInfo(
                step=step,
                atomic_environment_info=atomic_environment_info,
                reference_event_searches_info=reference_event_searches_info,
                valid_event_info=is_valid_events_info,
                refinements_info=refinements_info,
                event_cache_info=self._cache_step_info(
                    active_table, idx_selected_event
                ),
                reference_event_searches=event_search_records,
            )
            self.loggers.info("info", kmc_loop_info.output_msg())

            elapsed_real = time.time() - start_real

            self.loggers.table_line_info_kmc(
                "output",
                step,
                delta_t * 10**-12,
                total_time,
                self.total_energy,
                active_table.table.loc[idx_selected_event].at["energy_barrier"],
                active_table.table.loc[idx_selected_event].at["num_reference_event"],
                active_table.table.loc[idx_selected_event].at["k"],
                ktot,
                step_disp.max(),
                step_disp[moved].sum(),
                int(moved.sum()),
                elapsed_real,
            )

            if self.cu_pair is not None:
                self.cu_pair.accept(
                    Draw(step, idx_selected_event, delta_t, ktot, total_time),
                    active_table.table,
                    step_start_positions,
                    result_reconstruction.ok_value(),
                    self.system.positions,
                )

            # == Event recycling: prune the active table for the next step ==
            # Must run AFTER the step log above, which reads the executed event's
            # row; with no recycler (recycle = False, the default) the prune clears
            # the whole table and the lookup would raise KeyError.
            if prune_detach_recycler:
                saved_recycler = self.active_table.recycler
                self.active_table.recycler = None
                self.active_table.prune_for_recycling(
                    idx_selected_event,
                    self.system,
                    self._pre_exec_positions,
                )
                self.active_table.recycler = saved_recycler
            else:
                self.active_table.prune_for_recycling(
                    idx_selected_event,
                    self.system,
                    self._pre_exec_positions,
                )
                if self.config.control.recycle:
                    self.loggers.info(
                        "log",
                        "\t :=> {} events flagged for recycling".format(
                            len(self.active_table.table)
                        ),
                    )

            # == Evict active rows orphaned by this step's reference purge ==
            # Deferred to here on purpose: the step log, detector.detect and the
            # recycling prune all read the POSITIONAL idx_selected_event, and the
            # executed row may itself share the purged ref with a sibling that
            # failed reconstruction. Evicting (and reset_index) in the purge block
            # would shift or drop that row; after the prune it only removes the
            # orphans carried into the next step.
            n_evicted = self.active_table.drop_orphans(removed_refs)
            if n_evicted:
                self.loggers.info(
                    "log",
                    "\t :=> Evicted {} orphaned active event(s) after reference purge.".format(
                        n_evicted
                    ),
                )

            # == Update variables ==
            self.neighbors_list = NeighborsList(
                self.system,
                self.config.atomicenvironment.rnei,
                self.config.atomicenvironment.rcut,
            )
            self.atomic_environment = AtomicEnvironment(
                self.config.atomicenvironment.style,
                self.neighbors_list.neighbors_list["rnei"],
                self.neighbors_list.neighbors_list["rcut"],
                self.config.atomicenvironment.neighbors_add,
                coordination_threshold=self.config.atomicenvironment.coordination_threshold,
                types=self.system.types,
                coloring_mode=self.config.atomicenvironment.atom_coloring_mode,
            )
            self.inactive_ae = (
                AtomicEnvironment(
                    style="region",
                    region=self.config.inactive_atoms,
                    positions=self.system.positions,
                    atom_types=self.system.types,
                )
                if self.config.inactive_atoms is not None
                else None
            )
            self.frozen_ae = (
                AtomicEnvironment(
                    style="region",
                    region=self.config.frozen_atoms,
                    positions=self.system.positions,
                    atom_types=self.system.types,
                )
                if self.config.frozen_atoms is not None
                else None
            )

            # == Save Reference Table and List visited environment :
            self._save()
            self._append_snapshot_to_trajectory()
            del active_table
            # == Check if only cristalline environments ==
            self._check_cu_pair()
            if set(list(self.atomic_environment.atomic_environment_list)) == {
                "crystal"
            }:
                self.loggers.info("log", ":=> Only atoms with cristalline environment")
                self._close()
            if (
                self.config.control.max_physical_time is not None
                and self.config.control.max_physical_time * 1e-12 <= total_time
            ):
                self.loggers.info(
                    "log",
                    ":=> Maximum physical time reached ({} ps).".format(
                        self.config.control.max_physical_time
                    ),
                )
                self._close("time_limit")
        if refused:
            # A restart file would name the refused step as completed.
            self.loggers.error(
                "log",
                f":=> Run stopped at step {step} by a refused step; "
                "no restart file written.",
            )
        else:
            self._save_restart_file(step, total_time)
        self._close("refused" if refused else "step_limit")

    def get_new_environments(self) -> list[str]:
        """Get atomic environments of the current system that has not been already explored.

        Returns
        -------
        list[str]
            The atomic environments of the current system that are encounter for the first time.

        """
        new_environments = self.atomic_environment.get_new_environments(
            self.visited_environments
        )
        self.loggers.info(
            "log",
            "\t :=> {} new atomic environments found".format(len(new_environments)),
        )
        return new_environments

    def search_new_environments(
        self, new_environments: list[str]
    ) -> tuple[list[int], EventSearch]:
        """Run the legacy requests first, then any scaled supplement in the same batch.

        The legacy sites and their task seeds come from the step generator, as
        with ``search_budget = legacy``. The supplement's sites and seeds come
        from the step generator's child stream 1 and draw nothing from it.
        """
        es = self.config.eventsearch
        atoms = self.central_atoms_research(new_environments, es.nsearch)
        if es.search_budget == "legacy" or not atoms:
            return atoms, self.execute_event_searches(atoms)

        volumes = self.defect_volumes
        assert volumes is not None and es.C_ref is not None and es.B_max is not None
        counts = Counter(atoms)
        new = set(new_environments)
        assert self.atomic_environment is not None
        labels = self.atomic_environment.atomic_environment_list
        inactive = self._inactive_sites()
        assert self.rng is not None
        # Child 0 of the step is the adaptive cache's sampling stream.
        budget = self.rng.spawn(2)[1]
        extras = []
        for component in volumes.components:
            # A shared label can draw all its legacy sites in a different
            # component. Eligibility follows the label, not the drawn sites.
            sites = sorted(i for i in component - inactive if labels[i] in new)
            if not sites:
                continue
            legacy = sum(counts[i] for i in component)
            # Multiply before dividing to keep perfect squares exact. For
            # example, ceil(100 * sqrt(121 / 100)) would overcount by one.
            target = ceil(
                sqrt(es.nsearch**2 * max(es.C_ref, len(component)) / es.C_ref)
            )
            needed = min(es.B_max, target) - legacy
            if needed > 0:
                extras.extend(budget.choice(sites, size=needed).tolist())
        atoms.extend(extras)
        seeds = tuple(draw_seed(budget) for _ in extras)
        return atoms, self.execute_event_searches(atoms, supplemental_seeds=seeds)

    def _inactive_sites(self) -> set[int]:
        """Return sites excluded from both legacy and supplemental searches."""
        return (
            set(self.inactive_ae.get_atoms_with_id("in"))
            if self.inactive_ae is not None
            else set()
        )

    def central_atoms_research(
        self, new_environments: list[str], nsearch: int
    ) -> list[int]:
        """Generate list of central atoms on which we gonna perform generic event searches for the reference table.

        For each new environment it adds nseach atoms having that environment to the list.

        Parameters
        ----------
        new_environments : list[str]
            List of atomic environment ID.
        nsearch : int
            Number of searches per atomic environment.

        Returns
        -------
        list[int]
            List of central atoms

        Raises
        ------
        IndexError
            If no atoms are found for a given environment, rng.choice will raise an IndexError.

        """
        central_atom_research_list = []
        inactive_set = self._inactive_sites()
        # for each atomic environment hash in new_environment
        for env in new_environments:
            # find all index having that hash
            tmp1 = [
                i
                for i, e in enumerate(self.atomic_environment.atomic_environment_list)
                if e == env
            ]
            if inactive_set:
                tmp1 = [i for i in tmp1 if i not in inactive_set]
            if not tmp1:
                continue  # no eligible atoms for this environment
            # Randomly choose nsearch atoms that have that environment
            tmp2 = [int(self.rng.choice(tmp1)) for _i in range(nsearch)]
            central_atom_research_list += tmp2
        return central_atom_research_list

    @property
    def defect_volumes(self) -> "DefectVolumes | None":
        """Share one selection per group until the next relaxed state.

        Both the initializer and the step loop rebuild AtomicEnvironment at
        the minimum. Temporary mapped saddles leave this object unchanged.
        A state with no new searches can still refine stored events.
        """
        if getattr(self.config.eventsearch, "defect_volume_mode", "off") == "off":
            return None
        if (
            self._defect_volumes is None
            or self._defect_environment is not self.atomic_environment
        ):
            self._defect_volumes = state_defect_volumes(
                self.config, self.system, self.atomic_environment, self.manager
            )
            self._defect_environment = self.atomic_environment
        return self._defect_volumes

    def execute_event_searches(
        self,
        central_atom_research_list: list[int],
        *,
        supplemental_seeds: tuple[int, ...] = (),
    ) -> EventSearch:
        """Execute an event search for each atom index in central_atom_research_list.

        Parameters
        ----------
        central_atom_research_list : list[int]
            The list of atom index on which we want to perform and event search.
        supplemental_seeds : tuple[int, ...]
            Independent seeds for the supplemental suffix of this batch.

        Returns
        -------
        EventSearch
            The completed batch, retaining its results and centering cell for later use.

        """
        self.event_search.execute(
            central_atom_research_list,
            self.system,
            self.manager,
            self.loggers,
            rng=self.rng,
            defect_volumes=self.defect_volumes,
            supplemental_seeds=supplemental_seeds,
        )
        # execute replaces the result list and cell on each call. Keep this
        # batch's references while sharing the configured strategy.
        return copy.copy(self.event_search)

    def log_event_searches(
        self,
        central_atoms: list[int],
        results: list[Result[EventSearchOutput, ErrorInfo]],
    ) -> list[dict]:
        """Write one log line per event search and return the searches' records.

        The lines are written at debug level, so only with verbosity 2. The
        records go to the info file at the end of the step. With verbosity 0
        the info file is not written, so no record is built.

        Parameters
        ----------
        central_atoms : list[int]
            Central atom of each search, in request order.
        results : list[Result[EventSearchOutput, ErrorInfo]]
            Result of each search, in the same order.

        Returns
        -------
        list[dict]
            One record per search (see
            :func:`pykmc.info_simulation.info_event_search_records`).

        """
        if self.config.control.verbosity == 0:
            return []
        records = info_event_search_records(central_atoms, results)
        for record in records:
            self.loggers.debug("log", event_search_log_line(record))
        return records

    def add_reference_events(
        self, events: list[EventSearchOutput]
    ) -> list[pd.DataFrame]:
        """Add events to the reference table.

        Parameters
        ----------
        events : list[EventSearchOutput]
            List containing EventSearchOutput dataclass of successful events.

        Returns
        -------
        list[pd.DataFrame]
            List of event dataframe that has been added to the reference event table.

        """
        results_is_valid_events = self.reference_table.add_events(events)
        self.loggers.info(
            "log",
            "\t :=> Adding {} events to the reference table".format(
                len([e for e in results_is_valid_events if e.is_ok()])
            ),
        )
        return results_is_valid_events

    def _deduplicate(self, active_table: ActiveEventTable) -> None:
        """Remove repeated placements before the rates are summed."""
        active_table.remove_duplicates(
            self.system.cell,
            self.neighbors_list,
            reconstruct=partial(self._reconstruction_active_event, before_draw=True),
            positions=self.system.positions,
            pbc=self.system.pbc,
            log=partial(self.loggers.info, "log"),
        )
        self.loggers.info(
            "log",
            "\t :=> {} active events after removing duplicates.".format(
                len(active_table.table)
            ),
        )

    def _settle_cu_pair(self, refinement: Refinement, subset: pd.DataFrame) -> None:
        """Check the list of a Cu pair before the draw, and hold it if in doubt.

        Verified repeats and failed placements are settled first. More events are
        refined if the list that is left does not meet ``refine_thr``. A list in doubt
        gets two more chances, one after the other, each only if it is still in doubt:
        rotations whose refinement failed are tried again, and a lost way back of the
        last hop is refined from the saddle of that hop. What they give joins the
        list, which is then built and judged again by the same rules. A candidate of a
        second try that is no exit of this minimum in the settled list is taken out again,
        and the list is built and judged without it before the other chance is used. One
        that stays counts like any other row. It can bring the share of a lost way back
        under the limit, but the way back is tried all the same if a list of this step was
        flagged for it. A row that failed in one list has to be settled in the next ones.
        """
        run, active = self.cu_pair, self.active_table
        assert run is not None and active is not None
        minimum = self.system.positions.copy()
        labels = len(set(self.atomic_environment.atomic_environment_list))
        reconstruct = partial(self._reconstruction_active_event, before_draw=True)

        def relax(positions: np.ndarray) -> np.ndarray:
            return self.manager.group_minimize_with_results(
                config=self.config, positions=positions, types=self.system.types
            )[0]

        run.rescued = []
        run.carry_failures(first=True)
        lost = False
        chances = iter((self._retry_cu_turns, self._refine_cu_way_back))
        while True:
            run.remove_repeats(
                active, minimum, labels, reconstruct, self._refine_further, relax
            )
            cut = run.further_cut(refinement, subset, active)
            if cut is not None:
                refinement.lower_cut(subset, self.total_energy, cut)
            else:
                run.note_placements(refinement, subset, active)
                run.inspect(active, minimum, labels, reconstruct)
                lost |= run.misses_way_back()
                refused = run.refused_retries(active, minimum, reconstruct)
                if refused:
                    refinement.withdraw(refused)
                    for (atom, reference, _), error in refused.items():
                        self.loggers.info(
                            "log",
                            "\t :=> Cu Frenkel pair: second try of reference event "
                            f"{reference} at atom {atom} taken out: {error.message}",
                        )
                elif run.drops_way_back(active, minimum, reconstruct):
                    refinement.results = [
                        r
                        for r in refinement.results
                        if not (r.is_ok() and r.ok_value().rescued)
                    ]
                elif run.failed_late:
                    self.loggers.info(
                        "log",
                        "\t :=> Cu Frenkel pair: a slow event failed when it was tried as "
                        "the way back of the last hop, so the list is settled with it",
                    )
                # Stops at the first chance that adds a candidate
                elif (run.review["flagged"] or lost) and any(
                    chance(refinement, subset) for chance in chances
                ):
                    # The list was complete without that candidate, so what it causes
                    # from here on leaves the random numbers of the draw as they are
                    refinement.rng = self.added_rng
                else:
                    break
            run.carry_failures()
            active.table = active.table.iloc[0:0].drop(
                columns=["added", "checked", "failed", "rescued", "retried"],
                errors="ignore",
            )
            self.add_active_events(refinement.get_successes_results())
            self._deduplicate(active)
        for kind, rate in run.warned_rates().items():
            self.loggers.warning(
                "log",
                f"Cu Frenkel pair: {kind.replace('_', ' ')}, "
                f"{rate:.3g} of {active.table.k.sum():.3g} ps^-1",
            )
        if run.hold and run.review["flagged"]:
            self._hold_cu_pair()

    def _retry_cu_turns(self, refinement: Refinement, subset: pd.DataFrame) -> bool:
        """Refine the failed rotations of a Cu pair again, under wider limits.

        Return whether that gave a candidate. The record of the try keeps the first
        reason of each failure, and the placements of the step get the last one.
        """
        run, active = self.cu_pair, self.active_table
        assert run is not None and active is not None
        failed = run.failed_turns()
        if not failed:
            return False
        assert self.config.partn is not None
        limits = retry_limits(self.config.partn)
        found = refinement.retry(subset, self.total_energy, failed, limits)
        run.rescued.append(dict(kind="retry", placements=failed, found=found))
        self.loggers.info(
            "log",
            f"\t :=> Cu Frenkel pair: list in doubt, {len(failed)} failed rotations "
            f"refined again, {found} found",
        )
        if not found:
            run.note_failures_again(refinement, subset, active)
        return found > 0

    def _refine_cu_way_back(self, refinement: Refinement, _: pd.DataFrame) -> bool:
        """Refine the lost way back of the last hop from the saddle of that hop.

        The step before executed the path over this saddle and relaxed the other minimum,
        so this needs no label of the present environment. If that row was marked ``F``,
        its saddle can be the mapped one of its event, not refined at its atom before. The
        way back is refined here all the same. It is centred on the atom that moves most
        from this minimum to the saddle, which need not be the atom of the hop, and named
        after the stored reverse of the event, if that makes this very hop. It becomes a
        candidate only if its own reconstruction undoes the hop. Return whether it does.
        """
        run, system = self.cu_pair, self.system
        assert run is not None
        lost = run.lost_way_back()
        if lost is None:
            return False
        hop, hop_atom, saddle, start = lost
        events = self.reference_table.table.set_index("idx_ref")
        link = events.at[hop, "idx_backward"] if hop in events.index else None
        if pd.isna(link) or int(link) not in events.index:
            return False
        reverse = int(link)
        atom = move_atom(system.positions, saddle, system.cell, system.pbc)
        if run.hop_returned(system.positions):
            fault = "the last hop ended at the minimum it started from"
        elif event_makes_hop(
            self.config, system, atom, events.loc[reverse], saddle, start
        ):
            refinement.n_run += 1  # one job, whatever becomes of it
            result, fault = self._refine_from_hop(atom, reverse, saddle, start)
        else:
            fault = (
                "the stored reverse of the event does not lead back over this saddle"
            )
        entry = dict(
            kind="way_back",
            hop_reference=hop,
            hop_atom=hop_atom,
            reference=reverse,
            atom=atom,
            found=fault is None,
        )
        run.rescued.append(entry if fault is None else entry | dict(reason=fault))
        self.loggers.info(
            "log",
            "\t :=> Cu Frenkel pair: list in doubt, way back of the last hop from its "
            f"saddle {'found' if fault is None else f'not found: {fault}'}",
        )
        if fault is None:
            refinement.results.append(result)
        return fault is None

    def _refine_from_hop(
        self, atom: int, reverse: int, saddle: np.ndarray, start: np.ndarray
    ) -> tuple[Result[EventRefinementOutput, ErrorInfo], str | None]:
        """Refine the way back to ``start`` from ``saddle``, as a row of event ``reverse``.

        Return the result, and why it is not that way back, or None if it is.
        """
        run, active, system = self.cu_pair, self.active_table, self.system
        assert run is not None and active is not None
        neighbors = np.asarray(self.neighbors_list.get_neighbors("rcut", atom), int)
        limit = self.config.reconstruction.saddle_disp_thr
        outer, shift = displaced_outer_atoms(system, saddle, neighbors, limit)
        result = self.manager.partn_refine(
            config=self.config,
            central_atom_idx=atom,
            positions=system.positions + shift,
            types=system.types.copy(),
            saddle_idx=np.union1d(neighbors, outer).astype(int),
            zseed=draw_seed(self.added_rng),
        ).result()
        if not result.is_ok():
            return result, "the refinement gave no saddle"
        event = result.ok_value()
        whole = event.saddle_positions
        outer, shift = displaced_outer_atoms(system, whole, neighbors, limit)
        event.dE_forward = event.E_saddle - self.total_energy
        event.saddle_positions = whole[neighbors]
        event.min2_positions = ase.geometry.wrap_positions(
            start[neighbors], cell=system.cell, pbc=system.pbc
        )
        event.outer_atoms = outer
        event.outer_saddle_displacements = shift[outer]
        event.neighbors = neighbors
        event.shell_positions = system.positions[neighbors].copy()
        event.num_reference_event = reverse
        event.rescued = True
        reconstruct = partial(self._reconstruction_active_event, before_draw=True)
        row = active.build_event_series(event).rename(0)
        return result, run.way_back_fault(row, whole, system.positions, reconstruct)

    def _hold_cu_pair(self) -> None:
        """End a Cu pair run on a list in doubt, before time passes."""
        assert self.cu_pair is not None and self.active_table is not None
        self.cu_pair.keep_held(self.active_table, self.system.positions)
        reason = (
            "the drawn exit failed. No time passed. See rejected in"
            if self.cu_pair.rejected
            else "the list of this step is in doubt. No draw was made. See"
        )
        self.loggers.error(
            "log", f"Cu Frenkel pair: {reason} held_step in cu_pair.json."
        )
        self._save()
        self._close("unresolved")

    def _refine_further(
        self, active_table: ActiveEventTable, labels: list[int]
    ) -> list[tuple[np.ndarray, float] | None]:
        """Refine rows from their own saddles to a tenth of the force limit.

        Return the saddle of the whole cell and the barrier of each row, or None.
        The rows and the random numbers of the draw are left alone.
        """
        config = self.config.model_copy(deep=True)
        assert config.partn is not None
        config.partn.r_forc_thr /= 10
        config.partn.r_nevalf_max = max(config.partn.r_nevalf_max, 6000)
        # A soft direction can take the saddle far. The caller compares the result.
        config.partn.r_delr_sad_thr = max(config.partn.r_delr_sad_thr, 1.5)
        live = (self.system.positions, self.system.cell, self.system.pbc)
        futures = []
        for label in labels:
            row = active_table.table.loc[label]
            saddle = active_table._saddle_on(
                label, np.arange(len(self.system.positions)), live, self.neighbors_list
            )
            futures.append(
                self.manager.partn_refine(
                    config=config,
                    central_atom_idx=int(row["atom_index"]),
                    positions=saddle,
                    types=self.system.types.copy(),
                    saddle_idx=np.union1d(row["neighbors"], row["outer_atoms"]).astype(
                        int
                    ),
                    zseed=draw_seed(self.added_rng),
                )
            )
        found = [future.result() for future in futures]
        return [
            (r.ok_value().saddle_positions, r.ok_value().E_saddle - self.total_energy)
            if r.is_ok()
            else None
            for r in found
        ]

    def execute_refinements(
        self,
        df_reference_events: pd.DataFrame,
        existing_pairs: set[tuple[int, int]] | None = None,
    ) -> Refinement:
        """Refine all events in df_reference_events for all atoms on which they can be apply.

        Parameters
        ----------
        df_reference_events : pd.DataFrame
            Subset of the reference table with events that can be apply to the current system.
        existing_pairs : set[tuple[int, int]] | None, optional
            `(atom_index, num_reference_event)` pairs already present in the
            persistent active table (carried over from the previous step).
            These are skipped during refinement.

        Returns
        -------
        Refinement
            The refinement class with results.

        """
        refinement = Refinement(
            self.config,
            self.loggers,
            self.system,
            self.neighbors_list,
            self.atomic_environment,
            self.manager,
            event_cache=self.event_cache,
            rng=self.rng,
            defect_volumes=self.defect_volumes,
            added_rng=getattr(self, "added_rng", None),
        )
        # refinement.execute(df_reference_events, self.potential_energy)
        refinement.execute(
            df_reference_events, self.total_energy, existing_pairs=existing_pairs
        )
        return refinement

    def add_active_events(
        self, events: EventRefinementOutput | list[EventRefinementOutput]
    ) -> ActiveEventTable:
        """Create a new ActiveEventTable, add active events and return it.

        Parameters
        ----------
        events : EventRefinementOutput or list[EventRefinementOutput]
            List of events to be added.

        Returns
        -------
        ActiveEventTable
            The active event table object.

        """
        # Extend the persistent active table (initialised once in `run()`).
        # Any rows surviving from the previous step are already present and
        # are not re-added because Refinement skipped them via existing_pairs.
        first = len(self.active_table.table)
        self.active_table.add_events(events, self.reference_table)
        if self.event_cache is not None:
            added = [events] if isinstance(events, EventRefinementOutput) else events
            sources = [event.cache_source for event in added]
            if any(sources) or is_adaptive_cache(self.event_cache):
                table = self.active_table.table
                rows = table.index[first:]
                if is_adaptive_cache(self.event_cache):
                    table.loc[rows, "cache_guard_id"] = pd.array(
                        [event.cache_guard_id for event in added], dtype="Int64"
                    )
                table.loc[rows, "cache_source"] = sources
                table.loc[rows, "cache_entry_id"] = pd.array(
                    [event.cache_entry_id for event in added], dtype="Int64"
                )
        return self.active_table

    def _select_event(
        self,
        active_table: ActiveEventTable,
    ) -> tuple[int, float, float]:
        """Select an event in the active table based on the refection free algorithm.

        Uses ``self.bias`` when set and enabled; otherwise performs a standard
        unbiased rejection-free selection.  ``delta_t`` and ``ktot`` are always
        derived from the rates of the pool at the moment of acceptance.

        Parameters
        ----------
        active_table : ActiveEventTable
            The ActiveEventTable object with active events.

        Returns
        -------
        tuple[int, float, float]
            A typle containing :
            - int: Index of the selected event in the ActiveEventTable table.
            - float: time increment associated with the event.
            - float: total rate constant of the active events.

        """
        l_k = np.array(
            [active_table.table.loc[i].at["k"] for i in range(len(active_table.table))]
        )
        if self.cu_pair is not None:
            # From a copy of the generator, so the record can be checked on its own
            self.cu_pair.uniforms = copy.deepcopy(self.rng).random(2).tolist()
        if self.bias is None:
            idx_selected_event, delta_t, ktot = rejection_free(l_k, rng=self.rng)
        else:
            idx_selected_event, delta_t, ktot = self.bias.select(
                partial(rejection_free, rng=self.rng),
                l_k,
                active_table,
                self.system,
                self.reference_table,
                self.atomic_environment,
                self.neighbors_list,
            )
        return idx_selected_event, delta_t, ktot

    def _select_direction(self, active_table: ActiveEventTable) -> "Decision":
        """Reconstruct every placement, draw once and execute that very path."""
        from .direction_selection import DirectionInputs, select_direction

        if self.system is None or self.loggers is None:
            raise RuntimeError("Initialize KMC before directional selection")
        loggers = self.loggers
        return select_direction(
            active_table,
            DirectionInputs(
                reconstruct=self._reconstruction_active_event,
                select=self._select_event,
                system=self.system,
                energy=self.total_energy,
                limits=self.config.reconstruction,
                log=lambda message: loggers.info("log", message),
            ),
        )

    def reconstruction(
        self, active_table: ActiveEventTable
    ) -> tuple[
        Result[ReconstructionOutput, ErrorInfo], float, float, int, list[int], list[str]
    ]:
        """Select and reconstruct an event, removing the events that fail."""
        # TODO make a Result
        picked = self.hooks.select(active_table)
        if picked is not None:
            return picked

        err_reference = []
        err_ae = []
        while len(active_table.table) > 0:
            ##=>Select event
            idx_selected_event, delta_t, ktot = self._select_event(active_table)
            if not (np.isfinite(ktot) and ktot > 0 and np.isfinite(delta_t)):
                # Only zero or vanishing rates are left, e.g. after a rejection.
                self._log_adaptive_withdrawals()
                self.loggers.error(
                    "log",
                    f"No finite clock: total rate {ktot}, time increment {delta_t}.",
                )
                self._close("invalid_clock")
            ##=>Reconstruct event
            self.loggers.info("log", "\t :=> Event Reconstruction")
            # The record of a Cu pair also keeps where a miss went
            keep = {} if self.cu_pair is None else {"before_draw": True}
            result_reconstruction = self._reconstruction_active_event(
                idx_selected_event, active_table, **keep
            )
            if self.cu_pair is not None:
                result_reconstruction = self.cu_pair.confirm(
                    result_reconstruction, self.system.positions
                )
            if result_reconstruction.is_ok():
                break
            self._discard_failed_active(
                active_table,
                (idx_selected_event, result_reconstruction, err_reference, err_ae),
            )
            if self.cu_pair is not None and self.cu_pair.hold:
                self._hold_cu_pair()
        else:
            self._log_adaptive_withdrawals()
            self.loggers.error("log", "All event reconstuctions failed.")
            self._close("no_valid_event")
        return (
            result_reconstruction,
            delta_t,
            ktot,
            idx_selected_event,
            err_reference,
            err_ae,
        )

    def _record_adaptive_draw(
        self, active_table: ActiveEventTable, selected: int | None
    ) -> None:
        """Let an adaptive cache save the step's warm rows before a table change.

        ``selected`` is the drawn row, or None when a held basin fired.
        """
        if is_adaptive_cache(self.event_cache):
            self.event_cache.record_draw(active_table.table, selected)

    def _cache_step_info(
        self, active_table: ActiveEventTable, selected: int
    ) -> dict | None:
        """Record which fresh warm rows survived deduplication and which was drawn."""
        cache = self.event_cache
        if cache is None:
            return None
        adaptive = is_adaptive_cache(cache)
        rows = cache.record_draw(active_table.table, selected) if adaptive else None
        info = cache.take_step_info()
        if adaptive:
            info["adaptive_rows"] = rows
        else:
            info["strategy"] = "direct"
        return info

    def _log_adaptive_withdrawals(self) -> None:
        """Preserve the suspect range even when the normal step report cannot be written."""
        cache = self.event_cache
        if is_adaptive_cache(cache) and (
            cache.alerts or cache.suspect_since is not None
        ):
            self.loggers.error(
                "log",
                f"Adaptive cache step {cache.step}, suspect_since_step={cache.suspect_since}, "
                f"adaptive_alerts={cache.alerts}",
            )

    def _discard_failed_active(
        self,
        active_table: ActiveEventTable,
        failed: tuple[int, Err[ErrorInfo], list, list],
    ) -> None:
        """Drop a failed placement and schedule only reference failures for purge."""
        idx, result, err_reference, err_ae = failed
        error = result.err_value()
        # Neither an exterior mismatch nor a non-finite relaxation says the
        # template is wrong, so only this placement is dropped. The events of a Cu
        # pair apply at many distant sites, so none is purged for one of them.
        placement_only = self.cu_pair is not None or error.type in (
            ErrorType.RECONSTRUCTION_INVALID_PLACEMENT,
            ErrorType.RECONSTRUCTION_NON_FINITE,
        )
        row = active_table.table.loc[idx]
        num_ref_event = row.at["num_reference_event"]
        if self.cu_pair is not None:
            self.cu_pair.reject(active_table, idx, error, self.system.positions)
        if self.event_cache is not None and (
            row.at["refined"] == "C" or is_adaptive_cache(self.event_cache)
        ):
            self.event_cache.execution_failed(
                num_ref_event,
                row.get("cache_source"),
                row.get("cache_entry_id"),
            )
        self.loggers.info(
            "log",
            "\t :=> Reconstruction fails (reference event {}) :  {}".format(
                num_ref_event, error.message
            ),
        )
        if is_adaptive_cache(self.event_cache):
            # Preview the actual purge, including shared backward rows and
            # earlier failures this step. The live catalogue must stay intact
            # until the selected event has been accounted for.
            preview = copy.copy(self.reference_table)
            preview.table = self.reference_table.table.copy()
            pending = set(err_reference)
            if not placement_only:
                pending.add(num_ref_event)
            retired = preview.remove(list(pending)) if pending else set()
            # execution_failed withdrew this cache entry even when its
            # catalogue reference and linked reverse remain valid.
            retired.add(int(num_ref_event))
            for ref in sorted(retired):
                if ref in self.event_cache.entries:
                    self.event_cache.invalidate(ref, None, "linked execution")
            table = active_table.table
            if (
                "cache_source" in table
                and (
                    table["num_reference_event"].isin(retired)
                    & (table["cache_source"] == "adaptive")
                ).any()
            ):
                self._log_adaptive_withdrawals()
                message = (
                    f"Reconstruction withdrew references {sorted(retired)} with adaptive "
                    "results in the active table. Stopping before another draw."
                )
                self.loggers.error("log", message)
                raise RuntimeError(message)
        self.loggers.info("log", "\t :=> Removing active event.")
        active_table.remove(idx)
        if placement_only:
            # The exterior rules out only this placement. Its template
            # and the linked reverse can still apply at other sites.
            return
        event_ids = self.reference_table.table[
            self.reference_table.table["idx_ref"] == num_ref_event
        ]["event_id"].values
        if len(event_ids) > 0:
            err_reference.append(num_ref_event)
            err_ae.append(event_ids[0])
        else:
            # Defensive: the row's reference is already gone (orphans are
            # evicted in run), so there is nothing more to purge.
            self.loggers.info(
                "log",
                "\t :=> Reference event {} already purged.".format(num_ref_event),
            )

    def _reconstruction_active_event(
        self,
        idx_selected_event: int,
        active_table: ActiveEventTable,
        check_exterior: bool = True,
        check_source: bool = True,
        before_draw: bool = False,
    ) -> Result[ReconstructionOutput, ErrorInfo]:
        if self.system is None:
            raise RuntimeError("Initialize the system before reconstruction")
        event = active_table.table.loc[idx_selected_event]
        checked = event.get("checked")
        if isinstance(checked, ReconstructionOutput):
            # Reconstructed on this very minimum before the draw
            return Ok(checked)
        central_atom = event.at["atom_index"]
        # The stored positions follow the neighbors order of the step the event was
        # refined in. A recycled event must use that order: the current list holds
        # the same atoms in another order (or other atoms) once the system has moved.
        neighbors = event.get("neighbors")
        if not isinstance(neighbors, np.ndarray):
            neighbors = self.neighbors_list.get_neighbors("rcut", central_atom)
        saddle_positions = copy.deepcopy(
            active_table.table.loc[idx_selected_event].at["saddle_positions"]
        )
        supposed_final_positions = copy.deepcopy(
            active_table.table.loc[idx_selected_event].at["final_positions"]
        )
        supposed_initial_positions = copy.deepcopy(self.system.positions[neighbors])
        # Atoms outside rcut that the saddle displaces. They are stored as
        # displacements from the minimum the event was refined in, so a recycled
        # event moves them from where they are now.
        outer_atoms = event.get("outer_atoms")
        outer_initial_positions = None
        if isinstance(outer_atoms, np.ndarray) and len(outer_atoms) > 0:
            outer_initial_positions = self.system.positions[outer_atoms].copy()
            outer_saddle_positions = (
                outer_initial_positions + event.at["outer_saddle_displacements"]
            )
        else:
            outer_atoms = None

        # Build the saddle on a copy, so an engine error during either
        # minimization cannot leave the live system at the saddle.
        trial = copy.copy(self.system)
        trial.positions = self.system.positions.copy()
        trial.update_positions(new_positions=saddle_positions, atom_idx=neighbors)
        if outer_atoms is not None:
            trial.update_positions(
                new_positions=outer_saddle_positions, atom_idx=outer_atoms
            )

        # try to reconstruct
        result = Reconstruction(
            self.config, self.manager, types=self.system.types
        ).reconstruct(
            supposed_initial_positions,
            supposed_final_positions,
            trial.positions,
            self.system.cell,
            self.config.psr.matching_score_thr,
            neighbors,
            outer_atoms=outer_atoms,
            outer_min1_positions=outer_initial_positions,
            pbc=self.system.pbc,
            check_exterior=check_exterior,
            check_source=check_source,
            # where a missed end went, for the check before the draw only
            **({"keep_landing": True} if before_draw else {}),
        )
        # A check before the draw executes nothing: the adaptive cache is not told
        if not before_draw and result.is_ok() and is_adaptive_cache(self.event_cache):
            source = event.get("cache_source")
            warm = isinstance(source, str) and source == "adaptive"
            key = event.get("cache_guard_id")
            if warm or pd.notna(key):
                ref = int(event.at["num_reference_event"])
                passed = self.event_cache.verify_execution(
                    int(key) if pd.notna(key) else None,
                    (ref, int(central_atom), warm),
                    (np.asarray(neighbors), supposed_final_positions),
                    self.system.positions,
                    result.ok_value(),
                )
                if warm and not passed:
                    return Err(
                        ErrorInfo(
                            type=ErrorType.RECONSTRUCTION_INVALID_MIN2,
                            message=f"Executed adaptive endpoints failed comparison {self.event_cache.executions[-1]}",
                        )
                    )
                if not passed:
                    # An ordinary control can still be a valid ordinary step.
                    # Its discrepant landing cannot qualify future warm starts.
                    self.event_cache.invalidate(ref, None, "control execution")
                    table = active_table.table
                    if (
                        (table["num_reference_event"] == ref)
                        & (table["cache_source"] == "adaptive")
                    ).any():
                        self._log_adaptive_withdrawals()
                        raise RuntimeError(
                            f"Control execution withdrew reference {ref} with adaptive "
                            "rates in the current draw. Stopping before installing the event."
                        )
        return result

    def _store_reverse_event(
        self,
        executed: pd.Series,
        initial_positions: np.ndarray,
        initial_energy: float,
    ) -> None:
        """Give the event cache the reverse of the event just executed.

        The system is at the new minimum. The reverse event starts there,
        passes the executed event's saddle and ends at `initial_positions`; its
        barrier is the executed row's less the energy difference of the two
        minima. It is stored as the next step will look it up: under the
        executed row's backward reference row (`idx_backward`), at the atom
        that moves the most from the new minimum to the saddle, with the
        symmetric copy whose final positions are `initial_positions`.

        The executed row must have been refined in this step. With
        `[EventCache] reverse_from_hits` a row that was a cache hit gives a
        reverse as well, stored with the source ``reverse_hit``: its barrier
        starts from the cached one, so it carries the error of that hit.

        Nothing is stored, and the case is counted, when the executed row is
        ineligible (``hit``, ``recycled``, ``unrefined`` or ``added``, an added
        copy of `[IRA] added_copies`); when the backward row
        is not identified: the row or its backward row is gone (``no_row``), the
        backward row does not register at that atom or none of its copies leads
        back within `[PSR] matching_score_thr` (``no_match``), or more than one
        does (``ambiguous``); and when the reverse barrier is further from the
        backward row's than `refined_energy_thr` (``energy``), as a refined
        event is not stored then either. A row that is its own `idx_backward`
        is tried like any other, so one that is not its own reverse gives
        ``energy`` or ``no_match``.

        A NaN or inf coordinate in either minimum or the executed saddle is
        refused before the move atom is chosen, and one in the backward row's
        minima before its barrier is compared (``not_finite``, counted under
        the source as the cache's own store counts it).

        Parameters
        ----------
        executed : pd.Series
            The executed row of the active table.
        initial_positions : np.ndarray
            The minimum the event was executed from, full system, (N, 3).
        initial_energy : float
            Its energy, eV.

        """
        cache = self.event_cache
        assert cache is not None and not is_adaptive_cache(cache)
        if executed.get("added") is True:
            # Its saddle need not be the one a native copy of the reverse finds
            cache.reverse_not_stored("added")
            return
        if executed.at["refined"] == "T":
            source = "reverse"
        elif executed.at["refined"] == "C" and cache.reverse_from_hits:
            source = "reverse_hit"
        else:
            reason = {"C": "hit", "RT": "recycled"}.get(
                executed.at["refined"], "unrefined"
            )
            cache.reverse_not_stored(reason)
            return
        table = self.reference_table.table
        row = table[table["idx_ref"] == executed.at["num_reference_event"]]
        if len(row) > 0:
            row = table[table["idx_ref"] == row["idx_backward"].iloc[0]]
        if len(row) == 0:
            cache.reverse_not_stored("no_row")
            return
        backward = row.iloc[0]
        if not (
            np.isfinite(backward.at["initial_positions"]).all()
            and np.isfinite(backward.at["final_positions"]).all()
        ):
            # Its minima are registered and transformed below; refused
            # before the energy check, so the count says why
            cache.reverse_not_stored("not_finite", source)
            return
        barrier = executed.at["energy_barrier"] - (self.total_energy - initial_energy)
        if (
            abs(barrier - backward.at["energy_barrier"])
            > self.config.eventsearch.refined_energy_thr
        ):
            cache.reverse_not_stored("energy")
            return

        # The saddle, full system: the row holds it on the rcut atoms and on
        # the atoms outside rcut that it displaces.
        positions, cell = self.system.positions, self.system.cell
        # Refused here, as `store` would: the move atom and its rcut atoms
        # cannot be found from a NaN or inf coordinate. Both whole minima are
        # checked before the saddle overwrites any atom of the old one.
        if not (np.isfinite(positions).all() and np.isfinite(initial_positions).all()):
            cache.reverse_not_stored("not_finite", source)
            return
        saddle = initial_positions.copy()
        saddle[executed.at["neighbors"]] = executed.at["saddle_positions"]
        outer_atoms = executed.get("outer_atoms")
        if isinstance(outer_atoms, np.ndarray) and len(outer_atoms) > 0:
            saddle[outer_atoms] = (
                initial_positions[outer_atoms]
                + executed.at["outer_saddle_displacements"]
            )
        if not np.isfinite(saddle).all():
            cache.reverse_not_stored("not_finite", source)
            return
        saddle_displacements, lengths = ase.geometry.find_mic(
            saddle - positions, cell, pbc=True
        )
        atom = int(np.argmax(lengths))
        # Its rcut atoms at the new minimum, as NeighborsList finds them
        box = [cell[0][0], cell[1][1], cell[2][2]]
        neighbors = np.asarray(
            cKDTree(positions, boxsize=box).query_ball_point(
                positions[atom], self.config.atomicenvironment.rcut
            ),
            dtype=int,
        )
        mapped = map_reference_event(
            self.config, positions, self.system.types, cell, neighbors, atom, backward
        )
        leads_back = []
        if mapped is not None:
            mapped_initial, finals = mapped
            leads_back = [
                final
                for final in finals
                if compute_delr(initial_positions[neighbors], final, cell)
                <= self.config.psr.matching_score_thr
            ]
        if len(leads_back) != 1:
            cache.reverse_not_stored("ambiguous" if leads_back else "no_match")
            return
        cache.store(
            int(backward.at["idx_ref"]),
            cache.sphere(positions, self.system.types, atom),
            neighbors,
            leads_back[0] - mapped_initial,
            saddle_displacements,
            barrier,
            source=source,
        )

    def _apply_event(
        self, idx_selected_event: int, active_table: ActiveEventTable
    ) -> None:
        """Apply an active event to the system.

        Parameters
        ----------
        idx_selected_event : int
            index of the selected event in the active_table's table
        active_table : ActiveEventTable
            The ActiveEventTable okbject with active events.

        """
        new_positions = active_table.table.loc[idx_selected_event].at["final_positions"]
        self.system.update_positions(new_positions)

    def minimize_system(self, positions: np.ndarray | None = None) -> None:
        """Minimize the system and update its positions."""
        if self.config.control.restart_file is None:
            self.loggers.info("log", ":=> Minimizing the system")
        else:
            self.loggers.info("log", ":=> Computing energies")
        new_positions, total_energy = self.manager.group_minimize_with_results(
            config=self.config, positions=positions, types=self.system.types
        )
        # TEST
        # future = self.manager.minimize_with_results(self.config, positions=positions)
        # new_positions, total_energy = future.result()
        # np.savetxt('before_min.dat', self.system.positions)
        # np.savetxt('after_min.dat', new_positions)
        if self.config.control.restart_file is None:
            self.system.update_positions(new_positions)
        self.total_energy = total_energy
        self.potential_energy = self.manager.group_get_potential_energy()

    def get_info_atomic_environments(
        self, new_environments: list[str]
    ) -> AtomicEnvironmentInfo:
        """Get atomic environments informations for outputs.

        See :func:`pykmc.info_simulation.info_atomic_environments`.

        Parameters
        ----------
        new_environments : list[str]
            List of new environments detected.

        Returns
        -------
        AtomicEnvironmentInfo
            The Dataclass with atomic environments informations.

        """
        return info_atomic_environments(self, new_environments)

    def get_info_reference_event_searches(
        self,
        results_reference_event_searches: list[Result[EventSearchOutput, ErrorInfo]],
    ) -> ReferenceEventSearchInfo:
        """Get reference event searches informations for outputs.

        See :func:`pykmc.info_simulation.info_reference_event_searches`.

        Parameters
        ----------
        results_reference_event_searches : list[Result[EventSearchOutput, ErrorInfo]]
            The list of Result from event searches.

        Returns
        -------
        ReferenceEventSearchInfo
            The Dataclass with reference event searches informations.

        """
        return info_reference_event_searches(results_reference_event_searches)

    def get_info_is_valid_reference_events(
        self, results_is_valid_events: list[Result[pd.DataFrame, ErrorInfo]]
    ) -> ReferenceValidEventsInfo:
        """Get informations on whether or not an event is valid.

        See :func:`pykmc.info_simulation.info_is_valid_reference_events`.

        Parameters
        ----------
        results_is_valid_events : list[Result[pd.DataFrame, ErrorInfo]]
            List of Results from ReferenceEventTable.is_valid_event().

        Returns
        -------
        ReferenceValidEventsInfo
            The Dataclass with information on whether an event is valid or not.

        """
        return info_is_valid_reference_events(results_is_valid_events)

    def get_info_refinements(
        self, results_refinements: list[Result[EventRefinementOutput, ErrorType]]
    ) -> RefinementsInfo:
        """Get informations on refined events.

        See :func:`pykmc.info_simulation.info_refinements`.

        Parameters
        ----------
        results_refinements : list[Result[EventRefinementOutput, ErrorType]]
            List of Results from the refinements.

        Returns
        -------
        RefinementsInfo
            The dataclass with refinements informations.

        """
        return info_refinements(results_refinements)

    def _initialize(self) -> None:
        """Initialize the KMC attributes.

        See :func:`pykmc.Initializer.initialize()`.

        """
        Initializer(self).initialize()

    def _append_snapshot_to_trajectory(self) -> None:
        """Append the configurations positions to the trajectory file."""
        atoms = Atoms(
            self.system.types,
            positions=self.system.positions,
            cell=self.system.cell,
            pbc=self.system.pbc,
        )
        path = self.config.control.trajectory_output
        if path.endswith(".traj"):
            # ase.io.write(append=True) leaves a .traj that reads back as 0 frames
            with Trajectory(path, "a") as traj:
                traj.write(atoms)
        else:
            # Only rank zero calls this writer. Workers are in the engine loop.
            write(path, atoms, append=True, parallel=False)

    def _save(self) -> None:
        """Save the reference event table and the list of visited environments."""
        self.reference_table.save(self.config.control.reference_table_output)
        with open(self.config.control.visited_environments_output, "wb") as file:
            pickle.dump(self.visited_environments, file)

    def _get_seed(self) -> int:
        """Return the seed of the run.

        On a restart with ``seed = 0``, the seed saved in the restart file is
        reused so the resumed run draws the same numbers as the original one.
        A non-zero input seed always wins.
        """
        seed = self.config.control.seed
        if self.config.control.restart_file is not None:
            restart_seed = int(np.load(self.config.control.restart_file)["seed"])
            if seed == 0:
                seed = restart_seed
            elif seed != restart_seed:
                self.loggers.warning(
                    "log",
                    "Input seed {} differs from the restart seed {}: the input seed "
                    "is used.".format(seed, restart_seed),
                )
        return resolve_seed(seed)

    def _save_restart_file(self, last_step: int, last_time: float) -> None:
        """Save the restart file."""
        np.savez(
            "restart_" + str(last_step) + ".npz",
            last_step=last_step,
            last_time=last_time,
            total_wall_time=time.perf_counter() - self.loggers._start_wall_time,
            seed=self.seed,
        )

    def _note_reverse_not_known(self) -> None:
        """Count a basin check refused because the reverse is not known; log the first."""
        self.basin_reverse_not_known = getattr(self, "basin_reverse_not_known", 0) + 1
        if self.basin_reverse_not_known == 1:
            self.loggers.info(
                "log",
                "\t :=> No basin: the selected event's stored reverse is not known "
                "(its end labels do not swap with the event's), so the step stays an "
                "ordinary KMC step. Later cases are counted and reported at the end.",
            )

    def _check_cu_pair(self) -> None:
        """End the run once the Cu pair has closed or can no longer be followed."""
        if self.cu_pair is None:
            return
        labels = set(self.atomic_environment.atomic_environment_list)
        status = self.cu_pair.outcome(labels == {"crystal"})
        if status:
            self.loggers.info("log", f":=> Cu Frenkel pair: {status}")
            self._close(status)

    def _close(self, status: str = "step_limit") -> None:
        """Close the simulation. ``status`` says why, for the Cu pair record."""
        if self.cu_pair is not None:
            self.cu_pair.finish(status)
        refused = getattr(self, "basin_reverse_not_known", 0)
        if refused:
            self.loggers.info(
                "log",
                f":=> Basin checks refused because the reverse was not known: {refused}",
            )
        self.loggers.info("log", ":=> End of simulation")
        self.manager.shutdown()
        sys.exit()
