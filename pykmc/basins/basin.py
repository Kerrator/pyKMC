"""Basin exploration and exit event selection from a KMC state."""

from .exploration import BasinGenericEventExplorer
from .connectivity import BasinStatesConnectivity
from .selection import FPTASelector
from collections import OrderedDict
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from pykmc import (
    System,
    Config,
    NeighborsList,
    AtomicEnvironment,
    PointSetRegistration,
    Reconstruction,
    ReferenceEventTable,
)
from typing import TYPE_CHECKING, Optional
from ..utils import geometry
from ..log import LogKMC
from ..manager import Manager
from ..rate_constant import RateConstant, RateRequest
from ..rng import draw_seed
from ..eventsearch import state_defect_volumes
from ..refinement import (
    displaced_outer_atoms,
    py_artn_refine_result,
    refinement_atoms,
    submit_py_artn_refine,
)
from ..atomic_environment import frozen_atom_indices
from ..experimental import enabled
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pykmc.result import Ok, Err, ErrorInfo, ErrorType, Result, BasinOutput

if TYPE_CHECKING:
    from ..adaptive_cache import AdaptiveCache, AdaptiveTrial, CheckedLanding
    from ..psr import PSROutput
    from .closed_export import BuiltState, SuperbasinEntry

# TODO: StateDate is here to handle state informations, when State Object will be creates, need to remove
# TODO: For the moment Basin uses EnergyThresholdDetector, BasinGenericEventExplorer, FPTASelector, need to deal with possible multiple implementation with builder.
# TODO: Think about parallized exploration
# TODO: Could think of refining transient -> absorbing event when exploring
# TODO : Exit if state 0 leads to all absorbing states because all unknown environments, here FTPA fails but because only have 1 transient state (0), should be a different ERROR.TYPE
# TODO should also check if we apply same event to different central atoms but same saddle position meaning that it s a duplicate event, so remove.


# states that keep their neighbour lists and environments (BasinsGenericEvents._ensure_full)
_KEEP_FULL_STATES = 2


@dataclass
class StateData:
    """State of a basin: system, atomic environment and neighbors list."""

    system: Optional[System]
    environment: Optional[AtomicEnvironment]
    neighbors_list: Optional[NeighborsList]
    transient: bool = False
    visited: bool = False
    # (box, k-d tree of the positions) for the duplicate check, built once and kept
    kdtree: Optional[tuple] = field(default=None, repr=False, compare=False)
    # Set only when [BASIN] d_exit is on. Unused by the whole-cell duplicate check.
    energy: Optional[float] = None
    exit_reason: str = ""
    displacement: Optional[tuple[float, float, float]] = None
    cell_shift: tuple[int, int, int] = (0, 0, 0)
    defect_ids: Optional[tuple[int, ...]] = None

    def release_heavy_objects(self) -> None:
        """Release heavy objects."""
        self.neighbors_list = None
        self.environment = None

    def ensure_full_state(self, config: Config) -> None:
        """Build the neighbors list and atomic environment if they are missing."""
        if self.system is not None:
            if self.neighbors_list is None:
                self.neighbors_list = NeighborsList(
                    self.system,
                    config.atomicenvironment.rnei,
                    config.atomicenvironment.rcut,
                )
            if self.environment is None:
                self.environment = AtomicEnvironment(
                    config.atomicenvironment.style,
                    self.neighbors_list.neighbors_list["rnei"],
                    self.neighbors_list.neighbors_list["rcut"],
                    config.atomicenvironment.neighbors_add,
                    coordination_threshold=config.atomicenvironment.coordination_threshold,
                    types=self.system.types,
                    coloring_mode=config.atomicenvironment.atom_coloring_mode,
                )


class BasinsGenericEvents:
    """Basin exploration with generic events and exit event selection."""

    def __init__(
        self,
        config: Config,
        reference_table: ReferenceEventTable,
        known_environments: set[str],
        manager: Manager,
        rate_constant: RateConstant,
        loggers: LogKMC = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config  # Config object with basins parameters
        # random generator for exit selection and refinement seeds
        self.rng = rng if rng is not None else np.random.default_rng()
        # Without [Experimental] local_basins the basin explores, refines and
        # solves as it did before local basins: a failed state or refinement
        # ends the basin, rows are neither recounted nor collapsed, and the exit
        # is the first row into the drawn state. After a bisection solve the
        # exit state is drawn from the flux at the exit time on both paths.
        self._legacy = not enabled(config, "local_basins")
        # refined saddle per (from_state, exit_state), the last row refined wins
        self._pair_saddles: dict[tuple[int, int], np.ndarray] = {}
        self.n_refine_skipped = 0  # absorbing rows that kept their exploration barrier
        # states holding neighbour lists and environments, least recently used first
        self._full_states: OrderedDict[int, None] = OrderedDict()
        self.n_full_builds = 0  # whole-cell neighbour-list/environment builds
        self.explorer = None  # object to explore a state in the basin
        self.reference_table = reference_table  # Object with reference generic events
        self.manager = manager  # object to do external task (minimize, refine)
        self.rate_constant = rate_constant  # rate constant of refined events
        self.loggers = loggers  # simulation loggers, nothing is logged if None

        self.connectivity_table = None  # Dataframe of basin connexion state
        self.selected_event = None  # The selected event after basin exploration
        self.current_state = None  # Current state where we're at
        self.states_to_explore = None  # List of state to explore
        self.explored_states = None  # List of state that we already explored
        self.states: dict[int, StateData] = {}  # Dictionnary of StateDate
        self.known_environments = known_environments
        # refined saddle per transition row, keyed by _saddle_key: several rows can
        # reach one exit state, each with its own central atom and neighbour shell
        self.absorbing_saddle_positions: dict[
            tuple[int, int, int, int, int], np.ndarray
        ] = {}
        # For live displacement exits, keep the original shell order and the
        # outer atom ids and vectors from the same successful refinement.
        self.live_saddle_atoms: dict[
            tuple[int, int, int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        # With [Experimental] adaptive_basins: the run's adaptive cache, read for
        # warm starts of live displacement exits, and the checked endpoints of
        # each exit refined from one, kept for its firing check.
        self.adaptive_cache: "AdaptiveCache | None" = None
        self.exit_landings: dict[tuple[int, int, int, int, int], "CheckedLanding"] = {}
        # state -> (from_state, central_atom, event_idx, sym) of the row whose
        # reconstruction built the stored geometry of that state
        self._creating_row: dict[int, tuple[int, int, int, int]] = {}
        # central atoms of rows collapse_duplicate_rows dropped: the held basin
        # still owns the channels those atoms describe
        self.collapsed_central_atoms: set[int] = set()
        self._union = getattr(config.eventsearch, "defect_volume_mode", "off") != "off"
        # With [frozen_atoms]: the frozen atoms of the system the basin starts from
        self._frozen: Optional[np.ndarray] = None
        # Whole-defect volume held from basin entry. None when the placeholder is off.
        self.defect_centre_ids: Optional[np.ndarray] = None
        self.defect_volume_ids: Optional[np.ndarray] = None
        self.influence_zone_ids: Optional[np.ndarray] = None
        self.defect_volume_radius: Optional[float] = None
        self.influence_cutoff: Optional[float] = None
        # Displacement-exit export. trigger_idx and trigger_atom are set by the
        # run before execute.
        self.trigger_idx: Optional[int] = None
        self.trigger_atom: Optional[int] = None
        self._entry_centroids: Optional[np.ndarray] = None
        self.dissolved = False
        self.truncated = False
        self.cacheable = True
        self.n_frontier_returns = 0
        self.n_frontier_duplicates = 0
        self.closed_entry: "Optional[SuperbasinEntry]" = None
        self.export_refusal = ""
        self.shells: list[dict[str, float]] = []
        self.entry_centroid: Optional[np.ndarray] = None
        self._built_energy: Optional[float] = None

    def detection(self, params: dict) -> bool:
        """Detect a basin with the detector."""
        return self.detector.detection(**params)

    def prepare(self, system: System) -> "Result[None, ErrorInfo]":
        """Build and refine the connectivity table without sampling an exit.

        Parameters
        ----------
        system : System
            Entry configuration, numbered as transient state zero.

        Returns
        -------
        Result
            Success with the refined table on this explorer, or a build error.

        """
        result = self._open_and_explore(system)
        if not result.is_ok():
            return result
        # reorder states index
        mapping = self.connectivity_table.reorder_states_index()
        self.states = {mapping[old]: val for old, val in self.states.items()}
        self._deferred_states = {mapping.get(s, s) for s in self._deferred_states}
        self._exit_excluded_states = {
            mapping.get(s, s) for s in self._exit_excluded_states
        }
        self._creating_row = {
            mapping.get(s, s): (mapping.get(r[0], r[0]),) + r[1:]
            for s, r in self._creating_row.items()
        }
        self._recount_transient()
        self._warn_shared_exit_pairs()
        # Refine absorbing states
        result = self.refine_absorbing(system)
        if not result.is_ok():
            return result
        # the generator and the k_tot snapshot must read the same collapsed table
        self.collapse_duplicate_rows()
        return Ok(None)

    def execute(self, system: System) -> "Result[BasinOutput, ErrorInfo]":
        """Explore the basin and select the exit for an in-step move.

        Parameters
        ----------
        system : System
            Entry configuration.

        Returns
        -------
        Result
            The selected move and residence time, or a build or draw error.

        """
        result = self.prepare(system)
        if not result.is_ok():
            return result
        # apply selector algorithm to find t_exit and exit_state
        result = self.selector.select_from_connectivity(
            self.connectivity_table, excluded_states=self._exit_excluded_states
        )
        if not result.is_ok():
            return result
        # Construct output KMC needs
        t_exit = result.ok_value().t_exit
        exit_state = result.ok_value().exit_state
        if self._legacy:
            return self._first_row_output(t_exit, exit_state)
        # k_tot from the flags the generator saw: a lazy merge below can move them
        k_tot = self.connectivity_table.df.loc[
            self.connectivity_table.df["transient"] == False,  # noqa: E712
            "k_forward",
        ].sum()
        drawn = exit_state
        while True:
            # a deferred exit (capped frontier) is built only now
            result = self._resolve_exit_state(t_exit, drawn)
            if not result.is_ok():
                return result
            exit_state = result.ok_value()
            self._recount_transient()
            row_result = self._select_exit_row(exit_state)
            if row_result.is_ok():
                break
            # no row into this exit has a saddle: exclude it and redraw
            self._warn(f"\t :=> {row_result.err_value().message}: redrawing the exit.")
            self._exit_excluded_states.add(exit_state)
            drawn = self.selector.select_absorbing_state(
                t_exit, excluded_states=self._exit_excluded_states
            )
            if drawn is None:
                return Err(
                    ErrorInfo(
                        type=ErrorType.BASIN_NO_VIABLE_EXIT,
                        message="every absorbing exit is excluded or has no saddle",
                    )
                )
        (
            from_state,
            event_idx,
            central_atom,
            sym_idx,
            energy_barrier,
            saddle_positions,
        ) = row_result.ok_value()
        # Ensure from_state is state are full
        self._ensure_full(from_state)

        neighbors = self.states[from_state].neighbors_list.get_neighbors(
            "rcut", central_atom
        )
        return Ok(
            BasinOutput(
                initial_system_positions=self.states[from_state].system.positions,
                central_atom=central_atom,
                saddle_positions=saddle_positions,
                final_positions=self.states[exit_state].system.positions[neighbors],
                neighbors=neighbors,
                energy_barrier=energy_barrier,
                k_tot=k_tot,
                t_exit=t_exit,
                exit_state=exit_state,
                from_state=from_state,
                num_reference_event=event_idx,
            )
        )

    def _recount_transient(self) -> None:
        """Recompute each row's transient flag from the reordered index range.

        reorder_states_index() numbers transient states first, but a row's flag
        can be stale after change_state_index() merges a duplicate. Runs without
        local basins keep the flags as explored.
        """
        if self._legacy:
            return
        n_transient = self.connectivity_table.df["state"].nunique()
        self.connectivity_table.df["transient"] = (
            self.connectivity_table.df["state_connexion"] < n_transient
        )

    def _warn_shared_exit_pairs(self) -> None:
        """Warn when a basin without local basins has several exit rows for one pair.

        Such an exit is executed with the first row's atoms and barrier and the
        saddle last refined for the pair (see _first_row_output).
        """
        if not self._legacy:
            return
        rows = self._shared_exit_rows()
        if len(rows) > 0:
            self._warn(
                f"\t :=> Basin: {len(rows)} exit rows share a (from, exit) state "
                "pair with another row. Without [Experimental] local_basins such an "
                "exit would be attempted with the first row's atoms and the saddle "
                "last refined for the pair (see docs/known_issues.md)."
            )

    def _shared_exit_rows(self) -> pd.DataFrame:
        """Rows into an exit state that share their (from, exit) pair with another row.

        An exit state is a target that is the source of no row, whatever the
        rows' transient flags say after a state merge.
        """
        df = self.connectivity_table.df
        exits = df[~df["state_connexion"].isin(set(df["state"]))]
        return exits[exits.duplicated(["state", "state_connexion"], keep=False)]

    def _first_row_output(self, t_exit: float, exit_state: int) -> Result:
        """Return the exit through the first row into ``exit_state``.

        The output of runs without local basins: the saddle is the last one
        refined between the row's from-state and the exit, and the barrier is
        that pair's first row.
        """
        df = self.connectivity_table.df
        from_state, event_idx, central_atom, _sym, _transient = (
            self.connectivity_table.get_transition_to_state(target_state=exit_state)
        )
        self._ensure_full(from_state)
        neighbors = self.states[from_state].neighbors_list.get_neighbors(
            "rcut", central_atom
        )
        pair = (df["state"] == from_state) & (df["state_connexion"] == exit_state)
        if int(pair.sum()) > 1:
            self._warn(
                f"\t :=> Basin: the drawn exit state {exit_state} has "
                f"{int(pair.sum())} rows from state {from_state}. The exit would "
                "use the first row's atoms with the saddle last refined for the "
                "pair, if its reconstruction is accepted."
            )
        return Ok(
            BasinOutput(
                initial_system_positions=self.states[from_state].system.positions,
                central_atom=central_atom,
                saddle_positions=self._pair_saddles[(int(from_state), int(exit_state))],
                final_positions=self.states[exit_state].system.positions[neighbors],
                neighbors=neighbors,
                energy_barrier=df[pair].iloc[0]["dE_forward"],
                k_tot=df.loc[df["transient"] == False, "k_forward"].sum(),  # noqa: E712
                t_exit=t_exit,
                exit_state=exit_state,
                from_state=from_state,
                num_reference_event=event_idx,
            )
        )

    @staticmethod
    def _saddle_key(
        from_state: int, exit_state: int, central_atom: int, event_idx: int, sym: int
    ) -> tuple[int, int, int, int, int]:
        """Key of ``absorbing_saddle_positions`` for one connectivity row."""
        return (
            int(from_state),
            int(exit_state),
            int(central_atom),
            int(event_idx),
            int(sym),
        )

    def _select_exit_row(
        self, exit_state: int
    ) -> "Result[tuple[int, int, int, int, float, np.ndarray], ErrorInfo]":
        """Pick the row used to leave into ``exit_state``, with its own saddle.

        The row that built the stored exit geometry comes first, then the other
        rows into the exit with the smallest from-state first. The first row with a
        stored saddle wins, so from-state, central atom, event, barrier and saddle
        all describe one transition.

        Returns
        -------
        Result
            Ok((from_state, event_idx, central_atom, sym, dE_forward, saddle)), or
            Err(BASIN_NO_VIABLE_EXIT) when no row into ``exit_state`` has a saddle.

        """
        rows = self.connectivity_table.get_transition_to_state(
            target_state=exit_state, as_tuples=False, return_all=True
        ).sort_values("state", kind="stable")
        creating = self._creating_row.get(exit_state)
        if creating is not None:
            c_from, c_central, c_event, c_sym = creating
            own = rows[
                (rows["state"] == c_from)
                & (rows["central_atom"] == c_central)
                & (rows["event_connexion"] == c_event)
                & (rows["sym"] == c_sym)
            ]
            if len(own) > 0:
                rows = pd.concat([own.iloc[[0]], rows.drop(own.index[[0]])])
        for _, row in rows.iterrows():
            key = self._saddle_key(
                row["state"],
                exit_state,
                row["central_atom"],
                row["event_connexion"],
                row["sym"],
            )
            saddle = self.absorbing_saddle_positions.get(key)
            if saddle is not None:
                return Ok(
                    (
                        int(row["state"]),
                        int(row["event_connexion"]),
                        int(row["central_atom"]),
                        int(row["sym"]),
                        float(row["dE_forward"]),
                        saddle,
                    )
                )
        return Err(
            ErrorInfo(
                type=ErrorType.BASIN_NO_VIABLE_EXIT,
                message=f"no row into basin exit state {exit_state} has a saddle",
            )
        )

    def _initialize(self, system: System) -> None:
        """Initialize the basin from its first state (always state 0)."""
        self.current_state = 0
        self.states_to_explore = [0]
        self.explored_states = []
        self.defect_centre_ids = None
        self.defect_volume_ids = None
        self.influence_zone_ids = None
        self.defect_volume_radius = None
        self.influence_cutoff = None
        self.dissolved = False
        self.truncated = False
        self.cacheable = True
        self.n_frontier_returns = 0
        self.n_frontier_duplicates = 0
        self.collapsed_central_atoms = set()
        self.closed_entry = None
        self.export_refusal = ""
        self.shells = []
        self.entry_centroid = None
        self._entry_centroids = None
        self._built_energy = None
        self._shell_before: Optional[set[int]] = None
        self.connectivity_table = BasinStatesConnectivity()
        self.explorer = BasinGenericEventExplorer(
            config=self.config, reference_table=self.reference_table
        )
        solver = self.config.basin.solver
        if solver is None:
            solver = "bisection" if self._legacy else "auto"
        self.selector = FPTASelector(solver=solver, rng=self.rng)
        self._frozen = None
        if self.config.frozen_atoms is not None:
            # No basin state or refined saddle may move one
            self._frozen = frozen_atom_indices(
                self.config.frozen_atoms, system.positions, system.types
            )
        new_system = System(
            positions=system.positions.copy(),
            types=system.types.copy(),
            cell=system.cell.copy(),
            pbc=system.pbc.copy(),
            index=np.arange(len(system.types)),
        )
        self._add_state(
            state_index=0, system=new_system
        )  # add current state 0 to self.states
        self._next_state_index = 1  # monotonic state-index counter
        self.n_explored = 0  # expanded transient states (what max_states counts)
        self.was_capped = False
        self.n_frontier_built = 0  # low-barrier frontier targets built at the cap
        # frontier states never built (cap): absorbing, built only if drawn as exit
        self._deferred_states: set[int] = set()
        # absorbing states the exit draw must skip (failed lazy build)
        self._exit_excluded_states: set[int] = set()
        # failure budget: failed / attempted state reconstructions in the loop
        self._n_failed = 0
        self._n_reconstruction_attempts = 0
        self.n_refine_skipped = 0  # absorbing rows that kept their exploration barrier
        self._full_states = OrderedDict()
        self.n_full_builds = 0
        if self.config.basin.whole_defect_volume_placeholder:
            self._hold_entry_volume()
        if self.config.basin.d_exit is not None:
            self._open_closed_export()

    def _hold_entry_volume(self) -> None:
        """Compute the whole-defect volume once, from the entry state, and hold it.

        The centres are the entry state's noncrystal atom ids from before
        ``neighbors_add``. The radius is ``[EventSearch] rmov``. The volume
        limits which central atoms the explorer may give a row, and nothing
        about relaxation. The influence zone is the volume plus ``[AtomicEnvironment]
        rcut``. The config's ``explore_atoms`` list is not replaced: a later basin
        entry computes its own volume.
        """
        from .defect_volume import influence_zone_ids, union_atom_ids

        radius = self.config.eventsearch.rmov
        if radius is None:
            raise ValueError(
                "whole_defect_volume_placeholder needs [EventSearch] rmov "
                "as the union radius"
            )
        cutoff = self.config.atomicenvironment.rcut
        if cutoff is None:
            raise ValueError(
                "whole_defect_volume_placeholder needs [AtomicEnvironment] rcut "
                "as the influence-zone cutoff"
            )
        self._ensure_full(0)
        entry = self.states[0]
        system = entry.system
        centres = np.asarray(entry.environment.noncrystal_ids, dtype=int)
        volume = union_atom_ids(
            system.positions, system.cell, system.pbc, centres, float(radius)
        )
        zone = influence_zone_ids(
            system.positions, system.cell, system.pbc, volume, float(cutoff)
        )
        self.defect_centre_ids = centres
        self.defect_volume_ids = volume
        self.influence_zone_ids = zone
        self.defect_volume_radius = float(radius)
        self.influence_cutoff = float(cutoff)
        allowed = {int(i) for i in volume}
        if self.explorer.explore_atoms is not None:
            allowed &= self.explorer.explore_atoms
        self.explorer.explore_atoms = allowed

    def _open_and_explore(self, system: System) -> Result:
        """Open the basin and explore it, or return the error that stops the step.

        A refused setting is an error rather than a raise. The system is already
        at min1, and the step's failure path puts the triggering event back.
        """
        try:
            self._initialize(system)
            if self.export_refusal:
                return self._refused_build()
            result = self.construct_connexion_table()
        except Exception as exc:
            if self._legacy:
                raise
            from .closed_export import TrackingError

            if not isinstance(exc, TrackingError):
                raise
            self.cacheable = False
            self.export_refusal = f"defect tracking refused: {exc}"
            return self._refused_build()
        if not result.is_ok():
            return result
        if len(self.connectivity_table.df) == 0 and not self._legacy:
            return Err(
                ErrorInfo(
                    type=ErrorType.BASIN_NO_VIABLE_EXIT,
                    message="basin exploration produced no connectivity rows",
                )
            )
        return Ok(None)

    def _refused_build(self) -> Err:
        """Leave the ordinary event in place when the basin cannot be built."""
        return Err(
            ErrorInfo(type=ErrorType.BASIN_NO_VIABLE_EXIT, message=self.export_refusal)
        )

    def _open_closed_export(self) -> None:
        """Refuse a run that may not export, then record the entry centroid."""
        from .closed_export import settings_refusal

        entry = self.states[0]
        refusal = settings_refusal(
            self.config.atomicenvironment.atom_coloring_mode,
            entry.system.cell,
            self.config.rateconstant.style,
            self.defect_volume_ids is not None,
        )
        if refusal:
            self.export_refusal = refusal
            return
        entry.energy = self._energy_of(entry.system.positions)
        self._stamp_defect(0)

    def _energy_of(self, positions: np.ndarray) -> float:
        """Use the same full cell as group_minimize_with_results for identity."""
        # A local search worker may still hold only its last active volume.
        return float(
            self.manager.group_get_total_energy(
                positions=np.array(positions, copy=True)
            )
        )

    def _stamp_defect(self, state_idx: int) -> None:
        """Track the triggering component using each state's current centres.

        Component membership is independent of the fixed volume and the
        state identity check. Bind the trigger only at entry, before the
        entry environment can be released.
        """
        from .closed_export import (
            TrackingError,
            defect_centroid,
            tracked_shift,
            triggering_centres,
        )
        from .defect_volume import centre_components

        state = self.states[state_idx]
        system = state.system
        ids = np.asarray(state.environment.noncrystal_ids, dtype=int)
        state.defect_ids = tuple(sorted(int(i) for i in ids))
        radius = self.defect_volume_radius
        if radius is None:
            radius = self.config.eventsearch.rmov
        spatial = system.positions, system.cell, system.pbc
        components = list(centre_components(*spatial, ids, radius))
        if not components:
            raise TrackingError(f"state {state_idx} has no noncrystal centres")
        try:
            if state_idx == 0 and len(components) > 1:
                selected = triggering_centres(
                    *spatial,
                    ids,
                    radius,
                    self.influence_cutoff
                    if self.influence_cutoff is not None
                    else self.config.atomicenvironment.rcut,
                    self.trigger_atom,
                )
                components.remove(frozenset(selected))
                components.insert(0, frozenset(selected))
            centroids = np.array(
                [
                    defect_centroid(
                        system.positions,
                        sorted(component),
                        system.cell,
                        system.pbc,
                        link_radius=radius,
                    )
                    for component in components
                ]
            )
            if state_idx == 0:
                self._entry_centroids = centroids
                self.entry_centroid = centroids[0]
                state.displacement = (0.0, 0.0, 0.0)
                state.cell_shift = (0, 0, 0)
                return
            if self._entry_centroids is None:
                raise TrackingError("no entry components")
            image, shift = tracked_shift(
                self._entry_centroids, centroids, system.cell, system.pbc, radius
            )
        except TrackingError as exc:
            raise TrackingError(f"state {state_idx}: {exc}") from exc
        state.displacement = (float(image[0]), float(image[1]), float(image[2]))
        state.cell_shift = shift

    def _halt_expansion(self, max_states: Optional[int]) -> bool:
        """Stop expansion at the old cap or at the live truncate cap.

        Parameters
        ----------
        max_states : int or None
            The configured cap. With a displacement exit it is the ceiling,
            and this method does not apply it: the ceiling dissolves later.

        Returns
        -------
        bool
            True when exploration of further states should stop.

        """
        if self._at_state_cap(max_states):
            self._cap_remaining_as_absorbing()
            return True
        return self._truncate_if_open()

    def _truncate_cap(self) -> Optional[int]:
        """Return the live truncate cap, or None when that option is off."""
        basin = self.config.basin
        if not basin.one_event_placeholder:
            return None
        return basin.one_event_truncate_cap

    def _truncate_if_open(self) -> bool:
        """Absorb the open frontier once the live cap is reached.

        Returns
        -------
        bool
            True when the frontier was absorbed and exploration should stop.
            False when the cap is off or has not been reached, including a
            chain that is past the ceiling: that chain still dissolves when
            the next transient state is built.

        """
        cap = self._truncate_cap()
        if cap is None:
            return False
        from .truncated import step_open_chain

        action = step_open_chain(
            n_explored=self.n_explored,
            n_transient=sum(bool(item.transient) for item in self.states.values()),
            frontier_open=bool(self.states_to_explore),
            ceiling=self.config.basin.max_states,
            cap=cap,
            built_new=False,
        )
        if action != "truncate":
            return False
        self._truncate_open_frontier()
        return True

    def _truncate_open_frontier(self) -> None:
        """Build the open frontier and keep only new geometries as exits.

        Each open index is reconstructed with :meth:`system_from_state` and
        compared with :meth:`is_new_state`, the same test the explorer uses
        when it builds a state. A match to an explored state is a return: the
        index is merged onto that state and the hop stays internal. A match
        to a frontier geometry already kept is one exit column. A new
        geometry is an absorbing exit and is not explored. A reconstruction
        that fails is a non-selectable absorbing state. The basin is not
        dissolved and is not cacheable.
        """
        frontier = sorted(int(state) for state in self.states_to_explore)
        n_built = n_returns = n_duplicates = n_failed = 0
        for state_idx in frontier:
            kind = self._fold_truncated_frontier(state_idx)
            if kind == "built":
                n_built += 1
            elif kind == "return":
                n_returns += 1
            elif kind == "duplicate":
                n_duplicates += 1
            else:
                n_failed += 1
        self.states_to_explore.clear()
        self.truncated = True
        self.cacheable = False
        self.n_frontier_built = n_built
        self.n_frontier_returns = n_returns
        self.n_frontier_duplicates = n_duplicates
        self._info(
            "\t :=> Basin truncate cap "
            f"{self.config.basin.one_event_truncate_cap} reached: "
            f"explored {self.n_explored} frontier {len(frontier)} "
            f"built {n_built} returns {n_returns} "
            f"duplicates {n_duplicates} failed {n_failed}. "
            "Live-only, not cached."
        )

    def _fold_truncated_frontier(self, state_idx: int) -> str:
        """Build one frontier index and merge it or keep it as an exit.

        Parameters
        ----------
        state_idx : int
            An open frontier index.

        Returns
        -------
        str
            ``built``, ``return``, ``duplicate`` or ``failed``.

        """
        from_state, event_idx, central_atom, sym_idx, _transient = (
            self.connectivity_table.get_transition_to_state(target_state=state_idx)
        )
        result = self.system_from_state(from_state, event_idx, central_atom, sym_idx)
        self._n_reconstruction_attempts += 1
        if not result.is_ok():
            self._mark_failed_absorbing(state_idx, result.err_value())
            return "failed"
        new_system = result.ok_value()
        existing = self.is_new_state(
            new_system, self._moved_atoms(from_state, new_system)
        )
        if existing != -1:
            self.connectivity_table.change_state_index(
                current_index=state_idx, new_index=existing
            )
            if state_idx not in self.explored_states:
                self.explored_states.append(state_idx)
            kept = self.states.get(existing)
            if kept is not None and kept.transient:
                return "return"
            return "duplicate"
        self._add_state(
            state_index=state_idx,
            system=new_system,
            transient=False,
            creating_row=(from_state, central_atom, event_idx, sym_idx),
        )
        self.connectivity_table.change_state_to_absorbing(state_idx)
        self.states[state_idx].exit_reason = "truncated_frontier"
        if state_idx not in self.explored_states:
            self.explored_states.append(state_idx)
        return "built"

    def _info(self, msg: str) -> None:
        """Write one info line when the run has loggers."""
        if self.loggers is not None:
            self.loggers.info("log", msg)

    def _at_state_cap(self, max_states: Optional[int]) -> bool:
        """Return whether the old cap applies. A displacement exit uses the ceiling."""
        return (
            self.config.basin.d_exit is None
            and max_states is not None
            and self.n_explored >= max_states
        )

    def _classify_built_state(self, state_idx: int, is_transient: bool) -> str:
        """Return ``explore``, ``skip`` or ``dissolved`` for a state just built.

        An unknown topology is an exit before the ceiling is counted, so it
        cannot dissolve a basin that is still under the ceiling.
        """
        if self.config.basin.d_exit is not None:
            self._stamp_defect(state_idx)
            if self._mark_displacement_exit(state_idx):
                return "skip"
        if (is_transient or self._legacy) and self.is_states_has_unknown_environments(
            self.states[state_idx]
        ):
            self.connectivity_table.change_state_to_absorbing(state_idx)
            self.states[state_idx].transient = False
            self._mark_unvisited(state_idx)
            is_transient = False
        if self.config.basin.d_exit is not None and is_transient:
            self._apply_ceiling()
            if self.dissolved:
                self._note_shell(0)
                return "dissolved"
            is_transient = bool(self.states[state_idx].transient)
        if is_transient:
            return "explore"
        self._mark_barrier_exit(state_idx)
        return "skip"

    def _mark_unvisited(self, state_idx: int) -> None:
        """Name an absorbing state whose topology was not in the reference table."""
        if self.config.basin.d_exit is not None:
            self.states[state_idx].exit_reason = "unvisited_topology"

    def _mark_barrier_exit(self, state_idx: int) -> None:
        """Name an absorbing state the barrier ended, when no reason is set yet."""
        state = self.states[state_idx]
        if self.config.basin.d_exit is not None and not state.exit_reason:
            state.exit_reason = "barrier"

    def _dissolved(self) -> Err:
        """Return the error that drops this basin back to ordinary KMC."""
        return Err(
            ErrorInfo(
                type=ErrorType.BASIN_DISSOLVED,
                message=(
                    "basin dissolved: a transient state would pass "
                    f"the ceiling of {self.config.basin.max_states}"
                ),
            )
        )

    def _shell_mark(self) -> None:
        """Remember the table's states before one expansion. No-op when off."""
        if self.config.basin.d_exit is None:
            return
        self._shell_before = self._table_state_ids()

    def _shell_commit(self) -> None:
        """Record the states the expansion added. No-op when off."""
        if self.config.basin.d_exit is None or self._shell_before is None:
            return
        added = len(self._table_state_ids() - self._shell_before)
        self._shell_before = None
        self._note_shell(added)

    def _shell_finish(self) -> None:
        """Record the closed basin's extent. No-op when off."""
        if self.config.basin.d_exit is not None:
            self._note_shell(0)

    def _remember_minimized_energy(self, energy: float) -> None:
        """Keep a minimized state's energy when the displacement exit is on."""
        if self.config.basin.d_exit is not None:
            self._built_energy = float(energy)

    def _remember_reconstructed_energy(self, positions: np.ndarray) -> None:
        """Keep a reconstructed state's energy when the displacement exit is on."""
        if self.config.basin.d_exit is not None:
            self._built_energy = self._energy_of(positions)

    def _mark_displacement_exit(self, state_idx: int) -> bool:
        """End a branch that has left, before testing topology or ceiling.

        The state is already stamped. A centroid at or past ``d_exit`` is a
        displacement exit even when the barrier is also at the threshold.
        """
        from .closed_export import branch_end

        state = self.states[state_idx]
        rows = self.connectivity_table.df
        barrier = float(
            rows.loc[rows["state_connexion"] == state_idx, "dE_forward"].iloc[0]
        )
        kind = branch_end(
            barrier,
            np.asarray(state.displacement, dtype=float),
            self.config.basin.energy_thr,
            float(self.config.basin.d_exit),
        )
        if kind == "displacement":
            self.connectivity_table.change_state_to_absorbing(state_idx)
            state.transient = False
            state.exit_reason = "displacement"
            return True
        return False

    def _apply_ceiling(self) -> None:
        """Dissolve when a new transient state exceeds the ceiling."""
        from .truncated import step_open_chain

        n_transient = sum(item.transient for item in self.states.values())
        if (
            step_open_chain(
                n_explored=self.n_explored,
                n_transient=n_transient,
                frontier_open=True,
                ceiling=self.config.basin.max_states,
                cap=self._truncate_cap(),
                built_new=True,
            )
            == "dissolve"
        ):
            self.dissolved = True

    def _table_state_ids(self) -> set[int]:
        """Return every state index in the connectivity table."""
        table = self.connectivity_table.get_table()
        if len(table) == 0:
            return set()
        return {int(v) for v in table["state"]} | {
            int(v) for v in table["state_connexion"]
        }

    def _note_shell(self, new_states: int) -> None:
        """Record one expansion shell. The cost rule's exit times are not here."""
        extent = 0.0
        sites: set[tuple[int, ...]] = set()
        for state in self.states.values():
            if state.displacement is not None:
                extent = max(extent, float(np.linalg.norm(state.displacement)))
            if state.defect_ids is not None:
                sites.add(state.defect_ids)
        self.shells.append(
            {
                "new_states": float(new_states),
                "centroid_extent": extent,
                "distinct_sites": float(len(sites)),
                "reconstructions": float(self._n_reconstruction_attempts),
                "full_builds": float(self.n_full_builds),
            }
        )

    def exit_counts(self) -> str:
        """Return dissolved, capped, transient and exit-reason counts."""
        counts: dict[str, int] = {}
        for state in self.states.values():
            if state.exit_reason:
                counts[state.exit_reason] = counts.get(state.exit_reason, 0) + 1
        transient = sum(state.transient for state in self.states.values())
        reasons = " ".join(f"{name} {count}" for name, count in sorted(counts.items()))
        truncation = "truncated 1 " if self.truncated else ""
        return (
            f"dissolved {int(self.dissolved)} capped {int(self.was_capped)} "
            f"{truncation}transient {transient} "
            f"deferred {len(self._deferred_states)} {reasons}"
        ).rstrip()

    def to_superbasin_entry(self, step: int) -> "SuperbasinEntry":
        """Return this closed basin as one provisional ``superbasin-entry/1`` entry."""
        from .closed_export import (
            ExportRefused,
            TriggerRow,
            build_entry,
            hops_from_tables,
            trigger_refusal,
        )
        from .truncated import UNCACHEABLE

        if self.truncated or not self.cacheable:
            raise ExportRefused(self.export_refusal or UNCACHEABLE)
        if self.dissolved or self.was_capped or self._deferred_states or self._n_failed:
            raise ExportRefused("the basin did not close under the ceiling")
        if self.trigger_idx is None:
            raise ExportRefused("the trigger row was not recorded")
        table = self.reference_table.table
        rows = [
            TriggerRow(
                int(row.idx_ref),
                int(row.idx_backward),
                row.event_id,
                row.id_final,
                float(row.energy_barrier),
            )
            for row in table.itertuples(index=False)
        ]
        refusal = trigger_refusal(
            int(self.trigger_idx), rows, float(self.config.basin.energy_thr)
        )
        if refusal:
            raise ExportRefused(refusal)
        hops = hops_from_tables(self.connectivity_table.df, table)
        frame = self.connectivity_table.df
        sources = {int(v) for v in frame["state"]}
        last = max(sources | {int(v) for v in frame["state_connexion"]})
        return build_entry(
            [self._built_state(i, i in sources) for i in range(last + 1)],
            hops,
            temperature=float(self.config.rateconstant.T),
            k0_per_ps=float(self.config.rateconstant.k0),
            energy_thr=float(self.config.basin.energy_thr),
            d_exit=float(self.config.basin.d_exit),
            entry_id=f"basin-step-{int(step)}",
            ceiling=self.config.basin.max_states,
            volume_ids=self.defect_volume_ids,
            entry_centroid=self.entry_centroid,
        )

    def _built_state(self, index: int, expanded: bool) -> "BuiltState":
        """Return one stored state for the entry, or refuse a hole in the graph."""
        from .closed_export import BuiltState, ExportRefused

        data = self.states.get(index)
        if data is None or data.energy is None or data.displacement is None:
            raise ExportRefused(f"state {index} has no energy or displacement")
        if expanded:
            reason = ""
        elif data.exit_reason:
            reason = data.exit_reason
        else:
            raise ExportRefused(f"absorbing state {index} has no exit reason")
        return BuiltState(
            float(data.energy),
            reason,
            (
                float(data.displacement[0]),
                float(data.displacement[1]),
                float(data.displacement[2]),
            ),
            (int(data.cell_shift[0]), int(data.cell_shift[1]), int(data.cell_shift[2])),
        )

    def construct_connexion_table(self) -> Result[None, ErrorInfo]:
        """Explore the basin and build the connectivity table."""
        max_states = self.config.basin.max_states
        # Loop over state to explore
        while len(self.states_to_explore) != 0:
            if self._halt_expansion(max_states):
                break
            # next state to explore :
            to_explore = self.states_to_explore[0]

            if (
                to_explore not in self.states
            ):  # always true except at the start (to_explore = 0)
                # We need to create the state
                # find a state and an event from which we go to the state that we want to create
                from_state, event_idx, central_atom, sym_idx, is_transient = (
                    self.connectivity_table.get_transition_to_state(
                        target_state=to_explore
                    )
                )

                # Create new system by applying (reconstruction) the generic event to the from_state
                result = self.system_from_state(
                    from_state, event_idx, central_atom, sym_idx
                )
                self._n_reconstruction_attempts += 1
                if not result.is_ok():
                    if self._legacy:
                        return result
                    # non-fatal: keep the row as a non-selectable absorbing state
                    self._mark_failed_absorbing(to_explore, result.err_value())
                    continue
                new_system = result.ok_value()

                # Check if it is a new_system or already in states
                is_new_state = self.is_new_state(
                    new_system, self._moved_atoms(from_state, new_system)
                )
                if is_new_state != -1:  # It already exists
                    # update table
                    self.connectivity_table.change_state_index(
                        current_index=to_explore, new_index=is_new_state
                    )
                    self.explored_states.append(to_explore)
                    self.states_to_explore.remove(to_explore)
                    continue  # Skip the rest

                # add state
                self._add_state(
                    state_index=to_explore,
                    system=new_system,
                    transient=is_transient,
                    creating_row=(from_state, central_atom, event_idx, sym_idx),
                )

                # ENSURE FULL STATE TO EXPLORE
                self._ensure_full(to_explore)
                decision = self._classify_built_state(to_explore, is_transient)
                if decision == "dissolved":
                    return self._dissolved()
                if decision == "skip":
                    self.states_to_explore.remove(to_explore)
                    self.explored_states.append(to_explore)
                    continue  # We dont explore/skip the rest

            # Explore state
            self.current_state = to_explore
            self._shell_mark()
            last_state_connectivity = self.get_last_state_index()

            # Ensure full state to explore
            self._ensure_full(to_explore)
            refusal = self.explorer.explore(
                state=self.states[to_explore],
                state_index=self.current_state,
                start_index=last_state_connectivity,
            )
            if refusal:
                # No partial connectivity can be solved, held, exported or saved.
                self.cacheable = False
                self.connectivity_table = None
                self.export_refusal = refusal
                self._info(f"Basin left as an ordinary draw. {refusal}.")
                return self._refused_build()
            self.n_explored += 1

            # to_explore has been explored :
            self.states_to_explore.remove(to_explore)
            self.explored_states.append(to_explore)

            # Merge state connectivity table to basin connectivity table
            self.connectivity_table.merge(self.explorer.connectivity_table)
            # Clrean explorer connectivity table
            self.explorer.clear()
            self.update_to_explore()
            self._advance_next_state_index()
            self._shell_commit()

        self._shell_finish()

        return self._check_failure_budget()

    def _check_failure_budget(self) -> "Result[None, ErrorInfo]":
        """Refuse an unreliable basin before its exit is drawn or registered.

        Sparse failures only perturb individual channels (the rate mass is kept
        and the exit draw skips them); systematic failures mean the basin cannot
        be trusted, so fall back to the plain KMC event.
        """
        if self._n_reconstruction_attempts > 0:
            max_failed = self.config.basin.max_failed_fraction
            if self._n_failed / self._n_reconstruction_attempts > max_failed:
                return Err(
                    ErrorInfo(
                        type=ErrorType.BASIN_TOO_MANY_FAILED_STATES,
                        message=f"{self._n_failed}/{self._n_reconstruction_attempts} state "
                        f"reconstructions failed (max_failed_fraction = {max_failed})",
                    )
                )
        return Ok(None)

    def _mark_failed_absorbing(self, state_idx: int, err: "ErrorInfo") -> None:
        """Keep a state whose reconstruction failed as a non-selectable absorbing state.

        Keep the row for diagnostics. The in-step selector retains the rate
        for timing but skips the state at selection. A live one-event basin
        omits the failed exit from its sampler before drawing time and exit.
        """
        self.connectivity_table.change_state_to_absorbing(state_idx)
        self._exit_excluded_states.add(state_idx)
        self._n_failed += 1
        if state_idx in self.states_to_explore:
            self.states_to_explore.remove(state_idx)
        if state_idx not in self.explored_states:
            self.explored_states.append(state_idx)
        self._warn(
            f"\t :=> Basin state {state_idx} kept as non-selectable absorbing "
            f"(reconstruction failed: {err})"
        )

    def _skip_refinement(
        self, idx: int, fallback_saddle: "np.ndarray | None", reason: str
    ) -> None:
        """One absorbing row whose refinement failed keeps its exploration barrier.

        dE_forward / k_forward in the table are what the generator was built from,
        so the table stays consistent. With a host-side saddle (PSR-transformed
        reference saddle) the row stays a selectable exit. Without one the row has
        no saddle: if it is drawn, _select_exit_row takes another row into the same
        exit, or excludes the exit and redraws. A one-event displacement build
        refuses to hold if any row needed this fallback.
        """
        row = self.connectivity_table.df.loc[idx]
        exit_state = int(row.at["state_connexion"])
        if fallback_saddle is not None:
            key = self._saddle_key(
                row.at["state"],
                exit_state,
                row.at["central_atom"],
                row.at["event_connexion"],
                row.at["sym"],
            )
            self.absorbing_saddle_positions[key] = fallback_saddle
            self.live_saddle_atoms.pop(key, None)
        self.n_refine_skipped += 1
        self._warn(
            f"\t :=> Basin refine: row {idx} (exit state {exit_state}) kept its "
            f"unrefined barrier ({reason})"
        )

    def select_event(self) -> None:
        """Select the exit event with the selector algorithm."""
        pass

    def get_last_state_index(self) -> int:
        """Return the next unused state index.

        A monotonic counter: change_state_index() can remap a high index to a lower
        one, so reading the table's last index could hand back an index already in
        explored_states, which update_to_explore() would then skip. Runs without
        local basins read one past the table's last target, as before.
        """
        if self._legacy:
            if self.current_state == 0:  # connextion table is empty
                return 1
            return int(
                self.connectivity_table.get_table()["state_connexion"].iloc[-1] + 1
            )
        return self._next_state_index

    def _advance_next_state_index(self) -> None:
        """Move the counter past every index in the table, never back."""
        table = self.connectivity_table.get_table()
        if len(table) == 0:
            return
        current_max = int(max(table["state"].max(), table["state_connexion"].max()))
        self._next_state_index = max(self._next_state_index, current_max + 1)

    def _warn(self, msg: str) -> None:
        if self.loggers is not None:
            self.loggers.warning("log", msg)

    def _cap_remaining_as_absorbing(self) -> None:
        """Close the basin at the cap: the unexplored frontier becomes absorbing.

        A frontier state reached by a low-barrier (transient) row is built and
        deduplicated now, so a hop back into an explored state stays internal and
        the exit is the first passage out of the explored states. A frontier state
        reached by a high-barrier row is deferred: absorbing, built only if the
        exit draw picks it. Rows keep their exploration barriers. Deferred states
        are not compared with each other, so two that are one state split its exit
        probability. A low-barrier target that fails to build is deferred too.
        """
        self.was_capped = True
        capped = sorted(self.states_to_explore)
        n_built = n_merged = 0
        for state_idx in capped:
            if state_idx not in self.states:
                from_state, event_idx, central_atom, sym_idx, is_transient = (
                    self.connectivity_table.get_transition_to_state(
                        target_state=state_idx
                    )
                )
                if is_transient:
                    result = self.system_from_state(
                        from_state, event_idx, central_atom, sym_idx
                    )
                    if result.is_ok():
                        n_built += 1
                        new_system = result.ok_value()
                        existing = self.is_new_state(
                            new_system, self._moved_atoms(from_state, new_system)
                        )
                        if existing != -1:
                            n_merged += 1
                            self.connectivity_table.change_state_index(
                                current_index=state_idx, new_index=existing
                            )
                        else:
                            self._add_state(
                                state_index=state_idx,
                                system=new_system,
                                transient=False,
                                creating_row=(
                                    from_state,
                                    central_atom,
                                    event_idx,
                                    sym_idx,
                                ),
                            )
                            self.connectivity_table.change_state_to_absorbing(state_idx)
                        if state_idx not in self.explored_states:
                            self.explored_states.append(state_idx)
                        continue
            self.connectivity_table.change_state_to_absorbing(state_idx)
            if state_idx in self.states:
                self.states[state_idx].transient = False
                self.states[state_idx].release_heavy_objects()
            else:
                self._deferred_states.add(state_idx)
            if state_idx not in self.explored_states:
                self.explored_states.append(state_idx)
        self.states_to_explore.clear()
        self.n_frontier_built = n_built
        self._warn(
            f"\t :=> Basin cap max_states={self.config.basin.max_states} reached: "
            f"{len(capped)} frontier states; {n_built} low-barrier targets built "
            f"({n_merged} merged into known states), "
            f"{len(self._deferred_states)} deferred as absorbing."
        )

    def _materialize_exit_state(self, exit_state: int) -> "Result[int, ErrorInfo]":
        """Build a deferred exit state; return its index, possibly a merged one."""
        state_data = self.states.get(exit_state)
        if state_data is not None and state_data.system is not None:
            return Ok(exit_state)
        self._deferred_states.discard(exit_state)
        from_state, event_idx, central_atom, sym_idx, _ = (
            self.connectivity_table.get_transition_to_state(target_state=exit_state)
        )
        result = self.system_from_state(from_state, event_idx, central_atom, sym_idx)
        if not result.is_ok():
            return result
        new_system = result.ok_value()
        existing = self.is_new_state(
            new_system, self._moved_atoms(from_state, new_system)
        )
        if existing != -1:
            if self.truncated:
                self._info(
                    f"\t :=> Truncated exit {exit_state} is explored state "
                    f"{existing}: the frontier state was a return."
                )
            self.connectivity_table.change_state_index(
                current_index=exit_state, new_index=existing
            )
            if existing not in self._exit_excluded_states:
                self._transplant_saddles(exit_state, existing)
            return Ok(existing)
        self._add_state(
            state_index=exit_state,
            system=new_system,
            transient=False,
            creating_row=(from_state, central_atom, event_idx, sym_idx),
        )
        if self.truncated and not self.states[exit_state].exit_reason:
            self.states[exit_state].exit_reason = "truncated_frontier"
        return Ok(exit_state)

    def _transplant_saddles(self, old_state: int, new_state: int) -> None:
        """Copy the saddles of rows into old_state onto new_state, never overwriting."""
        for key in list(self.absorbing_saddle_positions):
            if key[1] == old_state:
                new_key = (key[0], int(new_state)) + tuple(key[2:])
                if new_key not in self.absorbing_saddle_positions:
                    self.absorbing_saddle_positions[new_key] = (
                        self.absorbing_saddle_positions[key]
                    )
                    if key in self.live_saddle_atoms:
                        self.live_saddle_atoms[new_key] = self.live_saddle_atoms[key]

    def _resolve_exit_state(
        self, t_exit: float, exit_state: int
    ) -> "Result[int, ErrorInfo]":
        """Build the drawn exit; if that fails, exclude it and redraw.

        t_exit stays: excluding an exit conditions only the landing draw.
        """
        while True:
            result = self._materialize_exit_state(exit_state)
            if result.is_ok():
                resolved = result.ok_value()
                n_transient = self.connectivity_table.df["state"].nunique()
                if (
                    resolved >= n_transient
                    and resolved not in self._exit_excluded_states
                ):
                    return Ok(resolved)
                self._warn(
                    f"\t :=> Basin exit state {exit_state} is state {resolved}, "
                    "transient or excluded: redrawing the exit."
                )
            else:
                self._warn(
                    f"\t :=> Basin exit state {exit_state} could not be built "
                    f"({result.err_value()}): redrawing the exit."
                )
            self._exit_excluded_states.add(exit_state)
            exit_state = self.selector.select_absorbing_state(
                t_exit, excluded_states=self._exit_excluded_states
            )
            if exit_state is None:
                return Err(
                    ErrorInfo(
                        type=ErrorType.BASIN_NO_VIABLE_EXIT,
                        message="every absorbing exit failed to build or was excluded",
                    )
                )

    def save_states(self, outfile: str) -> None:
        """Save every built state's positions beside the connectivity table.

        State indices match the saved table's (both are remapped by the reorder,
        or neither is when the basin failed before it). Deferred states have rows
        but no positions. When the whole-defect volume was held at entry, its
        centre, volume and influence-zone ids are saved beside the positions.
        """
        built = sorted(k for k, v in self.states.items() if v.system is not None)
        if not built:
            return
        first = self.states[built[0]].system
        saved = {
            "state_index": np.array(built, dtype=int),
            "positions": np.stack([self.states[k].system.positions for k in built]),
            "types": np.asarray(first.types),
            "cell": np.asarray(first.cell),
            "deferred_states": np.array(sorted(self._deferred_states), dtype=int),
            "excluded_states": np.array(sorted(self._exit_excluded_states), dtype=int),
            "n_explored": self.n_explored,
            "max_states": -1
            if self.config.basin.max_states is None
            else self.config.basin.max_states,
            "was_capped": self.was_capped,
            "truncated": self.truncated,
            "cacheable": self.cacheable,
            "n_frontier_built": self.n_frontier_built,
            "n_failed": self._n_failed,
            "n_reconstruction_attempts": self._n_reconstruction_attempts,
            "n_refine_skipped": self.n_refine_skipped,
        }
        if self.defect_volume_ids is not None:
            saved["defect_centre_ids"] = np.asarray(self.defect_centre_ids, dtype=int)
            saved["defect_volume_ids"] = np.asarray(self.defect_volume_ids, dtype=int)
            saved["influence_zone_ids"] = np.asarray(self.influence_zone_ids, dtype=int)
            saved["defect_volume_radius"] = np.float64(self.defect_volume_radius)
            saved["influence_cutoff"] = np.float64(self.influence_cutoff)
        if self.config.basin.d_exit is not None:
            saved["energies"] = np.array(
                [
                    np.nan if self.states[k].energy is None else self.states[k].energy
                    for k in built
                ]
            )
            saved["exit_reason"] = np.array([self.states[k].exit_reason for k in built])
            # Tracking refusals have no measured displacement. Preserve
            # the existing placeholder for unexpanded truncated frontiers.
            missing = (
                np.full(3, np.nan)
                if not self.cacheable and not self.truncated
                else np.zeros(3)
            )
            saved["displacement"] = np.stack(
                [
                    missing
                    if self.states[k].displacement is None
                    else np.asarray(self.states[k].displacement, dtype=float)
                    for k in built
                ]
            )
            saved["dissolved"] = np.bool_(self.dissolved)
            saved["d_exit"] = np.float64(self.config.basin.d_exit)
        np.savez_compressed(outfile, **saved)

    def update_to_explore(self) -> None:
        """Update the list of states left to explore."""
        # Find all state index in the connexion table :
        unique_states = set(self.connectivity_table.get_table()["state"]).union(
            set(self.connectivity_table.get_table()["state_connexion"])
        )
        self.states_to_explore = list(
            unique_states.difference(set(self.explored_states))
        )

    def _copy_state_system(self, state_idx: int) -> System:
        """Copy a relaxed minimum, preserving its boundary flags for union geometry."""
        source = self.states[state_idx].system
        assert source is not None
        return System(
            positions=source.positions.copy(),
            types=source.types,
            cell=source.cell,
            pbc=source.pbc if self._union else True,
            index=np.arange(len(source.types)),
        )

    def system_from_state(
        self, from_state: int, event_idx: int, central_atom: int, sym_idx: int
    ) -> Result[System, ErrorInfo]:
        """Apply a generic event to a state to build the new state."""
        ref_event = self.reference_table.table[
            self.reference_table.table["idx_ref"] == event_idx
        ]  # event where event_idx == idx_ref
        if ref_event.empty:
            raise ValueError(f"idx_ref={event_idx} not found in reference table")
        ref_event = ref_event.iloc[0].copy()
        #        ref_event = self.reference_table.table.iloc[event_idx].copy()

        # supposed_initial_positions = ref_event["initial_positions"].copy()
        # supposed_final_positions = ref_event["final_positions"].copy()
        # saddle_positions = ref_event['saddle_positions'].copy()

        supposed_initial_positions = np.array(ref_event["initial_positions"], copy=True)
        supposed_final_positions = np.array(ref_event["final_positions"], copy=True)
        saddle_positions = np.array(ref_event["saddle_positions"], copy=True)

        # Apply the generic event to the current state

        # ENSURE FULL STATE FOR FROM STATE
        self._ensure_full(from_state)

        new_system = self._copy_state_system(from_state)

        # Apply PSR between event initial position and environment positions of the central_atoms

        # TODO: duplicated in refine_absorbing() below and in Refinement.refine_single().
        # Extract into a shared method once basin.py calls Refinement directly instead
        # of re-implementing this preprocessing.
        # Build the point clouds PointSetRegistration needs: local neighborhood of
        # central_atom in new_system (coords1/typ1) against the reference event's
        # initial positions (coords2/typ2)
        neighbor_list = self.states[from_state].neighbors_list.get_neighbors(
            "rcut", central_atom
        )
        coords1 = new_system.positions[neighbor_list]
        coords2 = ref_event.at["initial_positions"]

        if self.config.atomicenvironment.atom_coloring_mode == "full":
            typ1 = list(np.array(new_system.types)[neighbor_list])
            typ2 = list(ref_event.at["types"])
        else:
            # Grey alloy: all atoms treated identically -> species-blind IRA
            # matching (a single shared dummy label, sized per structure).
            typ1 = ["X"] * len(coords1)
            typ2 = ["X"] * len(coords2)

        # unwrap around the central atom (minimum-image convention, valid for
        # orthorhombic and triclinic cells alike)
        coords1 = geometry.unwrap_relative_to(
            coords1, new_system.positions[central_atom], new_system.cell
        )

        result = PointSetRegistration.create(
            self.config.psr.style, config=self.config.ira
        ).match_and_check(
            len(coords1),
            typ1,
            coords1,
            len(coords2),
            typ2,
            coords2,
            self.config.psr.matching_score_thr,
            candidate1=int(np.where(np.asarray(neighbor_list) == central_atom)[0][0]),
            candidate2=int(ref_event.at["move_atom_idx"]),
        )
        if not result.is_ok():  # PSR Err or matching score not valid
            return result
        else:
            psr_output = result.ok_value()  # get psr results

        # Apply PSR to generic event to move

        # Apply symmetry matrix if sym != 0
        # Symmetries are applied to displacements, as in refinement.py: a
        # displacement does not depend on the origin, and the initial
        # positions are invariant under the symmetry, so they stay unchanged.
        if sym_idx != 0:
            sym_matrix = ref_event["sym_matrix"][sym_idx]
            sym_perm = ref_event["sym_perm"][sym_idx]
            new_displacement_saddle = geometry.transform_positions(
                saddle_positions - supposed_initial_positions, sym_matrix, 0, sym_perm
            )
            new_displacement_final = geometry.transform_positions(
                supposed_final_positions - supposed_initial_positions,
                sym_matrix,
                0,
                sym_perm,
            )
            saddle_positions = supposed_initial_positions + new_displacement_saddle
            supposed_final_positions = (
                supposed_initial_positions + new_displacement_final
            )
        supposed_initial_positions = geometry.transform_positions(
            supposed_initial_positions,
            psr_output.rotation_matrix,
            psr_output.translation_matrix,
            psr_output.permutation_matrix,
        )
        saddle_positions = geometry.transform_positions(
            saddle_positions,
            psr_output.rotation_matrix,
            psr_output.translation_matrix,
            psr_output.permutation_matrix,
        )
        supposed_final_positions = geometry.transform_positions(
            supposed_final_positions,
            psr_output.rotation_matrix,
            psr_output.translation_matrix,
            psr_output.permutation_matrix,
        )

        # Move system do saddle positions
        neighbors = self.states[from_state].neighbors_list.get_neighbors(
            "rcut", central_atom
        )
        # The frozen rcut atoms stay where they are in the state: in the initial
        # positions the reconstruction pushes toward, in the saddle, and in the
        # final positions the new state is built from.
        supposed_initial_positions, saddle_positions, supposed_final_positions = (
            self._hold_frozen(mapped, neighbors, new_system.positions)
            for mapped in (
                supposed_initial_positions,
                saddle_positions,
                supposed_final_positions,
            )
        )

        style = self.config.basin.style
        if style == "chain_detect_placeholder":
            # detect only: the basin is explored with the base style
            style = self.config.basin.chain_detect_base_style
        if style == "global":
            new_system.update_positions(supposed_final_positions, atom_idx=neighbors)
            minimized = self.manager.group_minimize_with_results(
                config=self.config,
                positions=new_system.positions.copy(),
                types=new_system.types,
            )
            new_system.update_positions(minimized[0])
            self._remember_minimized_energy(minimized[1])

        elif style == "global/reconstruction":
            new_system.update_positions(saddle_positions, atom_idx=neighbors)

            # Reconstruct the event
            # future = self.manager.minimize_with_results(self.config, positions=new_system.positions)
            # min_pos, _ = future.result()

            result = Reconstruction(
                self.config, self.manager, types=new_system.types
            ).reconstruct(
                supposed_initial_positions,
                supposed_final_positions,
                new_system.positions,
                new_system.cell,
                self.config.psr.matching_score_thr,
                neighbors,
                pbc=new_system.pbc,
            )
            if not result.is_ok():
                return result
            new_system.update_positions(result.ok_value().min2_positions)
            self._remember_reconstructed_energy(new_system.positions)

        else:
            raise ValueError(f"Unknown {self.config.basin.style} style parameter.")

        return Ok(new_system)

    def _hold_frozen(
        self,
        mapped: np.ndarray,
        neighbors: np.ndarray | list[int],
        positions: np.ndarray,
    ) -> np.ndarray:
        """Restore the state's frozen rcut positions, keeping ``mapped`` itself if disabled."""
        # neighbors indexes the state. Each row of mapped follows that order.
        if self._frozen is None:
            return mapped
        held = np.isin(neighbors, self._frozen)
        mapped = mapped.copy()
        mapped[held] = positions[np.asarray(neighbors)[held]]
        return mapped

    def _exit_trial(
        self,
        batch: "AdaptiveCache",
        row: pd.Series,
        ref: pd.Series,
        psr: "PSROutput",
        neighbors: np.ndarray | list[int],
    ) -> "AdaptiveTrial | None":
        """Pair a live exit with a warm start, on this row's registration and built target."""
        from ..adaptive_cache import AdaptiveTrial, Placement

        state, target = int(row["state"]), int(row["state_connexion"])
        built = self.states.get(target)
        source = self.states[state].system
        if (
            built is None
            or built.system is None
            or target in self._exit_excluded_states
            or not np.all(source.pbc)
            or not np.all(built.system.pbc)
            or not np.array_equal(source.cell, built.system.cell)
            or not np.array_equal(source.types, built.system.types)
            or built.system.positions.shape != source.positions.shape
            or not np.isfinite(built.system.positions).all()
        ):
            batch.counts["unavailable_target"] += 1
            return None
        # A deferred row may later be redirected onto any existing pair,
        # changing duplicate membership after refinement. Keep that build cold.
        if self._deferred_states:
            batch.counts["deferred_build"] += 1
            return None
        reference = int(ref["idx_ref"])
        if not batch.entries.get(reference):
            batch.counts["misses"] += 1
            return None
        sym = int(row["sym"])
        rotation = np.asarray(ref["sym_matrix"][sym]) if sym else np.eye(3)
        order = np.asarray(ref["sym_perm"][sym]) if sym else np.arange(len(neighbors))
        # Apply the two transforms to the displacement. The PSR translation
        # cancels. Copy zero uses identity in this explorer.
        turn = rotation.T @ np.asarray(psr.rotation_matrix).T
        core_order = order[psr.permutation_matrix]
        displacement = ref["final_positions"] - ref["initial_positions"]
        product = built.system.positions
        placement = Placement(
            reference=reference,
            barrier=float(ref["energy_barrier"]),
            final=product[neighbors].copy(),
            destination=batch.delta(displacement[core_order] @ turn),
            turn=turn,
            core_order=core_order,
            frozen=self._frozen,
        )
        return AdaptiveTrial(batch, placement, exit_target=product)

    def _finish_exit_trials(
        self, batch: "AdaptiveCache", futures_context: dict
    ) -> None:
        """Resolve every warm exit before any rate or saddle is installed.

        A later disagreement can still withdraw a sibling in this build.
        """
        for idx, ctx in futures_context.items():
            trial = ctx["trial"]
            if trial is None:
                continue
            future = ctx["saddle"]
            if future.cancelled() or future.exception() is not None:
                # Let the ordinary transport handler report it.
                ctx["trial"] = None
                continue
            try:
                ctx["resolved"] = trial.finish(self.manager, future.result())
            except (
                RuntimeError,
                ValueError,
                OSError,
                ArithmeticError,
                CancelledError,
            ) as exc:
                # A failed extra worker or endpoint check must not turn a
                # valid ordinary exit into a missing channel.
                batch.counts["supplement_failed"] += 1
                batch.counts["fallbacks"] += 1
                batch.invalidate(
                    trial.placement.reference,
                    trial.start.identifier,
                    f"exit comparison: {type(exc).__name__}",
                )
                ctx["trial"] = None
                continue
            if trial.choice:
                row = self.connectivity_table.df.loc[idx]
                trial.choice.update(
                    state=int(row["state"]),
                    target=int(row["state_connexion"]),
                    sym=int(row["sym"]),
                )

    def refine_absorbing(self, system: System) -> Result[None, ErrorInfo]:
        """Refine the barriers, rates and saddles of the outgoing transitions."""
        # A live displacement exit must carry the full refined move. A mapped
        # shell alone cannot identify a duplicate or reconstruct an outer atom.
        live = (
            self.config.basin.d_exit is not None
            and self.config.basin.one_event_placeholder
        )
        barrier_given = (
            self.config.eventsearch.active_volume
            or self.config.eventsearch.refine_style == "py_artn"
        )
        if live:
            self.absorbing_saddle_positions.clear()
            self.live_saddle_atoms.clear()
            self.exit_landings.clear()
        batch = None
        if (
            live
            and self.adaptive_cache is not None
            and self.config.eventsearch.refine_style == "py_artn"
        ):
            batch = self.adaptive_cache.exit_batch()
            repeated = self.connectivity_table.df.duplicated(
                ["state", "state_connexion"], keep=False
            )
        futures_context = {}  # idx → { "min": f_min, "saddle": f_sad }
        # Reuse a selection only for exits from the same relaxed source state.
        volumes_by_state = {}
        for idx, row in self.connectivity_table.df.iterrows():
            if not row["transient"]:  # need to refine
                state_idx = row["state"]
                tmp_system = self._copy_state_system(state_idx)
                # A local active-volume worker may not hold the complete cell.
                # These live refiners already report the barrier.
                future1 = None
                if not (live and barrier_given):
                    future1 = self.manager.get_total_energy(
                        positions=tmp_system.positions.copy()
                    )
                # move to generic saddle positions
                ref_event = self.reference_table.table[
                    self.reference_table.table["idx_ref"] == row["event_connexion"]
                ]
                if ref_event.empty:
                    raise ValueError(
                        f"idx_ref={row['event_connexion']} not found in reference table"
                    )
                ref_event = ref_event.iloc[0].copy()
                # ref_event = self.reference_table.table.iloc[row["event_connexion"]].copy()
                saddle_positions = ref_event["saddle_positions"].copy()
                # Apply PSR between event initial position and environment positions of the central_atoms

                # ENSURE "STATE" FULL
                state = self._ensure_full(state_idx)

                # TODO: duplicated in system_from_state() above and in
                # Refinement.refine_single(). Extract into a shared method once
                # basin.py calls Refinement directly instead of re-implementing
                # this preprocessing.
                # Build the point clouds PointSetRegistration needs: local neighborhood
                # of central_atom in tmp_system (coords1/typ1) against the reference
                # event's initial positions (coords2/typ2)
                neighbors = state.neighbors_list.get_neighbors(
                    "rcut", row["central_atom"]
                )
                coords1 = tmp_system.positions[neighbors]
                coords2 = ref_event.at["initial_positions"]

                if self.config.atomicenvironment.atom_coloring_mode == "full":
                    typ1 = list(np.array(tmp_system.types)[neighbors])
                    typ2 = list(ref_event.at["types"])
                else:
                    # Grey alloy: all atoms treated identically -> species-blind IRA
                    # matching (a single shared dummy label, sized per structure).
                    typ1 = ["X"] * len(coords1)
                    typ2 = ["X"] * len(coords2)

                # unwrap around the central atom (minimum-image convention, valid
                # for orthorhombic and triclinic cells alike)
                coords1 = geometry.unwrap_relative_to(
                    coords1, tmp_system.positions[row["central_atom"]], tmp_system.cell
                )

                result = PointSetRegistration.create(
                    self.config.psr.style, config=self.config.ira
                ).match_and_check(
                    len(coords1),
                    typ1,
                    coords1,
                    len(coords2),
                    typ2,
                    coords2,
                    self.config.psr.matching_score_thr,
                    candidate1=int(
                        np.where(np.asarray(neighbors) == row["central_atom"])[0][0]
                    ),
                    candidate2=int(ref_event.at["move_atom_idx"]),
                )
                if not result.is_ok():  # PSR Err or matching score not valid
                    if self._legacy:
                        return result
                    # no transform, so no fallback saddle: the exit is excluded
                    self._skip_refinement(idx, None, f"PSR: {result.err_value()}")
                    continue
                else:
                    psr_output = result.ok_value()  # get psr results

                # Apply symmetry matrix if sym != 0
                # Symmetry is applied to the displacement, as in refinement.py
                if row["sym"] != 0:
                    sym_matrix = ref_event["sym_matrix"][row["sym"]]
                    sym_perm = ref_event["sym_perm"][row["sym"]]
                    initial_positions = ref_event["initial_positions"]
                    new_displacement_saddle = geometry.transform_positions(
                        saddle_positions - initial_positions, sym_matrix, 0, sym_perm
                    )
                    saddle_positions = initial_positions + new_displacement_saddle
                saddle_positions = geometry.transform_positions(
                    saddle_positions,
                    psr_output.rotation_matrix,
                    psr_output.translation_matrix,
                    psr_output.permutation_matrix,
                )
                # Keep held rcut atoms at the source minimum in the mapped saddle.
                if self._union:
                    if state_idx not in volumes_by_state:
                        volumes_by_state[state_idx] = state_defect_volumes(
                            self.config,
                            tmp_system,
                            state.environment,
                            self.manager,
                            frozen=self._frozen,
                        )
                    movable, _ = refinement_atoms(
                        self.config,
                        tmp_system,
                        row["central_atom"],
                        volumes_by_state[state_idx],
                    )
                    held = ~np.isin(neighbors, movable)
                    saddle_positions[held] = np.asarray(tmp_system.positions)[
                        np.asarray(neighbors)[held]
                    ]
                else:
                    saddle_positions = self._hold_frozen(
                        saddle_positions, neighbors, tmp_system.positions
                    )

                trial = None
                if self.config.eventsearch.refine_style == "py_artn":
                    if batch is not None:
                        trial = self._exit_trial(
                            batch, row, ref_event, psr_output, neighbors
                        )
                        if trial is not None and repeated.at[idx]:
                            # Pair comparisons are useful here, but a small
                            # change can cross the duplicate saddle cutoff.
                            trial.collision = True
                            batch.counts["protected_channels"] += 1
                    future2 = submit_py_artn_refine(
                        self.manager,
                        self.config,
                        self.rng,
                        row["central_atom"],
                        tmp_system.positions.copy(),
                        tmp_system.cell,
                        tmp_system.types.copy(),
                        tmp_system.pbc,
                        neighbors.copy(),
                        saddle_positions.copy(),
                        adaptive=trial,
                        defect_volumes=volumes_by_state.get(state_idx),
                    )
                elif self.config.eventsearch.active_volume:
                    # add a job to manager queue
                    future2 = self.manager.partn_refine(
                        config=self.config,
                        central_atom_idx=row["central_atom"],
                        positions=tmp_system.positions.copy(),
                        cell=tmp_system.cell,
                        types=tmp_system.types.copy(),
                        saddle_idx=neighbors.copy(),
                        saddle_positions=saddle_positions.copy(),
                        rmov=self.config.eventsearch.rmov,
                        rbuff=self.config.eventsearch.rbuff,
                        zseed=draw_seed(self.rng),
                    )
                # Move system do saddle positions
                else:
                    tmp_system.update_positions(saddle_positions, atom_idx=neighbors)
                    # refine
                    future2 = self.manager.partn_refine(
                        config=self.config,
                        central_atom_idx=row["central_atom"],
                        positions=tmp_system.positions.copy(),
                        types=tmp_system.types.copy(),
                        saddle_idx=neighbors.copy(),
                        zseed=draw_seed(self.rng),
                    )  # send copy not reference !

                # save future in context :
                futures_context[idx] = {
                    "min": future1,
                    "saddle": future2,
                    # a trial's future holds the raw worker result
                    "raw": trial is not None,
                    "trial": trial
                    if trial is not None and trial.start is not None
                    else None,
                    "neighbors": neighbors,
                    "k_pref": float(ref_event["k_pref"]),
                    # host-side saddle, keeps the row selectable if refinement fails
                    "fallback_saddle": np.array(saddle_positions, copy=True),
                }

        if batch is not None:
            self._finish_exit_trials(batch, futures_context)
        # modify connectivity table entry future1 hold min energy, future2 holds E_saddle
        rows, rate_requests = [], []
        for idx, ctx in futures_context.items():
            trial = ctx.get("trial")
            try:
                E_min = ctx["min"].result() if ctx["min"] is not None else None
                if trial is not None:
                    result_sad = trial.finalize(self.manager, ctx["resolved"])
                else:
                    result_sad = ctx["saddle"].result()
                if ctx.get("raw"):
                    centre = int(self.connectivity_table.df.at[idx, "central_atom"])
                    result_sad = py_artn_refine_result(
                        result_sad, centre, self.config.partn.verbosity
                    )
            except Exception as exc:  # engine/session transport failure
                if self._legacy:
                    raise
                self._skip_refinement(idx, ctx["fallback_saddle"], f"transport: {exc}")
                continue
            if not result_sad.is_ok():
                if self._legacy:
                    return result_sad
                self._skip_refinement(
                    idx, ctx["fallback_saddle"], str(result_sad.err_value())
                )
                continue
            E_sad = result_sad.ok_value().E_saddle
            # pARTn with the active volume, and the Python ARTn refiner, give the barrier
            dE = E_sad if barrier_given else E_sad - E_min

            # also save the refined saddle, keyed by its row
            row = self.connectivity_table.df.loc[idx]
            key = self._saddle_key(
                row.at["state"],
                row.at["state_connexion"],
                row.at["central_atom"],
                row.at["event_connexion"],
                row.at["sym"],
            )
            full_saddle = result_sad.ok_value().saddle_positions
            neighbors = np.asarray(ctx["neighbors"], dtype=int)
            if live:
                source = self.states[key[0]].system
                if (
                    source is None
                    or np.shape(full_saddle) != source.positions.shape
                    or not np.isfinite(full_saddle).all()
                ):
                    self._skip_refinement(idx, None, "invalid full saddle")
                    continue
                outer, vectors = displaced_outer_atoms(
                    source,
                    full_saddle,
                    neighbors,
                    self.config.reconstruction.saddle_disp_thr,
                )
                self.live_saddle_atoms[key] = (neighbors.copy(), outer, vectors[outer])
                if trial is not None and trial.used is not None:
                    self.exit_landings[key] = trial.cache.guards[trial.guard_id]
            self.absorbing_saddle_positions[key] = full_saddle[neighbors]
            self._pair_saddles[
                (int(row.at["state"]), int(row.at["state_connexion"]))
            ] = self.absorbing_saddle_positions[key]
            # prefactor of the reference event, with the refined barrier
            rows.append(idx)
            rate_requests.append(RateRequest(dE=dE, prefactor=ctx["k_pref"]))

        if batch is not None:
            self.adaptive_cache.record_exits(batch)
        # Drain the submitted jobs before declining a hold. Keeping or
        # dropping a shell-only duplicate here could change the exit law.
        if live and self.n_refine_skipped:
            self.export_refusal = "a live displacement exit has no full refinement"
            self.cacheable = False
            return self._refused_build()

        # rate constants of all refined events in one call
        results = self.rate_constant.compute(rate_requests)
        for idx, request, result in zip(rows, rate_requests, results, strict=True):
            if isinstance(result, Ok):
                output = result.ok_value()
            else:  # the strategy failed: use its backup computed with k0
                error = result.err_value()
                output = error.variables["backup"]
                if self.loggers is not None:
                    row = self.connectivity_table.df.loc[idx]
                    self.loggers.warning(
                        "log",
                        "Rate constant compute failed on basin event "
                        f"(state {row['state']} -> {row['state_connexion']}, "
                        f"reference event {row['event_connexion']}) "
                        f"({error.message}), "
                        f"use backup value k0 = {output.prefactor:g} ps^-1",
                    )
            # update connectivity table row
            self.connectivity_table.df.loc[idx, "dE_forward"] = request.dE
            self.connectivity_table.df.loc[idx, "k_forward"] = output.k
        if self.n_refine_skipped > 0:
            n_total = int((~self.connectivity_table.df["transient"]).sum())
            self._warn(
                f"\t :=> Basin refine: {self.n_refine_skipped}/{n_total} absorbing rows "
                "kept unrefined barriers"
            )
        return Ok(None)

    def _map_reference_saddle(
        self, state: int, central_atom: int, event_idx: int, sym: int
    ) -> "np.ndarray | None":
        """PSR-map a reference saddle onto one row's environment, host side.

        The same mapping refine_absorbing() does before refining. It is the only
        saddle geometry a transient -> transient row has, since those are never
        refined. Returns the saddle in the rcut-shell order of ``central_atom``, or
        None when the mapping cannot be trusted.
        """
        ref_event = self.reference_table.table[
            self.reference_table.table["idx_ref"] == event_idx
        ]
        if ref_event.empty:
            return None
        ref_event = ref_event.iloc[0].copy()
        state_data = self.states[state]
        self._ensure_neighbors(state_data)
        positions = state_data.system.positions
        neighbor_list = state_data.neighbors_list.get_neighbors("rcut", central_atom)
        coords1 = positions[neighbor_list]
        coords2 = ref_event.at["initial_positions"]
        if self.config.atomicenvironment.atom_coloring_mode == "full":
            typ1 = list(np.array(state_data.system.types)[neighbor_list])
            typ2 = list(ref_event.at["types"])
        else:
            typ1 = ["X"] * len(coords1)
            typ2 = ["X"] * len(coords2)
        coords1 = geometry.unwrap_relative_to(
            coords1, positions[central_atom], state_data.system.cell
        )
        result = PointSetRegistration.create(
            self.config.psr.style, config=self.config.ira
        ).match_and_check(
            len(coords1),
            typ1,
            coords1,
            len(coords2),
            typ2,
            coords2,
            self.config.psr.matching_score_thr,
            candidate1=int(np.where(np.asarray(neighbor_list) == central_atom)[0][0]),
            candidate2=int(ref_event.at["move_atom_idx"]),
        )
        if not result.is_ok():
            return None
        psr_output = result.ok_value()
        saddle_positions = np.array(ref_event["saddle_positions"], copy=True)
        if sym != 0:
            initial_positions = ref_event["initial_positions"]
            saddle_positions = initial_positions + geometry.transform_positions(
                saddle_positions - initial_positions,
                ref_event["sym_matrix"][sym],
                0,
                ref_event["sym_perm"][sym],
            )
        return geometry.transform_positions(
            saddle_positions,
            psr_output.rotation_matrix,
            psr_output.translation_matrix,
            psr_output.permutation_matrix,
        )

    def _ensure_neighbors(self, state_data: StateData) -> None:
        """Build only the neighbour list of a state (no environments)."""
        if state_data.neighbors_list is None:
            state_data.neighbors_list = NeighborsList(
                state_data.system,
                self.config.atomicenvironment.rnei,
                self.config.atomicenvironment.rcut,
            )

    def _row_saddle_configuration(
        self, row: pd.Series
    ) -> "tuple[np.ndarray, str] | None":
        """Whole-cell saddle positions of one row, with their provenance.

        Saddles are stored in the shell order of each row's central atom, so rows
        on different central atoms are compared after scattering the shell into a
        copy of the from-state positions. Compare live refined rows including
        their displaced outer atoms only with other such rows. Other rows use
        the stored shell or a mapped reference. Return None if neither exists.
        """
        state = int(row["state"])
        central_atom = int(row["central_atom"])
        state_data = self.states.get(state)
        if state_data is None or state_data.system is None:
            return None
        key = self._saddle_key(
            state,
            row["state_connexion"],
            central_atom,
            row["event_connexion"],
            row["sym"],
        )
        details = self.live_saddle_atoms.get(key)
        saddle = self.absorbing_saddle_positions.get(key)
        if details is not None and saddle is not None:
            neighbors, outer, vectors = details
            positions = np.array(state_data.system.positions, copy=True)
            positions[neighbors] = saddle
            positions[outer] += vectors
            return positions, "live_refined"
        self._ensure_neighbors(state_data)
        neighbors = state_data.neighbors_list.get_neighbors("rcut", central_atom)
        provenance = "refined"
        if saddle is None:
            saddle = self._map_reference_saddle(
                state, central_atom, int(row["event_connexion"]), int(row["sym"])
            )
            provenance = "mapped"
        if saddle is None or len(saddle) != len(neighbors):
            return None
        positions = np.array(state_data.system.positions, copy=True)
        positions[neighbors] = saddle
        return positions, provenance

    def collapse_duplicate_rows(self) -> int:
        """Drop rows that catalogue the same hop more than once; return how many.

        The explorer adds one row per (event, central atom, symmetry), so a hop
        found from two central atoms gives two rows with the same (state,
        state_connexion), and both are summed into the generator and k_tot. Two
        rows count as one hop when their saddles agree within
        psr.matching_score_thr (compute_delr), the rule remove_duplicates applies
        to active events. Two different saddles into one state are parallel
        channels and both stay. A refined saddle is never compared with a mapped
        one, and a row with no geometry stays: the collapse can miss a duplicate
        but never merges two channels. The surviving row is the one
        _select_exit_row() would pick, and the dropped rows' central atoms are
        kept in collapsed_central_atoms. Runs without local basins keep every row.
        """
        df = self.connectivity_table.df
        if self._legacy or len(df) < 2:
            return 0
        thr = self.config.psr.matching_score_thr
        to_drop: list = []
        groups = df.groupby(["state", "state_connexion"], sort=False).groups
        for (state, target), labels in groups.items():
            labels = list(labels)
            if len(labels) < 2:
                continue
            state_data = self.states.get(int(state))
            cell = state_data.system.cell if state_data is not None else None
            creating = self._creating_row.get(int(target))
            labels.sort(
                key=lambda label: self._duplicate_candidate_rank(
                    df.loc[label], creating
                )
            )
            kept: list[tuple[np.ndarray, str]] = []
            for label in labels:
                geom = self._row_saddle_configuration(df.loc[label])
                if geom is None:
                    continue
                positions, provenance = geom
                if any(
                    prov == provenance
                    and geometry.compute_delr(positions, kept_positions, cell) < thr
                    for kept_positions, prov in kept
                ):
                    to_drop.append(label)
                else:
                    kept.append((positions, provenance))
        for state_data in self.states.values():
            state_data.release_heavy_objects()
        if not to_drop:
            return 0
        if self.loggers is not None:
            self.loggers.info(
                "log",
                f"\t :=> Basin: collapsed {len(to_drop)} duplicate same-hop rows.",
            )
        self.collapsed_central_atoms.update(
            int(df.at[label, "central_atom"]) for label in to_drop
        )
        self.connectivity_table.df = df.drop(index=to_drop).reset_index(drop=True)
        return len(to_drop)

    def _duplicate_candidate_rank(
        self, row: pd.Series, creating: "tuple[int, int, int, int] | None"
    ) -> tuple[int, int]:
        """Sort key: which row of a duplicate group survives the collapse."""
        identity = (
            int(row["state"]),
            int(row["central_atom"]),
            int(row["event_connexion"]),
            int(row["sym"]),
        )
        is_creating = creating is not None and identity == tuple(creating)
        key = self._saddle_key(
            identity[0], row["state_connexion"], identity[1], identity[2], identity[3]
        )
        return (
            0 if is_creating else 1,
            0 if key in self.absorbing_saddle_positions else 1,
        )

    def is_new_state(self, system: System, moved: "np.ndarray | None" = None) -> int:
        """Return the index of a stored state equivalent to ``system``, or -1.

        The test is ``are_structures_equivalent``'s, with the same answer, done
        faster: each stored state's k-d tree is built once and kept on its
        StateData, and the atoms in ``moved`` (those the reconstruction
        displaced from its parent) are queried first, so most other states are
        rejected after a few queries. The maximum over all atoms is below
        ``tol`` exactly when it is below ``tol`` over both parts.
        """
        if self.config.basin.d_exit is not None:
            return self._known_volume_state(system)
        n_atoms = len(system.positions)
        if moved is None or len(moved) == 0:
            parts = [np.arange(n_atoms)]
        else:
            rest = np.ones(n_atoms, dtype=bool)
            rest[moved] = False
            parts = [np.asarray(moved), np.flatnonzero(rest)]
        box = tuple(np.diag(system.cell).tolist())
        for state_index, state_data in self.states.items():
            if self._equivalent_to_state(system, state_data, parts, box):
                return state_index
        return -1

    def _equivalent_to_state(
        self,
        system: System,
        state_data: StateData,
        parts: "list[np.ndarray]",
        box: tuple,
        tol: float = 0.3,
    ) -> bool:
        """are_structures_equivalent(system, stored state), with the state's tree kept."""
        pos2 = state_data.system.positions
        if len(system.positions) != len(pos2):
            return False
        if (
            self.config.atomicenvironment.atom_coloring_mode == "full"
            and not np.array_equal(system.types, state_data.system.types)
        ):
            return False
        if state_data.kdtree is None or state_data.kdtree[0] != box:
            state_data.kdtree = (box, cKDTree(pos2, boxsize=list(box)))
        tree = state_data.kdtree[1]
        for idx in parts:
            if len(idx) == 0:
                continue
            distances, _ = tree.query(system.positions[idx], k=1)
            if np.max(distances) >= tol:
                return False
        return True

    def _moved_atoms(self, from_state: int, system: System) -> np.ndarray:
        """Return the indices of the atoms whose positions differ from ``from_state``'s."""
        parent = self.states[from_state].system.positions
        return np.flatnonzero(np.any(system.positions != parent, axis=1))

    def _known_volume_state(self, system: System) -> int:
        """Return a stored state inside D6's tolerances, or -1.

        Same atom indices, volume atoms strictly inside 0.1 Å, energies strictly
        inside 1 meV. Atoms outside the held volume are ignored.
        """
        from .closed_export import same_volume_state

        energy = self._built_energy
        if energy is None or self.defect_volume_ids is None:
            raise ValueError(
                "volume state identity needs an energy and the held volume"
            )
        for state_index, state_data in self.states.items():
            if state_data.system is None or state_data.energy is None:
                continue
            if same_volume_state(
                state_data.system.positions,
                state_data.energy,
                system.positions,
                energy,
                self.defect_volume_ids,
                system.cell,
                system.pbc,
            ):
                return state_index
        return -1

    def are_structures_equivalent(
        self,
        pos1: np.ndarray,
        typ1: np.ndarray,
        pos2: np.ndarray,
        typ2: np.ndarray,
        cell: np.ndarray,
        tol: float = 0.3,
    ) -> bool:
        """Return True if every atom of ``pos1`` is within ``tol`` of an atom of ``pos2``.

        In full coloring mode, the types must also match.
        """
        if len(pos1) != len(pos2):
            return False

        # In full coloring mode, two states with the same geometry but a different
        # species arrangement (e.g. an Fe/Ni swap) are distinct; in grey mode they merge.
        if (
            self.config.atomicenvironment.atom_coloring_mode == "full"
            and not np.array_equal(typ1, typ2)
        ):
            return False

        box = np.diag(cell).tolist()
        tree2 = cKDTree(pos2, boxsize=box)
        distances, _ = tree2.query(pos1, k=1)

        return np.max(distances) < tol

    def _ensure_full(self, state_idx: int) -> StateData:
        """Give a state its neighbour lists and environments; keep the last two built.

        A parent's children are built one after another and its absorbing rows
        are refined one after another, so keeping the two most recently used
        states builds each parent once instead of once per child or row. Both
        objects are functions of the state's fixed positions, so keeping them
        changes no result. Older states release theirs (about 35 MB per
        8,800-atom state).
        """
        state = self.states[state_idx]
        if state.system is not None and (
            state.neighbors_list is None or state.environment is None
        ):
            self.n_full_builds += 1
        state.ensure_full_state(self.config)
        self._full_states.pop(state_idx, None)
        self._full_states[state_idx] = None
        while len(self._full_states) > _KEEP_FULL_STATES:
            old, _ = self._full_states.popitem(last=False)
            if old in self.states:
                self.states[old].release_heavy_objects()
        return state

    def is_states_has_unknown_environments(self, state: StateData) -> bool:
        """Return True if the state has an environment that is not known."""
        if (
            set(state.environment.atomic_environment_list).difference(
                self.known_environments
            )
            != set()
        ):
            return True
        else:
            return False

    def _add_state(
        self,
        state_index: int,
        system: System | None = None,
        transient: bool = True,
        visited: bool = False,
        full: bool = False,
        creating_row: "tuple[int, int, int, int] | None" = None,
    ) -> None:
        """Add a new state in the `self.states` dictionnary.

        ``creating_row`` is (from_state, central_atom, event_idx, sym) of the row
        whose reconstruction built ``system`` (see ``_select_exit_row``).
        """
        if creating_row is not None:
            self._creating_row[state_index] = tuple(int(v) for v in creating_row)
        # to fit typing
        neighbors_list = []
        atomic_environment = []

        if full:
            neighbors_list = NeighborsList(
                system,
                self.config.atomicenvironment.rnei,
                self.config.atomicenvironment.rcut,
            )
            atomic_environment = AtomicEnvironment(
                self.config.atomicenvironment.style,
                neighbors_list.neighbors_list["rnei"],
                neighbors_list.neighbors_list["rcut"],
                self.config.atomicenvironment.neighbors_add,
                coordination_threshold=self.config.atomicenvironment.coordination_threshold,
                types=system.types,
                coloring_mode=self.config.atomicenvironment.atom_coloring_mode,
            )
        else:
            neighbors_list = None
            atomic_environment = None
        new_state = StateData(
            system=system,
            environment=atomic_environment,
            neighbors_list=neighbors_list,
            transient=transient,
            visited=visited,
        )
        if self.config.basin.d_exit is not None and state_index != 0:
            new_state.energy = self._built_energy

        self.states[state_index] = new_state
