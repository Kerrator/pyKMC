"""Module implementing Classes to manage reference events and active events."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Iterable

import pandas as pd
from .rate_constant import RateConstant, RateRequest
from .config import Config
import numpy as np
from scipy.spatial import cKDTree
from .environments.graph_nauty import graph
from .system import System
from .neighbors_list import NeighborsList
from .symmetries import added_symmetries, unique_symmetries
from .result import (
    Result,
    ErrorInfo,
    Ok,
    Err,
    ErrorType,
    EventSearchOutput,
    EventRefinementOutput,
    ReconstructionOutput,
)
from .psr import PointSetRegistration
from ase.geometry import wrap_positions

from .utils.geometry import (
    compute_delr,
    per_atom_displacement,
    unwrap_relative_to,
)

if TYPE_CHECKING:
    from typing import Callable

    from .event_recycling import Recycling
    from .log import LogKMC


def _swapped(ends: tuple, other: tuple) -> bool:
    """Return whether ``other`` (start, end) labels are ``ends`` reversed."""
    return bool(other[0] == ends[1] and other[1] == ends[0])


def stored_reverse(table: pd.DataFrame, row: pd.Series) -> pd.Series | None:
    """Return the row that ``row``'s ``idx_backward`` names, if it can be ``row``'s reverse.

    The stored link counts only when the linked row starts where ``row`` ends and
    ends where it starts (topology labels; positions are not compared). Otherwise
    the reverse is not known: no link, a link to a missing row, or a link whose
    labels do not swap. A row with the same label at both ends passes against any
    row with that label, itself included.

    Only readers use this. The link itself is left as stored, because it also
    keeps its target in the catalogue when events are removed (:meth:`remove`).
    """
    idx = row.get("idx_backward")
    if idx is None or pd.isna(idx):
        return None
    match = table[table["idx_ref"] == int(idx)]
    if len(match) != 1:
        return None
    reverse = match.iloc[0]
    ends = (row["event_id"], row["id_final"])
    return (
        reverse if _swapped(ends, (reverse["event_id"], reverse["id_final"])) else None
    )


def stored_reverse_ids(table: pd.DataFrame, refs: Iterable) -> dict[int, int]:
    """Map each ``idx_ref`` in ``refs`` to its stored reverse, as :func:`stored_reverse` decides.

    References whose reverse is not known are left out.
    """
    ids = table["idx_ref"].astype(int)
    ends = dict(
        zip(ids, zip(table["event_id"], table["id_final"], strict=True), strict=True)
    )
    links = dict(zip(ids, table["idx_backward"], strict=True))
    found = {}
    for ref in {int(r) for r in refs if not pd.isna(r)}:
        link = links.get(ref)
        if link is None or pd.isna(link) or int(link) not in ends:
            continue
        if _swapped(ends[ref], ends[int(link)]):
            found[ref] = int(link)
    return found


def _concat_ranges(starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Concatenate ``np.arange(s, s + n)`` for each pair (s, n), without a Python loop."""
    sizes = np.asarray(sizes)
    offsets = np.repeat(np.asarray(starts) - np.cumsum(sizes) + sizes, sizes)
    return offsets + np.arange(sizes.sum())


def _set_rate_constants(
    table: pd.DataFrame,
    rows: list,
    rate_requests: list[RateRequest],
    rate_constant: RateConstant,
) -> list[tuple[int, ErrorInfo]]:
    """Compute the rate constants of `rows` in one call and write `k` and `k_pref`.

    A row whose rate fails gets the backup of the error.

    Parameters
    ----------
    table : pd.DataFrame
        The event table, updated in place.
    rows : list
        Index labels of the rows, one per request.
    rate_requests : list[RateRequest]
        The data required to compute the rate constant of each row.
    rate_constant : RateConstant
        The rate constant of the run.

    Returns
    -------
    list[tuple[int, ErrorInfo]]
        The rows that use the backup, with their error.

    """
    failures = []
    results = rate_constant.compute(rate_requests)
    for row, result in zip(rows, results, strict=True):
        if isinstance(result, Ok):
            output = result.ok_value()
        else:  # the strategy failed: use its backup computed with k0
            output = result.err_value().variables["backup"]
            failures.append((row, result.err_value()))
        table.at[row, "k"] = output.k
        table.at[row, "k_pref"] = output.prefactor
    return failures


class ReferenceEventTable:
    """Store reference events and manage them.

    Parameters
    ----------
    config : Config
        The atomic simulations configuration.
    rate_constant : RateConstant
        Computes the rate constant of new events.
    loggers : LogKMC, optional
        The simulation loggers. Default: nothing is logged.

    """

    def __init__(
        self,
        config: Config,
        rate_constant: RateConstant,
        loggers: LogKMC = None,
    ) -> None:
        self.config = config
        self.rate_constant = rate_constant
        self.loggers = loggers
        self._initialize_table()

    def add_events(
        self, events: list[EventSearchOutput]
    ) -> Result[pd.DataFrame, ErrorInfo]:
        """Events events to the table dataframe.

        Parameters
        ----------
        events : list[EventSearchOutput]
            list of EventSearchOutput dataclass with events to be added to the table dataframe.

        Returns
        -------
        Result[pd.DataFrame, ErrorInfo]
            The results of the operation.

        """
        results_is_valid_events = []
        rate_requests, rows = [], []
        # Check if the event is valid based on is_valid_new_event conditions
        for ev in events:
            res = self.is_valid_new_event(
                min1_positions=ev.min1_positions,
                saddle_positions=ev.saddle_positions,
                min2_positions=ev.min2_positions,
                move1_atom_idx=ev.move1_atom_index,
                move2_atom_idx=ev.move2_atom_index,
                dE_forward=ev.dE_forward,
                dE_backward=ev.dE_backward,
                cell=ev.cell,
                types=ev.types,
            )
            results_is_valid_events.append(res)
            if res.is_ok():
                start = len(self.table)
                self.add(res.ok_value())
                added_rows = self.table.index[start:]

                # Both directions use the forward mover for the saddle region.
                # Each still has its own moving atom.
                rate_requests.append(
                    RateRequest(
                        dE=ev.dE_forward,
                        initial_positions=ev.min1_positions,
                        saddle_positions=ev.saddle_positions,
                        central_atom=ev.move1_atom_index,
                        saddle_center=ev.move1_atom_index,
                    )
                )
                rows.append(added_rows[0])

                # backward event, only if added too
                if len(added_rows) == 2:
                    rate_requests.append(
                        RateRequest(
                            dE=ev.dE_backward,
                            initial_positions=ev.min2_positions,
                            saddle_positions=ev.saddle_positions,
                            central_atom=ev.move2_atom_index,
                            saddle_center=ev.move1_atom_index,
                        )
                    )
                    rows.append(added_rows[1])

        # rate constants of all new events in one call
        failures = _set_rate_constants(
            self.table, rows, rate_requests, self.rate_constant
        )
        if self.loggers is not None:
            for row, error in failures:
                self.loggers.warning(
                    "log",
                    "Rate constant compute failed on reference event "
                    f"{int(self.table.at[row, 'idx_ref'])} ({error.message}), "
                    f"use backup value k0 = {self.table.at[row, 'k_pref']:g} ps^-1",
                )
        # df_valid_events = self.get_valid_events(results_is_valid_events)

        # Check if events in results are not the same :

        # for df in df_valid_events:
        #    self.add(df)

        return results_is_valid_events

    def is_valid_new_event(
        self,
        min1_positions: np.ndarray,
        saddle_positions: np.ndarray,
        min2_positions: np.ndarray,
        move1_atom_idx: int,
        move2_atom_idx: int,
        dE_forward: float,
        dE_backward: float,
        cell: np.ndarray,
        types: list[str] = None,
    ) -> Result[pd.DataFrame, ErrorInfo]:
        """Check if the event has the required conditions to be added to the table DataFrame based on the configuration's parameters.

        Parameters
        ----------
        min1_positions : np.ndarray
            event's positions of the first minimum.
        saddle_positions : np.ndarray
            event's positions of the saddle point.
        min2_positions : np.ndarray
            event's positions of the second minimum.
        move1_atom_idx : int
            index of the atom that moves the most from the first minimum to the
            saddle, the key of the forward event.
        move2_atom_idx : int
            index of the atom that moves the most from the second minimum to the
            saddle, the key of the backward event.
        dE_forward : float
            Energy barrier of the foward event.
        dE_backward : float
            Energy barrier of the backward event.
        cell : np.ndarray
            Simulation box cell.
        types : list[str]
            Event's atom types.

        Returns
        -------
        Result[pd.DataFrame, ErrorInfo]
            The results of the operation.

        """
        # Energy bounds
        emin = self.config.eventsearch.emin_event
        emax = self.config.eventsearch.emax_event
        backward_emin = self.config.eventsearch.backward_emin_event
        energy_asymmetry = self.config.eventsearch.energy_asymmetry

        if dE_forward > emax:  # barrier energy too high, reject the event
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_ENERGY_HIGHER_THAN_THRESHOLD,
                    message="Energy barrier of the event higher than emax_event",
                    details="Energy barrier = {}, energy max threshold = {}".format(
                        dE_forward, emax
                    ),
                )
            )

        elif dE_forward < emin:  # barrier energy too low, reject the event
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_ENERGY_LOWER_THAN_THRESHOLD,
                    message="Energy barrier of the event lower than emin_event",
                    details="Energy barrier = {}, energy min threshold = {}".format(
                        dE_forward, emin
                    ),
                )
            )

        elif (
            dE_backward < emin
        ):  # backard reaction energy barrier too low, reject the event
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_BACKWARD_ENERGY_LOWER_THAN_THRESHOLD,
                    message="Backward energy barrier of the event lower than emin_event",
                    details="Backward Energy barrier = {}, energy min threshold = {}".format(
                        dE_backward, emin
                    ),
                )
            )

        # TODO: check whether this case can still occur, and remove it if not.
        elif (dE_forward > energy_asymmetry * backward_emin) and (
            dE_backward < backward_emin
        ):  # Asymmetric event, reject
            return Err(
                ErrorInfo(
                    type=ErrorType.EVENT_ASYMMETRIC,
                    message="Found event is highly asymmetric",
                    details="Foward barrier eneryg > {} and backward barrier energy < {}".format(
                        energy_asymmetry * backward_emin, backward_emin
                    ),
                )
            )

        else:  # Event is valid, construct event Series
            dfevent_forward, dfevent_backward = self._build_event_series(
                min1_positions=min1_positions,
                saddle_positions=saddle_positions,
                min2_positions=min2_positions,
                index_move=move1_atom_idx,
                index_move_backward=move2_atom_idx,
                dE_forward=dE_forward,
                dE_backward=dE_backward,
                cell=cell,
                types=types,
            )
            if self.is_new_event(
                dfevent=dfevent_forward
            ):  # check if event not already in the catalog
                if dfevent_forward["event_id"] == dfevent_forward["id_final"] and (
                    abs(
                        dfevent_forward["energy_barrier"]
                        - dfevent_backward["energy_barrier"]
                    )
                    < self.config.eventsearch.self_reverse_energy_thr
                ):  # same topology at both ends and a backward barrier close to the
                    # forward one: the event is its own backward event
                    return Ok(dfevent_forward.to_frame().T)  # return only forward event

                # the backward event is not the forward one
                else:
                    backward_ref = self._matching_idx_ref(dfevent_backward)
                    if backward_ref is not None:
                        # backward is already known: store the forward row
                        # alone, linked to the stored backward row
                        dfevent_forward["idx_backward"] = backward_ref
                        return Ok(dfevent_forward.to_frame().T)

                    # backward is also new: return forward and backward event
                    dfevent = pd.concat(
                        [
                            dfevent_forward.to_frame().T,
                            dfevent_backward.to_frame().T,
                        ],
                        ignore_index=True,
                    )
                    return Ok(dfevent)

            else:
                return Err(
                    ErrorInfo(
                        type=ErrorType.EVENT_NOT_NEW,
                        message="Found event already in reference table",
                        details="Same topology",
                    )
                )

    def is_new_event(self, dfevent: pd.Series) -> bool:
        """Check if the constructed event Series is already in the table.

        Parameters
        ----------
        dfevent : pd.Series
            the event's Serie.

        Returns
        -------
        bool
            if the event is in the table.

        """
        return self._matching_idx_ref(dfevent) is None

    def _matching_idx_ref(self, dfevent: pd.Series) -> int | None:
        """Return the ``idx_ref`` of the first stored row the event matches, or None."""
        subset = self.table[self.table["event_id"] == dfevent["event_id"]]
        if subset.empty:
            return None
        # The matching window is independent of the self-reverse threshold.
        gap = (subset["energy_barrier"] - dfevent["energy_barrier"]).abs()
        subset = subset[gap <= 0.25]
        if subset.empty:
            return None

        full = self.config.atomicenvironment.atom_coloring_mode == "full"

        def species(row: pd.Series) -> list[str]:
            """Use real species for full coloring when available."""
            if full and row["types"] is not None:
                return list(row["types"])
            return ["X"] * len(row["saddle_positions"])

        query_types = species(dfevent)
        for _, stored in subset.iterrows():
            stored_types = species(stored)
            # Each registration is independent. Skip the final fit on a saddle miss.
            for field in ("saddle_positions", "final_positions"):
                psr = PointSetRegistration.create(
                    self.config.psr.style, config=self.config.ira
                )
                result = psr.match_and_check(
                    len(dfevent["saddle_positions"]),
                    query_types,
                    dfevent[field],
                    len(stored["saddle_positions"]),
                    stored_types,
                    stored[field],
                    self.config.psr.matching_score_thr,
                    candidate1=int(dfevent["move_atom_idx"]),
                    candidate2=int(stored["move_atom_idx"]),
                )
                if not result.is_ok():
                    break
            else:
                return int(stored["idx_ref"])
        return None

    def get_valid_events(
        self, results_is_valid_event: list[Result[pd.Series, ErrorInfo]]
    ) -> list[pd.Series]:
        """Return the list of successful Result.

        Parameters
        ----------
        results_is_valid_event : list[Result[pd.Series, ErrorInfo]]
            list of Result containing event to be added to the table, or ErrorInfo.

        Returns
        -------
        list[pd.Series]
            list of successful Result.

        """
        return [e.ok_value() for e in results_is_valid_event if e.is_ok()]

    def add(self, dfevent: pd.DataFrame) -> None:
        """Add the validated event rows to the reference table.

        Parameters
        ----------
        dfevent : pd.DataFrame
            The forward row and, if new and distinct, its backward row.

        """
        ref = self.max_idx_ref()
        if len(dfevent) == 1:
            dfevent["idx_ref"] = ref
            if dfevent.iloc[0].get("idx_backward", -1) == -1:
                dfevent["idx_backward"] = ref
        else:
            dfevent.loc[0, "idx_ref"] = ref
            dfevent.loc[0, "idx_backward"] = ref + 1
            dfevent.loc[1, "idx_ref"] = ref + 1
            dfevent.loc[1, "idx_backward"] = ref

        self.table = pd.concat([self.table, dfevent], ignore_index=True)

    def has_id_subset_table(self, ids: list[str]) -> pd.DataFrame:
        """Return subset table with event having id in ids.

        Parameters
        ----------
        ids : list[str]
            list of IDs.

        Returns
        -------
        pd.DataFrame
            Subset of the reference table dataframe with only event having IDs in ids.

        """
        return self.table[self.table["event_id"].isin(ids)]

    def _build_event_series(
        self,
        min1_positions: np.ndarray,
        saddle_positions: np.ndarray,
        min2_positions: np.ndarray,
        index_move: int,
        index_move_backward: int,
        dE_forward: float,
        dE_backward: float,
        cell: np.ndarray,
        types: list[str] = None,
    ) -> tuple[pd.Series, pd.Series]:
        """Build foward and backward events Series.

        Parameters
        ----------
        min1_positions : np.ndarray
            event's positions of the first minimum.
        saddle_positions : np.ndarray
            event's positions of the saddle point.
        min2_positions : np.ndarray
            event's positions of the second minimum.
        index_move : int
            index of the atom that moves the most from the first minimum to the
            saddle, the key of the forward event.
        index_move_backward : int
            index of the atom that moves the most from the second minimum to the
            saddle, the key of the backward event: the atom a search started from
            the second minimum keys the transition on, so that the same transition
            found later from that end has the same event_id and is known.
        dE_forward : float
            Energy barrier of the foward event.
        dE_backward : float
            Energy barrier of the backward event.
        cell : np.ndarray
            Simulation box cell.
        types : list[str], optional
            Element type of each atom. When provided, the per-event local types are
            always stored in the ``types`` column (both coloring modes, so the schema
            is mode-independent). Colouring is only *applied* to graph
            hashing/symmetry detection when the configured coloring mode is 'full'.

        Returns
        -------
        tuple[pd.Series, pd.Series]
            tuple containing :
            - a pd.Series of the foward reaction.
            - a pd.Series of the backward reaction.

        """
        full = self.config.atomicenvironment.atom_coloring_mode == "full"
        # Only use element types for graph/symmetry computation in full coloring mode
        graph_types = types if full else None

        # compute neighbors list for initial, saddle and final positions -> to compute graphs
        # Only the moving atom's rcut list and the rnei lists of the atoms in it are
        # needed, so only these are queried, on the same periodic cKDTree as in
        # NeighborsList: the lists, and the atom order of the crops, are the same.
        rnei = self.config.atomicenvironment.rnei
        rcut = self.config.atomicenvironment.rcut
        box = [cell[0][0], cell[1][1], cell[2][2]]

        # TODO need to see how to deal with different style for atomic environment ID
        # Compute all needed topology ID :
        environments = []
        topology_ids = []
        for positions, keys in (
            (min1_positions, [index_move]),
            (saddle_positions, [index_move, index_move_backward]),
            (min2_positions, [index_move_backward]),
        ):
            tree = cKDTree(positions, boxsize=box)
            environment = {
                key: tree.query_ball_point(positions[key], rcut) for key in keys
            }
            first_neighbors = {}
            for key in keys:
                for atom in environment[key]:
                    if atom in first_neighbors:
                        continue
                    neighbors = tree.query_ball_point(positions[atom], rnei)
                    neighbors.remove(atom)  # don't have self as neighbor
                    first_neighbors[atom] = neighbors
            topology_ids.append(
                graph(first_neighbors, environment, atom_idx=keys, types=graph_types)
            )
            environments.append(environment)
        (id_min1,), (id_saddle, id_saddle_backward), (id_min2,) = topology_ids
        # id_min2 is the backward event_id, also the forward id_final that
        # stored_reverse compares

        def build_row(backward: bool) -> pd.Series:
            """Crop one direction around its own mover, keeping the neighbour order."""
            if backward:
                key, source, product = (
                    index_move_backward,
                    min2_positions,
                    min1_positions,
                )
                neighbors = np.asarray(environments[2][key])
                start_id, saddle_id, end_id = id_min2, id_saddle_backward, id_min1
                barrier = dE_backward
            else:
                key, source, product = index_move, min1_positions, min2_positions
                neighbors = np.asarray(environments[0][key])
                start_id, saddle_id, end_id = id_min1, id_saddle, id_min2
                barrier = dE_forward

            initial = source[neighbors]
            saddle = saddle_positions[neighbors]
            final = product[neighbors]
            # The search centres the full event on its forward key.
            if key != index_move:
                initial = unwrap_relative_to(initial, source[key], cell)
                saddle = unwrap_relative_to(saddle, source[key], cell)
                final = unwrap_relative_to(final, source[key], cell)

            local_types = (
                list(np.array(types)[neighbors]) if types is not None else None
            )
            sym_matrix, sym_perm = unique_symmetries(
                initial,
                final,
                self.config.ira.sym_thr,
                types=local_types if full else None,
                origin=source[key],
            )
            native = len(sym_matrix)
            if self.config.ira.added_copies:
                sym_matrix, sym_perm = added_symmetries(
                    initial,
                    saddle,
                    final,
                    sym_matrix,
                    sym_perm,
                    self.config.psr.matching_score_thr,
                    types=local_types if full else None,
                    origin=source[key],
                )
            mover = np.where(neighbors == key)[0][0]
            row = pd.Series(
                {
                    "idx_ref": -1,
                    "event_id": start_id,
                    "initial_positions": initial,
                    "saddle_positions": saddle,
                    "final_positions": final,
                    "types": local_types,
                    "energy_barrier": barrier,
                    "k": np.nan,
                    "k_pref": np.nan,
                    "id_saddle": saddle_id,
                    "id_final": end_id,
                    "move_atom_idx": mover,
                    "sym_matrix": sym_matrix,
                    "sym_perm": sym_perm,
                    "idx_backward": -1,
                    "dra": np.linalg.norm(initial[mover] - saddle[mover]),
                }
            )
            if self.config.ira.added_copies:
                row["sym_native"] = native  # the copies before it are made at sym_thr
            return row

        return build_row(backward=False), build_row(backward=True)

    def max_idx_ref(self) -> int:
        """Return the next free ``idx_ref`` (max + 1)."""
        if len(self.table) == 0:
            return 0
        else:
            return int(self.table["idx_ref"].max()) + 1

    def _initialize_table(self) -> None:
        """Initialize the reference event table.

        If a path to a reference table is in the configurations it reads it, otherwise initialize an empty dataframe.
        """
        if self.config.control.reference_table is not None:
            self.table = pd.read_pickle(self.config.control.reference_table)
            self._remake_added_copies()
        else:
            self.table = pd.DataFrame(
                {
                    "idx_ref": pd.Series(dtype="int64"),
                    "event_id": pd.Series(dtype="str"),
                    "initial_positions": pd.Series(dtype="object"),
                    "saddle_positions": pd.Series(dtype="object"),
                    "final_positions": pd.Series(dtype="object"),
                    "types": pd.Series(dtype="object"),
                    "energy_barrier": pd.Series(dtype="float64"),
                    "k": pd.Series(dtype="float64"),
                    "k_pref": pd.Series(dtype="float64"),
                    "id_saddle": pd.Series(dtype="str"),
                    "id_final": pd.Series(dtype="str"),
                    "move_atom_idx": pd.Series(dtype="int64"),
                    "sym_matrix": pd.Series(dtype="object"),
                    "sym_perm": pd.Series(dtype="object"),
                    "idx_backward": pd.Series(dtype="int64"),
                    "dra": pd.Series(dtype="float64"),
                }
            )

    def _remake_added_copies(self) -> None:
        """Drop a loaded table's added copies, then add them again if `added_copies` is on."""
        table = self.table
        if "sym_native" in table.columns:
            native = table["sym_native"].astype(int)
            for column in ("sym_matrix", "sym_perm"):
                table[column] = [
                    c[:n] for c, n in zip(table[column], native, strict=True)
                ]
            table = table.drop(columns="sym_native")
        if self.config.ira.added_copies:
            full = self.config.atomicenvironment.atom_coloring_mode == "full"
            copies = [
                added_symmetries(
                    row["initial_positions"],
                    row["saddle_positions"],
                    row["final_positions"],
                    row["sym_matrix"],
                    row["sym_perm"],
                    self.config.psr.matching_score_thr,
                    # An older catalogue may have no types or move atom
                    types=list(row["types"])
                    if full and row.get("types") is not None
                    else None,
                    origin=None
                    if pd.isna(row.get("move_atom_idx"))
                    else row["initial_positions"][int(row["move_atom_idx"])],
                )
                for _, row in table.iterrows()
            ]
            table["sym_native"] = [len(c) for c in table["sym_matrix"]]
            table["sym_matrix"] = [matrix for matrix, _ in copies]
            table["sym_perm"] = [perm for _, perm in copies]
        self.table = table

    def remove(self, idx_refs: list[int]) -> set[int]:
        """Remove the events with ``idx_ref`` in ``idx_refs`` and their backward events.

        Several forward rows can share one backward row: a new forward row whose
        backward event is already known is linked to the stored row (see
        :meth:`is_valid_new_event`). A backward row is therefore removed with its
        forward row only if no remaining row still uses it, and the links of the
        remaining rows are repaired.

        Parameters
        ----------
        idx_refs : list[int]
            logical ids (``idx_ref``) of the events to be removed.

        Returns
        -------
        set[int]
            The ``idx_ref`` values actually deleted. The caller uses it to evict
            active rows orphaned by the purge (see :meth:`ActiveEventTable.drop_orphans`).

        """
        # backward[row] = the row of its backward event, e.g. {10: 11, 11: 10, 20: 11}
        backward = dict(
            zip(
                self.table["idx_ref"].astype(int),
                self.table["idx_backward"].astype(int),
                strict=True,
            )
        )
        # used_by[row] = rows that have this row as backward event, e.g. {11: {10, 20}, 10: {11}}
        # (a row that is its own backward event is left out)
        used_by = {}
        for ref, bwd in backward.items():
            if ref != bwd:
                used_by.setdefault(bwd, set()).add(ref)

        to_remove = {int(i) for i in idx_refs} & backward.keys()

        # Step 1: remove each event's backward row too, unless another event
        # that stays in the table also uses it as its backward event.
        for ref in list(to_remove):
            bwd = backward[ref]
            still_used = used_by.get(bwd, set()) - to_remove
            if not still_used:
                to_remove.add(bwd)

        # Step 2: a row that stays but whose backward row was removed must be fixed:
        # - if another row that stays uses it as its backward event, link to that row;
        # - otherwise it has no backward event left, so remove it too.
        relink = {}
        for ref, bwd in backward.items():
            if ref in to_remove or bwd not in to_remove:
                continue  # row removed, or its backward row is still there: nothing to fix
            candidates = used_by.get(ref, set()) - to_remove
            if candidates:
                relink[ref] = min(candidates)
            else:
                to_remove.add(ref)

        # Only refs that were actually present count as removed.
        removed = set(
            self.table.loc[self.table["idx_ref"].isin(to_remove), "idx_ref"].astype(int)
        )
        self.table = self.table[~self.table["idx_ref"].isin(to_remove)].reset_index(
            drop=True
        )
        for ref, new_bwd in relink.items():
            self.table.loc[self.table["idx_ref"] == ref, "idx_backward"] = new_bwd

        return removed

    def save(self, outfile: str = "reference_table.pickle") -> None:
        """Save the reference event table to a pickle file.

        Parameters
        ----------
        outfile : str, optional
            path to the output file, by default 'reference_table.pickle'.

        """
        self.table.to_pickle(outfile)


class ActiveEventTable:
    """Store active events and manage them.

    Parameters
    ----------
    config : Config
        The atomic simulations configuration.
    rate_constant : RateConstant
        Computes the rate constant of new events.
    event_dataframe : pd.DataFrame, optional
        An table with active event use to initialize the table. by default 'None'.

    """

    def __init__(
        self,
        config: Config,
        rate_constant: RateConstant,
        event_dataframe: pd.DataFrame = None,
        recycler: "Recycling | None" = None,
    ):
        self.config = config
        self.rate_constant = rate_constant
        # Optional recycling plugin. If attached, `prune_for_recycling` keeps
        # the rows the recycler selects between KMC steps. If None, the table
        # is cleared at the end of each step (matching prior behavior).
        self.recycler = recycler
        # (site, event) pairs built again next step instead of carried: those with
        # added copies, and those that lost a placement to one
        self.incomplete: set[tuple[int, int]] = set()
        # The placements the last check of added copies left out, and why
        self.left_out: list[dict] = []
        # The rows the last removal of duplicates dropped, for a stricter comparison
        self.dropped: pd.DataFrame | None = None

        if event_dataframe is not None:
            if not isinstance(event_dataframe, pd.DataFrame):
                raise TypeError("event_dataframe must be a pandas DataFrame or None.")
            self.table = event_dataframe
        else:
            columns = {
                "atom_index": pd.Series(dtype="int64"),
                "saddle_positions": pd.Series(dtype="object"),
                "final_positions": pd.Series(dtype="object"),
                "neighbors": pd.Series(dtype="object"),
                "outer_atoms": pd.Series(dtype="object"),
                "outer_saddle_displacements": pd.Series(dtype="object"),
                "shell_positions": pd.Series(dtype="object"),
                "energy_barrier": pd.Series(dtype="float64"),
                "k": pd.Series(dtype="float64"),
                "k_pref": pd.Series(dtype="float64"),
                "num_reference_event": pd.Series(dtype="int64"),
                "refined": pd.Series(dtype="str"),
            }
            self.table = pd.DataFrame(columns)

    def prune_for_recycling(
        self,
        executed_idx: int,
        system: System,
        positions_pre: np.ndarray,
    ) -> None:
        """Replace `self.table` with the rows that survive the recycler's filter.

        An `(atom_index, num_reference_event)` pair that loses a row here, to the
        recycler or as an unrefined row, is dropped whole. If no recycler is
        attached, clear the table (matches the prior end-of-step
        `del active_table` behavior).
        """
        incomplete, self.incomplete = self.incomplete, set()
        if self.recycler is None:
            self.table = self.table.iloc[0:0].reset_index(drop=True)
        else:
            rows_before = Counter(self._pairs())
            self.table = self.recycler.select_recyclable(
                self,
                executed_idx,
                system,
                positions_pre,
            )
            # An unrefined row is never carried: whether an event is refined is
            # decided every step from the events that apply in that step
            # (`Control.refine_thr`), and a carried pair is skipped by
            # `Refinement.execute`. Dropping the row lets the next step build it
            # again and refine it once it matters.
            if len(self.table) > 0:
                refined = self.table["refined"].isin(["T", "RT"])
                self.table = self.table.loc[refined].reset_index(drop=True)
            if len(self.table) > 0 and incomplete:
                whole = [pair not in incomplete for pair in self._pairs()]
                self.table = self.table.loc[whole].reset_index(drop=True)
            # A pair that loses a row in this prune is dropped whole:
            # `Refinement.execute` skips every symmetric copy of a carried pair,
            # so the lost copy would be missing from the next step's table and
            # from its total rate. The dropped pair is built again next step if
            # its event still applies. Rows are counted from the start of this
            # prune: a copy removed earlier in the step is not counted.
            if len(self.table) > 0:
                rows_after = Counter(self._pairs())
                whole = [
                    rows_after[pair] == rows_before[pair] for pair in self._pairs()
                ]
                self.table = self.table.loc[whole].reset_index(drop=True)
            # Mark carried-over rows in the events log: a recycled row shows as
            # 'RT' instead of 'T'. Idempotent for rows recycled over multiple
            # steps.
            if len(self.table) > 0:
                self.table["refined"] = [
                    "R" + r if isinstance(r, str) and not r.startswith("R") else r
                    for r in self.table["refined"]
                ]

    def _pairs(self) -> list[tuple[int, int]]:
        """Return the `(atom_index, num_reference_event)` pair of each row, in order."""
        return list(
            zip(
                self.table["atom_index"].astype(int).tolist(),
                self.table["num_reference_event"].astype(int).tolist(),
                strict=True,
            )
        )

    def existing_pairs(self) -> set[tuple[int, int]]:
        """Return `(atom_index, num_reference_event)` tuples already in the table.

        Used by `Refinement.execute` to skip pairs that survived the last step
        and don't need to be refined again.
        """
        if len(self.table) == 0:
            return set()
        return set(self._pairs())

    def add_events(
        self,
        events: EventRefinementOutput | list[EventRefinementOutput],
        reference_table: ReferenceEventTable,
    ) -> None:
        """Add active events to the table.

        Parameters
        ----------
        events : EventRefinementOutput | list[EventRefinementOutput]
            An EventRefinementOuput dataclass, or a list of it, with active event to be added to the table.
        reference_table : ReferenceEventTable
            The reference event table of the simulation.

        Raises
        ------
        TypeError
            if events is not a EventRefinementOuput dataclass or a list of it.

        """
        if isinstance(events, list):
            dfactive = []
            for e in events:
                dfactive.append(self.build_event_series(e))
        elif isinstance(events, EventRefinementOutput):
            dfactive = self.build_event_series(events)
        else:
            raise TypeError(
                "Input 'events' must be an EventRefinementOutput dataclass or a list of it."
            )
        start = len(self.table)
        self.add(dfactive)
        rows = self.table.index[start:]

        # prefactor of the reference event, with the barrier of the active event
        reference_prefactors = reference_table.table.set_index("idx_ref")["k_pref"]
        rate_requests = [
            RateRequest(
                dE=float(self.table.at[row, "energy_barrier"]),
                prefactor=float(
                    reference_prefactors.loc[
                        int(self.table.at[row, "num_reference_event"])
                    ]
                ),
            )
            for row in rows
        ]

        # rate constants of all new events in one call
        _set_rate_constants(self.table, rows, rate_requests, self.rate_constant)

    def add(self, dfevents: pd.Series | list[pd.Series]) -> None:
        """Add a pd.Series of the active events.

        Parameters
        ----------
        dfevents : pd.Series | list[pd.Series]
            a pd.Series of an event to be added to the table, or a list of it.

        Raises
        ------
        TypeError
            if dfevents is not a pd.Series.

        """
        if isinstance(dfevents, pd.Series):
            df_to_add = dfevents.to_frame().T
        elif isinstance(dfevents, list):
            if not all(isinstance(s, pd.Series) for s in dfevents):
                raise TypeError("All elements in the input list must be pandas Series.")
            df_to_add = pd.DataFrame(dfevents)
        else:
            raise TypeError(
                "Input 'dfevents' must be a pandas Series or a list of pandas Series."
            )

        self.table = pd.concat([self.table, df_to_add], ignore_index=True)

    def build_event_series(
        self, event_refinement_output: EventRefinementOutput
    ) -> pd.Series:
        """Build an event Series based on the EventRefinementOuput dataclass.

        Parameters
        ----------
        event_refinement_output : EventRefinementOutput
            The dataclass with the active event informations.

        Returns
        -------
        pd.Series
            The pd.Series of the event.

        """
        # k and k_pref are computed by add_events, for all new events at once
        dfactive = pd.Series(
            {
                "atom_index": event_refinement_output.central_atom_index,
                "saddle_positions": event_refinement_output.saddle_positions,
                "final_positions": event_refinement_output.min2_positions,
                "neighbors": event_refinement_output.neighbors,
                "outer_atoms": event_refinement_output.outer_atoms,
                "outer_saddle_displacements": (
                    event_refinement_output.outer_saddle_displacements
                ),
                "shell_positions": event_refinement_output.shell_positions,
                "energy_barrier": event_refinement_output.dE_forward,
                "k": np.nan,
                "k_pref": np.nan,
                "num_reference_event": event_refinement_output.num_reference_event,
                "refined": event_refinement_output.refined,
            }
        )
        if event_refinement_output.added:
            dfactive["added"] = True
        if event_refinement_output.rescued:
            dfactive["rescued"] = True
        if event_refinement_output.retried is not None:
            dfactive["retried"] = event_refinement_output.retried
        return dfactive

    def remove(self, ind: int | list[int]) -> None:
        """Remove the event at row ``ind``.

        Parameters
        ----------
        ind : int
            index of the row to be removed
        """
        self.table = self.table.drop(ind)
        self.table = self.table.reset_index(drop=True)

    def drop_orphans(self, removed_refs: set[int]) -> int:
        """Evict active rows whose reference event was purged.

        The active table persists across KMC steps (recycled rows carry over),
        so when ``ReferenceEventTable.remove`` deletes a reference event the rows
        still pointing at it become orphans that crash the next step's lookups.

        Parameters
        ----------
        removed_refs : set[int]
            ``idx_ref`` values just deleted from the reference table (forward and
            backward), as returned by :meth:`ReferenceEventTable.remove`.

        Returns
        -------
        int
            Number of active rows evicted.

        """
        if not removed_refs or len(self.table) == 0:
            return 0
        orphan_mask = self.table["num_reference_event"].isin(removed_refs)
        n_orphans = int(orphan_mask.sum())
        if n_orphans:
            self.table = self.table[~orphan_mask].reset_index(drop=True)
        return n_orphans

    def _saddle_atom_ids(
        self, label: int, neighbors_list: NeighborsList | None
    ) -> np.ndarray:
        """Atom ids, in order, that the row's `saddle_positions` follow.

        A row stores the rcut neighbors order of the step it was refined in. A
        recycled row must be compared in that order: the neighbors list is rebuilt
        every step, and once the system has moved it holds the same atoms in
        another order. A row without a stored order uses the current list.
        """
        if "neighbors" in self.table.columns:
            ids = self.table.at[label, "neighbors"]
            if isinstance(ids, np.ndarray):
                return ids
        atom = self.table.at[label, "atom_index"]
        return np.asarray(neighbors_list.get_neighbors("rcut", atom), dtype=int)

    def _symmetric_repeats(
        self,
        subset: pd.DataFrame,
        neighbors_list: NeighborsList | None,
        cell: np.ndarray | None,
    ) -> list[tuple[int, int]]:
        """Return each later duplicate at another center for one reference.

        Every pair is an earlier row and the later one that it makes a duplicate.
        """
        # Compare j with earlier rows centered in its environment, even if
        # they are also dropped. Every shared saddle displacement must be
        # strictly below matching_score_thr.
        labels = subset.index.to_numpy()
        centers = subset["atom_index"].to_numpy()

        # Each row's environment: its atoms (unique, sorted) and their saddle
        # positions, all rows end to end. An atom listed twice takes its last
        # position, as a dict {atom: index} would.
        env_atoms, env_positions = [], []
        for label in labels:
            env = np.asarray(self._saddle_atom_ids(label, neighbors_list))
            atoms, first_from_end = np.unique(env[::-1], return_index=True)
            last = len(env) - 1 - first_from_end
            env_atoms.append(atoms)
            env_positions.append(np.asarray(subset.at[label, "saddle_positions"])[last])
        sizes = np.array([len(atoms) for atoms in env_atoms])
        if sizes.sum() == 0:
            return []
        starts = np.cumsum(sizes) - sizes
        flat_atoms = np.concatenate(env_atoms)
        flat_positions = np.concatenate(env_positions)

        # rows sorted by central atom, to find the rows centred on given atoms
        by_center = np.argsort(centers, kind="stable")
        sorted_centers = centers[by_center]

        # slot[a]: where atom a sits in flat_* for the row j being checked, else -1
        slot = np.full(max(flat_atoms.max(), centers.max()) + 1, -1)
        thr = self.config.psr.matching_score_thr

        duplicates = []
        for j in range(len(labels)):
            atoms_j = env_atoms[j]
            lo = np.searchsorted(sorted_centers, atoms_j, side="left")
            hi = np.searchsorted(sorted_centers, atoms_j, side="right")
            rows = by_center[_concat_ranges(lo, hi - lo)]
            rows = rows[(rows < j) & (centers[rows] != centers[j])]
            if len(rows) == 0:
                continue

            slot[atoms_j] = starts[j] + np.arange(sizes[j])
            # every environment atom of every candidate row i, and where it is in j
            in_i = _concat_ranges(starts[rows], sizes[rows])
            in_j = slot[flat_atoms[in_i]]
            slot[atoms_j] = -1
            shared = in_j >= 0
            pair = np.repeat(np.arange(len(rows)), sizes[rows])[shared]
            if len(pair) == 0:
                continue  # no shared atoms: not a duplicate

            pos_i = flat_positions[in_i[shared]]
            pos_j = flat_positions[in_j[shared]]
            if cell is None:
                dist = np.linalg.norm(pos_j - pos_i, axis=1)
            else:
                dist = per_atom_displacement(pos_i, pos_j, cell)
            # delr of each pair: max over its shared atoms (pair is sorted)
            first = np.flatnonzero(np.r_[True, pair[1:] != pair[:-1]])
            delr = np.maximum.reduceat(dist, first)
            close = pair[first][delr < thr]
            duplicates += [(labels[i], labels[j]) for i in rows[close]]
        return duplicates

    def _repeats_at_one_atom(
        self,
        rows: pd.DataFrame,
        neighbors_list: NeighborsList | None,
        cell: np.ndarray | None,
    ) -> list[tuple[int, int]]:
        """Return the pairs of ``rows`` at one atom that are duplicates, in order."""
        # Sub dataframes with events grouped by central_atom and dE
        tol_energy = 0.1  # eV
        grouped = []

        for idx, row in rows.iterrows():
            central_atom = row["atom_index"]
            dE = row["energy_barrier"]

            subset = rows[
                (rows["atom_index"] == central_atom)
                & (abs(rows["energy_barrier"] - dE) < tol_energy)
            ]
            grouped.append((idx, subset))

        # For each group, check duplicated by computing delr
        duplicates = []
        for idx, subset in grouped:
            sad_ref = np.array(rows.loc[idx, "saddle_positions"])
            min2_ref = np.array(rows.loc[idx, "final_positions"])
            ids_ref = (
                None
                if neighbors_list is None
                else self._saddle_atom_ids(idx, neighbors_list)
            )
            for jdx in subset.index:
                if jdx <= idx:
                    continue  # dont compute twice
                sad_comp = np.array(rows.loc[jdx, "saddle_positions"])
                min2_comp = np.array(rows.loc[jdx, "final_positions"])
                if ids_ref is not None:
                    ids_comp = self._saddle_atom_ids(jdx, neighbors_list)
                    if not np.array_equal(ids_ref, ids_comp):
                        # a recycled row: compare atom by atom, not by position
                        if set(ids_ref.tolist()) != set(ids_comp.tolist()):
                            continue  # another environment, not a duplicate
                        order = pd.Index(ids_comp).get_indexer(ids_ref)
                        sad_comp = sad_comp[order]
                        min2_comp = min2_comp[order]
                delr_sad = compute_delr(sad_ref, sad_comp, cell)
                delr_min2 = compute_delr(min2_ref, min2_comp, cell)
                if (
                    delr_sad < self.config.psr.matching_score_thr
                    and delr_min2 < self.config.psr.matching_score_thr
                ):
                    duplicates.append((idx, jdx))
        return duplicates

    @staticmethod
    def _placed_twice(rows: pd.DataFrame) -> list[pd.DataFrame]:
        """Return the rows of each event that some atom has more than once.

        Only these are compared at different atoms.
        """
        counts = rows.groupby(["atom_index", "num_reference_event"]).size()
        symmetric_num_ref = counts[counts > 1].index.get_level_values(1).unique()
        return [rows[rows["num_reference_event"] == n] for n in symmetric_num_ref]

    def possible_repeats(
        self, live: tuple[np.ndarray, np.ndarray, bool | np.ndarray]
    ) -> set[tuple[int, int]]:
        """Return the pairs of rows of which one can be dropped for the other.

        These are the comparisons of :meth:`remove_duplicates`, made for either order of
        the two rows, so the table's order plays no part. An added copy is compared by its
        path there. Here it only needs a row around it whose saddle, installed on the
        ``live`` minimum, is within the limit. Every row has to hold its ``neighbors``.
        """
        _, cell, pbc = live
        added = self.table.get("added", pd.Series(index=self.table.index)).eq(True)
        rows = self.table.loc[~added]
        found = self._repeats_at_one_atom(rows, None, cell)
        for subset in self._placed_twice(rows):
            for ordered in (subset, subset.iloc[::-1]):
                found += self._symmetric_repeats(ordered, None, cell)
        self._regions = {}
        labels = self.table.index.tolist()
        for i in self.table.index[added]:
            for j in self._around(i, [j for j in labels if j != i], None):
                atoms = np.union1d(self._region(i, None), self._region(j, None))
                saddles = [self._saddle_on(n, atoms, live, None) for n in (i, j)]
                if compute_delr(*saddles, cell, pbc) < self.config.psr.matching_score_thr:  # fmt: skip
                    found.append((i, j))
        return {(int(min(pair)), int(max(pair))) for pair in found}

    def remove_duplicates(
        self,
        cell: np.ndarray,
        neighbors_list: NeighborsList = None,
        reconstruct: Callable[[int, ActiveEventTable], Result] | None = None,
        positions: np.ndarray | None = None,
        log: Callable[[str], None] | None = None,
        pbc: bool | np.ndarray = True,
    ) -> None:
        """Loop over all active events in the DataFrame, check if there are duplicates by computing delr.

        Rows of added copies (``[IRA] added_copies``) take no part. They are
        checked afterwards, one by one, by :meth:`_check_added`, with
        ``reconstruct`` on the live ``positions``.
        """
        self.left_out, self.dropped = [], None
        added = self.table.get("added", pd.Series(dtype=object)).eq(True)
        if added.any():
            aside = self.table.loc[added]
            self.table = self.table.loc[~added].reset_index(drop=True)
            self.remove_duplicates(cell, neighbors_list)
            if any(x is None for x in (reconstruct, positions, neighbors_list, log)):
                raise ValueError("Added copies need a check on the live minimum")
            self._check_added(
                aside, reconstruct, (positions, cell, pbc), neighbors_list, log
            )
            return
        # 1. Check duplicates on central atoms : to be sure
        repeats = self._repeats_at_one_atom(self.table, neighbors_list, cell)

        # 2. Check duplicates due to symmetric events applied on different central atoms.
        # Group by same generic event if generic event has symmetries meaning that the same generic event has been applied to same central atom
        if (
            neighbors_list is not None
        ):  # need neighbors list to remove symmetric duplicates
            for subset in self._placed_twice(self.table):
                repeats += self._symmetric_repeats(subset, neighbors_list, cell)

        duplicates = sorted({later for _, later in repeats})
        self.dropped = self.table.loc[duplicates]
        self.remove(duplicates)

    def _check_added(
        self,
        added: pd.DataFrame,
        reconstruct: Callable[[int, ActiveEventTable], Result],
        live: tuple[np.ndarray, np.ndarray, bool | np.ndarray],
        neighbors_list: NeighborsList,
        log: Callable[[str], None],
    ) -> None:
        """Append the added copies that hold on the live minimum and repeat no kept hop.

        The copies are taken in a fixed order (catalogue event, site, barrier,
        saddle), whatever order they came in. Each is reconstructed on the live
        minimum and dropped if that fails or returns to the start. Each kept row
        around it whose saddle is within `[PSR] matching_score_thr` of its own is
        reconstructed too, for the comparison only. If it lands with saddle and end
        within the limit, the copy repeats it and is dropped. If it misses its own
        end but lands there all the same, it is the same hop failing: a native row
        then leaves the table for this step, with no purge, and the copy takes its
        place. No other row is changed.
        """
        positions, cell, pbc = live
        thr = self.config.psr.matching_score_thr
        self._regions: dict[int, np.ndarray] = {}

        def rank(row: pd.Series) -> tuple:
            arrays = [row["saddle_positions"], row["final_positions"]]
            if isinstance(row["outer_atoms"], np.ndarray):
                arrays += [row["outer_atoms"], row["outer_saddle_displacements"]]
            return (
                int(row["num_reference_event"]),
                int(row["atom_index"]),
                float(row["energy_barrier"]),
                *(np.round(np.asarray(a, float), 6).tobytes() for a in arrays),
            )

        order = sorted(range(len(added)), key=lambda i: rank(added.iloc[i]))
        start = len(self.table)
        self.table = pd.concat([self.table, added.iloc[order]], ignore_index=True)
        if "checked" not in self.table.columns:
            self.table["checked"] = pd.Series([None] * len(self.table), dtype=object)
        landed: dict[int, tuple[ReconstructionOutput | None, bool]] = {}

        def delr(a: np.ndarray, b: np.ndarray) -> float:
            return compute_delr(a, b, cell, pbc)

        def landing(label: int) -> tuple[ReconstructionOutput | None, bool]:
            """Where a row's path ends, and whether its reconstruction passed."""
            checked = self.table.at[label, "checked"]
            if isinstance(checked, ReconstructionOutput):
                return checked, True
            if label not in landed:  # for this comparison only
                result = reconstruct(label, self)
                if result.is_ok():
                    landed[label] = result.ok_value(), True
                else:  # only a missed end says where it went
                    found = (result.err_value().variables or {}).get("landing")
                    landed[label] = found, False
            return landed[label]

        def leave_out(label: int, reason: str) -> None:
            row = self.table.loc[label]
            self.left_out.append(
                {
                    "reference": int(row["num_reference_event"]),
                    "atom": int(row["atom_index"]),
                    "added": row["added"] is True,
                    "barrier_eV": float(row["energy_barrier"]),
                    "rate_ps_inv": float(row["k"]),
                    "reason": reason,
                }
            )

        def where(label: int) -> str:
            return "site {} of reference {}".format(
                self.table.at[label, "atom_index"],
                self.table.at[label, "num_reference_event"],
            )

        kept, dropped = list(range(start)), []
        for label in range(start, len(self.table)):
            result = reconstruct(label, self)
            path = result.ok_value() if result.is_ok() else None
            reason, failing = None, []
            if path is None:
                reason = result.err_value().message
            elif delr(positions, path.min2_positions) <= thr:
                reason = "it returns to the start"
            else:
                ids = self._saddle_atom_ids(label, neighbors_list)
                self.table.at[label, "checked"] = path
                self.table.at[label, "final_positions"] = path.min2_positions[ids]
                for other in self._around(label, kept, neighbors_list):
                    atoms = np.union1d(
                        self._region(label, neighbors_list),
                        self._region(other, neighbors_list),
                    )
                    saddle = self._saddle_on(other, atoms, live, neighbors_list)
                    if delr(path.saddle_positions[atoms], saddle) >= thr:
                        continue
                    found, passed = landing(other)
                    if found is None or not (
                        delr(path.saddle_positions, found.saddle_positions) < thr
                        and delr(path.min2_positions, found.min2_positions) < thr
                    ):
                        continue  # another hop, or a failure that says nothing
                    if not passed:  # a native row: added rows hold a checked path
                        failing.append(other)
                        continue
                    reason = "same hop as the row at " + where(other)
                    break
            if reason is not None:
                log(f"\t :=> Added copy at {where(label)} dropped: {reason}")
                leave_out(label, reason)
                dropped.append(label)
                continue
            kept.append(label)
            for other in failing:
                log(
                    f"\t :=> Placement at {where(other)} left out for this step: it "
                    f"fails its reconstruction and the added copy at {where(label)} "
                    "takes its place"
                )
                leave_out(other, "an added copy of the same hop takes its place")
                kept.remove(other)
                dropped.append(other)
                self.incomplete.add(
                    (
                        int(self.table.at[other, "atom_index"]),
                        int(self.table.at[other, "num_reference_event"]),
                    )
                )
        added_dropped = sum(label >= start for label in dropped)
        # Both stages number their rows from zero
        self.dropped = pd.concat(
            [self.dropped, self.table.loc[dropped]], ignore_index=True
        )
        self.remove(dropped)
        log(
            "\t :=> {} of {} added copies kept".format(
                len(added) - added_dropped, len(added)
            )
        )

    def _region(self, label: int, neighbors_list: NeighborsList | None) -> np.ndarray:
        """Return the atoms a row's path is given on: its neighbours and outer atoms."""
        if label not in self._regions:
            atoms = np.asarray(self._saddle_atom_ids(label, neighbors_list), dtype=int)
            outer = self.table.at[label, "outer_atoms"]
            if isinstance(outer, np.ndarray) and len(outer) > 0:
                atoms = np.union1d(atoms, outer)
            self._regions[label] = atoms
        return self._regions[label]

    def _around(
        self, label: int, kept: list[int], neighbors_list: NeighborsList | None
    ) -> list[int]:
        """Return the kept rows centred in the region of ``label``, or with it in theirs."""
        centers = self.table["atom_index"].to_numpy()
        mine = set(self._region(label, neighbors_list).tolist())
        return [
            other
            for other in kept
            if centers[other] in mine
            or centers[label] in set(self._region(other, neighbors_list).tolist())
        ]

    def _saddle_on(
        self,
        label: int,
        atoms: np.ndarray,
        live: tuple[np.ndarray, np.ndarray, bool | np.ndarray],
        neighbors_list: NeighborsList | None,
    ) -> np.ndarray:
        """Return the row's saddle on ``atoms`` as it is installed on the live minimum."""
        checked = self.table.at[label, "checked"]
        if isinstance(checked, ReconstructionOutput):
            return checked.saddle_positions[atoms]
        positions, cell, pbc = live
        saddle = positions[atoms].copy()
        at = pd.Index(self._saddle_atom_ids(label, neighbors_list)).get_indexer(atoms)
        inside = at >= 0
        stored = np.asarray(self.table.at[label, "saddle_positions"])
        saddle[inside] = stored[at[inside]]
        outer = self.table.at[label, "outer_atoms"]
        if isinstance(outer, np.ndarray) and len(outer) > 0:
            saddle[pd.Index(atoms).get_indexer(outer)] = positions[outer] + np.asarray(
                self.table.at[label, "outer_saddle_displacements"]
            )
        # as System.update_positions installs it: wrapped, negatives at 0
        saddle = wrap_positions(saddle, cell, pbc=pbc)
        saddle[saddle < 0] = 0
        return saddle

    def save(self, outfile: str = "active_table.pickle") -> None:
        """Save the reference event table to a pickle file.

        Parameters
        ----------
        outfile : str, optional
            path to the output file, by default 'active_table.pickle'.

        """
        self.table.to_pickle(outfile)
