"""Module with functions to construct information dataclass for the output's files."""

from .result import (
    SEARCH_DETAIL_FIELDS,
    AtomicEnvironmentInfo,
    EventSearchOutput,
    ErrorInfo,
    Result,
    ReferenceEventSearchInfo,
    ErrorType,
    ReferenceValidEventsInfo,
    RefinementsInfo,
    EventRefinementOutput,
    EventsInfo,
)
from .psr import PSRError
from .event_table import stored_reverse_ids
from typing import TYPE_CHECKING, Any
import math
import numpy as np

if TYPE_CHECKING:
    from .basins import StatesConnectivity
    from .event_table import ActiveEventTable, ReferenceEventTable
    from .kmc import KMC
import pandas as pd

# A search record keeps the atoms whose mode vector is at least this fraction of
# the longest one, without the numerical noise a full-cell search leaves on every
# atom. In 6,295 records of saved runs the rows held at least 98.6 % of the
# squared mode, but the rule sets no such limit.
MODE_ROW_FRACTION = 0.01


def info_atomic_environments(
    kmc: "KMC",
    new_environments: list[str],
) -> AtomicEnvironmentInfo:
    """Construct the dataclass containing information of the atomic environments.

    Parameters
    ----------
    kmc : KMC
        the kmc object.
    new_environments : list[str]
        list of new atomic environments at the current step.

    Returns
    -------
    AtomicEnvironmentInfo
        the dataclass containing information of the atomic environments.

    """
    atomic_environments_info = AtomicEnvironmentInfo(
        total_atomic_environments_encounter=len(kmc.visited_environments),
        n_current_atomic_environments=len(
            set(kmc.atomic_environment.atomic_environment_list)
        ),
        n_new_atomic_environments=len(new_environments),
    )
    if kmc.config.control.verbosity == 2:
        atom_group = {}
        for index, item in enumerate(kmc.atomic_environment.atomic_environment_list):
            if item != "crystal":
                if item not in atom_group:
                    atom_group[item] = []
                atom_group[item].append(index)
        atomic_environments_info.atoms_grouped_by_environment = list(
            atom_group.values()
        )
    return atomic_environments_info


def info_reference_event_searches(
    results_reference_event_searches: list[Result[EventSearchOutput, ErrorInfo]],
) -> ReferenceEventSearchInfo:
    """Construct the dataclass containing informations on the reference event searches.

    Parameters
    ----------
    results_reference_event_searches : list[Result[EventSearchOutput, ErrorInfo]]
        list of results of the reference event searches procedure.

    Returns
    -------
    ReferenceEventSearchInfo
        the dataclass containing information on the reference event searches.

    """
    total_event_searches = len(results_reference_event_searches)
    n_success = 0
    n_fails = {"no_event_found": 0, "minima_not_matching_positions": 0}
    for res in results_reference_event_searches:
        if res.is_ok():
            n_success += 1
        else:
            # n_fails += 1
            if res.err_value().type == ErrorType.EVENT_NOT_FOUND:
                n_fails["no_event_found"] += 1
            else:
                n_fails["minima_not_matching_positions"] += 1
    return ReferenceEventSearchInfo(total_event_searches, n_success, n_fails)


def info_event_search_records(
    central_atoms: list[int],
    results: list[Result[EventSearchOutput, ErrorInfo]],
) -> list[dict[str, Any]]:
    """Convert search results to plain Python values in request order.

    Pair each central atom with one result. Omit unset fields, including
    ``failure_reason`` on success. The info file needs no NumPy YAML tags.
    For the unstable mode, store one ``[atom, x, y, z]`` row per atom whose vector
    is at least ``MODE_ROW_FRACTION`` of the longest one, in atom order, with
    components rounded to six significant digits. Drop zero rows; keep NaN rows.
    """
    records = []
    for central_atom, result in zip(central_atoms, results, strict=True):
        if result.is_ok():
            output = result.ok_value()
            details = {name: getattr(output, name) for name in SEARCH_DETAIL_FIELDS}
        else:
            variables = result.err_value().variables or {}
            details = {name: variables.get(name) for name in SEARCH_DETAIL_FIELDS}
        record: dict[str, Any] = {"central_atom": int(central_atom)}
        for name, value in details.items():
            if value is None:
                continue
            if name == "mode":
                mode = np.asarray(value, dtype=float)
                norms = np.linalg.norm(mode, axis=1)
                # Written so that a NaN row is kept and a broken search stays visible.
                longest = np.fmax.reduce(norms, initial=0.0)
                kept = (norms != 0.0) & ~(norms < MODE_ROW_FRACTION * longest)
                record[name] = [
                    [int(atom)] + [float(f"{v:.6g}") for v in mode[atom]]
                    for atom in np.flatnonzero(kept)
                ]
            elif name in ("backend", "failure_reason"):
                record[name] = str(value)
            elif name in (
                "seed",
                "force_calls",
                "force_calls_endpoints",
                "force_calls_predicted",
            ):
                record[name] = int(value)
            else:
                record[name] = float(value)
        records.append(record)
    return records


def event_search_log_line(record: dict[str, Any]) -> str:
    """Format one record from :func:`info_event_search_records` for the log.

    Show up to three mode rows by decreasing norm, keeping input order on
    ties. The order holds for a finite mode; a NaN row can disturb it. The
    info file holds every row of the record.
    """
    label = [record["backend"]] if "backend" in record else []
    if "seed" in record:
        label.append(f"seed {record['seed']}")
    line = f"\t :=> Search atom {record['central_atom']}"
    if label:
        line += " ({})".format(", ".join(label))
    parts = []
    for key, template in (
        ("failure_reason", "failed: {}"),
        ("e_saddle", "saddle {:.6f} eV"),
        ("e_initial", "initial {:.6f} eV"),
        ("e_final", "final {:.6f} eV"),
        ("curvature", "curvature {:.4f} eV/A^2"),
    ):
        if key in record:
            parts.append(template.format(record[key]))
    if "force_calls" in record:
        calls = f"force calls {record['force_calls']}"
        if "force_calls_endpoints" in record:
            calls += f" + {record['force_calls_endpoints']}"
        if "force_calls_predicted" in record:
            calls += f" ({record['force_calls_predicted']} predicted)"
        parts.append(calls)
    if "mode" in record:
        norms = [(math.hypot(*row[1:]), row[0]) for row in record["mode"]]
        largest = sorted(norms, key=lambda pair: -pair[0])[:3]
        parts.append(
            "mode " + ", ".join(f"{atom} {norm:.3f}" for norm, atom in largest)
        )
    if parts:
        line += ": " + ", ".join(parts)
    return line


def info_is_valid_reference_events(
    results_is_valid_events: list[Result[pd.DataFrame, ErrorInfo]],
) -> ReferenceValidEventsInfo:
    """Construct the dataclass containing informations on whether or not an event has been added to the reference table.

    Parameters
    ----------
    results_is_valid_events : list[Result[pd.DataFrame, ErrorInfo]]
        list of results of the add event procedure.

    Returns
    -------
    ReferenceValidEventsInfo
        the dataclass containing informations on whether or not an event has been added to the reference table.

    """
    n_valid_events = 0
    invalid_events = {
        "dE > emax_event": 0,
        "dE < emin_event": 0,
        "dE inverse < emin_event": 0,
        "Event asymmetric": 0,
        "Event already in reference table": 0,
    }
    for res in results_is_valid_events:
        if res.is_ok():
            n_valid_events += 1
        else:
            match res.err_value().type:
                case ErrorType.EVENT_ENERGY_HIGHER_THAN_THRESHOLD:
                    invalid_events["dE > emax_event"] += 1
                case ErrorType.EVENT_ENERGY_LOWER_THAN_THRESHOLD:
                    invalid_events["dE < emin_event"] += 1
                case ErrorType.EVENT_BACKWARD_ENERGY_LOWER_THAN_THRESHOLD:
                    invalid_events["dE inverse < emin_event"] += 1
                case ErrorType.EVENT_ASYMMETRIC:
                    invalid_events["Event asymmetric"] += 1
                case ErrorType.EVENT_NOT_NEW:
                    invalid_events["Event already in reference table"] += 1
    return ReferenceValidEventsInfo(n_valid_events, invalid_events)


def info_refinements(
    results_refinements: list[Result[EventRefinementOutput, ErrorType]],
) -> RefinementsInfo:
    """Construct the dataclass containing information on the refinements procedure.

    Parameters
    ----------
    results_refinements : list[Result[EventRefinementOutput, ErrorType]]
        list of results from the refinement procedure.

    Returns
    -------
    RefinementsInfo
        the dataclass containing information on the refinements procedure.

    """
    n_attempts = len(results_refinements)
    n_successes = 0
    n_fails = {
        "no_match_found": {"n": 0, "ref_event": []},
        "matching_score_>_matching_threshold": {
            "n": 0,
            "ref_event": [],
            "matching_score": [],
        },
        "invalid_dE": {"n": 0, "ref_event": []},
        "invalid_minima": {"n": 0, "ref_event": []},
        "event_not_found": {"n": 0, "ref_event": []},
    }
    for res in results_refinements:
        if res.is_ok():
            n_successes += 1
        else:
            match res.err_value().type:
                case PSRError.NO_MATCH_FOUND:
                    n_fails["no_match_found"]["n"] += 1
                    n_fails["no_match_found"]["ref_event"].append(
                        res.err_value().variables["n_ref_event"]
                    )
                case PSRError.MATCHING_SCORE_ABOVE_ACCEPTANCE_THRESHOLD:
                    n_fails["matching_score_>_matching_threshold"]["n"] += 1
                    n_fails["matching_score_>_matching_threshold"]["ref_event"].append(
                        res.err_value().variables["n_ref_event"]
                    )
                    n_fails["matching_score_>_matching_threshold"][
                        "matching_score"
                    ].append(res.err_value().variables["matching_score"])
                case ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER:
                    n_fails["invalid_dE"]["n"] += 1
                case ErrorType.REFINEMENT_INVALID_MINIMA:
                    n_fails["invalid_minima"]["n"] += 1
                case ErrorType.REFINEMENT_INVALID_SADDLE:
                    # Reported only when it occurs, so the default report keeps
                    # its fields.
                    invalid = n_fails.setdefault(
                        "invalid_saddle", {"n": 0, "ref_event": []}
                    )
                    invalid["n"] += 1
                    invalid["ref_event"].append(
                        res.err_value().variables["n_ref_event"]
                    )
                case ErrorType.EVENT_NOT_FOUND:
                    n_fails["event_not_found"]["n"] += 1

    return RefinementsInfo(n_attempts, n_successes, n_fails)


def info_active_events(
    system_types: np.ndarray,
    reference_table: "ReferenceEventTable",
    active_table: "ActiveEventTable",
) -> EventsInfo:
    """Collect the active events information."""
    # active table data
    central_atom = active_table.table["atom_index"].to_numpy(dtype=int, copy=True)
    types = np.array(system_types)[central_atom]
    reference_events = active_table.table["num_reference_event"].to_numpy(copy=True)
    dE_forward = active_table.table["energy_barrier"].to_numpy(copy=True)
    k = active_table.table["k"].to_numpy(copy=True)
    refined = active_table.table["refined"].to_numpy(copy=True)

    # Needed mapping to access reference table info
    idx_ref = reference_table.table["idx_ref"].values
    mapping_event_id = dict(
        zip(idx_ref, reference_table.table["event_id"].values, strict=True)
    )
    mapping_dra = dict(zip(idx_ref, reference_table.table["dra"].values, strict=True))
    # Only a stored reverse whose end labels swap counts; any other gives NaN.
    mapping_backward = stored_reverse_ids(reference_table.table, reference_events)

    # get info applying mapping
    # Defensive: KMC.run evicts active rows whose reference event was purged, so
    # every key should be present. A missing one only blanks its own log line.
    initial_topologies = np.array(
        [mapping_event_id.get(ref) for ref in reference_events]
    )
    dra_i = np.array([mapping_dra.get(ref, np.nan) for ref in reference_events])
    backward_events = np.array(
        [mapping_backward.get(ref, -1) for ref in reference_events]
    )
    if "measured_backward_barrier" in active_table.table:
        dE_backward = np.array(active_table.table["measured_backward_barrier"])
    else:
        # Ordinary selection without preselection only reconstructs the draw.
        mapping_energy = dict(
            zip(idx_ref, reference_table.table["energy_barrier"].values, strict=True)
        )
        dE_backward = np.array(
            [mapping_energy.get(ref, np.nan) for ref in backward_events]
        )
    dra_f = np.array([mapping_dra.get(ref, np.nan) for ref in backward_events])

    dE_asym = np.abs(dE_forward - dE_backward)

    return EventsInfo(
        types=types,
        central_atom=central_atom,
        initial_topologies=initial_topologies,
        reference_events=reference_events,
        dE_forward=dE_forward,
        dE_backward=dE_backward,
        dE_asym=dE_asym,
        k=k,
        dra_i=dra_i,
        dra_f=dra_f,
        refined=refined,
    )


def info_basin_events(
    system_types: np.ndarray,
    reference_table: "ReferenceEventTable",
    connectivity_table: "StatesConnectivity",
    exit_state: int,
) -> EventsInfo:
    """Collect the basin exit events information."""
    # Only exit state
    data = connectivity_table.df[
        connectivity_table.df["transient"].eq(False)
    ].reset_index(drop=True)
    idx_selected_event = data.index[data["state_connexion"] == exit_state][0]

    # Connectivity table data
    central_atom = data["central_atom"].to_numpy(dtype=int, copy=True)
    types = np.array(system_types)[central_atom]
    reference_events = data["event_connexion"].to_numpy(copy=True)
    dE_forward = data["dE_forward"].to_numpy(copy=True)
    k = data["k_forward"].to_numpy(copy=True)
    refined = len(central_atom) * ["T"]

    # Needed mapping to extract reference table info
    idx_ref = reference_table.table["idx_ref"].values
    mapping_dra = dict(zip(idx_ref, reference_table.table["dra"].values, strict=True))
    # Only a stored reverse whose end labels swap counts; any other gives NaN.
    mapping_backward = stored_reverse_ids(reference_table.table, reference_events)
    mapping_energy = dict(
        zip(idx_ref, reference_table.table["energy_barrier"].values, strict=True)
    )

    # Apply mapping
    dra_i = np.array([mapping_dra[ref] for ref in reference_events])
    backward_events = np.array(
        [mapping_backward.get(ref, -1) for ref in reference_events]
    )
    dE_backward = np.array([mapping_energy.get(ref, np.nan) for ref in backward_events])
    dra_f = np.array([mapping_dra.get(ref, np.nan) for ref in backward_events])

    dE_asym = np.abs(dE_forward - dE_backward)

    return idx_selected_event, EventsInfo(
        types=types,
        central_atom=central_atom,
        initial_topologies=None,
        reference_events=reference_events,
        dE_forward=dE_forward,
        dE_backward=dE_backward,
        dE_asym=dE_asym,
        k=k,
        dra_i=dra_i,
        dra_f=dra_f,
        refined=refined,
    )
