"""Apply backend-independent rules to saddle searches.

These rules need neither LAMMPS nor pARTn.
"""

from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from .dimer import _minimum_image
from .result import EventSearchOutput, Err, ErrorInfo, ErrorType, Ok, Result

__all__ = [
    "SearchEndpoints",
    "search_result",
    "move_atom",
    "orient_mode",
    "map_to_full_system",
    "lammps_box",
    "add_search_details",
    "partn_search_details",
]

# Failure reason of a search whose minima are both away from the start; the
# info file's count of these searches has the same name.
MINIMA_NOT_AT_START = "minima_not_matching_positions"


class SearchEndpoints(NamedTuple):
    """Total energies and positions of two minima and their saddle.

    Minima are in backend order before orientation. Positions are full-system
    (N, 3) arrays in pyKMC atom order.
    """

    e_min1: float
    e_saddle: float
    e_min2: float
    min1_positions: np.ndarray
    saddle_positions: np.ndarray
    min2_positions: np.ndarray
    move1_atom_index: int
    move2_atom_index: int


def search_result(
    central_atom_index: int,
    error: tuple[int, str],
    read_distances: Callable[[], tuple[float, float]],
    read_endpoints: Callable[[], SearchEndpoints],
    delr_threshold: float,
    types: Optional[list] = None,
) -> Result[EventSearchOutput, ErrorInfo]:
    """Build an event search result from a backend's output.

    The closer minimum is initial (minimum 2 on a tie). Each barrier is the
    saddle energy minus the corresponding minimum energy. Each key stays
    with its minimum when the event is reversed.

    Backend ``error`` is a status code and message. On code 0, ``read_distances``
    gives the distances from the start to minima 1 and 2. ``read_endpoints``
    runs only if at least one distance is strictly below ``delr_threshold``
    (``eventsearch.delr_thr``). Both callbacks use backend order.

    Returns
    -------
    Result[EventSearchOutput, ErrorInfo]
        The oriented event with all three energies and atom ``types`` as supplied.
        ``EVENT_NOT_FOUND`` carries the error tuple.
        ``EVENT_MINIMA_NOT_MATCH_POSITIONS`` carries both distances.

    """
    if error[0] != 0:
        return Err(
            ErrorInfo(
                type=ErrorType.EVENT_NOT_FOUND,
                message="No event found",
                # ErrorInfo.details is typed str but carries the error tuple.
                details=error,  # type: ignore[arg-type]
            )
        )

    delr1, delr2 = read_distances()
    if not (delr1 < delr_threshold or delr2 < delr_threshold):
        return Err(
            ErrorInfo(
                type=ErrorType.EVENT_MINIMA_NOT_MATCH_POSITIONS,
                message="delr1 and delr2 > at {}".format(delr_threshold),
                variables={"delr1": delr1, "delr2": delr2},
            )
        )

    ends = read_endpoints()
    dE_forward = ends.e_saddle - ends.e_min1
    dE_backward = ends.e_saddle - ends.e_min2
    e_initial, e_final = ends.e_min1, ends.e_min2
    initial, final = ends.min1_positions, ends.min2_positions
    key1, key2 = ends.move1_atom_index, ends.move2_atom_index
    if not delr1 < delr2:  # minimum 2 is the closer one, or ties
        key1, key2 = key2, key1
        dE_forward, dE_backward = dE_backward, dE_forward
        e_initial, e_final, initial, final = e_final, e_initial, final, initial
    return Ok(
        EventSearchOutput(
            central_atom_index=central_atom_index,
            dE_forward=dE_forward,
            dE_backward=dE_backward,
            min1_positions=initial,
            saddle_positions=ends.saddle_positions,
            min2_positions=final,
            move1_atom_index=key1,
            move2_atom_index=key2,
            types=types,
            e_initial=e_initial,
            e_saddle=ends.e_saddle,
            e_final=e_final,
        )
    )


def move_atom(
    initial_positions: np.ndarray,
    saddle_positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> int:
    """Return the index of the atom that moves most to the saddle.

    Use either minimum and saddle as (N, 3) arrays in matching
    atom order, (3, 3) cell rows in the same frame, and (3,) periodicity booleans.
    Compare minimum-image displacements. Ties go to the lowest index.
    """
    displacements = _minimum_image(
        np.asarray(saddle_positions, dtype=float)
        - np.asarray(initial_positions, dtype=float),
        cell,
        pbc,
    )
    return int(np.argmax(np.linalg.norm(displacements, axis=1)))


def orient_mode(
    mode: np.ndarray,
    initial_positions: np.ndarray,
    saddle_positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> np.ndarray:
    """Orient and normalize the unstable mode at the saddle.

    Parameters
    ----------
    mode : np.ndarray
        Saddle mode (N, 3), with any sign and norm.
    initial_positions, saddle_positions : np.ndarray
        Oriented initial minimum and saddle (N, 3), in the mode's frame and order.
    cell : np.ndarray
        Cell vectors as rows (3, 3) in the same frame.
    pbc : np.ndarray
        Periodicity of each cell axis, (3,) booleans.

    Returns
    -------
    np.ndarray
        Unit mode, flipped only for a negative dot product with the minimum-image
        displacement from the initial minimum to the saddle. A zero mode stays zero.

    """
    mode = np.array(mode, dtype=float)
    norm = float(np.linalg.norm(mode))
    if norm == 0.0:
        return mode
    displacements = _minimum_image(
        np.asarray(saddle_positions, dtype=float)
        - np.asarray(initial_positions, dtype=float),
        cell,
        pbc,
    )
    sign = -1.0 if np.vdot(mode, displacements) < 0 else 1.0
    return sign * mode / norm


def map_to_full_system(
    local_positions: np.ndarray, atom_map: np.ndarray, positions: np.ndarray
) -> np.ndarray:
    """Copy full-system ``positions`` and replace the active-volume rows.

    Each ``atom_map`` entry is the full-system index for the corresponding row of
    ``local_positions`` in active-volume order.
    """
    mapped = positions.copy()
    mapped[atom_map] = local_positions
    return mapped


def lammps_box(
    boxlo: np.ndarray, boxhi: np.ndarray, xy: float, yz: float, xz: float
) -> np.ndarray:
    """Return the cell as (3, 3) row vectors in the LAMMPS frame.

    Pass bounds and tilts in ``extract_box`` order. With lengths ``boxhi - boxlo``,
    the rows are ``(lx, 0, 0)``, ``(xy, ly, 0)``, and ``(xz, yz, lz)``.
    """
    lx, ly, lz = np.subtract(boxhi, boxlo)
    return np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]], dtype=float)


def add_search_details(
    result: Result[EventSearchOutput, ErrorInfo], **details: Any
) -> Result[EventSearchOutput, ErrorInfo]:
    """Attach optional details in place and return the ``search_result`` result.

    Pass optional ``EventSearchOutput`` fields from ``backend`` on by name.
    Values of ``None`` are skipped. On errors, omit ``mode`` and store details
    in ``ErrorInfo.variables``. Set ``failure_reason`` to the backend message
    for ``EVENT_NOT_FOUND`` (``no_event_found`` if empty), or
    ``minima_not_matching_positions`` for mismatched minima.
    """
    details = {name: value for name, value in details.items() if value is not None}
    if isinstance(result, Ok):
        output = result.ok_value()
        for name, value in details.items():
            if not hasattr(output, name):
                raise AttributeError(f"EventSearchOutput has no field {name!r}")
            setattr(output, name, value)
        return result
    info = result.err_value()
    details.pop("mode", None)
    if info.type == ErrorType.EVENT_NOT_FOUND:
        # The info file drops empty strings, so a failure never gets one.
        reason = str(info.details[1]) or "no_event_found"  # type: ignore[index]
    else:
        reason = MINIMA_NOT_AT_START
    info.variables = {**(info.variables or {}), "failure_reason": reason, **details}
    return result


def partn_search_details(
    artn: Any,
    accepted: bool,
    zseed: int,
    cell: np.ndarray,
    pbc: np.ndarray,
    to_full_system: Callable[[np.ndarray], np.ndarray],
) -> dict[str, Any]:
    """Read pARTn details after the search for ``add_search_details``.

    pARTn numbers steps from zero, one per force call. Curvature and mode use
    the Lanczos eigenpair saved at the saddle step, without recomputing it at
    the converged saddle. Set ``accepted`` for a successful ``search_result`` to get
    the mode pointing from the initial minimum to the saddle.

    Set the ``pypARTn.artn`` handle's retained ``nevalf`` to -1 before the search.
    If it stays -1, the details omit the force-call count. Pass the search's
    task seed (``zseed``) because pARTn resets it after the search. Input 0 is a
    clock seed and is reported as unset.

    Pass row cell vectors (3, 3) in pARTn's frame and ``pbc`` as a (3,) boolean
    mask of periodic axes. ``to_full_system`` maps (n, 3) in pARTn order and
    frame to (N, 3) in pyKMC order and frame, zero outside the active volume.
    """
    details: dict[str, Any] = {
        "backend": "partn",
        "seed": int(zseed) if zseed else None,
    }
    calls_last = int(artn.extract("nevalf"))
    if calls_last < 0:  # still the -1 set before the search: no step taken
        return details
    if not bool(artn.extract("has_sad")):
        details["force_calls"] = calls_last + 1
        details["force_calls_endpoints"] = 0
        return details
    calls_saddle = int(artn.extract("nevalf_sad"))
    details["e_saddle"] = float(artn.extract("etot_sad"))
    details["curvature"] = float(artn.extract("eigval_sad"))
    details["force_calls"] = calls_saddle + 1
    details["force_calls_endpoints"] = calls_last - calls_saddle
    if accepted:
        if artn.extract("delr_min1") < artn.extract("delr_min2"):
            initial = artn.extract("tau_min1")
        else:
            initial = artn.extract("tau_min2")
        mode = orient_mode(
            artn.extract("eigen_sad"), initial, artn.extract("tau_sad"), cell, pbc
        )
        details["mode"] = to_full_system(mode)
    return details
