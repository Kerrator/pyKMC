"""Close a basin by the displacement exit and export it as ``superbasin-entry/1``.

Off unless ``[BASIN] d_exit`` is set. A built state whose barrier is under
``energy_thr`` and whose triggering defect has moved at least ``d_exit`` is an
absorbing exit (reason ``displacement``) and is not expanded. The shift is the
minimum-image difference between the current and entry centroids of the
triggering component. Its membership may change. Holding one more transient state than
``max_states`` dissolves the basin. A basin that finishes with an empty
frontier at or under that ceiling is written with ``prefactor_source =
constant`` and grade ``provisional``.

The run's rates stay in ps^-1. The entry's prefactors are those rates' ``k0``
converted to s^-1 at export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pykmc import constants
from pykmc.basins.defect_volume import (
    centre_components,
    influence_zone_ids,
    union_atom_ids,
)
from pykmc.basins.chain_solver import (
    EntryError,
    Exit,
    Saddle,
    State,
    SuperbasinEntry,
    solve_chain,
)
from pykmc.utils.geometry import minimum_image

# 1 ps^-1 = 1e12 s^-1. A run prefactor of 10 ps^-1 is stored as 1e13 s^-1.
PS_PER_S = 1e12
# D6: positions inside the volume, energies. Same when strictly inside both.
POSITION_TOL_A = 0.1
ENERGY_TOL_EV = 0.001
# Two barriers that differ by more than this do not share one saddle.
CLOSE_EV = 0.001
# A stored row rate must be k0 exp(-barrier / kT) to this relative tolerance.
RATE_RTOL = 1e-5
_REASONS = ("barrier", "displacement", "unvisited_topology")


class TrackingError(ValueError):
    """The triggering defect could not be followed uniquely from entry."""


class ExportRefused(ValueError):
    """The closed basin is not written.

    The bake-off solve still advances the run. The refusal is the provisional
    answer: a broken self-link, a barrier pair that does not close, grey
    colouring, a triclinic cell, or a detection that did not fire on the
    trigger's own reverse.
    """


@dataclass(frozen=True)
class BuiltState:
    """One built state: absolute energy (eV) and, when absorbing, why."""

    energy: float
    reason: str
    displacement: tuple[float, float, float]
    cell_shift: tuple[int, int, int] = (0, 0, 0)

    @property
    def transient(self) -> bool:
        """True when the state was expanded."""
        return self.reason == ""


@dataclass(frozen=True)
class DirectedHop:
    """One connectivity row, with the reference row it came from."""

    source: int
    target: int
    barrier: float
    k_forward: float
    idx_ref: int
    idx_backward: int
    event_id: int | str
    id_final: int | str
    table_barrier: float


@dataclass(frozen=True)
class TriggerRow:
    """One reference row, enough to name the trigger's own reverse."""

    idx_ref: int
    idx_backward: int
    event_id: int | str
    id_final: int | str
    energy_barrier: float


def prefactor_per_second(k0_per_ps: float) -> float:
    """Return ``k0`` in s^-1.

    Parameters
    ----------
    k0_per_ps : float
        ``[RateConstant] k0``, ps^-1.

    Returns
    -------
    float
        The same prefactor in s^-1.

    """
    return float(k0_per_ps) * PS_PER_S


def is_orthorhombic(cell: np.ndarray) -> bool:
    """Return whether ``cell`` is orthorhombic and aligned with the axes.

    Parameters
    ----------
    cell : np.ndarray
        3x3 cell, row-wise lattice vectors.

    Returns
    -------
    bool
        True when the off-diagonal entries are negligible and the diagonal is positive.

    """
    box = np.asarray(cell, dtype=float)
    if box.shape != (3, 3):
        return False
    off = box.copy()
    np.fill_diagonal(off, 0.0)
    diagonal = np.diag(box)
    return bool(np.all(np.abs(off) <= 1e-8) and np.all(diagonal > 0.0))


def settings_refusal(
    coloring: str, cell: np.ndarray, rate_style: str, volume_on: bool
) -> str:
    """Return why this run may not close and export, or ``""``.

    Parameters
    ----------
    coloring : str
        ``[AtomicEnvironment] atom_coloring_mode``.
    cell : np.ndarray
        The entry cell.
    rate_style : str
        ``[RateConstant] style``.
    volume_on : bool
        Whether the whole-defect volume is held.

    Returns
    -------
    str
        A refusal, or ``""`` when the run may export.

    """
    if not volume_on:
        return "d_exit needs the whole-defect volume"
    if coloring != "full":
        return "grey colouring is refused"
    if rate_style != "constant":
        return "the prefactor is [RateConstant] k0, so style must be constant"
    if not is_orthorhombic(cell):
        return "a triclinic cell is refused"
    return ""


def _at_displacement_exit(length: float, d_exit: float) -> bool:
    """Include equality after roundoff in the periodic centroid subtraction."""
    return length >= d_exit or math.isclose(
        length, d_exit, rel_tol=16 * np.finfo(float).eps
    )


def branch_end(
    barrier: float, shift: np.ndarray, energy_thr: float, d_exit: float
) -> str:
    """Return how one hop ends: ``barrier``, ``displacement`` or ``transient``.

    A centroid shift whose length is at least ``d_exit`` is a displacement
    exit, including when the barrier is also at or over ``energy_thr``. A
    shift of exactly ``d_exit`` is an exit. A shorter hop is a barrier exit
    when its barrier is at or over ``energy_thr``.

    Parameters
    ----------
    barrier : float
        The hop's barrier, eV.
    shift : np.ndarray
        Centroid displacement from the entry, Angstrom, shape (3,).
    energy_thr : float
        Basin threshold, eV.
    d_exit : float
        Displacement exit distance, Angstrom.

    Returns
    -------
    str
        ``barrier``, ``displacement`` or ``transient``.

    """
    if _at_displacement_exit(
        float(np.linalg.norm(np.asarray(shift, dtype=float))), d_exit
    ):
        return "displacement"
    if float(barrier) >= float(energy_thr):
        return "barrier"
    return "transient"


def past_ceiling(n_transient: int, ceiling: int | None) -> bool:
    """Return whether ``n_transient`` states would pass the ceiling.

    Closing with exactly ``ceiling`` transient states is not past it. One more
    dissolves the basin. ``None`` is no ceiling.

    Parameters
    ----------
    n_transient : int
        Transient states if this one is kept.
    ceiling : int or None
        ``max_states``.

    Returns
    -------
    bool
        True when the basin dissolves.

    """
    if ceiling is None:
        return False
    return int(n_transient) > int(ceiling)


def defect_centroid(
    positions: np.ndarray,
    centre_ids: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
    *,
    link_radius: float | None = None,
) -> np.ndarray:
    """Return the minimum-image centroid of the defect atoms.

    With a link radius, unwrap an orthorhombic component without cutting
    through any of its links. Otherwise retain the first atom as origin.

    Parameters
    ----------
    positions : np.ndarray
        Cartesian positions, shape (N, 3).
    centre_ids : np.ndarray
        Defect atom indices.
    cell : np.ndarray
        3x3 cell.
    pbc : np.ndarray or bool
        Which vectors are periodic.
    link_radius : float or None
        Radius joining noncrystal centres into a component.

    Returns
    -------
    np.ndarray
        Centroid, shape (3,).

    """
    ids = np.asarray(centre_ids, dtype=int).reshape(-1)
    if ids.size == 0:
        raise ValueError("a state with no defect atoms has no centroid")
    points = np.asarray(positions, dtype=float)[ids]
    if link_radius is not None:
        # A wide loop can span over half the box. Wrapping to the first
        # atom can then split it when centre membership or ordering changes.
        for axis in np.flatnonzero(np.broadcast_to(pbc, (3,))):
            length = cell[axis, axis]
            values = points[:, axis] % length
            ordered = np.sort(values)
            gaps = np.diff(ordered, append=ordered[0] + length)
            cut = int(np.argmax(gaps))
            # A gap over half a period cannot be crossed by a minimum
            # image. A gap wider than a link cannot be crossed either.
            if gaps[cut] <= min(length / 2, link_radius):
                raise TrackingError(f"no safe periodic cut on axis {axis}")
            points[:, axis] = values - length * (values > ordered[cut])
        result = points.mean(axis=0)
        lengths = np.diag(cell)
        return np.where(pbc, result % lengths, result)
    delta = points - points[0]
    images, _lengths = minimum_image(delta, cell, pbc)
    return np.asarray(
        points[0] + np.asarray(images, dtype=float).mean(axis=0), dtype=float
    )


def centroid_image(
    entry: np.ndarray,
    target: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool = True,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return the minimum-image centroid shift and the orthorhombic cell shift.

    Parameters
    ----------
    entry, target : np.ndarray
        Centroids, shape (3,).
    cell : np.ndarray
        Orthorhombic 3x3 cell.
    pbc : np.ndarray or bool
        Which vectors are periodic.

    Returns
    -------
    image : np.ndarray
        Shift inside the cell, Angstrom, shape (3,).
    cell_shift : tuple of int
        Integer subtracted from target minus entry in cell units.
        The image added to the target has the opposite sign.

    """
    lengths = np.diag(np.asarray(cell, dtype=float))
    delta = np.asarray(target, dtype=float) - np.asarray(entry, dtype=float)
    shifts = np.where(pbc, np.rint(delta / lengths), 0).astype(int)
    image = delta - shifts * lengths
    return image, (int(shifts[0]), int(shifts[1]), int(shifts[2]))


def tracked_shift(
    entry: np.ndarray,
    current: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
    radius: float,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Follow the trigger (entry row zero) by a unique spatial match.

    Use the entry union radius as a conservative correspondence screen.
    Every component on both sides must have exactly one candidate. No
    nearest-neighbour tie break, atom-ID overlap requirement or reassignment
    of the trigger atom after entry.
    """
    delta = current[None, :, :] - entry[:, None, :]
    _, distances = minimum_image(delta.reshape(-1, 3), cell, pbc)
    distances = np.asarray(distances).reshape(len(entry), len(current))
    candidates = distances <= radius
    if not (np.all(candidates.sum(1) == 1) and np.all(candidates.sum(0) == 1)):
        raise TrackingError(
            f"no unique component match within {radius:g} A, "
            f"entry-to-current distances {distances.tolist()}"
        )
    target = current[np.flatnonzero(candidates[0])[0]]
    image, shift = centroid_image(entry[0], target, cell, pbc)
    if np.any(np.logical_and(pbc, np.abs(image) >= np.diag(cell) / 2)):
        raise TrackingError("the trigger has two equally near periodic images")
    # Exit.cell_shift is the lattice image *added* to the wrapped target:
    # entry + displacement = target + cell_shift @ cell.
    return image, (-shift[0], -shift[1], -shift[2])


def component_shift(
    entry: np.ndarray,
    current: np.ndarray,
    centre_ids: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
) -> np.ndarray:
    """Return the mean minimum-image displacement of `centre_ids` from `entry`.

    This diagnostic follows fixed atoms. It misses a migrating defect
    whose noncrystal membership changes.

    Parameters
    ----------
    entry, current : np.ndarray
        Positions, shape (N, 3).
    centre_ids : np.ndarray
        The triggering defect's centres.
    cell : np.ndarray
        3x3 cell.
    pbc : np.ndarray or bool
        Which vectors are periodic.

    Returns
    -------
    np.ndarray
        Mean shift, Angstrom, shape (3,).

    """
    ids = np.asarray(centre_ids, dtype=int).reshape(-1)
    if ids.size == 0:
        raise ValueError("a defect with no centres has no displacement")
    delta = np.asarray(current, dtype=float)[ids] - np.asarray(entry, dtype=float)[ids]
    images, _lengths = minimum_image(delta, cell, pbc)
    return np.asarray(images, dtype=float).mean(axis=0)


def triggering_centres(  # noqa: PLR0913 (the cell, the centres, the radii and the atom)
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
    centres: np.ndarray,
    radius: float,
    cutoff: float,
    trigger_atom: int | None,
) -> np.ndarray:
    """Return the centres of the defect that `trigger_atom` belongs to.

    One component is that component. Several components need the triggering
    atom: the component that contains it, or the one volume that contains it.
    The joint list of every defect is not returned.

    Parameters
    ----------
    positions : np.ndarray
        Cartesian positions, shape (N, 3).
    cell : np.ndarray
        3x3 cell.
    pbc : np.ndarray or bool
        Which vectors are periodic.
    centres : np.ndarray
        Noncrystal centre indices.
    radius, cutoff : float
        Union radius and zone cutoff, Angstrom.
    trigger_atom : int or None
        The atom whose event opened the basin. None is only valid for one defect.

    Returns
    -------
    np.ndarray
        Centre indices of that defect, sorted.

    """
    components = centre_components(positions, cell, pbc, centres, radius)
    if len(components) == 0:
        return np.array([], dtype=int)
    if len(components) == 1:
        return np.array(sorted(components[0]), dtype=int)
    if trigger_atom is None:
        raise TrackingError("two defects need the triggering atom")
    atom = int(trigger_atom)
    for component in components:
        if atom in component:
            return np.array(sorted(component), dtype=int)
    if cutoff < 0:
        raise ValueError(f"zone cutoff {cutoff} is negative")
    owning = []
    for component in components:
        volume = union_atom_ids(
            positions,
            cell,
            pbc,
            np.array(sorted(component), dtype=int),
            radius,
        )
        zone = influence_zone_ids(positions, cell, pbc, volume, cutoff)
        if atom in {int(i) for i in zone}:
            owning.append(component)
    if len(owning) == 1:
        return np.array(sorted(owning[0]), dtype=int)
    raise TrackingError("the triggering atom is not in one defect")


def same_volume_state(  # noqa: PLR0913 (two states, the volume and the cell)
    pos_a: np.ndarray,
    energy_a: float,
    pos_b: np.ndarray,
    energy_b: float,
    volume_ids: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
) -> bool:
    """Return whether two states are the same inside the held volume.

    Same atom indices and frame. Volume atoms must lie strictly inside 0.1 Å
    (minimum image) and the energies strictly inside 1 meV. Atoms outside the
    volume are ignored.

    Parameters
    ----------
    pos_a, pos_b : np.ndarray
        Positions, shape (N, 3).
    energy_a, energy_b : float
        Absolute energies, eV.
    volume_ids : np.ndarray
        Atom indices of the volume held at entry.
    cell : np.ndarray
        3x3 cell.
    pbc : np.ndarray or bool
        Which vectors are periodic.

    Returns
    -------
    bool
        True when both tolerances hold.

    """
    if abs(float(energy_a) - float(energy_b)) >= ENERGY_TOL_EV:
        return False
    ids = np.asarray(volume_ids, dtype=int).reshape(-1)
    if ids.size == 0:
        return True
    left = np.asarray(pos_a, dtype=float)
    right = np.asarray(pos_b, dtype=float)
    if left.shape != right.shape:
        return False
    _images, lengths = minimum_image(right[ids] - left[ids], cell, pbc)
    return bool(float(np.max(lengths)) < POSITION_TOL_A)


def keep_distinct(
    positions: list[np.ndarray],
    energies: list[float],
    volume_ids: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray | bool,
) -> list[int]:
    """Return the indices kept when a later copy inside both tolerances is dropped.

    Parameters
    ----------
    positions : list of np.ndarray
        One position array per state, in build order.
    energies : list of float
        Absolute energy of each state, eV.
    volume_ids : np.ndarray
        Atom indices of the held volume.
    cell : np.ndarray
        3x3 cell.
    pbc : np.ndarray or bool
        Which vectors are periodic.

    Returns
    -------
    list of int
        Indices of the states a build stores.

    """
    kept: list[int] = []
    for i, (pos, energy) in enumerate(zip(positions, energies, strict=True)):
        if any(
            same_volume_state(
                positions[j], energies[j], pos, energy, volume_ids, cell, pbc
            )
            for j in kept
        ):
            continue
        kept.append(i)
    return kept


def trigger_refusal(trigger_idx: int, rows: list[TriggerRow], energy_thr: float) -> str:
    """Return why the trigger does not justify storing the basin, or ``""``.

    A broken self-link (``idx_backward == idx_ref`` while ``event_id !=
    id_final``) is refused. So is a trigger whose own reverse is at or over
    the threshold: detection then fired through some other row.

    Parameters
    ----------
    trigger_idx : int
        ``idx_ref`` of the event that entered the basin.
    rows : list of TriggerRow
        The reference table.
    energy_thr : float
        Basin threshold, eV.

    Returns
    -------
    str
        A refusal, or ``""`` when the own reverse is under the threshold.

    """
    own = [row for row in rows if row.idx_ref == trigger_idx]
    if len(own) != 1:
        return "the trigger row is missing"
    trigger = own[0]
    if _broken_self_link(
        trigger.idx_ref, trigger.idx_backward, trigger.event_id, trigger.id_final
    ):
        return "the trigger row is a broken self-link"
    reverse = [row for row in rows if row.idx_ref == trigger.idx_backward]
    if len(reverse) != 1:
        return "the trigger has no own reverse"
    if float(reverse[0].energy_barrier) >= float(energy_thr):
        return "detection fired through a row that is not the trigger's own reverse"
    return ""


def exit_problems(
    states: list[BuiltState],
    hops: list[DirectedHop],
    energy_thr: float,
    d_exit: float,
) -> list[str]:
    """Return how the graph breaks the exit contract. Empty means it holds.

    An exit leaves by a barrier at or over the threshold, by a displacement of
    at least ``d_exit``, or because its topology was not visited. An internal
    edge does none of those. A state at or past ``d_exit`` is reason
    ``displacement`` even when its barrier is also at the threshold.

    Parameters
    ----------
    states : list of BuiltState
        States in index order.
    hops : list of DirectedHop
        Directed rows.
    energy_thr : float
        Basin threshold, eV.
    d_exit : float
        Displacement exit distance, Angstrom.

    Returns
    -------
    list of str
        One line per break.

    """
    problems: list[str] = []
    for i, state in enumerate(states):
        far = _at_displacement_exit(_shift_length(state), d_exit)
        if far and state.reason != "displacement":
            problems.append(
                f"state {i} is at or past d_exit but its reason is {state.reason!r}"
            )
        if state.reason == "":
            continue
        if state.reason not in _REASONS:
            problems.append(f"state {i} reason {state.reason!r} is not an exit")
        if state.reason == "displacement" and not far:
            problems.append(f"state {i} displacement exit is short of d_exit")
        if state.reason == "barrier" and not _incoming_over(hops, i, energy_thr):
            problems.append(f"state {i} barrier exit has no barrier at the threshold")
    for hop in hops:
        source, target = states[hop.source], states[hop.target]
        if (
            source.reason == ""
            and target.reason == ""
            and (
                hop.barrier >= energy_thr
                or _at_displacement_exit(_shift_length(target), d_exit)
            )
        ):
            problems.append(
                f"internal edge {hop.source}->{hop.target} leaves the basin"
            )
    return problems


def hops_from_tables(
    connectivity: pd.DataFrame, reference: pd.DataFrame
) -> list[DirectedHop]:
    """Return one hop per connectivity row, joined to its reference row.

    Parameters
    ----------
    connectivity : pd.DataFrame
        The basin table after reorder, refine and collapse.
    reference : pd.DataFrame
        The run's reference table.

    Returns
    -------
    list of DirectedHop
        Rows in table order.

    """
    by_ref = reference.set_index("idx_ref", drop=False)
    hops: list[DirectedHop] = []
    for row in connectivity.itertuples(index=False):
        ref = by_ref.loc[int(row.event_connexion)]
        if isinstance(ref, pd.DataFrame):
            ref = ref.iloc[0]
        hops.append(
            DirectedHop(
                source=int(row.state),
                target=int(row.state_connexion),
                barrier=float(row.dE_forward),
                k_forward=float(row.k_forward),
                idx_ref=int(ref.idx_ref),
                idx_backward=int(ref.idx_backward),
                event_id=ref.event_id,
                id_final=ref.id_final,
                table_barrier=float(ref.energy_barrier),
            )
        )
    return hops


def build_entry(  # noqa: PLR0913 (the graph, the run's k0 and the exit rule)
    states: list[BuiltState],
    hops: list[DirectedHop],
    *,
    temperature: float,
    k0_per_ps: float,
    energy_thr: float,
    d_exit: float,
    entry_id: str,
    ceiling: int | None,
    volume_ids: np.ndarray | None = None,
    entry_centroid: np.ndarray | None = None,
) -> SuperbasinEntry:
    """Return a checked provisional entry, or refuse it.

    Internal rows keep their table barriers. Exit rows keep the barrier in the
    table (refined at the site when refinement wrote one). One saddle is the
    source energy plus that barrier. When the forward and backward barriers do
    not close within 1 meV, or a broken self-link is in the graph, the entry
    is refused. Prefactors are ``k0`` in s^-1 on both directions.

    Parameters
    ----------
    states : list of BuiltState
        Absolute energies, entry state at index 0.
    hops : list of DirectedHop
        The connectivity the bake-off generator uses.
    temperature : float
        Run temperature, K.
    k0_per_ps : float
        ``[RateConstant] k0``, ps^-1.
    energy_thr : float
        Basin threshold, eV.
    d_exit : float
        Displacement exit distance, Angstrom.
    entry_id : str
        Stored identity of this entry.
    ceiling : int or None
        The safety ceiling, written to the provenance.
    volume_ids : np.ndarray or None
        Held volume, written to the geometry.
    entry_centroid : np.ndarray or None
        Entry centroid, written to the geometry.

    Returns
    -------
    SuperbasinEntry
        Grade ``provisional``. ``check`` has passed.

    """
    if not states or not states[0].transient:
        raise ExportRefused("the entry state is not transient")
    hops, refused_self_links = _without_broken_self_links(hops)
    # A hop back to the same state is wiped when the bake-off rebuilds its
    # diagonal, and check() refuses a saddle from a state to itself.
    hops = [hop for hop in hops if hop.source != hop.target]
    if not hops:
        raise ExportRefused("the basin has no connectivity rows")
    _refuse_rows(states, hops, k0_per_ps, temperature)
    problems = exit_problems(states, hops, energy_thr, d_exit)
    if problems:
        raise ExportRefused(problems[0])
    zero = float(states[0].energy)
    nu = prefactor_per_second(k0_per_ps)
    entry = SuperbasinEntry(
        entry_id=entry_id,
        entry_state=0,
        states=[_state_record(state, zero) for state in states],
        saddles=_saddles(states, hops, zero, nu),
        exits=[
            Exit(
                state=i,
                displacement=list(state.displacement),
                cell_shift=list(state.cell_shift),
                reason=state.reason,
            )
            for i, state in enumerate(states)
            if not state.transient
        ],
        status="provisional",
        validity={"temperature_K": float(temperature), "rate_style": "constant"},
        footprint={"n_states": len(states)},
        provenance={
            "builder": "closed-export",
            "energy_thr": float(energy_thr),
            "d_exit": float(d_exit),
            "ceiling": -1 if ceiling is None else int(ceiling),
            "prefactor_source": "constant",
            "refused_self_links": refused_self_links,
        },
        geometry=_geometry(volume_ids, entry_centroid),
    )
    try:
        entry.check()
    except EntryError as exc:
        raise ExportRefused(str(exc)) from exc
    return entry


def solve_gap(
    entry: SuperbasinEntry, hops: list[DirectedHop], temperature: float
) -> tuple[float, float]:
    """Return the entry-state gap between the chain solve and the bake-off rates.

    The chain solve is in seconds. It is compared in picoseconds to a generator
    that sums ``k_forward`` (ps^-1) over the same pairs. Exit columns follow
    the entry's absorbing order. One sampled residence time is not used.

    Parameters
    ----------
    entry : SuperbasinEntry
        A checked entry.
    hops : list of DirectedHop
        The rows the bake-off generator sums.
    temperature : float
        Temperature, K.

    Returns
    -------
    tau_gap : float
        Relative gap of the mean exit time from the entry state.
    probability_gap : float
        Largest absolute gap of the entry state's exit probabilities.

    """
    chain = entry.solve(temperature)
    transient = {state: i for i, state in enumerate(entry.transient)}
    absorbing = {state: j for j, state in enumerate(entry.absorbing)}
    rates_tt = np.zeros((len(transient), len(transient)))
    rates_ta = np.zeros((len(transient), len(absorbing)))
    for hop in hops:
        if hop.source not in transient:
            continue
        if hop.target in transient:
            rates_tt[transient[hop.source], transient[hop.target]] += hop.k_forward
        elif hop.target in absorbing:
            rates_ta[transient[hop.source], absorbing[hop.target]] += hop.k_forward
    bake = solve_chain(rates_tt, rates_ta)
    tau_gap = abs(float(chain.tau[0]) * PS_PER_S - float(bake.tau[0])) / abs(
        float(bake.tau[0])
    )
    probability_gap = float(np.max(np.abs(chain.B[0] - bake.B[0])))
    return tau_gap, probability_gap


def _broken_self_link(
    idx_ref: int, idx_backward: int, event_id: int | str, id_final: int | str
) -> bool:
    """Return whether the row points at itself but is not its own reverse."""
    return idx_backward == idx_ref and event_id != id_final


def _shift_length(state: BuiltState) -> float:
    """Return the length of the state's centroid shift, Angstrom."""
    return float(np.linalg.norm(state.displacement))


def _incoming_over(hops: list[DirectedHop], target: int, energy_thr: float) -> bool:
    """Return whether some row into ``target`` is at or over the threshold."""
    return any(hop.target == target and hop.barrier >= energy_thr for hop in hops)


def _without_broken_self_links(
    hops: list[DirectedHop],
) -> tuple[list[DirectedHop], int]:
    """Drop rows whose backward index is themselves but whose event is not.

    The row is refused, not repaired and not refined. Its forward barrier is
    not used. A row that truly returns to its own environment stays.
    """
    kept = [
        hop
        for hop in hops
        if not _broken_self_link(
            hop.idx_ref, hop.idx_backward, hop.event_id, hop.id_final
        )
    ]
    return kept, len(hops) - len(kept)


def _refuse_rows(
    states: list[BuiltState], hops: list[DirectedHop], k0: float, temperature: float
) -> None:
    """Refuse a non-table internal barrier or a rate that is not k0 exp(-barrier/kT)."""
    kt = constants.KB * float(temperature)
    for hop in hops:
        internal = states[hop.source].transient and states[hop.target].transient
        if internal and abs(hop.barrier - hop.table_barrier) > 1e-6:
            raise ExportRefused("an internal row does not carry its table barrier")
        expected = k0 * math.exp(-hop.barrier / kt)
        if abs(hop.k_forward - expected) > RATE_RTOL * max(abs(expected), 1e-30):
            raise ExportRefused("a row rate is not k0 exp(-barrier/kT)")


def _state_record(state: BuiltState, zero: float) -> State:
    """Return the entry state, energy relative to the entry."""
    return State(
        energy=float(state.energy) - zero,
        transient=state.transient,
        copies=1,
        expanded=state.transient,
        label=state.reason,
    )


def _geometry(
    volume_ids: np.ndarray | None, entry_centroid: np.ndarray | None
) -> dict[str, np.ndarray]:
    """Return the geometry arrays the entry keeps beside the graph."""
    geometry: dict[str, np.ndarray] = {}
    if volume_ids is not None:
        geometry["volume_ids"] = np.asarray(volume_ids, dtype=int)
    if entry_centroid is not None:
        geometry["entry_centroid"] = np.asarray(entry_centroid, dtype=float)
    return geometry


def _direction(hops: list[DirectedHop]) -> tuple[float, int]:
    """Return the shared barrier and the copy count of one direction."""
    barriers = [hop.barrier for hop in hops]
    if max(barriers) - min(barriers) > CLOSE_EV:
        raise ExportRefused("rows of one direction differ by more than 1 meV")
    return hops[0].barrier, len(hops)


def _saddles(
    states: list[BuiltState], hops: list[DirectedHop], zero: float, nu: float
) -> list[Saddle]:
    """Return one saddle per pair. Refuse a pair that does not close."""
    grouped: dict[tuple[int, int], list[DirectedHop]] = {}
    for hop in hops:
        grouped.setdefault((hop.source, hop.target), []).append(hop)
    seen: set[tuple[int, int]] = set()
    saddles: list[Saddle] = []
    for src, dst in grouped:
        pair = (min(src, dst), max(src, dst))
        if pair in seen:
            continue
        seen.add(pair)
        saddles.append(_one_saddle(states, grouped, pair, zero, nu))
    return saddles


def _one_saddle(
    states: list[BuiltState],
    grouped: dict[tuple[int, int], list[DirectedHop]],
    pair: tuple[int, int],
    zero: float,
    nu: float,
) -> Saddle:
    """Return the saddle of one unordered pair."""
    i, j = pair
    forward = grouped.get((i, j), [])
    backward = grouped.get((j, i), [])
    left, right = states[i], states[j]
    if not left.transient and not right.transient:
        raise ExportRefused("a saddle joins two absorbing states")
    if left.transient and right.transient:
        return _internal_saddle(left, right, forward, backward, i, j, zero, nu)
    return _exit_saddle(states, forward, backward, i, j, zero, nu)


def _internal_saddle(  # noqa: PLR0913 (the pair, its hops and the energy zero)
    left: BuiltState,
    right: BuiltState,
    forward: list[DirectedHop],
    backward: list[DirectedHop],
    i: int,
    j: int,
    zero: float,
    nu: float,
) -> Saddle:
    """Return the saddle of two transient states, or refuse it."""
    if not forward or not backward:
        raise ExportRefused("an internal pair has only one direction")
    barrier_ij, copies_ij = _direction(forward)
    barrier_ji, copies_ji = _direction(backward)
    if abs((left.energy + barrier_ij) - (right.energy + barrier_ji)) > CLOSE_EV:
        raise ExportRefused("forward and backward barriers do not close within 1 meV")
    if copies_ij != copies_ji:
        raise ExportRefused("forward and backward copy counts differ")
    return Saddle(
        a=i,
        b=j,
        energy=left.energy + barrier_ij - zero,
        prefactor_ab=nu,
        prefactor_ba=nu,
        copies_ab=copies_ij,
        copies_ba=copies_ji,
        prefactor_source="constant",
        reference_row=forward[0].idx_ref,
        refined=False,
    )


def _exit_saddle(  # noqa: PLR0913 (the pair, its hops and the energy zero)
    states: list[BuiltState],
    forward: list[DirectedHop],
    backward: list[DirectedHop],
    i: int,
    j: int,
    zero: float,
    nu: float,
) -> Saddle:
    """Return the saddle into an absorbing state.

    ``copies`` of the unexplored reverse equal the leaving copy count, so
    ``check`` holds. The solved generator has no rate out of the exit.
    """
    leaving_from_i = states[i].transient
    leaving = forward if leaving_from_i else backward
    reverse = backward if leaving_from_i else forward
    if not leaving:
        raise ExportRefused("an exit has no edge from a transient state")
    barrier, copies = _direction(leaving)
    source = states[i if leaving_from_i else j]
    saddle = source.energy + barrier
    if reverse:
        back_barrier, back_copies = _direction(reverse)
        target = states[j if leaving_from_i else i]
        if abs((target.energy + back_barrier) - saddle) > CLOSE_EV:
            raise ExportRefused(
                "forward and backward barriers do not close within 1 meV"
            )
        if back_copies != copies:
            raise ExportRefused("forward and backward copy counts differ")
    return Saddle(
        a=i,
        b=j,
        energy=saddle - zero,
        prefactor_ab=nu,
        prefactor_ba=nu,
        copies_ab=copies,
        copies_ba=copies,
        prefactor_source="constant",
        reference_row=leaving[0].idx_ref,
        refined=abs(barrier - leaving[0].table_barrier) > 1e-6,
    )
