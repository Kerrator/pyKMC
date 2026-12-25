"""Unit tests for full-colour typing in the reference event table."""

import concurrent.futures
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from pykmc import Config, NeighborsList, System, constants
from pykmc.config import BasinConfig
from pykmc.dimer import _minimum_image
from pykmc.environments.graph_nauty import graph
from pykmc.event_table import ActiveEventTable, ReferenceEventTable
from pykmc.eventsearch import EventSearch
from pykmc.kmc import KMC
from pykmc.psr import PointSetRegistration
from pykmc.rate_constant import RateConstantError, RateConstantOutput, RateRequest
from pykmc.reconstruction import Reconstruction
from pykmc.refinement import Refinement
from pykmc.result import (
    Err,
    ErrorInfo,
    ErrorType,
    EventRefinementOutput,
    EventSearchOutput,
    Ok,
    ReconstructionOutput,
)
from pykmc.search_rules import move_atom

from .conftest import make_rate_constant


def _build_trivial_series(
    config: Config, system: System
) -> tuple[pd.Series, pd.Series]:
    """Run ``_build_event_series`` for a trivial (min1==saddle==min2) event.

    This exercises the graph/symmetry/type-storage path without going through
    barrier validation, which is unrelated to colouring.
    """
    table = ReferenceEventTable(config, make_rate_constant(config))
    pos = system.positions
    return table._build_event_series(
        min1_positions=pos,
        saddle_positions=pos,
        min2_positions=pos,
        index_move=0,
        index_move_backward=0,
        dE_forward=0.5,
        dE_backward=0.5,
        cell=system.cell,
        types=list(system.types),
    )


class TestReferenceTableTypes:
    """The ``types`` column is always populated, so the schema is mode-independent."""

    def test_types_stored_in_both_modes(
        self, system_binary_fcc: System, config_system_single_type: Config
    ) -> None:
        """Both grey and full store the real forward/backward neighbour element types."""
        config = config_system_single_type

        # Expected forward types = element of each atom in atom 0's rcut shell.
        nl = NeighborsList(
            system_binary_fcc,
            config.atomicenvironment.rnei,
            config.atomicenvironment.rcut,
        )
        forward_neighbors = nl.neighbors_list["rcut"][0]
        expected = list(np.array(system_binary_fcc.types)[forward_neighbors])

        for mode in ("grey", "full"):
            config.atomicenvironment.atom_coloring_mode = mode
            fwd, bwd = _build_trivial_series(config, system_binary_fcc)

            assert fwd["types"] is not None, mode
            assert list(fwd["types"]) == expected, mode
            # A genuine multi-element environment carries both species.
            assert set(fwd["types"]) == {"Ni", "Fe"}, mode
            assert bwd["types"] is not None, mode

    def test_event_id_differs_by_mode_same_types(
        self, system_binary_fcc: System, config_system_single_type: Config
    ) -> None:
        """Full colouring changes the reference hash (event_id), but not the stored types."""
        config = config_system_single_type

        config.atomicenvironment.atom_coloring_mode = "grey"
        grey_fwd, _ = _build_trivial_series(config, system_binary_fcc)

        config.atomicenvironment.atom_coloring_mode = "full"
        full_fwd, _ = _build_trivial_series(config, system_binary_fcc)

        # Colouring changes the hash...
        assert grey_fwd["event_id"] != full_fwd["event_id"]
        # ...but the stored types are identical (storage is mode-independent).
        assert list(grey_fwd["types"]) == list(full_fwd["types"])

    def test_types_aligned_with_positions(
        self, system_binary_fcc: System, config_system_single_type: Config
    ) -> None:
        """``types`` is element-wise aligned with the position slices (the ordering invariant).

        Equal length alone is tautological (everything is sliced by the same index
        array), so we tie both the type label *and* the position row of each entry
        back to the same global atom index. For this trivial event
        (min1==saddle==min2==system.positions) every position slice reduces to
        ``system.positions[neighbour_list]``.
        """
        config = config_system_single_type
        config.atomicenvironment.atom_coloring_mode = "full"

        nl = NeighborsList(
            system_binary_fcc,
            config.atomicenvironment.rnei,
            config.atomicenvironment.rcut,
        )
        forward_neighbors = nl.neighbors_list["rcut"][0]

        fwd, _ = _build_trivial_series(config, system_binary_fcc)

        n = len(forward_neighbors)
        assert len(fwd["types"]) == n
        # Each entry's type and its three position rows all map to the same atom.
        for k, atom in enumerate(forward_neighbors):
            assert fwd["types"][k] == system_binary_fcc.types[atom]
            for key in ("initial_positions", "saddle_positions", "final_positions"):
                assert np.array_equal(fwd[key][k], system_binary_fcc.positions[atom]), (
                    key,
                    k,
                )


class TestGreyDedupSpeciesGating:
    """Specify the coloring-mode gating of de-dup in ``is_new_event``.

    ``is_new_event`` mirrors the PSR / classification paths: in "full" mode it
    feeds the REAL element types to IRA, so geometrically-identical but
    species-swapped saddles stay DISTINCT; in "grey" mode every atom is greyed to a
    single dummy label (``'X'``), so the same swapped saddles de-duplicate as one
    event (grey-alloy approximation). These tests pin both sides of that gate.
    """

    def _insert_forward_row(self, table: ReferenceEventTable, fwd: pd.Series) -> None:
        """Append a single forward event ``Series`` as a row of ``table.table``.

        Parameters
        ----------
        table : ReferenceEventTable
            The reference table whose ``table`` DataFrame is appended to.
        fwd : pd.Series
            The forward event series to insert as a single row.

        """
        fwd = fwd.copy()
        fwd["idx_ref"] = 0
        fwd["idx_backward"] = 0
        table.table = pd.concat([table.table, fwd.to_frame().T], ignore_index=True)

    def test_grey_swapped_species_merged(
        self, system_binary_fcc: object, config_system_single_type: object
    ) -> None:
        """Grey mode merges swapped-species, geometrically-identical duplicates.

        A trivial (min1==saddle==min2) event is stored, then an identical-geometry
        event with every Ni<->Fe swapped is queried. The grey ``event_id`` hash is
        species-blind so both share an id and reach the IRA de-dup path; that path
        greys every atom to ``'X'``, so the geometries match and ``is_new_event``
        reports the swapped event as a duplicate.

        Parameters
        ----------
        system_binary_fcc : object
            Binary Ni/Fe FCC ``System`` fixture (alternating species).
        config_system_single_type : object
            Loaded ``Config`` fixture; its coloring mode is set to ``grey`` here.

        """
        config = config_system_single_type
        config.atomicenvironment.atom_coloring_mode = "grey"

        pos = system_binary_fcc.positions
        cell = system_binary_fcc.cell
        types = list(system_binary_fcc.types)
        swapped = ["Fe" if t == "Ni" else "Ni" for t in types]

        table = ReferenceEventTable(config, make_rate_constant(config))
        fwd, _ = table._build_event_series(
            min1_positions=pos,
            saddle_positions=pos,
            min2_positions=pos,
            index_move=0,
            index_move_backward=0,
            dE_forward=0.5,
            dE_backward=0.5,
            cell=cell,
            types=types,
        )
        self._insert_forward_row(table, fwd)

        fwd_swapped, _ = table._build_event_series(
            min1_positions=pos,
            saddle_positions=pos,
            min2_positions=pos,
            index_move=0,
            index_move_backward=0,
            dE_forward=0.5,
            dE_backward=0.5,
            cell=cell,
            types=swapped,
        )

        # Grey hash is species-blind: identical geometry -> identical event_id,
        # so the swapped event reaches the (grey-gated) IRA de-dup path.
        assert fwd_swapped["event_id"] == fwd["event_id"]
        # ...the stored/queried element types still genuinely differ (storage is
        # mode-independent; greying to 'X' happens inside is_new_event).
        assert list(fwd_swapped["types"]) != list(fwd["types"])

        # Grey-gated de-dup: types are greyed to 'X', so the swapped event MERGES.
        assert table.is_new_event(fwd_swapped) is False

        # Sanity control: the byte-identical event IS recognised as a duplicate.
        assert table.is_new_event(fwd) is False

    def test_full_swapped_species_not_merged(
        self, system_binary_fcc: object, config_system_single_type: object
    ) -> None:
        """Full mode keeps swapped-species saddles distinct (species-aware de-dup).

        Same geometry as the grey case, but in "full" mode ``is_new_event`` feeds
        the real (swapped) element types to IRA, so the match is rejected and the
        swapped event is reported as new.

        Parameters
        ----------
        system_binary_fcc : object
            Binary Ni/Fe FCC ``System`` fixture (alternating species).
        config_system_single_type : object
            Loaded ``Config`` fixture; its coloring mode is set to ``full`` here.

        """
        config = config_system_single_type
        config.atomicenvironment.atom_coloring_mode = "full"

        pos = system_binary_fcc.positions
        cell = system_binary_fcc.cell
        types = list(system_binary_fcc.types)
        swapped = ["Fe" if t == "Ni" else "Ni" for t in types]

        table = ReferenceEventTable(config, make_rate_constant(config))
        fwd, _ = table._build_event_series(
            min1_positions=pos,
            saddle_positions=pos,
            min2_positions=pos,
            index_move=0,
            index_move_backward=0,
            dE_forward=0.5,
            dE_backward=0.5,
            cell=cell,
            types=types,
        )
        self._insert_forward_row(table, fwd)

        fwd_swapped, _ = table._build_event_series(
            min1_positions=pos,
            saddle_positions=pos,
            min2_positions=pos,
            index_move=0,
            index_move_backward=0,
            dE_forward=0.5,
            dE_backward=0.5,
            cell=cell,
            types=swapped,
        )

        # Full mode compares real element types (species-aware event_id and/or
        # type-aware IRA), so the swapped saddle is not merged -> reported as new.
        assert table.is_new_event(fwd_swapped) is True

        # Sanity control: the byte-identical event IS recognised as a duplicate.
        assert table.is_new_event(fwd) is False


@pytest.fixture
def recorded_saddle_row() -> pd.Series:
    """Extract the moving atom's 6.5 Å neighbourhood from the Fe replay."""
    path = (
        Path(__file__).parent / "data/partn_replay/avoff_swapped_boundary_bystander.npz"
    )
    with np.load(path, allow_pickle=False) as replay:
        initial, saddle = replay["res_min1"], replay["res_saddle"]
        cell = np.diag(replay["box_hi"] - replay["box_lo"])
        pbc = np.ones(3, dtype=bool)
        mover = move_atom(initial, saddle, cell, pbc)
        offsets = _minimum_image(initial - initial[mover], cell, pbc)
        neighbours = np.flatnonzero(np.linalg.norm(offsets, axis=1) <= 6.5)
        local_mover = int(np.searchsorted(neighbours, mover))
        assert (mover, len(neighbours), local_mover) == (922, 112, 85)
        return pd.Series(
            dict(
                event_id="Fe replay",
                idx_ref=47,
                final_positions=_minimum_image(
                    replay["res_min2"][neighbours] - replay["res_min2"][mover],
                    cell,
                    pbc,
                ),
                energy_barrier=0.6,
                saddle_positions=_minimum_image(
                    saddle[neighbours] - saddle[mover], cell, pbc
                ),
                types=list(replay["res_types"][neighbours]),
                move_atom_idx=local_mover,
            )
        )


def test_translated_saddle_is_a_duplicate(
    config_system_single_type: Config, recorded_saddle_row: pd.Series
) -> None:
    """Real IRA registers a translated saddle with the same topology and nearby barrier."""
    pytest.importorskip("ira_mod")
    config_system_single_type.psr.matching_score_thr = 0.3
    table = ReferenceEventTable(
        config_system_single_type, make_rate_constant(config_system_single_type)
    )
    table.table = pd.DataFrame([recorded_saddle_row])
    candidate = recorded_saddle_row.copy()
    for frame in ("saddle_positions", "final_positions"):
        candidate[frame] = candidate[frame] + [3.0, -1.0, 2.0]
    candidate["energy_barrier"] = 0.601
    assert table.is_new_event(candidate) is False
    candidate["event_id"] = "other"
    assert table.is_new_event(candidate) is True


def test_rejected_registration_with_same_topology_is_a_new_event(
    config_system_single_type: Config,
    recorded_saddle_row: pd.Series,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed match between the supplied saddles leaves a distinct event."""
    config_system_single_type.psr.matching_score_thr = 0.3
    table = ReferenceEventTable(
        config_system_single_type, make_rate_constant(config_system_single_type)
    )
    table.table = pd.DataFrame([recorded_saddle_row])
    candidate = recorded_saddle_row.copy()
    candidate["saddle_positions"] = np.roll(candidate.saddle_positions, 1, axis=0)
    candidate.saddle_positions[1, 2] += 0.6
    candidate["move_atom_idx"] += 1
    match = MagicMock()
    match.return_value.is_ok.return_value = False
    monkeypatch.setattr(PointSetRegistration, "match_and_check", match)

    assert table.is_new_event(candidate) is True
    match.assert_called_once()
    args, centres = match.call_args
    np.testing.assert_array_equal(args[2], candidate.saddle_positions)
    np.testing.assert_array_equal(args[5], recorded_saddle_row.saddle_positions)
    assert args[6] == 0.3
    assert centres == dict(
        candidate1=candidate.move_atom_idx, candidate2=recorded_saddle_row.move_atom_idx
    )


class TestBackwardEventKey:
    """Each row of a search is keyed on the top mover from its own initial minimum.

    A search from state A stores the forward row A -> B and the backward row
    B -> A. A later search from B keys the transition on the atom that moves most
    from B to the saddle; the stored backward row must have that key too, or the
    transition is stored again under another event_id and counted twice.
    """

    @staticmethod
    def _concerted(system: object) -> tuple:
        """Two atoms move together: x moves most from A, y moves most from B."""
        start = system.positions.copy()
        x = int(np.argmin(np.linalg.norm(start - [7.04, 7.04, 7.04], axis=1)))
        y = int(np.argmin(np.linalg.norm(start - [8.80, 7.04, 8.80], axis=1)))
        d = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
        saddle = start.copy()
        saddle[x] += 0.6 * d
        saddle[y] += 0.25 * d
        end = saddle.copy()
        end[x] += 0.2 * d
        end[y] += 0.9 * d
        return start, saddle, end, x, y, list(system.types), (0.5, 0.4)

    @staticmethod
    def _hop(system: object) -> tuple:
        """Atom x hops into the vacant site next to it: its own reverse event."""
        vacancy = int(
            np.argmin(np.linalg.norm(system.positions - [8.8, 8.8, 7.04], axis=1))
        )
        site = system.positions[vacancy]
        start = np.delete(system.positions, vacancy, axis=0)
        types = list(np.delete(system.types, vacancy))
        x = int(np.argmin(np.linalg.norm(start - [7.04, 7.04, 7.04], axis=1)))
        saddle = start.copy()
        saddle[x] = (start[x] + site) / 2
        end = start.copy()
        end[x] = site
        return start, saddle, end, x, x, types, (0.5, 0.5)

    @staticmethod
    def _shift(system: object) -> tuple:
        """Atoms x and y move one site each into a vacancy: same event_id at both ends."""
        vacancy = int(
            np.argmin(np.linalg.norm(system.positions - [7.04, 7.04, 7.04], axis=1))
        )
        site = system.positions[vacancy]
        start = np.delete(system.positions, vacancy, axis=0)
        types = list(np.delete(system.types, vacancy))
        x = int(np.argmin(np.linalg.norm(start - [5.28, 5.28, 7.04], axis=1)))
        y = int(np.argmin(np.linalg.norm(start - [3.52, 3.52, 7.04], axis=1)))
        step = site - start[x]
        saddle = start.copy()
        saddle[x] += 0.7 * step
        saddle[y] += 0.3 * step
        end = start.copy()
        end[x] += step
        end[y] += step
        return start, saddle, end, x, y, types

    @staticmethod
    def _search(
        system: object,
        min1: np.ndarray,
        saddle: np.ndarray,
        min2: np.ndarray,
        key: int,
        key_backward: int,
        barriers: tuple[float, float],
        types: list[str],
    ) -> EventSearchOutput:
        """Return a search output, centred on its key as the event search does.

        ``key`` moves most from ``min1`` to the saddle and ``key_backward`` from
        ``min2`` to the saddle, as the engine returns them.
        """
        output = EventSearchOutput(
            central_atom_index=key,
            min1_positions=min1.copy(),
            saddle_positions=saddle.copy(),
            min2_positions=min2.copy(),
            dE_forward=barriers[0],
            dE_backward=barriers[1],
            move1_atom_index=key,
            move2_atom_index=key_backward,
            types=types,
        )
        event_search = EventSearch(None)
        event_search._cell = system.cell
        return event_search._center_event_positions(output)

    @pytest.mark.parametrize(("event", "n_rows"), [("_concerted", 2), ("_hop", 1)])
    def test_transition_found_from_both_ends_is_stored_once(
        self,
        event: str,
        n_rows: int,
        system_binary_fcc: object,
        config_system_single_type: object,
    ) -> None:
        """A search from B finds the transition stored by a search from A as known.

        A hop that is its own reverse stays one row, its own backward event.
        A vacancy hop has the same top mover from both ends, so only a concerted
        event shows the second copy.
        """
        config = config_system_single_type
        config.atomicenvironment.atom_coloring_mode = "full"
        start, saddle, end, x, y, types, (dEf, dEb) = getattr(self, event)(
            system_binary_fcc
        )
        table = ReferenceEventTable(config, make_rate_constant(config))

        from_start = self._search(
            system_binary_fcc, start, saddle, end, x, y, (dEf, dEb), types
        )
        from_end = self._search(
            system_binary_fcc, end, saddle, start, y, x, (dEb, dEf), types
        )
        first = table.add_events([from_start])[0]
        second = table.add_events([from_end])[0]

        assert first.is_ok()
        assert not second.is_ok()
        assert second.err_value().type == ErrorType.EVENT_NOT_NEW
        assert len(table.table) == n_rows
        if n_rows == 1:  # its own backward event
            assert list(table.table["idx_backward"]) == list(table.table["idx_ref"])

    @pytest.mark.parametrize(
        ("barriers", "thr", "n_rows"),
        [
            ((0.5, 0.2), None, 2),
            ((0.5, 0.5), None, 1),
            ((0.5, 0.4), None, 1),
            ((0.5, 0.4), 0.05, 2),
        ],
    )
    def test_same_topology_at_both_ends_keeps_the_backward_barrier(
        self,
        barriers: tuple[float, float],
        thr: float | None,
        n_rows: int,
        system_binary_fcc: object,
        config_system_single_type: object,
    ) -> None:
        """An event with one event_id at both ends keeps a backward barrier that differs.

        With barriers less than self_reverse_energy_thr apart (default 0.25 eV) the
        event is its own backward event, one row. Otherwise the backward row is
        stored too, and each row is the backward event of the other.
        """
        config = config_system_single_type
        config.atomicenvironment.atom_coloring_mode = "full"
        if thr is not None:
            config.eventsearch.self_reverse_energy_thr = thr
        start, saddle, end, x, y, types = self._shift(system_binary_fcc)
        table = ReferenceEventTable(config, make_rate_constant(config))

        out = self._search(system_binary_fcc, start, saddle, end, x, y, barriers, types)
        first = table.add_events([out])[0]

        assert first.is_ok()
        rows = table.table
        assert len(rows) == n_rows
        assert rows["event_id"].nunique() == 1
        assert rows.at[0, "id_final"] == rows.at[0, "event_id"]
        backward = dict(zip(rows["idx_ref"], rows["idx_backward"], strict=True))
        barrier = dict(zip(rows["idx_ref"], rows["energy_barrier"], strict=True))
        forward = rows.at[0, "idx_ref"]
        assert barrier[forward] == pytest.approx(barriers[0], abs=0.005)
        assert barrier[backward[forward]] == pytest.approx(
            barriers[1] if n_rows == 2 else barriers[0], abs=0.005
        )
        assert backward[backward[forward]] == forward

        if n_rows == 2:
            # Only the reverse lies within 0.25 eV of the new return barrier.
            also_forward = replace(out, dE_forward=1.0, dE_backward=0.22)
            assert table.add_events([also_forward])[0].is_ok()
            assert len(table.table) == 3
            assert table.table.at[2, "idx_backward"] == backward[forward]

    def test_backward_row_is_keyed_on_the_top_mover_from_the_second_minimum(
        self, system_binary_fcc: object, config_system_single_type: object
    ) -> None:
        """The backward row is keyed on y, whole, and its id is the forward id_final.

        Basin detection finds a backward row by the forward row's id_final. In
        this small cell the environment of y is split by the periodic boundary,
        so it is whole only when it is unwrapped around y.
        """
        config = config_system_single_type
        config.atomicenvironment.atom_coloring_mode = "full"
        start, saddle, end, x, y, types, barriers = self._concerted(system_binary_fcc)
        out = self._search(system_binary_fcc, start, saddle, end, x, y, barriers, types)

        fwd, bwd = ReferenceEventTable(
            config, make_rate_constant(config)
        )._build_event_series(
            min1_positions=out.min1_positions,
            saddle_positions=out.saddle_positions,
            min2_positions=out.min2_positions,
            index_move=x,
            index_move_backward=y,
            dE_forward=out.dE_forward,
            dE_backward=out.dE_backward,
            cell=out.cell,
            types=types,
        )

        key = bwd["initial_positions"][bwd["move_atom_idx"]]
        np.testing.assert_allclose(key, out.min2_positions[y], atol=1e-5)
        # the environment around y does not cross the cell boundary
        distance = np.linalg.norm(bwd["initial_positions"] - key, axis=1)
        assert distance.max() <= config.atomicenvironment.rcut
        assert fwd["id_final"] == bwd["event_id"]
        assert bwd["id_final"] == fwd["event_id"]


class _SpyRateConstant:
    """Record each ``compute`` call; fail on the barriers listed in ``fail``."""

    def __init__(self, fail: tuple[float, ...] = ()) -> None:
        self.calls = []
        self.fail = fail

    def compute(self, rate_requests: list[RateRequest]) -> list:
        self.calls.append(list(rate_requests))
        results = []
        for request in rate_requests:
            if request.dE in self.fail:
                backup = RateConstantOutput(k=-request.dE, prefactor=1.0)
                results.append(
                    Err(
                        ErrorInfo(
                            type=RateConstantError.COMPUTATION_FAILED,
                            message="spy failure",
                            variables={"backup": backup},
                        )
                    )
                )
            else:
                results.append(
                    Ok(RateConstantOutput(k=10.0 * request.dE, prefactor=10.0))
                )
        return results


class TestAddEventsRateConstant:
    """``add_events`` computes the rate constants of all new events in one call.

    ``is_valid_new_event`` is replaced by prepared results: event A keeps forward
    and backward (2 rows), event B is rejected, event C keeps only forward (1 row).
    """

    @staticmethod
    def _event(dE_forward: float, dE_backward: float) -> EventSearchOutput:
        positions = np.zeros((3, 3))
        return EventSearchOutput(
            central_atom_index=0,
            min1_positions=positions,
            saddle_positions=positions + 1.0,
            min2_positions=positions + 2.0,
            dE_forward=dE_forward,
            dE_backward=dE_backward,
            move1_atom_index=1,
            move2_atom_index=2,
        )

    @staticmethod
    def _rows(n: int) -> Ok:
        return Ok(pd.DataFrame({"energy_barrier": [0.0] * n, "k": [np.nan] * n}))

    def _add(
        self,
        config: object,
        monkeypatch: pytest.MonkeyPatch,
        rate_constant: _SpyRateConstant,
        loggers: object = None,
    ) -> tuple[ReferenceEventTable, list[EventSearchOutput]]:
        events = [self._event(0.1, 0.2), self._event(0.3, 0.4), self._event(0.5, 0.6)]
        validations = iter(
            [
                self._rows(2),
                Err(ErrorInfo(type=ErrorType.EVENT_NOT_NEW, message="")),
                self._rows(1),
            ]
        )
        table = ReferenceEventTable(
            config, rate_constant=rate_constant, loggers=loggers
        )
        monkeypatch.setattr(
            table, "is_valid_new_event", lambda **kwargs: next(validations)
        )
        table.add_events(events)
        return table, events

    def test_one_call_with_a_request_per_added_row(
        self, config_system_single_type: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One ``compute`` call; forward from min1, backward from min2, same saddle.

        Each request keeps its mover. Both directions share the forward
        mover as the centre for a saddle-based calculation.
        """
        spy = _SpyRateConstant()
        table, (a, _, c) = self._add(config_system_single_type, monkeypatch, spy)

        assert len(spy.calls) == 1
        requests = spy.calls[0]
        assert [r.dE for r in requests] == [0.1, 0.2, 0.5]
        assert requests[0].initial_positions is a.min1_positions
        assert requests[1].initial_positions is a.min2_positions
        assert requests[2].initial_positions is c.min1_positions
        for request, event in zip(requests, [a, a, c], strict=True):
            np.testing.assert_allclose(request.saddle_positions, event.saddle_positions)
        assert [r.central_atom for r in requests] == [1, 2, 1]
        assert [r.saddle_center for r in requests] == [1, 1, 1]

        assert list(table.table["k"]) == pytest.approx([1.0, 2.0, 5.0])
        assert list(table.table["k_pref"]) == pytest.approx([10.0, 10.0, 10.0])

    def test_failed_rate_uses_the_backup(
        self, config_system_single_type: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A row whose rate fails gets the backup of the error, with a warning."""
        spy = _SpyRateConstant(fail=(0.2,))
        loggers = MagicMock()
        table, _ = self._add(config_system_single_type, monkeypatch, spy, loggers)

        assert list(table.table["k"]) == pytest.approx([1.0, -0.2, 5.0])
        assert list(table.table["k_pref"]) == pytest.approx([10.0, 1.0, 10.0])
        # the backward row of event A (idx_ref 1) is the one that failed
        loggers.warning.assert_called_once_with(
            "log",
            "Rate constant compute failed on reference event 1 (spy failure), "
            "use backup value k0 = 1 ps^-1",
        )


class TestActiveAddEventsRateConstant:
    """``ActiveEventTable.add_events`` and the rate constant of its events."""

    def test_reference_prefactor_with_active_barrier(
        self, config_system_single_type: object
    ) -> None:
        """The rate uses the reference prefactor and the active barrier's Boltzmann factor."""
        config = config_system_single_type
        rate_constant = make_rate_constant(config)
        reference_table = ReferenceEventTable(config, rate_constant)
        reference_table.table = pd.DataFrame({"idx_ref": [0, 1], "k_pref": [2.0, 4.0]})
        events = [
            EventRefinementOutput(
                central_atom_index=3,
                saddle_positions=np.zeros((2, 3)),
                E_saddle=0.0,
                dE_forward=dE,
                num_reference_event=num_reference_event,
                refined="T",
            )
            for dE, num_reference_event in ((0.5, 1), (0.3, 0))
        ]

        active_table = ActiveEventTable(config, rate_constant)
        active_table.add_events(events, reference_table)

        kT = constants.KB * config.rateconstant.T
        assert list(active_table.table["k_pref"]) == pytest.approx([4.0, 2.0])
        assert list(active_table.table["k"]) == pytest.approx(
            [4.0 * np.exp(-0.5 / kT), 2.0 * np.exp(-0.3 / kT)]
        )


class TestSearchDetailsDoNotReachTheTable:
    """The optional search details go to the log and the info file only."""

    def test_same_rows_with_and_without_details(
        self, system_binary_fcc: object, config_system_single_type: object
    ) -> None:
        """A result with every detail set adds the same rows as one without."""
        config = config_system_single_type
        pos = np.array(system_binary_fcc.positions, dtype=float)
        saddle, final = pos.copy(), pos.copy()
        saddle[0, 0] += 0.9
        final[0, 0] += 1.8

        def event() -> EventSearchOutput:
            return EventSearchOutput(
                central_atom_index=0,
                min1_positions=pos.copy(),
                saddle_positions=saddle.copy(),
                min2_positions=final.copy(),
                dE_forward=0.6,
                dE_backward=0.4,
                move1_atom_index=0,
                move2_atom_index=0,
                cell=np.array(system_binary_fcc.cell),
                types=list(system_binary_fcc.types),
            )

        detailed = event()
        detailed.backend = "dimer"
        detailed.seed = 7
        detailed.e_initial, detailed.e_saddle, detailed.e_final = -10.0, -9.4, -9.6
        detailed.force_calls, detailed.force_calls_endpoints = 100, 50
        detailed.curvature = -2.0
        detailed.mode = np.ones_like(pos) / np.sqrt(pos.size)

        tables = []
        for ev in (event(), detailed):
            table = ReferenceEventTable(config, make_rate_constant(config))
            results = table.add_events([ev])
            assert [r.is_ok() for r in results] == [True]
            tables.append(table.table)

        plain, with_details = tables
        assert len(plain) > 0
        assert list(plain.columns) == list(with_details.columns)
        assert list(plain.index) == list(with_details.index)
        for column in plain.columns:
            for a, b in zip(plain[column], with_details[column], strict=True):
                if isinstance(a, (np.ndarray, list)):
                    assert np.array_equal(np.asarray(a), np.asarray(b)), column
                elif isinstance(a, float) and np.isnan(a):
                    assert np.isnan(b), column
                else:
                    assert a == b, column


def test_event_series_matches_full_system_neighbors_list(
    system_binary_fcc: object, config_system_single_type: object
) -> None:
    """Ids and crops, atom order included, are those of full-system neighbor lists.

    Atom 0, at the box corner, moves in the saddle and in min2 and every other atom
    is jittered, so the three environments differ and wrap across the box. The
    reference builds a ``NeighborsList`` of the whole system per configuration.

    Parameters
    ----------
    system_binary_fcc : object
        Binary Ni/Fe FCC ``System`` fixture (alternating species).
    config_system_single_type : object
        Loaded ``Config`` fixture; its coloring mode is set to ``full`` here.

    """
    config = config_system_single_type
    config.atomicenvironment.atom_coloring_mode = "full"
    rnei = config.atomicenvironment.rnei
    rcut = config.atomicenvironment.rcut
    cell = system_binary_fcc.cell
    types = list(system_binary_fcc.types)
    rng = np.random.default_rng(0)
    min1 = system_binary_fcc.positions
    saddle, min2 = (
        np.mod(min1 + rng.normal(0.0, 0.05, min1.shape), np.diag(cell))
        for _ in range(2)
    )
    saddle[0] = min1[0] + 0.4
    min2[0] = min1[0] + 0.8

    lists = [
        NeighborsList(System(positions=p, cell=cell), rnei, rcut).neighbors_list
        for p in (min1, saddle, min2)
    ]
    ids = [graph(nl["rnei"], nl["rcut"], atom_idx=[0], types=types)[0] for nl in lists]
    forward, backward = lists[0]["rcut"][0], lists[2]["rcut"][0]
    assert len(set(ids)) == 3
    assert sorted(forward) != sorted(backward)

    fwd, bwd = ReferenceEventTable(
        config, make_rate_constant(config)
    )._build_event_series(
        min1_positions=min1,
        saddle_positions=saddle,
        min2_positions=min2,
        index_move=0,
        index_move_backward=0,
        dE_forward=0.5,
        dE_backward=0.3,
        cell=cell,
        types=types,
    )

    assert [fwd["event_id"], fwd["id_saddle"], fwd["id_final"]] == ids
    assert [bwd["event_id"], bwd["id_saddle"], bwd["id_final"]] == ids[::-1]
    assert np.array_equal(fwd["initial_positions"], min1[forward])
    assert np.array_equal(bwd["initial_positions"], min2[backward])


def test_two_purges_keep_the_catalogue_and_its_rate() -> None:
    """Two removals leave the rows, links and summed rate that the pair rule gives.

    Reverse links also keep their targets in the catalogue, so a reader-side check
    must leave them alone. The values were recorded before that check was added.

    Gap: no ratchet entry removes references twice in one run.
    """
    links = {0: ("B", "D", 0), 1: ("C", "E", 4), 2: ("C", "B", 3), 3: ("E", "E", 1), 4: ("E", "E", -1)}  # fmt: skip
    table = ReferenceEventTable.__new__(ReferenceEventTable)
    table.table = pd.DataFrame(
        [
            dict(idx_ref=i, event_id=s, id_final=e, idx_backward=b, k=float(i + 1))
            for i, (s, e, b) in links.items()
        ]  # fmt: skip
    )
    for removed, kept, k_sum in [(4, {0: 0, 1: 3, 2: 3, 3: 1}, 10.0), (2, {0: 0, 1: 3, 3: 1}, 7.0)]:  # fmt: skip
        assert table.remove([removed]) == {removed}
        assert dict(zip(table.table["idx_ref"], table.table["idx_backward"], strict=True)) == kept  # fmt: skip
        assert table.table["k"].sum() == pytest.approx(k_sum)


def _ni100(top_vacancy: bool) -> tuple[np.ndarray, int, list[np.ndarray]]:
    """A Ni(100) slab with an adatom, or without it and with a top-layer vacancy.

    Returns the positions, the atom that hops and its hops (one, into the vacancy).
    """
    d, a = 3.52 / np.sqrt(2), 3.52
    x = [[(i + k % 2 / 2) * d, (j + k % 2 / 2) * d, -k * a / 2] for k in range(6) for i in range(-5, 6) for j in range(-5, 6)]  # fmt: skip
    x = np.array(x + [[d / 2, d / 2, a / 2 - 0.1]]) + 40.0
    if top_vacancy:
        x = np.delete(x, [60, len(x) - 1], axis=0)  # atom 60 sat at (0, 0) on top
        return x, 70, [np.array([-d, 0, 0])]  # atom 70 at (d, 0) hops into it
    return x, len(x) - 1, [np.array(v) for v in ([d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0])]  # fmt: skip


def _pushed(x: np.ndarray, m: int, source: list[float], size: float) -> np.ndarray:
    """Push the atoms away from a point near atom m, by at most `size` within rcut."""
    q = x - (x[m] + np.array(source))
    field = q / np.linalg.norm(q, axis=1, keepdims=True) ** 3
    field -= field[m]
    return x + size * field / np.linalg.norm(field[np.linalg.norm(x - x[m], axis=1) < 6.25], axis=1).max()  # fmt: skip


def _searched(config: Config, x: np.ndarray, m: int, hops, saddles, cell) -> ReferenceEventTable:  # fmt: skip
    """A table after the searches of atom m along `hops`, through `saddles`."""
    table = ReferenceEventTable(config, make_rate_constant(config))
    found = []
    for hop, saddle in zip(hops, saddles, strict=True):
        s, f = x.copy(), x.copy()
        s[m], f[m] = x[m] + saddle, x[m] + hop
        found.append(EventSearchOutput(central_atom_index=m, min1_positions=x.copy(), saddle_positions=s, min2_positions=f, dE_forward=0.45, dE_backward=0.45, move1_atom_index=m, move2_atom_index=m, types=["Ni"] * len(x), cell=cell))  # fmt: skip
    table.add_events(found)
    return table


def _placed(config: Config, table: ReferenceEventTable, x: np.ndarray, m: int, cell) -> tuple[list, System, NeighborsList]:  # fmt: skip
    """Place the table on atom m, with a refinement that finds the saddle it starts from."""
    system = System(types=np.array(["Ni"] * len(x)), positions=x.copy(), cell=cell, pbc=np.array([True] * 3))  # fmt: skip
    nl = NeighborsList(system, config.atomicenvironment.rnei, config.atomicenvironment.rcut)  # fmt: skip

    def refine(**job: object) -> concurrent.futures.Future:
        future = concurrent.futures.Future()
        future.set_result(Ok(EventRefinementOutput(job["central_atom_idx"], job["positions"].copy(), 0.45, refined="T")))  # fmt: skip
        return future

    quiet = SimpleNamespace(info=lambda *_: None, progress_bar=lambda *_: None)
    refinement = Refinement(config, quiet, system, nl, SimpleNamespace(get_atoms_with_id=lambda _: [m]), SimpleNamespace(partn_refine=refine))  # fmt: skip
    refinement.execute(table.table, 0.0)
    return refinement.get_successes_results(), system, nl


def _offered(config: Config, table: ReferenceEventTable, x: np.ndarray, m: int, cell, case: str = "", reverse: bool = False) -> list:  # fmt: skip
    """Saddle and end of atom m for each row the default step keeps from the copies placed on m.

    `_placed` puts the copies on m, and `Reconstruction` decides on minima that land at
    each mapped end.
    "failed check": the first added copy lands 0.3 A from its end. "measured ends": the predicted ends of
    even and odd references are 0.12 A apart, and every measured end lands on the
    same place and also moves an outer atom 0.2 A. "failing twin", "rejected
    draw" and "other hop": the predicted end of every native row is 0.25 A from
    where it lands, on its own hop; with "other hop" it also has the saddle of an
    added copy. Returns the paths, the table
    and the reconstruction. With `reverse`, the copies come in the reverse order.
    """
    rows, system, nl = _placed(config, table, x, m, cell)
    nb = np.asarray(nl.get_neighbors("rcut", m))
    k = int(np.flatnonzero(nb == m)[0])
    outer = np.argsort(np.linalg.norm(x - x[m], axis=1))[len(nb) : len(nb) + 1]  # nearest outside rcut  # fmt: skip

    active = ActiveEventTable(config, make_rate_constant(config))
    active.add_events(rows[::-1] if reverse else rows, table)

    def shift(row: pd.Series) -> np.ndarray:
        """How far the predicted end of a row is from where it lands."""
        if case == "measured ends":
            return np.array([0.0, 0.0, 0.06 if row["num_reference_event"] % 2 else -0.06])  # fmt: skip
        return np.array([0.0, 0.0, 0.25 * (case in ("failing twin", "rejected draw", "other hop") and row.get("added") is not True)])  # fmt: skip

    for i in range(len(active.table)):
        active.table.at[i, "final_positions"][k] += shift(active.table.loc[i])
    if case == "other hop":  # the native takes the saddle of the added copy of one hop
        native = int(np.flatnonzero(active.table["added"].ne(True))[0])
        other = min(np.flatnonzero(active.table["added"].eq(True)), key=lambda i: tuple(np.round(active.table.at[i, "final_positions"][k], 3)))  # fmt: skip
        active.table.at[native, "saddle_positions"] = active.table.at[other, "saddle_positions"].copy()  # fmt: skip

    def full(local: np.ndarray) -> np.ndarray:
        out = x.copy()
        out[nb] = local
        return out

    calls = []

    def reconstruct(i: int, active: ActiveEventTable) -> Ok | Err:
        row = active.table.loc[i]
        calls.append(i)
        end = full(row["final_positions"])
        end[m] += [0.0, 0.0, 0.3 * (case == "failed check" and len(calls) == 1)] - shift(row)  # fmt: skip
        end[outer] += [0.0, 0.0, 0.2 * (case == "measured ends")]
        minima = iter([(x.copy(), 0.0), (end, 0.0)])
        manager = SimpleNamespace(group_minimize_with_results=lambda **_: next(minima))
        return Reconstruction(config, manager, types=["Ni"] * len(x)).reconstruct(x[nb], row["final_positions"], full(row["saddle_positions"]), cell, config.psr.matching_score_thr, nb, outer_atoms=outer, outer_min1_positions=x[outer], keep_landing=True)  # fmt: skip

    active.remove_duplicates(cell, SimpleNamespace(), reconstruct=reconstruct, positions=x, log=lambda _: None)  # fmt: skip
    return [(r["saddle_positions"][k] - x[m], r["final_positions"][k] - x[m]) for _, r in active.table.iterrows()], active, reconstruct  # fmt: skip


@pytest.mark.parametrize("case", ["distorted adatom", "old catalogue", "vacancy neighbour", "saddles to one end", "failed check", "measured ends", "failing twin", "rejected draw", "other hop"])  # fmt: skip
def test_each_hop_is_offered_once_with_added_copies(case: str, tmp_path: Path) -> None:
    """With `added_copies` every hop of a symmetric site is offered once, whichever site the catalogue saw.

    A hop first found where the neighbours are pushed by 0.02 A, a catalogue saved
    without the added copies, a hop beside a vacancy, four saddles to one end, and
    an added copy whose check fails: only that copy is left out. With "measured
    ends", the catalogue saved without the added copies, predicted ends 0.12 A
    apart and a measured end that moves an outer atom no prediction moves. With
    "failing twin", that catalogue again, and every native row misses its end
    though it lands on its hop: the added copy of the same hop takes its place
    for the step.
    With "rejected draw", the first hop, whose native row fails and has no added
    copy of the same hop: it stays, is drawn first, refused and purged, and the
    redraw takes another hop; with "other hop", the same though an added copy
    has its saddle, as their ends differ. Each step is drawn as the run draws it.

    Gap: the ratchet examples never store an event first found at a distorted site.
    """
    config = Config.from_ini_file("./tests/data/input.in")
    config.atomicenvironment.rcut, config.atomicenvironment.rnei = 6.25, 3.0
    cell = np.diag([80.0] * 3)
    x, m, hops = _ni100(top_vacancy=case == "vacancy neighbour")
    pushed = _pushed(x, m, [9.3, 4.1, 3.0], 0.02)
    saddles = [h / 2 for h in hops]
    if case == "saddles to one end":
        x = pushed = 15 + np.array([[0, 0, 0], [1.6, 1.6, -1.6], [-1.6, 1.6, -1.6], [1.6, -1.6, -1.6], [-1.6, -1.6, -1.6], [0, 0, -3.2]])  # fmt: skip
        m, cell, hops, saddles = 0, np.diag([30.0] * 3), [np.array([0, 0, 1.15])], [np.array([0.35, 0, 0.575])]  # fmt: skip
        config.atomicenvironment.rcut, config.atomicenvironment.rnei = 5.0, 2.95
    if case in ("old catalogue", "measured ends", "failing twin"):
        config.ira.added_copies = False
        rows = [_searched(config, _pushed(x, m, p, 0.02), m, hops, saddles, cell).table for p in ([9.3, 4.1, 3.0], [-7.5, 0, 0])]  # fmt: skip
        old = pd.concat(rows, ignore_index=True).assign(idx_ref=lambda t: t.index, idx_backward=lambda t: t.index)  # fmt: skip
        old.to_pickle(tmp_path / "old.pickle")
        config.control.reference_table = str(tmp_path / "old.pickle")
    config.ira.added_copies = True
    if case in ("old catalogue", "measured ends", "failing twin"):
        table = ReferenceEventTable(config, make_rate_constant(config))
    else:
        table = _searched(config, pushed, m, hops, saddles, cell)
    before = table.table.copy()
    expected = [4] if case == "saddles to one end" else [1] * len(hops)
    for site in (pushed, x):
        offered, active, reconstruct = _offered(config, table, site, m, cell, case)
        if case == "failed check":  # one hop is left out, at this site only
            expected = [0, 1, 1, 1]
        assert active.dropped.index.is_unique  # of both stages of the checks
        ends = [sum(np.linalg.norm(end - h) < 0.5 for _, end in offered) for h in hops]
        assert (sorted(ends), len(offered)) == (sorted(expected), sum(expected)), case
        saddles = {tuple(np.round(s, 1)) for s, _ in offered}
        assert len(saddles) == len(offered) - (case == "other hop")
        flipped, *_ = _offered(config, table, site, m, cell, case, reverse=True)
        assert len(flipped) == len(offered) and all(min(np.abs(np.r_[a, b] - np.r_[c, d]).max() for c, d in offered) < 1e-9 for a, b in flipped)  # fmt: skip
        sim = KMC.__new__(KMC)  # the draw of a step, with this table
        sim.hooks, sim.loggers = SimpleNamespace(select=lambda _: None), SimpleNamespace(info=lambda *_: None)  # fmt: skip
        sim.rng, sim.bias, sim.event_cache, sim.reference_table = np.random.default_rng(3), None, None, table  # fmt: skip
        sim._reconstruction_active_event = lambda i, t, fresh=reconstruct: Ok(t.table.loc[i]["checked"]) if isinstance(t.table.loc[i].get("checked"), ReconstructionOutput) else fresh(i, t)  # fmt: skip
        k = active.table["k"].iloc[0]  # every row here has the same barrier
        done, _, ktot, _, purges, _ = sim.reconstruction(active)
        rejected = case in ("rejected draw", "other hop")  # seed 3 draws row 0 first
        assert (done.is_ok(), purges, len(active.table)) == (True, [0] * rejected, sum(expected) - rejected)  # fmt: skip
        assert ktot == pytest.approx(k * len(active.table))
    pd.testing.assert_frame_equal(table.table, before)


def test_only_the_failed_copies_are_refined_again() -> None:
    """`Refinement.retry` runs the named copies once, under its own limits, and leaves the other results, the limits of the run and its random stream alone.

    Gap: no example has a list that would be held, the only case that is tried again.
    """
    config = Config.from_ini_file("./tests/data/input.in")
    config.atomicenvironment.rcut, config.atomicenvironment.rnei = 6.25, 3.0
    config.ira.added_copies = True
    cell = np.eye(3) * 80
    x, m, hops = _ni100(top_vacancy=False)
    hop = _searched(config, _pushed(x, m, [9.3, 4.1, 3.0], 0.02), m, hops[:1], [hops[0] / 2], cell).table.iloc[:1]  # fmt: skip
    system = System(types=np.array(["Ni"] * len(x)), positions=x.copy(), cell=cell, pbc=np.array([True] * 3))  # fmt: skip
    nl = NeighborsList(system, 3.0, 6.25)
    jobs: list[tuple[int, np.ndarray]] = []

    def refine(**job: object) -> concurrent.futures.Future:
        """A saddle along +y or -y needs more than 300 force calls, and along -y more than 600."""
        jobs.append((job["config"].partn.r_nevalf_max, job["positions"][m] - x[m]))
        needed = {1: 429, -1: 700}.get(int(np.sign(np.round(jobs[-1][1][1], 1))), 0)
        future = concurrent.futures.Future()
        error = ErrorInfo(ErrorType.EVENT_NOT_FOUND, "no event found", details=(1, "STEPS"))  # fmt: skip
        good = EventRefinementOutput(m, job["positions"].copy(), 0.45, refined="T")
        future.set_result(Ok(good) if needed <= jobs[-1][0] else Err(error))
        return future

    quiet = SimpleNamespace(info=lambda *_: None, progress_bar=lambda *_: None)
    env = SimpleNamespace(get_atoms_with_id=lambda _: [m])
    refinement = Refinement(config, quiet, system, nl, env, SimpleNamespace(partn_refine=refine), rng=np.random.default_rng(1), added_rng=np.random.default_rng(2))  # fmt: skip
    config.partn.r_nevalf_max = 300
    refinement.execute(hop, 0.0)
    kept, stream = (
        refinement.get_successes_results(),
        refinement.rng.bit_generator.state,
    )
    assert (len(jobs), len(kept), len(refinement.failures)) == (4, 2, 2)
    failed = list(refinement.failures)
    assert refinement.retry(hop, 0.0, failed, dict(r_nevalf_max=600)) == 1
    assert [limit for limit, _ in jobs] == [300] * 4 + [600] * 2
    assert all(abs(shift[1]) > 1 for _, shift in jobs[4:])
    found = refinement.get_successes_results()
    assert found[:2] == kept and len(found) == 3
    (left,) = refinement.failures
    assert left in failed
    assert refinement.config is config and config.partn.r_nevalf_max == 300
    assert refinement.rng.bit_generator.state == stream


def test_added_copies_follow_the_refined_events() -> None:
    """An added copy is placed if its event is refined, always with `refine_all`, and with any [Basin] style.

    Beside an event that is 1e6 times faster at the same atom the hop keeps its
    stored barrier, so only its native copy is placed.
    Gap: no example has a slow event whose only valid directions are added copies.
    """
    config = Config.from_ini_file("./tests/data/input.in")
    config.atomicenvironment.rcut, config.atomicenvironment.rnei = 6.25, 3.0
    config.ira.added_copies = True
    cell = np.eye(3) * 80
    x, m, hops = _ni100(top_vacancy=False)
    pushed = _pushed(x, m, [9.3, 4.1, 3.0], 0.02)
    hop = _searched(config, pushed, m, hops[:1], [hops[0] / 2], cell)
    assert len(_placed(config, hop, x, m, cell)[0]) == len(hop.table) * len(hops)
    config.basin = BasinConfig(style="global", energy_thr=0.5)
    config.control.basin = True
    assert len(_placed(config, hop, x, m, cell)[0]) == len(hop.table) * len(hops)

    slow = hop.table
    fast = slow.assign(idx_ref=slow["idx_ref"] + 10, k=slow["k"] * 1e6)
    hop.table = pd.concat([slow, fast], ignore_index=True)
    for everything in (False, True):
        config.control.refine_all = everything
        rows = [
            (row.added, row.refined)
            for row in _placed(config, hop, x, m, cell)[0]
            if row.num_reference_event in set(slow["idx_ref"])
        ]
        native = [(False, "T" if everything else "F")]
        added = [(True, "T")] * (len(hops) - 1) if everything else []
        assert sorted(rows) == sorted((native + added) * len(slow))
