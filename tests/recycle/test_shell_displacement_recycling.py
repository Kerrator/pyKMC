"""Scenario tests for `ShellDisplacementRecycling`.

The rule keeps an active event while every atom within rcut of its central atom is
still where it was when the event was refined. The scenarios use the 10x10x10 Ni
FCC cell of `conftest.py`: events centred next to vacancies A, B (8 A from A) and
C (20 A from A), with the event at A executed.
"""

from __future__ import annotations

import concurrent.futures
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import pykmc.refinement as refinement_module
from pykmc import System
from pykmc.config import EventRecyclingConfig
from pykmc.event_recycling import ShellDisplacementRecycling
from pykmc.event_table import ActiveEventTable
from pykmc.kmc import KMC
from pykmc.neighbors_list import NeighborsList
from pykmc.refinement import Refinement
from pykmc.result import EventRefinementOutput, Ok

from .conftest import make_active_table, row
from .test_carried_row_reconstruction import (
    _CELL,
    _MIN,
    _REFINED_ORDER,
    _SADDLE,
    _TOTAL_ENERGY,
    _IdentityPSR,
    _NeighborsList,
    _config,
    _reference_events,
)
from ..conftest import make_rate_constant

_RCUT = 6.5


class _Manager:
    """Engine stand-in: every refinement converges 20 meV above the reference."""

    def partn_refine(
        self, central_atom_idx: int, **kwargs: Any
    ) -> concurrent.futures.Future:
        """Return a finished refinement of the 0.5 eV reference event."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(
            Ok(
                EventRefinementOutput(
                    central_atom_index=central_atom_idx,
                    saddle_positions=_SADDLE.copy(),
                    E_saddle=_TOTAL_ENERGY + 0.52,
                    refined="T",
                )
            )
        )
        return future


def _shell(system: System, atom: int) -> np.ndarray:
    """Atoms within rcut of `atom` (itself included), minimum image."""
    lengths = np.diag(system.cell)
    delta = system.positions - system.positions[atom]
    delta -= lengths * np.round(delta / lengths)
    return np.flatnonzero(np.linalg.norm(delta, axis=1) <= _RCUT)


def _shell_row(system: System, atom: int) -> dict:
    """Stub row that remembers its shell as refined in the system's current state."""
    ids = _shell(system, atom)
    return {
        **row(atom),
        "neighbors": ids,
        "shell_positions": system.positions[ids].copy(),
    }


def _far_shell_atom(system: System, atom: int) -> int:
    """Return a shell atom of `atom` other than the central one."""
    ids = _shell(system, atom)
    return int(ids[ids != atom][0])


def _select(
    system: System, active: ActiveEventTable, shell_thr: float = 0.005
) -> pd.DataFrame:
    return ShellDisplacementRecycling(shell_thr=shell_thr).select_recyclable(
        active, executed_idx=0, system=system, positions_pre=system.positions.copy()
    )


def test_untouched_shell_recycled_disturbed_shell_dropped(ni_fcc_3vacancies) -> None:
    """A row is dropped as soon as one atom of its shell has moved."""
    system, central = ni_fcc_3vacancies
    active = make_active_table([_shell_row(system, c) for c in central])
    # The event at A executes and one atom in B's shell relaxes by 0.01 A.
    system.positions[central[0]] += np.array([0.3, 0.0, 0.0])
    system.positions[_far_shell_atom(system, central[1])] += np.array([0.0, 0.01, 0.0])

    recycled = _select(system, active)

    assert recycled["atom_index"].tolist() == [central[2]]


@pytest.mark.parametrize(("shell_thr", "kept"), [(0.005, 1), (0.003, 0)])
def test_threshold_decides(ni_fcc_3vacancies, shell_thr: float, kept: int) -> None:
    """A 0.004 A shift passes a 0.005 A threshold and fails a 0.003 A one."""
    system, central = ni_fcc_3vacancies
    active = make_active_table(
        [_shell_row(system, c) for c in (central[0], central[2])]
    )
    system.positions[_far_shell_atom(system, central[2])] += np.array([0.004, 0.0, 0.0])

    assert len(_select(system, active, shell_thr)) == kept


def test_shifts_add_up_over_the_steps_a_row_is_carried(ni_fcc_3vacancies) -> None:
    """The reference is the state the row was refined in, not the previous step."""
    system, central = ni_fcc_3vacancies
    executed = _shell_row(system, central[0])
    active = make_active_table([executed, _shell_row(system, central[2])])
    drifting = _far_shell_atom(system, central[2])

    system.positions[drifting] += np.array([0.003, 0.0, 0.0])
    after_one = _select(system, active)
    assert len(after_one) == 1

    # Next step: the carried row sits beside a freshly refined executed row.
    system.positions[drifting] += np.array([0.003, 0.0, 0.0])
    carried = after_one.iloc[0].to_dict()
    after_two = _select(system, make_active_table([executed, carried]))
    assert len(after_two) == 0


def test_central_atom_counts_as_part_of_its_shell(ni_fcc_3vacancies) -> None:
    """The rcut list pyKMC stores holds the central atom, so its own move drops the row."""
    system, central = ni_fcc_3vacancies
    atom = central[2]
    stored = NeighborsList(system, 3.0, _RCUT).get_neighbors("rcut", atom)
    assert atom in stored

    active = make_active_table([_shell_row(system, c) for c in (central[0], atom)])
    system.positions[atom] += np.array([0.0, 0.0, 0.01])

    assert len(_select(system, active)) == 0


def test_shell_across_the_periodic_boundary(ni_fcc_3vacancies) -> None:
    """An atom rewrapped to the other side of the cell has not moved."""
    system, central = ni_fcc_3vacancies
    active = make_active_table(
        [_shell_row(system, c) for c in (central[0], central[2])]
    )
    system.positions[_far_shell_atom(system, central[2])] += system.cell[0]

    assert len(_select(system, active)) == 1


def test_executed_row_is_never_recycled(ni_fcc_3vacancies) -> None:
    """Nothing moved at all: every row survives except the executed one."""
    system, central = ni_fcc_3vacancies
    active = make_active_table([_shell_row(system, c) for c in central])

    recycled = _select(system, active)

    assert recycled["atom_index"].tolist() == [central[1], central[2]]
    assert (
        len(_select(system, make_active_table([_shell_row(system, central[0])]))) == 0
    )


def test_rows_without_a_stored_shell_are_dropped(ni_fcc_3vacancies) -> None:
    """No stored shell, or one that does not match its positions: refine again."""
    system, central = ni_fcc_3vacancies
    bare = make_active_table([row(c) for c in central])
    assert len(_select(system, bare)) == 0

    mismatched = _shell_row(system, central[2])
    mismatched["shell_positions"] = mismatched["shell_positions"][:-1]
    missing = {**_shell_row(system, central[1]), "shell_positions": None}
    active = make_active_table([_shell_row(system, central[0]), mismatched, missing])
    assert len(_select(system, active)) == 0


def test_refinement_stores_the_shell_and_the_table_prunes_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Refinement.execute` -> active table -> `prune_for_recycling`, engine stubbed."""
    monkeypatch.setattr(refinement_module, "PointSetRegistration", _IdentityPSR)
    config = _config()
    config.control.refine_thr = 0.9999  # both rows are refined, so they can be carried
    system = System(
        types=np.array(["Ni"] * len(_MIN)),
        positions=_MIN.copy(),
        cell=_CELL.copy(),
        pbc=np.array([True, True, True]),
        index=np.arange(len(_MIN)),
    )
    atomic_environment = Mock()
    atomic_environment.get_atoms_with_id.return_value = [0, 4]
    refinement = Refinement(
        config,
        Mock(),
        system,
        _NeighborsList(_REFINED_ORDER),
        atomic_environment,
        _Manager(),
    )
    refinement.execute(_reference_events(), _TOTAL_ENERGY)
    table = ActiveEventTable(
        config,
        make_rate_constant(config),
        recycler=ShellDisplacementRecycling(shell_thr=0.005),
    )
    reference_table = SimpleNamespace(
        table=_reference_events()[["idx_ref"]].assign(k_pref=1.0)
    )
    table.add_events(refinement.get_successes_results(), reference_table)

    assert len(table.table) == 2
    for stored in table.table["shell_positions"]:
        np.testing.assert_allclose(stored, _MIN[_REFINED_ORDER])

    # Nothing moves: the row that was not executed is carried, marked recycled.
    table.prune_for_recycling(0, system, system.positions.copy())
    assert table.table["refined"].tolist() == ["RT"]
    np.testing.assert_allclose(table.table.at[0, "shell_positions"], _MIN)

    # One shell atom moves, 0.004 A then 0.010 A from where the row was refined:
    # the row is carried below shell_thr and dropped above it. A lone row is
    # never carried, so the executed row is a copy given another reference.
    for shift, carried in ((0.004, 1), (0.006, 0)):
        table.table = table.table.loc[[0, 0]].reset_index(drop=True)
        table.table.at[0, "num_reference_event"] += 1
        system.positions[2] += np.array([0.0, 0.0, shift])
        table.prune_for_recycling(0, system, system.positions.copy())
        assert len(table.table) == carried


def test_config_and_kmc_wiring() -> None:
    """`style = shell_displacement` builds the strategy with `shell_thr`."""
    section = EventRecyclingConfig(style="shell_displacement")
    assert section.shell_thr == pytest.approx(0.005)
    with pytest.raises(ValidationError):
        EventRecyclingConfig(style="shell_displacement", shell_thr=0.0)

    kmc = KMC(
        SimpleNamespace(
            control=SimpleNamespace(recycle=True, seed=None),
            eventrecycling=EventRecyclingConfig(
                style="shell_displacement", shell_thr=0.002
            ),
        )
    )
    assert isinstance(kmc.recycler, ShellDisplacementRecycling)
    assert kmc.recycler.shell_thr == pytest.approx(0.002)
