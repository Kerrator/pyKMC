"""Tests for the RT recycled-event marker in the ``refined`` column.

Rows carried over between KMC steps by a recycler are prefixed with 'R'
('T' -> 'RT') so the events log distinguishes recycled events from freshly
refined ones; unrefined rows are not carried. The marker is applied in
``ActiveEventTable.prune_for_recycling`` -- strategy-agnostic -- and is
idempotent for rows recycled over multiple steps.
"""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pykmc.event_table import ActiveEventTable

from .conftest import row


def _table_with_rows(rows: list[dict], recycler: Mock) -> ActiveEventTable:
    return ActiveEventTable(
        Mock(),
        event_dataframe=pd.DataFrame(rows),
        recycler=recycler,
        rate_constant=Mock(),
    )


@pytest.mark.parametrize(
    ("pairs", "refined", "selected", "carried"),
    [
        ([(0, 0), (1, 0)], ["T", "F"], [0, 1], [(0, 0)]),
        # Two symmetric copies of one (atom, reference) pair: a copy that is a
        # cache hit, or that the recycler drops, takes its sibling with it. The
        # same atom's other reference is another pair and stays, and a pair
        # that keeps both copies is carried.
        ([(0, 0), (0, 0)], ["T", "C"], [0, 1], []),
        ([(0, 0), (0, 0), (0, 1)], ["T", "T", "T"], [0, 2], [(0, 1)]),
        ([(0, 0), (0, 0)], ["T", "T"], [0, 1], [(0, 0), (0, 0)]),
    ],
    ids=[
        "unrefined_row",
        "cache_hit_copy_of_pair",
        "dropped_copy_of_pair",
        "intact_pair",
    ],
)
def test_recycled_rows_get_r_prefix(
    pairs: list[tuple[int, int]],
    refined: list[str],
    selected: list[int],
    carried: list[tuple[int, int]],
) -> None:
    """A refined row surviving the recycler's filter is marked RT; an unrefined one is dropped.

    A pair that loses a row in the prune is dropped whole, because the next step
    skips refining every copy of a carried pair.
    """
    rows = [row(atom) for atom, _ in pairs]
    for r, (_, reference), flag in zip(rows, pairs, refined, strict=True):
        r["num_reference_event"] = reference
        r["refined"] = flag
    survivors = pd.DataFrame([rows[i] for i in selected])

    recycler = Mock()
    recycler.select_recyclable.return_value = survivors

    table = _table_with_rows(rows, recycler)
    table.prune_for_recycling(0, Mock(), np.zeros((len(rows), 3)))

    kept = zip(
        table.table["atom_index"], table.table["num_reference_event"], strict=True
    )
    assert list(kept) == carried
    assert list(table.table["refined"]) == ["RT"] * len(carried)


def test_marker_is_idempotent_across_steps() -> None:
    """A row recycled a second time stays RT, never RRT."""
    rows = [row(0)]
    rows[0]["refined"] = "RT"
    survivors = pd.DataFrame(rows)

    recycler = Mock()
    recycler.select_recyclable.return_value = survivors

    table = _table_with_rows(rows, recycler)
    table.prune_for_recycling(0, Mock(), np.zeros((1, 3)))

    assert list(table.table["refined"]) == ["RT"]
