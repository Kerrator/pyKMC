"""Basin detection, the basin explorer and the event log read an event's own stored reverse."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pykmc.basins.detection import DetectorThreshold
from pykmc.basins.exploration import BasinGenericEventExplorer
from pykmc.info_simulation import info_active_events


def _ref(idx: int, start: str, end: str, barrier: float, backward: int) -> dict:
    """A reference row with the columns the three readers consume."""
    k = 10.0 * np.exp(-barrier / 0.0259)
    return dict(idx_ref=idx, event_id=start, id_final=end, idx_backward=backward,
                energy_barrier=barrier, k=k, dra=1.0, sym_matrix=[np.eye(3)])  # fmt: skip


# rows, forward idx_ref, threshold, the reverse barrier the readers report (None: not known)
CASES = {
    "own reverse below the threshold": ([_ref(0, "A", "B", 0.20, 1), _ref(1, "B", "A", 0.30, 0)], 0, 0.5, 0.30),
    "another exit from the end state is not the reverse": (
        [_ref(0, "A", "B", 0.60, 1), _ref(1, "B", "A", 0.90, 0), _ref(2, "B", "C", 0.20, 3)],
        0, 0.7, 0.90,
    ),
    "link to an event that ends elsewhere": (
        [_ref(0, "A", "X", 0.30, 0), _ref(2, "A", "B", 0.40, 3),
         _ref(3, "B", "A", 0.01, 2), _ref(6, "C", "A", 0.02, 2)],
        6, 0.35, None,
    ),
    "relinked after a deletion, no event starts at the end state": (
        [_ref(2, "A", "B", 0.40, 6), _ref(6, "C", "A", 0.02, 2)], 2, 0.5, None,
    ),
    "self-link between different labels": (
        [_ref(0, "A", "B", 0.30, 0), _ref(1, "B", "A", 0.20, 1)], 0, 0.5, None,
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", list(CASES))
def test_readers_use_only_a_stored_reverse_with_swapped_labels(case: str) -> None:
    """A stored reverse counts only if it starts where the event ends and ends where it starts.

    A basin starts if both barriers are low. Without such a reverse there is no basin and no
    exception, the explorer and the event log write NaN, and the detector counts the refusal.

    Gap: no shipped example or ratchet entry runs basins, and the ratchet does not
    read the backward columns of pykmc.events.
    """
    rows, forward_idx, thr, reverse = CASES[case]
    frame = pd.DataFrame(rows)
    forward = frame[frame["idx_ref"] == forward_idx].iloc[0]
    executed = pd.Series({"num_reference_event": forward_idx, "energy_barrier": forward["energy_barrier"]})  # fmt: skip
    detector = DetectorThreshold()
    assert detector.detect(forward, frame, thr) is (starts := reverse is not None and reverse < thr)  # fmt: skip
    assert detector.detect(executed, frame, thr, True) is starts
    assert detector.reverse_not_known == (0 if reverse is not None else 2)

    subset = frame[frame["idx_ref"] == forward_idx]
    explorer = BasinGenericEventExplorer(
        SimpleNamespace(basin=SimpleNamespace(energy_thr=thr, explore_atoms=None)),
        SimpleNamespace(table=frame, has_id_subset_table=lambda ids: subset),
    )
    environment = SimpleNamespace(atomic_environment_list=[forward["event_id"]], get_atoms_with_id=lambda t: [0])  # fmt: skip
    explorer.explore(SimpleNamespace(environment=environment))
    edge = explorer.get_connectivity_table().iloc[0]
    active = pd.DataFrame([{**forward.to_dict(), "atom_index": 0, "num_reference_event": forward_idx, "refined": "T"}])  # fmt: skip
    logged = info_active_events(np.array(["Fe"]), SimpleNamespace(table=frame), SimpleNamespace(table=active))  # fmt: skip

    for value in (edge["dE_backward"], logged.dE_backward[0]):
        assert np.isnan(value) if reverse is None else value == pytest.approx(reverse)
