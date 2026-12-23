"""Check search rules with a stand-in pARTn handle."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pykmc.result import Err, EventSearchOutput, Ok
from pykmc.search_rules import (
    SearchEndpoints,
    add_search_details,
    lammps_box,
    map_to_full_system,
    orient_mode,
    partn_search_details,
    search_result,
)

CELL = np.diag([10.0, 10.0, 10.0])
PBC = np.array([True, True, True])


def _output() -> EventSearchOutput:
    positions = np.zeros((3, 3))
    return EventSearchOutput(
        0, positions, positions + 0.1, positions + 0.2, 0.5, 0.3, 1, 2
    )


def _result(delr1: float, delr2: float, error: tuple = (0, "")) -> object:
    start = np.zeros((3, 3))
    return search_result(
        central_atom_index=2,
        error=error,
        read_distances=lambda: (delr1, delr2),
        read_endpoints=lambda: SearchEndpoints(
            e_min1=-10.0,
            e_saddle=-9.4,
            e_min2=-9.8,
            min1_positions=start,
            saddle_positions=start + 0.1,
            min2_positions=start + 0.2,
            move1_atom_index=1,
            move2_atom_index=2,
        ),
        delr_threshold=0.5,
    )


# ------------------------------------------------------------ result fields


def test_search_result_orients_the_energies() -> None:
    """Search result orients the energies."""
    plain = _result(0.01, 2.0).ok_value()
    swapped = _result(2.0, 0.01).ok_value()

    assert (plain.e_initial, plain.e_saddle, plain.e_final) == (-10.0, -9.4, -9.8)
    assert (swapped.e_initial, swapped.e_saddle, swapped.e_final) == (-9.8, -9.4, -10.0)
    assert swapped.dE_forward == pytest.approx(swapped.e_saddle - swapped.e_initial)
    assert plain.backend is None and plain.mode is None


# ------------------------------------------------------- add_search_details


def test_details_on_an_event_skip_none_and_refuse_an_unknown_name() -> None:
    """On an event, a None detail leaves the value set before it, and an unknown name raises `AttributeError`.

    Gap: the records test cannot tell a skipped None from an unset field, and no
    backend in the ratchet misspells a detail.
    """
    result = add_search_details(_result(0.01, 2.0), curvature=-2.0)
    add_search_details(result, curvature=None, seed=5)

    assert (result.ok_value().curvature, result.ok_value().seed) == (-2.0, 5)
    with pytest.raises(AttributeError):
        add_search_details(result, nonsense=1)


@pytest.mark.parametrize(
    ("delr", "error", "details", "variables"),
    [
        # The backend's message is the reason; the mode and None values go.
        (
            (0.01, 2.0),
            (1, "max_iterations"),
            {
                "backend": "dimer",
                "seed": 7,
                "force_calls": 40,
                "force_calls_endpoints": 0,
                "mode": np.ones((3, 3)),
                "e_saddle": None,
            },
            {
                "failure_reason": "max_iterations",
                "backend": "dimer",
                "seed": 7,
                "force_calls": 40,
                "force_calls_endpoints": 0,
            },
        ),
        # Both minima away from the start: the distances stay, with a reason.
        (
            (1.2, 2.4),
            (0, ""),
            {"backend": "dimer", "e_saddle": -9.4},
            {
                "delr1": 1.2,
                "delr2": 2.4,
                "failure_reason": "minima_not_matching_positions",
                "backend": "dimer",
                "e_saddle": -9.4,
            },
        ),
        # An empty backend message still gives a reason.
        (
            (0.0, 0.0),
            (-1, ""),
            {"backend": "partn"},
            {"failure_reason": "no_event_found", "backend": "partn"},
        ),
        # Before any detail is added, the error holds only the backend's.
        ((0.01, 2.0), (-10, "boom"), {}, None),
    ],
)
def test_a_failed_search_carries_its_details_on_the_error(
    delr: tuple, error: tuple, details: dict, variables: dict | None
) -> None:
    """A failed search carries its details on the error."""
    result = _result(*delr, error=error)
    if details:
        result = add_search_details(result, **details)

    assert isinstance(result, Err)
    assert result.err_value().variables == variables
    if error[0]:
        assert result.err_value().details == error


# --------------------------------------------------------------- orient_mode


def test_orient_mode_uses_the_minimum_image_and_normalises() -> None:
    """Orient mode uses the minimum image and normalises."""
    # Atom 0 hops +0.2 A in x across the boundary (9.9 -> 0.1); the raw
    # difference, -9.8 A, would point the other way.
    initial = np.array([[9.9, 5.0, 5.0], [5.0, 5.0, 5.0]])
    saddle = np.array([[0.1, 5.0, 5.0], [5.0, 5.0, 5.0]])
    mode = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    assert np.allclose(orient_mode(mode, initial, saddle, CELL, PBC), mode / 2)
    assert np.allclose(orient_mode(-mode, initial, saddle, CELL, PBC), mode / 2)
    no_pbc = np.array([False, True, True])
    assert np.allclose(orient_mode(mode, initial, saddle, CELL, no_pbc), -mode / 2)
    assert np.array_equal(
        orient_mode(np.zeros((2, 3)), initial, saddle, CELL, PBC), np.zeros((2, 3))
    )


# --------------------------------------------------------------------- pARTn


class FakeArtn:
    """A pARTn handle after a search."""

    def __init__(self, values: dict) -> None:
        self.values = values

    def extract(self, name: str) -> object:
        """Return a value as pypARTn would."""
        return self.values[name]


# pARTn's sentinel for a count it never set (-NAN_INT).
UNSET = -2147483647


def _artn(
    has_sad: bool = True,
    last_step: int = 75,
    swapped: bool = False,
    stepped: bool = True,
) -> FakeArtn:
    """Return pARTn's state after a search: saddle at step 41, last call at ``last_step``.

    Two active-volume atoms (full-system atoms 3 and 1); atom 3 hops +0.3 A in
    x across the boundary. pARTn's eigenvector points the other way.
    """
    min1 = np.array([[9.9, 5.0, 5.0], [2.0, 2.0, 2.0]])
    saddle = np.array([[0.2, 5.0, 5.0], [2.0, 2.0, 2.0]])
    min2 = np.array([[0.6, 5.0, 5.0], [2.0, 2.0, 2.0]])
    if swapped:
        min1, min2 = min2, min1
    return FakeArtn(
        {
            "nevalf": np.int32(last_step if stepped else -1),
            "has_sad": has_sad,
            "nevalf_sad": np.int32(41) if has_sad else UNSET,
            "etot_sad": np.float64(-9.4),
            "eigval_sad": np.float64(-2.5),
            "delr_min1": 2.0 if swapped else 0.01,
            "delr_min2": 0.01 if swapped else 2.0,
            "tau_min1": min1,
            "tau_min2": min2,
            "tau_sad": saddle,
            "eigen_sad": np.array([[-0.6, 0.0, 0.0], [0.0, 0.0, -0.8]]),
        }
    )


def _to_full(array: np.ndarray) -> np.ndarray:
    return map_to_full_system(array, np.array([3, 1]), np.zeros((5, 3)))


SADDLE = {"e_saddle": -9.4, "curvature": -2.5, "force_calls": 42}


@pytest.mark.parametrize(
    ("state", "accepted", "zseed", "details"),
    [
        # Accepted: 41 + 1 calls up to the saddle, 75 - 41 after it.
        ({}, True, 12345, {"seed": 12345, **SADDLE, "force_calls_endpoints": 34}),
        (
            {"swapped": True},
            True,
            12345,
            {"seed": 12345, **SADDLE, "force_calls_endpoints": 34},
        ),
        # zseed 0 reseeds at random: no seed to report.
        ({}, True, 0, {"seed": None, **SADDLE, "force_calls_endpoints": 34}),
        # A failure before a saddle: every call counts to the failure.
        (
            {"has_sad": False, "last_step": 299},
            False,
            0,
            {"seed": None, "force_calls": 300, "force_calls_endpoints": 0},
        ),
        # No step taken: no count.
        ({"has_sad": False, "stepped": False}, False, 7, {"seed": 7}),
        # A failure after the saddle: both parts count, and there is no mode.
        (
            {"last_step": 50},
            False,
            0,
            {"seed": None, **SADDLE, "force_calls_endpoints": 9},
        ),
    ],
)
def test_partn_details_of_an_accepted_search(
    state: dict, accepted: bool, zseed: int, details: dict
) -> None:
    """pARTn details of an accepted or failed search: the seed, the force calls up to the saddle (or failure) and after it, and the mode of an accepted one only."""
    got = partn_search_details(_artn(**state), accepted, zseed, CELL, PBC, _to_full)

    mode = got.pop("mode", None)
    assert got == {"backend": "partn", **details}
    assert all(type(v) in (str, int, float) for v in got.values() if v is not None)
    if not accepted:
        assert mode is None
        return
    # Oriented from the initial minimum (the closer one, pARTn's second when
    # swapped) to the saddle: +x for atom 3, through the boundary. Measured
    # from the other minimum it would be -x. Mapped to the full system.
    want = np.zeros((5, 3))
    want[3] = [0.6, 0.0, 0.0]
    want[1] = [0.0, 0.0, 0.8]
    assert np.allclose(mode, want)


def test_lammps_box_puts_the_tilts_in_place() -> None:
    """Lammps box puts the tilts in place."""
    box = lammps_box(
        np.array([1.0, 2.0, 3.0]), np.array([5.0, 7.0, 9.0]), 0.1, 0.2, 0.3
    )

    assert np.array_equal(box, [[4.0, 0.0, 0.0], [0.1, 5.0, 0.0], [0.3, 0.2, 6.0]])


def test_rules_import_without_lammps_or_partn() -> None:
    """``pykmc.search_rules`` imports with ``lammps`` and ``pypARTn`` unavailable.

    Gap: the Mac and Linux venvs have both, so a stray import fails nothing else.
    """
    code = (
        "import sys; sys.modules['lammps'] = None; sys.modules['pypARTn'] = None; "
        "import pykmc.search_rules"
    )
    subprocess.run(
        [sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1]
    )


def _searches() -> tuple[list[int], list]:
    mode = np.zeros((5, 3))
    mode[3] = [0.123456789, -0.5, 0.0]
    mode[2] = [0.0, 0.2, 0.0]
    # Just above and just below 1 % of the longest, then numerical noise.
    mode[0] = [0.0, 0.0, 0.006]
    mode[4] = [0.005, 0.0, 0.0]
    mode[1] = [0.0, 0.0, 1e-7]
    ok = add_search_details(
        _result(0.01, 2.0),
        backend="dimer",
        seed=np.int64(7),
        e_saddle=np.float64(-9.4),
        curvature=np.float64(-2.0),
        force_calls=np.int64(100),
        force_calls_endpoints=50,
        mode=mode,
    )
    failed = add_search_details(
        _result(0.0, 0.0, error=(1, "max_iterations")),
        backend="dimer",
        seed=8,
        force_calls=40,
        force_calls_endpoints=0,
    )
    rejected = add_search_details(
        _result(1.2, 2.4),
        backend="dimer",
        seed=9,
        e_saddle=-9.1,
        curvature=-1.0,
        force_calls=90,
        force_calls_endpoints=60,
        mode=mode,
    )
    bare = Ok(_output())
    return [4, 0, 2, 1], [ok, failed, rejected, bare]
