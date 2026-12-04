"""The examples ratchet's tolerance arithmetic (``scripts/examples_ratchet.py``).

No run of an example: only the functions that turn pooled runs into a baseline
entry.
"""

import importlib.util
import math
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "examples_ratchet.py"
_SPEC = importlib.util.spec_from_file_location("_examples_ratchet", _SCRIPT)
ratchet = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ratchet)


@pytest.mark.parametrize(
    ("value", "places", "expected"),
    [
        (1.2e-6, 6, 2e-6),
        (1e-6, 6, 1e-6),
        (0.0, 6, 0.0),
        (0.0104501, 6, 0.010451),
        (1e-4, 6, 1e-4),
        (0.01, 6, 0.01),
        (0.000123, 6, 0.000123),
        (0.1 + 0.2, 6, 0.300001),
        (5e-324, 6, 1e-6),
        (-1.2e-6, 6, -1e-6),
        (-5e-324, 6, 0.0),
        (1e22, 6, 1e22),
        (1e308, 6, 1e308),
        (11.0, -1, 20.0),
    ],
    ids=[
        "above_a_step",
        "exact_step",
        "zero",
        "between_steps",
        "1e-4",
        "0.01",
        "scaled_binary_overshoots",
        "float_noise",
        "subnormal",
        "negative",
        "negative_subnormal",
        "1e22",
        "1e308",
        "integer_to_tens",
    ],
)
def test_ceil_places_rounds_up_to_six_decimals_exactly(
    value: float, places: int, expected: float
) -> None:
    """A value is rounded up at ``places`` decimals, never down; an exact step stays.

    The ratchet rounds at 6 decimals; a negative ``places`` (tens) still rounds
    an integral value up.

    Gap: lint runs no code, and the ratchet only uses a tolerance after a run.
    """
    assert ratchet.ceil_places(value, places) == expected


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_ceil_places_refuses_a_non_finite_value(value: float) -> None:
    """A non-finite tolerance is refused, not rounded.

    Gap: lint runs no code, and no run in the baseline has a non-finite counter.
    """
    with pytest.raises(ValueError, match="non-finite"):
        ratchet.ceil_places(value)


@pytest.mark.parametrize(
    ("energies", "outcome"),
    [
        ([0.0, 2e22], 1e22),
        ([0.0, math.nan], None),
        ([0.0, math.inf], None),
        ([-math.inf, 0.0], None),
        ([math.nan, None], None),
    ],
    ids=["huge_spread", "nan", "inf", "minus_inf", "nan_in_a_partial_pool"],
)
def test_measure_tolerances_refuses_non_finite_runs(
    energies: list[float | None], outcome: float | None
) -> None:
    """A non-finite counter in a pool is refused, even in a partial pool.

    None is a run without the counter; a huge finite spread is kept.

    Gap: lint runs no code, and no run in the baseline has a non-finite counter.
    """
    results = [{"counters": {} if e is None else {"energy_1": e}} for e in energies]
    if outcome is None:
        with pytest.raises(ValueError, match="energy_1: non-finite"):
            ratchet.measure_tolerances(results)
        return
    assert ratchet.measure_tolerances(results)["energy_1"]["tolerance"] == outcome


def test_a_measured_tolerance_covers_every_run_it_was_measured_on() -> None:
    """Every pooled run is within the energy tolerance measured from the pool.

    The seeded case that failed: a 1.2e-6 eV spread was rounded down to 1e-6,
    and seed 3 (-9107.5785772) failed its own entry (-9107.578576 +/- 1e-06).

    Gap: the ratchet's --update writes the entry without checking its own runs
    against it, and lint runs no code.
    """
    energies = [-9107.578576, -9107.578576, -9107.5785772]
    results = [{"counters": {"energy_1": e}} for e in energies]

    entry = ratchet.measure_tolerances(results)["energy_1"]

    assert entry["tolerance"] == 2e-6
    for energy in energies:
        assert abs(energy - entry["value"]) <= entry["tolerance"]
