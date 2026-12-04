"""The examples ratchet's tolerance arithmetic (``scripts/examples_ratchet.py``).

No run of an example: only the functions that turn pooled runs into a baseline
entry.
"""

import importlib.util
import math
import sys
from fractions import Fraction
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
        (2**53 + 1, 6, 2.0**53 + 2),
        (0.5, 29, 0.5),
        (1e308, -1, 1e308),
        (Fraction(1, 3), 6, 0.333334),
        (Fraction(2**53 + 1, 2), 0, 2.0**52 + 1),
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
        "int_above_2**53",
        "places_past_the_default_context",
        "1e308_to_tens",
        "fraction",
        "fraction_to_units",
    ],
)
def test_ceil_places_rounds_up_to_six_decimals_exactly(
    value: float, places: int, expected: float
) -> None:
    """A value is rounded up at ``places`` decimals, never down; an exact step stays.

    The ratchet rounds at 6 decimals; a negative ``places`` (tens) still rounds
    an integral value up, an int or a Fraction is rounded exactly (one no float
    holds goes to the float above it), and ``places`` past the default decimal context's 28 digits still round.

    Gap: lint runs no code, and the ratchet only uses a tolerance after a run.
    """
    assert ratchet.ceil_places(value, places) == expected


@pytest.mark.parametrize(
    ("value", "places", "refusal"),
    [
        (math.nan, 6, "non-finite"),
        (math.inf, 6, "non-finite"),
        (-math.inf, 6, "non-finite"),
        (1.0, ratchet.MAX_PLACES + 1, "places = 401"),
        (1.7e308, -308, "overflows a float"),
        (int(sys.float_info.max) + 1, 6, "overflows a float"),
    ],
    ids=[
        "nan",
        "inf",
        "minus_inf",
        "places_too_many",
        "overflow",
        "int_past_the_largest_float",
    ],
)
def test_ceil_places_refuses_what_it_cannot_round(
    value: float, places: int, refusal: str
) -> None:
    """A non-finite value, an out-of-range ``places`` or an overflow is refused.

    Gap: lint runs no code, and no run in the baseline has a non-finite counter.
    """
    with pytest.raises(ValueError, match=refusal):
        ratchet.ceil_places(value, places)


@pytest.mark.parametrize(
    ("energies", "outcome"),
    [
        ([0.0, 2e22], 1e22),
        ([0.0, None], "omitted"),
        ([0.0, math.nan], "refused"),
        ([0.0, math.inf], "refused"),
        ([-math.inf, 0.0], "refused"),
        ([math.nan, None], "refused"),
    ],
    ids=[
        "huge_spread",
        "partial_pool",
        "nan",
        "inf",
        "minus_inf",
        "nan_in_a_partial_pool",
    ],
)
def test_measure_tolerances_keeps_omits_or_refuses_a_counter(
    energies: list[float | None], outcome: float | str
) -> None:
    """A counter some runs lack is left out; a non-finite one is refused, even then.

    None is a run without the counter; a huge finite spread is kept.

    Gap: lint runs no code, and no run in the baseline has a non-finite counter
    or lacks a counter.
    """
    results = [{"counters": {} if e is None else {"energy_1": e}} for e in energies]
    if outcome == "refused":
        with pytest.raises(ValueError, match="energy_1: non-finite"):
            ratchet.measure_tolerances(results)
    elif outcome == "omitted":
        assert "energy_1" not in ratchet.measure_tolerances(results)
    else:
        assert ratchet.measure_tolerances(results)["energy_1"]["tolerance"] == outcome


@pytest.mark.parametrize("name", list(ratchet.COUNTERS))
@pytest.mark.parametrize(
    ("values", "tolerance"),
    [
        ([-9107.578576, -9107.578576, -9107.5785772], 2e-6),
        ([1e8 + 1e-7, 1e8 + 2e-7, 1e8 + 3e-7, 1e8 + 1.2e-6], 2e-6),
        ([0] * 9 + [1], 1.0),
        ([1e308, 1e308], 1e-6),
    ],
    ids=[
        "seeded",
        "rounded_centre",
        "one_outlier_in_ten",
        "overflowing_median",
    ],
)
def test_a_measured_tolerance_covers_every_run_it_was_measured_on(
    values: list[float], tolerance: float, name: str
) -> None:
    """Every pooled run passes the baseline entry measured from it, for every counter.

    The seeded case that failed: a 1.2e-6 eV spread was rounded down to 1e-6,
    and seed 3 (-9107.5785772) failed its own entry (-9107.578576 +/- 1e-06).
    The others: a spread measured from the unrounded median while runs are
    checked against the rounded one, a sigma tolerance (3
    standard deviations, 0.95) under the one run of ten that is 1 off, and
    the mean of two equal huge values overflowing to inf. ``tolerance`` is
    energy_1's; every counter's covers the exact spread of an int pool.

    Gap: the ratchet's --update writes the entry without checking its own runs
    against it, and lint runs no code.
    """
    results = [{"counters": {name: v}} for v in values]

    entries = ratchet.measure_tolerances(results)

    entry = entries[name]
    if name == "energy_1":
        assert entry["tolerance"] == tolerance
    if all(isinstance(v, int) for v in values):
        exact = max(abs(Fraction(v) - Fraction(entry["value"])) for v in values)
        assert entry["tolerance"] >= exact
    for result in results:
        assert ratchet.compare_counters(result["counters"], entries) == []


def test_measure_tolerances_refuses_an_integer_counter_above_2_53() -> None:
    """An int counter above 2**53, even past the float range, is refused by name.

    Gap: lint runs no code, and no run in the baseline has such a counter.
    """
    exact = [{"counters": {"nmoved_1": v}} for v in (0, 2**53)]
    assert ratchet.measure_tolerances(exact)["nmoved_1"]["tolerance"] == 2.0**52
    for big in (2**53 + 1, 10**400):
        past = [{"counters": {"nmoved_1": v}} for v in (0, big)]
        with pytest.raises(
            ValueError, match=r"nmoved_1: an integer counter above 2\*\*53"
        ):
            ratchet.measure_tolerances(past)
