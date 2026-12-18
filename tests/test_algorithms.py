"""Tests for the rejection-free KMC selection in pykmc.algorithms."""

import math
import sys

import numpy as np
import pytest

from pykmc.algorithms import rejection_free

RATES = [1.0, 2.0, 3.0]


class _ConstantRng:
    """Stand-in generator whose random() always returns the same value."""

    def __init__(self, value: float) -> None:
        self.value = value

    def random(self) -> float:
        return self.value


def test_zero_draw_gives_finite_delta_t() -> None:
    """An exact 0.0 draw must not raise: u = 1 - 0 = 1 gives delta_t = 0."""
    idx, delta_t, ktot = rejection_free(RATES, rng=_ConstantRng(0.0))
    assert math.isfinite(delta_t)
    assert delta_t >= 0.0
    assert 0 <= idx < len(RATES)
    assert ktot == pytest.approx(sum(RATES))


def test_near_one_draw_gives_finite_positive_delta_t() -> None:
    """The largest float below 1 gives a large but finite, positive delta_t."""
    largest_below_one = math.nextafter(1.0, 0.0)
    idx, delta_t, _ = rejection_free(RATES, rng=_ConstantRng(largest_below_one))
    assert math.isfinite(delta_t)
    assert delta_t > 0.0
    assert 0 <= idx < len(RATES)


def test_typical_draw_gives_positive_delta_t() -> None:
    """Real draws give a valid index and a strictly positive time step."""
    idx, delta_t, ktot = rejection_free(RATES, rng=np.random.default_rng(1234))
    assert math.isfinite(delta_t)
    assert delta_t > 0.0
    assert 0 <= idx < len(RATES)
    assert ktot == pytest.approx(sum(RATES))


def test_same_seed_gives_same_selection() -> None:
    """Two generators with the same seed select the same event and time step."""
    a = rejection_free(RATES, rng=np.random.default_rng(42))
    b = rejection_free(RATES, rng=np.random.default_rng(42))
    assert a == b


class _Draws:
    """A generator stand-in whose ``random()`` returns the given values in order."""

    def __init__(self, *values: float) -> None:
        self._values = iter(values)

    def random(self) -> float:
        return next(self._values)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("draw", [0.0, 0.5])  # event uniform; clock uniform 0.5
@pytest.mark.parametrize(
    "rates", [[0.0], [0.0, 0.0], [1e-314], [sys.float_info.max / 11] * 11]
)
def test_unusable_total_gives_an_infinite_wait(rates: list[float], draw: float) -> None:
    """A zero, overflowed or subnormal total gives an infinite wait without a warning.

    Gap: The examples never reach these totals. An exact 0.0 draw times an
    overflowed total gave NaN, a warning and an index past the last event.
    """
    idx, delta_t, _ = rejection_free(rates, rng=_Draws(draw, 0.5))
    assert delta_t == math.inf
    assert 0 <= idx < len(rates)
