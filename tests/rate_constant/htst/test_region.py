"""Tests for the Hessian region builder."""

import numpy as np
from ase.geometry import find_mic

from pykmc.rate_constant.strategies._htst.region import build_region, frozen_overlap

from ._helpers import VacancyHop


def test_region_is_centred_on_the_saddle_mover() -> None:
    """The saddle defines the core and shell even when the mover changes sites."""
    hop = VacancyHop(4)
    saddle, mover = hop.saddle, hop.mover
    region = build_region(saddle, hop.cell, mover, 4.0, 6.0)

    distances = find_mic(saddle - saddle[mover], hop.cell, pbc=True)[1]
    displaced = region.present[region.displaced]
    np.testing.assert_array_equal(region.present, np.flatnonzero(distances <= 6.0))
    np.testing.assert_array_equal(displaced, np.flatnonzero(distances <= 4.0))
    assert 0 < displaced.size < region.present.size < len(saddle)
    assert region.n_zero_modes == 0
    for minimum in (hop.min1, hop.min2):
        distances = find_mic(saddle - minimum[mover], hop.cell, pbc=True)[1]
        assert not np.array_equal(displaced, np.flatnonzero(distances <= 4.0))


def test_region_covering_the_system_has_three_zero_modes() -> None:
    """Displacing every atom leaves three translational modes."""
    hop = VacancyHop(4)
    region = build_region(hop.saddle, hop.cell, hop.mover, 100.0, 120.0)

    ids = np.arange(len(hop.saddle))
    np.testing.assert_array_equal(region.present, ids)
    np.testing.assert_array_equal(region.displaced, ids)
    assert region.n_zero_modes == 3


def test_frozen_overlap_ignores_shell_atoms() -> None:
    """Only user-frozen atoms in the moving core count as overlap."""
    hop = VacancyHop(4)
    region = build_region(hop.saddle, hop.cell, hop.mover, 4.0, 6.0)
    displaced_ids = region.present[region.displaced]
    shell_ids = np.setdiff1d(region.present, displaced_ids)

    assert frozen_overlap(region, shell_ids[:3]) == 0
    assert frozen_overlap(region, np.array([shell_ids[0], displaced_ids[0]])) == 1
    assert frozen_overlap(region, np.array([], dtype=int)) == 0
