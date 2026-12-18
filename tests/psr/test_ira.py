"""Tests for the IRA point set registration strategy."""

from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import pytest

from pykmc import Config, NeighborsList, System
from pykmc.event_table import ReferenceEventTable
from pykmc.psr.result import PSRError
from pykmc.psr.strategies.ira import IRAStrategy
from pykmc.refinement import Refinement
from pykmc.result import EventSearchOutput
from pykmc.utils import geometry
from ..conftest import make_rate_constant


@dataclass
class IRAConfigStub:
    kmax_factor: float = 1.8


def make_strategy(kmax_factor: float = 1.8) -> IRAStrategy:
    return IRAStrategy(IRAConfigStub(kmax_factor=kmax_factor))


def test_identical_point_sets_match_with_zero_score() -> None:
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 1.7, 0.0], [0.2, 0.1, 2.1]]
    )
    typ = ["X"] * 4

    result = make_strategy().match(4, typ, coords.copy(), 4, typ, coords.copy())

    assert result.is_ok()
    out = result.ok_value()
    assert out.matching_score == pytest.approx(0.0, abs=1e-8)
    np.testing.assert_allclose(out.permutation_matrix, np.arange(4))


def test_recovers_known_rotation_translation_and_permutation() -> None:
    # coords2 = permutation(rotation(coords1) + translation) -- a rotated,
    # translated, relabeled copy of coords1.
    rng = np.random.default_rng(0)
    coords1 = rng.uniform(-2.0, 2.0, size=(6, 3))
    typ1 = ["X"] * 6

    theta = np.pi / 3
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    translation = np.array([1.5, -0.7, 0.3])
    permutation = np.array([3, 0, 4, 1, 5, 2])

    coords2 = (coords1 @ rotation.T + translation)[permutation]
    typ2 = ["X"] * 6

    result = make_strategy().match(6, typ1, coords1.copy(), 6, typ2, coords2.copy())

    assert result.is_ok()
    out = result.ok_value()
    assert out.matching_score == pytest.approx(0.0, abs=1e-6)

    # The transformation found maps the *second* point set onto the first
    # (i.e. coords2 -- transform --> coords1), not the other way around: this
    # is the convention basin.py/refinement.py rely on when moving the
    # reference event's stored positions onto the real system.
    recovered = geometry.transform_positions(
        coords2, out.rotation_matrix, out.translation_matrix, out.permutation_matrix
    )
    np.testing.assert_allclose(recovered, coords1, atol=1e-6)


def test_recovers_transformation_with_central_atom_candidates() -> None:
    # Same setup as above, but impose the central atom of each point set:
    # atom 0 of coords1 ends up at index 1 of coords2 after the permutation.
    rng = np.random.default_rng(0)
    coords1 = rng.uniform(-2.0, 2.0, size=(6, 3))
    typ = ["X"] * 6

    theta = np.pi / 3
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    translation = np.array([1.5, -0.7, 0.3])
    permutation = np.array([3, 0, 4, 1, 5, 2])

    coords2 = (coords1 @ rotation.T + translation)[permutation]

    result = make_strategy().match(
        6, typ, coords1.copy(), 6, typ, coords2.copy(), candidate1=0, candidate2=1
    )

    assert result.is_ok()
    out = result.ok_value()
    assert out.matching_score == pytest.approx(0.0, abs=1e-6)
    recovered = geometry.transform_positions(
        coords2, out.rotation_matrix, out.translation_matrix, out.permutation_matrix
    )
    np.testing.assert_allclose(recovered, coords1, atol=1e-6)


def test_no_atoms_returns_no_match_found_error() -> None:
    empty = np.zeros((0, 3))

    result = make_strategy().match(0, [], empty, 0, [], empty.copy())

    assert not result.is_ok()
    assert result.err_value().type is PSRError.NO_MATCH_FOUND


def test_backward_row_refines_across_a_half_cell_tie(
    config_system_single_type: Config,
) -> None:
    """IRA must accept a catalogued backward event after translating the cell.

    Gap: the example cutoffs exclude neighbours at half the box length.
    In the catalogue, the neighbour at x=9 is +5 Å from the backward
    centre at x=4. Translating both atoms by 2 Å puts the neighbour at x=1
    and the centre at x=6. Choosing -5 Å then changes the point cloud.
    """
    config = config_system_single_type
    config.atomicenvironment.rnei = 1.5
    config.atomicenvironment.rcut = 5.0
    cell = np.eye(3) * 10
    final = np.array(
        [
            [4, 6, 5],
            [9, 6, 5],
            [5, 6, 5],
            [4.3, 7.2, 5.1],
            [4.4, 6.3, 6.65],
            [3.3, 5.4, 5.9],
        ]
    )
    types = np.array(["Fe"] * len(final))
    initial = final.copy()
    initial[0] = [5, 5, 5]
    saddle = (initial + final) / 2
    event = EventSearchOutput(
        central_atom_index=0,
        move1_atom_index=0,
        move2_atom_index=0,
        types=types,
        cell=cell,
        min1_positions=initial,
        saddle_positions=saddle,
        min2_positions=final,
        dE_forward=0.55,
        dE_backward=0.45,
    )
    catalogue = ReferenceEventTable(config, make_rate_constant(config))
    catalogue.add_events([event])
    forward = catalogue.table.iloc[0]
    backward = catalogue.table.set_index("idx_ref", drop=False).loc[
        forward.idx_backward
    ]
    assert backward.idx_ref != forward.idx_ref

    shift = np.array([2, 0, 0])
    system = System(types=types, positions=(final + shift) % 10, cell=cell, pbc=True)
    neighbors = NeighborsList(
        system, config.atomicenvironment.rnei, config.atomicenvironment.rcut
    )
    manager = Mock()
    refinement = Refinement(config, None, system, neighbors, None, manager)
    refinement.refine_single(0, backward, 0.0, {}, 1.0)

    manager.partn_refine.assert_called_once()
    np.testing.assert_allclose(
        manager.partn_refine.call_args.kwargs["positions"], (saddle + shift) % 10
    )
