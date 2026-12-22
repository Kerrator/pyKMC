"""Guarded whole-defect searches on the analytic curved valley."""

import numpy as np
import pytest

from pykmc.engine.defect_forces import DefectForces
from pykmc.region.defect_volume import build_defect_volumes
from tests.test_dimer import NO_PBC, VALLEY_BARRIER, curved_valley, valley_start
from tests.test_py_artn import PUSH, VALLEY_SEED
from tests.test_py_artn_refine import OPTIONS


def valley(full: bool = False) -> DefectForces:
    """Shuffle global IDs and give the frozen core, shell and exterior nonzero energy."""
    x = valley_start(8)[[6, 0, 4, 1, 2, 3, 5, 7]]
    x[[2, 6, 0], 1] += [0.2, 0.1, 0.35]
    cell = np.eye(3) * 25
    selection = build_defect_volumes(
        x,
        cell,
        NO_PBC,
        [1, 5],
        radius=3.1,
        margin=2.1,
        cutoff=1.0,
        component_radius=3.0,
        frozen=[2],
    ).groups[0]
    ids = np.arange(len(x)) if full else selection.atom_map
    return DefectForces(
        selection, x, cell, NO_PBC, 1, ids, np.ones(len(ids)), curved_valley
    )


@pytest.mark.parametrize("full", [False, True])
def test_search_and_refinement_preserve_global_rows_and_barrier(full: bool) -> None:
    """The same masked saddle and both minima survive either fixed background.

    Gap: lint and the ratchet do not exercise a merged volume with a frozen
    core atom and an energy offset from a cropped-out atom.
    """
    forces = valley(full)
    start = forces.positions
    saddle = start.copy()
    saddle[1] = 0.0
    result = forces.search(VALLEY_SEED, PUSH)
    assert result.success and result.seed == VALLEY_SEED
    assert result.e_saddle is not None and result.e_start is not None
    assert result.mode is not None and result.saddle_positions is not None
    assert result.min1_positions is not None and result.min2_positions is not None
    assert result.e_saddle - result.e_start == pytest.approx(VALLEY_BARRIER, abs=0.005)
    np.testing.assert_allclose(result.saddle_positions, saddle, atol=0.005)
    assert result.mode[1, 0] < -0.999
    np.testing.assert_allclose(result.mode[[0, 2, 6, 7]], 0.0, atol=1e-6)
    left, right = sorted(
        (result.min1_positions, result.min2_positions), key=lambda x: x[1, 0]
    )
    other = start.copy()
    other[1, 0] = -1.0
    np.testing.assert_allclose(left, other, atol=0.005)
    np.testing.assert_allclose(right, start, atol=0.005)

    # The mapped generic saddle can include displaced rows held in this state.
    idx = [1, 2, 6, 7]
    mapped = saddle[idx]
    mapped[0] += [0.02, 0.006, 0.0]
    mapped[1:] += 0.5
    refined = valley(full).refine((idx, mapped), [7], 0.2, "1e-6 1e-8 10 10", OPTIONS)
    assert refined.success and refined.saddle_positions is not None
    assert refined.barrier == pytest.approx(VALLEY_BARRIER, abs=0.005)
    np.testing.assert_allclose(refined.saddle_positions, saddle, atol=0.005)


def test_guard_rejects_search_and_prerelaxation_before_force_evaluation() -> None:
    """A probe outside the original union has no force or accepted saddle.

    Gap: lint and the ratchet cannot see an unguarded probe inside an
    unsuccessful search or a pre-relaxation.
    """
    forces = valley()

    def bounded(x: np.ndarray) -> tuple[float, np.ndarray]:
        assert np.max(x[:, 0]) <= 6.2
        return curved_valley(x)

    forces.evaluate = bounded
    push = np.zeros_like(forces.positions)
    push[1, 0] = 1.0
    search = forces.search(
        VALLEY_SEED, {**PUSH, "initial_push": push, "push_step_size": 12.0}
    )
    assert not search.success and search.reason == "left_active_volume"
    assert search.saddle_positions is None
    refine = forces.refine(
        ([1], np.array([[7.0, 0.5, 0.0]])), [7], 0.2, "1e-6 1e-8 10 10", OPTIONS
    )
    assert not refine.success and refine.reason == "left_active_volume"
    assert refine.saddle_positions is None
