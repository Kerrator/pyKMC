"""Directional selection strategy, driven with stub reconstructions.

``select_direction`` takes the reconstruction and the draw as callables, so
these tests need no engine, refinement or KMC instance. The draw is the
ordinary rejection-free sampler with fixed uniforms.
"""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pykmc import System
from pykmc.algorithms import rejection_free
from pykmc.config import Config, ReconstructionConfig
from pykmc.direction_selection import DirectionInputs, select_direction
from pykmc.result import Err, ErrorInfo, ErrorType, Ok, ReconstructionOutput

_CELL = np.diag([10.0, 10.0, 10.0])
_SOURCE = np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0], [5.0, 5.0, 5.0]])
_ENERGY = -5.0
_BARRIER = 0.5
_LIMITS = ReconstructionConfig(preselect_directions=True, saddle_disp_thr=0.0)
_UNIFORMS = (0.5, 0.25)  # event, then clock


def _system(cell: np.ndarray = _CELL) -> System:
    return System(
        types=np.array(["Cu"] * 3),
        positions=_SOURCE.copy(),
        cell=cell.copy(),
        pbc=np.array([True, True, True]),
        index=np.arange(3),
    )


def _path(hop: float, drop: float = 0.1) -> Ok[ReconstructionOutput]:
    """Atom 1 hops by ``hop`` along y to a product ``drop`` below the saddle."""
    saddle = _SOURCE.copy()
    saddle[1, 1] += hop / 2
    product = _SOURCE.copy()
    product[1, 1] += hop
    return Ok(
        ReconstructionOutput(
            min1_positions=_SOURCE.copy(),
            saddle_positions=saddle,
            min2_positions=product,
            min2_etot=_ENERGY + _BARRIER - drop,
            min1_etot=_ENERGY,
        )
    )


def _rows(k: list[float], refs: list[int] | None = None) -> pd.DataFrame:
    n = len(k)
    return pd.DataFrame(
        {
            "atom_index": [1] * n,
            "num_reference_event": refs if refs is not None else list(range(n)),
            "refined": ["T"] * n,
            "k": k,
            "k_pref": [10.0] * n,
            "energy_barrier": [_BARRIER] * n,
        }
    )


def _select(
    monkeypatch: pytest.MonkeyPatch,
    rows: pd.DataFrame,
    paths: dict,
    **kwargs: object,
) -> tuple[tuple, pd.DataFrame]:
    """Run the strategy with the ordinary sampler; return the decision and table."""
    uniforms = iter(_UNIFORMS)
    monkeypatch.setattr("pykmc.algorithms.random.random", uniforms.__next__)
    table = SimpleNamespace(table=rows)
    options: dict = dict(
        reconstruct=lambda i, active: paths[i],
        select=lambda active: rejection_free(active.table["k"].to_numpy()),
        system=_system(),
        energy=_ENERGY,
        limits=_LIMITS,
        log=lambda message: None,
    )
    options.update(kwargs)
    return select_direction(table, DirectionInputs(**options)), table.table


def test_off_by_default(config_Cu: Config) -> None:
    """Without the opt-in, a run keeps its outer cutoff, recycling and cache.

    Gap: An enabled default would refuse these runs at startup or refine
    every slow placement.
    """
    data = config_Cu.model_dump(exclude_unset=True)
    data["eventrecycling"] = {"style": "displacement"}
    data["control"] = {**data.get("control", {}), "recycle": True}
    data["eventcache"] = {"enabled": True}
    config = Config.model_validate(data)
    assert not config.reconstruction.preselect_directions
    assert config.reconstruction.saddle_disp_thr > 0


def test_one_rate_per_directed_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Copies of a path count once, and each path keeps its own reverse barrier.

    Gap: Duplicate placements of one path doubled its weight in the draw and
    the clock, and the examples cannot tell which copy was kept.
    """
    # References 5 and 4 are copies of one path; 6 lands elsewhere.
    rows = _rows([1.0, 2.0, 1.0], refs=[5, 6, 4])
    paths = {0: _path(1.0), 1: _path(-1.0, drop=0.3), 2: _path(1.0)}

    (chosen, dt, total, idx, refs, envs), table = _select(monkeypatch, rows, paths)

    # The lowest reference represents its group, in the first copy's slot.
    assert list(table["num_reference_event"]) == [4, 6]
    assert total == pytest.approx(3.0)
    assert dt == pytest.approx(-math.log(1 - _UNIFORMS[1]) / 3.0)
    assert table.at[idx, "num_reference_event"] == 6
    np.testing.assert_allclose(
        chosen.ok_value().min2_positions, paths[1].ok_value().min2_positions
    )
    assert list(table["measured_backward_barrier"]) == pytest.approx(
        [0.1, 0.3], abs=0.005
    )
    assert (refs, envs) == ([], [])


@pytest.mark.parametrize(
    ("bad", "path"),
    [
        (
            "failed reconstruction",
            Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "x")),
        ),
        ("wrong source", "shift source"),
        ("source energy", "warm source"),
        ("no move", _path(0.0)),
        ("no energy drop", _path(1.0, drop=0.0)),
    ],
)
def test_rejected_placement_leaves_the_draw(
    monkeypatch: pytest.MonkeyPatch, bad: str, path: object
) -> None:
    """A rejected placement drops out of the draw and the step continues.

    Gap: The examples have no placement that relaxes elsewhere or fails to
    connect two minima at the same site as a valid one.
    """
    if path == "shift source":
        path = _path(1.0)
        path.ok_value().min1_positions[2, 2] += 0.2
    elif path == "warm source":
        path = _path(1.0)
        path.ok_value().min1_etot = _ENERGY + 0.01

    (_, _, total, _, refs, envs), table = _select(
        monkeypatch, _rows([4.0, 2.0]), {0: path, 1: _path(-1.0)}
    )

    assert list(table["num_reference_event"]) == [1], bad
    assert total == pytest.approx(2.0)
    assert (refs, envs) == ([], [])


def test_underflowed_rate_leaves_the_draw(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rate that rounds to zero with a valid prefactor neither counts nor stops the step.

    Gap: A single underflowed candidate at low temperature stopped the whole step.
    """
    # Placement 0 has no reconstruction: drawing it would fail the lookup.
    (_, _, total, _, _, _), table = _select(
        monkeypatch, _rows([0.0, 2.0, 1.0]), {1: _path(1.0), 2: _path(-1.0)}
    )
    assert list(table["num_reference_event"]) == [1, 2]
    assert total == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("k", "k_pref", "error", "match"),
    [
        ([0.0, 0.0], 10.0, RuntimeError, "No directed path"),
        ([-1.0, 1.0], 10.0, ValueError, "invalid rate"),
        ([np.nan, 1.0], 10.0, ValueError, "invalid rate"),
        ([0.0, 1.0], 0.0, ValueError, "invalid rate"),
        ([1e308, 1e308], 10.0, ValueError, "total rate"),
        # An exact sum just below the largest float that a naive sum overflows.
        ([sys.float_info.max / 11] * 11, 10.0, ValueError, "total rate"),
        # 0.625 eV at 10 K with a 10 ps^-1 prefactor: positive, subnormal.
        ([10.0 * math.exp(-0.625 / (8.617333262e-5 * 10.0))], 10.0, ValueError, "time"),
    ],
)
def test_unusable_rate_pool_stops_before_sampling(
    monkeypatch: pytest.MonkeyPatch,
    k: list[float],
    k_pref: float,
    error: type[Exception],
    match: str,
) -> None:
    """A pool with no positive finite total or no finite clock stops the step.

    Gap: The examples never reach rates that are invalid, all zero, overflow
    or so small that the sampled time increment is infinite.
    """
    rows = _rows(k)
    rows["k_pref"] = k_pref
    paths = {i: _path(0.3 * (i + 1)) for i in range(len(k))}
    with pytest.raises(error, match=match):
        _select(monkeypatch, rows, paths)


def test_setup_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A skewed cell, a missing source energy or an unrefined row is refused.

    Gap: Every example runs the option on a fresh orthorhombic list, if at all.
    """
    skewed = _CELL.copy()
    skewed[0, 1] = 1.0
    paths = {0: _path(1.0)}
    with pytest.raises(ValueError, match="orthorhombic"):
        _select(monkeypatch, _rows([1.0]), paths, system=_system(skewed))
    with pytest.raises(ValueError, match="source energy"):
        _select(monkeypatch, _rows([1.0]), paths, energy=None)
    rows = _rows([1.0])
    rows.at[0, "refined"] = "F"
    with pytest.raises(ValueError, match="fresh refinement"):
        _select(monkeypatch, rows, paths)
