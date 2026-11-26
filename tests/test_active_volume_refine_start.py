"""The start ``partn_refine_AV`` builds for an active-volume (AV) refinement, on real LAMMPS (serial).

Atoms near ``rmov`` miss their neighbours beyond ``ract``, so the full system's
minimum is not a minimum of the AV. ``E_init`` must be the AV relaxed there with
the buffer held, as the saddle is relaxed on the AV and an AV search measures
its barrier from a relaxed AV minimum. Taken before that relaxation, AV
refinement barriers came out low by the AV's relaxation energy (9 to 109 meV on
the gate cells). The start the refiner gets is unchanged, and the step count
counts only the pre-relaxation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pytest
from ase.build import bulk

pytest.importorskip("lammps")
pytest.importorskip("pypARTn")

from pykmc.activevolume import active_volume as av  # noqa: E402
from pykmc.engine.lammps import LammpsEngine  # noqa: E402

PRERELAX_STEPS = 3


@dataclass
class _EngineCfg:
    """``lj/cut`` with a 6 Å cutoff, longer than the 3 Å buffer."""

    pair_style: str = "lj/cut 6.0"
    pair_coeff: list[str] = field(default_factory=lambda: ["* * 0.52 2.274"])
    min_style: str = "cg"
    minimize: str = "1e-12 1e-12 1000 10000"
    frz_min: str = f"1e-4 1e-6 {PRERELAX_STEPS} 1000"
    verbosity: int = 0


@dataclass
class _AVCfg:
    ract: float = 6.0
    rmov: float = 3.0
    AV_debug: bool = False


@dataclass
class _Cfg:
    lammps: _EngineCfg = field(default_factory=_EngineCfg)
    activevolume: _AVCfg = field(default_factory=_AVCfg)


def _require_serial() -> None:
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() > 1:
        pytest.skip("serial test: run without mpirun")


class _System(NamedTuple):
    types: list[str]
    positions: np.ndarray
    cell: np.ndarray


class _Start(NamedTuple):
    e_init: float
    atom_map: np.ndarray
    central_id: np.ndarray
    positions: np.ndarray
    steps: int


def _ni_cell() -> _System:
    atoms = bulk("Ni", crystalstructure="fcc", a=3.524, cubic=True).repeat([4, 4, 4])
    return _System(
        atoms.get_chemical_symbols(), atoms.get_positions(), np.array(atoms.get_cell())
    )


def _engine(config: _Cfg) -> LammpsEngine:
    engine = LammpsEngine(config=config.lammps, comm=None)
    engine.start()
    return engine


def _x(engine: LammpsEngine) -> np.ndarray:
    return (
        np.ctypeslib.as_array(engine.lmp.gather_atoms("x", 1, 3)).reshape(-1, 3).copy()
    )


def _relaxed_av_minimum(config: _Cfg, system: _System) -> tuple[float, float, int]:
    """Return the AV's energy at the minimum, relaxed there, and the relaxation's steps."""
    engine = _engine(config)
    try:
        av.partn_search_AV(
            engine, config, 0, system.positions, system.cell, system.types
        )
        e_unrelaxed = av.get_potential_energy(engine)
        engine.command(f"min_style {config.lammps.min_style}")
        engine.command(f"minimize {config.lammps.minimize}")
        steps = int(engine.lmp.extract_global("ntimestep"))
        return e_unrelaxed, av.get_potential_energy(engine), steps
    finally:
        engine.close()


def _start_as_before(
    config: _Cfg, system: _System, saddle_idx: np.ndarray, saddle: np.ndarray
) -> np.ndarray:
    """Return the start ``partn_refine_AV`` built before the minimum was relaxed."""
    engine = _engine(config)
    try:
        atom_map, _ = av.partn_search_AV(
            engine, config, 0, system.positions, system.cell, system.types
        )
        av_positions = system.positions[atom_map]
        rows = [int(np.flatnonzero(atom_map == i)[0]) for i in saddle_idx]
        av_positions[rows] = saddle
        av.set_positions(engine, av_positions)
        engine.command("fix 1 all setforce 0.0 0.0 0.0")
        engine.command("run 0")
        engine.command("unfix 1")
        engine.command(f"group core id {' '.join(str(r + 1) for r in rows)}")
        engine.command("fix f_core core setforce 0.0 0.0 0.0")
        engine.command(f"min_style {config.lammps.min_style}")
        engine.command(f"minimize {config.lammps.frz_min}")
        return _x(engine)
    finally:
        engine.close()


def _refine_start(
    config: _Cfg, system: _System, saddle_idx: np.ndarray, saddle: np.ndarray
) -> _Start:
    engine = _engine(config)
    try:
        e_init, atom_map, central_id = av.partn_refine_AV(
            engine,
            config,
            0,
            system.positions,
            system.cell,
            system.types,
            saddle_idx,
            saddle,
        )
        steps = int(engine.lmp.extract_global("ntimestep"))
        return _Start(e_init, atom_map, central_id, _x(engine), steps)
    finally:
        engine.close()


def test_e_init_is_the_relaxed_av_minimum_and_the_start_is_unchanged() -> None:
    """E_init is the relaxed AV minimum; the start and the step count are as before."""
    _require_serial()
    config = _Cfg()
    system = _ni_cell()
    saddle_idx = np.array([0])
    saddle = system.positions[saddle_idx] + [0.4, 0.3, 0.0]

    start = _refine_start(config, system, saddle_idx, saddle)
    e_unrelaxed, e_relaxed, relax_steps = _relaxed_av_minimum(config, system)

    # The AV relaxes at the minimum: the buffer (3 Å) is shorter than the cutoff (6 Å).
    assert e_unrelaxed - e_relaxed > 1e-3
    assert start.e_init == pytest.approx(e_relaxed, abs=1e-10)
    # The step count is the pre-relaxation's only, not the minimum's relaxation.
    assert relax_steps > PRERELAX_STEPS
    assert 0 < start.steps <= PRERELAX_STEPS
    # The refiner's start is what it was before E_init was relaxed.
    np.testing.assert_allclose(
        start.positions,
        _start_as_before(config, system, saddle_idx, saddle),
        rtol=0.0,
        atol=1e-12,
    )
    assert start.atom_map[start.central_id[0] - 1] == 0


def test_av_debug_prints_the_energies_around_the_relaxation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AV_debug prints the AV's energy before and after the relaxation."""
    _require_serial()
    config = _Cfg(activevolume=_AVCfg(AV_debug=True))
    system = _ni_cell()
    saddle_idx = np.array([0])

    start = _refine_start(config, system, saddle_idx, system.positions[saddle_idx])
    e_unrelaxed, e_relaxed, _ = _relaxed_av_minimum(config, system)

    words = capsys.readouterr().out.split()
    first = words.index("minimization:")
    second = words.index("minimization:", first + 1)
    assert float(words[first + 1]) == pytest.approx(e_unrelaxed, abs=1e-9)
    assert float(words[second + 1]) == pytest.approx(start.e_init, abs=1e-9)
    assert start.e_init == pytest.approx(e_relaxed, abs=1e-10)
