"""The native pARTn drivers of ``[pARTn] fire_mode``, on real LAMMPS (serial)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

pytest.importorskip("lammps")
pytest.importorskip("pypARTn")

from pykmc.config import Config  # noqa: E402
from pykmc.engine.lammps import LammpsEngine  # noqa: E402

DRIVERS = ["fire/artn", "next_displ"]


def _refined(config: Config, mode: str, skin: float | None) -> tuple[float, np.ndarray]:
    """Refine a Cu vacancy hop from 0.05 A off its midpoint, and return its barrier and hopper."""
    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((4, 4, 4))
    vacancy = atoms.positions[0].copy()
    hopper = int(np.argmin(np.linalg.norm(atoms.positions[1:] - vacancy, axis=1)))
    del atoms[0]
    config.partn.fire_mode, config.partn.neighbor_skin = mode, skin
    config.partn.verbosity = 0
    config.partn.r_nevalf_max = 1000
    engine = LammpsEngine(config=config.lammps, comm=None)
    engine.start()
    try:
        engine.initialize_parameters()
        engine.initialize_system(
            atoms.get_chemical_symbols(), atoms.positions, atoms.cell, atoms.pbc
        )
        engine.initialize_potential()
        if mode == "fire/artn":
            import pypARTn

            engine.command(f"plugin load {pypARTn.artn(engine='lmp').lib._name}")
            if not engine.lmp.has_style("minimize", mode):
                pytest.skip("the pARTn plugin has no min_style fire/artn")
        minimum, energy = engine.minimize_with_results(atoms.positions)
        start = minimum.copy()
        start[hopper] = (vacancy + minimum[hopper]) / 2 + [0.0, 0.0, 0.05]
        result = engine.partn_refine(
            config, hopper, start, saddle_idx=np.array([hopper]), zseed=11
        )
    finally:
        engine.close()
    assert result.is_ok(), result.err_value()
    out = result.ok_value()
    return out.E_saddle - energy, out.saddle_positions[hopper]


@pytest.mark.parametrize("mode", DRIVERS)
def test_every_driver_refines_the_same_saddle(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver with a 0.5 A skin finds the vacancy hop that plain FIRE finds.

    Gap: the examples run plain FIRE only.
    """
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() > 1:
        pytest.skip("serial test: run without mpirun")
    config = Config.from_ini_file("./tests/data/input_Cu.in")
    potential = Path("tests/data/Cu01.eam.alloy").resolve()
    config.lammps.pair_coeff = [f"* * {potential} Cu"]
    monkeypatch.chdir(tmp_path)
    barrier, saddle = _refined(config, "fire", None)
    assert 0.5 < barrier < 0.9
    other, position = _refined(config, mode, 0.5)
    assert other == pytest.approx(barrier, abs=0.005)
    np.testing.assert_allclose(position, saddle, atol=0.02, rtol=0)
