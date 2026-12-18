"""Real-LAMMPS test of the HTST prefactor of a vacancy hop in fcc Ni.

The fixture `tests/data/htst_ni_fcc_vacancy_hop.npz` holds one event of the
2047-atom cell of `examples/Ni_fcc_2047at_monovacancy`, relaxed at fixed box
(forces below 5e-12 eV/A) with the Ni v6 EAM potential. The event was found by
pARTn: a symmetric first-neighbour vacancy hop (moving atom 1423, energy barrier
1.188043 eV). The positions of the minimum, the saddle and the final minimum are
translated rigidly into [0, L). It is loaded with `allow_pickle=False`.
"""

import math
from concurrent.futures import Future
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from ase.cell import Cell
from mpi4py import MPI

from pykmc import constants
from pykmc.config import Config
from pykmc.engine import Engine
from pykmc.log import LogKMC
from pykmc.manager import Manager
from pykmc.rate_constant import RateConstant, RateRequest
from pykmc.system import System

from ._helpers import completed, expect_ok

DATA_DIR = Path(__file__).parents[2] / "data"


def _has_phonon() -> bool:
    lammps = pytest.importorskip("lammps")
    lmp = lammps.lammps(comm=MPI.COMM_SELF, cmdargs=["-log", "none", "-screen", "none"])
    try:
        return "PHONON" in lmp.installed_packages
    finally:
        lmp.close()


INPUT = """[Control]
initial_config = ./initial_config.xyz
n_steps = 1
engine = lammps

[Lammps]
pair_style = eam/alloy
pair_coeff = * * {potential} Ni
verbosity = 0

[AtomicEnvironment]
style = cna/graph
rnei = 3.0
rcut = 6.5

[EventSearch]
style = partn
nsearch = 1

[pARTn]

[RateConstant]
style = htst
k0 = 10
T = 300
rmov = 6.0
hessian_dir = {hessian_dir}

[PSR]
style = ira

[IRA]
"""


class _OneEngineManager(Manager):
    """Run every operation on one engine, like a pool of one serial session."""

    def __init__(self, engine: Engine) -> None:
        super().__init__(local_sessions=[])
        self._engine = engine
        self.force_cutoff: float | None = None

    def broadcast(self, op_name: str, **kwargs: Any) -> None:
        getattr(self._engine, op_name)(**kwargs)

    def submit(self, op_name: str, **kwargs: Any) -> Future:
        result = getattr(self._engine, op_name)(**kwargs)
        if op_name == "htst_run_info":
            self.force_cutoff = result["force_cutoff"]
        return completed(result)


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() > 1, reason="requires one MPI rank")
def test_reference_event_gets_its_nu0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compute the saved Ni prefactor and leave the configured Hessian directory empty."""
    if not _has_phonon():
        pytest.skip("LAMMPS has no PHONON package")

    from pykmc.rate_constant.strategies._htst.lammps_extension import (
        HTSTLammpsExtension,
    )

    # The scratch engine would write its log into the current directory.
    monkeypatch.chdir(tmp_path)
    with np.load(DATA_DIR / "htst_ni_fcc_vacancy_hop.npz", allow_pickle=False) as event:
        min1, saddle = event["min1_positions"], event["saddle_positions"]
        cell, dE = event["cell"], float(event["dE_forward"])
    hessian_dir = tmp_path / "hess"
    input_file = tmp_path / "input.in"
    input_file.write_text(
        INPUT.format(
            potential=DATA_DIR / "Ni_v6_2.0_LKBeland2016.eam", hessian_dir=hessian_dir
        )
    )
    config = Config.from_ini_file(str(input_file))
    rate_constant = RateConstant.create(
        "htst", T=config.rateconstant.T, config=config.rateconstant
    )
    assert rate_constant.engine_extensions == (HTSTLammpsExtension,)
    engine = Engine.create("lammps", config=config.lammps, comm=MPI.COMM_SELF)
    assert isinstance(engine, Engine)
    for extension in rate_constant.engine_extensions:
        extension(engine)

    system = Mock(
        spec=System,
        cell=Cell(cell),
        pbc=(True, True, True),
        types=["Ni"] * len(min1),
        positions=min1,
    )
    loggers = Mock(spec=LogKMC)
    manager = _OneEngineManager(engine)
    rate_constant.setup(config, manager, system, loggers)

    assert manager.force_cutoff == pytest.approx(6.5)

    # moving atom 1423: 83 atoms within rmov = 6 A of its saddle position
    request = RateRequest(
        dE=dE, initial_positions=min1, saddle_positions=saddle, central_atom=1423
    )
    (result,) = rate_constant.compute([request])
    output = expect_ok(result)
    assert output.prefactor == pytest.approx(22.0389, abs=1e-4)
    # A default absolute tolerance would also accept zero for this rare hop.
    expected = output.prefactor * math.exp(-dE / (constants.KB * 300.0))
    assert output.k == pytest.approx(expected, rel=1e-12, abs=0.0)
    loggers.warning.assert_not_called()
    loggers.error.assert_not_called()

    assert not any(hessian_dir.iterdir())
    assert not any(tmp_path.glob("lammps.log.*-htst"))
