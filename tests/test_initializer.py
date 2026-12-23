"""Start-up checks made when the initial configuration is read."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from pykmc.initializer import Initializer


@pytest.mark.parametrize(
    ("pbc", "basin", "starts", "warnings"),
    [
        ((True, True, False), True, False, 0),
        ((True, True, True), True, True, 0),
        ((True, True, False), False, True, 1),
    ],
    ids=["open-axis+basin", "periodic+basin", "open-axis"],
)
def test_a_basin_run_does_not_start_in_a_cell_with_an_open_axis(
    tmp_path: Path,
    pbc: tuple[bool, bool, bool],
    basin: bool,
    starts: bool,
    warnings: int,
) -> None:
    """Reading the initial configuration stops a basin run whose cell has an open axis; without basins such a cell is read with one warning.

    Basin states are built and compared as if every axis were periodic
    (issue 201), so the run is refused before an engine starts.
    Gap: no example or ratchet entry has an open axis.
    """
    atoms = Atoms(
        "Fe3",
        positions=[[5.0, 5.0, 1.0], [5.0, 5.0, 4.0], [5.0, 5.0, 7.0]],
        cell=np.diag([10.0, 10.0, 10.0]),
        pbc=pbc,
    )
    write(tmp_path / "start.xyz", atoms)
    warned: list[str] = []
    kmc = SimpleNamespace(
        config=SimpleNamespace(
            control=SimpleNamespace(
                initial_config=str(tmp_path / "start.xyz"), basin=basin
            ),
            lammps=SimpleNamespace(pair_coeff=None),
        ),
        loggers=SimpleNamespace(
            info=lambda *args: None, warning=lambda name, msg: warned.append(msg)
        ),
        system=None,
    )
    if starts:
        Initializer(kmc).initialize_system()
        np.testing.assert_array_equal(kmc.system.pbc, pbc)
    else:
        with pytest.raises(ValueError):
            Initializer(kmc).initialize_system()
    assert len(warned) == warnings
