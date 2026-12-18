"""The GPU Python ARTn + HTST input: searches on KOKKOS, Hessians on the CPU.

`tests/data/input_gpu_py_artn_htst.in` puts the KOKKOS arguments in
`search_cmdargs` and `group_cmdargs`. The serial scratch instance of an HTST
Hessian is neither of those instances, so it opens LAMMPS with `cmdargs` alone.
No GPU is needed: LAMMPS is replaced by a recorder.
"""

from pathlib import Path
from typing import Any

import pytest

import pykmc.engine.lammps as engine_module
from pykmc.config import Config
from pykmc.rate_constant import RateConstant

INPUT = Path(__file__).parents[2] / "data" / "input_gpu_py_artn_htst.in"
KOKKOS = "-k on g 1 -sf kk -pk kokkos newton on neigh half".split()


class _Recorder:
    """Stand-in for LAMMPS that reports KOKKOS when it was asked for."""

    def __init__(self, cmdargs: list[str]) -> None:
        self.kokkos = "-k" in cmdargs

    def extract_setting(self, name: str) -> int:
        assert name == "kokkos_active"
        return int(self.kokkos)

    def close(self) -> None:
        pass


def test_gpu_py_artn_with_htst_keeps_the_hessians_off_kokkos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The input selects both features; only the search instance asks for KOKKOS."""
    config = Config.from_ini_file(str(INPUT))

    assert config.rateconstant.style == "htst"
    assert config.eventsearch.style == "py_artn"
    assert config.eventsearch.refine_style == "py_artn"
    assert config.lammps.search_uses_kokkos_gpu
    assert config.lammps.search_minimizes_with_kokkos
    assert config.lammps.search_cmdargs == KOKKOS
    assert config.lammps.group_cmdargs == KOKKOS
    assert config.lammps.cmdargs is None

    from pykmc.rate_constant.strategies._htst.lammps_extension import (
        HTSTLammpsExtension,
    )

    rate_constant = RateConstant.create(
        "htst", T=config.rateconstant.T, config=config.rateconstant
    )
    assert rate_constant.engine_extensions == (HTSTLammpsExtension,)

    opened: list[list[str]] = []

    def recorder(**kwargs: Any) -> _Recorder:
        opened.append(kwargs["cmdargs"])
        return _Recorder(kwargs["cmdargs"])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(engine_module, "lammps", recorder)
    session = engine_module.LammpsEngine(config=config.lammps, engine_id=1)
    search = engine_module.LammpsEngine(
        config=config.lammps, engine_id="1-search", search_instance=True
    )
    scratch = HTSTLammpsExtension(session)._scratch()
    for engine in (search, scratch):
        engine.start()

    assert search.kokkos
    assert not scratch.kokkos
    assert scratch.config is config.lammps
    search_args, scratch_args = opened
    assert search_args[4:] == KOKKOS
    assert scratch_args[4:] == []
