"""Tests for the HTST rate constant strategy."""

import json
import math
import subprocess
import sys
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from ase.geometry import find_mic

import pykmc
from pykmc import constants
from pykmc._core.result import Err, ErrorInfo, Ok, Result
from pykmc.config import Config, RateConstantConfig, RegionConfig
from pykmc.log import LogKMC
from pykmc.manager import Manager
from pykmc.rate_constant import RateConstant, RateConstantOutput, RateRequest
from pykmc.rate_constant.strategies._htst.errors import PrefactorError
from pykmc.rate_constant.strategies._htst.modes import Spectrum
from pykmc.system import System

from ._helpers import VacancyHop, completed, expect_ok


@pytest.fixture
def hop() -> VacancyHop:
    """Share the same 3×3×3 vacancy hop across the requests and worker replies."""
    return VacancyHop(3)


def _event(hop: VacancyHop) -> list[RateRequest]:
    """Give the two directions different barriers on the same saddle."""
    return [
        RateRequest(0.5, hop.min1, hop.saddle, hop.mover),
        RateRequest(0.7, hop.min2, hop.saddle, hop.mover),
    ]


class _Manager(Manager):
    """Identify each job by its mover position, independently of submission order."""

    def __init__(self, hop: VacancyHop) -> None:
        super().__init__(local_sessions=[])
        self.broadcasts: list[str] = []
        self.read_cutoffs: list[bool] = []
        self.jobs: list[dict] = []
        self.positions = {
            "forward": hop.min1[hop.mover],
            "saddle": hop.saddle[hop.mover],
            "backward": hop.min2[hop.mover],
        }
        # Different products make a swapped pair visible even for a symmetric hop.
        self.spectra: dict[str, Result[Spectrum, ErrorInfo]] = {
            "saddle": Ok(Spectrum(1, 0, 2, 0.0, np.empty(0))),
            "forward": Ok(Spectrum(0, 0, 3, math.log(22.0 * constants.H), np.empty(0))),
            "backward": Ok(
                Spectrum(0, 0, 3, math.log(2000.0 * constants.H), np.empty(0))
            ),
        }

    def broadcast(self, op_name: str, **kwargs: Any) -> None:
        self.broadcasts.append(op_name)

    def htst_run_info(self, *, read_cutoff: bool, **kwargs: Any) -> Future:
        self.read_cutoffs.append(read_cutoff)
        return completed(
            dict(
                force_cutoff=2.5 if read_cutoff else None,
                lammps_version=1,
                hessian_dir="/scratch",
            )
        )

    def compute_htst_spectrum(self, **job: Any) -> Future:
        self.jobs.append(job)
        for name, position in self.positions.items():
            if np.isclose(job["positions"], position).all(axis=1).any():
                return completed(self.spectra[name])
        raise AssertionError("unknown geometry")


def _set_up(
    hop: VacancyHop,
    *,
    active_volume: bool = False,
    frozen: list[int] | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    rbuff: float | None = None,
) -> tuple[RateConstant, _Manager, Mock]:
    rc = RateConstantConfig(style="htst", k0=10.0, T=300.0, rmov=3.0, rbuff=rbuff)
    config = Mock(
        spec=Config,
        eventsearch=SimpleNamespace(
            active_volume=active_volume,
            rmov=4.0 if active_volume else None,
            rbuff=2.0 if active_volume else None,
        ),
        rateconstant=rc,
        atomicenvironment=SimpleNamespace(atom_coloring_mode="full"),
        frozen_atoms=None if frozen is None else RegionConfig(indices=frozen),
    )
    system = System(
        cell=hop.cell,
        positions=hop.min1,
        types=np.full(len(hop.min1), "Ni"),
        pbc=np.array(pbc),
    )
    rate_constant = RateConstant.create("htst", T=rc.T, config=rc)
    manager, loggers = _Manager(hop), Mock(spec=LogKMC)
    rate_constant.setup(config, manager, system, loggers)
    return rate_constant, manager, loggers


def _check_backup(
    request: RateRequest,
    result: Result[RateConstantOutput, ErrorInfo],
    reason: PrefactorError,
) -> ErrorInfo:
    """Check the error and both backup values for this direction at 300 K."""
    assert isinstance(result, Err), result
    error = result.err_value()
    assert isinstance(error, ErrorInfo) and error.type == reason
    assert error.variables is not None
    assert error.variables["backup_prefactor"] == pytest.approx(10.0)
    backup = error.variables["backup"]
    assert isinstance(backup, RateConstantOutput)
    assert backup.prefactor == pytest.approx(10.0)
    expected = 10.0 * math.exp(-request.dE / (constants.KB * 300.0))
    assert backup.k == pytest.approx(expected, rel=1e-12, abs=0.0)
    return error


def test_htst_without_geometry_equals_constant() -> None:
    """Without setup, honour supplied values and use k0 for a barrier alone."""
    config = RateConstantConfig(style="htst", k0=10.0, T=500.0)
    htst = RateConstant.create("htst", T=config.T, config=config)
    constant = RateConstant.create("constant", T=config.T, config=config)
    requests = [RateRequest(dE=0.5), RateRequest(dE=1.2, prefactor=22.0)]

    outputs = [expect_ok(r) for r in htst.compute(requests)]

    assert [r.prefactor for r in outputs] == pytest.approx([config.k0, 22.0])
    for output, result in zip(outputs, constant.compute(requests), strict=True):
        reference = expect_ok(result)
        assert output.prefactor == pytest.approx(reference.prefactor)
        assert output.k == pytest.approx(reference.k, rel=1e-12, abs=0.0)
    assert htst.compute([]) == []


def test_htst_before_setup_fails_to_the_k0_backup(hop: VacancyHop) -> None:
    """A geometry request without setup reports a failure for each direction."""
    config = RateConstantConfig(style="htst", k0=10.0, T=300.0)
    rate_constant = RateConstant.create("htst", T=config.T, config=config)
    requests = _event(hop)
    results = rate_constant.compute(requests)

    for request, result in zip(requests, results, strict=True):
        _check_backup(request, result, PrefactorError.ENGINE_FAILURE)


def test_constant_strategy_needs_no_setup() -> None:
    config = RateConstantConfig(style="constant", k0=10.0, T=300.0)
    rate_constant = RateConstant.create("constant", T=config.T, config=config)

    assert rate_constant.engine_extensions == ()
    rate_constant.setup(None, None, None, None)  # type: ignore[arg-type]


def test_htst_setup_checks_every_session(hop: VacancyHop) -> None:
    """Setup checks every session once and requests one worker's settings.

    Gap: the ratchet does not exercise HTST startup. Only an automatic shell
    needs the force cutoff, but every session needs PHONON and a writable path.
    """
    for rbuff, read_cutoff in ((None, True), (5.0, False)):
        _, manager, _ = _set_up(hop, rbuff=rbuff)
        assert manager.broadcasts == ["htst_capability_check"]
        assert manager.read_cutoffs == [read_cutoff]


def test_htst_setup_refuses_a_direction_that_is_not_periodic(hop: VacancyHop) -> None:
    """The periodic selection cannot be used across an open axis."""
    with pytest.raises(RuntimeError, match="periodic"):
        _set_up(hop, pbc=(True, True, False))


@pytest.mark.parametrize("active_volume", [False, True])
def test_htst_jobs_share_spectra_on_the_same_saddle_region(
    hop: VacancyHop, active_volume: bool
) -> None:
    """A saddle and two minima give three jobs and ordered directional rates.

    Gap: the ratchet cannot distinguish copied arrays or check job routing.
    """
    rate_constant, manager, loggers = _set_up(hop, active_volume=active_volume)
    forward, backward = _event(hop)
    backward = replace(
        backward,
        saddle_positions=hop.saddle.copy(),
        central_atom=hop.mover + 1,
        saddle_center=hop.mover,
    )
    known = RateRequest(dE=0.6, prefactor=5.0)
    repeated = replace(forward, initial_positions=hop.min1.copy(), dE=0.45)
    requests = [backward, known, forward, repeated, RateRequest(dE=0.3)]

    outputs = [expect_ok(r) for r in rate_constant.compute(requests)]

    # The rate radii (3 + 5 Å) are independent of the search radii (4 + 2 Å).
    distances = find_mic(hop.saddle - hop.saddle[hop.mover], hop.cell, pbc=True)[1]
    present = distances <= 8.0
    displaced = np.flatnonzero(distances[present] <= 3.0)
    assert len(manager.jobs) == 3
    for job in manager.jobs:
        assert job["species"] == ["Ni"]
        assert job["pbc"] == (True, True, True)
        np.testing.assert_array_equal(job["displaced"], displaced)
    for state in (hop.min1, hop.saddle, hop.min2):
        assert any(
            np.allclose(job["positions"], state[present]) for job in manager.jobs
        )

    assert [output.prefactor for output in outputs] == pytest.approx(
        [2000.0, 5.0, 22.0, 22.0, 10.0]
    )
    for request, output in zip(requests, outputs, strict=True):
        expected = output.prefactor * math.exp(-request.dE / (constants.KB * 300.0))
        assert output.k == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert any(
        "nu0 = 2000 THz is outside 0.1-1000 THz" in call.args[1]
        for call in loggers.warning.call_args_list
    )
    loggers.info.assert_any_call(
        "log", "HTST: nu0 computed for 3 of 3 new event directions"
    )


def test_htst_preserves_shared_saddle_error_with_each_backup(hop: VacancyHop) -> None:
    """A failed saddle affects both directions and a failed minimum only its own.

    Gap: the ratchet does not exercise a shared HTST failure with context.
    """
    rate_constant, manager, _ = _set_up(hop)
    requests = _event(hop)
    failure = ErrorInfo(
        type=PrefactorError.ENGINE_FAILURE,
        message="Matrix unavailable",
        details="Incomplete Hessian",
        variables={"values": 2},
    )
    saddle = manager.spectra["saddle"]
    manager.spectra["saddle"] = Err(failure)
    results = rate_constant.compute(requests)

    assert failure.variables == {"values": 2}
    for request, result in zip(requests, results, strict=True):
        error = _check_backup(request, result, PrefactorError.ENGINE_FAILURE)
        assert error.message == failure.message
        assert error.details == failure.details
        assert error.variables is not None and error.variables["values"] == 2

    manager.spectra["saddle"] = saddle
    manager.spectra["forward"] = Err(failure)
    first, second = rate_constant.compute(requests)
    _check_backup(requests[0], first, PrefactorError.ENGINE_FAILURE)
    output = expect_ok(second)
    assert isinstance(output, RateConstantOutput)
    assert output.prefactor == pytest.approx(2000.0)

    # An invalid saddle takes precedence over the failed first minimum.
    manager.spectra["saddle"] = manager.spectra["backward"]
    for request, result in zip(requests, rate_constant.compute(requests), strict=True):
        _check_backup(request, result, PrefactorError.SADDLE_NOT_FIRST_ORDER)


def test_htst_frozen_atom_among_the_displaced_uses_the_backup(hop: VacancyHop) -> None:
    """A frozen core rejects both directions before submitting any jobs."""
    rate_constant, manager, loggers = _set_up(hop, frozen=[hop.mover])
    requests = _event(hop)
    results = rate_constant.compute(requests)

    assert manager.jobs == []
    for request, result in zip(requests, results, strict=True):
        _check_backup(request, result, PrefactorError.FROZEN_OVERLAP)
    loggers.info.assert_any_call(
        "log", "HTST: nu0 computed for 0 of 2 new event directions"
    )


def test_import_registers_every_strategy_without_loading_lammps() -> None:
    """`import pykmc` registers htst where LAMMPS cannot be imported.

    An eager LAMMPS import in the htst package would drop the style silently
    where LAMMPS is missing: a strategy module that fails to import is skipped.
    On this branch the event-search strategies load LAMMPS with `import pykmc`,
    so the check makes LAMMPS unimportable instead of testing that it stays
    unloaded. It runs in a fresh interpreter, as other tests load LAMMPS.
    """
    code = (
        "import json, sys\n"
        "sys.modules['lammps'] = None\n"
        "import pykmc\n"
        "from pykmc.rate_constant import RateConstantStrategy\n"
        "print(json.dumps({'file': pykmc.__file__,"
        " 'lammps': sys.modules['lammps'] is not None,"
        " 'registered': sorted(RateConstantStrategy._registry),"
        " 'import_errors': sorted(RateConstantStrategy._import_errors)}))\n"
    )
    root = Path(pykmc.__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    found = json.loads(result.stdout.splitlines()[-1])

    assert Path(found["file"]).resolve() == Path(pykmc.__file__).resolve()
    assert not found["lammps"]
    assert {"constant", "htst"} <= set(found["registered"])
    assert found["import_errors"] == []
