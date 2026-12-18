"""HTST rate constant: a Vineyard prefactor nu0 per event, k0 when there is none.

Importing this module only registers the strategy. The `_htst` implementation
is imported by the methods that use it, so a run with another style loads none
of it. `lammps_extension` also loads `lammps` and `pypARTn`.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Optional, Protocol

import numpy as np

from pykmc._core.result import Err, ErrorInfo, Ok, Result
from pykmc.region import Region

from .base import RateConstantStrategy

if TYPE_CHECKING:
    from pykmc.config import Config
    from pykmc.engine.base import EngineExtension
    from pykmc.log import LogKMC
    from pykmc.manager import Manager
    from pykmc.system import System

    from ..request import RateRequest
    from ._htst.modes import Spectrum
    from ._htst.region import HessianRegion


class HTSTConfig(Protocol):
    """Configuration required by `HTSTStrategy`."""

    k0: float  # ps^-1
    rmov: float  # A
    rbuff: Optional[float]  # A
    fd_step: float  # A
    hessian_dir: Optional[str]


class HTSTStrategy(RateConstantStrategy):
    """Prefactor `nu0` per event, and `k0` for events without one.

    `nu0` is the harmonic (Vineyard) prefactor from the Hessians at the minimum and
    at the saddle, each computed by `dynamical_matrix` in a serial scratch LAMMPS
    on a session of the engine manager.
    """

    name = "htst"

    def __init__(self, config: HTSTConfig) -> None:
        self.config = config
        # set by setup
        self._full_config: Any = None
        self._manager: Any = None
        self._system: Any = None
        self._loggers: Any = None
        self._rbuff: Optional[float] = None

    @property
    def engine_extensions(self) -> tuple[type[EngineExtension], ...]:
        """The serial-LAMMPS extension that computes the Hessians."""
        from ._htst.lammps_extension import HTSTLammpsExtension

        return (HTSTLammpsExtension,)

    def setup(
        self, config: Config, manager: Manager, system: System, loggers: LogKMC
    ) -> None:
        """Check that HTST prefactors can be computed and set the Hessian region.

        Every session of `manager` checks its own LAMMPS. `system` is kept:
        `compute_prefactors` reads its cell, species and current positions.

        Raises
        ------
        RuntimeError
            If HTST prefactors can never be computed in this run. The reason is
            also logged.

        """
        from ._htst.region import _check_cell, _shell_width

        rc = self.config
        species = sorted(set(system.types))
        try:
            _check_cell(system)
            # Every session checks its own LAMMPS and its access to hessian_dir.
            manager.broadcast("htst_capability_check", config=rc)
            # One session reports the version, resolved directory and optional cutoff.
            read_cutoff = rc.rbuff is None
            info = manager.htst_run_info(
                config=rc, species=species, read_cutoff=read_cutoff
            ).result()
            shell = _shell_width(
                rc.rbuff, info["force_cutoff"] if read_cutoff else None
            )
        except Exception as exc:
            # run.py aborts before the exception is printed: log the reason.
            loggers.error("log", str(exc))
            raise
        self._full_config, self._manager = config, manager
        self._system, self._loggers = system, loggers
        self._rbuff = shell

        loggers.info(
            "log",
            f"HTST: LAMMPS version {info['lammps_version']}; Hessian scratch files "
            f"go to {info['hessian_dir']}; fd_step = {rc.fd_step:g} A.",
        )
        source = (
            "[RateConstant] rbuff"
            if rc.rbuff is not None
            else f"2 x force cutoff {info['force_cutoff']:g} A read from LAMMPS"
        )
        loggers.info(
            "log",
            "HTST: Hessian region: atoms within [RateConstant] rmov = "
            f"{rc.rmov:g} A of the moving atom's saddle position are "
            f"displaced, a frozen shell of {shell:g} A ({source}) is kept, atoms "
            "beyond are left out.",
        )
        if config.atomicenvironment.atom_coloring_mode == "grey" and len(species) > 1:
            loggers.warning(
                "log",
                f"HTST: atom_coloring_mode = grey with {len(species)} species: a "
                "reference nu0 is computed with the species of the event it was "
                "found on and is reused by the events on other species.",
            )

    def compute_prefactors(
        self, requests: list[RateRequest]
    ) -> list[Result[float, ErrorInfo]]:
        """Compute the prefactors of several events in one call.

        A request with a prefactor uses it. A request with its initial and saddle
        positions gets its own nu0. One job computes one spectrum, shared within
        this call only for identical coordinates and atom selections. Submit all
        jobs before waiting for results. Any other request uses `k0`.

        Returns
        -------
        list[Result[float, ErrorInfo]]
            One result per request, in order: `Ok` with the prefactor (ps^-1), or
            `Err` with the reason there is no nu0 and `k0` in
            `variables["backup_prefactor"]`.

        """
        results: list[Any] = [None] * len(requests)
        directions: list[int] = []
        for i, request in enumerate(requests):
            if request.prefactor is not None:
                results[i] = Ok(request.prefactor)
            elif request.initial_positions is None or request.saddle_positions is None:
                results[i] = Ok(self.config.k0)
            else:
                directions.append(i)
        if not directions:
            return results

        outcomes = self._jobs([requests[i] for i in directions])
        for i, outcome in zip(directions, outcomes, strict=True):
            results[i] = self._result(requests[i], outcome)
        if self._loggers is not None:
            n = len(directions)
            n_ok = sum(isinstance(results[i], Ok) for i in directions)
            self._loggers.info(
                "log", f"HTST: nu0 computed for {n_ok} of {n} new event directions"
            )
        return results

    def _result(
        self, request: RateRequest, outcome: Result[float, ErrorInfo]
    ) -> Result[float, ErrorInfo]:
        """Turn a direction's nu0 (THz, equal to ps^-1) into the prefactor of `request`."""
        from ._htst.thresholds import NU0_WARN_BAND_THZ

        if isinstance(outcome, Ok):
            nu0 = outcome.ok_value()
            low, high = NU0_WARN_BAND_THZ
            if not low <= nu0 <= high and self._loggers is not None:
                self._loggers.warning(
                    "log",
                    f"HTST: nu0 = {nu0:.4g} THz is outside 0.1-1000 THz "
                    f"(atom {request.central_atom}, barrier {request.dE:.4f} "
                    "eV); used as computed",
                )
            return Ok(float(nu0))
        error = outcome.err_value()
        variables = {**(error.variables or {}), "backup_prefactor": self.config.k0}
        return Err(replace(error, variables=variables))

    def _frozen_ids(self) -> np.ndarray:
        """Return the indices of the frozen atoms (none without [frozen_atoms])."""
        region = self._full_config.frozen_atoms
        if region is None:
            return np.empty(0, dtype=np.int64)
        frozen = Region.create(
            region.region_type,
            config=region,
            types=region.types,
            indices=region.indices,
            invert=region.side == "outside",
        )
        frozen.compute(self._system.positions, self._system.types)
        return np.asarray(frozen.select("inside"), dtype=np.int64)

    def _jobs(self, requests: list[RateRequest]) -> list[Result[float, ErrorInfo]]:
        """Submit one job per configuration and pair spectra in request order."""
        from ._htst.errors import PrefactorError
        from ._htst.jobs import _collect, _failure, _prefactor
        from ._htst.region import build_region, frozen_overlap

        try:
            if self._manager is None or self._rbuff is None:
                raise RuntimeError("setup was not called")
            rc = self.config
            cell = np.asarray(self._system.cell)
            pbc = tuple(bool(p) for p in self._system.pbc)
            types = np.asarray(self._system.types)
            species = sorted(set(self._system.types))
            frozen = self._frozen_ids()
            radius = rc.rmov + self._rbuff
        except Exception as exc:
            return [Err(_failure("region build failed", exc))] * len(requests)

        # A job ID is an index into this batch's futures. Cell, species, potential,
        # constraints and finite-difference settings are fixed for the batch.
        ids: dict[tuple[bytes, bytes, int, bytes], int] = {}
        jobs: list[Future[Result[Spectrum, ErrorInfo]] | ErrorInfo] = []

        def submit(positions: np.ndarray, region: HessianRegion) -> int:
            present = region.present
            xyz = np.asarray(positions[present], dtype=np.float64)
            # Compare the actual worker inputs, including the fixed shell. Never
            # collapse separately relaxed minima by rounding their coordinates.
            key = (
                present.tobytes(),
                region.displaced.tobytes(),
                region.n_zero_modes,
                xyz.tobytes(),
            )
            if key not in ids:
                ids[key] = len(jobs)
                try:
                    job = self._manager.compute_htst_spectrum(
                        config=rc,
                        positions=xyz,
                        types=types[present].tolist(),
                        species=species,
                        cell=cell,
                        pbc=pbc,
                        displaced=region.displaced,
                        n_zero_modes=region.n_zero_modes,
                    )
                except Exception as exc:
                    job = _failure("HTST job failed", exc)
                jobs.append(job)
            return ids[key]

        pairs: list[tuple[int, int] | ErrorInfo] = []
        for request in requests:
            try:
                saddle = request.saddle_positions
                minimum = request.initial_positions
                center = request.saddle_center
                if center is None:
                    center = request.central_atom
                if saddle is None or minimum is None or center is None:
                    raise ValueError("missing HTST geometry or saddle centre")
                if saddle.shape != (len(types), 3) or minimum.shape != saddle.shape:
                    raise ValueError("HTST positions must contain one row per atom")
                region = build_region(saddle, cell, center, rc.rmov, radius)
                n_frozen = frozen_overlap(region, frozen)
                if n_frozen:
                    pairs.append(
                        ErrorInfo(
                            type=PrefactorError.FROZEN_OVERLAP,
                            message=(
                                "the frozen region overlapped the HTST calculation "
                                f"space ({n_frozen} frozen atoms among the displaced atoms)"
                            ),
                        )
                    )
                    continue
                pairs.append((submit(saddle, region), submit(minimum, region)))
            except Exception as exc:
                pairs.append(_failure("region build failed", exc))

        # The selection and coordinate keys are no longer needed while we wait.
        ids.clear()
        # Drain every submitted job, including minima whose saddle was rejected.
        spectra = [_collect(job) for job in jobs]
        return [
            Err(pair)
            if isinstance(pair, ErrorInfo)
            else _prefactor(spectra[pair[0]], spectra[pair[1]])
            for pair in pairs
        ]
