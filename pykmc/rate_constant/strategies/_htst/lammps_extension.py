"""LAMMPS engine extension computing one HTST spectrum per job.

Each Hessian comes from `dynamical_matrix` (PHONON package) in a serial scratch
LAMMPS built on the session leader for one configuration. Startup reads the
package and version from the running engine. A cutoff probe uses its own box.
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np
from ase.cell import Cell
from mpi4py import MPI

from pykmc._core.result import Err, ErrorInfo, Ok, Result
from pykmc.constants import ESKM_METAL_CONVERSION
from pykmc.engine.base import Engine, EngineExtension
from pykmc.engine.lammps import LammpsEngine
from pykmc.utils.geometry import unwrap_relative_to

from .errors import PrefactorError
from .modes import Spectrum, spectrum

if TYPE_CHECKING:
    from ..htst import HTSTConfig


def _engine_failure(message: str) -> Err[ErrorInfo]:
    return Err(ErrorInfo(type=PrefactorError.ENGINE_FAILURE, message=message))


def _remove(path: Optional[str]) -> None:
    if path is not None:
        # LAMMPS keeps the file open when dynamical_matrix fails: empty it, so
        # that its disk space is freed even then.
        with contextlib.suppress(OSError):
            os.truncate(path, 0)
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


class HTSTLammpsExtension(EngineExtension):
    """HTST operations of a `LammpsEngine`.

    Operations run on the leader of the engine's communicator and return
    `None` on its other ranks.
    """

    def __init__(self, engine: Engine) -> None:
        super().__init__(engine)
        self._jobs = 0

    def compute_htst_spectrum(
        self,
        config: HTSTConfig,
        positions: np.ndarray,
        types: list[str],
        species: list[str],
        cell: np.ndarray,
        pbc: tuple[bool, bool, bool],
        displaced: np.ndarray,
        n_zero_modes: int,
    ) -> Optional[Result[Spectrum, ErrorInfo]]:
        """Compute one minimum or saddle spectrum on the session leader.

        `positions` holds the selected atoms in global index order. `displaced`
        indexes the moving core within those atoms. `species` fixes the LAMMPS
        type order even if a species is absent from this selection. Project out
        three translations only when displacing the entire system.
        """
        if self.engine.rank != 0:
            return None
        self._jobs += 1
        try:
            n_atoms = len(types)
            if n_zero_modes == 0 and len(displaced) == n_atoms:
                return Err(
                    ErrorInfo(
                        type=PrefactorError.NO_FROZEN_BOUNDARY,
                        message="every present atom is displaced but the region "
                        "is not the whole system",
                    )
                )
            scratch = self._scratch()
            try:
                scratch.start()
                scratch.initialize_parameters()
                scratch.initialize_system(
                    types, positions, Cell(cell), pbc, species=species
                )
                assert scratch.lmp is not None
                got = scratch.lmp.get_natoms()
                if got != n_atoms:
                    return _engine_failure(
                        f"scratch box holds {got} of {n_atoms} selected atoms"
                    )
                scratch.initialize_potential()

                if len(displaced) == n_atoms:
                    group = "all"
                else:
                    group = "htst_displaced"
                    ids = " ".join(str(i + 1) for i in displaced)
                    scratch.command(f"group {group} id {ids}")
                sqrt_masses = None
                if n_zero_modes == 3:
                    # masses as LAMMPS uses them (the potential may set them)
                    mass = scratch.lmp.numpy.extract_atom("mass")
                    sqrt_masses = np.sqrt(
                        [mass[species.index(atom_type) + 1] for atom_type in types]
                    )[displaced]

                hessian = self._dynmat(
                    scratch, config, positions, group, len(displaced)
                )
                if isinstance(hessian, Err):
                    return cast(Err[ErrorInfo], hessian)
                body = None
                if n_zero_modes == 3:
                    # Setup requires a fully periodic cell.
                    body = unwrap_relative_to(positions, positions[0], cell)
                return spectrum(hessian.ok_value(), n_zero_modes, sqrt_masses, body)
            finally:
                scratch.close()
        except Exception as exc:
            return _engine_failure(
                f"scratch LAMMPS failed: {type(exc).__name__}: {exc}"
            )

    @staticmethod
    def _hessian_dir(config: HTSTConfig) -> str:
        return os.path.abspath(config.hessian_dir or tempfile.gettempdir())

    @contextlib.contextmanager
    def _startup_engine(self, *, for_cutoff: bool = False) -> Iterator[LammpsEngine]:
        """Reuse a running session for queries that leave its atom data intact."""
        # The cutoff probe creates a box and changes the neighbour skin.
        live = cast(LammpsEngine, self.engine)
        if not for_cutoff and live.lmp is not None:
            yield live
            return
        # Standalone callers can attach the extension before starting the engine.
        with contextlib.closing(self._scratch()) as scratch:
            scratch.start()
            yield scratch

    def htst_capability_check(self, config: HTSTConfig) -> None:
        """Raise RuntimeError if this session cannot write Hessians or lacks PHONON."""
        if self.engine.rank != 0:
            return
        hessian_dir = self._hessian_dir(config)
        prefix = f"pykmc_htst_{os.getpid()}_{self.engine.engine_id}_0_"
        # LAMMPS writes nothing, without an error, to a path it cannot open.
        try:
            os.makedirs(hessian_dir, exist_ok=True)
            fd, path = tempfile.mkstemp(
                dir=hessian_dir, prefix=prefix + "probe_", suffix=".bin"
            )
            try:
                with os.fdopen(fd, "wb") as file:
                    file.write(b"\0")
            finally:
                os.remove(path)
        except OSError as exc:
            raise RuntimeError(
                f"HTST: hessian_dir '{hessian_dir}' cannot be used: {exc}. "
                "Give a writable directory."
            ) from exc

        with self._startup_engine() as engine:
            if not engine.lmp.has_package("PHONON"):
                raise RuntimeError(
                    "HTST: this LAMMPS build has no PHONON package (needed for "
                    "dynamical_matrix). Rebuild LAMMPS with -DPKG_PHONON=on or set "
                    "[RateConstant] style = constant."
                )

    def htst_run_info(
        self, config: HTSTConfig, species: list[str], read_cutoff: bool = False
    ) -> Optional[dict[str, Any]]:
        """Return the LAMMPS version, absolute Hessian directory and force cutoff.

        Only the session leader returns a result. The cutoff is in angstroms,
        or `None` if it was not requested or could not be read.
        """
        if self.engine.rank != 0:
            return None
        hessian_dir = self._hessian_dir(config)
        with self._startup_engine(for_cutoff=read_cutoff) as engine:
            force_cutoff = None
            if read_cutoff:
                # One atom per species, 3 A apart, in a 40 A periodic cube.
                positions = np.full((len(species), 3), 3.0)
                positions[:, 0] += 3.0 * np.arange(len(species))
                cutoff_path = None
                try:
                    engine.initialize_parameters()
                    engine.initialize_system(
                        species,
                        positions,
                        Cell(40.0 * np.eye(3)),
                        (True, True, True),
                        species=species,
                    )
                    engine.initialize_potential()
                    fd, cutoff_path = tempfile.mkstemp(
                        dir=hessian_dir,
                        prefix=f"pykmc_htst_{os.getpid()}_{self.engine.engine_id}_0_cutoff_",
                        suffix=".txt",
                    )
                    os.close(fd)
                    force_cutoff = self._force_cutoff(engine, cutoff_path)
                except Exception:
                    force_cutoff = None
                finally:
                    _remove(cutoff_path)
            return {
                "force_cutoff": force_cutoff,
                "lammps_version": int(engine.lmp.version()),
                "hessian_dir": hessian_dir,
            }

    def _scratch(self) -> LammpsEngine:
        """Return a serial engine with the potential of this engine, not started."""
        return LammpsEngine(
            config=self.engine.config,
            comm=MPI.COMM_SELF,
            engine_id=f"{self.engine.engine_id}-htst",
        )

    @staticmethod
    def _force_cutoff(scratch: LammpsEngine, path: str) -> float:
        """Read the largest force cutoff of the potential (A)."""
        # With a zero neighbor skin, the communication cutoff is the largest pair cutoff
        scratch.command("neighbor 0.0 bin")
        scratch.command("run 0 post no")
        scratch.command(f'info communication out overwrite "{path}"')
        with open(path) as file:
            match = re.search(r"Communication cutoff = (\S+)", file.read())
        return float(match.group(1))

    def _dynmat(
        self,
        scratch: LammpsEngine,
        config: HTSTConfig,
        positions: np.ndarray,
        group: str,
        n_displaced: int,
    ) -> Result[np.ndarray, ErrorInfo]:
        """Return the mass-weighted Hessian of `group` in eV / (amu A^2), atom order."""
        scratch.set_positions(positions)
        fd, path = tempfile.mkstemp(
            dir=self._hessian_dir(config),
            prefix=f"pykmc_htst_{os.getpid()}_{self.engine.engine_id}_{self._jobs}_",
            suffix=".bin",
        )
        os.close(fd)
        try:
            scratch.command(
                f'dynamical_matrix {group} eskm {config.fd_step!r} file "{path}" binary yes'
            )
            h = np.fromfile(path, dtype=np.float64)
        finally:
            _remove(path)
        size = 3 * n_displaced
        if h.size != size * size:
            return _engine_failure(
                f"Hessian file holds {h.size} values, expected {size * size}"
            )
        h = h.reshape(size, size)
        h /= ESKM_METAL_CONVERSION
        h += h.T
        h *= 0.5
        return Ok(h)
