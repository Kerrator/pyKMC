"""LAMMPS engine."""

from __future__ import annotations
from collections.abc import Iterator
from contextlib import contextmanager
import numpy as np
import ctypes
import functools
import os
from typing import TYPE_CHECKING, Any, Callable, Protocol
from .base import Engine
from ..config import search_pair_style
from ase.cell import Cell
from ase.data import atomic_masses, atomic_numbers

try:
    from mpi4py import MPI
except ImportError:
    pass
from ..activevolume.active_volume import (
    partn_search_AV,
    partn_refine_AV,
    position_results_AV,
)
from ..utils.geometry import compute_delr
from ..utils.native import agreed, lammps_library, partn_library
from ..atomic_environment import AtomicEnvironment, frozen_atom_indices
from ..search_rules import (
    SearchEndpoints,
    add_search_details,
    lammps_box,
    map_to_full_system,
    move_atom,
    partn_search_details,
    search_result,
)
from ..result import (
    ErrorInfo,
    EventRefinementOutput,
    EventSearchOutput,
    Ok,
    Err,
    ErrorType,
    Result,
)

if TYPE_CHECKING:
    from ..config import Config

# LAMMPS's Python class, imported when the first engine starts, so this module
# imports where LAMMPS is not installed. Tests may replace it.
lammps: Any = None


def _lammps_class() -> Any:
    """Return LAMMPS's Python class, importing it on first use."""
    global lammps
    if lammps is None:
        try:
            from lammps import lammps as lammps_class
        except ImportError as exc:
            raise ImportError(
                "The LAMMPS engine needs the LAMMPS Python module ('lammps'), "
                f"which could not be imported: {exc}"
            ) from exc
        lammps = lammps_class
    return lammps


@functools.cache
def _lammps_exceptions() -> tuple[type[BaseException], ...]:
    """Return the LAMMPS exception type, or none without -DLAMMPS_EXCEPTIONS=yes."""
    try:
        from lammps import LAMMPSException
    except ImportError:
        return ()
    return (LAMMPSException,)


def lammps_error_handler(method: Callable[..., Any]) -> Callable[..., Any]:
    """Catch LAMMPSException, close the engine, and re-raise as RuntimeError.

    Requires LAMMPS compiled with -DLAMMPS_EXCEPTIONS=yes.
    Without it, LAMMPS calls MPI_Abort and no exception is raised.
    """

    @functools.wraps(method)
    def wrapper(self: LammpsEngine, *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except _lammps_exceptions() as e:
            self.close()
            raise RuntimeError(
                f"[LammpsEngine] LAMMPS error in `{method.__name__}`: {e}"
            ) from e

    return wrapper


@contextmanager
def _quiet_search() -> Iterator[None]:
    """Silence stdout for a search, and restore it even if the search raises."""
    original = os.dup(1)
    try:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
            yield
    finally:
        os.dup2(original, 1)
        os.close(original)


_ZSEED_MAX = 2**31 - 1  # pARTn's zseed is a default (32-bit) Fortran integer


def _refine_attempt_zseed(zseed: int, attempt: int) -> int:
    """Keep seed 0 for clock seeding and offset other seeds on retries."""
    # Attempt 0 uses the original seed. Retries wrap into 1 through 2**31 - 1.
    if zseed == 0 or attempt == 0:
        return zseed
    return (zseed + attempt - 1) % _ZSEED_MAX + 1


class LammpsConfigProtocol(Protocol):
    """
    Protocol defining the configuration interface for LammpsEngine.

    Attributes
    ----------
    pair_style : str
        LAMMPS pair_style command string (e.g. "eam/alloy").
    pair_coeff : list[str]
        LAMMPS pair_coeff command strings, one pair_coeff command per element,
        in order (e.g. ["* * potential.eam Ni"]).
    min_style : str
        Minimization algorithm (e.g. "cg", "fire").
    minimize : str
        Minimization convergence parameters (e.g. "1e-6 1e-8 1000 10000").
    frz_min : str
        Minimization convergence parameters used when core atoms are frozen.
    verbosity : int
        Log verbosity. 0 disables log file, any other value enables it.
    """

    pair_style: str
    pair_coeff: list[str]
    min_style: str
    minimize: str
    frz_min: str
    verbosity: int


class LammpsEngine(Engine):
    """
    LAMMPS engine wrapper.

    This class is designed to be used in a master-worker MPI pattern.
    All LAMMPS commands are executed collectively across all ranks,
    but data extraction methods (get_positions, get_total_energy, etc.)
    only return values on rank 0, other ranks return None.

    Parameters
    ----------
    config : LammpsConfigProtocol
        Configuration object containing simulation parameters:
        pair_style, pair_coeff, min_style, minimize, verbosity.
    comm : MPI.COMM, optional
        MPI communicator for parallel execution. If None, runs in serial.
    engine_id : int or str, optional
        Unique identifier for this engine instance, used for log file naming.
        Default is 0.

    Notes
    -----
    Coordinate systems
        LAMMPS requires the simulation cell to be lower triangular
        (see https://docs.lammps.org/Howto_triclinic.html).
        For non-orthorhombic cells, positions are rotated from the ASE
        coordinate system to the LAMMPS coordinate system via a rotation
        matrix Q computed from `Cell.standard_form()`. The inverse rotation
        is applied when retrieving positions from LAMMPS.
        For orthorhombic cells, no rotation is needed and Q is not defined.

        `self.Q` is set during `initialize_system()`. All position data
        returned by `get_positions()` and accepted by `set_positions()` are
        in the ASE coordinate system — the rotation is handled internally.
        If you access LAMMPS positions directly (e.g. via `self.lmp`), you
        must apply the rotation manually using `_positions_to_lammps()` and
        `_positions_from_lammps()`.

    Examples
    --------
    Serial usage:
        engine = LammpsEngine(config=my_config)
        engine.start()
        engine.initialize_parameters()
        engine.initialize_system(types, positions, cell, pbc)
        engine.initialize_potential()

    MPI usage:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        engine = LammpsEngine(config=my_config, comm=comm, engine_id=0)
        engine.start()
        ...
        pe = engine.get_total_energy()
        # ... only rank 0 receives data from extraction methods
    """

    name = "lammps"

    def __init__(
        self,
        config: LammpsConfigProtocol,
        comm: MPI.Intracomm | None = None,
        engine_id: int | str = 0,
        search_instance: bool = False,
        group_instance: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.comm = comm
        self.engine_id = engine_id
        # A search's own instance for force calls: it also gets [Lammps] search_cmdargs.
        self.search_instance = search_instance
        # The group instance (full-cell minimizations, never pARTn): it also gets [Lammps] group_cmdargs.
        self.group_instance = group_instance
        self._is_orthorhombic = None
        self.lmp: Any = None
        self.kokkos = False  # set by start(): this instance runs with KOKKOS on

    # Convenience
    @property
    def _is_rank0(self) -> bool:
        return self.comm is None or self.comm.Get_rank() == 0

    # NOTE: rank and command are exposed publicly to support the active volume
    # helpers (partn_search_AV / partn_refine_AV) until #60 is resolved.
    @property
    def rank(self) -> int:
        """MPI rank of this process (0 in serial)."""
        return 0 if self.comm is None else self.comm.Get_rank()

    def command(self, cmd: str) -> None:
        """Run a LAMMPS command string."""
        self.lmp.command(cmd)

    def _positions_to_lammps(self, positions: np.ndarray) -> np.ndarray:
        return positions @ self.Q.T if not self._is_orthorhombic else positions

    def _positions_from_lammps(self, positions: np.ndarray) -> np.ndarray:
        return positions @ self.Q if not self._is_orthorhombic else positions

    def _has_compute(self, compute_id: str) -> bool:
        """Check if a compute with the given id exists in LAMMPS."""
        return self.lmp.has_id("compute", compute_id)

    @lammps_error_handler
    def start(self) -> None:
        """Start LAMMPS, logging to ``lammps.log.{engine_id}`` (no log with verbosity 0)."""
        engine_log = (
            "none" if self.config.verbosity == 0 else f"lammps.log.{self.engine_id}"
        )
        # [Lammps] library, cmdargs, search_cmdargs and group_cmdargs; a config object without them opens
        # LAMMPS as before.
        library = getattr(self.config, "library", None)
        extra = list(getattr(self.config, "cmdargs", None) or [])
        if self.search_instance:
            extra += getattr(self.config, "search_cmdargs", None) or []
        if self.group_instance:
            extra += getattr(self.config, "group_cmdargs", None) or []
        self.lmp = _lammps_class()(
            **({"name": library} if library else {}),
            comm=self.comm,
            cmdargs=["-screen", "none", "-log", engine_log, *extra],
        )
        self.kokkos = self.lmp.extract_setting("kokkos_active") == 1
        if self.group_instance and self.kokkos and self.config.min_style != "cg":
            # LAMMPS would stop at the first minimization and suggest cg/kk, which the CPU instances refuse.
            self.close()
            raise ValueError(
                "[Lammps] min_style must be cg when the group instance runs with KOKKOS on "
                f"(got {self.config.min_style!r}): cg is the only minimizer KOKKOS has"
            )

    def native_libraries(self) -> dict[str, dict | None]:
        """Name the LAMMPS and pARTn libraries loaded on every rank of this engine."""
        found = dict(lammps=lammps_library(self.lmp), partn=partn_library())
        return agreed([found] if self.comm is None else self.comm.allgather(found))

    def close(self) -> None:
        """Close LAMMPS."""
        if self.lmp is not None:
            self.lmp.close()
            self.lmp = None

    @lammps_error_handler
    def initialize_parameters(self) -> None:
        """Set metal units, atomic style, and the atom map and sort settings needed by pARTn."""
        self.lmp.command("units metal")
        self.lmp.command("atom_style atomic")
        self.lmp.command("dimension 3")
        self.lmp.command("atom_modify map array")  #! necessary for scatter atoms
        self.lmp.command("atom_modify sort 0 0.0")  #! necessary for partn

    @staticmethod
    def map_types(
        types: list[str] | np.ndarray,
        species: list[str] | None = None,
    ) -> tuple[np.ndarray, dict[str, dict]]:
        """Map element symbols to LAMMPS integer types.

        Types are numbered in alphabetical order of ``species``, the order
        ``pair_coeff`` is written against. ``species`` is the full-system
        species list, it defaults to the species present in ``types``, which
        is only correct for the full system: a cropped region can miss a
        species and shift the numbering.

        Parameters
        ----------
        types : list[str] | np.ndarray
            Element symbol of each atom.
        species : list[str] | None
            Every species of the simulation. Sorted and deduplicated here.

        Returns
        -------
        tuple[np.ndarray, dict[str, dict]]
            The per-atom integer types and the
            ``{symbol: {"ref": int, "mass": float}}`` map,
            e.g. ``{"Fe": {"ref": 1, ...}, "Ni": {"ref": 2, ...}}``.

        Raises
        ------
        ValueError
            If ``types`` holds a symbol absent from ``species``.
        """
        map_type = {
            atom_type: {"ref": i + 1, "mass": atomic_masses[atomic_numbers[atom_type]]}
            for i, atom_type in enumerate(
                sorted(set(species if species is not None else types))
            )
        }
        missing = set(types) - map_type.keys()
        if missing:
            raise ValueError(
                f"types {sorted(missing)} are not in species {list(map_type)}"
            )
        int_types = np.array([map_type[element]["ref"] for element in types])
        return int_types, map_type

    @lammps_error_handler
    def initialize_system(
        self,
        types: list[str] | np.ndarray[str],
        positions: np.ndarray,
        cell: Cell,
        pbc: list[bool] | np.ndarray[bool],
        species: list[str] | None = None,
    ) -> None:
        """Create the box and the atoms in LAMMPS.

        Non orthorhombic cells are converted to the LAMMPS standard form.
        """
        # system parameters
        natoms = len(types)
        # To deal with Lammps convention if non orthonhombic cell
        self._is_orthorhombic = cell.orthorhombic
        if not self._is_orthorhombic:
            cell_lammps, self.Q = cell.standard_form()
        else:
            cell_lammps = np.array(cell)

        positions = self._positions_to_lammps(positions=positions)

        x = positions.flatten()  # Lammps format
        # cell
        xhi = cell_lammps[0, 0]
        yhi = cell_lammps[1, 1]
        zhi = cell_lammps[2, 2]
        # non diagonal terms
        xy = cell_lammps[1, 0]
        xz = cell_lammps[2, 0]
        yz = cell_lammps[2, 1]

        # boundary
        boundary = " ".join("p" if p else "f" for p in pbc)
        self.lmp.command(f"boundary {boundary}")

        ind = np.arange(1, natoms + 1)  # Lammps ids start at 1
        int_types, map_type = self.map_types(types, species)

        # lammps create system
        # ortho
        if np.allclose([xy, xz, yz], 0):
            self.lmp.command(f"region box block 0.0 {xhi} 0.0 {yhi} 0.0 {zhi}")
        # triclinic
        else:
            self.lmp.command(
                f"region box prism 0.0 {xhi} 0.0 {yhi} 0.0 {zhi} {xy} {xz} {yz}"
            )
        self.lmp.command("create_box {} box".format(len(map_type)))
        self.lmp.create_atoms(natoms, ind, int_types, x)
        # Set masses
        for key in map_type.keys():
            self.lmp.command(
                "mass {} {}".format(map_type[key]["ref"], map_type[key]["mass"])
            )
        # Label atoms name to type (LAMMPS refuses label maps with KOKKOS on):
        if not self.kokkos:
            self.lmp.command(
                "labelmap atom "
                + " ".join(f"{int(e['ref'])} {key}" for key, e in map_type.items())
            )

    @lammps_error_handler
    def initialize_potential(self) -> None:
        """Set ``pair_style`` and ``pair_coeff`` from the config."""
        pair_style = self.config.pair_style
        if self.search_instance:
            pair_style = search_pair_style(self.config)
        elif self.group_instance:
            pair_style = getattr(self.config, "group_pair_style", None) or pair_style
        self.lmp.command("pair_style {}".format(pair_style))
        for pair_coeff in self.config.pair_coeff:
            self.lmp.command("pair_coeff {}".format(pair_coeff))

    @lammps_error_handler
    def get_positions(self) -> np.ndarray | None:
        """Return the positions on rank 0, None on other ranks."""
        result = self.lmp.gather_atoms("x", 1, 3)
        if self._is_rank0:
            # convert ctype positions into a numpy array
            result = np.ctypeslib.as_array(result)
            result = np.reshape(result, (-1, 3))
            return self._positions_from_lammps(positions=result)
        else:
            return None

    @lammps_error_handler
    def set_positions(self, positions: np.ndarray) -> None:
        """Set the atomic positions."""
        positions = self._positions_to_lammps(positions=positions)
        positions = positions.flatten().astype(np.float64)
        positions = np.ascontiguousarray(positions)
        # Pass the array's buffer; the local name keeps it alive during the call.
        buffer = positions.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.lmp.scatter_atoms("x", 1, 3, buffer)
        if self.comm is not None and self.comm.Get_size() > 1:
            # The coordinates changed in place. The next run hands an atom only to
            # a neighbouring domain, and loses one that went further. A displacement
            # of zero hands every atom to its domain, however far that is. It also
            # wraps the coordinates, so they are set again.
            self.lmp.command("displace_atoms all move 0 0 0 units box")
            self.lmp.scatter_atoms("x", 1, 3, buffer)

    @lammps_error_handler
    def get_total_energy(
        self, positions: np.ndarray = None, recompute: bool = True
    ) -> float | None:
        """Return the total energy on rank 0, None on other ranks."""
        if positions is not None:
            self.set_positions(positions=positions)
        # Get total energy
        if recompute:
            self.lmp.command("run 0 post no")
        result = self.lmp.get_thermo("etotal")
        if self._is_rank0:
            return result
        else:
            return None

    @lammps_error_handler
    def get_potential_energy(
        self, positions: np.ndarray = None, recompute: bool = True
    ) -> float | None:
        """Return the potential energy on rank 0, None on other ranks."""
        if positions is not None:
            self.set_positions(positions=positions)

        # Check if compute exists
        define_compute = self._has_compute("c_pe")

        if not define_compute:
            self.lmp.command("compute c_pe all pe")

        # If run to get up-to-date value
        if recompute:
            self.lmp.command("run 0 post no")
        result = self.lmp.extract_compute("c_pe", 0, 0)

        if self._is_rank0:
            return result
        return None

    def _gather_forces(self) -> np.ndarray | None:
        """Gather collectively in pyKMC order and frame on rank 0, else return None."""
        # LAMMPS id i + 1 maps to pyKMC row i. Undo the rotation for forces too.
        result = self.lmp.gather_atoms("f", 1, 3)
        if not self._is_rank0:
            return None
        forces = np.reshape(np.ctypeslib.as_array(result), (-1, 3))
        return self._positions_from_lammps(positions=forces)

    @lammps_error_handler
    def get_forces(self, positions: np.ndarray | None = None) -> np.ndarray | None:
        """Evaluate all forces and return them on rank 0.

        Each rank must pass the same (N, 3) positions in pyKMC order and frame
        or use None for the current LAMMPS positions. Each call reevaluates the
        potential. Rank 0 gets (N, 3) forces in eV/Å in pyKMC order and frame.
        Other ranks get None.
        """
        if positions is not None:
            self.set_positions(positions=positions)
        self.lmp.command("run 0 post no")
        return self._gather_forces()

    @lammps_error_handler
    def get_energy_and_forces(
        self, positions: np.ndarray | None = None
    ) -> tuple[float, np.ndarray] | None:
        """Evaluate potential energy and forces together and return them on rank 0.

        Each rank must pass the same (N, 3) positions in pyKMC order and frame
        or use None for the current LAMMPS positions. Rank 0 gets the potential
        energy in eV as in ``get_potential_energy`` and (N, 3) forces in eV/Å
        in pyKMC order and frame. Other ranks get None.
        """
        if positions is not None:
            self.set_positions(positions=positions)
        self.lmp.command("run 0 post no")
        energy = self.lmp.get_thermo("pe")
        forces = self._gather_forces()
        if self._is_rank0:
            return energy, forces
        return None

    @lammps_error_handler
    def minimize(self, positions: np.ndarray = None) -> None:
        """Minimize the energy with ``min_style`` and ``minimize`` from the config."""
        if positions is not None:
            self.set_positions(positions=positions)
        self.lmp.command("min_style {}".format(self.config.min_style))
        self.lmp.command("minimize {}".format(self.config.minimize))

    @lammps_error_handler
    def get_types(self) -> list[str]:
        """Not available yet, raise NotImplementedError."""
        # get_category_keywords does not exist — disabled temporarily
        # int_types = self.lmp.gather_atoms("type", 0, 1)
        # labels = self.lmp.get_category_keywords("typelabel")
        # return [labels[t - 1] for t in int_types]
        raise NotImplementedError("get_types is temporarily disabled")

    # ------------------------------------------------------------------
    # Frozen-atom helpers
    # ------------------------------------------------------------------

    def _make_frozen_group(
        self,
        config: Config,
        positions: np.ndarray | None = None,
        types: list[str] | np.ndarray | None = None,
        atom_map: np.ndarray | None = None,
    ) -> bool:
        """Create ``g_frozen`` and return True if this instance has selected atoms."""
        # Use full-system positions. AV row i maps to atom_map[i] and LAMMPS id i + 1.
        if config.frozen_atoms is None:
            return False
        if positions is None:
            positions = self.get_positions()
        if types is None and config.frozen_atoms.types:
            raise NotImplementedError(
                "frozen_atoms by type requires types — get_types is disabled"
            )
        # Compute frozen indices on rank 0 only (positions is None on other ranks
        # when falling back to get_positions()), then broadcast before the
        # collective lmp.command so all ranks participate.
        if self._is_rank0:
            frozen_ae = AtomicEnvironment(
                style="region",
                region=config.frozen_atoms,
                positions=positions,
                atom_types=types,
            )
            frozen_indices = frozen_ae.get_atoms_with_id("in")
            if atom_map is not None:
                frozen_indices = np.flatnonzero(
                    np.isin(atom_map, frozen_indices)
                ).tolist()
        else:
            frozen_indices = None
        if self.comm is not None:
            frozen_indices = self.comm.bcast(frozen_indices, root=0)
        if not frozen_indices:
            return False
        lammps_ids = " ".join(str(i + 1) for i in frozen_indices)
        self.lmp.command(f"group g_frozen id {lammps_ids}")
        return True

    def _apply_frozen_fix(self, fix_name: str, atoms_frozen: bool) -> None:
        if atoms_frozen:
            self.lmp.command(f"fix {fix_name} g_frozen setforce 0.0 0.0 0.0")

    def _remove_frozen_fix(self, fix_name: str, atoms_frozen: bool) -> None:
        if atoms_frozen:
            self.lmp.command(f"unfix {fix_name}")

    def _delete_frozen_group(self, atoms_frozen: bool) -> None:
        if atoms_frozen:
            self.lmp.command("group g_frozen delete")

    # ------------------------------------------------------------------
    # Minimization
    # ------------------------------------------------------------------

    @lammps_error_handler
    def minimize_with_results(
        self,
        positions: np.ndarray | None = None,
        config: Config | None = None,
        types: list[str] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, float] | None:
        """Minimize and return (positions, total_energy). Pass config and types to enable frozen-atom support."""
        if positions is not None:
            self.set_positions(positions=positions)
        atoms_frozen = (
            self._make_frozen_group(config, positions, types)
            if config is not None
            else False
        )
        self._apply_frozen_fix("f_frozen_min", atoms_frozen)
        self.minimize()
        self._remove_frozen_fix("f_frozen_min", atoms_frozen)
        self._delete_frozen_group(atoms_frozen)
        new_positions = self.get_positions()
        total_energy = self.get_total_energy(recompute=False)
        if self._is_rank0:
            return new_positions, total_energy
        else:
            return None

    @lammps_error_handler
    def minimize_freeze_core(self, core_idx: list[int] | np.ndarray | None) -> None:
        """Freeze directly translated atoms and minimize to relax surrounding atoms."""
        if core_idx is not None:
            core_ids = [idx + 1 for idx in core_idx]
            self.lmp.command(f"group frozen_group id {' '.join(map(str, core_ids))}")
            self.lmp.command("fix freeze frozen_group setforce 0.0 0.0 0.0")
            self.lmp.command(f"min_style {self.config.min_style}")
            self.lmp.command(f"minimize {self.config.frz_min}")
            self.lmp.command("unfix freeze")
            self.lmp.command("group frozen_group delete")

    # ------------------------------------------------------------------
    # pARTn search and refinement
    # ------------------------------------------------------------------

    def _start_partn(self, config: Config, dmax: float, atoms_frozen: bool) -> None:
        """Install the selected driver for one search or refinement attempt."""
        assert config.partn is not None
        mode = config.partn.fire_mode
        if mode == "fire/artn" and not self.lmp.has_style("minimize", mode):
            raise RuntimeError(
                "The loaded pARTn plugin lacks min_style fire/artn. "
                "Rebuild a plugin that has it or set [pARTn] fire_mode = fire."
            )
        if config.partn.neighbor_skin is not None:
            self.lmp.command(f"neighbor {config.partn.neighbor_skin} bin")
        if mode == "next_displ":
            return
        self.lmp.command(f"fix 10 all artn dmax {dmax}")
        self._apply_frozen_fix("f_frozen_post", atoms_frozen)
        self.lmp.command(f"min_style {mode}")

    def _run_partn(
        self, artn: Any, config: Config, limit: int, atoms_frozen: bool
    ) -> None:
        """Run one attempt of at most ``limit`` force evaluations."""
        assert config.partn is not None
        if config.partn.fire_mode == "next_displ":
            from .partn_step import run_steps

            run_steps(self.lmp, artn, self.comm, limit)
            return
        self.lmp.command(f"minimize 1e-6 1e-8 10000 {limit}")
        self.lmp.command("unfix 10")
        self._remove_frozen_fix("f_frozen_post", atoms_frozen)

    @lammps_error_handler
    @_quiet_search()
    def partn_search(
        self,
        config: Config,
        central_atom_idx: int,
        positions: np.ndarray | None = None,
        cell: np.ndarray | None = None,
        types: list[str] | np.ndarray | None = None,
        rmov: float | None = None,
        rbuff: float | None = None,
        zseed: int = 0,
    ) -> Result[EventSearchOutput, ErrorInfo] | None:
        """Run a pARTn event search around ``central_atom_idx``.

        When ``rmov`` and ``rbuff`` are given, the search runs in an active
        volume of movable radius ``rmov`` and fixed buffer thickness ``rbuff``
        around the central atom; ``positions``, ``cell`` and ``types`` of the
        full system are then required.

        ``zseed`` seeds the pARTn random generator (initial push, Lanczos);
        0 lets pARTn draw its own seed.
        """
        import pypARTn  # only pARTn's search and refinement need it

        use_av = rmov is not None and rbuff is not None
        if use_av:
            atom_map, central_lammps_id = partn_search_AV(
                self, central_atom_idx, positions, cell, types, rmov, rbuff
            )
        else:
            atom_map = None
            central_lammps_id = [central_atom_idx + 1]
            if positions is not None:
                self.set_positions(positions=positions)

        artn = pypARTn.artn(engine="lmp")

        self.lmp.command(f"plugin load {artn.lib._name}")
        atoms_frozen = self._make_frozen_group(config, positions, types, atom_map)
        self._apply_frozen_fix("f_frozen_pre", atoms_frozen)
        self._start_partn(config, config.partn.dmax, atoms_frozen)

        artn.reset_input()
        artn.set("filout", "artn.out." + str(self.engine_id))
        artn.set("engine_units", "lammps/metal")
        artn.set("verbose", config.partn.verbosity)
        artn.set("struc_format_out", "none")
        artn.set("delr_thr", config.partn.delr_thr)
        artn.set("lpush_final", True)
        artn.set("lmove_nextmin", False)
        artn.set("zseed", zseed)
        artn.set("push_mode", config.partn.push_mode)
        if config.partn.push_mode == "rad":
            artn.set("push_dist_thr", config.partn.push_dist_thr)
        artn.set("push_step_size", config.partn.push_step_size)
        artn.set("push_ids", central_lammps_id)
        artn.set("ninit", config.partn.ninit)
        artn.set("lanczos_min_size", config.partn.lanczos_min_size)
        artn.set("lanczos_max_size", config.partn.lanczos_max_size)
        artn.set("lanczos_disp", config.partn.lanczos_disp)
        artn.set("lanczos_eval_conv_thr", config.partn.lanczos_eval_conv_thr)
        artn.set("eigval_thr", config.partn.eigval_thr)
        artn.set("eigen_step_size", config.partn.eigen_step_size)
        artn.set("nsmooth", config.partn.nsmooth)
        artn.set("neigen", config.partn.neigen)
        artn.set("alpha_mix_cr", config.partn.alpha_mix_cr)
        artn.set("nnewchance", config.partn.nnewchance)
        if config.partn.nperp is not None:
            artn.set("nperp", config.partn.nperp)
        if config.partn.nperp_limitation is not None:
            artn.set("nperp_limitation", np.array(config.partn.nperp_limitation))
        else:
            artn.set("lnperp_limitation", False)
        artn.set("forc_thr", config.partn.forc_thr)
        artn.set("push_over", config.partn.push_over)
        # pARTn sets nevalf on each step and never resets it: unset it, so a
        # search that takes no step reports no force-call count.
        artn.set_data("nevalf", -1)

        self._run_partn(artn, config, config.partn.nevalf_max, atoms_frozen)
        self._remove_frozen_fix("f_frozen_pre", atoms_frozen)
        self._delete_frozen_group(atoms_frozen)

        if self._is_rank0:

            def read_distances() -> tuple[float, float]:
                return artn.extract("delr_min1"), artn.extract("delr_min2")

            def read_endpoints() -> SearchEndpoints:
                E_sad = artn.extract("etot_sad")
                E_min1 = artn.extract("etot_min1")
                E_min2 = artn.extract("etot_min2")
                min1positions = self._positions_from_lammps(artn.extract("tau_min1"))
                min2positions = self._positions_from_lammps(artn.extract("tau_min2"))
                saddlepositions = self._positions_from_lammps(artn.extract("tau_sad"))
                if use_av:
                    (
                        min1positions,
                        min2positions,
                        saddlepositions,
                        key1,
                        key2,
                    ) = position_results_AV(
                        atom_map,
                        positions,
                        cell,
                        min1positions,
                        min2positions,
                        saddlepositions,
                    )
                else:
                    # minimum image: pARTn returns wrapped coordinates and
                    # the atom that hops may cross the cell boundary
                    boxlo, boxhi, xy, yz, xz, periodicity, _ = self.lmp.extract_box()
                    lx, ly, lz = np.subtract(boxhi, boxlo)
                    box = self._positions_from_lammps(
                        np.array([[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]])
                    )
                    pbc = np.asarray(periodicity, dtype=bool)
                    key1 = move_atom(min1positions, saddlepositions, box, pbc)
                    key2 = move_atom(min2positions, saddlepositions, box, pbc)
                return SearchEndpoints(
                    e_min1=E_min1,
                    e_saddle=E_sad,
                    e_min2=E_min2,
                    min1_positions=min1positions,
                    saddle_positions=saddlepositions,
                    min2_positions=min2positions,
                    move1_atom_index=key1,
                    move2_atom_index=key2,
                )

            result = search_result(
                central_atom_index=central_atom_idx,
                error=artn.get_error(),
                read_distances=read_distances,
                read_endpoints=read_endpoints,
                delr_threshold=config.eventsearch.delr_thr,
                types=types,
            )

            # Optional details for the log and the info file (decision 18).
            # pARTn's arrays are in this instance's frame and atom order: the
            # active volume's, or the full system's before rotation.
            boxlo, boxhi, xy, yz, xz, periodicity, _ = self.lmp.extract_box()
            if use_av:

                def to_full_system(array: np.ndarray) -> np.ndarray:
                    return map_to_full_system(
                        self._positions_from_lammps(array),
                        atom_map,
                        np.zeros((len(positions), 3)),
                    )

            else:
                to_full_system = self._positions_from_lammps
            return add_search_details(
                result,
                **partn_search_details(
                    artn,
                    accepted=isinstance(result, Ok),
                    zseed=zseed,
                    cell=lammps_box(boxlo, boxhi, xy, yz, xz),
                    pbc=np.array(periodicity, dtype=bool),
                    to_full_system=to_full_system,
                ),
            )

    @lammps_error_handler
    def partn_refine(
        self,
        config: Config,
        central_atom_idx: int,
        positions: np.ndarray | None = None,
        cell: np.ndarray | None = None,
        types: list[str] | np.ndarray | None = None,
        saddle_idx: list[int] | np.ndarray | None = None,
        saddle_positions: np.ndarray | None = None,
        minimize_outer_atoms: bool = True,
        rmov: float | None = None,
        rbuff: float | None = None,
        zseed: int = 0,
    ) -> Result[EventRefinementOutput, ErrorInfo] | None:
        """Refine a saddle point with pARTn around ``central_atom_idx``.

        When ``rmov`` and ``rbuff`` are given, the refinement runs in an active
        volume of movable radius ``rmov`` and fixed buffer thickness ``rbuff``
        around the central atom, and ``E_saddle`` is the barrier relative to
        the active volume at ``positions``.

        ``zseed`` seeds the pARTn random generator; each retry starts from a
        different seed (see ``_refine_attempt_zseed``). 0 lets pARTn draw its
        own seed at every attempt.
        """
        import pypARTn  # only pARTn's search and refinement need it

        # The pre-relaxation holds [frozen_atoms] with the rcut atoms.
        frozen = (
            frozen_atom_indices(config.frozen_atoms, positions, types)
            if positions is not None
            else None
        )
        use_av = rmov is not None and rbuff is not None
        if use_av:
            E_init, atom_map, central_lammps_id = partn_refine_AV(
                self,
                config,
                central_atom_idx,
                positions,
                cell,
                types,
                saddle_idx,
                saddle_positions,
                rmov,
                rbuff,
                held_idx=frozen,
            )
        else:
            central_lammps_id = [central_atom_idx + 1]
            E_init = 0
            atom_map = None
            if positions is not None:
                self.set_positions(positions=positions)
                if minimize_outer_atoms:
                    self.minimize_freeze_core(
                        None if saddle_idx is None else np.union1d(saddle_idx, frozen)
                    )

        artn = pypARTn.artn(engine="lmp")
        self.lmp.command(f"plugin load {artn.lib._name}")
        self._set_partn_refine_input(artn, config, central_lammps_id, zseed)

        max_attempts = config.partn.r_max_attempts
        attempt = 0
        last_delr_sad = (
            None  # rank 0: saddle distance of the last attempt, if it found one
        )
        farthest = None  # and that of the atom that moved farthest, if it is limited
        atoms_frozen = self._make_frozen_group(config, positions, types, atom_map)
        self._apply_frozen_fix("f_frozen_pre", atoms_frozen)

        while attempt < max_attempts:
            exit_flag = False
            result = None
            self._start_partn(config, config.partn.r_dmax, atoms_frozen)
            self._run_partn(artn, config, config.partn.r_nevalf_max, atoms_frozen)

            error = cause = None
            if self._is_rank0:
                try:
                    result, last_delr_sad, farthest = self._read_refined(
                        artn, config, central_atom_idx, E_init, positions, atom_map
                    )
                    exit_flag = result is not None
                except Exception as exc:
                    if self.comm is None or self.comm.Get_size() == 1:
                        raise
                    error, cause = f"{type(exc).__name__}: {exc}", exc

            # The other ranks wait here, so an error of the leader has to pass as well
            if self.comm is not None:
                exit_flag, error = self.comm.bcast((exit_flag, error), root=0)
            if error is not None:
                raise RuntimeError(
                    f"Reading pARTn's refinement failed on the session leader: {error}"
                ) from cause
            if exit_flag:
                self._remove_frozen_fix("f_frozen_pre", atoms_frozen)
                self._delete_frozen_group(atoms_frozen)
                return result

            attempt += 1
            if attempt < max_attempts:
                # Start the next attempt as the first one starts. pARTn would
                # carry the last eigenvector into the next Lanczos run and keep
                # nperp at -1. reset_input frees the vector but leaves pARTn's
                # have_v1 set, so Lanczos would start from zeros; destroy()
                # clears both.
                artn.destroy()
                artn = pypARTn.artn(engine="lmp")
                self._set_partn_refine_input(
                    artn,
                    config,
                    central_lammps_id,
                    _refine_attempt_zseed(zseed, attempt),
                )

        else:
            self._remove_frozen_fix("f_frozen_pre", atoms_frozen)
            self._delete_frozen_group(atoms_frozen)
            if self._is_rank0:
                err = artn.get_error()
                return Err(
                    ErrorInfo(
                        type=ErrorType.EVENT_NOT_FOUND,
                        message="no event found",
                        details=err,
                        variables={
                            "central_atom": central_atom_idx,
                            "delr_sad": last_delr_sad,
                            "delr_sad_max": farthest,
                        },
                    )
                )
            return None

    def _read_refined(
        self,
        artn: Any,
        config: Config,
        central_atom_idx: int,
        E_init: float,
        positions: np.ndarray | None,
        atom_map: np.ndarray | list[int] | None,
    ) -> tuple[Ok[EventRefinementOutput] | None, float | None, float | None]:
        """Read one attempt on the session leader, the only rank that has its results.

        Return the saddle if it is within the distance limits, and how far it is from
        the start: the norm over all atoms, if there is a saddle, and the largest
        distance of one atom, if that is limited too.
        """
        if artn.get_error()[0] != 0:
            return None, None, None
        limits = config.partn
        delr_sad, farthest = artn.extract("delr_sad"), None
        if limits.r_delr_sad_max_thr is not None:
            farthest = self._farthest_shift(artn)
        if not delr_sad < limits.r_delr_sad_thr or not (
            farthest is None or farthest < limits.r_delr_sad_max_thr
        ):
            return None, delr_sad, farthest
        energy = artn.extract("etot_sad") - E_init
        saddle = self._positions_from_lammps(artn.extract("tau_sad"))
        if atom_map is not None:  # an active volume: the rest stays at the minimum
            whole = positions.copy()
            for i, atom_idx in enumerate(atom_map):
                whole[atom_idx] = saddle[i]
            saddle = whole
        found = EventRefinementOutput(
            central_atom_index=central_atom_idx,
            saddle_positions=saddle,
            E_saddle=energy,
            refined="T",
        )
        return Ok(found), delr_sad, farthest

    def _farthest_shift(self, artn: Any) -> float:
        """Return the largest distance of an atom between pARTn's start and its saddle."""
        start, saddle = artn.extract("tau_init"), artn.extract("tau_sad")
        boxlo, boxhi, xy, yz, xz, periodicity, _ = self.lmp.extract_box()
        cell = lammps_box(boxlo, boxhi, xy, yz, xz)
        return float(compute_delr(start, saddle, cell, np.array(periodicity, bool)))

    def _set_partn_refine_input(
        self, artn: Any, config: Any, central_lammps_id: list[int], zseed: int
    ) -> None:
        """Reset pARTn's input and set the refinement's keys."""
        artn.reset_input()
        artn.set("filout", "artn.out." + str(self.engine_id))
        artn.set("engine_units", "lammps/metal")
        artn.set("verbose", config.partn.verbosity)
        artn.set("struc_format_out", "none")
        artn.set("delr_thr", config.partn.delr_thr)
        artn.set("lpush_final", False)
        artn.set("lmove_nextmin", False)
        artn.set("zseed", zseed)
        artn.set("push_mode", config.partn.r_push_mode)
        if config.partn.r_push_mode == "rad":
            artn.set("push_dist_thr", config.partn.r_push_dist_thr)
        artn.set("push_step_size", config.partn.r_push_step_size)
        artn.set("push_ids", central_lammps_id)
        artn.set("ninit", config.partn.r_ninit)
        artn.set("lanczos_min_size", config.partn.r_lanczos_min_size)
        artn.set("lanczos_max_size", config.partn.r_lanczos_max_size)
        artn.set("lanczos_disp", config.partn.r_lanczos_disp)
        artn.set("lanczos_eval_conv_thr", config.partn.r_lanczos_eval_conv_thr)
        artn.set("eigval_thr", config.partn.r_eigval_thr)
        artn.set("eigen_step_size", config.partn.r_eigen_step_size)
        artn.set("nsmooth", config.partn.r_nsmooth)
        artn.set("neigen", config.partn.r_neigen)
        artn.set("alpha_mix_cr", config.partn.r_alpha_mix_cr)
        artn.set("nnewchance", config.partn.r_nnewchance)
        if config.partn.r_nperp is not None:
            artn.set("nperp", config.partn.r_nperp)
        if config.partn.r_nperp_limitation is not None:
            artn.set("nperp_limitation", np.array(config.partn.r_nperp_limitation))
        else:
            artn.set("lnperp_limitation", False)
        artn.set("forc_thr", config.partn.r_forc_thr)
