"""KMC Simulation Initialization Module.

This module contains the `Initializer` class, which takes a reference to a `KMC` object
and sets up its attributes necessary for running the simulation.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .kmc import KMC
from .log import LogKMC, LOGGING_CONFIG
from .system import System
from .neighbors_list import NeighborsList
from .atomic_environment import AtomicEnvironment
from .event_table import ReferenceEventTable
from .rate_constant import RateConstant
from .eventsearch import EventSearch
from .eventsearch.strategies.py_artn import ignored_partn_parameters
from .bias import DirectionBias, PointBias, TopoBias
from ase.data import chemical_symbols
import pickle


def _elements_from_pair_coeff(pair_coeff: str | None) -> list[str] | None:
    """Extract element symbols (in LAMMPS type order) from a pair_coeff string.

    e.g. ``"* * Ni_v6_2.0.eam Ni"`` -> ``["Ni"]``;
    ``"* * FeNiCr.eam Fe Ni Cr"`` -> ``["Fe", "Ni", "Cr"]``. Returns None when no
    element symbols can be parsed (e.g. an empty or MTP-style pair_coeff).
    """
    if not pair_coeff:
        return None
    elements = [tok for tok in str(pair_coeff).split() if tok in chemical_symbols]
    return elements or None


class Initializer:
    """Initializer for the KMC class.

    Parameters
    ----------
    kmc : KMC
        KMC object initialized based on its configuration.

    """

    def __init__(self, kmc: "KMC") -> None:
        self.kmc = kmc

    def initialize(self) -> None:
        """Initialize the entire KMC object before starting the simulation."""
        self.initialize_loggers()
        self.initialize_system()
        self.initialize_engine()
        self.initialize_neighbors_list()
        self.initialize_atomic_environments()
        self.initialize_rate_constant()
        self.initialize_event_search()
        self.log_ignored_refine_settings()
        self.initialize_reference_table()
        self._initialize_visited_environments()
        self.initialize_bias()

        self.kmc.loggers.new_line("log")
        self.kmc.loggers.info("log", "===========================")
        self.kmc.loggers.info("log", "= Starting KMC simulation =")
        self.kmc.loggers.info("log", "===========================")

        if self.kmc.config.control.restart_file is None:
            self.kmc.loggers.table_line_info_kmc(
                "output", 0, 0.0, 0.0, self.kmc.total_energy
            )
        else:
            self.kmc.loggers.info("log", ":=> Restarting")

    def initialize_loggers(self) -> None:
        """Initialize the loggers and create their files."""
        self.kmc.loggers = LogKMC(
            LOGGING_CONFIG, verbosity=self.kmc.config.control.verbosity
        )
        self.kmc.loggers.title("log")
        self.kmc.loggers.write_build_info("log")
        self.kmc.loggers.write_parameters("log", self.kmc.config)
        self.log_refine_region()
        if self.kmc.config.control.restart_file is None:
            self.kmc.loggers.output_file_header(
                "output", disp_thr=self.kmc.config.control.disp_thr
            )
            self.kmc.loggers.events_file_header(
                "events",
                preselect_directions=self.kmc.config.reconstruction.preselect_directions,
            )

    def initialize_system(self) -> None:
        """Read and initialize the system from the intial configuration file."""
        self.kmc.loggers.info(
            "log",
            ":=> Reading initial configuration file : {}".format(
                self.kmc.config.control.initial_config
            ),
        )
        pair_coeff = getattr(self.kmc.config.lammps, "pair_coeff", None)
        self.kmc.system = System.create_from_file(
            self.kmc.config.control.initial_config,
            elements=_elements_from_pair_coeff(pair_coeff),
        )
        self.check_open_axes()

    def check_open_axes(self) -> None:
        """Refuse a basin run in a cell with an open axis; warn once without basins.

        Basin states are built and compared as if every axis were periodic
        (issue 201), so a basin run in such a cell stops here, before an engine
        starts. Without basins the run goes on with one warning: neighbour
        lists and stored events treat the open axis as periodic too.
        """
        open_axes = [
            name
            for name, periodic in zip("xyz", self.kmc.system.pbc, strict=True)
            if not periodic
        ]
        if not open_axes:
            return
        axes = ", ".join(open_axes)
        if self.kmc.config.control.basin:
            raise ValueError(
                f"[Control] basin = True is not supported in a cell with an open "
                f"axis ({axes}), until issue 201 is fixed. Basin states are built "
                "and compared as if every axis were periodic, so an atom can be "
                "moved through the open face or two states merged across it. Set "
                "basin = False, or declare the axis periodic in the initial "
                "configuration and leave a vacuum gap larger than the cutoffs. See "
                "docs/known_issues.md."
            )
        self.kmc.loggers.warning(
            "log",
            f"The cell has an open axis ({axes}). Neighbour lists and stored "
            "events still treat it as periodic, so atoms on opposite faces can "
            "pair. Keep the vacuum gap larger than [AtomicEnvironment] rnei and "
            "rcut and any active-volume radius. See docs/known_issues.md.",
        )

    def initialize_engine(self) -> None:
        """Start and initialize the engine workers (local and group)."""
        system = self.kmc.system
        self.kmc.manager.broadcast("start")
        self.kmc.manager.broadcast("initialize_parameters")
        self.kmc.manager.broadcast(
            "initialize_system",
            types=system.types,
            positions=system.positions,
            cell=system.cell,
            pbc=system.pbc,
        )
        self.kmc.manager.broadcast("initialize_potential")
        collectives = [self.kmc.manager.submit_group]
        cache = self.kmc.config.eventcache
        if cache.enabled and cache.strategy != "direct":
            collectives.append(self.kmc.manager.submit_global)
        for submit in collectives:
            submit("start")
            submit("initialize_parameters")
            submit(
                "initialize_system",
                types=system.types,
                positions=system.positions,
                cell=system.cell,
                pbc=system.pbc,
            )
            submit("initialize_potential")

    def initialize_neighbors_list(self) -> None:
        """Construct a new Neighbors List."""
        self.kmc.loggers.info("log", ":=> Constructing Neighbors Lists")
        self.kmc.neighbors_list = NeighborsList(
            self.kmc.system,
            self.kmc.config.atomicenvironment.rnei,
            self.kmc.config.atomicenvironment.rcut,
        )

    def initialize_atomic_environments(self) -> None:
        """Construct a new Atomic Environment."""
        self.kmc.loggers.info("log", ":=> Computing Atomic Environments")
        self.kmc.atomic_environment = AtomicEnvironment(
            self.kmc.config.atomicenvironment.style,
            self.kmc.neighbors_list.neighbors_list["rnei"],
            self.kmc.neighbors_list.neighbors_list["rcut"],
            self.kmc.config.atomicenvironment.neighbors_add,
            coordination_threshold=self.kmc.config.atomicenvironment.coordination_threshold,
            types=self.kmc.system.types,
            coloring_mode=self.kmc.config.atomicenvironment.atom_coloring_mode,
        )

    def initialize_rate_constant(self) -> None:
        """Initialize the rate constant shared by the event tables."""
        rateconstant = self.kmc.config.rateconstant
        self.kmc.rate_constant = RateConstant.create(
            rateconstant.style, T=rateconstant.T, config=rateconstant
        )
        self.kmc.rate_constant.setup(
            self.kmc.config, self.kmc.manager, self.kmc.system, self.kmc.loggers
        )

    def initialize_event_search(self) -> None:
        """Use the supplied event search or build one for ``[EventSearch] style``."""
        if self.kmc.event_search is not None:
            return
        self.kmc.event_search = EventSearch.create(
            self.kmc.config.eventsearch.style, config=self.kmc.config
        )

    def log_refine_region(self) -> None:
        """Log the Python ARTn force region, or why a GPU input keeps pARTn."""
        config = self.kmc.config
        if getattr(config.eventsearch, "defect_volume_mode", "off") != "off":
            forces = (
                "full"
                if config.eventsearch.py_artn_forces == "full"
                else "automatic crop"
            )
            region = f"defect {config.eventsearch.defect_volume_mode} ({forces})"
        elif not config.eventsearch.active_volume:
            return
        else:
            region = config.py_artn_force_region
        if "py_artn" in (config.eventsearch.style, config.eventsearch.refine_style):
            self.kmc.loggers.info("log", f"Python ARTn force region = {region}")
        if (
            config.eventsearch.refine_style == "partn"
            and "refine_style" not in config.eventsearch.model_fields_set
            and config.lammps is not None
            and config.lammps.search_uses_kokkos_gpu
        ):
            self.kmc.loggers.info(
                "log",
                "The search instance requests a Kokkos GPU but cannot minimize "
                f"under KOKKOS ([Lammps] min_style = {config.lammps.min_style}), so "
                "pARTn refines. Python ARTn refines on the active volume with "
                "min_style = cg and -sf kk in search_cmdargs.",
            )

    def log_ignored_refine_settings(self) -> None:
        """Log ignored pARTn settings once for a Python ARTn refiner.

        With Python ARTn search, the first submission reports them instead.
        """
        eventsearch = self.kmc.config.eventsearch
        if eventsearch.refine_style != "py_artn" or eventsearch.style == "py_artn":
            return
        ignored = ignored_partn_parameters(
            self.kmc.config.partn, eventsearch.style, "py_artn"
        )
        if ignored:
            self.kmc.loggers.warning(
                "log",
                "[EventSearch] refine_style = py_artn ignores these [pARTn] settings: "
                + "; ".join(f"{name} = {why}" for name, why in ignored.items()),
            )

    def initialize_reference_table(self) -> None:
        """Initialize the Reference Event Table."""
        if self.kmc.config.control.reference_table is not None:
            self.kmc.loggers.info(
                "log",
                ":=> Reading Reference table file {}".format(
                    self.kmc.config.control.reference_table
                ),
            )
        else:
            self.kmc.loggers.info("log", ":=> Generate a empty reference table")
        self.kmc.reference_table = ReferenceEventTable(
            self.kmc.config,
            rate_constant=self.kmc.rate_constant,
            loggers=self.kmc.loggers,
        )

    def initialize_bias(self) -> None:
        """Instantiate the bias object from the config, or set it to None."""
        bc = self.kmc.config.bias
        if bc is None or not self.kmc.config.control.bias:
            self.kmc.bias = None
            return
        match bc.style:
            case "direction":
                self.kmc.bias = DirectionBias(
                    bc.direction,
                    bc.atom_indices,
                    bc.threshold,
                    mode=bc.mode,
                    bias_weight=bc.bias_weight,
                    pass_unlisted=bc.pass_unlisted,
                    require_center=bc.require_center,
                    thr_boost=bc.thr_boost,
                )
            case "point":
                self.kmc.bias = PointBias(
                    bc.target_point,
                    bc.atom_indices,
                    bc.threshold,
                    mode=bc.mode,
                    bias_weight=bc.bias_weight,
                    pass_unlisted=bc.pass_unlisted,
                    require_center=bc.require_center,
                    thr_boost=bc.thr_boost,
                )
            case "topo":
                self.kmc.bias = TopoBias(
                    bc.atom_source_idx,
                    self.kmc.atomic_environment,
                    atom_target_idx=bc.atom_target_idx,
                    direction=bc.direction,
                    threshold=bc.threshold,
                    mode=bc.mode,
                    bias_weight=bc.bias_weight,
                    pass_unlisted=bc.pass_unlisted,
                    thr_boost=bc.thr_boost,
                )

    def _initialize_visited_environments(self) -> None:
        """Initialize visited environment from file if specified, else initialize as {'crystal'}."""
        if self.kmc.config.control.visited_environments is not None:
            self.kmc.loggers.info(
                "log",
                ":=> Initiating visited environment from file {}".format(
                    self.kmc.config.control.visited_environments
                ),
            )
            try:
                with open(self.kmc.config.control.visited_environments, "rb") as file:
                    loaded_set_environments = pickle.load(file)
                self.kmc.visited_environments = loaded_set_environments
            except Exception as e:
                raise Exception("Can't read visited environment file.") from e
        else:
            self.kmc.visited_environments = set(["crystal"])
        if (
            self.kmc.config.control.visited_environments
            and not self.kmc.config.control.reference_table
        ):
            self.kmc.loggers.warning(
                "log",
                "Visited environments are read from file while no reference table was provided",
            )
