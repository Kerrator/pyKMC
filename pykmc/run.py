"""Entry point for running a Kinetic Monte Carlo (KMC) simulation.

This script parses command-line arguments to load the simulation configuration
from an input file, initializes the KMC simulation, and runs it.
"""

import argparse
import sys
import traceback
from mpi4py import MPI
from .kmc import KMC
from pykmc.factory import EngineManagerFactory
from .config import Config, check_pypartn
from . import __version__
from .eventsearch import EventSearch
from .engine.py_artn_search import with_refiner
from .engine.rust_eam import check_force_backend, ranks_per_search
from .force_predictor import check_force_predictor
from .rate_constant import RateConstant


def main() -> None:
    """Parse input arguments and launch the KMC simulation.

    The function reads a configuration file specified by the user,
    creates a `KMC` instance, and runs the simulation.

    """
    parser = argparse.ArgumentParser(prog="python -m pykmc")
    parser.add_argument(
        "--version", action="version", version="pyKMC {}".format(__version__)
    )
    parser.add_argument("-in", "--input", type=str, required=True, help="inputs file")
    args = parser.parse_args()

    # Config
    config = Config.from_ini_file(args.input)
    check_pypartn(config)
    comm = MPI.COMM_WORLD
    adaptive = config.eventcache.enabled and config.eventcache.strategy != "direct"
    if adaptive and ranks_per_search(comm.Get_size(), config.control.n_sessions) > 1:
        raise ValueError("Adaptive cache requires one rank per refinement worker")
    check_force_backend(config, comm.Get_size())
    check_force_predictor(config)
    group_size = (
        (comm.Get_size() - 1)
        if config.control.group_size == -1
        else config.control.group_size
    )
    if adaptive and group_size != comm.Get_size() - 1:
        raise ValueError("Adaptive endpoint checks require the full worker group")
    # Built on every rank: its strategy names the engine extensions the
    # engines need, and every rank builds its own engines. The Python ARTn refiner's
    # extension is added for refine_style = py_artn.
    event_search = EventSearch.create(config.eventsearch.style, config=config)
    # KMC
    # Every rank asks the rate constant for the engine extensions it needs.
    engine_extensions = RateConstant.create(
        config.rateconstant.style, T=config.rateconstant.T, config=config.rateconstant
    ).engine_extensions
    factory = EngineManagerFactory(
        engine_style=config.control.engine,
        n_workers=config.control.n_sessions,
        comm=comm,
        engine_config=config.lammps,
        group_size=group_size,
        adaptive_checks=adaptive,
        engine_extensions=[
            *with_refiner(
                event_search.engine_extensions, config.eventsearch.refine_style
            ),
            *engine_extensions,
        ],
    )
    manager = factory.launch()
    if manager is not None:  # On rank 0
        kmc = KMC(config)
        kmc.manager = manager
        kmc.event_search = event_search
        try:
            kmc._initialize()
            kmc.run()
        except SystemExit:
            pass
        except BaseException:
            # Abort ends this process before the re-raise can print anything
            traceback.print_exc()
            sys.stderr.flush()
            comm.Abort(1)
            raise


if __name__ == "__main__":
    main()
