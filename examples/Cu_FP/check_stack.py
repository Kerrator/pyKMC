"""Check the files and native features a Cu pair run needs. It runs no simulation.

    python examples/Cu_FP/check_stack.py

Run it once per machine, in the environment and shell of the job, without mpirun.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
POTENTIAL_SHA256 = "d37a9af9a299c48dface00728c9f853e8d2a724a926b81a91d1ac8ee4701bd88"


def digest(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources() -> None:
    """Require this checkout's Python files in the imported pyKMC. Ignore extra ones."""
    import pykmc

    source, used = ROOT / "pykmc", Path(pykmc.__file__).resolve().parent
    print(f"pyKMC {getattr(pykmc, '__version__', '(no version)')} from {used}")
    for path in source.rglob("*.py"):
        other = used / path.relative_to(source)
        if not other.is_file() or other.read_bytes() != path.read_bytes():
            raise SystemExit(
                f"{other} differs from this checkout. Install it again, or put the "
                "checkout first on PYTHONPATH."
            )


def check_input(driver: str) -> None:
    """Parse the default input of the preparation script, with every check on."""
    from pykmc.config import Config

    sys.path.append(str(ROOT))  # only now, so it cannot hide another pyKMC
    from scripts.prepare_cu_pair import POTENTIAL, build_parser, make_input

    if digest(POTENTIAL) != POTENTIAL_SHA256:
        raise SystemExit(f"{POTENTIAL} is not the Cu01 table of this example")
    options = "run --demo far --temperature 500 --k0 1 --seed 1 --run-id 0"
    args = build_parser().parse_args([*options.split(), "--driver", driver])
    Path("input.in").write_text(make_input(args), encoding="utf-8")
    control = Config.from_ini_file("input.in").control
    if not (control.cu_check_paths and control.cu_unique_fast):
        raise SystemExit("The preparation script left a check off")
    print(f"Potential and default input with {driver}: ok")


def check_native(drivers: list[str]) -> None:
    """Start IRA, LAMMPS and pARTn, and look for the features the drivers use."""
    from mpi4py import MPI

    import ira_mod
    import lammps
    import pypARTn

    from pykmc.utils.native import ira_library, lammps_library, partn_library

    if MPI.COMM_WORLD.Get_size() != 1:
        raise SystemExit("Run this check without mpirun")
    print(MPI.Get_library_version().splitlines()[0])
    try:
        # The interface can be imported even if its library is missing
        ira_mod.IRA()
        ira_mod.SOFI()
    except (OSError, AttributeError) as exc:
        raise SystemExit(f"{ira_mod.__file__} cannot load its library: {exc}") from exc
    print(f"IRA and SOFI: ok ({ira_mod.__file__})")
    sim = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"], comm=MPI.COMM_SELF)
    try:
        artn = pypARTn.artn(engine="lmp")
        plugin = Path(artn.lib._name)
        sim.command(f"plugin load {plugin}")
        styles = [("pair", "eam/alloy"), ("compute", "cna/atom"), ("fix", "artn")]
        if "fire/artn" in drivers:
            styles.append(("minimize", "fire/artn"))
        missing = [name for kind, name in styles if not sim.has_style(kind, name)]
        if "next_displ" in drivers:
            names = ("next_displ", "fire_set", "clean")
            missing += [n for n in names if not callable(getattr(artn, n, None))]
        if missing:
            raise SystemExit(f"Missing in {plugin}: {', '.join(missing)}")
        print(f"LAMMPS {sim.version()} and {plugin}: ok with {', '.join(drivers)}")
        libraries = dict(
            lammps=lammps_library(sim), partn=partn_library(), ira=ira_library()
        )
    finally:
        sim.close()
    for name, library in libraries.items():
        if library is None:
            raise SystemExit(f"The record of a run could not name the {name} library")
        print(f"{name} SHA-256 {library['sha256']} {library['path']}")
        print(f"{name} wrapper SHA-256 {library['wrapper_sha256']}")


def main() -> None:
    """Run the three checks in a temporary directory."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--driver",
        nargs="+",
        choices=["fire/artn", "fire", "next_displ"],
        default=["fire/artn", "next_displ"],
        help="drivers to check (fire/artn next_displ)",
    )
    args = parser.parse_args()
    check_sources()
    start = Path.cwd()
    with TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            for driver in args.driver:
                check_input(driver)
            check_native(args.driver)
        finally:
            os.chdir(start)
    print("All checks passed.")


if __name__ == "__main__":
    main()
