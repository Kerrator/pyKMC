"""Prepare a new run directory for one Cu Frenkel pair. It starts no simulation.

    python scripts/prepare_cu_pair.py runs/500K-001 --initial start.xyz \\
        --temperature 500 --k0 "$K0" --seed 101 --run-id 1

K0 is the constant prefactor in ps^-1 that you chose for this temperature. The defaults
are the recommended settings. Keep --check-paths on for runs to collect: the collector
gives no estimate from a run made without it. See examples/Cu_FP/README.md.
"""

import argparse
import hashlib
import math
import random
import shutil
from io import StringIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POTENTIAL = ROOT / "examples/Cu_fcc_2049at_sia/Cu01.eam.alloy"
CELLS, LATTICE_A = 13, 3.615  # the 8,788-site demonstration cube
# Vacancy of each demonstration pair, in half lattice units from the interstitial
DEMO = {"far": (10, 10, 4), "close": (4, 2, 2)}


def skin(text: str) -> float | None:
    """Read --skin: a length in Angstroms, or ``default`` for LAMMPS's own value."""
    if text == "default":
        return None
    value = float(text)
    if not 0 < value < math.inf:
        raise ValueError("--skin must be finite and positive, or 'default'")
    return value


def make_input(args: argparse.Namespace) -> str:
    """Return the pyKMC input of a full-cell run with fresh searches."""
    positive = {"--k0": args.k0, "--temperature": args.temperature}
    for name, value in positive.items():
        if not 0 < value < math.inf:
            raise ValueError(f"{name} must be finite and positive")
    if not 0 < args.refine_thr <= 1:
        raise ValueError("use 0 < --refine-thr <= 1")
    if min(args.steps, args.sessions, args.searches, args.refine_attempts) < 1:
        raise ValueError(
            "--steps, --sessions, --searches and --refine-attempts must be positive"
        )
    if args.run_id < 0 or not 1 <= args.seed < 2**32:
        raise ValueError("--run-id must be >= 0 and --seed between 1 and 2^32 - 1")
    if (args.check_rotations or args.unique_fast) and not args.check_paths:
        raise ValueError(
            "--no-check-paths needs --no-check-rotations, --no-unique-fast and "
            "--no-unique-all"
        )
    if args.unique_all and not args.unique_fast:
        raise ValueError("--no-unique-fast needs --no-unique-all")
    skin_line = "" if args.skin is None else f"neighbor_skin = {args.skin}\n"
    return f"""[Control]
initial_config = ./initial_config.xyz
cu_pair_run_id = {args.run_id}
cu_check_paths = {args.check_paths}
cu_check_rotations = {args.check_rotations}
cu_unique_fast = {args.unique_fast}
cu_unique_all = {args.unique_all}
cu_hold = {args.hold}
refine_thr = {args.refine_thr}
refine_all = {args.refine_all}
n_steps = {args.steps}
engine = lammps
verbosity = 1
n_sessions = {args.sessions}
engine_use_rank_0 = False
seed = {args.seed}

[Lammps]
verbosity = 0
pair_style = eam/alloy
pair_coeff = * * ./Cu01.eam.alloy Cu
min_style = cg
minimize = 1e-10 1e-12 1000 1000

[AtomicEnvironment]
style = cna/graph
rnei = 3.0
rcut = 9.0

[EventSearch]
style = partn
refine_style = partn
nsearch = {args.searches}
emax_event = 5.0
emin_event = 0.001

[pARTn]
fire_mode = {args.driver}
{skin_line}verbosity = 0
forc_thr = 0.001
r_forc_thr = 0.001
lanczos_min_size = 20
lanczos_max_size = 40
nnewchance = 2
r_max_attempts = {args.refine_attempts}

[RateConstant]
style = constant
# Prefactor of every event, in inverse picoseconds.
k0 = {args.k0}
T = {args.temperature}

[PSR]
style = ira
matching_score_thr = 0.4

[IRA]
added_copies = True
kmax_factor = 2.0
"""


def to_xyz(positions: np.ndarray, length: float) -> str:
    """Return a periodic cubic Cu cell as extended XYZ."""
    from ase import Atoms
    from ase.io import write

    atoms = Atoms("Cu" * len(positions), positions, cell=[length] * 3, pbc=True)
    out = StringIO()
    write(out, atoms, format="extxyz", write_info=False, parallel=False)
    return out.getvalue()


def demo_pair(kind: str) -> str:
    """Build an unrelaxed <100> split interstitial and a vacancy in the 8,788-site cube."""
    grid = np.indices((2 * CELLS,) * 3).reshape(3, -1).T
    grid = grid[grid.sum(axis=1) % 2 == 0]
    vacancy = np.flatnonzero((grid == DEMO[kind]).all(axis=1))[0]
    x = grid * (LATTICE_A / 2)
    x[vacancy] = x[0] + [0.3 * LATTICE_A, 0.0, 0.0]
    x[0] -= [0.3 * LATTICE_A, 0.0, 0.0]
    length = CELLS * LATTICE_A
    return to_xyz(x % length, length)


def remove_atom(source: Path, seed: int) -> tuple[str, str]:
    """Delete one uniformly drawn atom of a single-interstitial LAMMPS data file."""
    from ase.io.lammpsdata import read_lammps_data

    raw = source.read_bytes()
    atoms = read_lammps_data(
        StringIO(raw.decode()), atom_style="atomic", units="metal", sort_by_id=False
    )
    count = len(atoms)
    n = round(((count - 1) / 4) ** (1 / 3)) if count else 0
    length = float(atoms.cell[0, 0])
    if n < 2 or count != 4 * n**3 + 1:
        raise ValueError("expected 4 n^3 + 1 atoms in the interstitial cell, n >= 2")
    if length <= 0 or not np.allclose(atoms.cell, length * np.eye(3)):
        raise ValueError("expected an axis-aligned cubic box")
    if not np.isfinite(atoms.positions).all() or not np.all(atoms.arrays["type"] == 1):
        raise ValueError("expected finite coordinates and a single atom type 1 (Cu)")
    if atoms.has("masses") and not np.allclose(atoms.get_masses(), 63.546, atol=0.1):
        raise ValueError("expected Cu masses")
    order = np.argsort(atoms.arrays["id"])
    if not np.array_equal(atoms.arrays["id"][order], np.arange(1, count + 1)):
        raise ValueError("expected contiguous LAMMPS atom IDs from 1")
    removed = random.Random(seed).randint(1, count)
    record = (
        f"source_sha256={hashlib.sha256(raw).hexdigest()}\n"
        f"source_atoms={count}\nremoved_lammps_id={removed}\n"
        f"generator=python.random.Random.randint\nvacancy_seed={seed}\n"
        "geometry=not minimized after the deletion\n"
    )
    return to_xyz(
        np.delete(atoms.positions[order], removed - 1, axis=0), length
    ), record


def prepare(args: argparse.Namespace) -> Path:
    """Write the input, the start, the potential and their digests to a new directory."""
    for source in (args.initial or args.sia_data, args.potential):
        if source is not None and not (source.is_file() and source.stat().st_size):
            raise ValueError(f"expected a nonempty input file: {source}")
    if (args.sia_data is None) != (args.vacancy_seed is None):
        raise ValueError("supply --sia-data and --vacancy-seed together")
    text = make_input(args)
    note = None
    if args.demo:
        xyz = demo_pair(args.demo)
    elif args.sia_data:
        xyz, note = remove_atom(args.sia_data, args.vacancy_seed)
    else:
        xyz = args.initial.read_text(encoding="utf-8")
    dest = args.destination
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "initial_config.xyz").write_text(xyz, encoding="utf-8")
    if note:
        (dest / "vacancy.txt").write_text(note, encoding="utf-8")
    shutil.copyfile(args.potential, dest / "Cu01.eam.alloy")
    (dest / "input.in").write_text(text, encoding="utf-8")
    names = ("initial_config.xyz", "Cu01.eam.alloy", "input.in")
    (dest / "cu_inputs.sha256").write_text(
        "".join(
            f"{hashlib.sha256((dest / name).read_bytes()).hexdigest()}  {name}\n"
            for name in names
        ),
        encoding="utf-8",
    )
    return dest / "input.in"


def build_parser() -> argparse.ArgumentParser:
    """Describe the options. The defaults are those of the guide."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = parser.add_argument
    flag = argparse.BooleanOptionalAction
    add("destination", type=Path, help="new run directory")
    geometry = parser.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--initial", type=Path, help="Cu pair start, periodic XYZ")
    geometry.add_argument(
        "--sia-data",
        type=Path,
        help="relaxed LAMMPS data file with one interstitial. One atom is deleted",
    )
    geometry.add_argument(
        "--demo", choices=sorted(DEMO), help="built-in software check"
    )
    add("--vacancy-seed", type=int, help="seed of the deletion, with --sia-data")
    add("--temperature", type=float, required=True, help="K")
    add("--k0", type=float, required=True, help="constant prefactor, ps^-1")
    add("--seed", type=int, required=True, help="nonzero, different for every run")
    add("--run-id", type=int, required=True, help="number of the trajectory")
    add("--steps", type=int, default=50000, help="step cap (50000)")
    add("--sessions", type=int, default=4, help="workers, one less than ranks (4)")
    add("--searches", type=int, default=20, help="searches per new environment (20)")
    add(
        "--driver",
        choices=["fire/artn", "fire", "next_displ"],
        default="fire/artn",
        help="pARTn driver (fire/artn). next_displ is experimental",
    )
    add(
        "--skin",
        type=skin,
        default=0.5,
        help="neighbour skin of LAMMPS in Angstroms (0.5), or 'default' for its own 2.0",
    )
    add(
        "--refine-attempts",
        type=int,
        default=5,
        help="tries per refinement (5). Fewer can lose an exit that a later try finds",
    )
    add("--refine-thr", type=float, default=0.9999, help="rate to refine (0.9999)")
    add(
        "--refine-all",
        action="store_true",
        help="reference run: try to refine every placement, whatever its rate. Slow",
    )
    add("--check-paths", action=flag, default=True, help="needed for an estimate (on)")
    add("--check-rotations", action=flag, default=True, help="audit far rotations (on)")
    add(
        "--unique-fast",
        action=flag,
        default=True,
        help="judge failed placements, try to thin an overfull distant list (on)",
    )
    add(
        "--unique-all",
        action=flag,
        default=True,
        help="drop verified copies (on). If off, any left after thinning flag the list",
    )
    add(
        "--hold",
        action=flag,
        default=True,
        help="with --check-paths, end a run at a flagged list or failed draw (on)",
    )
    add("--potential", type=Path, default=POTENTIAL, help="Cu01 EAM/alloy table")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Prepare one run and say how many ranks it needs."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        path = prepare(args)
    except (OSError, ValueError, RuntimeError, KeyError, StopIteration) as exc:
        parser.error(str(exc))
    print(f"Prepared {path} for {args.sessions + 1} MPI ranks.")


if __name__ == "__main__":
    main()
