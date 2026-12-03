"""The Rust EAM force backend (`pykmc.engine.rust_eam`): its numbers and start-up checks.

The agreement test needs the library, built with ``PYKMC_BUILD_RUST_EAM=1``,
and LAMMPS with ``pair_style eam/alloy``. The start-up checks need neither.
"""

import re
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pykmc.config import Config
from pykmc.engine import rust_eam

DATA = Path(__file__).resolve().parents[1] / "data"
POTENTIAL = DATA / "Ni_v6_2.0_LKBeland2016.eam"  # cutoff 6.5 A
INPUT = DATA / "input.in"


def _ni(repeat: int = 5, seed: int = 3) -> Atoms:
    """An fcc Ni cell with one vacancy and every atom a little off its site."""
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((repeat,) * 3)
    del atoms[0]
    rng = np.random.default_rng(seed)
    atoms.positions += rng.uniform(-0.05, 0.05, size=atoms.positions.shape)
    return atoms


@dataclass
class _LammpsConfig:
    pair_style: str = "eam/alloy"
    pair_coeff: list[str] = field(default_factory=lambda: [f"* * {POTENTIAL} Ni"])
    min_style: str = "cg"
    minimize: str = "1e-6 1e-8 1000 10000"
    frz_min: str = "1e-4 1e-6 100 1000"
    verbosity: int = 0


def test_rust_matches_lammps_through_list_refreshes_and_rebuilds() -> None:
    """Rust energy and movable forces equal LAMMPS eam/alloy's, also after a list update.

    Each geometry is evaluated by one evaluator in turn: within the skin, past
    half the skin (the movable pairs are listed again) and with a background
    atom moved (the evaluator is rebuilt). Background atoms get zero force.

    The Rust library check skips only where the library file is absent; a
    file that does not load fails. The test also skips where LAMMPS's Python
    module or its eam/alloy pair style is unavailable.

    Gap: lint runs no code, and the ratchet variant compares step-1 counters
    of a whole run, only where the library is built.
    """
    missing = rust_eam.missing_library_message()
    if missing and not rust_eam.library_path().is_file():
        pytest.skip(missing)
    if missing:  # a file is there but unusable: a broken build, not a skip
        pytest.fail(missing)
    lammps = pytest.importorskip("lammps", reason="needs LAMMPS's Python module")
    from mpi4py import MPI

    from pykmc.engine import Engine

    probe = lammps.lammps(
        comm=MPI.COMM_SELF, cmdargs=["-log", "none", "-screen", "none"]
    )
    has_eam = probe.has_style("pair", "eam/alloy")
    probe.close()
    if not has_eam:
        pytest.skip("needs LAMMPS built with pair_style eam/alloy (MANYBODY)")

    atoms = _ni()
    offsets = atoms.positions - atoms.positions[100]
    offsets -= atoms.cell.lengths() * np.rint(offsets / atoms.cell.lengths())
    movable = np.linalg.norm(offsets, axis=1) < 6.0
    background = np.flatnonzero(~movable)[0]
    steps = [np.zeros(3), np.array([0.1, 0, 0]), np.array([0.3, 0.05, 0])]
    geometries = [atoms.positions + np.where(movable[:, None], s, 0) for s in steps]
    moved = geometries[-1].copy()
    moved[background] += [0.05, 0, 0]
    geometries.append(moved)

    engine = Engine.create("lammps", config=_LammpsConfig(), comm=None)
    engine.start()
    engine.initialize_parameters()
    engine.initialize_system(
        types=atoms.get_chemical_symbols(),
        positions=atoms.positions,
        cell=atoms.cell,
        pbc=atoms.pbc,
    )
    engine.initialize_potential()
    evaluator = rust_eam.FixedBackgroundEAM(
        rust_eam.library_path(),
        POTENTIAL,
        atoms.cell,
        atoms.pbc,
        atoms.get_chemical_symbols(),
        movable,
    )
    with closing(evaluator):
        for x in geometries:
            energy, forces = evaluator(x)
            expected_energy, expected = engine.get_energy_and_forces(positions=x)
            assert energy == pytest.approx(expected_energy, abs=1e-8)
            np.testing.assert_allclose(
                forces[movable], expected[movable], rtol=0, atol=1e-9
            )
            assert not forces[~movable].any()
    engine.close()
    assert evaluator.mass_amu == pytest.approx(58.71)
    assert evaluator.stats["local_refreshes"] >= 1
    assert evaluator.stats["frozen_change_rebuilds"] >= 1


def _start_up(
    tmp_path: Path,
    atoms: Atoms,
    potential: Path = POTENTIAL,
) -> Config:
    """tests/data/input.in on ``atoms`` and ``potential``, with the Rust backend."""
    atoms.write(tmp_path / "initial.xyz")
    text = (
        INPUT.read_text()
        .replace(
            "style = partn\n",
            "style = py_artn\nrefine_style = py_artn\npy_artn_force_backend = rust\n",
        )
        .replace("./initial_config.xyz", str(tmp_path / "initial.xyz"))
        .replace("./tests/data/Ni_v6_2.0_LKBeland2016.eam", str(potential))
    )
    (tmp_path / "input.in").write_text(text)
    return Config.from_ini_file(str(tmp_path / "input.in"))


def _two_element_setfl(tmp_path: Path) -> Path:
    path = tmp_path / "NiCr.eam.alloy"
    header = POTENTIAL.read_text().splitlines()[:5]
    header[3] = "2 Ni Cr"
    path.write_text("\n".join(header) + "\n")
    return path


def _two_species() -> Atoms:
    atoms = _ni()
    atoms.symbols[:10] = "Cr"
    return atoms


def _skewed() -> Atoms:
    atoms = _ni()
    atoms.set_cell(atoms.cell + [[0, 0, 0], [1.0, 0, 0], [0, 0, 0]])
    return atoms


def _slab() -> Atoms:
    atoms = _ni()
    atoms.pbc = [True, True, False]
    return atoms


def _with_header(tmp_path: Path, line: int, text: str) -> Path:
    """The Ni potential with header line ``line`` (0-based) replaced by ``text``."""
    lines = POTENTIAL.read_text().splitlines()
    lines[line] = text
    path = tmp_path / f"header{line}.eam"
    path.write_text("\n".join(lines) + "\n")
    return path


def _conflicting_units(tmp_path: Path) -> Path:
    """The Ni potential tagged ``UNITS: metal`` on its first line, ``real`` on its second."""
    lines = POTENTIAL.read_text().splitlines()
    lines[:2] = ["UNITS: metal", "UNITS: real"]
    path = tmp_path / "conflicting_units.eam"
    path.write_text("\n".join(lines) + "\n")
    return path


def _offset_counts(tmp_path: Path) -> Path:
    # nrho + 2 nr = 30 - 10 = 20 values: a negative count offsets the other.
    lines = POTENTIAL.read_text().splitlines()
    path = tmp_path / "offset.eam"
    header = [*lines[:4], "30 0.002 -5 0.00065 6.5", lines[5]]
    path.write_text("\n".join(header) + "\n" + "1.0\n" * 20)
    return path


def _short_table(tmp_path: Path) -> Path:
    lines = POTENTIAL.read_text().splitlines()
    path = tmp_path / "short.eam"
    path.write_text("\n".join(lines[:-1]) + "\n")
    return path


@pytest.mark.parametrize(
    ("world_size", "atoms", "potential", "library", "refused"),
    [
        (2, _ni, None, "stub", None),
        (3, _ni, None, "stub", "up to 2 ranks"),
        (2, _ni, _two_element_setfl, "stub", "one species; .* has 2 \\(Ni Cr\\)"),
        (2, _ni, _offset_counts, "stub", "nr = -5; a table needs at least 4 points"),
        (
            2,
            _ni,
            lambda tmp: _with_header(tmp, 4, "10001 0.002 10001 0 6.5"),
            "stub",
            "dr = 0.0; it must be positive",
        ),
        (2, _ni, _short_table, "stub", "expected 10001 \\+ 2 x 10001 = 30003"),
        (
            2,
            _ni,
            lambda tmp: _with_header(tmp, 0, "UNITS: real"),
            "stub",
            "metal units, .* declares UNITS: real",
        ),
        (
            2,
            _ni,
            _conflicting_units,
            "stub",
            "metal units, .* declares UNITS: metal, real",
        ),
        (2, _two_species, None, "stub", "one species; .* has 2 \\(Cr Ni\\)"),
        (2, _skewed, None, "stub", "orthorhombic cell, periodic along x, y and z"),
        (2, _slab, None, "stub", "orthorhombic cell, periodic along x, y and z"),
        (2, lambda: _ni(repeat=3), None, "stub", "under half the shortest box length"),
        (2, _ni, None, "absent", "is not built .*PYKMC_BUILD_RUST_EAM=1"),
        (2, _ni, None, "empty", "does not load .*PYKMC_BUILD_RUST_EAM=1"),
    ],
    ids=[
        "supported",
        "two_ranks",
        "two_element_file",
        "offset_counts",
        "zero_dr",
        "short_table",
        "units_real",
        "units_conflicting",
        "two_species",
        "skewed",
        "slab",
        "small_box",
        "library_absent",
        "library_empty",
    ],
)
def test_start_up_refuses_what_the_rust_backend_cannot_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    atoms,  # noqa: ANN001
    potential,  # noqa: ANN001
    library: str,
    refused: str | None,
) -> None:
    """Start-up passes a supported Rust-backend run and names why it refuses the rest.

    ``library``: "stub" passes the library check, "absent" and "empty" put no
    file, or an empty one, where the library should be; the message must then
    name PYKMC_BUILD_RUST_EAM=1.

    Gap: the ratchet runs supported inputs only, and skips the Rust variant
    without the library; these need the structure, potential and library files
    or the MPI size, which `Config` does not read.
    """
    if library == "stub":
        monkeypatch.setattr(rust_eam, "missing_library_message", lambda: None)
    else:
        path = tmp_path / "libfixed_background_eam.so"
        if library == "empty":
            path.touch()
        monkeypatch.setattr(rust_eam, "library_path", lambda: path)
    config = _start_up(
        tmp_path, atoms(), POTENTIAL if potential is None else potential(tmp_path)
    )
    if refused is None:
        rust_eam.check_force_backend(config, world_size)
        return
    with pytest.raises(ValueError) as refusal:
        rust_eam.check_force_backend(config, world_size)
    assert re.search(refused, str(refusal.value), re.S), str(refusal.value)
