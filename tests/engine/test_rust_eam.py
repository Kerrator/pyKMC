"""The Rust EAM force backend (`pykmc.engine.rust_eam`): its numbers and start-up checks.

The agreement test needs the library, built with ``PYKMC_BUILD_RUST_EAM=1``,
and LAMMPS with ``pair_style eam/alloy``. The start-up checks need neither.
"""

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

    Gap: lint runs no code, and the ratchet variant compares step-1 counters
    of a whole run, only where the library is built.
    """
    missing = rust_eam.missing_library_message()
    if missing:
        pytest.skip(missing)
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


@pytest.mark.parametrize(
    ("world_size", "atoms", "potential", "refused"),
    [
        (2, _ni, None, None),
        (3, _ni, None, "up to 2 ranks"),
        (2, _ni, _two_element_setfl, "one species; .* has 2 \\(Ni Cr\\)"),
        (2, _two_species, None, "one species; .* has 2 \\(Cr Ni\\)"),
        (2, _skewed, None, "orthorhombic cell, periodic along x, y and z"),
        (2, _slab, None, "orthorhombic cell, periodic along x, y and z"),
        (2, lambda: _ni(repeat=3), None, "under half the shortest box length"),
    ],
    ids=[
        "supported",
        "two_ranks",
        "two_element_file",
        "two_species",
        "skewed",
        "slab",
        "small_box",
    ],
)
def test_start_up_refuses_what_the_rust_backend_cannot_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    atoms,  # noqa: ANN001
    potential,  # noqa: ANN001
    refused: str | None,
) -> None:
    """Start-up passes a supported Rust-backend run and names why it refuses the rest.

    Gap: the ratchet runs supported inputs only, and these need the structure
    and potential files or the MPI size, which `Config` does not read.
    """
    library = tmp_path / "library"
    library.touch()  # the library check passes; it has its own test
    monkeypatch.setattr(rust_eam, "library_path", lambda: library)
    config = _start_up(
        tmp_path, atoms(), POTENTIAL if potential is None else potential(tmp_path)
    )
    if refused is None:
        rust_eam.check_force_backend(config, world_size)
        return
    with pytest.raises(ValueError, match=refused):
        rust_eam.check_force_backend(config, world_size)


def test_start_up_without_the_library_names_the_build_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the built library, start-up refuses the Rust backend and names PYKMC_BUILD_RUST_EAM=1.

    Gap: without the library the ratchet variant is skipped, so no run reaches
    this message.
    """
    monkeypatch.setattr(rust_eam, "library_path", lambda: tmp_path / "absent.so")
    config = _start_up(tmp_path, _ni())
    with pytest.raises(ValueError, match="PYKMC_BUILD_RUST_EAM=1"):
        rust_eam.check_force_backend(config, 2)
