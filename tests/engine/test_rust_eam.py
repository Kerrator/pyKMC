"""The Rust EAM force backend (`pykmc.engine.rust_eam`): its numbers and start-up checks.

The agreement test needs the library, built with ``PYKMC_BUILD_RUST_EAM=1``,
and LAMMPS with ``pair_style eam/alloy`` and ``eam/fs``. The start-up checks need neither.
"""

import copy
import os
import re
import shutil
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pykmc.config import Config
from pykmc.engine import rust_eam
from pykmc.py_artn import py_artn_search

DATA = Path(__file__).resolve().parents[1] / "data"
POTENTIAL = DATA / "Ni_v6_2.0_LKBeland2016.eam"  # cutoff 6.5 A
# Setfl of Fe, Ni and Cr (in that order), cutoff 5.18 A: masses Ni 58.71, Cr 51.996.
NICR = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "NiCr_fcc_447at_slab_monovacancy"
    / "Bonny_2013_NiFeCr.eam"
)
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
# eam/fs of Fe and P, cutoff 5.3 A, Fe mass 55.85: the 54k Fe benchmark's potential.
FEP = EXAMPLES / "Fe_bcc_1998at_divacancy" / "FeP_mm.eam.fs"
# Setfl of Fe and C, cutoff 5.3 A, Fe mass 55.845.
FEC = EXAMPLES / "Fe_bcc_6746at_bivacancies" / "FeC-Becquart2013.eam"
INPUT = DATA / "input.in"


def _ni(repeat: int = 5, seed: int = 3) -> Atoms:
    """An fcc Ni cell with one vacancy and every atom a little off its site."""
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((repeat,) * 3)
    del atoms[0]
    rng = np.random.default_rng(seed)
    atoms.positions += rng.uniform(-0.05, 0.05, size=atoms.positions.shape)
    return atoms


def _library() -> Path:
    """The built library; skips only where the file is absent, fails if it is broken."""
    missing = rust_eam.missing_library_message()
    if missing and not rust_eam.library_path().is_file():
        pytest.skip(missing)
    if missing:  # a file is there but unusable: a broken build, not a skip
        pytest.fail(missing)
    return rust_eam.library_path()


@dataclass
class _LammpsConfig:
    pair_style: str = "eam/alloy"
    pair_coeff: list[str] = field(default_factory=lambda: [f"* * {POTENTIAL} Ni"])
    min_style: str = "cg"
    minimize: str = "1e-6 1e-8 1000 10000"
    frz_min: str = "1e-4 1e-6 100 1000"
    verbosity: int = 0


def _lammps_engine(config: object, atoms: Atoms) -> object:
    """A started serial LAMMPS engine on ``atoms``; skips without its EAM pair style."""
    lammps = pytest.importorskip("lammps", reason="needs LAMMPS's Python module")
    from mpi4py import MPI

    from pykmc.engine import Engine

    probe = lammps.lammps(
        comm=MPI.COMM_SELF, cmdargs=["-log", "none", "-screen", "none"]
    )
    style = getattr(config, "pair_style", "eam/alloy")
    has_eam = probe.has_style("pair", style)
    probe.close()
    if not has_eam:
        pytest.skip(f"needs LAMMPS built with pair_style {style} (MANYBODY)")
    engine = Engine.create("lammps", config=config, comm=None)
    engine.start()
    engine.initialize_parameters()
    engine.initialize_system(
        types=atoms.get_chemical_symbols(),
        positions=atoms.positions,
        cell=atoms.cell,
        pbc=atoms.pbc,
    )
    engine.initialize_potential()
    return engine


def _list_geometries(atoms: Atoms) -> tuple[np.ndarray, list[np.ndarray]]:
    """The atoms within 6 A of atom 100 (movable), and geometries that update lists.

    In turn: as given, within the skin, past half the skin (the movable pairs
    are listed again) and with a background atom moved (a rebuild).
    """
    offsets = atoms.positions - atoms.positions[100]
    offsets -= atoms.cell.lengths() * np.rint(offsets / atoms.cell.lengths())
    movable = np.linalg.norm(offsets, axis=1) < 6.0
    background = np.flatnonzero(~movable)[0]
    steps = [np.zeros(3), np.array([0.1, 0, 0]), np.array([0.3, 0.05, 0])]
    geometries = [atoms.positions + np.where(movable[:, None], s, 0) for s in steps]
    moved = geometries[-1].copy()
    moved[background] += [0.05, 0, 0]
    geometries.append(moved)
    return movable, geometries


def _nicr(seed: int = 5) -> Atoms:
    """A 256-atom fcc NiCr cell, about a third Cr at random, atoms off their sites.

    Four cubic cells a side: the smallest fcc cube whose half edge exceeds
    Bonny's cutoff plus the skin.
    """
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((4, 4, 4))
    rng = np.random.default_rng(seed)
    atoms.symbols[rng.random(len(atoms)) < 0.35] = "Cr"
    atoms.positions += rng.uniform(-0.08, 0.08, size=atoms.positions.shape)
    return atoms


def _fe(seed: int = 5) -> Atoms:
    """A 250-atom bcc Fe cell, atoms off their sites.

    Five cubic cells a side: half the edge exceeds the Fe potentials' 5.3 A
    cutoff plus the skin.
    """
    atoms = bulk("Fe", "bcc", a=2.855, cubic=True).repeat((5, 5, 5))
    rng = np.random.default_rng(seed)
    atoms.positions += rng.uniform(-0.08, 0.08, size=atoms.positions.shape)
    return atoms


def _p() -> Atoms:
    """The bcc cell of :func:`_fe` with every atom P: the Fe-P file's second element."""
    atoms = _fe()
    atoms.symbols[:] = "P"
    return atoms


@pytest.mark.parametrize(
    ("pair_style", "potential", "elements", "cell", "masses"),
    [
        ("eam/alloy", NICR, ["Cr", "Ni"], _nicr, {51.996, 58.71}),
        ("eam/fs", FEP, ["Fe"], _fe, {55.85}),
        ("eam/fs", FEP, ["P"], _p, {30.97}),
        ("eam/alloy", FEC, ["Fe"], _fe, {55.845}),
    ],
    ids=["nicr_setfl", "fe_of_fe_p_eam_fs", "p_of_fe_p_eam_fs", "fe_of_fe_c_setfl"],
)
def test_rust_matches_lammps_on_the_mapped_elements_of_a_multi_element_file(
    pair_style: str,
    potential: Path,
    elements: list[str],
    cell: object,
    masses: set[float],
) -> None:
    """Rust energy, forces and masses equal LAMMPS's for the elements pair_coeff maps.

    Bonny's three-element setfl mapped ``Cr Ni`` (Fe unused) on a random NiCr
    cell; the Fe-P ``eam/fs`` file and the Fe-C setfl mapped ``Fe`` alone on
    bcc Fe, and the Fe-P file mapped ``P`` alone (in ``eam/fs`` an atom gets
    the density table of its own element in its neighbour's block, which for
    P, the second element, is neither the first block nor the first table). Each runs through a list refresh and a rebuild; each atom's
    mass is the one LAMMPS's pair_coeff gives its type. Skips without the
    library or the LAMMPS pair style.

    Gap: lint runs no code, and the ratchet's Rust variants (opt-in, not in
    the default list) compare step-1 counters of a whole run, not energies
    and forces, only where the library is built.
    """
    _library()
    atoms = cell()
    movable, geometries = _list_geometries(atoms)
    config = _LammpsConfig(
        pair_style=pair_style,
        pair_coeff=[f"* * {potential} {' '.join(elements)}"],
    )
    engine = _lammps_engine(config, atoms)
    lmp_types = np.array(engine.lmp.gather_atoms("type", 0, 1), dtype=int)
    lammps_masses = np.asarray(engine.lmp.numpy.extract_atom("mass"))[lmp_types]
    evaluator = rust_eam.FixedBackgroundEAM(
        rust_eam.library_path(),
        potential,
        atoms.cell,
        atoms.pbc,
        atoms.get_chemical_symbols(),
        movable,
        elements=elements,
        layout=rust_eam.PAIR_STYLE_LAYOUTS[pair_style],
    )
    with closing(evaluator):
        for x in geometries:
            energy, forces = evaluator(x)
            expected_energy, expected = engine.get_energy_and_forces(positions=x)
            assert energy == pytest.approx(expected_energy, rel=0, abs=1e-8)
            np.testing.assert_allclose(
                forces[movable], expected[movable], rtol=0, atol=1e-9
            )
            assert not forces[~movable].any()
    engine.close()
    np.testing.assert_array_equal(evaluator.masses, lammps_masses)
    assert set(evaluator.masses) == masses
    assert evaluator.stats["local_refreshes"] >= 1
    assert evaluator.stats["frozen_change_rebuilds"] >= 1


class _Worker:
    """A worker engine holding only the `[Lammps]` settings."""

    comm = None

    def __init__(self, config: object) -> None:
        self.config = config

    def register(self, extension: object) -> None:
        """Accept the extension."""


def test_fire_gets_each_atoms_mass_from_the_setfl_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Rust search's FIRE masses are each atom's element mass in the setfl file.

    Ni 58.71 and Cr 51.996 in Bonny's file, not ASE's 58.6934 and 51.9961.
    On an active volume holding no Cr, the types still follow the full
    system's species (Cr = 1, Ni = 2): its atoms get Ni's tables and mass,
    the energy of the same atoms mapped to Ni alone.

    Gap: lint runs no code, and the ratchet's Rust runs are one species
    unless its opt-in NiCr variant runs, where a wrong mass changes paths
    without failing.
    """
    library = _library()
    from pykmc.engine import py_artn_search as operation

    seen = []

    def search(*args: object, masses: np.ndarray, **options: object) -> None:
        seen.append(masses)

    monkeypatch.setattr(operation, "run_py_artn", search)
    atoms = _nicr()
    types = atoms.get_chemical_symbols()
    config = _LammpsConfig(pair_coeff=[f"* * {NICR} Cr Ni"])
    extension = operation.PyArtnSearchExtension(_Worker(config))
    extension.py_artn_search(
        atoms.positions,
        types,
        atoms.cell,
        atoms.pbc,
        np.arange(40),
        0,
        1,
        options={"force_backend": "rust"},
    )
    np.testing.assert_array_equal(
        seen[0], np.where(np.array(types) == "Cr", 51.996, 58.71)
    )

    nickel = np.flatnonzero(np.array(types) == "Ni")
    mask = np.ones(len(nickel), dtype=bool)
    with extension._av_forces(
        None,
        np.array(atoms.cell),
        atoms.pbc,
        types,
        nickel,
        mask,
        ~mask,
        False,
        True,
    ) as (query, masses):
        energy, _ = query(atoms.positions[nickel])
    with closing(
        rust_eam.FixedBackgroundEAM(
            library, NICR, atoms.cell, atoms.pbc, ["Ni"] * len(nickel), mask
        )
    ) as alone:
        expected, _ = alone(atoms.positions[nickel])
    assert (masses == 58.71).all()
    assert energy == expected


def test_rust_matches_lammps_through_list_refreshes_and_rebuilds() -> None:
    """Rust energy and movable forces equal LAMMPS eam/alloy's, also after list updates.

    Each geometry is evaluated by one evaluator in turn: within the skin, past
    half the skin (the movable pairs are listed again) and with a background
    atom moved (the evaluator is rebuilt). Background atoms get zero force.

    The Rust library check skips only where the library file is absent; a
    file that does not load fails. The test also skips where LAMMPS's Python
    module or its eam/alloy pair style is unavailable.

    Gap: lint runs no code, and the ratchet variant compares step-1 counters
    of a whole run, only where the library is built.
    """
    _library()
    atoms = _ni()
    movable, geometries = _list_geometries(atoms)
    engine = _lammps_engine(_LammpsConfig(), atoms)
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
    assert (evaluator.masses == 58.71).all()
    assert evaluator.stats["local_refreshes"] >= 1
    assert evaluator.stats["frozen_change_rebuilds"] >= 1


def _start_up(
    tmp_path: Path,
    atoms: Atoms,
    potential: Path = POTENTIAL,
    elements: str = "Ni",
    pair_style: str = "eam/alloy",
) -> Config:
    """tests/data/input.in on ``atoms``, with the Rust backend.

    Its ``pair_coeff`` is ``* * <potential> <elements>``, its ``pair_style``
    ``pair_style``.
    """
    atoms.write(tmp_path / "initial.xyz")
    text = (
        INPUT.read_text()
        .replace(
            "style = partn\n",
            "style = py_artn\nrefine_style = py_artn\npy_artn_force_backend = rust\n",
        )
        .replace("./initial_config.xyz", str(tmp_path / "initial.xyz"))
        .replace(
            "./tests/data/Ni_v6_2.0_LKBeland2016.eam Ni", f"{potential} {elements}"
        )
        .replace("pair_style = eam/alloy", f"pair_style = {pair_style}")
    )
    (tmp_path / "input.in").write_text(text)
    return Config.from_ini_file(str(tmp_path / "input.in"))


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


def _overrun(tmp_path: Path) -> Path:
    """The Ni potential with F(rho)'s last value and rho(r)'s first on one line."""
    lines = POTENTIAL.read_text().splitlines()
    last = 6 + 10001 - 1  # 3 comments, the count, grid and element lines; F(rho)
    lines[last : last + 2] = [f"{lines[last]} {lines[last + 1]}"]
    path = tmp_path / "overrun.eam"
    path.write_text("\n".join(lines) + "\n")
    return path


def _trailing_value(tmp_path: Path) -> Path:
    path = tmp_path / "trailing.eam"
    path.write_text(POTENTIAL.read_text() + "1.0\n")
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
        (2, _ni, lambda tmp: (NICR, "Ni"), "stub", None),
        (2, _two_species, lambda tmp: (NICR, "Cr Ni"), "stub", None),
        (2, _fe, lambda tmp: (FEP, "Fe", "eam/fs"), "stub", None),
        (2, _fe, lambda tmp: (FEP, "Fe"), "stub", "P F\\(rho\\) has 4 more value"),
        (3, _ni, None, "stub", "up to 2 ranks"),
        (
            2,
            _two_species,
            lambda tmp: (NICR, "Co Ni"),
            "stub",
            "maps type 1 to Co, and .*Bonny_2013_NiFeCr.eam holds Fe Ni Cr",
        ),
        (
            2,
            _two_species,
            lambda tmp: (NICR, "Ni Cr"),
            "stub",
            "type 1 is Cr .*, and pair_coeff maps it to Ni",
        ),
        (2, _ni, _offset_counts, "stub", "nr = -5; a table needs at least 4 points"),
        (
            2,
            _ni,
            lambda tmp: _with_header(tmp, 4, "10001 0.002 10001 0 6.5"),
            "stub",
            "dr = 0.0; it must be positive",
        ),
        (
            2,
            _ni,
            lambda tmp: _with_header(tmp, 4, "10001 0.002 10001 0.00065 1e-200"),
            "stub",
            "cutoff = 1e-200; its square underflows",
        ),
        (
            2,
            _ni,
            _short_table,
            "stub",
            "Ni-Ni r\\*phi\\(r\\) has 10000 of its 10001 values",
        ),
        (2, _ni, _overrun, "stub", "Ni F\\(rho\\) has 1 more value\\(s\\) on its last"),
        (2, _ni, _trailing_value, "stub", "1 value\\(s\\) follow the last r\\*phi"),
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
        (
            2,
            _two_species,
            None,
            "stub",
            "maps 1 atom types \\(Ni\\), and .* has 2 species \\(Cr Ni\\)",
        ),
        (2, _skewed, None, "stub", "orthorhombic cell, periodic along x, y and z"),
        (2, _slab, None, "stub", "orthorhombic cell, periodic along x, y and z"),
        (2, lambda: _ni(repeat=3), None, "stub", "under half the shortest box length"),
        (2, _ni, None, "absent", "is not built .*PYKMC_BUILD_RUST_EAM=1"),
        (2, _ni, None, "empty", "does not load .*PYKMC_BUILD_RUST_EAM=1"),
    ],
    ids=[
        "supported",
        "one_element_of_three",
        "two_species",
        "eam_fs_one_element",
        "eam_fs_read_as_setfl",
        "two_ranks",
        "element_not_in_file",
        "elements_out_of_type_order",
        "offset_counts",
        "zero_dr",
        "cutoff_square_underflows",
        "short_table",
        "table_overruns_its_line",
        "value_after_the_tables",
        "units_real",
        "units_conflicting",
        "fewer_elements_than_species",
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

    ``potential`` gives the file, or the file and the pair_coeff elements
    (default Ni), and optionally the pair style (default eam/alloy): an eam/fs
    file is read in its own layout, and as setfl it is refused. ``library``: "stub" passes the library check, "absent" and
    "empty" put no file, or an empty one, where the library should be; the
    message must then name PYKMC_BUILD_RUST_EAM=1.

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
    chosen = POTENTIAL if potential is None else potential(tmp_path)
    file, elements, *style = chosen if isinstance(chosen, tuple) else (chosen, "Ni")
    config = _start_up(tmp_path, atoms(), file, elements, *style)
    if refused is None:
        rust_eam.check_force_backend(config, world_size)
        return
    with pytest.raises(ValueError) as refusal:
        rust_eam.check_force_backend(config, world_size)
    assert re.search(refused, str(refusal.value), re.S), str(refusal.value)


def _evaluator(atoms: Atoms) -> rust_eam.FixedBackgroundEAM:
    """A Rust evaluator on ``atoms``, its first 40 atoms movable."""
    movable = np.zeros(len(atoms), dtype=bool)
    movable[:40] = True
    return rust_eam.FixedBackgroundEAM(
        _library(),
        POTENTIAL,
        atoms.cell,
        atoms.pbc,
        atoms.get_chemical_symbols(),
        movable,
    )


@pytest.mark.parametrize(
    ("before", "shift"),
    [(False, 0.0), (True, 0.0), (True, 0.4)],
    ids=["first_call", "native_refusal", "past_half_the_skin"],
)
def test_rust_refuses_non_finite_positions_as_nan_forces(
    before: bool, shift: float
) -> None:
    """A NaN position gives a NaN energy and forces; the evaluator then goes on.

    ``first_call``: before any neighbour list; ``native_refusal``: after a
    build (the adapter's bound check refuses it before eam_eval, whose own
    NON_FINITE status the crate's tests check); ``past_half_the_skin``: another
    atom moved far enough to need new lists. Python ARTn ends a search on a
    NaN as non_finite_force, as it does with LAMMPS's forces.

    Gap: lint runs no code, and the ratchet's runs have finite forces.
    """
    atoms = _ni()
    with closing(_evaluator(atoms)) as reference:
        expected, _ = reference(atoms.positions)
    broken = atoms.positions.copy()
    broken[3, 0] = np.nan
    broken[1] += shift
    with closing(_evaluator(atoms)) as evaluator:
        if before:
            evaluator(atoms.positions)
        energy, forces = evaluator(broken)
        again, _ = evaluator(atoms.positions)
    assert np.isnan(energy)
    assert np.isnan(forces).all()
    assert again == expected


@pytest.mark.parametrize(
    ("neighbor_mode", "before"),
    [("local", False), ("full", True), ("local", True)],
    ids=["first_call", "full_rebuild", "local_refresh"],
)
def test_rust_gives_nan_for_two_atoms_at_one_point(
    neighbor_mode: str, before: bool
) -> None:
    """Two atoms at one point give NaN, on the first call, a rebuild or a refresh.

    ``before``: a finite call first, so the move onto the other atom (past half
    the skin) rebuilds the evaluator ("full") or refreshes its list ("local").
    Python ARTn then ends that search as non_finite_force; it never raises.

    Gap: lint runs no code, and the ratchet's runs never put two atoms at one
    point.
    """
    atoms = _ni()
    movable = np.zeros(len(atoms), dtype=bool)
    movable[:40] = True
    broken = atoms.positions.copy()
    broken[2] = broken[1]

    def evaluator() -> rust_eam.FixedBackgroundEAM:
        return rust_eam.FixedBackgroundEAM(
            _library(),
            POTENTIAL,
            atoms.cell,
            atoms.pbc,
            atoms.get_chemical_symbols(),
            movable,
            neighbor_mode=neighbor_mode,
        )

    with closing(evaluator()) as reference:
        expected, _ = reference(atoms.positions)
    with closing(evaluator()) as query:
        if before:
            query(atoms.positions)
        energy, forces = query(broken)
        again, _ = query(atoms.positions)
    assert np.isnan(energy) and np.isnan(forces).all()
    assert again == pytest.approx(expected, abs=1e-9)


def _coincident_far(x: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    far = x.copy()
    far[1, 0] = 1.0000000000000016e308
    far[2] = far[1]
    far[2, 0] %= lengths[0]  # its wrapped image: the same point, periodically
    return [far]


def _movable_across(x: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    plus, minus = x.copy(), x.copy()
    plus[1, 0] = 1e308
    minus[1] = [-1e308, *x[2, 1:]]  # onto atom 2's y and z, far across x
    return [plus, minus]


def _frozen_far(x: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    far = x.copy()
    far[100, 0] = 1e308  # atom 100 is frozen (only the first 40 move)
    return [far]


@pytest.mark.parametrize(
    "geometries",
    [_coincident_far, _movable_across, _frozen_far],
    ids=["coincident_near_1e308", "movable_1e308_to_minus_1e308", "frozen_to_1e308"],
)
def test_rust_gives_nan_beyond_the_coordinate_bound(geometries) -> None:  # noqa: ANN001
    """A coordinate beyond COORDINATE_BOUND box lengths gives NaN, never a stale energy.

    Each geometry follows a finite call. Beyond the bound a step's minimum image
    loses whole box lengths, so a moved atom could look unmoved and the old
    energy come back. The evaluator then returns to the finite geometry.

    Gap: lint runs no code, and the ratchet's runs keep every atom in the cell.
    """
    atoms = _ni()
    with closing(_evaluator(atoms)) as reference:
        expected, _ = reference(atoms.positions)
    with closing(_evaluator(atoms)) as evaluator:
        evaluator(atoms.positions)
        for x in geometries(atoms.positions, atoms.cell.lengths()):
            energy, forces = evaluator(x)
            assert np.isnan(energy) and np.isnan(forces).all()
        again, _ = evaluator(atoms.positions)
    assert again == expected


class _CallLog:
    """A stand-in library that records its calls and answers as the crate does.

    eam_eval asks for a rebuild (status 1) once a background atom has moved
    since eam_create, and succeeds otherwise.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.background: np.ndarray | None = None

    def eam_create(
        self, n: int, xyz: np.ndarray, box: object, mask: np.ndarray, *_: object
    ) -> int:
        self.calls.append("eam_create")
        self.mask = mask.astype(bool)
        self.background = xyz[~self.mask].copy()
        return 1

    def eam_eval(self, handle: object, xyz: np.ndarray, *_: object) -> int:
        self.calls.append("eam_eval")
        return int(not np.array_equal(xyz[~self.mask], self.background))

    def eam_refresh_mobile(self, *_: object) -> int:
        self.calls.append("eam_refresh_mobile")
        return 0

    def eam_destroy(self, _: object) -> None:
        pass

    def eam_worker_pairs(self, *_: object) -> int:
        return 1


@pytest.mark.parametrize(
    ("before", "atom"),
    [(False, 1), (True, 100)],
    ids=["first_call", "rebuild"],
)
def test_the_adapter_refuses_an_out_of_bound_coordinate_without_the_library(
    monkeypatch: pytest.MonkeyPatch, before: bool, atom: int
) -> None:
    """A coordinate beyond the bound gives NaN before any native call is made.

    ``first_call``: a movable atom out of bound before any build;
    ``rebuild``: after a finite call, a background atom (only the first 40
    move) out of bound. The stand-in library answers as the crate does, so
    a background atom moved within the bound rebuilds the evaluator (checked
    first); only the adapter's own check (COORDINATE_BOUND in
    pykmc/engine/rust_eam.py) keeps the out-of-bound one from the library.

    Gap: the crate refuses the same geometry, so the NaN tests pass without
    the adapter's check; lint and the ratchet never place such a coordinate.
    """
    library = _CallLog()
    monkeypatch.setattr(rust_eam, "_bind", lambda path: library)
    atoms = _ni()
    movable = np.zeros(len(atoms), dtype=bool)
    movable[:40] = True
    far = atoms.positions.copy()
    far[atom, 0] = 2 * rust_eam.COORDINATE_BOUND * atoms.cell.lengths()[0]
    with closing(
        rust_eam.FixedBackgroundEAM(
            "unused",
            POTENTIAL,
            atoms.cell,
            atoms.pbc,
            atoms.get_chemical_symbols(),
            movable,
        )
    ) as evaluator:
        if before:
            evaluator(atoms.positions)
            nudged = atoms.positions.copy()
            nudged[atom] += [0.05, 0.0, 0.0]
            evaluator(nudged)
            assert library.calls == [
                *("eam_create", "eam_eval"),
                *("eam_eval", "eam_create", "eam_eval"),  # the rebuild
            ]
            assert evaluator.stats["frozen_change_rebuilds"] == 1
            library.calls.clear()
        energy, forces = evaluator(far)
    assert np.isnan(energy) and np.isnan(forces).all()
    assert library.calls == []  # neither eam_create nor eam_eval


class _Native:
    """A stand-in native function: records its calls, takes ctypes signatures."""

    def __init__(self, calls: list[str], name: str, value: object = 0) -> None:
        self.calls, self.name, self.value = calls, name, value

    def __call__(self, *_: object) -> object:
        self.calls.append(self.name)
        return self.value


@pytest.mark.parametrize(
    ("version", "refused"),
    [
        (None, "which does not export eam_abi_version"),
        (1, "which has ABI version 1, not 2: it was built from another pyKMC"),
    ],
    ids=["no_abi_version", "abi_version_1"],
)
def test_building_an_evaluator_refuses_a_library_of_another_revision(
    monkeypatch: pytest.MonkeyPatch, version: int | None, refused: str
) -> None:
    """An evaluator built on a library of another ABI is refused by name, unused.

    The stand-in library has every other function. The refusal is the
    start-up check's (naming PYKMC_BUILD_RUST_EAM=1), raised as the
    evaluator binds the library, before eam_create could be called with
    arguments of the wrong layout.

    Gap: the start-up check catches this only in a pyKMC run; lint and the
    ratchet build every library from the revision they run, and a direct
    construction (a script, a test) skips the start-up check.
    """
    calls: list[str] = []
    library = SimpleNamespace(
        **{
            name: _Native(calls, name)
            for name in rust_eam.REQUIRED_SYMBOLS
            if name != "eam_abi_version"
        }
    )
    if version is not None:
        library.eam_abi_version = _Native(calls, "eam_abi_version", version)
    monkeypatch.setattr(rust_eam.ct, "CDLL", lambda path: library)
    atoms = _ni()
    with pytest.raises(RuntimeError) as refusal:
        rust_eam.FixedBackgroundEAM(
            tmp := Path("stale") / "libfixed_background_eam.so",
            POTENTIAL,
            atoms.cell,
            atoms.pbc,
            atoms.get_chemical_symbols(),
            np.ones(len(atoms), dtype=bool),
        )
    message = str(refusal.value)
    assert refused in message and "PYKMC_BUILD_RUST_EAM=1" in message
    assert tmp.name in message
    assert "eam_create" not in calls


def test_a_non_finite_rust_evaluation_fails_one_search() -> None:
    """A Python ARTn search on Rust forces that start non-finite fails, not the run.

    Gap: lint runs no code, and the ratchet's runs have finite forces.
    """
    atoms = _ni()
    start = atoms.positions.copy()
    start[3, 0] = np.nan
    with closing(_evaluator(atoms)) as query:
        result = py_artn_search(
            start,
            np.array(atoms.cell),
            atoms.pbc,
            query.mask.astype(bool),
            3,
            1,
            query,
        )
    assert (result.success, result.reason) == (False, "non_finite_force")


class _StatusLibrary:
    """A stand-in library whose eam_eval returns ``status`` after the first call."""

    def __init__(self, status: int) -> None:
        self.status, self.calls = status, 0

    def eam_create(self, *_: object) -> int:
        return 1

    def eam_eval(self, *_: object) -> int:
        self.calls += 1
        return 0 if self.calls == 1 else self.status

    def eam_destroy(self, _: object) -> None:
        pass

    def eam_worker_pairs(self, *_: object) -> int:
        return 1


@pytest.mark.parametrize(
    ("status", "fails_the_search"),
    [(3, True), (2, False), (4, False)],
    ids=["non_finite", "misuse", "unknown"],
)
def test_only_a_non_finite_status_fails_one_search(
    monkeypatch: pytest.MonkeyPatch, status: int, fails_the_search: bool
) -> None:
    """eam_eval's NON_FINITE status gives NaN; misuse (a bad pointer, a panic,
    a lost worker) or an unknown status raises, as it is no search's failure.

    Gap: lint runs no code, the ratchet's runs have finite forces, and the
    library cannot be made to panic or lose a worker on demand.
    """
    library = _StatusLibrary(status)
    monkeypatch.setattr(rust_eam, "_bind", lambda path: library)
    atoms = _ni()
    with closing(
        rust_eam.FixedBackgroundEAM(
            "unused",
            POTENTIAL,
            atoms.cell,
            atoms.pbc,
            atoms.get_chemical_symbols(),
            np.ones(len(atoms), dtype=bool),
        )
    ) as evaluator:
        evaluator(atoms.positions)
        if not fails_the_search:
            with pytest.raises(RuntimeError, match=f"eam_eval returned {status}"):
                evaluator(atoms.positions)
            return
        energy, forces = evaluator(atoms.positions)
    assert np.isnan(energy) and np.isnan(forces).all()


def test_rust_evaluator_refuses_a_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A copy, shallow or deep, is refused: both would free one native handle.

    Gap: lint runs no code, and no run copies an evaluator.
    """
    monkeypatch.setattr(rust_eam, "_bind", lambda path: None)
    atoms = _ni()
    evaluator = rust_eam.FixedBackgroundEAM(
        "unused",
        POTENTIAL,
        atoms.cell,
        atoms.pbc,
        atoms.get_chemical_symbols(),
        np.ones(len(atoms), dtype=bool),
    )
    for duplicate in (copy.copy, copy.deepcopy):
        with pytest.raises(TypeError, match="cannot be copied"):
            duplicate(evaluator)


def _in_lammps_potentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A missing path whose basename is in the second $LAMMPS_POTENTIALS directory."""
    found = tmp_path / "potentials"
    found.mkdir()
    shutil.copy(POTENTIAL, found / POTENTIAL.name)
    path_list = os.pathsep.join([str(tmp_path / "empty"), str(found)])
    monkeypatch.setenv("LAMMPS_POTENTIALS", path_list)
    return tmp_path / "elsewhere" / POTENTIAL.name


@pytest.mark.parametrize(
    ("given", "directories", "files", "expected"),
    [
        ("pots/Ni.eam", None, ["pots/Ni.eam", "Ni.eam"], "pots/Ni.eam"),
        ("gone/Ni.eam", None, ["Ni.eam"], "gone/Ni.eam"),
        ("gone/Ni.eam", "", ["Ni.eam", "pots/Ni.eam"], "Ni.eam"),
        ("gone/Ni.eam", ":pots", ["Ni.eam", "pots/Ni.eam"], "Ni.eam"),
        ("gone/Ni.eam", "none:pots//", ["pots/Ni.eam"], "pots/Ni.eam"),
        ("gone/Ni.eam", "pots:", ["Ni.eam"], "Ni.eam"),
    ],
    ids=[
        "given_opens",
        "variable_unset",
        "variable_empty",
        "empty_entry_first",
        "trailing_separators",
        "empty_entry_last",
    ],
)
def test_potential_file_path_searches_as_lammps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    given: str,
    directories: str | None,
    files: list[str],
    expected: str,
) -> None:
    """A potential path resolves to the file LAMMPS's get_potential_file_path opens.

    The ``$LAMMPS_POTENTIALS`` list keeps empty entries, which name the
    current directory; a directory's trailing separators are dropped.

    Gap: lint runs no code, and the ratchet gives the potential's full path.
    """
    monkeypatch.chdir(tmp_path)
    for name in files:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    if directories is None:
        monkeypatch.delenv("LAMMPS_POTENTIALS", raising=False)
    else:
        monkeypatch.setenv("LAMMPS_POTENTIALS", directories.replace(":", os.pathsep))

    assert rust_eam.potential_file_path(given) == Path(expected)


@pytest.mark.parametrize(
    "potential",
    [
        lambda tmp, _: _with_header(tmp, 3, "1 Ni # one element"),
        lambda tmp, _: _with_header(tmp, 4, "10001 0.002 10001 0.00065 6.5 # grid"),
        lambda tmp, _: _with_header(tmp, 5, "28 58.710# Ni, no space before it"),
        _in_lammps_potentials,
    ],
    ids=["count_comment", "grid_comment", "element_comment", "lammps_potentials"],
)
def test_read_setfl_reads_what_lammps_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    potential,  # noqa: ANN001
) -> None:
    """A setfl file LAMMPS reads gives the same table: comments, $LAMMPS_POTENTIALS.

    As LAMMPS's reader, text after a ``#`` past the three comment lines is
    ignored, and a path that is not a file is looked up by its basename in
    the ``$LAMMPS_POTENTIALS`` directories.

    Gap: lint runs no code, and the ratchet reads tests/data's potential by its
    full path, with no comment after the header's comment lines.
    """
    expected = rust_eam.read_setfl(POTENTIAL)

    setfl = rust_eam.read_setfl(potential(tmp_path, monkeypatch))

    _assert_same_tables(setfl, expected)


def _assert_same_tables(got: rust_eam.EamFile, want: rust_eam.EamFile) -> None:
    """Assert two read files hold the same elements, grid, masses and tables."""
    assert got[1:9] == want[1:9]  # layout through masses, the path aside
    for a, b in zip(got[9:], want[9:], strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_the_crate_declares_the_rust_version_the_guide_names() -> None:
    """Cargo.toml's rust-version is the Rust the user guide and setup.py ask for.

    Gap: lint and the ratchet read neither file, and cargo checks rust-version
    only against the toolchain it runs on.
    """
    root = Path(__file__).resolve().parents[2]
    manifest = (root / "native" / "fixed-background-eam" / "Cargo.toml").read_text()
    declared = re.findall(r'^rust-version = "([\d.]+)"$', manifest, re.M)
    guide = re.findall(
        r"Install Rust ([\d.]+) or later", (root / "docs" / "user_guide.md").read_text()
    )
    setup = re.findall(
        r"Install Rust \(([\d.]+) or later\)", (root / "setup.py").read_text()
    )
    assert len(declared) == 1
    assert guide == setup == declared


_NOT_POSITIVE = "PYKMC_RUST_EAM_THREADS must be a positive integer"
_TOO_MANY = "force workers, the most the Rust EAM evaluator takes"


@pytest.mark.parametrize(
    ("value", "outcome"),
    [
        (None, 1),
        ("1", 1),
        ("2", 2),
        ("4", 4),
        ("8", 8),
        (" 4\n", 4),
        ("1024", 1024),
        ("1025", _TOO_MANY),
        ("100000000", _TOO_MANY),
        ("9" * 5000, _TOO_MANY),
        ("0" * 5000, _NOT_POSITIVE),
        ("0", _NOT_POSITIVE),
        ("-1", _NOT_POSITIVE),
        ("abc", _NOT_POSITIVE),
        ("1.5", _NOT_POSITIVE),
        ("True", _NOT_POSITIVE),
        ("False", _NOT_POSITIVE),
        ("", _NOT_POSITIVE),
        ("   ", _NOT_POSITIVE),
    ],
    ids=[
        "unset",
        "one",
        "two",
        "four",
        "eight",
        "padded",
        "max",
        "max_plus_one",
        "hundred_million",
        "5000_nines",
        "5000_zeros",
        "zero",
        "negative",
        "word",
        "decimal",
        "true",
        "false",
        "empty",
        "blank",
    ],
)
def test_threads_variable_is_a_positive_integer_and_unset_means_one(
    monkeypatch: pytest.MonkeyPatch, value: str | None, outcome: int | str
) -> None:
    """PYKMC_RUST_EAM_THREADS: unset is 1; empty, non-positive or too large is refused.

    Gap: lint runs no code, and the ratchet runs with the variable unset.
    """
    assert rust_eam.MAX_THREADS == 1024
    if value is None:
        monkeypatch.delenv(rust_eam.THREADS_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(rust_eam.THREADS_VARIABLE, value)
    if isinstance(outcome, int):
        assert rust_eam.threads_from_environment() == outcome
        return
    # However long the value, the error is the named one, not int()'s own.
    with pytest.raises(ValueError) as refusal:
        rust_eam.threads_from_environment()
    message = str(refusal.value)
    assert "PYKMC_RUST_EAM_THREADS" in message
    assert outcome in message
    assert repr(value) in message if len(value) <= 32 else len(message) < 300


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
def test_from_config_runs_the_variables_workers_with_the_serial_numbers(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """from_config runs PYKMC_RUST_EAM_THREADS workers, with the one-worker numbers.

    Skips only where the library file is absent; a file that does not load fails.

    Gap: lint runs no code, and the ratchet runs with the variable unset, so
    it never reaches a worker count other than one.
    """
    missing = rust_eam.missing_library_message()
    if missing and not rust_eam.library_path().is_file():
        pytest.skip(missing)
    if missing:  # a file is there but unusable: a broken build, not a skip
        pytest.fail(missing)
    atoms = _ni()
    offsets = atoms.positions - atoms.positions[100]
    offsets -= atoms.cell.lengths() * np.rint(offsets / atoms.cell.lengths())
    movable = np.linalg.norm(offsets, axis=1) < 6.0
    x = atoms.positions + np.where(movable[:, None], [0.1, 0.02, 0.0], 0.0)

    def evaluate() -> tuple[rust_eam.FixedBackgroundEAM, float, np.ndarray]:
        evaluator = rust_eam.FixedBackgroundEAM.from_config(
            _LammpsConfig(),
            atoms.cell,
            atoms.pbc,
            atoms.get_chemical_symbols(),
            movable,
        )
        with closing(evaluator):
            energy, forces = evaluator(x)
        return evaluator, energy, forces

    monkeypatch.delenv(rust_eam.THREADS_VARIABLE, raising=False)
    serial, energy, forces = evaluate()
    monkeypatch.setenv(rust_eam.THREADS_VARIABLE, str(workers))
    pooled, pooled_energy, pooled_forces = evaluate()

    assert serial.threads == 1
    assert pooled.threads == workers
    # Every requested worker evaluated pairs on the call.
    assert pooled.stats["active_worker_counts"] == {workers: 1}
    assert pooled_energy == energy
    np.testing.assert_array_equal(pooled_forces, forces)
