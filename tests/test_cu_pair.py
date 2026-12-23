"""The Cu pair observer on known periodic fcc configurations."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ase.build import bulk

from pykmc.config import Config
from pykmc.cu_pair import FCC, CuPairRun, Draw
from pykmc.result import (
    Err,
    ErrorInfo,
    ErrorType,
    Ok,
    ReconstructionOutput,
)
from pykmc.system import System
from scripts.prepare_cu_pair import build_parser, make_input, prepare

REQUIRED = ["--demo", "far", "--temperature", "500", "--k0", "1.25", "--seed", "12", "--run-id", "3"]  # fmt: skip


def config(*options):
    """The configuration of the input the preparation script writes."""
    Path("input.in").write_text(
        make_input(build_parser().parse_args(["run", *REQUIRED, *options]))
    )
    return Config.from_ini_file("input.in")


def system(atoms):
    return System(
        types=atoms.get_chemical_symbols(),
        positions=atoms.positions,
        cell=atoms.cell.array,
        pbc=atoms.pbc,
    )


def pair():
    """One split interstitial across x=0, with a vacancy at (0, 2, 2)."""
    atoms = bulk("Cu", "fcc", a=4, cubic=True).repeat((3, 3, 3))
    perfect = atoms.positions.copy()
    atoms.positions[0] = [11.2, 0, 0]
    atoms.positions[1] = [0.8, 0, 0]
    return system(atoms), perfect


def table(**columns):
    size = len(columns["energy_barrier"])
    rows = dict(
        atom_index=range(size),
        num_reference_event=range(size),
        k=[0.05] * size,
        refined=["T"] * size,
    )
    return pd.DataFrame(rows | columns)


@pytest.fixture(autouse=True)
def in_a_new_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("filler", [1, 2])
def test_a_capture_keeps_its_frames_and_its_one_hold(filler):
    """A first-step capture has a last-site radius, one hold and, if an interstitial atom fills the vacancy, a saddle radius.

    Gap: the examples hold no periodic dumbbell and never keep a terminal saddle.
    """
    cell, perfect = pair()
    run = CuPairRun(config(), cell)
    assert run.outcome(False) is None
    assert run.outcome(True) == "ambiguous"
    perfect[[1, filler]] = perfect[[filler, 1]]
    saddle = perfect.copy()
    saddle[1] = [0, 1, 1]
    rows = table(energy_barrier=[0.1], atom_index=[1], num_reference_event=[5])
    run.accept(Draw(1, 0, 2.5, 0.05, 2.5e-12), rows, cell.positions, saddle, perfect)
    assert run.outcome(False) == "ambiguous"
    run.finish(run.outcome(True))
    row = json.loads(run.summary.read_text())
    assert row["run_number"] == 3 and row["status"] == "recombined"
    assert row["recombination_distance_A"] == pytest.approx(8**0.5)
    assert row["vacancy_filler"] == filler
    if filler == 1:
        assert row["saddle_distance_A"] == pytest.approx(2**0.5)
    else:  # a chain of atoms: no single hop to measure
        assert row["saddle_distance_A"] is None
    assert row["Ea_prev_eV"] is None and row["dT_prev_s"] is None
    assert row["T_last_ps"] == pytest.approx(2.5)
    assert row["dT_last_s"] == pytest.approx(2.5e-12, rel=1e-9)
    with np.load(run.transition) as frames:
        np.testing.assert_allclose(frames["saddle_A"][1], saddle[1])
    with pytest.raises(FileExistsError):
        CuPairRun(config(), cell)


def test_only_an_observed_closure_counts():
    """A tied site and a perfect start are not recombinations.

    Gap: the engine stops on an all-crystal cell whatever led to it.
    """
    cell, perfect = pair()
    tied = perfect.copy()
    tied[0] = [0, 1, 1]
    assert FCC(cell).assign(tied)[0] == "ambiguous"
    cell.positions = perfect
    assert CuPairRun(config(), cell).outcome(True) == "initially_perfect"


def far_pair():
    """A pair in a 7x7x7 cube, its eight translations and its four rotations."""
    atoms = bulk("Cu", "fcc", a=4, cubic=True).repeat((7, 7, 7))
    x = atoms.positions
    vac = np.argmin(np.linalg.norm(x - [14, 14, 12], axis=1))
    x[vac] = [27.2, 0, 0]
    x[0] = [0.8, 0, 0]
    cell = system(atoms)
    fcc = FCC(cell)

    def path(y):
        return ReconstructionOutput(x, x + fcc.wrap(y - x) / 2, y, 0.0)

    hops, rotations = [], []
    for j in (1, 2):
        for a in (-2, 2):
            for b in (-2, 2):
                moved = 0 if a > 0 else vac
                y = x.copy()
                site = np.zeros(3)
                site[0], site[j] = a, b
                target = np.argmin(np.linalg.norm(fcc.wrap(x - site), axis=1))
                y[vac if moved == 0 else 0] = [0, 0, 0]
                y[moved] = y[target] = site
                y[moved, j] += 0.8
                y[target, j] -= 0.8
                hops.append(path(y))
        for sense in (1, -1):
            y = x.copy()
            y[[0, vac]] = 0
            y[0, j] = sense * 0.8
            y[vac, j] = -sense * 0.8
            rotations.append(path(y))
    return cell, hops, rotations


def test_the_audit_separates_missing_and_repeated_paths():
    """A far draw needs eight signed translations and four signed rotations, each once.

    Two saddles to one product are two paths. An unresolved row or a row that
    starts elsewhere is flagged, and a path that holds is kept for the draw.
    Gap: a total rate cannot tell two copies of one hop from two hops.
    """
    cell, hops, rotations = far_pair()
    run = CuPairRun(config(), cell)

    def audit(fast, slow=rotations):
        paths = fast + slow
        rows = table(energy_barrier=[0.1] * len(fast) + [0.25] * len(slow))
        active = SimpleNamespace(table=rows)
        lost = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed"))
        run.inspect(
            active,
            cell.positions,
            6,
            lambda i, _: lost if paths[i] is None else Ok(paths[i]),
        )
        assert all(p is q for p, q in zip(active.table.checked, paths, strict=True))
        return run.review

    good = audit(hops)
    assert good["distinct_directions"] == good["verified_rows"] == 8
    assert not good["flagged"] and good["rotations"]["verified_rows"] == 4
    tags = [o["orientation"] for o in good["rotations"]["observations"]]
    assert tags == ["+y", "-y", "+z", "-z"]

    repeated = audit(hops[:-1] + hops[:1])
    assert repeated["flagged"] and repeated["overlapping_paths"] == [[0, 7]]
    assert len(repeated["missing"]) == len(repeated["repeated"]) == 1
    p = hops[0]
    other = ReconstructionOutput(
        cell.positions, p.saddle_positions + 0.04, p.min2_positions, 0.0
    )
    assert audit(hops + [other])["overlapping_paths"] == []

    missing = audit(hops, rotations[:-1])
    assert missing["flagged"] and missing["rotations"]["missing"] == ["-z"]
    twice = audit(hops, rotations + rotations[:1])
    assert twice["flagged"] and twice["rotations"]["overlapping_paths"] == [[8, 12]]
    r = rotations[0]
    second = ReconstructionOutput(
        cell.positions, r.saddle_positions + 0.04, r.min2_positions, 0.0
    )
    assert not audit(hops, rotations + [second])["flagged"]
    moved = ReconstructionOutput(
        cell.positions + 0.04, r.saddle_positions, r.min2_positions, 0.0
    )
    for path, kind in ((moved, "source_mismatch"), (None, "unresolved")):
        for review in (audit(hops, rotations + [path]), audit(hops + [path])):
            assert review["flagged"]
            seen = review["observations"] + review["rotations"]["observations"]
            assert [o["kind"] for o in seen].count(kind) == 1


def test_a_draw_records_what_was_not_placed():
    """Each step keeps its failed placements and the rate under the refinement cut.

    Gap: the info file counts failures without the event, the site or the rate.
    """
    cell, _ = pair()
    run = CuPairRun(config(), cell)
    subset = pd.DataFrame(
        dict(
            idx_ref=[4, 9],
            event_id=["a", "a"],
            energy_barrier=[0.1, 0.4],
            k=[0.1, 0.001],
            sym_matrix=[[0] * 4, [0] * 3],
            sym_native=[4, 1],
        )
    )
    failure = dict(reference=4, atom=7, copies=4, added=False, reason="NO_MATCH")
    refinement = SimpleNamespace(
        failures=[failure],
        k_thr=0.01,
        atomic_environment=SimpleNamespace(get_atoms_with_id=lambda _: [7, 8]),
        get_total_refinements_todo=lambda _: (14, np.array([8, 6])),
    )
    left_out = [dict(reference=4, atom=8, added=True, reason="returns")]
    run.note_placements(refinement, subset, SimpleNamespace(left_out=left_out))
    run.review = dict(distant=False, flagged=False)
    rows = table(energy_barrier=[0.1])
    run.accept(
        Draw(1, 0, 1.0, 0.05, 1e-12), rows, cell.positions, cell.positions, cell.positions
    )  # fmt: skip
    placements = json.loads(run.steps.read_text())["placements"]
    assert placements["failed"] == [failure | dict(barrier_eV=0.1, rate_ps_inv=0.1)]
    assert placements["left_out"] == left_out
    # two sites: one native copy at the stored barrier, two added ones not placed
    assert placements["unrefined_rate_ps_inv"] == pytest.approx(0.002)
    assert placements["unplaced_rate_ps_inv"] == pytest.approx(0.004)
    assert run.data["failed_placements"] == 4


def test_the_script_defaults_are_the_checked_settings():
    """A prepared input has every check on, and an input that would bias the record is refused.

    Gap: no example input sets a Cu run number.
    """
    cfg = config()
    assert cfg.control.cu_check_paths and cfg.control.cu_check_rotations
    assert cfg.ira.added_copies and not cfg.control.refine_all
    assert cfg.control.refine_thr == pytest.approx(0.9999)
    assert (cfg.partn.fire_mode, cfg.partn.neighbor_skin) == ("fire/artn", 0.5)
    assert (cfg.rateconstant.k0, cfg.rateconstant.T) == (1.25, 500.0)
    assert config("--refine-all", "--driver", "next_displ").control.refine_all
    for bad in (["--refine-thr", "0"], ["--k0", "nan"], ["--no-check-paths"], ["--seed", "0"]):  # fmt: skip
        with pytest.raises(ValueError):
            config(*bad)
    text = Path("input.in").read_text()
    for old, new in (
        ("added_copies = True", "added_copies = False"),
        ("style = partn\n", "style = partn\nactive_volume = True\nrmov = 14\nrbuff = 6\n"),
        ("seed = 12", "seed = 0"),
        ("cu_pair_run_id = 3\n", ""),
    ):  # fmt: skip
        Path("bad.in").write_text(text.replace(old, new, 1))
        with pytest.raises(ValueError):
            Config.from_ini_file("bad.in")


@pytest.mark.parametrize("kind", ["far", "close"])
def test_a_prepared_demo_holds_one_pair(kind):
    """The built-in starts are one split interstitial and one vacancy in 8,788 sites."""
    args = build_parser().parse_args(["run", *REQUIRED])
    args.demo = kind
    folder = prepare(args).parent
    cell = System.create_from_file(str(folder / "initial_config.xyz"))
    state, _, geometry = FCC(cell).assign(cell.positions)
    assert state == "pair" and len(cell.positions) == 8788
    assert (geometry["recombination_distance_A"] > 18) == (kind == "far")
    with pytest.raises(FileExistsError):
        prepare(args)
