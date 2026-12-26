"""The Cu pair observer on known periodic fcc configurations."""

import ctypes
import hashlib
import json
import re
import tempfile
from concurrent.futures import Future
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from ase.build import bulk
from scipy.spatial import cKDTree

from pykmc.config import Config
from pykmc.constants import KB
from pykmc.cu_pair import FCC, RETRY_LIMITS, CuPairRun, Draw, missing_saddle
from pykmc.event_table import ActiveEventTable
from pykmc.kmc import KMC
from pykmc.neighbors_list import NeighborsList
from pykmc.rate_constant import RateConstant
from pykmc.rate_constant.strategies.constant import ConstantStrategy
from pykmc.refinement import Refinement, event_makes_hop
from pykmc.result import (
    Err,
    ErrorInfo,
    ErrorType,
    EventRefinementOutput,
    Ok,
    ReconstructionOutput,
)
from pykmc.rng import draw_seed, step_rng
from pykmc.system import System
from pykmc.utils import native
from scripts import collect_cu_pairs as collector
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
    path = ReconstructionOutput(cell.positions, saddle, perfect, 0.0)
    run.accept(Draw(1, 0, 2.5, 0.05, 2.5e-12), rows, cell.positions, path, perfect)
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


def test_the_record_names_the_libraries_that_are_loaded(tmp_path):
    """The loader tells which file holds a function, and workers that differ leave the library unknown.

    Gap: the digest of the Python sources is the same with any native build.
    """
    known = native.ira_library()
    path = Path(known["path"])
    assert known["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    # A decoy where a Python module would look does not count
    (tmp_path / "libira.so").write_bytes(b"")
    library = ctypes.CDLL(str(path))
    assert native.loaded_file(library, "libira_get_version") == path
    assert native.identity(library, "no_such_function", native) is None
    other = dict(known, wrapper_sha256="edited")
    workers = [dict(lammps=known, partn=known), dict(lammps=known, partn=other)]
    record = CuPairRun(config(), pair()[0], workers).data["libraries"]
    assert record == dict(lammps=known, partn=None, ira=known)
    assert native.agreed([]) == native.agreed([{}]) == dict(lammps=None, partn=None)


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
    r = rotations[0]
    moved = ReconstructionOutput(
        cell.positions + 0.04, r.saddle_positions, r.min2_positions, 0.0
    )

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
        # A path that starts elsewhere is not kept for the draw
        kept = [None if p is moved else p for p in paths]
        assert all(p is q for p, q in zip(active.table.checked, kept, strict=True))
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
    second = ReconstructionOutput(
        cell.positions, r.saddle_positions + 0.04, r.min2_positions, 0.0
    )
    assert not audit(hops, rotations + [second])["flagged"]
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
    drawn = table(energy_barrier=[0.1, 0.4, 0.4], k=[0.1, 0.001, 0.001], refined=["T", "F", "F"])  # fmt: skip
    run.note_placements(
        refinement, subset, SimpleNamespace(left_out=left_out, table=drawn)
    )
    run.review = dict(distant=False, flagged=False)
    rows = table(energy_barrier=[0.1])
    x = cell.positions
    still = ReconstructionOutput(x, x, x, 0.0)
    run.accept(Draw(1, 0, 1.0, 0.05, 1e-12), rows, x, still, x)
    placements = json.loads(run.steps.read_text())["placements"]
    assert placements["failed"] == [failure | dict(barrier_eV=0.1, rate_ps_inv=0.1)]
    assert placements["left_out"] == left_out
    # two sites: one native copy at the stored barrier, two added ones not placed
    assert placements["unrefined_rate_ps_inv"] == pytest.approx(0.002)
    assert placements["unplaced_rate_ps_inv"] == pytest.approx(0.004)
    assert run.data["failed_placements"] == 4


def test_the_final_list_decides_how_much_is_refined(monkeypatch):
    """An exit that refines to a slow one leaves the stored exits with more than `refine_thr` allows.

    The slower event is then refined too, and the list keeps each exit once.
    Gap: the cut is taken from stored rates, and no example has an exit that slows down.
    """
    run = CuPairRun(config(), pair()[0])
    subset = pd.DataFrame(dict(idx_ref=[1, 2, 3], event_id=["a", "b", "c"], k=[1.0, 5e-5, 1e-9], energy_barrier=[0.1, 0.5, 1.0], sym_matrix=[[0]] * 3, sym_native=[1] * 3))  # fmt: skip
    live = {1: 0.001, 2: 4e-5, 3: 1e-9}
    refinement = SimpleNamespace(
        failures=[],
        k_thr=1e-3,
        atomic_environment=SimpleNamespace(get_atoms_with_id=lambda _: [7]),
        get_total_refinements_todo=lambda rows: (len(rows), np.ones(len(rows))),
    )

    def rows():
        refined = ["T" if k >= refinement.k_thr else "F" for k in subset.k]
        rates = [live[r] if f == "T" else k for r, k, f in zip(subset.idx_ref, subset.k, refined, strict=True)]  # fmt: skip
        return table(energy_barrier=[0.1] * 3, num_reference_event=[1, 2, 3], k=rates, refined=refined)  # fmt: skip

    kmc = KMC.__new__(KMC)
    kmc.cu_pair, kmc.total_energy = run, 0.0
    kmc.system = SimpleNamespace(positions=np.zeros((1, 3)))
    kmc.atomic_environment = SimpleNamespace(atomic_environment_list=[1])
    for name in ("remove_repeats", "inspect"):
        monkeypatch.setattr(run, name, lambda *_: None)
    run.review = dict(flagged=False)
    kmc.active_table = ActiveEventTable(SimpleNamespace(), None)
    kmc.active_table.table = rows()
    refinement.get_successes_results = rows
    refinement.lower_cut = lambda _s, _e, cut: setattr(refinement, "k_thr", cut)
    kmc.add_active_events = lambda new: setattr(kmc.active_table, "table", new)
    kmc._deduplicate = lambda _: None
    kmc._settle_cu_pair(refinement, subset)
    assert refinement.k_thr == 5e-5
    assert list(kmc.active_table.table.refined) == ["T", "T", "F"]
    assert run.placements["unrefined_rate_ps_inv"] == pytest.approx(1e-9)


def test_the_script_defaults_are_the_checked_settings():
    """A prepared input has every check on, and an input that would bias the record is refused.

    Gap: no example input sets a Cu run number.
    """
    cfg = config()
    assert cfg.control.cu_check_paths and cfg.control.cu_check_rotations
    assert cfg.control.cu_unique_fast and cfg.control.cu_unique_all
    assert cfg.control.cu_hold
    assert cfg.ira.added_copies and not cfg.control.refine_all
    assert cfg.control.refine_thr == pytest.approx(0.9999)
    assert (cfg.partn.fire_mode, cfg.partn.neighbor_skin) == ("fire/artn", 0.5)
    assert (cfg.rateconstant.k0, cfg.rateconstant.T) == (1.25, 500.0)
    assert cfg.partn.r_max_attempts == 5
    assert config("--refine-all", "--driver", "next_displ").control.refine_all
    record = CuPairRun(config("--skin", "default"), pair()[0]).data
    assert record["neighbor_skin_A"] == 2.0  # LAMMPS's own, metal units
    Path("cu_pair.json").unlink()
    Path("cu_pair_steps.jsonl").unlink()
    assert config("--skin", "1.5").partn.neighbor_skin == 1.5
    once = config("--refine-attempts", "1")
    assert once.partn.r_max_attempts == 1
    assert CuPairRun(once, pair()[0]).data["refine_attempts"] == 1
    limit = "\n[pARTn]\n", "\n[pARTn]\nr_delr_sad_max_thr = {}\n"
    for bad in (["--refine-attempts", "0"], ["--refine-thr", "0"], ["--k0", "nan"], ["--no-check-paths"], ["--seed", "0"], ["--no-unique-fast"]):  # fmt: skip
        with pytest.raises(ValueError):
            config(*bad)
    for bad in ("0", "nan", "none"):
        with pytest.raises(SystemExit):
            config("--skin", bad)
    text = Path("input.in").read_text()
    for old, new in (
        ("added_copies = True", "added_copies = False"),
        ("style = partn\n", "style = partn\nactive_volume = True\nrmov = 14\nrbuff = 6\n"),
        ("seed = 12", "seed = 0"),
        ("cu_pair_run_id = 3\n", ""),
        (limit[0], limit[1].format("inf")),
        (limit[0], limit[1].format("nan")),
        (limit[0], "\n[pARTn]\nr_delr_sad_thr = inf\n"),
    ):  # fmt: skip
        assert old in text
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


def _filtered(run, x, paths, environments=6, **columns):
    """Run the filters on rows with these reconstructions, and return the kept references."""
    active = ActiveEventTable(SimpleNamespace(), None)
    active.table = table(energy_barrier=[0.1] * len(paths)).assign(**columns)
    outcomes = dict(enumerate(paths))
    run.remove_repeats(active, x, environments, lambda i, _: outcomes[i])
    return list(active.table.num_reference_event)


def test_an_overfull_far_list_is_reduced_to_its_eight_translations():
    """Only a list whose every direction is a set of copies loses rows. Any doubt keeps it whole and flags it.

    Gap: the engine compares placements within 0.4 A and on one atom at a time.
    """
    cell, hops, _ = far_pair()
    x = cell.positions
    run = CuPairRun(config("--no-unique-all"), cell)
    p = hops[0]

    def moved(dx):
        return ReconstructionOutput(x, p.saddle_positions + dx, p.min2_positions, 0.0)

    ok = [Ok(path) for path in hops]
    assert _filtered(run, x, ok) == list(range(8)) and run.filters == []
    # The lowest reference is kept, whatever the order of the rows
    refs = [9, *range(1, 8), 0, 8]
    kept = _filtered(run, x, ok + [Ok(p), Ok(p)], num_reference_event=refs)
    assert sorted(kept) == list(range(8))
    (report,) = run.filters
    assert not report["refused"] and len(report["removed"]) == 2
    assert {r["kept_reference"] for r in report["removed"]} == {0}
    assert report["total_before_ps_inv"] == pytest.approx(0.5)
    assert report["total_after_ps_inv"] == pytest.approx(0.4)
    lost = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed"))
    for extra, columns in (
        ([Ok(moved(0.04))], {}),  # another saddle to the same product
        ([Ok(moved([0.007, 0, 0])), Ok(moved([0.014, 0, 0]))], {}),  # no chains
        ([Ok(p)], dict(energy_barrier=[0.1] * 8 + [0.102])),
        ([Ok(p)], dict(refined=["T"] * 8 + ["F"])),
        ([lost], {}),
    ):
        size = 8 + len(extra)
        assert len(_filtered(run, x, ok + extra, **columns)) == size
        assert run.filters[0]["refused"] and not run.filters[0]["removed"]
    assert (
        len(_filtered(run, x, ok[:-1] + [Ok(p), Ok(p)])) == 9
    )  # one direction missing
    assert run.filters[0]["refused"] == ["incomplete directions"]


def test_a_failed_copy_of_a_verified_capture_leaves_the_draw():
    """A placement can miss its product, land on a capture that another row verifies, and double its rate.

    A path that differs from every verified one is an exit of its own and stays.
    Gap: the far rule needs eight directions, and the engine drops a failed row only once it is drawn.
    """
    cell, perfect = pair()
    x = cell.positions.copy()
    run = CuPairRun(config("--no-unique-all"), cell)
    saddle = x.copy()
    saddle[0, 0] += 0.3
    valid = Ok(ReconstructionOutput(x, saddle, perfect, 0.0))

    def missed(start=x, delta=0.005, product=perfect):
        other = saddle.copy()
        other[1, 0] += delta + 12  # also across the boundary
        landing = ReconstructionOutput(start, other, product, 0.0)
        return Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed", variables={"landing": landing}))  # fmt: skip

    def kept(paths, barriers=None, atom=0):
        barriers = barriers or [0.0684] * len(paths)
        return _filtered(run, x, paths, 12, atom_index=atom, energy_barrier=barriers)

    assert kept([missed(), valid]) == [1]
    (report,) = run.filters
    assert report["kind"] == "failed" and report["removed"][0]["reference"] == 0
    assert report["removed"][0]["saddle_max_A"] == pytest.approx(0.005)
    assert kept([valid, missed()]) == [0]
    assert kept([valid, missed()], atom=[0, 1]) == [0]
    for other, outcome in (
        (missed(x + 0.03), "unresolved"),
        (missed(delta=0.02), "own_exit"),
        (missed(product=x), "unresolved"),  # it returns to the start
    ):
        assert kept([valid, other]) == [0, 1] and run.filters == []
        assert [s["outcome"] for s in run.settled] == [outcome]
    assert kept([valid, missed()], [0.0684, 0.070]) == [0, 1]
    assert run.settled[0]["outcome"] == "unresolved"
    # Two verified copies: one is chosen only if copies may be removed
    assert kept([missed(), valid, valid]) == [0, 1, 2]
    assert run.filters[0]["refused"]
    run.unique_all = True
    assert kept([missed(), valid, valid]) == [1]
    run.unique_fast = False
    assert kept([valid, missed()]) == [0, 1] and run.settled == []


def test_a_failed_placement_that_is_not_drawn_is_settled_or_holds_the_draw():
    """A failed slow row next to a verified one is judged by its measured path, whichever row a draw would take.

    A copy leaves the list. Another product or saddle stays, with the end that was
    measured. A start elsewhere, a failure without a landing and a lost way back
    hold the list, unless a further refinement recovers the path.
    Gap: the engine checks a row only once it is drawn, and its rate shortens the wait before that.
    """
    cell, hops, rotations = far_pair()
    x, turn = cell.positions, rotations[0]
    run = CuPairRun(config(), cell)
    near = np.flatnonzero((turn.saddle_positions != x).any(axis=1))

    def missed(start=x, shift=0.0, product=turn.min2_positions):
        path = ReconstructionOutput(start, turn.saddle_positions + [shift, 0, 0], product, 0.0)  # fmt: skip
        return Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed", variables={"landing": path}))  # fmt: skip

    def judged(outcome, refine=None):
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table = table(energy_barrier=[0.0967, 0.228286, 0.228631], k=[0.106, 0.0050, 0.00496]).assign(neighbors=[near] * 3, final_positions=[turn.min2_positions[near]] * 3, saddle_positions=[turn.saddle_positions[near]] * 3, outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip
        outcomes = {0: Ok(hops[0]), 1: Ok(turn), 2: outcome}

        def reconstruct(i, table):
            if table.table.at[i, "energy_barrier"] in (0.2279, 0.2284):
                return Ok(turn)  # refined further
            return outcomes[i]

        run.remove_repeats(active, x, 12, reconstruct, refine)
        run.inspect(active, x, 12, reconstruct)
        return active.table, run.review

    rows, review = judged(missed(shift=0.004))
    assert list(rows.num_reference_event) == [0, 1] and not review["flagged"]
    assert review["filters"][0]["total_after_ps_inv"] == pytest.approx(0.111)
    assert [s["outcome"] for s in review["settled"]] == ["copy"]
    other = hops[1].min2_positions
    for shift, product, close in ((0.0, other, 0), (0.3, turn.min2_positions, 1)):
        rows, review = judged(missed(shift=shift, product=product))
        assert len(rows) == 3 and not review["flagged"]
        assert rows.checked[2].min2_positions is product
        np.testing.assert_array_equal(rows.final_positions[2], product[near])
        assert len(review["close_saddles"]) == close
    # A saddle 0.11 A off along a soft direction, which more force calls bring together
    for ends, size in (((0.0, 0.0004), 2), ((0.0, 0.04), 3), ((None, 0.0), 3)):
        found = [None if d is None else (turn.saddle_positions + [d, 0, 0], 0.2279) for d in ends]  # fmt: skip
        rows, review = judged(missed(shift=0.11), lambda _, i, f=found: f[: len(i)])
        assert len(rows) == size and not review["flagged"]
        assert len(review["close_saddles"]) == size - 2
        for removed in [r for f in review["filters"] for r in f["removed"]]:
            assert removed["saddle_max_A"] == pytest.approx(0.0004)
            assert removed["first_saddle_max_A"] == pytest.approx(0.11)
    gone = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN1, "missed", variables=dict(start=x + 0.5, saddle=turn.saddle_positions)))  # fmt: skip
    for outcome in (missed(start=x + 0.02), Ok(missed(x + 0.02).err_value().variables["landing"]), gone):  # fmt: skip
        rows, review = judged(outcome)
        assert len(rows) == 3 and review["flagged"]
        (warning,) = review["warnings"]
        assert warning["kind"] == "unresolved_exit" and warning["reference"] == 2
        assert judged(outcome, lambda *_: [None])[1]["flagged"]
        # A further search that ends at another saddle says nothing of this row
        for shift, barrier in ((0.5, 0.2284), (0.0, 0.2384)):
            far = (turn.saddle_positions + [shift, 0, 0], barrier)
            assert judged(outcome, lambda _, i, f=far: [f] * len(i))[1]["flagged"]
    rows, review = judged(gone, lambda _, i: [(turn.saddle_positions, 0.2284)] * len(i))
    assert len(rows) == 2 and not review["flagged"]
    lines = run.failures.read_text().splitlines()
    assert {"atoms", "minimum_A", "landing_shift_A"} <= set(json.loads(lines[0]))
    # A start that was missed is kept, although no landing exists
    last = [json.loads(line) for line in lines if "INVALID_MIN1" in line][0]
    np.testing.assert_allclose(last["start_shift_A"], 0.5)
    assert "landing_shift_A" not in last


def test_an_exit_the_engine_dropped_returns_unless_its_evidence_is_kept():
    """The engine drops rows within 0.4 A. Only a copy, a close saddle of one rotation or a path back to the start stays out, with its evidence.

    A close saddle of any other slow hop returns, and holds the list if a further
    refinement cannot tell the two apart. The rate of a dropped row plays no part,
    because the total is not final yet.
    Gap: the engine's own checks have no whole-cell comparison and no record of what they drop.
    """
    cell, hops, rotations = far_pair()
    x, turn = cell.positions, rotations[0]
    run = CuPairRun(config(), cell)

    def off(path, shift):
        return ReconstructionOutput(x, path.saddle_positions + [shift, 0, 0], path.min2_positions, 0.0)  # fmt: skip

    def judged(paths, barriers, refine=None, size=2, **columns):
        rows = table(energy_barrier=barriers, k=1.25 * np.exp(-np.array(barriers) / (KB * 500))).assign(neighbors=[np.arange(4)] * len(paths), final_positions=None, saddle_positions=None, outer_atoms=None, outer_saddle_displacements=None).assign(**columns)  # fmt: skip
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table, active.dropped = rows[:size].copy(), rows[size:].copy()

        def reconstruct(i, t):
            return paths[t.table.at[i, "num_reference_event"]]

        run.remove_repeats(active, x, 12, reconstruct, refine)
        run.inspect(active, x, 12, reconstruct)
        return list(active.table.num_reference_event), run.review

    lost = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed"))
    paths = [Ok(hops[0]), Ok(turn), Ok(hops[0]), Ok(off(turn, 0.3)), Ok(hops[1]), Ok(off(hops[0], 0.3)), lost, lost, Ok(ReconstructionOutput(x, x + 0.1, x, 0.0))]  # fmt: skip
    kept, review = judged(paths, [0.1, 0.23, 0.1, 0.2302, 0.1, 0.1, 0.1, 0.1, 0.1], added=[None] * 6 + [True, None, True])  # fmt: skip
    # An added copy that fails without a trace is in doubt, like any other row
    assert kept == [0, 1, 4, 5, 6, 7] and review["flagged"]
    assert [r["reference"] for r in run.restored] == [4, 5, 6, 7]
    assert [s["outcome"] for s in run.settled] == ["unresolved"] * 2
    copy, rotation, back = run.merged
    assert [m["kind"] for m in run.merged] == ["copy", "rotation", "returns"]
    assert (copy["reference"], copy["kept_reference"]) == (2, 0)
    assert (rotation["reference"], rotation["kept_reference"]) == (3, 1)
    assert rotation["rotation"] == rotation["kept_rotation"] == "+y"
    assert rotation["saddle_max_A"] == pytest.approx(0.3)
    assert back["reference"] == 8 and back["return_max_A"] == 0
    for entry in run.merged:
        collector.check_merged(entry)

    # A slow translation is no rotation, however close its saddles are
    slow = [Ok(hops[0]), Ok(off(hops[0], 0.25))]
    own = lambda t, rows: [(slow[t.table.at[i, "num_reference_event"]].ok_value().saddle_positions, 0.18) for i in rows]  # noqa: E731  # fmt: skip
    for refine, flagged in ((None, False), (own, False), (lambda _, i: [None] * len(i), True)):  # fmt: skip
        kept, review = judged(slow, [0.18, 0.18], refine, size=1)
        assert kept == [0, 1] and run.merged == [] and review["flagged"] == flagged
    # A rotation outside its band or its energy window returns too
    for barriers in ([0.36, 0.36], [0.23, 0.236]):
        assert judged([Ok(turn), Ok(off(turn, 0.3))], barriers, size=1)[0] == [0, 1]
    # A dropped exit that carries less than 0.01 % of the first total
    kept, _ = judged([Ok(hops[0]), Ok(hops[0]), Ok(turn)], [0.1, 0.1, 0.48])
    assert kept == [0, 2]


def test_one_comparison_decides_and_its_evidence_is_complete():
    """Copies agree at the start too, and a further refinement has to stay on its path. The kept row gets the barrier that made it a copy.

    Gap: the collector refuses such a record only once the run is over.
    """
    cell, hops, _ = far_pair()
    x, p = cell.positions, hops[0]
    run = CuPairRun(config(), cell)

    def off(shift, start=0.0):
        return ReconstructionOutput(x + [start, 0, 0], p.saddle_positions + [shift, 0, 0], p.min2_positions, 0.0)  # fmt: skip

    def judged(paths, barriers, tight=None, again=None):
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table = table(energy_barrier=barriers, k=1.25 * np.exp(-np.array(barriers) / (KB * 500))).assign(neighbors=[np.arange(4)] * 2, final_positions=None, saddle_positions=None, outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip

        def reconstruct(i, t):  # a trial is a table of one row
            return Ok(again if len(t.table) == 1 and again else paths[i])

        def refine(_, rows):
            return [(p.saddle_positions + [tight[i][0], 0, 0], tight[i][1]) for i in rows]  # fmt: skip

        run.remove_repeats(active, x, 12, reconstruct, refine if tight else None)
        run.inspect(active, x, 12, reconstruct)
        return active.table, run.review

    # Each starts within 0.01 A of the minimum, but not of the other
    rows, review = judged([off(0, 0.008), off(0, -0.008)], [0.1, 0.1])
    assert len(rows) == 2 and review["flagged"]
    # The two searches met at one saddle, which was not the first row's
    for barriers in ([0.13, 0.10], [0.10, 0.10]):
        rows, review = judged([off(0.25), off(0)], barriers, [(0, 0.10)] * 2, off(0))
        assert len(rows) == 2 and review["flagged"]
    # It moved a little, and no longer leads to the same product
    rows, review = judged([off(0.05), off(0)], [0.1] * 2, [(0, 0.1)] * 2, hops[1])
    assert len(rows) == 2 and review["flagged"]
    # One saddle, 3 meV under the listed barrier of the kept row
    rows, review = judged([off(0.05), off(0)], [0.103, 0.1], [(0, 0.1)] * 2, off(0))
    assert len(rows) == 1 and not review["flagged"]
    assert rows.energy_barrier[0] == 0.1 and rows.checked[0].saddle_positions[0, 0] == p.saddle_positions[0, 0]  # fmt: skip
    (report,) = review["filters"]
    assert report["rerated"][0]["barrier_eV"] == 0.103
    kept = dict(atom=0, reference=0, rate_ps_inv=float(rows.k[0]))
    step = dict(audit=review, candidates=[kept], rejected=[], total_rate_ps_inv=float(rows.k.sum()))  # fmt: skip
    assert collector.check_filters(step, dict(unique_fast=True, unique_all=True)) == 1


@pytest.mark.parametrize("where", ["min1", "saddle", "min2"])
def test_a_group_loses_rows_only_if_every_pair_agrees(where):
    """Three rows of which two do not match stay in the list and hold it, in every order, whoever dropped them.

    Gap: the engine and a row-by-row check keep the first of a chain and drop the rest.
    """
    cell, hops, _ = far_pair()
    x, run = cell.positions, CuPairRun(config(), cell)
    names = [f"{name}_positions" for name in ("min1", "saddle", "min2")]

    def judged(shifts, size, refine):
        paths = []
        for shift in shifts:
            frames = {name: getattr(hops[0], name).copy() for name in names}
            frames[f"{where}_positions"][0, 0] += shift
            paths.append(Ok(ReconstructionOutput(**frames, min2_etot=0.0)))
        rows = table(energy_barrier=[0.1] * 3, atom_index=0)
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table, active.dropped = rows[:size].copy(), rows[size:].copy()
        rec = lambda i, t: paths[t.table.at[i, "num_reference_event"]]  # noqa: E731
        run.remove_repeats(active, x, 12, rec, refine)
        run.inspect(active, x, 12, rec)
        return len(active.table), run.review

    for refine in (None, lambda _, rows: [None] * len(rows)):
        for size in (1, 2, 3):
            for shifts in permutations((0.0, 0.008, -0.008)):
                kept, review = judged(shifts, size, refine)
                assert kept == 3 and review["flagged"] and review["merged"] == []
                (doubt,) = review["filters"][0]["doubts"]
                assert len(doubt["rows"]) == 3
                (pair,) = doubt["pairs"]
                assert "0.016 A apart" in pair["reason"]
            kept, review = judged((0.0, 0.004, -0.004), size, refine)
            assert kept == 1 and not review["flagged"]


def test_a_removal_that_makes_slow_rows_count_brings_them_into_the_comparison():
    """Three slow rows, of which two do not match, hold the list in every order once a fast copy leaves it.

    Gap: under the first total one of them may be wrong, so it was never compared.
    """
    cell, hops, _ = far_pair()
    x, run = cell.positions, CuPairRun(config(), cell)
    barriers = np.array([0.1, 0.1, 0.48, 0.48, 0.48])
    missed = ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "", variables=dict(landing=hops[1]))  # fmt: skip

    def judged(shifts):
        slow = []
        for shift in shifts:
            saddle = hops[0].saddle_positions.copy()
            saddle[0, 0] += shift
            slow.append(Ok(replace(hops[0], saddle_positions=saddle)))
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table = table(energy_barrier=barriers, k=1.25 * np.exp(-barriers / (KB * 500)))  # fmt: skip
        assert len(run._material(active)) == 4
        outcomes = [Ok(hops[1]), Err(missed), *slow]
        rec = lambda i, t: outcomes[t.table.at[i, "num_reference_event"]]  # noqa: E731
        run.remove_repeats(active, x, 12, rec, lambda _, rows: [None] * len(rows))
        run.inspect(active, x, 12, rec)
        assert run.settled[0]["outcome"] == "copy"
        return active.table.num_reference_event.tolist(), run.review["flagged"]

    for shifts in permutations((0.0, 0.008, -0.008)):
        assert judged(shifts) == ([0, 2, 3, 4], True)
    for shifts in permutations((0.0, 0.004, -0.004)):
        assert judged(shifts) == ([0, 2], False)


def test_the_paths_that_were_compared_last_are_the_evidence_and_the_draw():
    """A further refinement that moves two starts or products apart holds the list. Otherwise the kept row executes the path of the proof.

    Gap: the first distances say nothing of the path that replaces them.
    """
    cell, hops, _ = far_pair()
    x, p, run = cell.positions, hops[0], CuPairRun(config(), cell)

    def path(saddle, start=0.0, end=0.0):
        frames = [q.copy() for q in (x, p.saddle_positions, p.min2_positions)]
        for frame, shift in zip(frames, (start, saddle, end), strict=True):
            frame[0, 0] += shift
        return ReconstructionOutput(*frames, 0.0)

    for start, end, size in ((0.008, 0, 2), (0, 0.008, 2), (0.004, 0.003, 1)):
        for order in ([0, 1], [1, 0]):
            first, last = ([(path(0.025), path(-0.025))[j] for j in order], [(path(0.002, -start, -end), path(-0.002, start, end))[j] for j in order])  # fmt: skip
            active = ActiveEventTable(SimpleNamespace(), None)
            active.table = table(energy_barrier=[0.1005, 0.1]).assign(neighbors=[np.arange(4)] * 2, final_positions=None, saddle_positions=None, outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip
            rec = lambda i, t: Ok((first if t is active else last)[i])  # noqa: B023, E731
            run.remove_repeats(active, x, 12, rec, lambda _, rows: [(last[i].saddle_positions, 0.1) for i in rows])  # noqa: B023  # fmt: skip
            run.inspect(active, x, 12, rec)
            assert len(active.table) == size and run.review["flagged"] == (size == 2)
        if size == 1:
            (proof,) = run.filters[-1]["removed"]
            assert proof["first_source_max_A"] == 0 and proof["rotation"] is None
            assert proof["source_max_A"] == pytest.approx(0.008)
            assert proof["product_max_A"] == pytest.approx(0.006)
            collector.check_copy(proof)
            drawn = active.table.checked[0]
            for name in ("min1_positions", "saddle_positions", "min2_positions"):
                np.testing.assert_array_equal(getattr(drawn, name), getattr(last[0], name))  # fmt: skip


def test_a_failed_placement_keeps_its_own_saddle_over_the_whole_cell():
    """A retry is judged by the atom that moved most from the installed saddle, near or far. The limit is wider only for the rotation that the event predicts.

    Gap: the neighbours of the centre say nothing of the atoms beyond.
    """
    cell, hops, rotations = far_pair()
    x, run = cell.positions, CuPairRun(config(), cell)
    size = cell.cell[0, 0]

    def judged(path, shift, predicted=None):
        near = np.flatnonzero((path.saddle_positions != x).any(axis=1))
        still = next(i for i in range(len(x)) if i not in near)
        saddle = path.saddle_positions.copy()
        saddle[still, 0] += shift
        barrier = 0.1 if path is hops[0] else 0.23
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table = table(energy_barrier=[barrier]).assign(neighbors=[near[:1]], saddle_positions=[path.saddle_positions[near[:1]]], final_positions=[(predicted or path).min2_positions[near[:1]]], outer_atoms=[near[1:]], outer_saddle_displacements=[run.fcc.wrap(path.saddle_positions - x)[near[1:]]])  # fmt: skip
        if predicted is None:  # both atoms of the turn, to tell its sign
            active.table = active.table.assign(neighbors=[near], saddle_positions=[path.saddle_positions[near]], final_positions=[path.min2_positions[near]], outer_atoms=None)  # fmt: skip
        lost = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN1, "missed"))
        found = Ok(ReconstructionOutput(x, saddle, path.min2_positions, 0.0))
        rec = lambda i, t: lost if t is active else found  # noqa: E731
        run.remove_repeats(active, x, 12, rec, lambda *_: [(saddle, barrier + 0.001)])
        run.inspect(active, x, 12, rec)
        (entry,) = run.settled
        collector.check_settled(entry)
        assert entry["moved_A"] == pytest.approx(shift % size)
        assert run.review["flagged"] == (entry["outcome"] == "unresolved")
        return entry["outcome"], entry["moved_limit_A"]

    assert judged(hops[0], 0.05) == judged(hops[0], size) == ("own_exit", 0.1)
    assert judged(hops[0], 0.25) == ("unresolved", 0.1)
    assert judged(rotations[0], 0.25) == ("own_exit", 0.4)
    assert judged(rotations[0], 0.45) == ("unresolved", 0.4)
    # The event was to lead elsewhere
    assert judged(rotations[0], 0.25, hops[0]) == ("unresolved", 0.1)


def test_a_failed_row_over_a_neighbouring_minimum_leaves_only_if_all_of_it_is_shown():
    """A saddle on the ridge of a listed rotation that joins a listed neighbour to its own turn is no exit. If one part is not shown, the row stays and holds the list.

    Gap: a reconstruction that misses the start does not tell a lost exit from another minimum's.
    """
    cell, hops, rotations = far_pair()
    x, turn, hop = cell.positions, rotations[0], hops[0]
    run = CuPairRun(config(), cell)
    beside = hop.min2_positions
    i, j = run.fcc.assign(beside)[2]["sia_atoms"]
    beyond = beside.copy()  # the neighbour, turned back on its own site
    centre = beside[i] + run.fcc.wrap(beside[j] - beside[i]) / 2
    beyond[i], beyond[j] = centre + [0.8, 0, 0], centre - [0.8, 0, 0]
    across = beyond.copy()  # the same, but over the ridge of the opposite turn
    across[[i, j]] = beyond[[j, i]]
    opposite = rotations[1].min2_positions
    saddle, further = (turn.saddle_positions.copy() for _ in range(2))
    saddle[0, 0] += 0.2
    further[0, 0] += 0.35

    def relax(frame, near=beside, far=beyond, close=beside):
        base = min((saddle, further), key=lambda s: run.fcc.gap(frame, s))
        step, back = run.fcc.wrap(frame - base), run.fcc.wrap(x - base)
        part = np.linalg.norm(step) / np.linalg.norm(back)
        if np.allclose(step, part * back):  # straight toward the start
            return close if part < 0.1 else near
        return far

    def judged(rows=(hop, turn), predicted=beyond, off=0.001, again=further, back=False, last=None, **ends):  # fmt: skip
        """``back``: one step back gives the predicted path. ``last``: the hops refined further."""
        paths = [Ok(path) for path in rows]
        size, barriers = len(rows), [0.23 if path is turn else 0.1 for path in rows]
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table = table(energy_barrier=[*barriers, 0.23 + off]).assign(neighbors=[np.arange(len(x))] * (size + 1), saddle_positions=[*(p.saddle_positions for p in rows), saddle], final_positions=[*(p.min2_positions for p in rows), predicted], outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip

        def reconstruct(i, t):
            if i < size and last is not None and t is not active:
                return Ok(last)
            if i < size:
                return paths[i]
            here = t.table.at[i, "saddle_positions"]
            if back and run.fcc.wrap(here - saddle)[0, 0] < -0.005:
                return Ok(ReconstructionOutput(x, here, predicted, 0.0))
            lost = dict(start=beside, saddle=t.table.at[i, "saddle_positions"])
            return Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN1, "missed", variables=lost))  # fmt: skip

        def refine(_, labels):
            if last is not None and labels != [size]:
                return [(last.saddle_positions, 0.1)] * len(labels)
            return [None if again is None else (again, 0.23)] * len(labels)

        run.remove_repeats(active, x, 12, reconstruct, refine, lambda frame: relax(frame, **ends))  # fmt: skip
        run.inspect(active, x, 12, reconstruct)
        step = dict(audit=run.review, candidates=run._candidates(active.table), rejected=[], total_rate_ps_inv=float(active.table.k.sum()))  # fmt: skip
        return len(active.table) - size, run.review["flagged"], step

    settings = dict(unique_fast=True, unique_all=True)
    for options in ({}, dict(again=None), dict(predicted=turn.min2_positions)):
        left, flagged, step = judged(**options)
        assert (left, flagged) == (0, False)
        (entry,), (report,) = run.settled, run.filters
        assert entry["outcome"] == report["kind"] == "elsewhere"
        (proof,) = report["removed"]
        assert entry["kept_reference"] == 1 and proof["near_reference"] == 0
        assert {proof[f"{k}_rotation"] for k in ("predicted", "far", "kept")} == {"+y"}
        assert proof["predicted_on_site"] is (options.get("predicted") is not None)
        assert collector.check_filters(step, settings) == 1
        used = "kept" if proof["predicted_on_site"] else "far"
        for key, value in (("clear_A", 0.01), ("parted_A", 0.0), ("saddle_max_A", 0.5), ("near_side_max_A", 0.1), ("kept_rotation", None), ("kept_rotation", "-y"), ("predicted_rotation", "-y"), ("far_rotation", None), (f"{used}_product_max_A", 0.5), ("predicted_on_site", None)):  # fmt: skip
            with pytest.raises(ValueError):
                collector.check_elsewhere(proof | {key: value})
        for key in ("near_reference", "kept_reference", "near_rate_ps_inv"):
            old, proof[key] = proof[key], 9
            with pytest.raises(ValueError, match="missing from the draw"):
                collector.check_filters(step, settings)
            proof[key] = old
    entry["reference"] = 7
    with pytest.raises(ValueError, match="without its evidence"):
        collector.check_filters(step, settings)
    for options in (
        dict(close=x),  # closer to the saddle, the ridge leads to the start
        dict(far=x),
        dict(far=beside),
        dict(rows=(hop,)),  # no rotation is listed, or not this neighbour
        dict(rows=(turn,)),
        dict(predicted=opposite),  # that turn would be lost, wherever the far side is
        dict(predicted=opposite, far=opposite),
        dict(predicted=turn.min2_positions, far=opposite),
        dict(far=opposite),
        dict(far=across),  # the far side is no turn over the ridge of the hop
        dict(predicted=across, far=across),
        dict(predicted=hops[4].min2_positions),
        dict(off=0.006),
    ):
        assert judged(**options)[:2] == (1, True), options
    # The opposite turn is no reason to lose the predicted one if it can be found
    left, flagged, step = judged(predicted=opposite, far=opposite, back=True)
    assert (left, flagged) == (1, False) and not run.filters
    assert (run.settled[0]["outcome"], run.settled[0]["rotation"]) == ("own_exit", "-y")
    assert collector.check_filters(step, settings) == 0

    def near(gap, shift):
        end, top = beside.copy(), hop.saddle_positions.copy()
        end[5, 0] += gap
        top[5, 0] += shift
        return replace(hop, min2_positions=end, saddle_positions=top)

    # Two copies of the hop end 0.008 A from the near side, and the one that stays
    # takes another path. Only where that one ends counts
    for gap, left in ((0.0, -1), (0.016, 0)):
        rows = (near(0.008, 0.0), near(0.008, 0.02), turn)
        found = judged(rows=rows, last=near(gap, 0.01))
        assert found[:2] == (left, gap > 0)
        assert run.settled[0]["outcome"] == ("unresolved" if gap else "elsewhere")
        reports = {r["kind"]: r["removed"] for r in run.filters}
        assert len(reports["all"]) == 1
        if not gap:
            (proof,) = reports["elsewhere"]
            assert proof["near_side_max_A"] == 0.0 and proof["near_reference"] == 0
            assert collector.check_filters(found[2], settings) == 2


def test_a_merged_rotation_needs_a_row_that_supports_it_as_it_is_drawn():
    """The engine drops a rotation next to a row that a further refinement then changes. It stays out only if some row of the draw is still within the limits.

    Otherwise it returns before the draw, and a row that cannot be told from the new
    path holds the list.
    Gap: the distances to the listed path say nothing of the path that replaces it.
    """
    cell, _, rotations = far_pair()
    x, turn, cfg = cell.positions, rotations[0], config()
    run, near = CuPairRun(cfg, cell), NeighborsList(cell, 3.1, 6.5)
    settings = dict(unique_fast=True, unique_all=True)

    def path(saddle, end):
        frames = [turn.saddle_positions.copy(), turn.min2_positions.copy()]
        for frame, shift in zip(frames, (saddle, end), strict=True):
            frame[1, 0] += shift
        return ReconstructionOutput(x, *frames, 0.0)

    def judged(final=(0.0, 0.008, 0.23), dropped=(-0.3, 0.0, 0.23), other=None, lost=False):  # fmt: skip
        """Merge reference 2 into 0, which reference 1 makes take the path ``final``."""
        ends = [(0.0, 0.008, 0.23), (0.02, 0.008, 0.23), dropped]
        ends += [other] if other else []
        paths, barriers = [path(*e[:2]) for e in ends], np.array([e[2] for e in ends])
        atoms = [0, 1, 0, 2][: len(ends)]
        around = [np.asarray(near.get_neighbors("rcut", i), dtype=int) for i in atoms]
        products = [p.min2_positions for p in paths]
        products[1] = rotations[1].min2_positions  # predicted, but it lands on +y
        active = ActiveEventTable(cfg, None)
        active.table = table(energy_barrier=barriers, atom_index=atoms, k=1.25 * np.exp(-barriers / (KB * 500))).assign(neighbors=around, saddle_positions=[p.saddle_positions[n] for p, n in zip(paths, around, strict=True)], final_positions=[p[n] for p, n in zip(products, around, strict=True)], outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip
        if other:  # the engine kept this one
            kept = active.table.iloc[[3]]
            active.table = active.table.iloc[:3].copy()
        active.remove_duplicates(cell.cell, near)
        assert list(active.dropped.num_reference_event) == [2]
        if other:
            active.table = pd.concat([active.table, kept], ignore_index=True)

        def reconstruct(i, t):
            if t is not active:
                return Ok(path(*final[:2]))
            reference = t.table.at[i, "num_reference_event"]
            if reference == 1 or (lost and reference == 2):
                landing = dict(landing=paths[reference])
                return Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed", variables=landing))  # fmt: skip
            return Ok(paths[reference])

        def refine(_, rows):
            return [(path(*final[:2]).saddle_positions, final[2])] * len(rows)

        run.remove_repeats(active, x, 12, reconstruct, refine)
        run.inspect(active, x, 12, reconstruct)
        step = dict(audit=run.review, candidates=run._candidates(active.table), rejected=[], total_rate_ps_inv=float(active.table.k.sum()))  # fmt: skip
        assert collector.check_filters(step, settings) == sum(len(r["removed"]) for r in run.filters)  # fmt: skip
        assert run.settled[0]["outcome"] == "copy"
        return list(active.table.num_reference_event), run.review["flagged"], step

    # The kept row stays within the limits, at its own barrier or at a new one
    for final in ((0.0, 0.008, 0.23), (0.05, 0.004, 0.23), (0.0, 0.008, 0.234)):
        kept, flagged, step = judged(final)
        assert (kept, flagged) == ([0], False)
        (entry,) = run.merged
        assert entry["saddle_max_A"] == pytest.approx(0.3 + final[0])
        assert entry["product_max_A"] == pytest.approx(final[1])
        # It has a new barrier only where that is more than 1 meV from the listed one
        assert len(run.filters[0]["rerated"]) == (final[2] == 0.234)
        assert entry["kept_barrier_eV"] == pytest.approx(final[2], abs=0.005)
        for key, value in (("kept_barrier_eV", 0.236), ("kept_reference", 1), ("kept_rate_ps_inv", 0.1)):  # fmt: skip
            old, entry[key] = entry[key], value
            with pytest.raises(ValueError, match="same rotation|missing from the draw"):
                collector.check_filters(step, settings)
            entry[key] = old
    # Its product, its saddle, both or its barrier leave them
    for final, dropped in (
        ((0.0, 0.016, 0.23), (-0.3, 0.0, 0.23)),
        ((0.18, 0.008, 0.23), (-0.3, 0.0, 0.23)),
        ((0.18, 0.016, 0.23), (-0.3, 0.0, 0.23)),
        ((0.0, 0.008, 0.234), (-0.3, 0.0, 0.226)),
    ):
        for lost in (False, True):
            kept, flagged, step = judged(final, dropped, lost=lost)
            assert (kept, flagged, run.merged) == ([0, 2], False, [])
            assert [r["reference"] for r in run.restored] == [2]
            assert len(step["candidates"]) == 2
        # Another row that stays supports it
        kept, flagged, step = judged(final, dropped, (-0.55, 0.0, dropped[2]))
        assert (kept, flagged) == ([0, 3], False)
        assert run.merged[0]["kept_reference"] == 3
    # The new path reaches the saddle of the row that returned, 8 meV higher
    kept, flagged, step = judged((-0.3, 0.008, 0.234), (-0.3, 0.0, 0.226))
    assert (kept, flagged) == ([0, 2], True)
    (doubt,) = run.filters[0]["doubts"]
    assert [r["reference"] for r in doubt["rows"]] == [0, 2]


def test_the_order_of_dropped_rows_does_not_decide_which_of_them_return(monkeypatch):
    """Two copies of which only one supports a third row, and a chain of three rotations, give one list in every order. It is held if a choice of the rows that return is itself in doubt or gives another number of rates, and if there are more distinct choices than the limit. A choice in doubt ends the search and is the one that is left. The record tells rows with one name apart.

    Gap: the first row taken from the table stood for the others, so the number of rates and the hold followed the table. A choice that was found twice counted twice.
    """
    cell, _, rotations = far_pair()
    x, turn, cfg = cell.positions, rotations[0], config()
    near = NeighborsList(cell, 3.1, 6.5)
    around = [np.asarray(near.get_neighbors("rcut", i), dtype=int) for i in (0, 1)]
    settings = dict(unique_fast=True, unique_all=True)
    run = CuPairRun(cfg, cell)

    def path(saddle, end):
        frames = [turn.saddle_positions.copy(), turn.min2_positions.copy()]
        for frame, shift in zip(frames, (saddle, end), strict=True):
            frame[1, 0] += shift
        return ReconstructionOutput(x, *frames, 0.0)

    def judged(ends, order, final=None, tied=()):
        """Reference 1, at another atom, misses its product and makes 0 take ``final``. The ``tied`` rows share reference 7."""
        rows = [i for i in (0, 1) if i in ends] + list(order)
        paths = {i: path(*ends[i][:2]) for i in rows}
        products = {i: p.min2_positions for i, p in paths.items()}
        products[1] = rotations[1].min2_positions
        atoms = [int(i == 1) for i in rows]
        barriers = np.array([ends[i][2] for i in rows])
        active = ActiveEventTable(cfg, None)
        active.table = table(energy_barrier=barriers, num_reference_event=[7 if i in tied else i for i in rows], atom_index=atoms, k=1.25 * np.exp(-barriers / (KB * 500))).assign(neighbors=[around[a] for a in atoms], saddle_positions=[paths[i].saddle_positions[around[a]] for i, a in zip(rows, atoms, strict=True)], final_positions=[products[i][around[a]] for i, a in zip(rows, atoms, strict=True)], outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip
        active.remove_duplicates(cell.cell, near)
        assert len(active.dropped) == len(order)

        def reconstruct(i, t):
            if t is not active:
                return Ok(path(*final[:2]))
            row = t.table.loc[i]
            if row["num_reference_event"] == 1:
                return Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed", variables=dict(landing=paths[1])))  # fmt: skip
            saddles = (np.abs(p.saddle_positions[row["neighbors"]] - row["saddle_positions"]).max() for p in paths.values())  # fmt: skip
            return Ok(list(paths.values())[int(np.argmin(list(saddles)))])

        def refine(t, labels):  # only the first two find a saddle again
            return [(path(*final[:2]).saddle_positions, final[2]) if t.table.at[i, "num_reference_event"] < 2 else None for i in labels]  # fmt: skip

        run.remove_repeats(active, x, 12, reconstruct, refine)
        run.inspect(active, x, 12, reconstruct)
        rate = float(active.table.k.sum())
        step = dict(audit=run.review, candidates=run._candidates(active.table), rejected=[], total_rate_ps_inv=rate)  # fmt: skip
        collector.check_filters(step, settings)
        if any(c["flagged"] for c in run.choices):  # a rejection does not hide it
            hidden = step | dict(audit=run.review | dict(flagged=False, filters=[]))
            for record in (hidden, hidden | dict(rejected=step["candidates"][:1])):
                with pytest.raises(ValueError, match="another choice"):
                    collector.check_filters(record, settings)
        return list(active.table.num_reference_event), rate, run.review["flagged"]

    rate = 1.25 * np.exp(-0.23 / (KB * 500))
    pair = {0: (0.0, 0.008, 0.23), 1: (0.02, 0.008, 0.23), 2: (-0.3, 0.0, 0.23)}
    copies = pair | {4: (-0.24, -0.006, 0.23), 5: (-0.235, -0.014, 0.23)}
    wide = copies | {5: (-0.18, -0.014, 0.23)}  # 4 and 5 are close rotations
    chain = {0: (0, 0, 0.23), 2: (0.06, 0.014, 0.23), 3: (0.12, 0.022, 0.23), 4: (0.18, 0.03, 0.23)}  # fmt: skip
    moved = (0.18, 0.008, 0.23)
    swapped = ((2, 4, 5), (2, 5, 4))
    for ends, final, kept, flags in (
        (copies, moved, [0, 4], [False, False]),
        # 4 stands for 2 and 5, whose products are 0.014 A apart: in doubt at once
        (wide, moved, [0, 4], []),
        (copies, (-0.3, 0.016, 0.23), [0, 2, 5], [False, True]),
        # 3 stands for 2 and 4, whose products are 0.016 A apart
        (chain, None, [0, 3], [False, True]),
    ):
        every = list(permutations([i for i in ends if i > 1]))
        for order in every if ends is chain or flags == [False, False] else swapped:
            found = judged(ends, order, final)
            # The choices leave two and three rates, so none of these lists is drawn from
            assert (found[0], found[2]) == (kept, True), order
            assert found[1] == pytest.approx(len(kept) * rate, rel=0.1)
            assert [c["flagged"] for c in run.choices] == flags
            totals = sorted(c["total_rate_ps_inv"] for c in run.choices)
            assert totals == pytest.approx([2 * rate, 3 * rate] if flags else [], rel=0.1)  # fmt: skip
    # The barrier alone makes the same difference
    steps = pair | {2: (-0.3, 0.008, 0.226), 4: (-0.24, 0.008, 0.2215), 5: (-0.235, 0.008, 0.2207)}  # fmt: skip
    for saddle, kept in ((0.0, [0, 4]), (-0.3, [0, 2, 5])):
        for order in swapped:
            found = judged(steps, order, (saddle, 0.008, 0.234))
            assert (found[0], found[2]) == (kept, True), order
    # The ends of the chain or its middle return, told apart by their ranks alone
    records = []
    for order in ((2, 3, 4), (3, 4, 2)):
        judged(chain, order, tied=order)
        records.append([[r["tied_rank"] for r in c["restored"]] for c in run.choices])
    assert records[0] == records[1]
    assert sorted(sum(records[0], [])) == [0, 1, 2]
    assert sorted(map(len, records[0])) == [1, 2]
    # Four chains, each of a middle row, a copy of it and a rotation, give 16 sets
    chains = {0: (0, 0, 0.23)}
    for n in range(12):
        chains[2 + n] = (0.021 * (n + 1) - 0.013 * (n % 3 == 1), 0.025 + 0.035 * (n // 3) + (0, -0.008, 0.008)[n % 3], 0.23)  # fmt: skip
    rows = tuple(chains)[1:]
    for limit, order in ((16, rows), (15, rows[::-1])):
        monkeypatch.setattr("pykmc.cu_pair.MOST_CHOICES", limit)
        kept, _, flagged = judged(chains, order)
        assert (kept, flagged) == ([0, 2, 5, 8, 11], True)
        # The rates differ too much in both cases, and the limit is one reason more
        assert len(run.filters[-1]["refused"]) == 1 + (limit < 16)
        sets = {tuple(r["reference"] for r in c["restored"]) for c in run.choices}
        assert len(sets) == len(run.choices) == limit


OUTER, INNER = (0.060, 0.014, 0.300), (0.120, 0.022, 0.296)
LAST = (0.180, 0.030, 0.300)
COLD = "--temperature", "300", "--refine-thr", "0.9999"


def ladder(hop, slow, last):
    """Return seven rows of which 2 is a copy of 3, 3 agrees with 4, and 5 with 6."""
    ends = [(0, 0), None, (0.060, 0.014), (0.068, 0.022), (0.180, 0.030), (0.240, 0.050), (0.300, 0.056)]  # fmt: skip
    rows = {i: (*end, slow) for i, end in enumerate(ends) if end is not None}
    return rows | {1: hop, 6: (*ends[6], last)}


@pytest.mark.parametrize(
    ("options", "rows", "left", "sets", "held"),
    [
        (COLD, {0: (0, 0, 0.3), 1: 0.064, 2: OUTER, 3: INNER, 4: LAST}, [3], [(2, 4), (3,)], True),
        (COLD, {0: (0, 0, 0.3), 1: 0.064, 2: INNER, 3: OUTER, 4: LAST}, [2], [], True),
        (("--refine-thr", "0.9"), ladder(0.150, 0.230, 0.226), [2, 4, 5], [(2, 4, 5), (2, 4, 6), (3, 5), (3, 6)], True),
        (COLD, ladder(0.061, 0.300, 0.296), [2, 4, 5], [(2, 4, 5), (2, 4, 6), (3, 5), (3, 6)], True),
        (("--refine-thr", "0.9"), {i: row for i, row in ladder(0.150, 0.230, 0.226).items() if i != 6}, [2, 4, 5], [(2, 4, 5), (3, 5)], False),
        (("--refine-thr", "0.9999"), {i: row for i, row in ladder(0.150, 0.230, 0.226).items() if i in (0, 1, 5, 6)}, [5], [(5,), (6,)], False),
    ],
    ids=["the second choice in doubt", "the first choice in doubt", "later totals", "later totals at 300 K", "within the limit", "one number of rows"],
)  # fmt: skip
def test_every_choice_of_the_rows_can_hold_the_list(options, rows, left, sets, held):
    """A choice of the rows that return holds the list by its own doubt, whichever rank it has and however little the rate depends on it. So do two totals for different numbers of rows that differ by more than 1 - `refine_thr`, also if neither is the first one found for its number. Totals for one number of rows do not count.

    A row gives how far its saddle and its product are from those of a rotation, and its
    barrier. Row 1 is a hop. The engine lists 0 and 1.
    Gap: no saved step has more than one choice, and the paths here are supplied.
    """
    cell, hops, rotations = far_pair()
    x, cfg = cell.positions, config(*options)
    near = NeighborsList(cell, 3.1, 6.5)
    around = np.asarray(near.get_neighbors("rcut", 0), dtype=int)
    paths, barriers = {}, {}
    for i, row in rows.items():
        saddle, end, barriers[i] = (0, 0, row) if i == 1 else row
        path = hops[0] if i == 1 else rotations[0]
        frames = [path.saddle_positions.copy(), path.min2_positions.copy()]
        for frame, shift in zip(frames, (saddle, end), strict=True):
            frame[1, 0] += shift
        paths[i] = ReconstructionOutput(x, *frames, 0.0)
    order = sorted(rows)
    energies = np.array([barriers[i] for i in order])
    rates = 1.25 * np.exp(-energies / (KB * cfg.rateconstant.T))
    active = ActiveEventTable(cfg, None)
    active.table = table(energy_barrier=energies, num_reference_event=order, atom_index=0, k=rates).assign(neighbors=[around] * len(rows), saddle_positions=[paths[i].saddle_positions[around] for i in order], final_positions=[paths[i].min2_positions[around] for i in order], outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip
    active.remove_duplicates(cell.cell, near)
    assert list(active.table.num_reference_event) == [0, 1]
    run = CuPairRun(cfg, cell)

    def reconstruct(i, t):
        return Ok(paths[t.table.at[i, "num_reference_event"]])

    run.remove_repeats(active, x, 12, reconstruct)
    run.inspect(active, x, 12, reconstruct)
    assert list(active.table.num_reference_event) == [0, 1, *left]
    assert run.review["flagged"] == held
    assert [bool(report["refused"]) for report in run.filters] == [True] * held
    if held and len(sets) == 4:  # the refusal tells the two totals apart
        (why,) = run.filters[0]["refused"]
        low, high = sorted(float(k) for k in re.findall(r"([\d.e-]+) ps\^-1", why))
        assert 1 - low / high > 1 - cfg.control.refine_thr
    # Each choice is recorded with its own total
    known = dict(zip(order, rates, strict=True))
    found = {tuple(r["reference"] for r in c["restored"]): c for c in run.choices}
    assert sorted(found) == sorted(sets)
    for returned, choice in found.items():
        total = sum(known[i] for i in (0, 1, *returned))
        assert choice["total_rate_ps_inv"] == pytest.approx(total, rel=1e-6)
    # The choice in doubt is the one that is left. Elsewhere each is clean by itself
    doubtful = options == COLD and len(rows) == 5
    assert [s for s, c in found.items() if c["flagged"]] == [tuple(left)] * (doubtful and bool(sets))  # fmt: skip
    step = dict(audit=run.review, candidates=run._candidates(active.table), rejected=[], total_rate_ps_inv=float(active.table.k.sum()))  # fmt: skip
    collector.check_filters(step, dict(unique_fast=True, unique_all=True))


def test_a_failed_rotation_may_step_back_along_its_ridge_by_the_width_of_one_saddle():
    """A turn that is lost because its refinement slid too far by less than 0.01 A stays in the list with the path that was measured.

    Gap: the neighbouring site's saddle is found again by every further refinement.
    """
    cell, _, rotations = far_pair()
    x, turn = cell.positions, rotations[0]
    run = CuPairRun(config(), cell)

    def judged(edge, product=turn.min2_positions):
        """Judge a row that leads to the start only up to ``edge``."""
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table = table(energy_barrier=[0.23]).assign(neighbors=[np.arange(len(x))], saddle_positions=[turn.saddle_positions], final_positions=[turn.min2_positions], outer_atoms=None, outer_saddle_displacements=None)  # fmt: skip

        def reconstruct(i, t):
            saddle = x + run.fcc.wrap(t.table.at[i, "saddle_positions"] - x)
            if run.fcc.wrap(saddle - turn.saddle_positions)[0, 0] > edge:
                lost = dict(start=product, saddle=saddle)
                return Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN1, "missed", variables=lost))  # fmt: skip
            return Ok(ReconstructionOutput(x, saddle, product, 0.0))

        run.remove_repeats(active, x, 12, reconstruct, lambda *_: [(turn.saddle_positions + [0.17, 0, 0], 0.2292)])  # fmt: skip
        run.inspect(active, x, 12, reconstruct)
        collector.check_settled(run.settled[0])
        return run.settled[0], run.review["flagged"], active.table

    entry, flagged, rows = judged(-0.005)
    assert entry["outcome"] == "own_exit" and not flagged
    assert entry["moved_A"] == 0.01 and entry["further_moved_A"] == pytest.approx(0.17)
    assert rows.energy_barrier[0] == 0.23
    drawn = rows.checked[0].saddle_positions - turn.saddle_positions
    np.testing.assert_allclose(run.fcc.wrap(drawn)[:, 0], -0.01, atol=1e-9)
    with pytest.raises(ValueError, match="moved to another saddle"):
        collector.check_settled(entry | dict(moved_A=0.02))
    for edge, product in ((-0.02, turn.min2_positions), (-0.005, rotations[1].min2_positions)):  # fmt: skip
        entry, flagged, _ = judged(edge, product)
        assert entry["outcome"] == "unresolved" and flagged


def test_a_list_in_doubt_is_held_before_time_passes(monkeypatch):
    """No draw is made from a flagged list. The step, its list and its frames are saved, and no event is purged.

    Gap: every example draws from any list.
    """
    cell, _ = pair()
    run = CuPairRun(config(), cell)
    kmc = KMC.__new__(KMC)
    kmc.cu_pair, kmc.system, kmc.total_energy = run, cell, 0.0
    said = []
    kmc.loggers = SimpleNamespace(warning=lambda *_: None, error=lambda *a: said.append(a[1]), info=lambda *_: None)  # fmt: skip
    kmc.atomic_environment = SimpleNamespace(atomic_environment_list=[1])
    kmc.manager = SimpleNamespace(shutdown=lambda: None)
    kmc._save = lambda: None
    kmc.active_table = ActiveEventTable(SimpleNamespace(), None)
    kmc.active_table.table = table(energy_barrier=[0.1, 0.23])
    x = cell.positions
    good = ReconstructionOutput(x, x + 0.1, x + 0.2, 0.0)
    lost = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed"))
    kmc._reconstruction_active_event = lambda i, *_, **__: lost if i else Ok(good)
    monkeypatch.setattr(KMC, "_refine_further", lambda *_: [None])
    monkeypatch.setattr(run, "note_placements", lambda *_: None)
    monkeypatch.setattr(run, "further_cut", lambda *_: None)
    with pytest.raises(SystemExit):
        kmc._settle_cu_pair(None, None)
    row = json.loads(run.summary.read_text())
    assert "No draw was made" in said[-1]
    assert row["status"] == "unresolved" and row["steps"] == 0 and row["T_last_ps"] == 0
    assert len(row["held_step"]["candidates"]) == 2 and run.held.is_file()
    assert run.steps.read_text() == ""
    run.hold = False
    kmc._settle_cu_pair(None, None)
    assert run.review["flagged"]

    # The tail that was not verified can still be drawn: its start is checked too
    moved = ReconstructionOutput(x + 0.02, x + 0.1, x + 0.2, 0.0)
    assert run.confirm(Ok(good), x).is_ok() and not run.confirm(Ok(moved), x).is_ok()
    purge = ([], [])
    kmc.event_cache = None
    run.uniforms = [0.9, 0.5]
    refused = run.confirm(Ok(moved), x)
    kmc._discard_failed_active(kmc.active_table, (1, refused, *purge))
    assert purge == ([], []) and len(kmc.active_table.table) == 1
    # The row that was drawn, its draw and its path outlive it
    (drawn,) = run.rejected
    assert (drawn["reference"], drawn["index"], drawn["barrier_eV"]) == (1, 1, 0.23)
    assert drawn["uniforms"] == [0.9, 0.5]
    assert drawn["total_rate_ps_inv"] == pytest.approx(0.1)
    run.held.unlink()
    with pytest.raises(SystemExit):
        kmc._hold_cu_pair()
    assert "drawn exit failed" in said[-1] and "No draw was made" not in said[-1]
    assert run.data["held_step"]["rejected"] == [drawn]
    with np.load(run.held) as frames:
        np.testing.assert_allclose(frames["rejected0_start_A"], x + 0.02)
    assert json.loads(run.failures.read_text().splitlines()[-1])["outcome"] == "drawn"


@pytest.mark.parametrize("environments", [6, 12])
def test_every_separation_keeps_one_row_per_path_only_on_request(environments):
    """`cu_unique_all` drops valid copies across atoms. Different products or saddles survive, and a partial set is flagged.

    Gap: two valid copies near the vacancy both count without it.
    """
    cell, hops, rotations = far_pair()
    x = cell.positions
    run = CuPairRun(config(), cell)
    p, q = hops[:2]
    shifted = [
        ReconstructionOutput(x, p.saddle_positions + [dx, 0, 0], p.min2_positions, 0.0)
        for dx in (0.007, 0.014, 0.04)
    ]
    slow = dict(energy_barrier=[0.1, 0.1, 0.1, 0.23, 0.23])
    paths = [Ok(path) for path in (p, q, p, rotations[0], rotations[0])]
    assert _filtered(run, x, paths, environments, **slow) == [0, 1, 3]
    (report,) = run.filters
    assert report["kind"] == "all" and report["refused"] == []
    assert [r["kept_reference"] for r in report["removed"]] == [0, 3]
    # Two saddles to one product
    assert _filtered(run, x, [Ok(p), Ok(shifted[2])], environments) == [0, 1]
    assert run.filters == []
    # A set linked only by a chain, or with unequal barriers, is left whole
    chain = [Ok(p), Ok(shifted[0]), Ok(shifted[1]), Ok(q), Ok(q)]
    assert _filtered(run, x, chain, environments) == [0, 1, 2, 3]
    assert len(run.filters[0]["refused"]) == 1
    assert _filtered(run, x, [Ok(p), Ok(p)], environments, energy_barrier=[0.1, 0.105]) == [0, 1]  # fmt: skip
    assert run.filters[0]["refused"]
    run.unique_all = False
    assert _filtered(run, x, paths, environments, **slow) == [0, 1, 2, 3, 4]


def test_a_hop_that_cannot_be_undone_is_reported():
    """The list after a hop needs an exit through the same saddle to the previous minimum.

    A lost way back is flagged if its share is above what `refine_thr` leaves out.
    Gap: the audit of near states expects no fixed set of exits, so nothing shows a lost one.
    """
    cell, hops, rotations = far_pair()
    run = CuPairRun(config("--no-check-rotations"), cell)
    x, hop, other = cell.positions, hops[0], hops[1]
    y = hop.min2_positions
    # The product lies 0.02 eV lower: 0.12 eV back
    path = ReconstructionOutput(x, hop.saddle_positions, y, -1.02, min1_etot=-1.0)
    draw = Draw(1, 0, 1.0, 0.05, 1e-12)
    back = ReconstructionOutput(y, hop.saddle_positions + 0.01, x, 0.0)
    elsewhere = ReconstructionOutput(y, hop.saddle_positions, other.min2_positions, 0.0)

    def reviewed(paths, barriers, k, hopped=0.1):
        run.accept(draw, table(energy_barrier=[hopped]), x, path, y)
        rows = SimpleNamespace(table=table(energy_barrier=barriers, k=[k] * len(paths)))
        run.inspect(rows, y, 12, lambda i, _: Ok(paths[i]))
        return run.review

    assert reviewed([elsewhere, back], [0.12, 0.13], 0.05)["warnings"] == []
    assert run.review["way_back"]["reference"] == 1
    # A hop may not come back over another saddle, however slow it is
    flat = ReconstructionOutput(y, hop.saddle_positions + [0.2, 0, 0], x, 0.0)
    assert reviewed([flat], [0.25], 0.05, hopped=0.23)["flagged"]
    assert reviewed([flat], [0.12], 0.05)["flagged"]
    lost = reviewed([elsewhere], [0.12], 0.05)
    (warning,) = lost["warnings"]
    assert warning["kind"] == "lost_return" and lost["flagged"]
    assert warning["barrier_eV"] == pytest.approx(0.12)
    rate = 1.25 * np.exp(-0.12 / (8.6173303e-5 * 500))
    assert warning["rate_ps_inv"] == pytest.approx(rate)
    assert run.warned_rates() == {"lost_return": pytest.approx(rate)}
    slight = reviewed([elsewhere], [0.12], 1e4)
    assert slight["warnings"] and not slight["flagged"]
    # A rotation may come back over another point of its flat saddle
    run.geometry = FCC(cell).assign(x)[2]
    turn = rotations[0]
    y = turn.min2_positions
    path = ReconstructionOutput(x, turn.saddle_positions, y, -1.0, min1_etot=-1.0)
    flat = ReconstructionOutput(y, turn.saddle_positions + [0.2, 0, 0], x, 0.0)
    assert reviewed([flat], [0.23], 0.05, hopped=0.23)["warnings"] == []
    assert run.review["way_back"]["rotation"] in ("+x", "-x")


def test_failing_slow_exits_near_the_vacancy_are_reported():
    """A slow row that fails still counts in the wait, so it is flagged. A slow event that could not be placed is only listed.

    Gap: the rotation audit covers distant pairs only.
    """
    cell, _ = pair()
    x = cell.positions
    run = CuPairRun(config(), cell)
    held = ReconstructionOutput(x, x + 0.1, x + 0.2, 0.0)
    lost = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed"))

    def reviewed(outcome, barrier):
        failure = dict(reference=9, atom=3, copies=2, barrier_eV=barrier, rate_ps_inv=0.01, reason="NO_MATCH")  # fmt: skip
        run.placements = dict(failed=[failure])
        rows = SimpleNamespace(table=table(energy_barrier=[0.25]))
        run.inspect(rows, x, 12, lambda *_: outcome)
        kinds = [w["kind"] for w in run.review["warnings"]]
        return kinds, run.review["flagged"]

    assert reviewed(Ok(held), 0.07) == ([], False)
    assert reviewed(Ok(held), 0.23) == (["slow_exit_not_placed"], False)
    assert run.warned_rates()["slow_exit_not_placed"] == pytest.approx(0.02)
    assert reviewed(lost, 0.07) == (["unresolved_exit"], True)


def stored(ref, start, path, atom, barrier, backward=-1, label=None):
    """Return the catalogue row of a path from ``start``, centred on ``atom``, with no symmetry."""
    fcc, x = FCC(start), start.positions
    near = np.asarray(NeighborsList(start, 3.0, 9.0).get_neighbors("rcut", atom))
    initial = x[atom] + fcc.wrap(x[near] - x[atom])
    return dict(
        idx_ref=ref,
        event_id=label or f"start of {ref}",
        id_final=f"end of {ref}",
        initial_positions=initial,
        saddle_positions=initial + fcc.wrap(path.saddle_positions - x)[near],
        final_positions=initial + fcc.wrap(path.min2_positions - x)[near],
        types=["Cu"] * len(near),
        energy_barrier=barrier,
        k=1.25 * np.exp(-barrier / (KB * 500)),
        k_pref=1.25,
        move_atom_idx=int(np.flatnonzero(near == atom)[0]),
        sym_matrix=[np.eye(3)],
        sym_perm=[np.arange(len(near))],
        sym_native=1,
        idx_backward=backward,
    )


class Settling:
    """The step after a hop that lost its way back, with a scripted engine.

    The tables, the registration, the rates, the reconstruction and the settlement are
    those of a run. ``barrier`` says over what barrier the engine finds the saddle that
    a job starts from, None for no saddle, or how that follows from the limits of the
    job. ``missed`` says by how much the n-th relaxation toward the previous minimum
    misses it, and ``strayed`` the same of the present minimum, for each path. ``lift``
    says how far along z the engine moves one atom from the saddle of a path. With
    ``MIRRORED`` one event at the split pair fits both of its atoms.
    """

    BACK = 0.189596
    MIRRORED = False

    def __init__(self, monkeypatch, *options, **limits):
        monkeypatch.chdir(tempfile.mkdtemp(dir="."))
        cell, hops, _ = far_pair()
        fcc = FCC(cell)
        # Small shifts leave one way to register an event, as it is stored without copies
        shifts = np.random.default_rng(1).uniform(-0.02, 0.02, cell.positions.shape)
        if self.MIRRORED:
            q = hops[0].min2_positions % 28.0
            other = cKDTree(q, boxsize=28.0).query((2 * np.array([26.0, 26.0, 0.0]) - q) % 28.0)[1]  # fmt: skip
            shifts = (shifts - shifts[other]) / 2
        x = cell.positions = (cell.positions + shifts) % 28.0
        y = (hops[0].min2_positions + shifts) % 28.0
        # From x one atom moves most to the saddle, and from y another one
        step = fcc.wrap(y - x)
        self.hop_atom, self.atom = map(int, np.argsort(-np.linalg.norm(step, axis=1), kind="stable")[:2])  # fmt: skip
        part = np.full((len(x), 1), 0.5)
        part[self.hop_atom], part[self.atom] = 0.9, 0.35
        saddle = (x + part * step) % 28.0
        self.system = System(cell.types, y.copy(), cell.cell, cell.pbc)
        self.config = config("--no-check-rotations", "--refine-thr", "0.9", *options)  # fmt: skip
        for name, value in limits.items():
            setattr(self.config.partn, name, value)
        self.run = run = CuPairRun(self.config, cell)
        hop = ReconstructionOutput(x, saddle, y, -1.0, min1_etot=-1.0)
        drawn = table(energy_barrier=[self.BACK], num_reference_event=[4], atom_index=[self.hop_atom])  # fmt: skip
        run.accept(Draw(1, 0, 1.0, 0.05, 1e-12), drawn, x, hop, y)
        self.back = ReconstructionOutput(y, saddle, x, -1.0)
        # Two other exits of y: the split interstitial turns on its site
        i, j = run.geometry["sia_atoms"]
        half = fcc.wrap(y[i] - y[j]) / 2
        self.turns = []
        for sense in (1, -1):
            end = y.copy()
            end[[i, j]] = y[j] + half + np.outer([sense, -sense], np.roll(half, 1))
            top = y + fcc.wrap(end - y) / 2
            self.turns.append(ReconstructionOutput(y, top % 28.0, end % 28.0, -1.0))
        self.fcc, self.x, self.y, self.turning = fcc, x, y, i
        self.events = [
            stored(2, self.system, self.turns[0], i, 0.1, label="here"),
            stored(4, cell, hop, self.hop_atom, self.BACK, 9),
            stored(9, self.system, self.back, self.atom, self.BACK, 4),
        ]
        self.sites = {"here": [i]}
        self.jobs, self.said, self.relaxed, self.moved = [], [], 0, 0.0
        self.barrier = {id(self.back): self.BACK, id(self.turns[0]): 0.1}
        self.missed, self.reason = lambda n: 0.0, lambda: "STEPS"
        self.strayed, self.returned = lambda path, n: 0.0, {}
        self.lift = {}
        self.kmc = kmc = KMC.__new__(KMC)
        kmc.cu_pair, kmc.config, kmc.system = run, self.config, self.system
        kmc.total_energy, kmc.event_cache = -1.0, None
        kmc.neighbors_list = NeighborsList(self.system, 3.0, 9.0)
        kmc.atomic_environment = SimpleNamespace(atomic_environment_list=["here"], get_atoms_with_id=lambda label: self.sites.get(label, []))  # fmt: skip
        say = dict.fromkeys(("info", "warning", "error"), lambda _, line: self.said.append(line))  # fmt: skip
        kmc.loggers = SimpleNamespace(progress_bar=lambda *_: None, **say)
        kmc.manager = SimpleNamespace(partn_refine=self.refine, group_minimize_with_results=self.relax)  # fmt: skip
        rates = RateConstant(ConstantStrategy(SimpleNamespace(k0=1.25)), 500.0)
        kmc.active_table = ActiveEventTable(self.config, rates)
        kmc.rng, kmc.added_rng = np.random.default_rng(12), np.random.default_rng(13)
        monkeypatch.setattr(kmc, "_save", lambda: None, raising=False)
        monkeypatch.setattr(kmc, "_close", lambda _: None, raising=False)

    def path(self, frame):
        """Return the path whose saddle is nearest to a frame."""
        return min((self.back, *self.turns), key=lambda p: self.fcc.gap(p.saddle_positions, frame))  # fmt: skip

    def refine(self, **job):
        self.jobs.append(job)
        barrier = self.barrier[id(self.path(job["positions"]))]
        if callable(barrier):
            barrier = barrier(job["config"].partn)
        future = Future()
        if barrier is None:
            future.set_result(Err(ErrorInfo(ErrorType.EVENT_NOT_FOUND, "no event found", details=(1, self.reason()))))  # fmt: skip
        else:
            saddle = job["positions"].copy()
            path = self.path(saddle)
            if path is self.back:
                saddle[:, 0] += self.moved
            if self.fcc.gap(saddle, path.saddle_positions) < 1e-6:
                saddle[self.turning, 2] += self.lift.get(id(path), 0.0)
            future.set_result(Ok(EventRefinementOutput(job["central_atom_idx"], saddle, barrier - 1.0, refined="T")))  # fmt: skip
        return future

    def relax(self, config, positions, types):
        """Go to the side of the nearest saddle that the frame was pushed to."""
        path, wrap = self.path(positions), self.fcc.wrap
        pushed = wrap(positions - path.saddle_positions)
        ends = path.min1_positions, path.min2_positions
        end = max(ends, key=lambda m: np.vdot(pushed, wrap(m - path.saddle_positions)))
        end = end.copy()
        if path is self.back and np.allclose(end, self.x):
            self.relaxed += 1
            end[self.turning + 5, 2] += self.missed(self.relaxed)
        elif np.allclose(end, self.y):
            n = self.returned[id(path)] = self.returned.get(id(path), 0) + 1
            end[self.turning + 5, 2] += self.strayed(path, n)
        return end, -1.0

    def settle(self):
        """Place the catalogue, settle the list and return the refinement."""
        kmc = self.kmc
        rows = pd.DataFrame(self.events)
        kmc.reference_table = SimpleNamespace(table=rows)
        subset = rows[rows.event_id.isin(list(self.sites))]
        refinement = Refinement(self.config, kmc.loggers, self.system, kmc.neighbors_list, kmc.atomic_environment, kmc.manager, rng=kmc.rng, added_rng=kmc.added_rng)  # fmt: skip
        refinement.execute(subset, kmc.total_energy)
        kmc.add_active_events(refinement.get_successes_results())
        kmc._deduplicate(kmc.active_table)
        self.stream = kmc.rng.bit_generator.state
        kmc._settle_cu_pair(refinement, subset)
        return refinement

    def draw(self):
        """Draw from the settled list, and return the recorded step once the collector accepts it."""
        kmc, run = self.kmc, self.run
        kmc.hooks, kmc.bias = SimpleNamespace(select=lambda _: None), None
        done, wait, total, chosen, *_ = kmc.reconstruction(kmc.active_table)
        path = done.ok_value()
        draw = Draw(2, chosen, wait, total, (1.0 + wait) * 1e-12)
        run.accept(draw, kmc.active_table.table, self.y, path, path.min2_positions)
        step = json.loads(run.steps.read_text().splitlines()[-1])
        collector.audit_step(step, 2, 1.0, run.data)
        collector.review_step(step, run.data)
        return step, path

    @property
    def listed(self):
        """The event, the atom and the mark of each row of the settled list."""
        rows = self.kmc.active_table.table
        return sorted(zip(rows.num_reference_event, rows.atom_index, rows.refined, strict=True))  # fmt: skip


def test_a_list_in_doubt_gets_its_way_back_and_its_failed_rotations_again(monkeypatch):
    """Before a hold, the way back is refined from the saddle of the hop, and failed rotations are refined again. The audit still decides.

    The way back is centred on the atom that moves most from the present minimum, not
    on the atom of the hop. A saddle that is not the one of the hop leaves the hold, and
    a list that is not in doubt causes no refinement.
    Gap: no example loses an exit to a changed label or to the limits of a refinement.
    """
    retried = []

    def retry(self, _subset, _energy, failures, limits):
        retried.append((failures, limits))
        return 0

    monkeypatch.setattr(Refinement, "retry", retry)

    def settled(moved, failed=(), hold=True, hop=True):
        """Settle a list without the way back, whose saddle is found ``moved`` A away."""
        step = Settling(monkeypatch)
        run, step.moved = step.run, moved
        run.hold = hold
        if not hop:
            run.last_hop = None
        run.note_placements = lambda *_: setattr(run, "placements", dict(failed=list(failed)))  # fmt: skip
        retried.clear()
        step.settle()
        return step, run.review, [job["central_atom_idx"] for job in step.jobs[1:]]

    step, review, jobs = settled(0.0)
    assert not review["flagged"] and retried == []
    assert jobs == [step.atom] != [step.hop_atom]
    way_back = review["way_back"]
    assert (way_back["reference"], way_back["atom"]) == (9, step.atom)
    assert way_back["saddle_max_A"] < 1e-9 and way_back["product_max_A"] < 1e-9
    (entry,) = review["rescued"]
    assert entry == dict(kind="way_back", hop_reference=4, hop_atom=step.hop_atom, reference=9, atom=step.atom, found=True)  # fmt: skip

    # Another saddle is no way back. The rotations that found no saddle come first
    band = dict(reference=7, atom=3, copy=1, copies=1, barrier_eV=0.23, rate_ps_inv=0.01, reason="EVENT_NOT_FOUND: STEPS")  # fmt: skip
    others = [band | dict(reason="NO_MATCH"), band | dict(barrier_eV=0.5)]
    step, review, jobs = settled(0.1, [band, *others], hold=False)
    assert review["flagged"] and len(jobs) == 1
    assert retried == [([band], RETRY_LIMITS)]
    assert [(r["kind"], r["found"]) for r in review["rescued"]] == [("retry", 0), ("way_back", False)]  # fmt: skip
    assert review["rescued"][1]["reason"].startswith("another saddle")
    assert not step.run.held.is_file()
    assert settled(0.1)[0].run.held.is_file()

    _, review, jobs = settled(0.0, [band], hop=False)
    assert jobs == retried == [] == review["rescued"]
    assert not review["flagged"]


@pytest.mark.parametrize(
    ("missed", "relaxed", "reason"),
    [
        (lambda n: 0.12, 1, "it leads elsewhere"),
        (lambda n: 0.12 * (n > 1), 2, "it was no way back once the list was settled"),
    ],
    ids=["by itself", "in the settled list"],
)
def test_a_way_back_counts_only_if_its_product_is_the_minimum_before(
    monkeypatch, missed, relaxed, reason
):
    """A rescued row whose product is 0.12 A off the previous minimum adds no rate, and the hold stays.

    The saddle and the barrier pass their own limits in both cases. The faster rate of
    that row would bring the lost share under 1 - refine_thr.
    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch)
    engine, step.missed = step.BACK - 0.04, missed
    step.barrier[id(step.back)] = engine

    def rate(barrier):
        return 1.25 * np.exp(-barrier / (KB * 500))

    lost = rate(step.BACK)
    assert lost / (rate(0.1) + rate(engine) + lost) < 0.1 < lost / (rate(0.1) + lost)

    step.settle()
    review = step.run.review
    assert step.relaxed == relaxed
    assert step.listed == [(2, step.turning, "T")]
    (entry,) = review["rescued"]
    assert not entry["found"] and entry["reason"].startswith(reason)
    assert [w["kind"] for w in review["warnings"]] == ["lost_return"]
    assert review["flagged"] and step.run.held.is_file()


@pytest.mark.parametrize("replaced", [False, True], ids=["as found", "with a new path"])
@pytest.mark.parametrize("back", [True, False], ids=["rescued", "held"])
def test_a_second_try_that_returns_here_does_not_count(monkeypatch, back, replaced):
    """A native placement whose second try ends at the current minimum is no exit, also if settling gave it that path. The way back is still tried and decides.

    Its rate would bring the lost share from 0.000102 under 1 - refine_thr, and the
    random numbers would draw it.
    Gap: the engine and the relaxation are scripted.
    """
    kt = KB * 500
    monkeypatch.setattr(Settling, "BACK", 0.1 - kt * np.log(0.000102))
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    atom, y = step.turning, step.y
    top, end = y.copy(), y.copy()
    top[atom, 2] += 0.18
    end[atom, 2] += 0.31
    predicted = ReconstructionOutput(y, top, end, -1.0)
    step.turns[1] = fake = replace(predicted, min2_positions=y)
    step.events.append(stored(3, step.system, predicted, atom, 0.23, label="here"))
    step.barrier[id(fake)] = lambda limits: None if limits.r_nevalf_max < 600 else 0.23
    step.barrier[id(step.back)] = step.BACK if back else None
    if replaced:
        step.strayed = lambda path, n: 0.5 * (path is fake and n == 1)
    step.kmc.rng = step_rng(35, 2)

    step.settle()
    run, review = step.run, step.run.review
    retry, way_back = review["rescued"]
    assert (retry["kind"], retry["found"]) == ("retry", 0)
    (gone,) = retry["withdrawn"]
    assert (gone["reference"], gone["atom"], gone["copy"]) == (3, atom, 0)
    assert "returns to the current minimum" in gone["reason"]
    (failed,) = run.placements["failed"]
    assert failed["reference"] == 3 and gone["reason"] in failed["reason"]
    again = [job["config"].partn.r_nevalf_max for job in step.jobs]
    assert again.count(600) == 1 and again.count(6000) == replaced
    assert way_back["kind"] == "way_back" and way_back["found"] == back
    rows = [(2, atom, "T")] + [(9, step.atom, "T")] * back
    assert step.listed == rows
    assert review["flagged"] != back and run.held.is_file() != back
    if back:
        record, path = step.draw()
        assert [c["reference"] for c in record["candidates"]] == [2, 9]
        assert run.fcc.gap(path.min2_positions, y) > 0.4


@pytest.mark.parametrize(
    ("missed", "tried", "found"),
    [
        (lambda n: 0.12, [("retry", 1), ("way_back", False)], False),
        (lambda n: 0.12 * (n == 1), [("retry", 1), ("way_back", True)], True),
        (lambda n: 0.0, [("retry", 1)], True),
    ],
    ids=["never verified", "verified from the saddle", "verified by the second try"],
)
def test_a_lost_way_back_found_by_a_second_try_has_to_undo_the_hop(
    monkeypatch, missed, tried, found
):
    """The linked reverse can come back as a failed placement that is refined again. If it misses the previous minimum by 0.12 A it stays as another exit, but the way back is still lost and is refined from the saddle of the hop.

    That is tried although the rate of the exit brings the lost share under
    1 - refine_thr. If it fails, the list is judged as if the exit was found at first,
    so it is drawn from with a warning.
    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch)
    step.missed, step.sites["start of 9"] = missed, [step.atom]
    first = iter([None])
    step.barrier[id(step.back)] = lambda _: next(first, step.BACK - 0.04)

    refinement = step.settle()
    review = step.run.review
    assert [(r["kind"], r["found"]) for r in review["rescued"]] == tried
    assert "withdrawn" not in review["rescued"][0]
    assert [ref for ref, *_ in step.listed] == [2, 9]
    assert ("way_back" in review) == found
    assert not review["flagged"] and not step.run.held.is_file()
    assert refinement.n_run == len(step.jobs) == 2 + len(tried)
    if found:
        assert review["warnings"] == [] and review["way_back"]["product_max_A"] < 1e-9
    else:
        (warning,) = review["warnings"]
        assert warning["kind"] == "lost_return" and 0 < warning["share"] < 0.1
    step.draw()


def test_a_second_try_that_is_another_exit_counts(monkeypatch):
    """A rotation that leads to another minimum stays, also under the number of the linked reverse. It is no reason to miss the way back, so that is still tried. Its rate counts in the total that decides on the hold, as in the one of the draw.

    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch)
    turn = step.turns[1]
    step.events[2] = stored(9, step.system, turn, step.turning, step.BACK, 4, "here")
    step.barrier[id(turn)] = lambda limits: None if limits.r_nevalf_max < 600 else step.BACK - 0.04  # fmt: skip
    step.settle()
    review = step.run.review
    entry, way_back = review["rescued"]
    assert (entry["kind"], entry["found"]) == ("retry", 1) and "withdrawn" not in entry
    assert (way_back["kind"], way_back["found"]) == ("way_back", False)
    assert step.listed == [(2, step.turning, "T"), (9, step.turning, "T")]
    (warning,) = review["warnings"]
    lost, total = warning["rate_ps_inv"], step.kmc.active_table.table.k.sum()
    assert warning["kind"] == "lost_return"
    assert warning["share"] == pytest.approx(lost / (total + lost))
    assert warning["share"] < 0.1
    assert not review["flagged"] and not step.run.held.is_file()
    assert step.run.placements["failed"] == []
    step.draw()


def test_one_list_gets_one_verdict_however_an_exit_was_found(monkeypatch):
    """The share of a lost way back is the same if another exit was found at first or by a second try, and the collector computes it again from the step.

    Without that exit the share is 0.111, over the limit of 0.1, and with it 0.095. Only
    the first list of the second case is in doubt, and the way back is then tried even
    though the exit cleared the list.
    Gap: the engine and the relaxation are scripted.
    """
    lists = []
    for again in (False, True):
        step = Settling(monkeypatch, "--check-rotations")
        turn = step.turns[1]
        step.events.append(stored(3, step.system, turn, step.turning, 0.19, label="here"))  # fmt: skip
        first = iter([None] * again)
        step.barrier[id(turn)] = lambda _, first=first: next(first, 0.17)
        step.barrier[id(step.back)] = None
        step.settle()
        review = step.run.review
        assert [(r["kind"], r["found"]) for r in review["rescued"]] == [("retry", 1), ("way_back", False)] * again  # fmt: skip
        assert not review["flagged"] and not step.run.held.is_file()
        (warning,) = review["warnings"]
        record, _ = step.draw()
        lists.append((step.listed, warning["share"], record["total_rate_ps_inv"]))
        record["audit"]["warnings"][0]["share"] = 0.111
        with pytest.raises(ValueError, match="share of a lost way back"):
            collector.review_step(record, step.run.data)
    (listed, share, total), (_, *second) = lists
    assert listed == lists[1][0] == [(2, step.turning, "T"), (3, step.turning, "T")]
    assert second == pytest.approx([share, total])
    lost, own = (1.25 * np.exp(-e / (KB * 500)) for e in (step.BACK, 0.1))
    assert share == pytest.approx(lost / (total + lost)) and share < 0.1 < lost / (own + lost)  # fmt: skip


def lifted(step, end, height=0.18):
    """Return the path from the present minimum that lifts one atom by ``end`` A, over ``height`` A."""
    top, last = step.y.copy(), step.y.copy()
    top[step.turning, 2] += height
    last[step.turning, 2] += end
    return ReconstructionOutput(step.y, top, last, -1.0)


@pytest.mark.parametrize("linked", [False, True], ids=["changing", "the same again"])
def test_a_second_try_whose_reconstruction_fails_does_not_count(monkeypatch, linked):
    """A slow row of a second try that misses the end of its event is taken out, although it landed at another minimum. The hold stays.

    No check of the slowest rows would tell, and a draw would reconstruct the row again.
    In the first case that ends at the present minimum, so time would pass without a
    move. In the second one the linked reverse misses the previous minimum by 0.55 A.
    Gap: the engine and the relaxation are scripted.
    """
    monkeypatch.setattr(Settling, "BACK", 0.189596 if linked else 0.192)
    step = Settling(monkeypatch, "--check-rotations")
    if linked:
        step.sites["start of 9"] = [step.atom]
        path, predicted = step.back, step.x
        later = step.x.copy()
        later[step.atom, 2] += 0.55
        first = iter([later])
    else:
        step.turns[1] = path = lifted(step, 0.31)
        step.events.append(stored(3, step.system, path, step.turning, 0.19, label="here"))  # fmt: skip
        predicted = path.min2_positions
        first, later = iter([lifted(step, 0.85).min2_positions]), step.y

    def relax(**job):
        end, energy = step.relax(**job)
        return (next(first, later) if np.array_equal(end, predicted) else end), energy

    step.kmc.manager.group_minimize_with_results = relax
    # The way back itself has no saddle in either case
    outcomes = {600: 0.21}
    step.barrier[id(path)] = lambda limits: outcomes.get(limits.r_nevalf_max)
    if not linked:
        step.barrier[id(step.back)] = None
    step.settle()
    run, review = step.run, step.run.review
    retry, way_back = review["rescued"]
    assert (retry["found"], way_back["found"]) == (0, False)
    (gone,) = retry["withdrawn"]
    assert gone["reference"] == (9 if linked else 3)
    assert "did not retreive expected final minimum" in gone["reason"]
    assert step.listed == [(2, step.turning, "T")]
    assert review["flagged"] and run.held.is_file()


@pytest.mark.parametrize(
    ("refine_thr", "barrier", "case"),
    [
        ("0.9", 0.19, "the same again"),
        ("0.9", 0.19, "returns here"),
        ("0.9999", 0.493, "the same again"),
        ("0.9", 0.19, "seen late"),
    ],
)
def test_a_row_that_failed_is_not_skipped_as_slow(
    monkeypatch, refine_thr, barrier, case
):
    """An ordinary row that failed keeps the hold when a rescued way back raises the total, so that the row is among the slowest that nobody verifies. If it then has a path, that has to leave the minimum.

    In the last case the way back is in the first list, and the row is first seen to
    fail when it is tried as the way back.
    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch, "--check-rotations", "--refine-thr", refine_thr)
    run, late = step.run, case == "seen late"
    slow = lifted(step, 0.31)
    if case == "returns here":
        slow = replace(slow, min2_positions=step.y)
    step.events.append(stored(3, step.system, lifted(step, 0.31), step.turning, barrier, label="here"))  # fmt: skip
    step.turns[1], step.barrier[id(slow)] = slow, barrier
    step.barrier[id(step.back)] = 0.18 if refine_thr == "0.9" else step.BACK
    if late:
        step.sites["start of 9"] = [step.atom]
    step.strayed = lambda path, n: 0.55 * (path is slow and (case != "returns here" or not run.rescued))  # fmt: skip
    step.settle()
    review, rows = run.review, step.kmc.active_table.table
    assert [(r["kind"], r["found"]) for r in review["rescued"]] == [("way_back", True)] * (not late)  # fmt: skip
    assert [ref for ref, *_ in step.listed] == [2, 3, 9]
    assert review["way_back"]["reference"] == 9
    share = rows.k[rows.num_reference_event == 3].sum() / rows.k.sum()
    assert share < 1 - float(refine_thr)
    (warning,) = review["warnings"]
    assert (warning["kind"], warning["reference"]) == ("unresolved_exit", 3)
    assert ("returns to the current minimum" in warning["reason"]) == (case == "returns here")  # fmt: skip
    assert review["flagged"] and run.held.is_file()


def test_an_exit_measured_in_one_list_keeps_its_end_in_the_next(monkeypatch):
    """A row that misses the end of its event keeps the end that was measured, also when a rescued way back raises the total, so that the row is among the slowest that nobody verifies.

    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch, "--check-rotations", "--refine-thr", "0.9999")
    step.turns[1] = found = lifted(step, 0.85)
    step.events.append(stored(3, step.system, lifted(step, 0.31), step.turning, 0.493, label="here"))  # fmt: skip
    step.barrier[id(found)] = 0.493
    step.settle()
    rows, (settled,) = step.kmc.active_table.table, step.run.review["settled"]
    assert [ref for ref, *_ in step.listed] == [2, 3, 9]
    assert (settled["reference"], settled["outcome"]) == (3, "own_exit")
    (path,) = rows.checked[rows.num_reference_event == 3]
    assert step.fcc.gap(path.min2_positions, found.min2_positions) < 1e-9
    assert rows.k[rows.num_reference_event == 3].sum() / rows.k.sum() < 0.0001
    assert not step.run.review["flagged"]


def test_a_failed_rotation_that_held_the_list_is_not_cleared_by_a_larger_total():
    """A slow rotation that failed can hold a distant pair together with the missing ones. If the next list of the step has a larger total, the row has to be settled by itself.

    Gap: no example has a rotation that fails.
    """
    cell, hops, rotations = far_pair()
    run, x = CuPairRun(config(), cell), cell.positions
    lost = Err(ErrorInfo(ErrorType.RECONSTRUCTION_INVALID_MIN2, "missed"))
    outcomes = [Ok(p) for p in hops + rotations[:3]] + [lost]

    def audit(total):
        active = ActiveEventTable(SimpleNamespace(), None)
        active.table = table(energy_barrier=[0.1] * 8 + [0.23] * 4, k=[total / 8] * 8 + [0.006] * 3 + [5e-5])  # fmt: skip
        run.remove_repeats(active, x, 6, lambda i, _: outcomes[i])
        run.inspect(active, x, 6, lambda i, _: outcomes[i])
        return [w["kind"] for w in run.review["warnings"]], run.review["flagged"]

    assert audit(1000.0) == ([], False)
    run.carry_failures()  # a list that it did not hold leaves nothing behind
    assert audit(1000.0) == ([], False)
    assert audit(1.0) == ([], True)
    run.carry_failures()
    assert audit(1000.0) == (["unresolved_exit"], True)
    run.carry_failures(first=True)
    assert audit(1000.0) == ([], False)


@pytest.mark.parametrize("again", [True, False], ids=["second try", "found at first"])
def test_an_exit_is_no_way_back_of_a_step_that_went_nowhere(monkeypatch, again):
    """If the last hop ended 0.04 A from its start, no path is its way back, although one that ends 0.08 A from here ends 0.04 A from that start. It stays as another exit, and the hold stays.

    Gap: no example has two minima this close.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    run, path = step.run, lifted(step, 0.08, 0.02)
    run.last_hop = lifted(step, 0.04).min2_positions, path.saddle_positions, 0.23
    step.turns[1] = path
    step.events.append(stored(5, step.system, path, step.turning, 0.23, label="here"))
    first = iter([None] * again)
    step.barrier[id(path)] = lambda _: next(first, 0.23)
    refinement = step.settle()
    review = run.review
    *retry, way_back = review["rescued"]
    assert [r["found"] for r in retry] == [1] * again and not way_back["found"]
    assert "minimum it started from" in way_back["reason"]
    assert refinement.n_run == len(step.jobs) == 2 + again
    assert step.listed == [(2, step.turning, "T"), (5, step.turning, "T")]
    assert "way_back" not in review
    assert [w["kind"] for w in review["warnings"]] == ["lost_return"]
    assert review["flagged"] and run.held.is_file()


@pytest.mark.parametrize("case", ["rotation", "rotation again", "copy", "both listed"])
def test_the_way_back_stands_for_the_rows_merged_with_it(monkeypatch, case):
    """Of two rows that count as one path or one rotation, the one that undoes the last hop stays, although the other one came first. The path has one rate, and the list is not held.

    The saddle of the other row is outside the limit of a way back, which is 0.4 A for a
    rotation and else 0.05 A.
    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    run, turning = step.run, step.turning
    turn, far, near, atom = case.startswith("rotation"), 0.054, 0.046, step.atom
    way = step.back
    if turn:
        far, near, atom, way = 0.46, 0.16, turning, step.turns[1]
        sign = np.sign(step.fcc.wrap(way.saddle_positions - step.y)[turning, 2])
        top = way.saddle_positions.copy()
        top[turning, 2] += 0.02 * sign  # one atom moves most
        way = replace(way, saddle_positions=top)
        run.last_hop = way.min2_positions, top, step.BACK
    top = way.saddle_positions.copy()
    top[turning, 2] += far
    other = replace(way, saddle_positions=top)
    if turn:
        step.turns[1] = way
    step.turns.append(other)
    step.lift[id(way)] = near
    first = iter([None] * case.endswith("again"))
    step.barrier |= {id(way): step.BACK, id(other): lambda _: next(first, step.BACK)}
    step.events[2] = stored(9, step.system, way, atom, step.BACK, 4)
    step.events.append(stored(3, step.system, other, atom, step.BACK))
    step.sites["start of 3"] = [atom]
    kept, centre = 9, atom
    if case == "both listed":
        kept, centre = 5, step.hop_atom
        step.events.append(stored(5, step.system, way, centre, step.BACK))
        step.sites["start of 5"] = [centre]
    step.settle()
    review = run.review
    assert step.listed == [(2, turning, "T"), (kept, centre, "T")]
    assert not review["flagged"] and not run.held.is_file()
    assert (review["way_back"]["reference"], review["way_back"]["atom"]) == (kept, centre)  # fmt: skip
    assert review["way_back"]["saddle_max_A"] == pytest.approx(near)
    removed = [path for report in review["filters"] for path in report["removed"]]
    (gone,) = review["merged"] + removed
    assert (gone["reference"], gone["kept_reference"]) == (3, kept)
    record, _ = step.draw()
    rates = [1.25 * np.exp(-e / (KB * 500)) for e in (0.1, step.BACK)]
    assert record["total_rate_ps_inv"] == pytest.approx(sum(rates))


@pytest.mark.parametrize("when", ["at first", "in the rebuilt list", "drawn"])
def test_a_row_that_goes_nowhere_is_never_drawn(monkeypatch, when):
    """An ordinary row whose path ends at the current minimum, 0.31 A from the end that its event predicts, is no exit. It holds the list although the way back was found, also if its path fails for the first time once that is in the list and its further refinement then returns. One among the slowest, which nobody verifies, is refused once it is drawn, before time passes.

    Gap: the engine's own check allows 0.4 A to the predicted end, and no example has such an event.
    """
    drawn = when == "drawn"
    step = Settling(monkeypatch, "--check-rotations", "--refine-thr", "0.9" if drawn else "0.9999")  # fmt: skip
    run, barrier = step.run, 0.25 if drawn else 0.19
    step.turns[1] = nowhere = lifted(step, 0.0)
    step.events.append(stored(3, step.system, lifted(step, 0.31), step.turning, barrier, label="here"))  # fmt: skip
    step.barrier[id(nowhere)] = barrier
    if when == "in the rebuilt list":
        step.strayed = lambda path, n: 0.55 * (path is nowhere and n == 3)
    step.settle()
    assert [ref for ref, *_ in step.listed] == [2, 3, 9]
    assert run.review["way_back"]["reference"] == 9
    assert run.review["flagged"] == run.held.is_file() == (not drawn)
    assert "own_exit" not in [entry["outcome"] for entry in run.settled]
    if not drawn:
        (warning,) = run.review["warnings"]
        assert (warning["kind"], warning["reference"]) == ("unresolved_exit", 3)
        assert "returns to the current minimum" in warning["reason"]
        return
    rates = step.kmc.active_table.table.k.to_numpy()
    low = rates[:1].sum() / rates.sum()  # rows 2, 3 and 9
    choice = (low + rates[1] / rates.sum() / 2, 0.5)
    step.kmc.rng = SimpleNamespace(random=lambda size=None: np.array(choice) if size else choice[0])  # fmt: skip
    monkeypatch.setattr(run, "keep_held", lambda *_: (_ for _ in ()).throw(SystemExit))
    step.kmc.hooks, step.kmc.bias = SimpleNamespace(select=lambda _: None), None
    with pytest.raises(SystemExit):
        step.kmc.reconstruction(step.kmc.active_table)
    (refused,) = run.rejected
    assert refused["reference"] == 3 and run.data["steps"] == 1


@pytest.mark.parametrize("lands", ["here", "nowhere known"])
@pytest.mark.parametrize(
    ("apart", "refine_thr", "barrier"),
    [(0.08, "0.9", 0.23), (0.5, "0.9", 0.23), (0.08, "0.9999", 0.52), (0.08, "0.9999", 0.23)],
    ids=["slow", "apart", "slow at 0.9999", "not slow"],
)  # fmt: skip
def test_added_copies_that_the_engine_drops_do_not_clear_each_other(
    monkeypatch, apart, refine_thr, barrier, lands
):
    """Two added copies that both come back to the current minimum stay out with their evidence, also if their saddles are close, so that the engine could drop one for the other. The draw has the other exit alone. If their paths fail in another way they are in doubt, and hold the list however slow they are.

    Gap: the engine and the relaxation are scripted, and no example has two such copies.
    """
    # An added copy is only placed if its event is refined, however slow
    step = Settling(monkeypatch, "--check-rotations", "--refine-all", "--refine-thr", refine_thr)  # fmt: skip
    step.run.last_hop = None
    lost = []
    for ref, height in ((3, 0.18), (5, 0.18 + apart)):
        predicted = lifted(step, 0.31, height)
        fake = replace(predicted, min2_positions=step.y)
        lost.append(fake)
        step.turns.append(fake)
        step.barrier[id(fake)] = barrier
        step.events.append(stored(ref, step.system, predicted, step.turning, barrier, label="here"))  # fmt: skip
    if lands != "here":
        step.strayed = lambda path, n: 0.5 * any(path is fake for fake in lost)
    install = step.kmc.add_active_events

    def add(results):
        install(results)
        rows = step.kmc.active_table.table
        rows["added"] = [True if ref in (3, 5) else None for ref in rows.num_reference_event]  # fmt: skip

    step.kmc.add_active_events = add
    step.settle()
    run, review = step.run, step.run.review
    dropped = [row["reference"] for row in run.placements["left_out"]]
    assert dropped == [3, 5]  # by the engine
    if lands != "here":
        assert [ref for ref, *_ in step.listed] == [2, 3, 5]
        assert review["flagged"] and run.held.is_file()
        assert [w["reference"] for w in review["warnings"]] == [3, 5]
        return
    assert step.listed == [(2, step.turning, "T")]
    assert not review["flagged"] and review["warnings"] == []
    assert review["restored"] == review["settled"] == []
    assert [(m["reference"], m["kind"]) for m in review["merged"]] == [(3, "returns"), (5, "returns")]  # fmt: skip
    record, _ = step.draw()
    assert [c["reference"] for c in record["candidates"]] == [2]
    assert record["total_rate_ps_inv"] == pytest.approx(1.25 * np.exp(-0.1 / (KB * 500)))  # fmt: skip


@pytest.mark.parametrize("listed", [False, True], ids=["from the saddle", "listed"])
@pytest.mark.parametrize(
    ("refine_thr", "barriers"),
    [("0.9", (0.194, 0.198)), ("0.9999", (0.495, 0.499))],
    ids=["0.9", "0.9999"],
)
def test_a_failure_is_not_cleared_by_a_further_refinement_that_returns(
    monkeypatch, refine_thr, barriers, listed
):
    """A row that has to be verified misses the present minimum, and its further refinement goes nowhere, over a barrier that would leave it among the slowest rows. That changes neither its rate nor the need for a path, whether the way back is in the first list or raises the total in the next one. The faster exits do not clear the list.

    Gap: the engine and the relaxation are scripted.
    """
    monkeypatch.setattr(Settling, "BACK", 0.14)
    if listed:  # the way back counts at once, so the row has to be faster
        barriers = {"0.9": (0.18, 0.184), "0.9999": (0.481, 0.4845)}[refine_thr]
    step = Settling(monkeypatch, "--check-rotations", "--refine-thr", refine_thr)
    run, atom, kt = step.run, step.turning, KB * 500
    own, trial, *others = (1.25 * np.exp(-e / kt) for e in (*barriers, 0.1, step.BACK))
    first = sum(others) if listed else others[0]
    cut = 1 - float(refine_thr)
    assert own / (own + first) > cut > trial / (trial + first)
    step.turns[1] = nowhere = lifted(step, 0.0)
    step.events.append(stored(3, step.system, lifted(step, 0.31), atom, barriers[0], label="here"))  # fmt: skip
    if listed:
        step.sites["start of 9"] = [step.atom]
    step.barrier[id(nowhere)] = lambda limits: barriers[limits.r_nevalf_max >= 6000]

    def refine(**job):
        future = step.refine(**job)
        if step.path(job["positions"]) is nowhere and job["config"].partn.r_nevalf_max >= 6000:  # fmt: skip
            future.result().ok_value().saddle_positions[atom, 2] += 0.06
        return future

    def relax(config, positions, types):
        end, energy = step.relax(config, positions, types)
        if step.path(positions) is nowhere and step.fcc.wrap(positions - step.y)[atom, 2] < 0.17:  # fmt: skip
            end[atom + 5, 2] += 0.55  # only the push from the first saddle misses
        return end, energy

    step.kmc.manager = SimpleNamespace(partn_refine=refine, group_minimize_with_results=relax)  # fmt: skip
    step.settle()
    review, rows = run.review, step.kmc.active_table.table
    assert [ref for ref, *_ in step.listed] == [2, 3, 9]
    assert review["way_back"]["reference"] == 9
    assert [r["kind"] for r in review["rescued"]] == ["way_back"] * (not listed)
    row = rows[rows.num_reference_event == 3].iloc[0]
    assert row.energy_barrier == pytest.approx(barriers[0], abs=0.005)
    # It has the rate that needs a path, 9 % over the one that would not
    assert row.k / (row.k + first) > cut
    assert row.k == pytest.approx(own, rel=0.02)
    assert not any(report["rerated"] for report in run.filters)
    assert rows.k.sum() == pytest.approx(own + sum(others), rel=0.002)
    assert "own_exit" not in [entry["outcome"] for entry in run.settled]
    (warning,) = review["warnings"]
    assert (warning["kind"], warning["reference"]) == ("unresolved_exit", 3)
    assert review["flagged"] and run.held.is_file()
    assert run.data["steps"] == 1


@pytest.mark.parametrize("swapped", [False, True], ids=["3 first", "5 first"])
@pytest.mark.parametrize("other", [True, False], ids=["another reverse", "no reverse"])
def test_a_failed_landing_never_replaces_a_verified_row(monkeypatch, swapped, other):
    """Two events reach the previous minimum over one saddle. The one whose saddle is within the limits of a way back misses the end that it predicts by 0.52 A, so it is no way back. The verified row stays, whichever came first.

    A draw would reconstruct the failed row again, and the record would show the path of
    another relaxation.
    Gap: the engine and the relaxation are scripted.
    """
    monkeypatch.setattr(Settling, "BACK", 0.189596 if other else 0.192)
    step = Settling(monkeypatch, "--check-rotations", "--refine-thr", "0.9")
    events = []
    for ref, saddle, end in ((3, 0.054, 0.24), (5, 0.046, 0.52)):
        top, predicted = step.back.saddle_positions.copy(), step.x.copy()
        top[step.turning, 2] += saddle
        predicted[step.atom, 2] += end
        path = replace(step.back, saddle_positions=top)
        step.turns.append(path)
        step.barrier[id(path)] = 0.192
        events.append(stored(ref, step.system, replace(path, min2_positions=predicted), step.atom, 0.192))  # fmt: skip
        step.sites[f"start of {ref}"] = [step.atom]
    step.events += events[::-1] if swapped else events
    if other:
        step.events.append(stored(6, step.system, step.back, step.turning, step.BACK))
        step.sites["start of 6"] = [step.turning]
    else:
        step.barrier[id(step.back)] = None
    step.settle()
    review, rows = step.run.review, step.kmc.active_table.table
    assert [ref for ref, *_ in step.listed] == [2, 3] + [6] * other
    assert all(isinstance(path, ReconstructionOutput) for path in rows.checked)
    assert not review["flagged"] and not step.run.held.is_file()
    assert [w["kind"] for w in review["warnings"]] == ["lost_return"] * (not other)
    (gone,) = review["merged"]
    assert (gone["reference"], gone["kept_reference"]) == (5, 3)
    if other:
        assert review["way_back"]["reference"] == 6
    record, _ = step.draw()
    barriers = [0.1, 0.192] + [step.BACK] * other
    assert record["total_rate_ps_inv"] == pytest.approx(sum(1.25 * np.exp(-e / (KB * 500)) for e in barriers))  # fmt: skip


@pytest.mark.parametrize("when", ["way back last", "way back first", "from the saddle"])
def test_a_way_back_replaces_its_copy_that_ends_too_near(monkeypatch, when):
    """Two copies of one path end 0.048 and 0.056 A from the current minimum. The first is no exit by the limit of 0.05 A, so it cannot keep the verified one out. It leaves as its copy.

    Gap: no example has two minima this close.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    atom, near, back = step.turning, lifted(step, 0.048, 0.027), lifted(step, 0.056, 0.028)  # fmt: skip
    step.run.last_hop = back.min2_positions, back.saddle_positions, step.BACK
    step.turns += [near, back]
    step.barrier |= {id(near): step.BACK, id(back): step.BACK}
    rows = [stored(3, step.system, near, atom, step.BACK), stored(9, step.system, back, atom, step.BACK, 4)]  # fmt: skip
    step.events[2:] = rows[::-1] if when == "way back first" else rows
    step.sites["start of 3"] = [atom]
    if when != "from the saddle":
        step.sites["start of 9"] = [atom]

    def relax(config, positions, types):
        if not any(step.path(positions) is path for path in (near, back)):
            return Settling.relax(step, config, positions, types)
        height = step.fcc.wrap(positions - step.y)[atom, 2]
        ends = step.y, near.min2_positions, back.min2_positions
        return ends[int(np.searchsorted((0.0275, 0.0312), height))].copy(), -1.0

    step.kmc.manager.group_minimize_with_results = relax
    step.settle()
    review = step.run.review
    assert step.listed == [(2, atom, "T"), (9, atom, "T")]
    assert review["way_back"]["reference"] == 9 and not review["flagged"]
    (gone,) = review["merged"]
    assert (gone["reference"], gone["kept_reference"]) == (3, 9)
    record, _ = step.draw()
    assert len(record["candidates"]) == 2


def three_turns(
    monkeypatch, *options, order=(3, 5, 9), centres="two", saddles=None, ends=None
):
    """Settle rows 3, 5 and 9 of one rotation in this order of the catalogue.

    By default 3 and 5 are 0.5 A apart at the saddle and 9, the way back, 0.333 A from
    each. An event left out of ``order`` is not placed. With two centres 5 is the one that
    is stored at the other atom. ``ends`` moves the end that an event predicts.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations", *options)  # fmt: skip
    atom, way = step.turning, step.turns[1]
    top = way.saddle_positions.copy()
    top[atom, 2] += 0.02 * np.sign(step.fcc.wrap(top - step.y)[atom, 2])
    step.turns[1] = way = replace(way, saddle_positions=top)
    step.run.last_hop = way.min2_positions, top, step.BACK
    saddles = saddles or {3: (0.25, 0, 0.38), 5: (-0.25, 0, 0.38), 9: (0, 0, 0.16)}
    step.lift[id(way)] = saddles[9][2]
    step.barrier[id(way)] = step.BACK
    placed = {}
    for ref in saddles:
        path, end = way, way.min2_positions.copy()
        if ref != 9:
            top = way.saddle_positions.copy()
            top[atom] += saddles[ref]
            path = replace(way, saddle_positions=top)
            step.turns.append(path)
            step.barrier[id(path)] = step.BACK
        end[atom] += (ends or {}).get(ref, 0)
        centre = step.atom if ref == 5 and centres == "two" else atom
        placed[ref] = stored(ref, step.system, replace(path, min2_positions=end), centre, step.BACK, 4 if ref == 9 else -1)  # fmt: skip
        step.sites[f"start of {ref}"] = [centre]
    if 9 not in order:
        del step.sites["start of 9"]
    step.events[2:] = [placed[ref] for ref in dict.fromkeys((*order, 9))]
    return step


@pytest.mark.parametrize("centres", ["one", "two"])
@pytest.mark.parametrize(
    ("order", "hop"),
    [
        *((order, hop) for order in permutations((3, 5, 9)) for hop in (True, False)),
        ((3, 5), True),
        ((5, 3), True),
    ],
    ids=str,
)
def test_one_row_stands_for_one_of_two_rotations(monkeypatch, order, centres, hop):
    """A rotation between two others that are 0.5 A apart stands for one of them only, and the list is the same in every order of the catalogue, also if the way back is only found from the saddle of the hop.

    Without a last hop the rank decides alone, so the two others stay.
    Gap: the engine keeps the row that came first.
    """
    step = three_turns(monkeypatch, order=order, centres=centres)
    if not hop:
        step.run.last_hop = None
    step.settle()
    review = step.run.review
    assert [ref for ref, *_ in step.listed] == ([2, 5, 9] if hop else [2, 3, 5])
    assert not review["flagged"] and review["warnings"] == []
    (gone,) = review["merged"]
    assert gone["reference"] == (3 if hop else 9)
    record, _ = step.draw()
    rates = [1.25 * np.exp(-e / (KB * 500)) for e in (0.1, step.BACK, step.BACK)]
    assert record["total_rate_ps_inv"] == pytest.approx(sum(rates))


@pytest.mark.parametrize("order", permutations((3, 5, 7, 9)), ids=str)
def test_every_order_of_four_rotations_gives_one_total(monkeypatch, order):
    """Of four verified rotations 3 agrees with 9 and with 5, and 7 with 5 only. Two rates stay in every order of the catalogue, as 9 stands for 3 and 5 for 7. No row stands for both 3 and 7, which are 0.59 A apart, and none returns while another one can stand for it.

    Gap: the saddles of one real rotation lie closer together.
    """
    saddles = {3: (0, 0, 0.425), 5: (0.31, 0, 0.53), 7: (0.59, 0, 0.38), 9: (0, 0, 0.16)}  # fmt: skip
    step = three_turns(monkeypatch, order=order, centres="one", saddles=saddles)
    step.settle()
    review = step.run.review
    assert [ref for ref, *_ in step.listed] == [2, 5, 9]
    assert not review["flagged"] and review["warnings"] == []
    assert {m["reference"]: m["kept_reference"] for m in review["merged"]} == {3: 9, 7: 5}  # fmt: skip
    rates = [1.25 * np.exp(-e / (KB * 500)) for e in (0.1, step.BACK, step.BACK)]
    assert step.kmc.active_table.table.k.sum() == pytest.approx(sum(rates))
    record, _ = step.draw()
    assert record["total_rate_ps_inv"] == pytest.approx(sum(rates))


@pytest.mark.parametrize("unique", [True, False], ids=["unique all", "no unique all"])
@pytest.mark.parametrize("order", [(3, 9), (9, 3)], ids=str)
def test_one_event_placed_at_two_sites_needs_the_setting(monkeypatch, order, unique):
    """Event 9 is placed once at each atom of the split pair, over one path. The engine compares placements at two atoms only if the event has several at one of them, so both are listed, and without `cu_unique_all` they hold the list. A third row does not change that, also if the engine dropped one of them for it because it came first.

    Gap: the engine is scripted, and no example has a pair with this symmetry.
    """
    monkeypatch.setattr(Settling, "MIRRORED", True)
    options = [] if unique else ["--no-unique-all"]
    step = three_turns(monkeypatch, *options, order=order, centres="one", saddles={3: (0, 0, 0.28), 9: (0, 0, 0)})  # fmt: skip
    pair = sorted(map(int, step.run.geometry["sia_atoms"]))
    step.sites["start of 9"] = pair
    (other,) = set(pair) - {step.turning}
    step.barrier[id(step.turns[-1])] = 0.204  # 0.0144 eV over 9: no copy of it

    def refine(**job):
        future = step.refine(**job)
        if job["central_atom_idx"] == other:
            future.result().ok_value().saddle_positions = step.turns[1].saddle_positions.copy()  # fmt: skip
        return future

    step.kmc.manager.partn_refine = refine
    step.settle()
    review, rows = step.run.review, step.kmc.active_table.table
    assert [ref for ref, *_ in step.listed] == [2, 3, 9] + [9] * (not unique)
    assert {atom for ref, atom, _ in step.listed if ref == 9} == ({step.turning} if unique else set(pair))  # fmt: skip
    barriers = [0.1, 0.204] + [step.BACK] * (1 if unique else 2)
    assert rows.k.sum() == pytest.approx(sum(1.25 * np.exp(-e / (KB * 500)) for e in barriers))  # fmt: skip
    assert review["flagged"] == step.run.held.is_file() == (not unique)
    assert review["merged"] == [] and review["warnings"] == []


@pytest.mark.parametrize(
    ("out", "centres", "saddles", "ends"),
    [
        (9, "two", {3: (0.331, 0.108, -0.129), 5: (0.144, -0.27, 0.221), 7: (0.268, -0.284, -0.031), 9: (0, 0, 0)}, {}),
        (5, "one", {3: (0.133, -0.033, -0.076), 5: (0.138, -0.091, -0.043), 7: (-0.074, 0.105, -0.314), 9: (-0.199, 0.052, -0.147)}, {3: (0.04, -0.23, 0.29), 7: (0.22, -0.25, -0.18), 9: (-0.06, 0.13, -0.24)}),
    ],
    ids=["one row", "two rows"],
)  # fmt: skip
@pytest.mark.parametrize("order", [*permutations((3, 5, 7, 9))][::3], ids=str)
def test_a_row_that_was_only_dropped_for_a_dropped_one_returns(
    monkeypatch, order, out, centres, saddles, ends
):
    """The engine drops 7, or 7 and 9, for a row that then stays out for 3. No row that is left was compared with them, so they are listed in every order, though 7 is near 5, a row at another atom, or near 9, whose predicted end is too far away.

    Gap: all of them are within the limits of a way back, so the rank decides.
    """
    step = three_turns(monkeypatch, order=order, centres=centres, saddles=saddles, ends=ends)  # fmt: skip
    step.settle()
    review = step.run.review
    assert [ref for ref, *_ in step.listed] == sorted({2, 3, 5, 7, 9} - {out})
    assert not review["flagged"] and review["warnings"] == []
    assert [m["reference"] for m in review["merged"]] == [out]


@pytest.mark.parametrize("unique", [True, False], ids=["unique all", "no unique all"])
@pytest.mark.parametrize("order", permutations((3, 5, 9)), ids=str)
def test_the_way_back_leaves_other_listed_copies_to_the_setting(
    monkeypatch, order, unique
):
    """Of three copies, the engine compares the two at one atom, and the third, at another atom, stays listed. If the way back takes a place, that does not clear the list: the copies hold it in every order unless `cu_unique_all` may remove them.

    Gap: the engine compares ordinary rows of two events at one atom only.
    """
    high = (0, 0, 0.405)
    options = [] if unique else ["--no-unique-all"]
    step = three_turns(monkeypatch, *options, order=order, saddles={3: high, 5: high, 9: (0, 0, 0.398)})  # fmt: skip
    step.settle()
    review = step.run.review
    assert [ref for ref, *_ in step.listed] == ([2, 9] if unique else [2, 3, 5, 9])
    assert review["flagged"] == step.run.held.is_file() == (not unique)
    assert [m["reference"] for m in review["merged"]] == [3] * unique


@pytest.mark.parametrize("hop", [True, False], ids=["hop", "no hop"])
@pytest.mark.parametrize("order", permutations((3, 5, 9)), ids=str)
def test_a_third_copy_does_not_settle_two_that_hold_the_list(monkeypatch, order, hop):
    """Two copies predict ends 0.5 A apart, so the engine lists both, and without `cu_unique_all` they hold the list. A copy between them does not change that, also if the engine drops both for it because it comes first.

    Gap: no example has such predictions.
    """
    high = (0, 0, 0.405)
    step = three_turns(monkeypatch, "--no-unique-all", order=order, centres="one", saddles={3: high, 5: high, 9: (0, 0, 0.398)}, ends={3: (0.25, 0, 0), 5: (-0.25, 0, 0)})  # fmt: skip
    if not hop:
        step.run.last_hop = None
    step.settle()
    assert [ref for ref, *_ in step.listed][:3] == [2, 3, 5]
    assert step.run.review["flagged"] and step.run.held.is_file()


@pytest.mark.parametrize("order", [(3, 5), (5, 3)], ids=str)
def test_a_failed_row_that_takes_a_place_is_judged(monkeypatch, order):
    """Two copies both miss the end that they predict by 0.5 A. One stays with its measured end, the same in both orders, and is settled as an exit.

    Gap: the relaxation is scripted.
    """
    high = (0, 0, 0.405)
    step = three_turns(monkeypatch, order=order, centres="one", saddles={3: high, 5: high, 9: (0, 0, 0.398)}, ends={3: (0.5, 0, 0), 5: (0.5, 0, 0)})  # fmt: skip
    step.run.last_hop = None
    step.settle()
    assert [ref for ref, *_ in step.listed] == [2, 3]
    assert not step.run.review["flagged"]
    (entry,) = step.run.settled
    assert (entry["reference"], entry["outcome"]) == (3, "own_exit")
    record, _ = step.draw()
    assert len(record["candidates"]) == 2


@pytest.mark.parametrize("listed", [0.242, 0.238])
@pytest.mark.parametrize("swapped", [False, True], ids=["3 first", "5 first"])
def test_the_refined_barrier_decides_which_copy_is_the_way_back(
    monkeypatch, listed, swapped
):
    """Of two copies, compared on their further refinements, only one is within the limits of a way back. It stays, also if both were listed with a barrier 0.0524 eV off the expected one and the further refinement brings that to 0.0484 eV.

    Gap: the engine is scripted.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    step.barrier[id(step.back)] = None
    events, tight = [], {}
    for ref, first, last in ((3, 0.067, 0.054), (5, 0.034, 0.046)):
        top, end = (step.back.saddle_positions.copy() for _ in range(2))
        top[step.turning, 2] += first
        end[step.turning, 2] += last
        path = replace(step.back, saddle_positions=top)
        step.turns.append(path)
        step.barrier[id(path)] = lambda limits: listed if limits.r_nevalf_max < 6000 else 0.238  # fmt: skip
        tight[id(path)] = end
        events.append(stored(ref, step.system, path, step.atom, listed))
        step.sites[f"start of {ref}"] = [step.atom]
    step.events[2:] = [step.events[2], *(events[::-1] if swapped else events)]

    def refine(**job):
        path, future = step.path(job["positions"]), step.refine(**job)
        if job["config"].partn.r_nevalf_max >= 6000 and id(path) in tight:
            future.result().ok_value().saddle_positions = tight[id(path)].copy()
        return future

    step.kmc.manager.partn_refine = refine
    step.settle()
    review = step.run.review
    assert step.listed == [(2, step.turning, "T"), (5, step.atom, "T")]
    assert review["way_back"]["reference"] == 5 and not review["flagged"]
    assert review["way_back"]["saddle_max_A"] == pytest.approx(0.046)
    record, _ = step.draw()
    rates = [1.25 * np.exp(-e / (KB * 500)) for e in (0.1, 0.238)]
    assert record["total_rate_ps_inv"] == pytest.approx(sum(rates), rel=1e-6)


@pytest.mark.parametrize("again", [True, False], ids=["second try", "found at first"])
def test_a_step_that_returned_to_its_start_has_no_way_back(monkeypatch, again):
    """If the step before went nowhere, a path that returns to the present minimum is not its way back. Nothing is refined for it and the hold stays.

    The step before is written into the record, as a list with such a row is held.
    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    run, atom = step.run, step.turning
    event = stored(4, step.system, lifted(step, 0.31), atom, 0.23, 4, label="here")
    step.turns[1] = nowhere = replace(lifted(step, 0.0), min2_positions=step.y)
    step.events, step.barrier[id(nowhere)] = [step.events[0], event], 0.23
    drawn = table(energy_barrier=[0.23], num_reference_event=[4], atom_index=[atom])
    before = replace(nowhere, min1_etot=-1.0)
    run.accept(Draw(2, 0, 1.0, 0.05, 2e-12), drawn, step.y, before, step.y)
    assert run.last_hop is not None and run.hop_returned(step.y)

    if again:  # only the ordinary job fails
        first = iter([None])
        step.barrier[id(nowhere)] = lambda _: next(first, 0.23)
    refinement = step.settle()
    *retry, way_back = run.review["rescued"]
    assert not way_back["found"] and "minimum it started from" in way_back["reason"]
    assert refinement.n_run == len(step.jobs) == 2 + again
    assert [entry["found"] for entry in retry] == [0] * again
    if again:
        assert "returns to the current minimum" in retry[0]["withdrawn"][0]["reason"]
    assert [ref for ref, *_ in step.listed] == [2] + [4] * (not again)
    assert [w["kind"] for w in run.review["warnings"] if w["kind"] == "lost_return"]
    assert "way_back" not in run.review
    assert run.review["flagged"] and run.held.is_file()


@pytest.mark.parametrize(("end", "found"), [(0.07, True), (0.03, False)])
def test_the_way_back_of_a_short_hop_has_to_leave_the_minimum(monkeypatch, end, found):
    """A hop of 0.07 A is undone by a path to its start, but not by one that ends within 0.05 A of both minima.

    Gap: no example has two minima this close.
    """
    step = Settling(monkeypatch)
    run, path = step.run, lifted(step, end)
    run.last_hop = lifted(step, 0.07).min2_positions, path.saddle_positions, 0.1
    rows = SimpleNamespace(table=table(energy_barrier=[0.1]))
    run.inspect(rows, step.y, 12, lambda *_: Ok(path))
    assert ("way_back" in run.review) == found
    assert run.review["flagged"] != found


@pytest.mark.parametrize("back", [True, False], ids=["way back found", "way back lost"])
@pytest.mark.parametrize("when", ["at first", "second try", "both second try"])
def test_an_exit_near_the_lost_way_back_stays_beside_it(monkeypatch, when, back):
    """An exit 0.25 A off the saddle and 0.26 A off the product of the lost way back is another path. It stays, whenever it was found, and the way back is still refined.

    The list, its rate and the draw are then the same as if it was found at first. If the
    way back stays lost, the exit is in the list that is held.
    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    top, end = (p.copy() for p in (step.back.saddle_positions, step.x))
    top[step.atom, 2] += 0.25
    end[step.atom, 2] += 0.26
    step.turns[1] = near = ReconstructionOutput(step.y, top, end, -1.0)
    step.events.append(stored(3, step.system, near, step.atom, 0.23))
    step.sites["start of 3"] = [step.atom]

    def second(barrier):
        return lambda limits: None if limits.r_nevalf_max < 600 else barrier

    step.barrier[id(near)] = 0.23 if when == "at first" else second(0.23)
    if when == "both second try":
        step.sites["start of 9"] = [step.atom]
        step.barrier[id(step.back)] = second(step.BACK if back else None)
    elif not back:
        step.barrier[id(step.back)] = None
    step.settle()
    run, review = step.run, step.run.review
    exits = [(2, step.turning, "T"), (3, step.atom, "T"), (9, step.atom, "T")]
    assert step.listed == exits[: 2 + back]
    assert review["flagged"] == run.held.is_file() == (not back)
    lost = [w for w in review["warnings"] if w["kind"] == "lost_return"]
    assert len(lost) == (not back) and ("way_back" in review) == back
    tried = [("retry", 1 + (back and when.startswith("both")))] * (when != "at first")
    if not (back and when.startswith("both")):
        tried.append(("way_back", back))
    assert [(r["kind"], r["found"]) for r in review["rescued"]] == tried
    assert not any("withdrawn" in r for r in review["rescued"])
    if back:
        assert review["way_back"]["reference"] == 9
        record, _ = step.draw()
        rates = [1.25 * np.exp(-e / (KB * 500)) for e in (0.1, 0.23, step.BACK)]
        assert record["total_rate_ps_inv"] == pytest.approx(sum(rates))


@pytest.mark.parametrize(("end", "kept"), [(0.31, True), (0.06, True), (0.04, False)])
def test_a_second_try_ends_at_the_minimum_only_within_the_limit(monkeypatch, end, kept):
    """An exit to a minimum 0.06 A away or farther stays, as only a path that ends within 0.05 A returns.

    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch, "--refine-thr", "0.9999", "--check-rotations")
    step.turns[1] = path = lifted(step, end, end / 2)
    step.events.append(stored(3, step.system, path, step.turning, 0.23, label="here"))
    step.barrier[id(path)] = lambda limits: None if limits.r_nevalf_max < 600 else 0.23
    step.settle()
    assert [ref for ref, *_ in step.listed] == [2] + [3] * kept + [9]
    assert ("withdrawn" in step.run.review["rescued"][0]) != kept
    assert not step.run.review["flagged"]


def test_a_second_try_that_is_a_copy_still_counts_as_found(monkeypatch):
    """The number found is that of the second tries that gave a candidate and were not taken out. One that is merged into another row is counted, and named under what was merged.

    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch, "--check-rotations")
    turn, atom = step.turns[1], step.turning
    step.events += [stored(ref, step.system, turn, atom, 0.19, label="here") for ref in (3, 5)]  # fmt: skip
    outcomes = iter([0.19, None])  # of 3 and of 5
    step.barrier[id(turn)] = lambda _: next(outcomes, 0.19)
    step.settle()
    review = step.run.review
    retry = review["rescued"][0]
    assert [f["reference"] for f in retry["placements"]] == [5]
    assert retry["found"] == 1 and "withdrawn" not in retry
    (merged,) = review["merged"]
    assert (merged["reference"], merged["kept_reference"]) == (5, 3)
    assert [ref for ref, *_ in step.listed] == [2, 3, 9]
    assert step.run.placements["failed"] == []


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_further_refinement_that_is_not_finite_is_no_evidence(monkeypatch, value):
    """If the further refinement of two close saddles gives an energy that is not finite, the comparison says so. Nothing of it reaches the rows or the record, and the held run is written.

    Gap: the engine is scripted.
    """
    step = Settling(monkeypatch)
    turn, run = step.turns[1], step.run
    hop = replace(turn, min2_positions=step.x)
    close = replace(hop, saddle_positions=hop.saddle_positions + [0.05, 0, 0])
    active = ActiveEventTable(SimpleNamespace(), None)
    active.table = table(energy_barrier=[0.1, 0.1])
    paths = [hop, close]
    run.remove_repeats(active, step.y, 6, lambda i, _: Ok(paths[i]), lambda _, rows: [(paths[i].saddle_positions, value) for i in rows])  # fmt: skip
    (report,) = run.filters
    (pair,) = report["doubts"][0]["pairs"]
    assert len(pair["not_refined"]) == 2 and report["refused"]
    assert report["removed"] == report["rerated"] == []
    fault = missing_saddle((close.saddle_positions, value))
    assert fault is not None and fault != missing_saddle(None)
    assert all(fault in why for why in pair["not_refined"])
    assert active.table.energy_barrier.to_numpy() == pytest.approx([0.1, 0.1], abs=0.005)  # fmt: skip
    run.inspect(active, step.y, 6, lambda i, _: Ok(paths[i]))
    run.keep_held(active, step.y)
    run.finish("unresolved")
    assert json.loads(run.summary.read_text())["held_step"]["audit"]["flagged"]


@pytest.mark.parametrize(
    ("barrier", "strayed", "kind"),
    [
        (0.1496, 0.5, ErrorType.REFINEMENT_INVALID_MINIMA),
        (-0.01, 0.0, ErrorType.REFINEMENT_INVALID_ENERGY_BARRIER),
    ],
    ids=["from another minimum", "negative barrier"],
)
def test_a_second_try_without_a_path_from_here_is_taken_out(
    monkeypatch, barrier, strayed, kind
):
    """A rotation found again leaves the list if its path never starts at the current minimum, or if its barrier is negative. It is then a failed placement of that kind.

    Gap: the engine and the relaxation are scripted.
    """
    step = Settling(monkeypatch)
    step.config.eventsearch.refined_energy_thr = 0.3
    turn = step.turns[1]
    step.events.append(stored(3, step.system, turn, step.turning, 0.18, label="here"))
    step.barrier[id(turn)] = lambda limits: None if limits.r_nevalf_max < 600 else barrier  # fmt: skip
    step.strayed = lambda path, n: strayed * (path is turn)
    step.barrier[id(step.back)] = None
    step.settle()
    retry, way_back = step.run.review["rescued"]
    assert (retry["kind"], retry["found"]) == ("retry", 0)
    assert (way_back["kind"], way_back["found"]) == ("way_back", False)
    (gone,), (failed,) = retry["withdrawn"], step.run.placements["failed"]
    for entry in (gone, failed):
        assert (entry["reference"], entry["atom"], entry["copy"]) == (3, step.turning, 0)  # fmt: skip
    assert failed["reason"].split(":")[0] == kind.name
    assert step.listed == [(2, step.turning, "T")]
    assert step.run.review["flagged"] and step.run.held.is_file()


@pytest.mark.parametrize(
    ("found", "settled"),
    [
        (lambda _: -0.01, False),
        (lambda _: np.inf, False),
        (lambda _: np.nan, False),
        (lambda limits: 0.002 if limits.r_nevalf_max < 6000 else -0.002, True),
        (lambda limits: 0.002 if limits.r_nevalf_max < 6000 else np.inf, True),
        (lambda limits: 0.002 if limits.r_nevalf_max < 6000 else np.nan, True),
    ],
    ids=["negative", "infinite", "not a number", "negative once settled", "infinite once settled", "not a number once settled"],
)  # fmt: skip
def test_a_way_back_needs_a_barrier_that_is_not_negative(monkeypatch, found, settled):
    """A way back over a negative or a non-finite barrier adds no rate, although the expected 0.030 eV is within 0.05 eV. The hold stays, and every candidate passes the collector.

    In the last three cases the first refinement gives 0.002 eV. Its path fails in the
    list, and the further refinement that settles it gives the bad barrier. The record
    of the held run has to be written all the same.
    Gap: the engine and the relaxation are scripted.
    """
    monkeypatch.setattr(Settling, "BACK", 0.03)
    step = Settling(monkeypatch)
    step.barrier[id(step.back)] = found
    step.strayed = lambda path, n: 0.5 * (path is step.back and n == 2)
    step.settle()
    run = step.run
    (entry,) = run.review["rescued"]
    assert (entry["kind"], entry["found"]) == ("way_back", False)
    assert (entry["reference"], entry["atom"]) == (9, step.atom)
    assert [w["kind"] for w in run.review["warnings"]] == ["lost_return"]
    # Only a row that was in the list is refined further
    assert (6000 in [j["config"].partn.r_nevalf_max for j in step.jobs]) == settled
    assert "way_back" not in run.review and run.review["flagged"] and run.held.is_file()
    rows = step.kmc.active_table.table
    assert step.listed == [(2, step.turning, "T")]
    assert (rows.energy_barrier >= 0).all() and (rows.k <= 1.25).all()
    run.finish("unresolved")
    held = json.loads(run.summary.read_text())["held_step"]
    assert [c["reference"] for c in held["candidates"]] == [2]
    with pytest.raises(ValueError, match="invalid candidate barrier"):
        collector.number(-0.002, "candidate barrier")
    record, _ = step.draw()
    assert [c["barrier_eV"] for c in record["candidates"]] == pytest.approx([0.1], abs=0.005)  # fmt: skip


def test_a_step_drawn_without_path_checks_can_be_collected(monkeypatch):
    """The record that a run writes with `cu_check_paths` off has no list of close saddles, and the collector accepts its step.

    Gap: the engine and the relaxation are scripted, and every example has the checks on.
    """
    step = Settling(monkeypatch, "--no-check-paths", "--no-check-rotations", "--no-unique-fast", "--no-unique-all")  # fmt: skip
    step.settle()
    record, _ = step.draw()  # through the collector
    assert not step.run.data["check_paths"]
    assert "close_saddles" not in record["audit"] and not record["audit"]["flagged"]


@pytest.mark.parametrize(
    ("change", "submitted", "found"),
    [
        (lambda step: None, 1, True),
        (lambda step: step.sites.clear(), 1, True),
        (lambda step: step.barrier.update({id(step.back): None}), 1, False),
        (lambda step: setattr(step, "missed", lambda n: 0.12 * (n > 1)), 1, False),
        (lambda step: step.events[1].update(idx_backward=-1), 0, None),
        (lambda step: step.events.__setitem__(2, stored(9, step.system, step.turns[0], step.atom, step.BACK, 4)), 0, False),
    ],
    ids=["found", "alone", "no saddle", "taken out", "no link", "another path"],
)  # fmt: skip
def test_the_way_back_is_one_submission_of_the_step(
    monkeypatch, change, submitted, found
):
    """The number of engine submissions counts the way back once, whatever becomes of it, and not if nothing was submitted.

    Gap: the engine is scripted.
    """
    step = Settling(monkeypatch)
    change(step)
    refinement = step.settle()
    ordinary = len(step.sites)
    assert refinement.n_run == len(step.jobs) == ordinary + submitted
    assert [r["found"] for r in step.run.review["rescued"]] == [found] * (found is not None)  # fmt: skip


def test_what_a_rescue_causes_leaves_the_random_numbers_of_the_draw(monkeypatch):
    """The draw's generator stays as it was before the rescue, also if the rescue makes the settlement refine more.

    The lower cut then covers another placement of the event that the way back is named
    after, and the rescued row stays in the list.
    Gap: the need for a lower cut is scripted.
    """
    step = Settling(monkeypatch)
    slow = stored(3, step.system, step.turns[1], step.turning, 0.6, label="here")
    step.barrier[id(step.turns[1])] = 0.6
    step.events[2] = step.events[2] | dict(energy_barrier=0.6, k=slow["k"])
    step.events.append(slow)
    step.sites["start of 9"] = [100]
    cuts = [None, slow["k"], None]
    step.run.further_cut = lambda *_: cuts.pop(0)
    added = np.random.default_rng(13)

    refinement = step.settle()
    assert cuts == [] and refinement.k_thr == pytest.approx(slow["k"])
    assert sorted(job["central_atom_idx"] for job in step.jobs) == sorted([step.turning, step.atom, step.turning])  # fmt: skip
    assert step.listed == [(2, step.turning, "T"), (3, step.turning, "T"), (9, step.atom, "T")]  # fmt: skip
    assert [f["reference"] for f in refinement.failures] == [9]
    assert not step.run.review["flagged"]
    assert step.kmc.rng.bit_generator.state == step.stream
    assert [job["zseed"] for job in step.jobs[1:]] == [draw_seed(added), draw_seed(added)]  # fmt: skip


def test_a_stored_reverse_that_leads_elsewhere_is_not_refined(monkeypatch):
    """The link of the catalogue is checked by its path. If that does not undo the hop, nothing is refined and the reason is kept.

    The labels of the two events need not swap. An event is also linked to an older one
    that matches its reverse by the start's label, the barrier and the path.
    Gap: one symmetric copy per event.
    """
    step = Settling(monkeypatch)
    ends = {e["idx_ref"]: (e["event_id"], e["id_final"]) for e in step.events}
    assert ends[4] != ends[9][::-1]

    def makes_hop(path, end):
        event = pd.Series(stored(9, step.system, path, step.atom, step.BACK))
        return event_makes_hop(step.config, step.system, step.atom, event, step.back.saddle_positions, end)  # fmt: skip

    assert makes_hop(step.back, step.x)
    # Another end, and another path from the same atom
    assert not makes_hop(step.back, step.y)
    assert not makes_hop(step.turns[0], step.x)

    step.events[2] = stored(9, step.system, step.turns[0], step.atom, step.BACK, 4)
    state = step.kmc.added_rng.bit_generator.state
    step.settle()
    (entry,) = step.run.review["rescued"]
    assert not entry["found"] and "does not lead back" in entry["reason"]
    assert len(step.jobs) == 1 and step.kmc.added_rng.bit_generator.state == state
    assert step.run.review["flagged"]


def test_a_failed_second_try_leaves_its_last_reason_in_the_evidence(monkeypatch):
    """If no retried placement gives a row, the placements and the warnings still say how it failed last. The record of the try keeps the first reason.

    Gap: the reasons are scripted.
    """
    step = Settling(monkeypatch, "--check-rotations", "--refine-all")
    slow = stored(3, step.system, step.turns[1], step.turning, 0.25, label="here")
    step.events = [step.events[0], step.events[1] | dict(idx_backward=-1), slow]
    step.barrier[id(step.turns[1])] = None
    reasons = iter(["the first reason", "the last reason"])
    step.reason = lambda: next(reasons)
    step.settle()
    run = step.run
    (last,) = run.placements["failed"]
    (warned,) = [w for w in run.review["warnings"] if w["kind"] == "slow_exit_not_placed"]  # fmt: skip
    (entry,) = run.review["rescued"]
    assert (entry["kind"], entry["found"]) == ("retry", 0)
    assert "the first reason" in entry["placements"][0]["reason"]
    assert "the last reason" in last["reason"] and "the last reason" in warned["reason"]
    assert run.review["flagged"]


@pytest.mark.parametrize(
    ("own", "used"),
    [
        ((60, 0.5, None), (600, 0.8, 0.4)),
        ((900, 1.0, 0.15), (900, 1.0, 0.15)),
        ((60, 0.5, 0.6), (600, 0.8, 0.4)),
    ],
    ids=["the defaults", "wider and stricter input", "wider atom limit"],
)
def test_a_second_try_keeps_the_limits_that_the_input_sets(monkeypatch, own, used):
    """The job of a second try gets no fewer calls and no smaller norm than the first, and no wider limit for one atom. The record holds both sets.

    Gap: the engine is scripted, so no limit is reached.
    """
    names = "r_nevalf_max", "r_delr_sad_thr", "r_delr_sad_max_thr"
    step = Settling(monkeypatch, "--refine-all", **dict(zip(names, own, strict=True)))
    slow = stored(3, step.system, step.turns[1], step.turning, 0.25, label="here")
    step.events = [step.events[0], step.events[1] | dict(idx_backward=-1), slow]
    step.barrier[id(step.turns[1])] = None
    step.settle()
    limits = [tuple(getattr(job["config"].partn, name) for name in names) for job in step.jobs]  # fmt: skip
    # Whatever the order of the jobs: two first tries, and one more of the row that failed
    limits.sort(key=lambda tried: tried[0])
    assert [calls for calls, *_ in limits] == [own[0], own[0], used[0]]
    for (_, *found), (_, *expected) in zip(limits, (own, own, used), strict=True):
        assert found == pytest.approx(expected, abs=1e-3)
    data = step.run.data
    recorded = "evaluations", "norm_A", "atom_A"
    assert tuple(data[f"refine_{key}"] for key in recorded) == pytest.approx(own, abs=1e-3)  # fmt: skip
    assert tuple(data[f"retry_{key}"] for key in recorded) == pytest.approx(used, abs=1e-3)  # fmt: skip
