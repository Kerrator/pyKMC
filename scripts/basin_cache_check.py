"""Load a rung-1 toy chain the way a run does, and check the applied map.

The deck is read with ``Config.from_ini_file``. Entries reach the store only
through ``ChainDetector.from_config``. The copy is one improper cubic
operation, a translation that puts footprint atoms across a periodic face,
and a known atom map. No LAMMPS and no MPI.

The geometry is the distorted synthetic bcc cell built in
``tests/basins/test_chain_key.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pykmc.basins.chain_detect import ChainDetector
from pykmc.basins.chain_key import (
    KEY_RADIUS,
    cubic_index,
    footprint_geometry,
    record_build_site,
    reference_identity,
    translation_residual,
)
from pykmc.basins.chain_solver import (
    Exit,
    Saddle,
    State,
    SuperbasinEntry,
    write_entry,
)
from pykmc.config import Config, EventCacheConfig
from pykmc.event_cache import EventCache
from pykmc.utils.geometry import minimum_image

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "basins" / "data" / "rung1_toy_chain"

# Same cell as tests/basins/test_chain_key.py.
A0 = 2.87
NC = 10
L = NC * A0
CELL = np.eye(3) * L
PBC = np.array([True, True, True])
MARGIN = 2.7
DISP_THR = 0.1
ROW = 7
TEMPERATURE = 800.0
# CUBIC_OPS[8] is an improper axis swap (det -1) that keeps this cell inside
# itself. The shift then carries footprint atoms across the +x face.
FACE_INDEX = 8
FACE_T = np.array([6.0, -0.4, 0.7])
FACE_SEED = 3
ENTRY_ID = "rung1-toy-chain"
POSITION_TOL = 0.02
FIELD_TOL = 0.03
DISTORT = {
    (1.0, 0.0, 0.0): (0.06, -0.03, 0.04),
    (0.5, -0.5, 0.5): (-0.05, 0.02, 0.07),
    (0.0, 1.0, 1.0): (0.03, 0.08, -0.02),
    (-1.5, 0.5, -0.5): (0.04, 0.05, 0.06),
}
FAR = (3.5, 0.5, 0.5)

# Transient order is the entry state, then the other transients. Absorbing
# columns are A then B. Rates are the #325 toy at TEMPERATURE, in s^-1.
EXPECTED_K = np.array(
    [
        [0.0, 5.0, 0.0],
        [5.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ]
)
EXPECTED_X = np.array(
    [
        [0.2, 0.0],
        [0.0, 0.0],
        [0.0, 2.0],
    ]
)


@dataclass
class Toy:
    """The rung-1 entry and the positions the harness turns."""

    entry: SuperbasinEntry
    positions: np.ndarray
    states: list
    fields: dict
    types: np.ndarray
    anchor: int
    anchor_position: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    row: int
    table: pd.DataFrame
    temperature: float
    g: np.ndarray
    t: np.ndarray
    seed: int


@dataclass
class Copy:
    """One image of the toy under the harness's (g, t, pi)."""

    positions: np.ndarray
    anchor: int
    states: list
    pi: np.ndarray
    g: np.ndarray
    t: np.ndarray
    footprint_wrapped: int


@dataclass
class Prepared:
    """A detector loaded from a deck, and the oracle copy when entries are on."""

    toy: Toy
    detector: ChainDetector
    copy: Copy | None
    entry_path: Path | None
    deck: Path


def site_index(positions, offset, anchor_position):
    """Return the atom nearest `anchor_position` plus `offset` lattice steps."""
    target = anchor_position + A0 * np.asarray(offset, dtype=float)
    return int(np.argmin(minimum_image(positions - target, CELL, PBC)[1]))


def _lattice():
    """Return the distorted bcc entry state, its anchor, and the vacancy site."""
    grid = np.arange(NC)
    cube = np.array(np.meshgrid(grid, grid, grid, indexing="ij")).reshape(3, -1).T * A0
    pos = np.vstack([cube, cube + A0 / 2])
    anchor_position = np.full(3, NC / 2 * A0)
    anchor = site_index(pos, (0, 0, 0), anchor_position)
    vac = site_index(pos, (0.5, 0.5, 0.5), anchor_position)
    for offset, shift in DISTORT.items():
        pos[site_index(pos, offset, anchor_position)] += np.asarray(shift, dtype=float)
    keep = np.setdiff1d(np.arange(len(pos)), [vac])
    vac_pos = pos[vac].copy()
    pos = pos[keep]
    anchor = int(np.flatnonzero(keep == anchor)[0])
    return pos, anchor, anchor_position, vac_pos


def _states(pos, anchor, anchor_position, vac_pos):
    """Return entry, two flickers and two exits, each with its own field."""
    entry = pos.copy()
    flicker_1 = pos.copy()
    flicker_1[anchor] = flicker_1[anchor] + np.array([0.35, 0.12, -0.18])
    flicker_2 = pos.copy()
    flicker_2[anchor] = flicker_2[anchor] + np.array([0.05, 0.08, -0.04])
    neighbor = site_index(pos, (1.0, 0.0, 0.0), anchor_position)
    flicker_2[neighbor] = flicker_2[neighbor] + np.array([0.22, -0.16, 0.14])
    far = site_index(pos, FAR, anchor_position)
    exit_a = pos.copy()
    exit_a[anchor] = vac_pos
    exit_a[far] = exit_a[far] + np.array([0.3, 0.0, 0.0])
    exit_b = pos.copy()
    exit_b[far] = exit_b[far] + np.array([0.0, 0.45, -0.15])
    return [entry, flicker_1, flicker_2, exit_a, exit_b]


def _stamp_key(entry, positions, types, anchor):
    """Write the key sphere ``store_saved`` reads, without keeping a store."""
    config = EventCacheConfig(
        enabled=True,
        radius=KEY_RADIUS,
        position_tol=POSITION_TOL,
        centre="move_atom",
        lookup_centre="stored",
        orientation="any",
    )
    cache = EventCache(config, 0.0, CELL, PBC, rcut=None)
    sphere = cache.sphere(positions, types, anchor)
    entry.geometry["key_positions"] = np.asarray(sphere.positions, dtype=float).copy()
    entry.geometry["key_species"] = np.asarray(sphere.species).copy()
    entry.provenance["trigger_row"] = int(ROW)
    entry.provenance["key_radius_A"] = float(KEY_RADIUS)
    entry.provenance["position_tol_A"] = float(POSITION_TOL)


def build_toy():
    """Return the #325 toy chain on the distorted bcc defect."""
    from pykmc.basins.chain_key import CUBIC_OPS

    pos, anchor, anchor_position, vac_pos = _lattice()
    states = _states(pos, anchor, anchor_position, vac_pos)
    types = np.ones(len(pos), dtype=int)
    entry = SuperbasinEntry(
        entry_id=ENTRY_ID,
        entry_state=0,
        states=[
            State(0.0, True, label="0"),
            State(0.0, True, label="1"),
            State(0.0, True, label="2"),
            State(0.0, False, label="A"),
            State(0.0, False, label="B"),
        ],
        saddles=[
            Saddle(0, 1, 0.0, 5.0, 5.0, label="0-1"),
            Saddle(1, 2, 0.0, 1.0, 1.0, label="1-2"),
            Saddle(0, 3, 0.0, 0.2, 0.2, label="0-A"),
            Saddle(2, 4, 0.0, 2.0, 2.0, label="2-B"),
        ],
        exits=[
            Exit(state=3, reason="A", field="field_state_2"),
            Exit(state=4, reason="B", field="field_state_3"),
        ],
        status="provisional",
        validity={"temperature_K": TEMPERATURE, "rate_style": "constant"},
        footprint={
            "margin_A": MARGIN,
            "disp_thr_A": DISP_THR,
            "coverage": "full",
        },
        provenance={"builder": "rung1-toy", "temperature_K": TEMPERATURE},
    )
    entry.geometry.update(
        footprint_geometry(
            pos,
            types,
            anchor,
            states[1:],
            CELL,
            PBC,
            DISP_THR,
            MARGIN,
            transient=[True, True, False, False],
        )
    )
    _stamp_key(entry, pos, types, anchor)
    record_build_site(entry, pos[anchor], CELL)
    table = pd.DataFrame({"idx_ref": [ROW], "barrier_eV": [0.4]})
    entry.reference = {
        "rows": [],
        "identity": reference_identity(table, [ROW]),
    }
    g = np.array(CUBIC_OPS[FACE_INDEX], dtype=float, copy=True)
    if np.linalg.det(g) >= 0:
        raise RuntimeError("the harness operation is not improper")
    return Toy(
        entry=entry,
        positions=pos,
        states=states,
        fields={
            1: "field_state_0",
            2: "field_state_1",
            3: "field_state_2",
            4: "field_state_3",
        },
        types=types,
        anchor=anchor,
        anchor_position=anchor_position,
        cell=CELL.copy(),
        pbc=PBC.copy(),
        row=ROW,
        table=table,
        temperature=TEMPERATURE,
        g=g,
        t=FACE_T.copy(),
        seed=FACE_SEED,
    )


def write_toy(toy, path):
    """Write `toy` as a superbasin-entry/1 pair and return the JSON path."""
    return write_entry(toy.entry, path)


def _deck_text(entry_path):
    lines = [
        "[Control]",
        "initial_config = ./unused.xyz",
        "n_steps = 1",
        "engine = lammps",
        "",
        "[Lammps]",
        "pair_style = eam/alloy",
        "pair_coeff = * * ./unused.eam Fe",
        "min_style = cg",
        "minimize = 1e-8 1e-8 10 10",
        "",
        "[AtomicEnvironment]",
        "style = cna/graph",
        "rnei = 2.9",
        "rcut = 6.5",
        "",
        "[EventSearch]",
        "style = partn",
        "nsearch = 1",
        "",
        "[pARTn]",
        "",
        "[RateConstant]",
        "style = constant",
        "k0 = 1.0",
        "T = 800.0",
        "",
        "[PSR]",
        "style = ira",
        "",
        "[IRA]",
        "",
        "[Experimental]",
        "local_basins = true",
        "",
        "[Basin]",
        "style = chain_detect_placeholder",
        "energy_thr = 0.5",
    ]
    if entry_path is not None:
        lines.append(f"chain_detect_entries = {entry_path}")
    return "\n".join(lines) + "\n"


def write_deck(path, entry_path):
    """Write a deck whose basin section lists `entry_path`, or no entries."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _deck_text(None if entry_path is None else Path(entry_path).resolve())
    )
    return path


def load_detector(deck, cell, pbc):
    """Load the deck's entries with the function a run calls."""
    config = Config.from_ini_file(str(deck))
    if config.basin is None:
        raise RuntimeError("the deck has no Basin section")
    return ChainDetector.from_config(config.basin, cell, pbc)


def apply_copy(toy):
    """Return the toy turned by g, shifted by t, and reindexed by pi."""
    n = len(toy.positions)
    order = np.random.default_rng(toy.seed).permutation(n)
    pi = np.empty(n, dtype=int)
    pi[order] = np.arange(n)
    length = float(toy.cell[0, 0])
    fp = np.asarray(toy.entry.geometry["footprint_indices"])
    turned = toy.positions @ toy.g
    raw = turned + toy.t
    if np.any((turned[fp] < 0.0) | (turned[fp] >= length)):
        raise RuntimeError("the turn itself puts a footprint atom outside the cell")
    outside = np.any((raw[fp] < 0.0) | (raw[fp] >= length), axis=1)
    if not np.any(outside):
        raise RuntimeError("the translation does not cross a periodic face")

    def mapped(positions):
        return np.mod(np.asarray(positions, dtype=float) @ toy.g + toy.t, length)[order]

    states = [mapped(state) for state in toy.states]
    return Copy(
        positions=states[0],
        anchor=int(pi[toy.anchor]),
        states=states,
        pi=pi,
        g=toy.g,
        t=toy.t,
        footprint_wrapped=int(np.count_nonzero(outside)),
    )


def different_defect(toy, copy):
    """Return the copy with one key atom moved past position_tol."""
    positions = copy.positions.copy()
    key = site_index(toy.positions, (-1.0, 0.0, 1.0), toy.anchor_position)
    moved = int(copy.pi[key])
    if moved == copy.anchor:
        raise RuntimeError("the shifted atom is the anchor")
    positions[moved] = positions[moved] + np.array([0.0, 0.05, 0.0])
    return positions, copy.anchor


def prepare(directory, entry_path=None, entries=True):
    """Build the toy, write a deck, and load it with ``from_config``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    toy = build_toy()
    path = None
    if entries:
        path = (
            Path(entry_path)
            if entry_path is not None
            else write_toy(toy, directory / "rung1_toy_chain")
        )
    deck = write_deck(directory / ("deck.in" if entries else "deck-off.in"), path)
    detector = load_detector(deck, toy.cell, toy.pbc)
    copy = apply_copy(toy) if entries else None
    return Prepared(toy, detector, copy, None if path is None else Path(path), deck)


def observe(detector, toy, positions, anchor, cluster=None):
    """Observe a site the way the harness checks a copy."""
    args = (
        1,
        toy.row,
        int(anchor),
        positions,
        toy.types,
        toy.temperature,
        None,
        toy.table,
    )
    if cluster is None:
        return detector.observe(*args)
    return detector.observe(*args, cluster)


def rate_gap(entry, temperature):
    """Return the largest absolute gap from the #325 toy rates, in s^-1."""
    transient, absorbing = entry.rates(temperature)
    return float(
        max(
            np.max(np.abs(transient - EXPECTED_K)),
            np.max(np.abs(absorbing - EXPECTED_X)),
        )
    )


def map_report(detector, toy, hit, copy):
    """Return the applied-map residuals for one hit."""
    fp = np.asarray(hit.entry.geometry["footprint_indices"])
    field_error = 0.0
    for state, name in toy.fields.items():
        atoms, field = detector.store.map_field(hit, hit.entry.geometry[name])
        predicted = copy.positions[atoms] + field
        mismatch = minimum_image(
            predicted - copy.states[state][atoms], toy.cell, toy.pbc
        )[1]
        field_error = max(field_error, float(np.max(mismatch)))
    return {
        "turn_index": int(hit.turn_index),
        "applied_index": int(cubic_index(copy.g)[0]),
        "turn_deviation": float(hit.turn_deviation),
        "translation_residual_A": float(
            translation_residual(hit.translation, copy.t, toy.cell, toy.pbc)
        ),
        "pairing_equal": bool(np.array_equal(hit.footprint_atoms, copy.pi[fp])),
        "field_error_A": field_error,
        "footprint_atoms_wrapped": int(copy.footprint_wrapped),
    }


def file_sha256(path):
    """Return the sha256 hex digest of a file."""
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def code_sha():
    """Return the full git SHA of this checkout."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def collect(directory, entry_path=None):
    """Run the acceptance checks and return a JSON-ready record."""
    on = prepare(directory, entry_path=entry_path, entries=True)
    loaded = on.detector.store.buckets[on.toy.row][0][1]
    candidate = observe(on.detector, on.toy, on.copy.positions, on.copy.anchor)
    hit = observe(
        on.detector,
        on.toy,
        on.copy.positions,
        on.copy.anchor,
        cluster="single_cluster",
    )
    defect_positions, defect_anchor = different_defect(on.toy, on.copy)
    missed = observe(on.detector, on.toy, defect_positions, defect_anchor)
    off = prepare(directory, entries=False)
    empty = observe(
        off.detector,
        off.toy,
        np.zeros((1, 3)),
        0,
    )
    record = {
        "stored": len(on.detector.store),
        "load_errors": list(on.detector.errors),
        "rate_gap_per_s": rate_gap(loaded, on.toy.temperature),
        "build_anchor_gap_A": float(
            np.max(
                np.abs(
                    np.asarray(loaded.provenance["build_anchor_A"], dtype=float)
                    - on.toy.positions[on.toy.anchor]
                )
            )
        ),
        "candidate": {
            "outcome": candidate.outcome,
            "footprint": candidate.footprint,
            "match": candidate.match,
            "eligibility": candidate.eligibility,
            "map": map_report(on.detector, on.toy, candidate.hit, on.copy),
        },
        "hit": {
            "outcome": hit.outcome,
            "eligibility": hit.eligibility,
            "verified_hit_on_complete_grade": bool(hit.verified_hit_on_complete_grade),
            "map": map_report(on.detector, on.toy, hit.hit, on.copy),
        },
        "different_defect": missed.outcome,
        "off_stored": 0 if off.detector.store is None else len(off.detector.store),
        "off_outcome": empty.outcome,
        "entry_json_sha256": file_sha256(on.entry_path),
        "entry_npz_sha256": file_sha256(Path(on.entry_path).with_suffix(".npz")),
    }
    return on, record


def write_report(evidence, record):
    """Write REPORT.md and results.json for this run."""
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "results.json").write_text(
        json.dumps(_jsonable(record), indent=1, sort_keys=True) + "\n"
    )
    candidate = record["candidate"]
    hit = record["hit"]
    lines = [
        "# X1: a preloaded toy entry is found turned and moved",
        "",
        "## Reproduce",
        "",
        "From the worktree, with the project virtualenv active:",
        "",
        "```",
        "python scripts/basin_cache_check.py --evidence <evidence-dir> --write-fixture",
        "```",
        "",
        "The check reads a generated deck with `Config.from_ini_file` and loads",
        "the entry with `ChainDetector.from_config`. It does not start LAMMPS",
        "or MPI.",
        "",
        "## Identity",
        "",
        f"- code SHA: `{record['code_sha']}`",
        f"- entry json sha256: `{record['entry_json_sha256']}`",
        f"- entry npz sha256: `{record['entry_npz_sha256']}`",
        f"- host: `{record['host']}`",
        f"- Python: `{record['python']}`",
        f"- numpy: `{record['numpy']}`",
        "",
        "## Acceptance",
        "",
        f"- stored entries: {record['stored']}",
        f"- load errors: {len(record['load_errors'])}",
        f"- rate gap (s^-1): {record['rate_gap_per_s']:.3e}",
        f"- build-anchor gap (A): {record['build_anchor_gap_A']:.3e}",
        f"- run-shaped outcome: {candidate['outcome']}",
        f"- footprint: {candidate['footprint']}",
        f"- match: {candidate['match']}",
        f"- eligibility: {candidate['eligibility']}",
        f"- cubic index: {candidate['map']['turn_index']} "
        f"(applied {candidate['map']['applied_index']})",
        f"- turn deviation: {candidate['map']['turn_deviation']:.3e}",
        f"- translation residual (A): {candidate['map']['translation_residual_A']:.3e}",
        f"- footprint pairing equals the applied map: {candidate['map']['pairing_equal']}",
        f"- field error (A): {candidate['map']['field_error_A']:.3e}",
        f"- footprint atoms wrapped by the translation: "
        f"{candidate['map']['footprint_atoms_wrapped']}",
        f"- single-cluster outcome: {hit['outcome']}",
        f"- single-cluster translation residual (A): "
        f"{hit['map']['translation_residual_A']:.3e}",
        f"- single-cluster field error (A): {hit['map']['field_error_A']:.3e}",
        f"- grade advances the clock: {hit['verified_hit_on_complete_grade']}",
        f"- different defect: {record['different_defect']}",
        f"- deck with no entries, stored: {record['off_stored']}",
        f"- deck with no entries, observe: {record['off_outcome']}",
        "",
        "## Tests added",
        "",
        "Added, none removed:",
        "",
        "- `test_lookup_is_invariant_and_maps_the_same_final_positions`: row",
        "  `improper_across_a_face` (applied-map oracle on the existing key test)",
        "- `test_recorded_build_site_survives_store_and_reload`",
        "- `test_a_hit_with_no_build_site_reports_an_unknown_translation`",
        "- `test_the_listed_rung1_entry_is_stored_once`",
        "- `test_turned_face_crossing_copy_is_a_candidate_under_the_applied_map`",
        "- `test_single_cluster_with_the_reference_table_is_a_hit_under_the_same_map`",
        "- `test_a_different_defect_inside_the_key_misses`",
        "- `test_a_deck_with_no_entries_stores_nothing`",
        "- `test_the_committed_rung1_fixture_matches_the_builder`",
        "",
        "## Provisional, Stephen to confirm",
        "",
        "- Provenance keys are `build_anchor_A` and `build_cell_A`. The helper",
        "  name `record_build_site` and the harness name are the ones proposed.",
        "- t is reduced with the site cell's minimum image. Unknown t is None",
        "  on the hit and `t=unknown` on the log line.",
        "- The toy is at 800 K with every energy 0 eV, so the constant",
        "  prefactors are the #325 rates in s^-1. The grade is provisional.",
        "  The trigger row is 7. The entry state has no stored field; every",
        "  other state has one, which is what the geometry format stores.",
        "- The fixture lives at `tests/basins/data/rung1_toy_chain` (json and",
        "  npz), with no git-lfs. Spec question 3 is still open.",
        "- Spec question 1: the bucket stays the reference row. The entry",
        "  records a sha256 of a toy table; the table is not copied into the",
        "  entry. The harness passes that table only for the verified row.",
        "- Spec question 7: the run-shaped find is a candidate. The issue's",
        "  acceptance says candidate when no cluster assessment is passed.",
        "- The improper operation is cubic index 8 (a y/z axis swap, det -1)",
        "  plus translation (6.0, -0.4, 0.7) A, then the permutation of seed 3.",
        "- #287 follow-up: `closed_export.build_entry` does not call",
        "  `record_build_site`. That file is outside this issue's files, and",
        "  so is the `write_entry` call in `kmc.py`. A later slice has to",
        "  record the build anchor and cell on a real export before",
        "  `write_entry`. Until then a real entry reports t as unknown.",
        "",
        "## Gates",
        "",
        "Filled after the gate run.",
        "",
    ]
    (evidence / "REPORT.md").write_text("\n".join(lines))


def main(argv=None):
    """Write the evidence directory and, with `--write-fixture`, the committed entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--write-fixture", action="store_true")
    args = parser.parse_args(argv)
    evidence = args.evidence
    evidence.mkdir(parents=True, exist_ok=True)
    toy = build_toy()
    entry_path = write_toy(toy, evidence / "rung1_toy_chain")
    if args.write_fixture:
        write_toy(toy, FIXTURE)
    _prepared, record = collect(evidence / "run", entry_path=entry_path)
    record["code_sha"] = code_sha()
    record["host"] = platform.node()
    record["python"] = platform.python_version()
    record["numpy"] = np.__version__
    write_report(evidence, record)
    print(
        f"stored={record['stored']} candidate={record['candidate']['outcome']} "
        f"hit={record['hit']['outcome']} miss={record['different_defect']} "
        f"t_residual_A={record['candidate']['map']['translation_residual_A']:.3e} "
        f"field_A={record['candidate']['map']['field_error_A']:.3e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
