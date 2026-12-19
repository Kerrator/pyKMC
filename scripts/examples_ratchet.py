"""Run the examples for a few steps and compare them with a committed baseline.

The baseline is ``scripts/examples_baseline.json``; the variants it names are in
``scripts/ratchet_variants.json``. What a check judges, how a tolerance is
measured and the sets are described in ``docs/dev_examples_ratchet.md``.

Usage, from anywhere in the repository::

    python scripts/examples_ratchet.py                # every example but the large set
    python scripts/examples_ratchet.py --smoke        # one entry per code path
    python scripts/examples_ratchet.py --large        # the production-size entries
    python scripts/examples_ratchet.py --all          # every baseline example
    python scripts/examples_ratchet.py NAME [NAME ...]  # examples or variants
    python scripts/examples_ratchet.py --update       # rewrite their baseline
    python scripts/examples_ratchet.py --update --runs 1 NAME
    python scripts/examples_ratchet.py --dry-check    # stored records, no run
    python scripts/examples_ratchet.py --cores 0-20   # side by side on CPUs 0-20

Exit status: 0 if every check passed, 1 if one failed, 2 if nothing was run
(an unknown or unrecorded entry, a refused option, a packed run that could not
start), 3 if nothing failed but coverage is missing.

The runs need LAMMPS, pARTn and as many MPI ranks as the input asks for
(``n_sessions`` + 1).
"""

from __future__ import annotations

import argparse
import configparser
import fcntl
import importlib.util
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from decimal import ROUND_CEILING, Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
# pyKMC 1.0 moved five older systems to tests/regression/; an entry's base is
# looked up in both, examples/ first.
EXAMPLE_ROOTS = (EXAMPLES, ROOT / "tests" / "regression")
BASELINE = Path(__file__).resolve().with_name("examples_baseline.json")
VARIANTS = Path(__file__).resolve().with_name("ratchet_variants.json")
SELF = "python scripts/examples_ratchet.py"
# Held by a packed run (--cores): one per machine
LOCK = Path("/tmp/pykmc-ratchet.lock")

DEFAULT_STEPS = 3
DEFAULT_RUNS = 2  # runs (distinct seeds, if seeded) retained in a baseline entry
COUNT_KEYS = ("searches", "search_successes", "refinements", "refinement_successes")
BARRIER_TOLERANCE = 0.005  # eV
SADDLE_TOLERANCE = 0.001  # A, largest coordinate difference of a catalogued saddle
SEARCH_CALLS_TOLERANCE = 0.01  # relative, force calls of one dimer search
SIGMAS = 3.0  # allowed drop of a success count, in standard deviations
ERROR_MARKS = ("Traceback", "Reconstruction fails", "reconstuctions failed")
# pyKMC stops when no search of the first step found an event: random, so retried.
NO_EVENTS = "No events have been found"
FROZEN_TOLERANCE = 1e-6  # A, largest allowed displacement of a frozen atom
# Floor set B (decided 2026-12-04): a count's floor is max(1, 5% of |median|),
# (fraction, least), converted to counts before it enters max(spread, floor).
COUNT_FLOOR = (0.05, 1)
AUDIT_LINE = (
    0.0025  # eV, a cache hit further than this from a fresh refinement is listed
)
CACHE_KEYS = (
    "hits",
    "misses",
    "stored",
    "stored_outer_dropped",
    "not_stored_outside",
    "not_stored_duplicate",
    "not_stored_full",
    "failed_cached",
    "purged",
    "audited",
    "audit_failed",
)
# Written by pyKMC only with [EventCache] search: the search entries' counts
SEARCH_KEYS = (
    "hits_search",
    "search_stored",
    "search_stored_outer_dropped",
    "search_not_stored_outside",
    "search_not_stored_duplicate",
    "search_not_stored_full",
    "search_not_stored_centre",
    "search_not_stored_null",
    "search_not_stored_minimum",
    "search_not_stored_energy",
    "search_not_stored_unmatched",
    "search_not_stored_not_finite",
)
# Include these only when pyKMC writes them (nonzero).
SEARCH_KEYS_WHEN_NONZERO = ("search_not_stored_not_finite",)
# Written by pyKMC only with [EventCache] reverse: the reverse entries' counts
REVERSE_KEYS = (
    "hits_reverse",
    "reverse_stored",
    "reverse_stored_outer_dropped",
    "reverse_not_stored_outside",
    "reverse_not_stored_duplicate",
    "reverse_not_stored_full",
    "reverse_not_stored_no_row",
    "reverse_not_stored_no_match",
    "reverse_not_stored_ambiguous",
    "reverse_not_stored_energy",
    "reverse_not_stored_unrefined",
    "reverse_not_stored_basin",
    "reverse_not_stored_not_finite",
)
# Of those, pyKMC writes this only when not zero (as for the search entries)
REVERSE_KEYS_WHEN_NONZERO = ("reverse_not_stored_not_finite",)
# Older step records counted both of these under reverse_not_stored_unrefined.
REVERSE_SPLIT_KEYS = ("reverse_not_stored_hit", "reverse_not_stored_recycled")
# Written only with [EventCache] reverse_from_hits as well
REVERSE_HIT_KEYS = (
    "hits_reverse_hit",
    "reverse_hit_stored",
    "reverse_hit_stored_outer_dropped",
    "reverse_hit_not_stored_outside",
    "reverse_hit_not_stored_duplicate",
    "reverse_hit_not_stored_full",
    "reverse_hit_not_stored_not_finite",
)
# Of those, pyKMC writes this only when not zero
REVERSE_HIT_KEYS_WHEN_NONZERO = ("reverse_hit_not_stored_not_finite",)
# Counters compared with a tolerance, and how each tolerance is measured:
# "spread" = largest deviation from the median, at least the printed precision;
# "sigma" = SIGMAS sample standard deviations of the pooled runs, at least the
# largest deviation from the median.
COUNTERS = {
    "energy_1": ("spread", 1e-5),  # E(eV) after step 1, printed to 1e-7
    "k_ratio_1": ("spread", 1e-3),  # k_tot/k_evt at step 1, 7 digits each
    "nmoved_1": ("spread", 2),  # Nmoved at step 1
    "drmax_1": ("spread", 0.02),  # drmax(A) at step 1, printed to 0.01
    "force_calls_per_search": ("sigma", 3.0),  # mean engine calls per search
    "refinement_attempts": ("sigma", COUNT_FLOOR),  # summed over the steps of a run
    "refinements_run": ("sigma", COUNT_FLOOR),  # submitted to the engine, summed
    "cache_hits": ("sigma", COUNT_FLOOR),  # event cache hits, summed
    "cache_misses": ("sigma", COUNT_FLOOR),  # event cache misses, summed
    "recycled_rows": ("sigma", COUNT_FLOOR),  # rows recycling carried (RT), summed
    "cache_worst_audit_error": ("spread", 2e-4),  # eV, over every audited hit
}
# Counters every entry must hold: one an entry lacks is missing coverage (exit
# status 3), and --update refuses an entry that some retained run lacks one of.
# Every tolerance's floor (below COUNTERS' rules) is coarser than the precision
# pykmc.out prints.
CORE_COUNTERS = (
    "energy_1",
    "k_ratio_1",
    "nmoved_1",
    "drmax_1",
    "force_calls_per_search",
    "refinement_attempts",
)
# Relative tolerance on a step's time draw dT * k_tot, read from two printed
# values of 7 significant digits each.
DRAW_TOLERANCE = 1e-5
# (bound, printed unit) between two runs' step rows that must select the same
# events (see compare_events). The barrier Ea within 1e-6 eV, the blind
# comparison's bound (pykmc.out prints it to 1e-7 eV); E, drmax and drtot within
# one unit of the last digit pykmc.out prints (E 1e-7 eV, drmax and drtot
# 0.01 A), since two values equal to better than that can still print one unit
# apart. Printed values differ by whole units, so half a unit of slack absorbs
# the float error of their difference without admitting one more unit.
EVENT_BOUNDS = {
    "ea": (1e-6, 1e-7),
    "energy": (1e-7, 1e-7),
    "drmax": (0.01, 0.01),
    "drtot": (0.01, 0.01),
}
# Entries skipped everywhere, with the reason printed instead of a verdict.
SKIPPED: dict[str, str] = {}

# Runs pyKMC from this checkout, whatever pykmc is installed in the environment.
BOOTSTRAP = """
import os, runpy, sys
sys.path.insert(0, {root!r})
import pykmc
assert os.path.realpath(pykmc.__file__).startswith({root!r} + os.sep), pykmc.__file__
runpy.run_module("pykmc", run_name="__main__")
"""


def input_file(example: Path) -> Path:
    """Return the tracked input of an example: the template, else ``input.in``."""
    template = example / "input.in.template"
    return template if template.is_file() else example / "input.in"


def example_dir(name: str) -> Path:
    """Return the folder of example ``name`` under ``examples/`` or ``tests/regression/``."""
    for root in EXAMPLE_ROOTS:
        if (root / name).is_dir():
            return root / name
    return EXAMPLES / name


def load_variants() -> dict[str, dict]:
    """Return the variants of ``scripts/ratchet_variants.json`` by name."""
    return json.loads(VARIANTS.read_text())["variants"] if VARIANTS.is_file() else {}


def is_known(name: str) -> bool:
    """Whether ``name`` is an example folder or a variant of one."""
    variant = load_variants().get(name)
    return example_dir(variant["base"] if variant else name).is_dir()


def missing_need(name: str) -> tuple[str, str] | None:
    """Return why a variant's ``needs`` is unmet here, or None.

    ``("skip", reason)`` when the part is not built, ``("error", reason)`` when it is
    there but does not load or lacks a function pyKMC calls.
    """
    needs = load_variants().get(name, {}).get("needs")
    if needs is None:
        return None
    # Each module is loaded from this checkout, which the run imports pyKMC
    # from, so the library must be built here.
    checks = {
        "rust_eam": ("engine/rust_eam.py", "missing_library_message", "library_path"),
        "chemgp": (
            "force_predictor.py",
            "chemgp_library_problem",
            "chemgp_library_path",
        ),
    }
    for need in [needs] if isinstance(needs, str) else needs:
        if need not in checks:
            raise ValueError(f"{name}: unknown need {need!r}")
        file, problem, path = checks[need]
        spec = importlib.util.spec_from_file_location(
            f"_ratchet_{need}", ROOT / "pykmc" / file
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reason = getattr(module, problem)()
        if reason is not None:
            return (
                "skip" if not getattr(module, path)().is_file() else "error",
                reason,
            )
    return None


def set_keys(parser: configparser.ConfigParser, keys: dict[str, dict]) -> None:
    """Set input keys, matching section names case-insensitively."""
    for section, values in keys.items():
        found = [s for s in parser.sections() if s.strip().lower() == section.lower()]
        if not found:
            parser.add_section(section)
        target = found[0] if found else section
        for key, value in values.items():
            parser[target][key] = str(value)


def write_input(
    name: str, steps: int, folder: Path, seed: int | None = None
) -> configparser.ConfigParser:
    """Fill a new ``folder`` with the files of ``name``'s example and its input.

    The input is the example's, with the variant's keys, ``n_steps = steps``
    and ``[Control] seed`` set: to ``seed`` if given, else to 0, which draws a
    new seed for each run, whatever seed the example's template ships.
    Returns the input as written.
    """
    variant = load_variants().get(name, {})
    example = example_dir(variant.get("base", name))
    folder.mkdir(parents=True)
    for path in example.iterdir():
        if path.is_file() and not path.name.startswith("input.in"):
            shutil.copy(path, folder)

    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(input_file(example))
    set_keys(parser, variant.get("set", {}))
    set_keys(parser, {"Control": {"n_steps": steps}})
    # An unseeded entry pools and retries independent runs: never the template's seed.
    set_keys(parser, {"Control": {"seed": 0 if seed is None else seed}})
    with (folder / "input.in").open("w") as handle:
        parser.write(handle)
    return parser


def run_example(
    name: str,
    steps: int,
    folder: Path,
    args: argparse.Namespace,
    seed: int | None = None,
) -> dict:
    """Run ``name`` for ``steps`` steps in ``folder``; return what it did.

    ``seed`` sets ``[Control] seed``. ``args.pin`` pins a check's run, never an
    ``--update`` run, to those CPUs with ``taskset`` and ``--bind-to none``.
    """
    variant = load_variants().get(name, {})
    parser = write_input(name, steps, folder, seed)
    ranks = int(parser["Control"].get("n_sessions", "1")) + 1

    mpirun, timeout = args.mpirun, args.timeout
    command = [mpirun, "-n", str(ranks), sys.executable, "-c"]
    if args.pin and not args.update:
        command = ["taskset", "-c", args.pin, mpirun, "--bind-to", "none", *command[1:]]
    command += [BOOTSTRAP.format(root=str(ROOT)), "-in", "input.in"]
    problems = []
    with (
        (folder / "run.stdout").open("w") as out,
        (folder / "run.stderr").open("w") as err,
    ):
        try:
            code = subprocess.run(
                command, cwd=folder, stdout=out, stderr=err, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            code = None
            problems.append(f"still running after {timeout} s")
    if code:
        problems.append(f"mpirun exited with code {code}")

    record_saddles = variant.get("record_saddles", False)
    result = read_outputs(folder, record_saddles=record_saddles)
    if record_saddles and not result.get("catalogued_saddles"):
        problems.append("no catalogued saddle coordinates to check")
    if record_saddles and len(result["dimer_searches"]) != result["searches"]:
        problems.append("missing dimer search records")
    if result["steps_done"] < steps:
        problems.append(f"stopped after step {result['steps_done']} of {steps}")
    for file in ("pykmc.log", "run.stderr"):
        text = (folder / file).read_text() if (folder / file).is_file() else ""
        problems += [f"'{mark}' in {file}" for mark in ERROR_MARKS if mark in text]
        if file == "pykmc.log" and NO_EVENTS in text:
            problems.append(f"'{NO_EVENTS}' in {file}")
            result["no_events"] = True
    if result["first_barrier"] is None:
        problems.append("no barrier read from pykmc.out")
    frozen = frozen_indices(parser)
    if frozen:
        complete = invariants_only(name)
        moved = frozen_displacement(folder, frozen, result["steps_done"], complete)
        result["frozen_displacement"] = moved
        if moved is None:
            problems.append(
                "frozen atoms: no trajectory to check (a skew cell, or not the "
                "initial frame plus one per completed step"
                + (", each with every atom finite)" if complete else ")")
            )
        elif moved > FROZEN_TOLERANCE:
            problems.append(f"frozen atoms moved by up to {moved:.3g} A")
    result["seed"] = seed
    result["platform"] = platform_of(folder, mpirun, ranks)
    result["ranks"] = ranks
    result["selections"] = read_selections(folder)
    result["steps"] = steps
    problems += requirement_problems(variant.get("require", {}), result)
    result["problems"] = problems
    return result


def value_of(result: dict, key: str) -> float | None:
    """Return a run's cache count (``cache_<key>``) or counter, None if absent."""
    cache = result.get("cache") or {}
    if key.startswith("cache_") and key[len("cache_") :] in cache:
        return cache[key[len("cache_") :]]
    return result["counters"].get(key)


def requirement_problems(require: dict, result: dict) -> list[str]:
    """List the hard checks of a variant's ``require`` that a run fails."""
    problems = []
    for key, bound in require.get("min", {}).items():
        value = value_of(result, key)
        if value is None or value < bound:
            problems.append(f"{key}: {value}, at least {bound} required")
    for key, bound in require.get("max", {}).items():
        value = value_of(result, key)
        if value is not None and value > bound:
            problems.append(f"{key}: {value}, at most {bound} allowed")
    entries = json.loads(BASELINE.read_text())["examples"]
    for key, other in require.get("below", {}).items():
        value = value_of(result, key)
        limit = entries.get(other, {}).get("counters", {}).get(key, {}).get("value")
        if limit is None:
            problems.append(f"{key}: no baseline value of {other} to compare with")
        elif value is None or value >= limit:
            problems.append(f"{key}: {value}, must be below {limit} ({other})")
    held = require.get("counters_of")
    if held:
        other_steps = entries.get(held["entry"], {}).get("steps")
        if other_steps is not None and result.get("steps") not in (None, other_steps):
            # force_calls_per_search is a mean over the run's searches
            problems.append(
                f"{result['steps']} steps, and {held['entry']} was recorded with "
                f"{other_steps}: counters_of compares runs of one length"
            )
        expected = entries.get(held["entry"], {}).get("counters", {})
        absent = [key for key in held["counters"] if key not in expected]
        if absent:
            problems.append(f"no baseline value of {absent} in {held['entry']}")
        problems += [
            f"{line} (held to {held['entry']})"
            for line in compare_counters(
                result["counters"],
                {key: expected[key] for key in held["counters"] if key in expected},
            )
        ]
    other = require.get("same_rows")
    if other:
        problems.append(
            f"require.same_rows ({other}) is no longer a check: "
            "name the variant in require.same_events"
        )
    return problems


def frozen_indices(parser: configparser.ConfigParser) -> list[int]:
    """Return an input's ``[Frozen_Atoms] indices`` (other selectors are not read)."""
    for section in parser.sections():
        if section.strip().lower() == "frozen_atoms":
            return [int(i) for i in parser[section].get("indices", "").split()]
    return []


def read_frames(path: Path) -> list[tuple[list[float], list[list[float]], int]]:
    """Read the cell, the positions and the declared atom count of each frame."""
    frames = []
    lines = path.read_text().splitlines() if path.is_file() else []
    start = 0
    while start < len(lines):
        if not lines[start].strip():
            start += 1
            continue
        count = int(lines[start])
        cell = lines[start + 1].split('Lattice="')[1].split('"')[0]
        rows = lines[start + 2 : start + 2 + count]
        positions = [[float(v) for v in row.split()[1:4]] for row in rows]
        frames.append(([float(v) for v in cell.split()], positions, count))
        start += 2 + count
    return frames


def frozen_displacement(
    folder: Path, frozen: list[int], steps_done: int, complete: bool = False
) -> float | None:
    """Return the frozen atoms' largest move (A) over the run's trajectory.

    pyKMC writes ``trajkmc.xyz`` once before the first step and once after each
    completed step, so a fresh run folder holds ``steps_done + 1`` frames.
    None if it holds another number, or if a cell is skew. With ``complete``
    (an invariant-gated entry), also None unless every frame declares and holds
    the initial configuration's atoms, each with three finite coordinates.
    """
    try:
        initial = read_frames(folder / "initial_config.xyz")
        frames = read_frames(folder / "trajkmc.xyz")
    except (ValueError, IndexError):
        if complete:
            return None
        raise
    if not initial or len(frames) != steps_done + 1:
        return None
    if complete:
        atoms = len(initial[0][1])
        for cell, positions, count in [*initial, *frames]:
            if count != atoms or len(positions) != atoms:
                return None
            values = [*cell, *(v for p in positions for v in p)]
            if any(len(p) != 3 for p in positions) or not finite(*values):
                return None
    largest = 0.0
    for cell, positions, _ in frames:
        if any(cell[i] for i in (1, 2, 3, 5, 6, 7)):
            return None
        lengths = (cell[0], cell[4], cell[8])
        for atom in frozen:
            squared = 0.0
            for axis, length in enumerate(lengths):
                delta = positions[atom][axis] - initial[0][1][atom][axis]
                delta -= length * round(delta / length)
                squared += delta * delta
            largest = max(largest, math.sqrt(squared))
    return largest


def platform_of(folder: Path, mpirun: str, ranks: int) -> str:
    """Describe where a run ran: OS, Python, LAMMPS, MPI and the number of ranks."""
    log = folder / "lammps.log.0"
    lines = log.read_text().splitlines() if log.is_file() else []
    lammps = lines[0].strip() if lines else "LAMMPS unknown"
    try:
        version = subprocess.run(
            [mpirun, "--version"], capture_output=True, text=True, timeout=60
        ).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        version = []
    mpi = version[0].strip() if version else "MPI unknown"
    return (
        f"{platform.system()} {platform.machine()}, "
        f"Python {platform.python_version()}, {lammps}, {mpi}, {ranks} ranks"
    )


def record(result: dict, expected: dict | None = None) -> dict:
    """Build a seed record, grouping cache refusals for older schemas if requested."""
    shared = {
        "rows": result["rows"],
        **{key: result[key] for key in COUNT_KEYS},
        "force_calls": result["force_calls"],
    }
    if "recycled_rows" in result["counters"]:
        shared["recycled_rows"] = result["counters"]["recycled_rows"]
    if "dimer_searches" in result:
        shared["dimer_searches"] = result["dimer_searches"]
        shared["catalogued_saddles"] = result["catalogued_saddles"]
    if result.get("cache"):
        cache = {
            key: value for key, value in result["cache"].items() if key != "over_line"
        }
        expected_cache = expected.get("cache", {}) if expected is not None else {}
        if (
            "reverse_not_stored_unrefined" in expected_cache
            and expected_cache.keys().isdisjoint(REVERSE_SPLIT_KEYS)
            and all(key in cache for key in REVERSE_SPLIT_KEYS)
        ):
            for key in REVERSE_SPLIT_KEYS:
                cache["reverse_not_stored_unrefined"] += cache.pop(key)
        shared["cache"] = cache
        shared["refinements_run"] = result["counters"].get("refinements_run")
    return shared


def catalogued_saddles(folder: Path) -> list[dict]:
    """Return each catalogued event's barrier (eV) and saddle (A), by ``idx_ref``."""
    table = folder / "reference_table.pickle"
    if not table.is_file():
        return []
    saddles = [
        {
            "idx_ref": int(event.idx_ref),
            "barrier": round(float(event.energy_barrier), 7),
            "saddle": np.round(
                np.asarray(event.saddle_positions, dtype=float), 6
            ).tolist(),
        }
        for event in pd.read_pickle(table).itertuples()
    ]
    return sorted(saddles, key=lambda item: item["idx_ref"])


def saddle_pairing_problem(x: np.ndarray, y: np.ndarray) -> str | None:
    """Say why the rows of saddle ``x`` cannot be paired with recorded saddle ``y``.

    The rows of a catalogued saddle need not come in the same order on every
    machine, so each row of ``x`` is paired with one row of ``y``. A row may pair
    with a recorded row when no coordinate differs by more than SADDLE_TOLERANCE
    plus 5e-7 A, the rounding of the record. The saddle passes only if exactly one
    one-to-one pairing of all rows exists: none means an atom moved or the set
    differs, more than one is reported as ambiguous rather than guessed.

    Only coordinates are compared. A species swap between atoms at the same
    positions, or a different moving atom, is not seen unless those labels are in
    the record; the fixtures checked this way are single-element.
    """
    bound = SADDLE_TOLERANCE + 5e-7
    near = np.max(np.abs(x[:, None, :] - y[None, :, :]), axis=2) <= bound

    def pairing() -> tuple | None:
        """Return a one-to-one pairing using only ``near`` pairs, else None."""
        rows, cols = linear_sum_assignment(~near)  # cost 0 on near pairs, else 1
        return tuple(cols) if near[rows, cols].all() else None

    found = pairing()
    if found is None:
        return f"no one-to-one pairing of saddle atoms within {SADDLE_TOLERANCE} A"
    # Another pairing must leave out at least one pair of the first: forbid each
    # pair of it in turn and look for a pairing without it.
    others = set()
    for i, j in enumerate(found):
        near[i, j] = False
        if (other := pairing()) is not None:
            others.add(other)
        near[i, j] = True
    if others:
        return (
            f"ambiguous saddle pairing, {len(others) + 1} or more one-to-one "
            f"pairings within {SADDLE_TOLERANCE} A"
        )
    return None


def saddle_problems(result: dict, expected: dict) -> list[str]:
    """List where a run's saddles and dimer searches differ from a recorded seed."""
    problems = []
    mine, theirs = result["catalogued_saddles"], expected["catalogued_saddles"]
    ids, recorded = [s["idx_ref"] for s in mine], [s["idx_ref"] for s in theirs]
    if ids != recorded:
        problems.append(f"catalogued reference events {ids}, recorded {recorded}")
    for a, b in zip(mine, theirs, strict=False):
        if a["idx_ref"] != b["idx_ref"]:
            continue
        if abs(a["barrier"] - b["barrier"]) > BARRIER_TOLERANCE:
            problems.append(
                f"reference event {a['idx_ref']}: barrier {a['barrier']}, "
                f"recorded {b['barrier']}"
            )
        x, y = np.asarray(a["saddle"]), np.asarray(b["saddle"])
        if x.shape != y.shape:
            problems.append(
                f"reference event {a['idx_ref']}: saddle of {len(x)} atoms, "
                f"recorded {len(y)}"
            )
        elif x.ndim == 2 and x.shape[1] == 3:
            if len(x) and (pairing := saddle_pairing_problem(x, y)):
                problems.append(f"reference event {a['idx_ref']}: {pairing}")
        # Not (n, 3) coordinates: compared row by row, as before pairing.
        elif (moved := float(np.max(np.abs(x - y)))) > SADDLE_TOLERANCE + 5e-7:
            problems.append(
                f"reference event {a['idx_ref']}: saddle moved {moved:.2g} A "
                f"(bound {SADDLE_TOLERANCE})"
            )
    mine, theirs = result["dimer_searches"], expected.get("dimer_searches", [])
    if len(mine) != len(theirs):
        problems.append(f"{len(mine)} dimer searches, recorded {len(theirs)}")
    for number, (a, b) in enumerate(zip(mine, theirs, strict=False), 1):
        calls, recorded_calls = a.get("force_calls"), b.get("force_calls")
        if finite(calls, recorded_calls) and abs(calls - recorded_calls) > max(
            1, SEARCH_CALLS_TOLERANCE * recorded_calls
        ):
            problems.append(
                f"dimer search {number}: {calls} force calls, recorded {recorded_calls}"
            )
        energy, recorded_energy = a.get("e_saddle"), b.get("e_saddle")
        if (
            abs(energy - recorded_energy) > BARRIER_TOLERANCE
            if finite(energy, recorded_energy)
            else (energy is None) != (recorded_energy is None)
        ):
            problems.append(
                f"dimer search {number}: saddle energy {energy}, "
                f"recorded {recorded_energy}"
            )
    return problems


def read_outputs(folder: Path, *, record_saddles: bool = False) -> dict:
    """Read the barriers, the step-1 state, the counts and the wall time of a run."""
    barriers: list[float] = []
    rows: list[str] = []
    first: list[str] = []
    steps_done = 0
    wall = 0.0
    out = folder / "pykmc.out"
    for line in out.read_text().splitlines() if out.is_file() else []:
        fields = line.split()
        if not fields or not fields[0].isdigit() or int(fields[0]) == 0:
            continue
        steps_done = int(fields[0])
        wall = float(fields[-2])
        if len(fields) == 14:
            barriers.append(float(fields[4]))
            # Step, dT, T, E, Ea, Ref, k_evt, k_tot, drmax, drtot, Nmoved
            rows.append(" ".join(fields[:11]))
            first = first or fields

    counts = dict.fromkeys(COUNT_KEYS, 0)
    force_calls = force_call_searches = 0
    dimer_searches = []
    refinements_run = None
    cache: dict = {}
    info = folder / "pykmc.info"
    for step in yaml.safe_load_all(info.read_text()) if info.is_file() else []:
        if not step:
            continue
        searches = step["reference_event_searches_info"]
        refinements = step["refinements_info"]
        counts["searches"] += searches["total_event_searches"]
        counts["search_successes"] += searches["n_successes"]
        counts["refinements"] += refinements["n_attempts"]
        # pyKMC writes "n_sucesses" here; accept the corrected spelling too.
        counts["refinement_successes"] += refinements.get(
            "n_sucesses", refinements.get("n_successes", 0)
        )
        if "n_run" in refinements:
            refinements_run = (refinements_run or 0) + refinements["n_run"]
        info_cache = step.get("event_cache_info")
        if info_cache is not None:
            if not cache:
                cache = dict.fromkeys(CACHE_KEYS, 0)
                cache.update(hits_after_step_1=0, worst_audit_error=None)
                cache["over_line"] = []
            for key in CACHE_KEYS:
                cache[key] += info_cache.get(key, 0)
            for key, count in info_cache.items():
                if key.startswith("failed_cached_") and count:
                    cache[key] = cache.get(key, 0) + count
            for key in ("purged_collateral", "purged_unattributed"):
                if key in info_cache:
                    cache[key] = cache.get(key, 0) + info_cache[key]
            if step["step"] > 1:
                cache["hits_after_step_1"] += info_cache.get("hits", 0)
            if "turned_hits" in info_cache:  # written with orientation = any only
                cache["turned_hits"] = (
                    cache.get("turned_hits", 0) + info_cache["turned_hits"]
                )
            if "entries_without_turns" in info_cache:  # orientation = any only
                cache["entries_without_turns"] = max(
                    cache.get("entries_without_turns", 0),
                    info_cache["entries_without_turns"],
                )
            cache["entries"] = info_cache.get("entries", 0)
            cache["largest_outside_displacement"] = max(
                cache.get("largest_outside_displacement", 0.0),
                info_cache.get("largest_outside_displacement", 0.0),
            )
            worst = info_cache.get("worst_audit_error")
            if worst is not None:
                cache["worst_audit_error"] = max(cache["worst_audit_error"] or 0, worst)
            if "hits_search" in info_cache:
                for key in SEARCH_KEYS:
                    if key in SEARCH_KEYS_WHEN_NONZERO and not info_cache.get(key):
                        continue
                    cache[key] = cache.get(key, 0) + info_cache.get(key, 0)
                for key, value in (
                    ("search_hits_by_step", info_cache["hits_search"]),
                    ("search_stored_by_step", info_cache["search_stored"]),
                    ("refinements_run_by_step", refinements.get("n_run")),
                ):
                    cache.setdefault(key, []).append(value)
                worst = info_cache.get("worst_search_audit_error")
                if worst is not None:
                    cache["worst_search_audit_error"] = max(
                        cache.get("worst_search_audit_error", 0), worst
                    )
            if "hits_reverse" in info_cache:
                for key in REVERSE_KEYS:
                    if key in REVERSE_KEYS_WHEN_NONZERO and not info_cache.get(key):
                        continue
                    cache[key] = cache.get(key, 0) + info_cache.get(key, 0)
                for key in REVERSE_SPLIT_KEYS:
                    if key in info_cache:
                        cache[key] = cache.get(key, 0) + info_cache[key]
                cache.setdefault("reverse_hits_by_step", []).append(
                    info_cache["hits_reverse"]
                )
                worst = info_cache.get("worst_reverse_audit_error")
                if worst is not None:
                    cache["worst_reverse_audit_error"] = max(
                        cache.get("worst_reverse_audit_error", 0), worst
                    )
            if "hits_reverse_hit" in info_cache:
                for key in REVERSE_HIT_KEYS:
                    if key in REVERSE_HIT_KEYS_WHEN_NONZERO and not info_cache.get(key):
                        continue
                    cache[key] = cache.get(key, 0) + info_cache.get(key, 0)
                cache.setdefault("reverse_hit_hits_by_step", []).append(
                    info_cache["hits_reverse_hit"]
                )
                worst = info_cache.get("worst_reverse_hit_audit_error")
                if worst is not None:
                    cache["worst_reverse_hit_audit_error"] = max(
                        cache.get("worst_reverse_hit_audit_error", 0), worst
                    )
            # [step, atom, reference event, |cached - refined| eV]
            cache["over_line"] += [
                [step["step"], *audit]
                for audit in info_cache.get("audit_errors", [])
                if audit[2] > AUDIT_LINE
            ]
        for record in step.get("reference_event_searches") or []:
            if "force_calls" in record:
                # Engine calls: a predicted force (py_artn_force_predictor) is not one.
                force_calls += record["force_calls"] - record.get(
                    "force_calls_predicted", 0
                )
                force_call_searches += 1
                if record_saddles and record.get("backend") == "dimer":
                    dimer_searches.append(
                        {
                            key: record.get(key)
                            for key in ("seed", "e_saddle", "force_calls")
                        }
                    )

    counters = run_counters(
        first, (force_calls, force_call_searches), counts, refinements_run, cache
    )
    if recycled := recycled_rows(folder):
        counters["recycled_rows"] = recycled
    result = {
        "steps_done": steps_done,
        "first_barrier": round(barriers[0], 4) if barriers else None,
        "barriers": [round(b, 4) for b in barriers],
        **counts,
        "counters": counters,
        "force_calls": force_calls,
        "rows": rows,
        "wall_seconds": round(wall, 1),
        "cache": cache,
    }
    if record_saddles:
        result["dimer_searches"] = dimer_searches
        result["catalogued_saddles"] = catalogued_saddles(folder)
    return result


def run_counters(
    first: list[str],
    calls: tuple[int, int],
    counts: dict,
    refinements_run: int | None,
    cache: dict,
) -> dict:
    """Return a run's counters; ``calls`` is (force calls, searches that gave them)."""
    force_calls, searches = calls
    counters = {}
    if first:
        counters["energy_1"] = float(first[3])
        counters["k_ratio_1"] = round(float(first[7]) / float(first[6]), 6)
        counters["nmoved_1"] = int(first[10])
        counters["drmax_1"] = float(first[8])
    if searches:
        counters["force_calls_per_search"] = round(force_calls / searches, 2)
    counters["refinement_attempts"] = counts["refinements"]
    if refinements_run is not None:
        counters["refinements_run"] = refinements_run
    if cache:
        counters["cache_hits"] = cache["hits"]
        counters["cache_misses"] = cache["misses"]
        if cache.get("worst_audit_error") is not None:
            counters["cache_worst_audit_error"] = round(cache["worst_audit_error"], 7)
    return counters


def recycled_rows(folder: Path) -> int:
    """Return how many ``pykmc.events`` rows, over the steps, are marked ``RT``."""
    path = folder / "pykmc.events"
    lines = path.read_text().splitlines() if path.is_file() else []
    return sum(1 for line in lines if line.split()[-1:] == ["RT"])


def read_selections(folder: Path) -> list[dict]:
    """Return each step's selected ``{"step", "atom", "ref"}`` from ``pykmc.events``."""
    path = folder / "pykmc.events"
    selections: list[dict] = []
    step = selected = None
    for line in path.read_text().splitlines() if path.is_file() else []:
        fields = line.split()
        if line.startswith("#Step:"):
            step, selected = int(fields[1]), None
        # Not the basin exit table: in a basin step the hop is the event selected
        # before the basin, while pykmc.out's Ref is the basin exit's.
        elif "Applicable Events (Selected=" in line:
            selected = line.split("Selected=")[1].split(")")[0]
        elif selected is not None and fields and fields[0] == selected:
            atom, ref = int(fields[2]), int(fields[3])
            selections.append({"step": step, "atom": atom, "ref": ref})
            selected = None
    return selections


def row_field(fields: list[str], index: int, kind: type) -> float | int | None:
    """Return a step row's field as ``kind``, None if absent or not finite."""
    try:
        value = kind(fields[index])
    except (IndexError, ValueError):
        return None
    return value if math.isfinite(value) else None


def event_trace(rows: list[str], selections: list[dict] | None) -> list[dict]:
    """Return each step's hop, time draw and state; a value not read is None.

    ``draw`` is ``dT * k_tot`` (s times ps-1, times 1e12), the ``-ln(1 - u)`` of the
    step's time draw ``u``.
    """
    selected = {item["step"]: item for item in selections or []}
    trace = []
    for row in rows:
        fields = row.split()
        step = row_field(fields, 0, int)
        found = selected.get(step, {})
        dt, k_tot = row_field(fields, 1, float), row_field(fields, 7, float)
        draw = dt * 1e12 * k_tot if finite(dt, k_tot) else None
        trace.append(
            {
                "step": step,
                "ref": row_field(fields, 5, int),
                "nmoved": row_field(fields, 10, int),
                "draw": draw if finite(draw) else None,  # inf if it overflows
                "energy": row_field(fields, 3, float),
                "ea": row_field(fields, 4, float),
                "drmax": row_field(fields, 8, float),
                "drtot": row_field(fields, 9, float),
                "atom": found.get("atom"),
                "event": found.get("ref"),
            }
        )
    return trace


def compare_events(trace: list[dict], other: list[dict]) -> tuple[list[str], list[str]]:
    """Return (differences, gaps) between two runs' step traces, paired in order."""
    if not trace or not other:
        return [], ["no step rows to compare the events of"]
    problems, gaps = [], set()
    if len(trace) != len(other):
        problems.append(f"{len(trace)} steps, {len(other)} in the other run")
    for number, (mine, theirs) in enumerate(zip(trace, other, strict=False), 1):
        step = number if mine["step"] is None else mine["step"]
        for key in ("step", "ref", "nmoved", "atom", "event", "draw", *EVENT_BOUNDS):
            a, b = mine[key], theirs[key]
            if a is None or b is None:
                where = "pykmc.events" if key in ("atom", "event") else "pykmc.out"
                gaps.add(f"{key}: not read from both runs ({where})")
            elif key == "draw":
                if abs(a - b) > DRAW_TOLERANCE * max(abs(a), abs(b)):
                    problems.append(f"step {step}: time draw dT*k_tot {a:.7g}, {b:.7g}")
            elif key in EVENT_BOUNDS:
                bound, unit = EVENT_BOUNDS[key]
                if abs(a - b) > bound + unit / 2:
                    problems.append(f"step {step}: {key} {a}, {b} (bound {bound})")
            elif a != b:
                problems.append(f"step {step}: {key} {a}, {b}")
    return problems, sorted(gaps)


def lowest_allowed(successes: int, total: int, new_total: int) -> int:
    """Return the lowest success count within ``SIGMAS`` sigmas of the baseline."""
    # Smoothed, so that a baseline of 38 of 38 does not make one failure an error.
    rate = (successes + 1) / (total + 2)
    spread = math.sqrt(new_total * rate * (1 - rate))
    return max(0, math.ceil(new_total * rate - SIGMAS * spread))


def finite(*values: float | None) -> bool:
    """Whether every value is a finite number (None is not)."""
    return all(v is not None and math.isfinite(v) for v in values)


def floor_of(name: str, centre: float) -> float:
    """Return a counter's floor at ``centre`` in its own units (0.0 if it has none)."""
    floor = COUNTERS.get(name, ("spread", 0.0))[1]
    if isinstance(floor, tuple):
        fraction, least = floor
        return max(least, fraction * abs(centre))
    return floor


def coverage_gaps(expected: dict) -> list[str]:
    """List the ``CORE_COUNTERS`` an entry holds no value for: missing coverage."""
    if not expected:
        return ["the entry has no counters: " + ", ".join(CORE_COUNTERS) + " unchecked"]
    absent = [name for name in CORE_COUNTERS if name not in expected]
    return [f"core counter(s) {', '.join(absent)}: no baseline value"] if absent else []


def unbaselined(counters: dict, expected: dict) -> list[str]:
    """List the non-core counters a run has and its entry lacks: a note, not gated."""
    absent = [
        name
        for name in COUNTERS
        if name in counters and name not in expected and name not in CORE_COUNTERS
    ]
    if not absent:
        return []
    return [f"{', '.join(absent)}: measured, no baseline value (not gated)"]


def invariants_only(name: str) -> bool:
    """Whether variant ``name`` is gated on its invariants (``"gate": "invariants"``).

    Such an entry is recorded and checked on a clean run and its frozen atoms
    alone: its first barrier and counters are stored, never compared, and its
    seeds need no majority on the first barrier.
    """
    return load_variants().get(name, {}).get("gate") == "invariants"


def ran_problems(result: dict) -> list[str]:
    """List the searches or engine refinements an invariant-gated run did not run.

    Required of every run, whatever its baseline holds, so that no recording
    can waive them. A refinement counts when the engine ran it
    (``refinements_run``, pykmc.info ``n_run``), not when it was attempted:
    a reference event above the cut is attempted with its reference values.
    """
    problems = [] if result["searches"] else ["no event searches ran"]
    run = result["counters"].get("refinements_run")
    if run is None:
        problems.append("refinements run: not read from the run (pykmc.info n_run)")
    elif not run:
        problems.append("no refinement reached the engine")
    return problems


def step_problems(rows: list[str], steps: int) -> list[str]:
    """List the problem if ``rows`` are not the step rows 1 to ``steps``, once each, in order.

    ``run_example`` reads the last step number only; an invariant-gated run,
    and its stored record, must hold every step it ran.
    """
    numbers, broken = [], []
    for row in rows:
        fields = row.split()
        numbers.append(int(fields[0]) if fields and fields[0].isdigit() else -1)
        try:
            values = [float(v) for v in fields[1:]]
        except ValueError:
            values = []
        # Step, dT, T, E, Ea, Ref, k_evt, k_tot, drmax, drtot, Nmoved
        if len(fields) != 11 or len(values) != 10 or not finite(*values):
            broken.append(fields[0] if fields else "?")
    problems = []
    if numbers != list(range(1, steps + 1)):
        found = ", ".join(map(str, numbers)) or "none"
        problems.append(f"steps {found} in pykmc.out, 1 to {steps} expected")
    if broken:
        problems.append(
            f"step row(s) {', '.join(broken)}: not 11 fields of finite values"
        )
    return problems


def invariant_problems(result: dict) -> list[str]:
    """List what an invariant-gated run breaks besides ``run_example``'s problems.

    Every step must have its row, once and in order; the frozen atoms must have
    been measured (``run_example`` fails a move over ``FROZEN_TOLERANCE``); and
    searches and engine refinements must have run.
    """
    problems = step_problems(result["rows"], result["steps"])
    if not finite(result["first_barrier"]):
        problems.append(f"first barrier {result['first_barrier']}: not finite")
    step_one = [result["counters"].get(n) for n in ("energy_1", "k_ratio_1")]
    if not finite(*(v for v in step_one if v is not None)):
        problems.append(f"step-1 energy or k ratio {step_one}: not finite")
    moved = result.get("frozen_displacement")
    if moved is None:
        problems.append("frozen atoms: not measured, the invariant gate needs them")
    elif not finite(moved):
        problems.append(f"frozen atoms: move {moved} not finite")
    return problems + ran_problems(result)


def compare(result: dict, baseline: dict, invariants: bool = False) -> list[str]:
    """List what a run did worse than its baseline entry.

    With ``invariants``, only :func:`invariant_problems`: no barrier or counter.
    """
    if invariants:
        return invariant_problems(result)
    return barrier_problems(result, baseline) + counter_problems(result, baseline)


def barrier_problems(result: dict, baseline: dict) -> list[str]:
    """List the first barrier if it is further than ``BARRIER_TOLERANCE`` off."""
    barrier, expected = result["first_barrier"], baseline["first_barrier"]
    if not finite(barrier, expected) or abs(barrier - expected) > BARRIER_TOLERANCE:
        return [f"first barrier {barrier} eV, baseline {expected} eV"]
    return []


def counter_problems(result: dict, baseline: dict) -> list[str]:
    """List the success counts and counters outside what the baseline allows."""
    problems = []
    for kind, total_key, ok_key in (
        ("event searches", "searches", "search_successes"),
        ("refinements", "refinements", "refinement_successes"),
    ):
        total, ok = result[total_key], result[ok_key]
        if baseline[total_key] and not total:
            problems.append(f"no {kind} ran")
            continue
        floor = lowest_allowed(baseline[ok_key], baseline[total_key], total)
        if ok < floor:
            problems.append(
                f"{kind}: {ok} of {total} succeeded, baseline "
                f"{baseline[ok_key]} of {baseline[total_key]}, lowest allowed {floor}"
            )
    problems += compare_counters(result["counters"], baseline.get("counters", {}))
    return problems


def compare_counters(counters: dict, expected: dict) -> list[str]:
    """List the counters outside max(stored tolerance, floor) of their baseline."""
    problems = []
    for name, entry in expected.items():
        value = counters.get(name)
        allowed = max(entry["tolerance"], floor_of(name, entry["value"]))
        if value is None:
            problems.append(f"{name}: not read from the run")
        elif not finite(value, entry["value"], entry["tolerance"]):
            problems.append(f"{name}: {value}, baseline {entry['value']}: not finite")
        elif abs(value - entry["value"]) > allowed + 1e-9:
            problems.append(
                f"{name}: {value}, baseline {entry['value']} "
                f"± {round(allowed, 6)} (from {entry['runs']} runs)"
            )
    return problems


#: Widest ``places`` :func:`ceil_places` takes: past any float's decimal digits.
MAX_PLACES = 400
#: Largest integer counter :func:`measure_tolerances` takes: every int up to it
#: is a float exactly.
MAX_EXACT_INT = 2**53


def ceil_places(value: float | Fraction, places: int = 6) -> float:
    """Round ``value`` up (towards +inf) to ``places`` decimals, as its repr reads.

    An int or a Fraction is taken exactly; one no float holds gives the float above.
    Raises ValueError on a non-finite value, ``places`` past ``MAX_PLACES`` either
    way, or a result that overflows a float.
    """
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"cannot round a non-finite tolerance: {value!r}")
    if not -MAX_PLACES <= places <= MAX_PLACES:
        raise ValueError(f"places = {places}: must be within +/-{MAX_PLACES}")
    # A tolerance rounded down can fail the runs it was measured on: a 1.2e-6 eV
    # spread must give 2e-6. On the shortest decimal repr a float already on the
    # grid stays there; scaled in binary it does not (0.000123 * 1e6 is
    # 123.00000000000001, whose ceiling is 124).
    if isinstance(value, float):
        exact = Decimal(repr(value))
        with localcontext() as context:
            context.prec = max(context.prec, exact.adjusted() + places + 2)
            step = Decimal(1).scaleb(-places)
            rounded = float(exact.quantize(step, rounding=ROUND_CEILING))
    else:
        steps = math.ceil(Fraction(value) * Fraction(10) ** places)
        rounded = float(Decimal(f"{steps}E{-places}"))  # exact, then nearest float
    if rounded < value:  # a value between two floats: take the one above
        rounded = math.nextafter(rounded, math.inf)
    if not math.isfinite(rounded):
        raise ValueError(f"{value!r} rounded up at {places} places overflows a float")
    return rounded


def median(values: list) -> float:
    """Return ``statistics.median(values)``; the middle pair's mean cannot overflow."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    low, high = ordered[middle - 1], ordered[middle]
    total = low + high
    if isinstance(total, int) or math.isfinite(total):
        return total / 2
    # Two finite floats near 1e308 overflow when added: halve them first.
    return low / 2 + high / 2


def measure_tolerances(results: list[dict]) -> dict:
    """Return each counter's median and tolerance, measured on ``results``.

    Raises ValueError on a non-finite counter, an integer one above 2**53, or a
    tolerance that overflows a float.
    """
    # Before the medians, which would overflow on an int past the float
    # range, and before dropping a counter some runs lack, so such a pool
    # still refuses a non-finite value. The int check first: math.isfinite
    # raises OverflowError on an int past the float range (10**400).
    for name in COUNTERS:
        values = [r["counters"][name] for r in results if name in r["counters"]]
        if any(isinstance(v, int) and abs(v) > MAX_EXACT_INT for v in values):
            raise ValueError(
                f"{name}: an integer counter above 2**53, which compare_counters' "
                f"float arithmetic cannot hold exactly: {values}"
            )
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"{name}: non-finite value among the runs: {values}")
    measured = {}
    for name, (rule, _) in COUNTERS.items():
        values = [r["counters"][name] for r in results if name in r["counters"]]
        if not values or len(values) < len(results):
            continue
        # The floor at the raw median; the deviations from the stored centre.
        precision = floor_of(name, median(values))
        centre = round(median(values), 7)
        # An int counter's deviation exactly (one above 2**53 loses units as a
        # float); a float's as a float, whose repr ceil_places rounds on.
        spread = max(
            abs(v - centre)
            if isinstance(v, float)
            else abs(Fraction(v) - Fraction(centre))
            for v in values
        )
        if rule == "sigma" and len(values) > 1:
            spread = max(spread, SIGMAS * statistics.stdev(values))
        entry = {
            "value": centre,
            "tolerance": ceil_places(max(spread, precision)),
            "runs": len(values),
        }
        # Rounded up, the tolerance can still fail a run in compare_counters' own
        # float arithmetic: widen it one float step at a time until all pass.
        while any(compare_counters({name: v}, {name: entry}) for v in values):
            entry["tolerance"] = math.nextafter(entry["tolerance"], math.inf)
            if not math.isfinite(entry["tolerance"]):
                raise ValueError(f"{name}: the tolerance overflows a float: {values}")
        measured[name] = entry
    return measured


def summary(result: dict) -> str:
    """Describe a run in one line."""
    return (
        f"barrier {result['first_barrier']} eV, "
        f"searches {result['search_successes']}/{result['searches']}, "
        f"refinements {result['refinement_successes']}/{result['refinements']}, "
        f"{result['wall_seconds']} s"
        + (f", seed {result['seed']}" if result.get("seed") is not None else "")
        + (
            f", frozen atoms moved {result['frozen_displacement']:.3g} A"
            if result.get("frozen_displacement") is not None
            else ""
        )
        + (cache_summary(result) if result.get("cache") else "")
    )


def cache_summary(result: dict) -> str:
    """Describe a run's event cache counts."""
    cache = result["cache"]
    worst = cache["worst_audit_error"]
    failures_by_source = ", ".join(
        f"{key.removeprefix('failed_cached_')} {cache[key]}"
        for key in sorted(cache)
        if key.startswith("failed_cached_") and cache[key]
    )
    text = (
        f", cache hits {cache['hits']} ({cache['hits_after_step_1']} after step 1"
        + (f", {cache['turned_hits']} turned" if "turned_hits" in cache else "")
        + f"), misses {cache['misses']}, refinements run "
        f"{result['counters'].get('refinements_run')}, stored {cache['stored']} "
        f"({cache['stored_outer_dropped']} left out atoms beyond the radius, "
        f"largest {cache['largest_outside_displacement']} A), "
        f"not stored (outside/duplicate/full) {cache['not_stored_outside']}/"
        f"{cache['not_stored_duplicate']}/{cache['not_stored_full']}, "
        f"failed cached {cache['failed_cached']}"
        + (f" ({failures_by_source})" if failures_by_source else "")
        + f", purged {cache['purged']}"
    )
    if "purged_collateral" in cache:
        text += f", known collateral entries {cache['purged_collateral']}"
    if "purged_unattributed" in cache:
        text += (
            f", entries purged with unknown serving ID {cache['purged_unattributed']}"
        )
    if "entries_without_turns" in cache:
        text += f", entries without turns {cache['entries_without_turns']} at most"
    if cache["audited"] or cache["audit_failed"]:
        text += f", audited {cache['audited']} (failed {cache['audit_failed']})"
        if worst is not None:
            text += f", worst {1000 * worst:.3f} meV"
        for step, atom, reference, error in cache["over_line"]:
            text += (
                f"\n    over {1000 * AUDIT_LINE} meV: step {step}, atom {atom}, "
                f"reference event {reference}, {1000 * error:.3f} meV"
            )
    if "hits_search" in cache:
        text += (
            f"\n    search entries: hits {cache['hits_search']} (by step "
            f"{cache['search_hits_by_step']}), stored {cache['search_stored']} (by "
            f"step {cache['search_stored_by_step']}; "
            f"{cache['search_stored_outer_dropped']} left out atoms beyond the "
            f"radius), refinements run by step {cache['refinements_run_by_step']}, "
            "not stored (other centre/no move/other minimum/barrier/unmatched/outside/"
            "duplicate/full) "
            f"{cache['search_not_stored_centre']}/"
            f"{cache['search_not_stored_null']}/"
            f"{cache['search_not_stored_minimum']}/"
            f"{cache['search_not_stored_energy']}/"
            f"{cache['search_not_stored_unmatched']}/"
            f"{cache['search_not_stored_outside']}/"
            f"{cache['search_not_stored_duplicate']}/"
            f"{cache['search_not_stored_full']}"
        )
        if "search_not_stored_not_finite" in cache:
            text += f", not finite {cache['search_not_stored_not_finite']}"
        if "worst_search_audit_error" in cache:
            text += (
                ", worst audited search hit "
                f"{1000 * cache['worst_search_audit_error']:.4f} meV"
            )
    if "hits_reverse" in cache:
        refused_rows = str(cache["reverse_not_stored_unrefined"])
        row_kinds = "not refined nor a stored hit"
        if all(key in cache for key in REVERSE_SPLIT_KEYS):
            row_kinds = "unrefined/cache hit/recycled"
            refused_rows += "/" + "/".join(
                str(cache[key]) for key in REVERSE_SPLIT_KEYS
            )
        text += (
            f"\n    reverse entries: hits {cache['hits_reverse']} (by step "
            f"{cache['reverse_hits_by_step']}), stored {cache['reverse_stored']} "
            f"({cache['reverse_stored_outer_dropped']} left out atoms beyond the "
            "radius), not stored (no backward row/no match/ambiguous/barrier/"
            f"{row_kinds}/basin/outside/duplicate/full) "
            f"{cache['reverse_not_stored_no_row']}/"
            f"{cache['reverse_not_stored_no_match']}/"
            f"{cache['reverse_not_stored_ambiguous']}/"
            f"{cache['reverse_not_stored_energy']}/"
            f"{refused_rows}/"
            f"{cache['reverse_not_stored_basin']}/"
            f"{cache['reverse_not_stored_outside']}/"
            f"{cache['reverse_not_stored_duplicate']}/"
            f"{cache['reverse_not_stored_full']}"
        )
        if "reverse_not_stored_not_finite" in cache:
            text += f", not finite {cache['reverse_not_stored_not_finite']}"
        if "worst_reverse_audit_error" in cache:
            text += (
                ", worst audited reverse hit "
                f"{1000 * cache['worst_reverse_audit_error']:.4f} meV"
            )
    if "hits_reverse_hit" in cache:
        text += (
            f"\n    reverses of executed hits: hits {cache['hits_reverse_hit']} (by "
            f"step {cache['reverse_hit_hits_by_step']}), stored "
            f"{cache['reverse_hit_stored']} "
            f"({cache['reverse_hit_stored_outer_dropped']} left out atoms beyond the "
            "radius), not stored (outside/duplicate/full) "
            f"{cache['reverse_hit_not_stored_outside']}/"
            f"{cache['reverse_hit_not_stored_duplicate']}/"
            f"{cache['reverse_hit_not_stored_full']}"
        )
        if "reverse_hit_not_stored_not_finite" in cache:
            text += f", not finite {cache['reverse_hit_not_stored_not_finite']}"
        if "worst_reverse_hit_audit_error" in cache:
            text += (
                ", worst audited hit on such an entry "
                f"{1000 * cache['worst_reverse_hit_audit_error']:.4f} meV"
            )
    return text


def pool(steps: int, results: list[dict], every_run: bool = False) -> dict:
    """Pool runs of one example into a baseline entry, or ``{"problems": [...]}``.

    The entry keeps ``pairwise_majority``'s runs, or with ``every_run`` (an
    invariant-gated entry) all of them, and the first kept run's barrier.
    """
    kept = list(results) if every_run else pairwise_majority(results)
    barriers = [r["first_barrier"] for r in results]
    if kept is None:
        return {
            "problems": [
                "the runs disagree on the first barrier: no unique majority of "
                f"runs within {BARRIER_TOLERANCE} eV of each other: {barriers} eV; "
                "entry not written"
            ]
        }
    if len(kept) < len(results):
        print(f"    left out {len(results) - len(kept)} run(s): barriers {barriers}")
    entry = {
        "steps": steps,
        "runs": len(kept),
        "first_barrier": kept[0]["first_barrier"],
    }
    entry.update({key: sum(r[key] for r in kept) for key in COUNT_KEYS})
    entry["counters"] = measure_tolerances(kept)
    core, partial = dropped_counters(kept)
    if core:
        return {
            "problems": [
                f"core counter(s) {', '.join(core)} missing from some retained "
                "runs: entry not written"
            ]
        }
    for name in partial:
        print(f"    WARNING: {name} is missing from some retained runs: left out")
    entry["wall_seconds"] = round(sum(r["wall_seconds"] for r in kept) / len(kept), 1)
    entry["observations"] = observations(results, kept)
    return entry


def dropped_counters(kept: list[dict]) -> tuple[list[str], list[str]]:
    """Return (core counters a kept run lacks, non-core ones some kept runs lack)."""
    present = [set(r["counters"]) for r in kept]
    core = [n for n in CORE_COUNTERS if not all(n in p for p in present)]
    partial = [
        n
        for n in COUNTERS
        if n not in CORE_COUNTERS
        and any(n in p for p in present)
        and not all(n in p for p in present)
    ]
    return core, partial


def pairwise_majority(results: list[dict]) -> list[dict] | None:
    """Return the runs that agree pairwise on the first barrier, in recording order.

    The largest set whose barriers are all within ``BARRIER_TOLERANCE`` of each other,
    holding more than half the runs; None on a tie of largest sets or no majority.
    """
    barriers = [r["first_barrier"] for r in results]
    # The float test of every barrier check, abs(a - b) <= BARRIER_TOLERANCE:
    # b - low within it, not b <= low + BARRIER_TOLERANCE, which keeps 0.505
    # with 0.5 although abs(0.505 - 0.5) exceeds 0.005 in floats.
    windows = {
        frozenset(
            i
            for i, b in enumerate(barriers)
            if low <= b and b - low <= BARRIER_TOLERANCE
        )
        for low in barriers
    }
    size = max(len(w) for w in windows)
    largest = [w for w in windows if len(w) == size]
    if len(largest) > 1 or 2 * size <= len(results):
        return None
    return [r for i, r in enumerate(results) if i in largest[0]]


def observations(results: list[dict], kept: list[dict]) -> list[dict]:
    """Describe each pooled run: seed, first barrier, ranks, platform, kept or not."""
    return [
        {
            "seed": r.get("seed"),
            "first_barrier": r["first_barrier"],
            "ranks": r.get("ranks"),
            "platform": r.get("platform"),
            "kept": any(r is k for k in kept),
        }
        for r in results
    ]


def seed_schedule(seeds: list[int], runs: int) -> list[int]:
    """Keep distinct seeds in declared order, adding unused seeds up to ``runs``."""
    schedule = list(dict.fromkeys(seeds))
    candidate = 1
    while len(schedule) < runs:
        if candidate not in schedule:
            schedule.append(candidate)
        candidate += 1
    return schedule


def needs_third_run(results: list[dict], runs: int) -> bool:
    """Whether an N=2 update's two runs disagree on the first barrier."""
    if runs != 2 or len(results) != 2:
        return False
    first, second = (r["first_barrier"] for r in results)
    return abs(first - second) > BARRIER_TOLERANCE


def without_majority(entry: dict, results: list[dict], extra: bool) -> dict:
    """Name all three barriers if the extra run left no majority, else return entry."""
    if not extra or "problems" not in entry or "observations" in entry:
        return entry
    if not entry["problems"][0].startswith("the runs disagree"):
        return entry
    barriers = [r["first_barrier"] for r in results]
    return {
        "problems": [
            f"no first barrier has a majority of the three runs: {barriers} eV; "
            "a fourth and fifth independent run and a review are needed, "
            "entry not written"
        ]
    }


def retained_problems(entry: dict, runs: int) -> list[str]:
    """List why a pooled entry keeps too few runs to be written."""
    if "problems" in entry or entry["runs"] >= runs:
        return []
    rejected = [o for o in entry["observations"] if not o["kept"]]
    return [
        f"only {entry['runs']} run(s) agree on the first barrier, {runs} needed; "
        f"left out: {[(o['seed'], o['first_barrier']) for o in rejected]}. "
        "Review the runs before writing the entry."
    ]


def baseline_entry(
    name: str, steps: int, scratch: Path, args: argparse.Namespace
) -> dict:
    """Run an example ``args.runs`` times and pool the runs into a baseline entry."""
    results = []
    for number in range(1, args.runs + 1):
        folder = scratch / f"{name}_{number}"
        result = run_example(name, steps, folder, args)
        print(f"{name}, run {number}: {summary(result)}")
        if result["problems"]:
            return {"problems": result["problems"]}
        if invariants_only(name) and invariant_problems(result):
            return {"problems": invariant_problems(result)}
        results.append(result)
    extra = not invariants_only(name) and needs_third_run(results, args.runs)
    if extra:
        barriers = [r["first_barrier"] for r in results]
        print(f"    the two runs disagree on the first barrier {barriers}: run 3 added")
        result = run_example(name, steps, scratch / f"{name}_3", args)
        print(f"{name}, run 3: {summary(result)}")
        if result["problems"]:
            return {"problems": result["problems"]}
        results.append(result)
    entry = pool(steps, results, every_run=invariants_only(name))
    return without_majority(entry, results, extra)


def seeded_entry(
    name: str, seeds: list[int], steps: int, scratch: Path, args: argparse.Namespace
) -> dict:
    """Run each scheduled seed once and pool the results."""
    results, seeded, extra = [], {}, False
    invariants = invariants_only(name)
    schedule = seed_schedule(seeds, args.runs)
    while len(results) < len(schedule):
        seed = schedule[len(results)]
        folder = scratch / f"{name}_seed{seed}_1"
        result = run_example(name, steps, folder, args, seed)
        print(f"{name}: {summary(result)}")
        if result["problems"]:
            return {"problems": result["problems"]}
        if invariants and invariant_problems(result):
            return {"problems": invariant_problems(result)}
        seeded[str(seed)] = {
            "first_barrier": result["first_barrier"],
            "record": record(result),
        }
        if invariants:
            # The invariants the entry is gated on, as measured, for --dry-check
            seeded[str(seed)]["record"].update(
                frozen_displacement=result["frozen_displacement"],
                refinements_run=result["counters"]["refinements_run"],
            )
        results.append(result)
        if (
            not invariants
            and len(results) == len(schedule)
            and needs_third_run(results, args.runs)
        ):
            extra = True
            schedule = seed_schedule(schedule, 3)
            barriers = [r["first_barrier"] for r in results]
            print(
                f"    seeds {schedule[:2]} disagree on the first barrier {barriers}: "
                f"seed {schedule[2]} added"
            )
    entry = without_majority(pool(steps, results, invariants), results, extra)
    if "problems" in entry:
        return entry
    # One source for both: a seed is kept iff its run is in the pooled set.
    for item, seen in zip(seeded.values(), entry["observations"], strict=True):
        item["kept"] = seen["kept"]
    entry["platform"] = results[0]["platform"]
    entry["seeds"] = seeded
    return entry


def check_seeded(
    name: str, baseline: dict, scratch: Path, args: argparse.Namespace
) -> tuple[bool, bool]:
    """Run and judge the first kept seed; return (failed, differs from baseline)."""
    kept = {seed: item for seed, item in baseline["seeds"].items() if item["kept"]}
    if not kept:
        gap = "no kept seed to run: every recorded seed was left out"
        report(name, [], [gap])
        args.missing.append(f"{name}: {gap}")
        return False, False
    seed = next(iter(kept))
    steps = baseline["steps"]
    folder = scratch / f"{name}_seed{seed}"
    result = run_example(name, steps, folder, args, int(seed))
    args.seeded_runs[(name, int(seed), steps)] = result
    invariants = invariants_only(name)
    problems = result["problems"] or compare(result, baseline, invariants)
    expected = baseline.get("counters", {})
    # An invariant-gated entry judges no counter, so none is missing coverage.
    gaps = [] if result["problems"] or invariants else coverage_gaps(expected)
    notes = unbaselined(result["counters"], expected)
    same = load_variants().get(name, {}).get("require", {}).get("same_events")
    if same and not result["problems"]:
        more, missing = same_events(name, same, result, scratch, args)
        problems, gaps = problems + more, gaps + missing
    if "catalogued_saddles" in result and not result["problems"]:
        recorded = kept[seed].get("record", {})
        if "catalogued_saddles" in recorded:
            problems = problems + saddle_problems(result, recorded)
        else:
            gaps = gaps + ["catalogued saddles: the recorded seed has none"]
    report(name, problems, gaps, notes, summary(result))
    args.missing += [f"{name}: {gap}" for gap in gaps]
    print(f"    {provenance(result, baseline, kept[seed], seed)}")
    return bool(problems), bool(problems) and not result["problems"]


def report(
    name: str,
    problems: list[str],
    gaps: list[str],
    notes: list[str] = (),
    about: str | None = None,
) -> None:
    """Print a check's verdict, ``(about)`` if given, its problems, gaps and notes."""
    verdict = "FAILED" if problems else "MISSING COVERAGE" if gaps else "ok"
    print(f"{name}: {verdict}" + ("" if about is None else f" ({about})"))
    for line in problems:
        print(f"    {line}")
    for gap in gaps:
        print(f"    missing coverage: {gap}")
    for note in notes:
        print(f"    note: {note}")


def provenance(result: dict, baseline: dict, item: dict, seed: str) -> str:
    """Describe, for information only, how a seeded run relates to its recording."""
    platform_note = (
        "same platform as the recording"
        if result["platform"] == baseline.get("platform")
        else f"platform {result['platform']}, recorded on {baseline.get('platform')}"
    )
    record_note = "; no stored record" if item.get("record") is None else ""
    return f"seed {seed}: {platform_note}{record_note}"


def same_events(
    name: str, spec: dict, result: dict, scratch: Path, args: argparse.Namespace
) -> tuple[list[str], list[str]]:
    """Return (differences, gaps) against ``spec["entry"]`` run at this seed.

    The other run is reused from this invocation if it exists; one that failed is
    missing coverage, not a pass.
    """
    other, seed, steps = spec["entry"], result["seed"], result["steps"]
    sibling = args.seeded_runs.get((other, seed, steps))
    if sibling is None:
        print(f"    running {other}, seed {seed}, to compare the events with")
        folder = scratch / f"{other}_seed{seed}_for_{name}"
        sibling = run_example(other, steps, folder, args, seed)
        args.seeded_runs[(other, seed, steps)] = sibling
    where = f"{other}, seed {seed}"
    if sibling["problems"]:
        return [], [f"same events as {where}: its run failed: {sibling['problems']}"]
    problems, gaps = compare_events(
        event_trace(result["rows"], result.get("selections")),
        event_trace(sibling["rows"], sibling.get("selections")),
    )
    return (
        [f"same events as {where}: {line}" for line in problems],
        [f"same events as {where}: {line}" for line in gaps],
    )


def check(
    name: str, baseline: dict, scratch: Path, args: argparse.Namespace
) -> tuple[bool, bool]:
    """Run an example against its baseline; return (failed, differs from baseline).

    A bad comparison or a no-events stop is run once more; a crash is not.
    """
    if "seeds" in baseline:
        return check_seeded(name, baseline, scratch, args)
    for again in ("", "_again"):
        folder = scratch / (name + again)
        result = run_example(name, baseline["steps"], folder, args)
        crashed = bool(result["problems"]) and not result.get("no_events")
        invariants = invariants_only(name)
        problems = result["problems"] or compare(result, baseline, invariants)
        expected = baseline.get("counters", {})
        gaps = [] if result["problems"] or invariants else coverage_gaps(expected)
        notes = unbaselined(result["counters"], expected)
        report(name, problems, gaps, notes, summary(result))
        if not problems or crashed or again:
            break
        print("    searches are random: running it a second time")
    args.missing += [f"{name}: {gap}" for gap in gaps]
    return bool(problems), bool(problems) and not crashed


def smoke_check(
    name: str, baseline: dict, scratch: Path, args: argparse.Namespace
) -> tuple[bool, bool]:
    """Run an entry under the smoke verdict; return (failed, False).

    A run whose first event was not found runs once more, with the next kept seed.
    """
    seeds = [int(s) for s, item in baseline.get("seeds", {}).items() if item["kept"]]
    if "seeds" in baseline and not seeds:
        gap = "no kept seed to run: every recorded seed was left out"
        report(name, [], [gap])
        args.missing.append(f"{name}: {gap}")
        return False, False
    tries = (seeds * 2)[:2] if seeds else [None, None]
    for again, seed in enumerate(tries):
        label = name + ("" if seed is None else f"_seed{seed}") + ("_again" * again)
        result = run_example(name, baseline["steps"], scratch / label, args, seed)
        barrier = (
            []
            if result["problems"] or invariants_only(name)
            else barrier_problems(result, baseline)
        )
        problems = result["problems"] or barrier
        if invariants_only(name) and not problems:
            # The smoke verdict keeps the gated entry's invariants.
            problems = invariant_problems(result)
        counters = [] if result["problems"] else counter_problems(result, baseline)
        notes = [f"not judged: {c}" for c in counters]
        report(name, problems, [], notes, summary(result))
        if again or not (barrier or result.get("no_events")):
            break
        print("    first event not found: running it once more")
    return bool(problems), False


def shrink_notice(name: str, old: int | None, new: int) -> str | None:
    """Return the notice that a re-recorded entry keeps fewer runs than before."""
    if old is None or new >= old:
        return None
    return f"entry {name}: runs {old} -> {new} (shrinks the pool)"


def skip_listed(names: list[str]) -> list[str]:
    """Return ``names`` without the ``SKIPPED`` entries, printing why for each."""
    for name in names:
        if name in SKIPPED:
            print(f"{name}: skipped. {SKIPPED[name]}")
    return [name for name in names if name not in SKIPPED]


def default_names(data: dict) -> list[str]:
    """Return the default entries: every baseline entry not in the large set."""
    return [name for name in sorted(data["examples"]) if name not in data["large"]]


def exit_status(failed: bool, missing: list[str]) -> int:
    """Return 1 if a check failed, else 3 if coverage is missing, else 0."""
    if missing:
        print("\nMissing coverage (not a pass):")
        for line in missing:
            print(f"    {line}")
    return 1 if failed else 3 if missing else 0


def cpu_list(text: str) -> list[int]:
    """Parse a CPU list such as ``0-20`` or ``0,2,4-7``."""
    cpus = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        cpus += range(int(first), int(last or first) + 1)
    return sorted(set(cpus))


def input_ranks(name: str) -> int:
    """Return the MPI ranks a run of ``name`` takes: ``n_sessions`` + 1 of its input."""
    variant = load_variants().get(name, {})
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(input_file(example_dir(variant.get("base", name))))
    set_keys(parser, variant.get("set", {}))
    return int(parser["Control"].get("n_sessions", "1")) + 1


def take_lock():
    """Hold ``LOCK`` until this process ends; return its file, None if held."""
    handle = LOCK.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.seek(0)
        print(
            f"not started: another packed ratchet holds {LOCK} ({handle.read().strip()})"
        )
        return None
    handle.truncate(0)
    handle.write(f"pid {os.getpid()}: {' '.join(sys.argv)}\n")
    handle.flush()
    return handle


def load_problem(cores: int) -> str | None:
    """Say why the 1-minute load average is above the CPUs not asked for, or None."""
    load, total = os.getloadavg()[0], os.cpu_count() or 1
    if load <= total - cores:
        return None
    return (
        f"load average {load:.1f} over the last minute, above the "
        f"{total - cores} of {total} CPUs that --cores leaves free"
    )


def packed(names: list[str], entries: dict[str, dict], args: argparse.Namespace) -> int:
    """Check ``names`` side by side on ``args.cores``; return the exit status."""
    need = {}
    for name in names:
        same = load_variants().get(name, {}).get("require", {}).get("same_events")
        others = [same["entry"]] if same else []
        need[name] = max(input_ranks(n) for n in [name, *others])
    if args.cores[-1] >= (os.cpu_count() or 1):
        print(f"--cores names CPU {args.cores[-1]}; this machine has {os.cpu_count()}")
        return 2
    too_big = sorted(n for n in names if need[n] > len(args.cores))
    if too_big:
        print(f"--cores gives {len(args.cores)} CPUs, too few for {too_big}")
        return 2
    pin = platform.system() == "Linux"
    if pin and not shutil.which("taskset"):
        print("not started: Linux pins with taskset, which is not installed")
        return 2
    lock = take_lock()  # held until this function returns
    if lock is None:
        return 2
    busy = load_problem(len(args.cores))
    if busy:
        print(f"not started: {busy}")
        return 2
    if not pin:
        print(
            f"{platform.system()} cannot pin MPI ranks: the entries share the "
            "CPUs, and --cores only bounds how many ranks run at once"
        )
    free, running, codes = list(args.cores), [], {}
    pending = sorted(names, key=lambda n: -(entries[n].get("wall_seconds") or 0))
    began = time.monotonic()
    while pending or running:
        for name in list(pending):
            if need[name] > len(free):
                continue
            cpus, free = free[: need[name]], free[need[name] :]
            command = [sys.executable, str(Path(__file__).resolve()), name]
            command += ["--mpirun", args.mpirun, "--timeout", str(args.timeout)]
            command += ["--smoke"] * args.smoke
            command += ["--keep", str(args.keep / name)] if args.keep else []
            command += ["--pin", ",".join(map(str, cpus))] if pin else []
            out = tempfile.TemporaryFile("w+")
            process = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
            running.append((process, name, cpus, time.monotonic(), out))
            pending.remove(name)
        time.sleep(1)
        for item in [item for item in running if item[0].poll() is not None]:
            process, name, cpus, start, out = item
            running.remove(item)
            free = sorted(free + cpus)
            codes[name] = process.returncode
            out.seek(0)
            where = f"CPUs {','.join(map(str, cpus))}" if pin else f"{len(cpus)} CPUs"
            seconds = time.monotonic() - start
            print(f"\n--- {name}: {need[name]} ranks, {where}, {seconds:.0f} s")
            print(out.read(), end="", flush=True)
            out.close()
    verdicts = {0: "ok", 1: "FAILED", 3: "MISSING COVERAGE"}
    print(f"\nPacked on {len(args.cores)} CPUs: {time.monotonic() - began:.0f} s")
    for name in names:
        verdict = verdicts.get(codes[name], f"FAILED (exit status {codes[name]})")
        print(f"    {name}: {verdict}")
    if any(code not in (0, 3) for code in codes.values()):
        return 1
    return 3 if 3 in codes.values() else 0


def record_result(item: dict, seed: str, steps: int) -> dict:
    """Rebuild what a check reads from a run out of a stored seed record.

    The force calls per search are the total over the searches; the selected atoms are
    unknown (no ``pykmc.events`` is stored).
    """
    stored = item["record"]
    counts = {key: stored[key] for key in COUNT_KEYS}
    first = stored["rows"][0].split() if stored["rows"] else []
    calls = stored.get("force_calls") or 0
    cache = stored.get("cache") or {}
    counters = run_counters(
        first,
        (calls, stored["searches"] if calls else 0),
        counts,
        stored.get("refinements_run"),
        cache,
    )
    if stored.get("recycled_rows"):
        counters["recycled_rows"] = stored["recycled_rows"]
    return {
        "steps_done": len(stored["rows"]),
        "steps": steps,
        "first_barrier": item["first_barrier"],
        **counts,
        "counters": counters,
        "force_calls": calls,
        "rows": stored["rows"],
        "cache": cache,
        "seed": int(seed),
        "selections": None,
    }


def dry_check(names: list[str], entries: dict[str, dict]) -> int:
    """Judge each kept seed's stored record against its entry; return the status."""
    failed, missing = False, []
    for name in names:
        baseline = entries[name]
        expected = baseline.get("counters", {})
        variant = load_variants().get(name, {})
        if "seeds" not in baseline:
            gaps = coverage_gaps(expected)
            verdict = "MISSING COVERAGE" if gaps else "no stored run record"
            print(f"{name}: {verdict} (pooled sums of {baseline['runs']} run(s) only)")
            for gap in gaps:
                print(f"    missing coverage: {gap}")
            missing += [f"{name}: {gap}" for gap in gaps]
            continue
        if not any(item["kept"] for item in baseline["seeds"].values()):
            gap = "no kept seed: every recorded seed was left out"
            report(name, [], [gap])
            missing.append(f"{name}: {gap}")
        for seed, item in baseline["seeds"].items():
            if not item["kept"]:
                print(f"{name}, seed {seed}: left out when recorded, not compared")
                continue
            result = record_result(item, seed, baseline["steps"])
            require = dict(variant.get("require", {}))
            same = require.pop("same_events", None)
            # A record holds no refinements_run without the cache: not a failure.
            unrecorded = [n for n in expected if n not in result["counters"]]
            recorded = {n: e for n, e in expected.items() if n not in unrecorded}
            problems = (
                []
                if invariants_only(name)
                else compare(result, {**baseline, "counters": recorded})
            )
            problems += requirement_problems(require, result)
            gaps = [] if invariants_only(name) else coverage_gaps(expected)
            if not invariants_only(name):
                gaps += [f"{n}: not in the stored record" for n in unrecorded]
            else:
                stored = item["record"]
                if not stored["searches"]:
                    problems.append("no event searches ran")
                ran = stored.get("refinements_run")
                if ran is None:
                    gaps.append("refinements run: not in the stored record")
                elif not ran:
                    problems.append("no refinement reached the engine")
                problems += step_problems(stored["rows"], baseline["steps"])
                if not finite(item["first_barrier"]):
                    problems.append(
                        f"first barrier {item['first_barrier']}: not finite"
                    )
                moved = stored.get("frozen_displacement")
                if moved is None:
                    gaps.append("frozen atoms: not in the stored record")
                elif not finite(moved):
                    problems.append(f"frozen atoms: move {moved} not finite")
                elif moved > FROZEN_TOLERANCE:
                    problems.append(f"frozen atoms moved by up to {moved:.3g} A")
            notes = unbaselined(result["counters"], expected)
            if same:
                other = entries.get(same["entry"], {}).get("seeds", {}).get(seed)
                if other is None:
                    gaps.append(f"same events: {same['entry']} has no seed {seed}")
                else:
                    more, less = compare_events(
                        event_trace(result["rows"], None),
                        event_trace(other["record"]["rows"], None),
                    )
                    problems += [f"same events as {same['entry']}: {m}" for m in more]
                    gaps += [f"same events as {same['entry']}: {g}" for g in less]
            report(f"{name}, seed {seed}", problems, gaps, notes, "stored record")
            failed = failed or bool(problems)
            missing += [f"{name}, seed {seed}: {gap}" for gap in gaps]
    return exit_status(failed, missing)


def main() -> int:
    """Run the chosen examples, then compare them with the baseline or rewrite it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("examples", nargs="*", help="example folders to run")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--all", action="store_true", help="run every baseline example")
    which.add_argument(
        "--smoke",
        action="store_true",
        help="run the smoke set: one entry per code path, judged by the run's own "
        "problems and the first barrier only",
    )
    which.add_argument("--large", action="store_true", help="run the large set")
    parser.add_argument("--update", action="store_true", help="rewrite the baseline")
    parser.add_argument("--steps", type=int, help="steps to run, with --update")
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help="runs retained in an entry, with --update (seeded: distinct seeds, "
        f"declared ones extended if fewer; default {DEFAULT_RUNS}); with 2 runs "
        "whose first barriers disagree, one extra run decides the majority",
    )
    parser.add_argument("--mpirun", default="mpirun", help="MPI launcher")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per run")
    parser.add_argument("--keep", type=Path, help="folder to keep the runs in")
    parser.add_argument(
        "--dry-check",
        action="store_true",
        help="run nothing: compare each stored seed record with its own entry "
        "under the current gate; entries lacking core counters are missing "
        "coverage, unseeded entries have no stored run to compare",
    )
    parser.add_argument(
        "--cores",
        type=cpu_list,
        help="check the entries side by side on these CPUs, e.g. 0-20 or 0,2,4-7: "
        "Linux pins each entry to its share, macOS only bounds the ranks; behind a "
        "lock and a load check",
    )
    # One entry's CPUs, passed by --cores to the run that checks that entry
    parser.add_argument("--pin", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cores and args.update:
        parser.error("--cores checks entries; --update runs one at a time")
    args.missing, args.seeded_runs = [], {}

    data = json.loads(BASELINE.read_text())
    entries: dict[str, dict] = data["examples"]
    names = args.examples or (
        sorted(entries)
        if args.all
        else data["smoke"]
        if args.smoke
        else data["large"]
        if args.large
        else default_names(data)
    )
    names, asked = skip_listed(names), names
    if asked and not names:
        print(f"nothing to run: {', '.join(asked)} skipped; a skip is not a failure")
        return 0
    unknown = [n for n in names if not is_known(n)]
    unmet = {n: missing_need(n) for n in names if n not in unknown}
    unmet = {n: why for n, why in unmet.items() if why is not None}
    for name, (kind, reason) in unmet.items():
        print(f"{name}: {'skipped' if kind == 'skip' else 'FAILED'}. {reason}")
    names = [n for n in names if n not in unmet]
    broken = any(kind == "error" for kind, _ in unmet.values())
    unknown += [n for n in names if n not in entries and not args.update]
    if unknown:
        print(
            f"Not an example or variant, or not in the baseline: {sorted(set(unknown))}"
        )
        return 2
    if args.dry_check or args.cores:
        code = (
            dry_check(names, entries)
            if args.dry_check
            else packed(names, entries, args)
        )
        return 1 if broken else code

    scratch = args.keep or Path(tempfile.mkdtemp(prefix="pykmc-examples-"))
    failed, differs = broken, False
    for name in names:
        if not args.update:
            checker = smoke_check if args.smoke else check
            bad, different = checker(name, entries[name], scratch, args)
            failed, differs = failed or bad, differs or different
            continue
        steps = args.steps or entries.get(name, {}).get("steps", DEFAULT_STEPS)
        seeds = load_variants().get(name, {}).get("seeds")
        if seeds:
            entry = seeded_entry(name, seeds, steps, scratch, args)
        else:
            entry = baseline_entry(name, steps, scratch, args)
        too_few = retained_problems(entry, args.runs)
        entry = {"problems": too_few} if too_few else entry
        if "problems" in entry:
            print(f"{name}: FAILED, baseline entry not changed")
            for problem in entry["problems"]:
                print(f"    {problem}")
            failed = True
            continue
        old = entries.get(name, {}).get("first_barrier")
        if old and abs(old - entry["first_barrier"]) > BARRIER_TOLERANCE:
            print(f"    note: the baseline had a first barrier of {old} eV")
        shrink = shrink_notice(name, entries.get(name, {}).get("runs"), entry["runs"])
        if shrink:
            print(shrink)
        entries[name] = entry
        data["examples"] = dict(sorted(entries.items()))
        BASELINE.write_text(json.dumps(data, indent=2) + "\n")
        print(f"{name}: baseline entry written from {entry['runs']} run(s)")
        for item in entry["observations"]:
            print(
                f"    {'kept' if item['kept'] else 'left out'}: seed {item['seed']}, "
                f"barrier {item['first_barrier']} eV, {item['platform']}"
            )

    if failed or args.keep:
        print(f"Run folders: {scratch}")
    else:
        shutil.rmtree(scratch)
    if differs:
        print(f"\nIf the change is intended, run `{SELF} --update` and commit it.")
    return exit_status(failed, args.missing)


if __name__ == "__main__":
    sys.exit(main())
