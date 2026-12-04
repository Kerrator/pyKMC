"""Run the examples for a few steps and compare them with a committed baseline.

Each selected example is copied to a scratch folder and its shipped input is
run for a few KMC steps under ``mpirun``. The run passes if

- it completes every step and logs no error,
- the barrier of the first selected event is the baseline one,
- the event searches and the refinements succeed about as often as in the
  baseline (``scripts/examples_baseline.json``),
- the state after step 1 (energy, k_tot/k_evt, Nmoved, drmax), the mean force
  calls per event search and the refinement attempts per run are within the
  tolerances stored in the baseline entry.

Each tolerance is measured when the entry is written: the largest deviation
from the median over the pooled runs (at least the precision ``pykmc.out``
prints) for the step-1 state, and ``SIGMAS`` standard deviations of the
pooled runs for the force calls and refinement attempts. An entry records
how many runs its tolerances came from. Wall time is recorded but never
checked.

Event searches are random, so two runs of the same code differ, and now and
then a run never finds the event the others select first. The script allows
for both. A success count fails only when it is below what the baseline rate
can give by chance. An example that fails is run a second time before the
failure counts. A baseline entry pools several runs and keeps the ones that
agree on the first barrier.

A baseline entry can also name a variant from ``scripts/ratchet_variants.json``:
an example with some input keys set, such as another search style. The keys
are set the way ``n_steps`` is, with section names matched case-insensitively
and a missing section added.

A variant that lists ``seeds`` sets ``[Control] seed`` and is recorded per
seed: ``--update`` runs each seed twice and marks the seed exact only if the
two runs agree on every step row of ``pykmc.out``, every count and the total
force calls. A check runs one exact seed once, with no retry. If it is not an
exact repeat, or the platform (OS, Python, LAMMPS, MPI, ranks) differs from
the recording, the run is compared with the tolerances instead, measured
across the seeds, and passes with a note if it is within them. With
``--strict``, a run on the recording platform that does not repeat an exact
seed fails instead: use it to check a change that should not touch the
numerics.

A variant with ``[Frozen_Atoms] indices`` must leave those atoms where they
are in ``initial_config.xyz``, in every frame of ``trajkmc.xyz``; this is a
hard check, like a crash.

With ``[EventCache] enabled``, the run's cache counts (``event_cache_info``
in ``pykmc.info``) are read: hits, misses, refinements run, and the worst
audited barrier error; with ``orientation = any`` also the hits that needed a
turn (``turned_hits``) and the stored entries that get no turns
(``entries_without_turns``, the most at any step). Hits, misses and the worst
audited error join the counters; every count joins a seed's record. A variant's
``require`` adds hard checks on them: ``min`` and ``max`` bound a count,
``below`` names another baseline entry whose counter (its median) the run must
stay under, and ``same_rows`` names another seeded entry whose ``pykmc.out``
step rows for the same seed the run must repeat.

With ``[EventCache] search`` too, the counts of the entries stored from event
searches are read as well (``hits_search``, ``search_stored``,
``search_not_stored_*``), with the search hits, the search entries stored and
the refinements run at each step (``search_hits_by_step``,
``search_stored_by_step``, ``refinements_run_by_step``): the hits by source.
``search_not_stored_not_finite`` joins only when a step wrote it (not zero). A
run without search has none of these keys, so its record is unchanged.

With ``[EventCache] reverse`` too, the counts of the reverse entries are read
as well (``hits_reverse``, ``reverse_stored``, ``reverse_not_stored_*``, and
``reverse_hits_by_step``): the hits by source. A run without it has none of
these keys, so its record is unchanged. The same holds for
``reverse_from_hits`` and the counts of the reverses of executed cache hits
(``hits_reverse_hit``, ``reverse_hit_stored``, ...).
``reverse_not_stored_not_finite`` and ``reverse_hit_not_stored_not_finite``
join only when a step wrote them (not zero), as the search one does.

Usage, from anywhere in the repository::

    python scripts/examples_ratchet.py                # the default examples
    python scripts/examples_ratchet.py --all          # every baseline example
    python scripts/examples_ratchet.py NAME [NAME ...]  # examples or variants
    python scripts/examples_ratchet.py --update       # rewrite their baseline
    python scripts/examples_ratchet.py --update --runs 1 NAME
    python scripts/examples_ratchet.py --strict       # exact seeds must repeat

The runs need LAMMPS, pARTn and as many MPI ranks as the input asks for
(``n_sessions`` + 1).
"""

from __future__ import annotations

import argparse
import configparser
import json
import math
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
BASELINE = Path(__file__).resolve().with_name("examples_baseline.json")
VARIANTS = Path(__file__).resolve().with_name("ratchet_variants.json")
SELF = "python scripts/examples_ratchet.py"

DEFAULT_STEPS = 3
DEFAULT_RUNS = 3  # runs pooled into a baseline entry
COUNT_KEYS = ("searches", "search_successes", "refinements", "refinement_successes")
BARRIER_TOLERANCE = 0.005  # eV
SIGMAS = 3.0  # allowed drop of a success count, in standard deviations
ERROR_MARKS = ("Traceback", "Reconstruction fails", "reconstuctions failed")
# pyKMC stops when no search of the first step found an event: random, so retried.
NO_EVENTS = "No events have been found"
FROZEN_TOLERANCE = 1e-6  # A, largest allowed displacement of a frozen atom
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
# Of those, pyKMC writes these only when not zero; they join the record only
# then, so a record made before they existed is still an exact repeat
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
# "sigma" = SIGMAS sample standard deviations of the pooled runs.
COUNTERS = {
    "energy_1": ("spread", 1e-6),  # E(eV) after step 1, printed to 1e-7
    "k_ratio_1": ("spread", 1e-4),  # k_tot/k_evt at step 1, 7 digits each
    "nmoved_1": ("spread", 0),  # Nmoved at step 1
    "drmax_1": ("spread", 0.01),  # drmax(A) at step 1, printed to 0.01
    "force_calls_per_search": ("sigma", 0.0),  # mean over every event search
    "refinement_attempts": ("sigma", 0.0),  # summed over the steps of a run
    "refinements_run": ("sigma", 0.0),  # submitted to the engine, summed
    "cache_hits": ("sigma", 0.0),  # event cache hits, summed
    "cache_misses": ("sigma", 0.0),  # event cache misses, summed
    "cache_worst_audit_error": ("spread", 1e-4),  # eV, over every audited hit
}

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


def load_variants() -> dict[str, dict]:
    """Return the variants of ``scripts/ratchet_variants.json`` by name."""
    return json.loads(VARIANTS.read_text())["variants"] if VARIANTS.is_file() else {}


def is_known(name: str) -> bool:
    """Whether ``name`` is an example folder or a variant of one."""
    variant = load_variants().get(name)
    return (EXAMPLES / (variant["base"] if variant else name)).is_dir()


def set_keys(parser: configparser.ConfigParser, keys: dict[str, dict]) -> None:
    """Set input keys, matching section names case-insensitively."""
    for section, values in keys.items():
        found = [s for s in parser.sections() if s.strip().lower() == section.lower()]
        if not found:
            parser.add_section(section)
        target = found[0] if found else section
        for key, value in values.items():
            parser[target][key] = str(value)


def run_example(
    name: str,
    steps: int,
    folder: Path,
    mpirun: str,
    timeout: int,
    seed: int | None = None,
) -> dict:
    """Run one example or variant for ``steps`` steps in ``folder``; return what it did.

    ``seed``, if given, sets ``[Control] seed``.
    """
    variant = load_variants().get(name, {})
    example = EXAMPLES / variant.get("base", name)
    source = input_file(example)
    folder.mkdir(parents=True)
    for path in example.iterdir():
        if path.is_file() and not path.name.startswith("input.in"):
            shutil.copy(path, folder)

    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(source)
    set_keys(parser, variant.get("set", {}))
    set_keys(parser, {"Control": {"n_steps": steps}})
    if seed is not None:
        set_keys(parser, {"Control": {"seed": seed}})
    with (folder / "input.in").open("w") as handle:
        parser.write(handle)
    ranks = int(parser["Control"].get("n_sessions", "1")) + 1

    command = [mpirun, "-n", str(ranks), sys.executable, "-c"]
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

    result = read_outputs(folder)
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
        moved = frozen_displacement(folder, frozen)
        result["frozen_displacement"] = moved
        if moved is None:
            problems.append("frozen atoms: no orthogonal trajectory to check")
        elif moved > FROZEN_TOLERANCE:
            problems.append(f"frozen atoms moved by up to {moved:.3g} A")
    result["seed"] = seed
    result["platform"] = platform_of(folder, mpirun, ranks)
    problems += requirement_problems(variant.get("require", {}), result, seed)
    result["steps"] = steps
    result["problems"] = problems
    return result


def value_of(result: dict, key: str) -> float | None:
    """Return a run's cache count (``cache_<key>``) or counter, None if absent."""
    cache = result.get("cache") or {}
    if key.startswith("cache_") and key[len("cache_") :] in cache:
        return cache[key[len("cache_") :]]
    return result["counters"].get(key)


def requirement_problems(require: dict, result: dict, seed: int | None) -> list[str]:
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
    other = require.get("same_rows")
    if other:
        recorded = entries.get(other, {}).get("seeds", {}).get(str(seed))
        if recorded is None:
            problems.append(f"same rows: {other} has no record of seed {seed}")
        elif not recorded["exact"] or entries[other]["platform"] != result["platform"]:
            print(
                f"    same rows as {other} not checked: its seed {seed} is not an "
                "exact repeat, or this is another platform than its recording"
            )
        elif recorded["record"]["rows"] != result["rows"]:
            problems.append(f"the step rows differ from {other}, seed {seed}")
    return problems


def frozen_indices(parser: configparser.ConfigParser) -> list[int]:
    """Return the ``[Frozen_Atoms] indices`` of an input (other selectors are not read)."""
    for section in parser.sections():
        if section.strip().lower() == "frozen_atoms":
            return [int(i) for i in parser[section].get("indices", "").split()]
    return []


def read_frames(path: Path) -> list[tuple[list[float], list[list[float]]]]:
    """Read the cell and the positions of each frame of an extended XYZ file."""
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
        frames.append(([float(v) for v in cell.split()], positions))
        start += 2 + count
    return frames


def frozen_displacement(folder: Path, frozen: list[int]) -> float | None:
    """Return how far the frozen atoms got from the initial configuration.

    The largest minimum-image displacement over every frame of
    ``trajkmc.xyz``, or None if a cell is not orthogonal or nothing was read.
    """
    initial = read_frames(folder / "initial_config.xyz")
    frames = read_frames(folder / "trajkmc.xyz")
    if not initial or not frames:
        return None
    largest = 0.0
    for cell, positions in frames:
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


def record(result: dict) -> dict:
    """Return what two runs of one seed must share to count as an exact repeat."""
    shared = {
        "rows": result["rows"],
        **{key: result[key] for key in COUNT_KEYS},
        "force_calls": result["force_calls"],
    }
    if result.get("cache"):
        shared["cache"] = {
            key: value for key, value in result["cache"].items() if key != "over_line"
        }
        shared["refinements_run"] = result["counters"].get("refinements_run")
    return shared


def read_outputs(folder: Path) -> dict:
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
                force_calls += record["force_calls"]
                force_call_searches += 1

    counters = {}
    if first:
        counters["energy_1"] = float(first[3])
        counters["k_ratio_1"] = round(float(first[7]) / float(first[6]), 6)
        counters["nmoved_1"] = int(first[10])
        counters["drmax_1"] = float(first[8])
    if force_call_searches:
        counters["force_calls_per_search"] = round(force_calls / force_call_searches, 2)
    counters["refinement_attempts"] = counts["refinements"]
    if refinements_run is not None:
        counters["refinements_run"] = refinements_run
    if cache:
        counters["cache_hits"] = cache["hits"]
        counters["cache_misses"] = cache["misses"]
        if cache["worst_audit_error"] is not None:
            counters["cache_worst_audit_error"] = round(cache["worst_audit_error"], 7)
    return {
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


def lowest_allowed(successes: int, total: int, new_total: int) -> int:
    """Return the smallest success count still consistent with the baseline.

    The baseline rate is taken as ``(successes + 1) / (total + 2)``, so that a
    baseline of 38 out of 38 does not turn a single failure into an error. The
    count may then fall ``SIGMAS`` binomial standard deviations below its mean.
    """
    rate = (successes + 1) / (total + 2)
    spread = math.sqrt(new_total * rate * (1 - rate))
    return max(0, math.ceil(new_total * rate - SIGMAS * spread))


def compare(result: dict, baseline: dict) -> list[str]:
    """List what a run did worse than its baseline entry."""
    problems = []
    barrier, expected = result["first_barrier"], baseline["first_barrier"]
    if barrier is None or abs(barrier - expected) > BARRIER_TOLERANCE:
        problems.append(f"first barrier {barrier} eV, baseline {expected} eV")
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
    """List the counters that are outside their baseline tolerance."""
    problems = []
    for name, entry in expected.items():
        value = counters.get(name)
        if value is None:
            problems.append(f"{name}: not read from the run")
        elif abs(value - entry["value"]) > entry["tolerance"] + 1e-9:
            problems.append(
                f"{name}: {value}, baseline {entry['value']} "
                f"± {entry['tolerance']} (from {entry['runs']} runs)"
            )
    return problems


def measure_tolerances(results: list[dict]) -> dict:
    """Return each counter's median and its tolerance, measured on ``results``."""
    measured = {}
    for name, (rule, precision) in COUNTERS.items():
        values = [r["counters"][name] for r in results if name in r["counters"]]
        if not values or len(values) < len(results):
            continue
        centre = statistics.median(values)
        if rule == "spread":
            spread = max(abs(v - centre) for v in values)
        else:
            spread = SIGMAS * statistics.stdev(values) if len(values) > 1 else 0.0
        measured[name] = {
            "value": round(centre, 7),
            "tolerance": round(max(spread, precision), 6),
            "runs": len(values),
        }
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
    text = (
        f", cache hits {cache['hits']} ({cache['hits_after_step_1']} after step 1"
        + (f", {cache['turned_hits']} turned" if "turned_hits" in cache else "")
        + f"), misses {cache['misses']}, refinements run "
        f"{result['counters'].get('refinements_run')}, stored {cache['stored']} "
        f"({cache['stored_outer_dropped']} left out atoms beyond the radius, "
        f"largest {cache['largest_outside_displacement']} A), "
        f"not stored (outside/duplicate/full) {cache['not_stored_outside']}/"
        f"{cache['not_stored_duplicate']}/{cache['not_stored_full']}, "
        f"failed cached {cache['failed_cached']}, purged {cache['purged']}"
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
        text += (
            f"\n    reverse entries: hits {cache['hits_reverse']} (by step "
            f"{cache['reverse_hits_by_step']}), stored {cache['reverse_stored']} "
            f"({cache['reverse_stored_outer_dropped']} left out atoms beyond the "
            "radius), not stored (no backward row/no match/ambiguous/barrier/"
            "not refined nor a stored hit/basin/outside/duplicate/full) "
            f"{cache['reverse_not_stored_no_row']}/"
            f"{cache['reverse_not_stored_no_match']}/"
            f"{cache['reverse_not_stored_ambiguous']}/"
            f"{cache['reverse_not_stored_energy']}/"
            f"{cache['reverse_not_stored_unrefined']}/"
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


def pool(steps: int, results: list[dict]) -> dict:
    """Pool several runs of one example into a baseline entry.

    The entry keeps the runs that agree with most of the others on the first
    barrier and adds up their counts. It holds ``problems`` instead if no first
    barrier has a majority.
    """

    def agreeing(reference: dict) -> list[dict]:
        barrier = reference["first_barrier"]
        return [
            r for r in results if abs(r["first_barrier"] - barrier) <= BARRIER_TOLERANCE
        ]

    kept = max((agreeing(reference) for reference in results), key=len)
    barriers = [r["first_barrier"] for r in results]
    if 2 * len(kept) <= len(results):
        return {"problems": [f"the runs disagree on the first barrier: {barriers}"]}
    if len(kept) < len(results):
        print(f"    left out {len(results) - len(kept)} run(s): barriers {barriers}")
    entry = {
        "steps": steps,
        "runs": len(kept),
        "first_barrier": kept[0]["first_barrier"],
    }
    entry.update({key: sum(r[key] for r in kept) for key in COUNT_KEYS})
    entry["counters"] = measure_tolerances(kept)
    entry["wall_seconds"] = round(sum(r["wall_seconds"] for r in kept) / len(kept), 1)
    return entry


def baseline_entry(
    name: str, steps: int, scratch: Path, args: argparse.Namespace
) -> dict:
    """Run an example ``args.runs`` times and pool the runs into a baseline entry."""
    results = []
    for number in range(1, args.runs + 1):
        folder = scratch / f"{name}_{number}"
        result = run_example(name, steps, folder, args.mpirun, args.timeout)
        print(f"{name}, run {number}: {summary(result)}")
        if result["problems"]:
            return {"problems": result["problems"]}
        results.append(result)
    return pool(steps, results)


def seeded_entry(
    name: str, seeds: list[int], steps: int, scratch: Path, args: argparse.Namespace
) -> dict:
    """Run each seed twice and record it, exact or not, with tolerances across seeds.

    The tolerances are measured on the first run of each seed, over the seeds
    that agree on the first barrier (``pool``). A seed outside that majority
    is kept with ``"kept": false`` and never checked.
    """
    results, seeded = [], {}
    for seed in seeds:
        pair = []
        for number in (1, 2):
            folder = scratch / f"{name}_seed{seed}_{number}"
            result = run_example(name, steps, folder, args.mpirun, args.timeout, seed)
            print(f"{name}, seed {seed}, run {number}: {summary(result)}")
            if result["problems"]:
                return {"problems": result["problems"]}
            pair.append(result)
        exact = record(pair[0]) == record(pair[1])
        if not exact:
            print(f"    seed {seed}: the two runs differ; it is checked by tolerance")
        seeded[str(seed)] = {
            "exact": exact,
            "first_barrier": pair[0]["first_barrier"],
            "record": record(pair[0]),
        }
        results.append(pair[0])
    entry = pool(steps, results)
    if "problems" in entry:
        return entry
    for item in seeded.values():
        item["kept"] = (
            abs(item["first_barrier"] - entry["first_barrier"]) <= BARRIER_TOLERANCE
        )
    entry["platform"] = results[0]["platform"]
    entry["seeds"] = seeded
    return entry


def check_seeded(
    name: str, baseline: dict, scratch: Path, args: argparse.Namespace
) -> tuple[bool, bool]:
    """Run one recorded seed once; return (failed, differs from baseline).

    An exact repeat of the recording passes. Otherwise the run is compared
    with the tolerances, and passes with a note if it is within them. With
    ``--strict``, a run on the recording platform that does not repeat an
    exact seed fails.
    """
    kept = {seed: item for seed, item in baseline["seeds"].items() if item["kept"]}
    exact = [seed for seed, item in kept.items() if item["exact"]]
    seed = (exact or list(kept))[0]
    folder = scratch / f"{name}_seed{seed}"
    result = run_example(
        name, baseline["steps"], folder, args.mpirun, args.timeout, int(seed)
    )
    same_platform = result["platform"] == baseline["platform"]
    if result["problems"]:
        problems, note = result["problems"], ""
    elif exact and same_platform and record(result) == kept[seed]["record"]:
        problems, note = [], f"exact repeat of seed {seed}"
    else:
        problems = compare(result, baseline)
        if not exact:
            note = f"no seed repeated exactly when recorded; seed {seed} by tolerance"
        elif not same_platform:
            note = f"another platform than the recording; seed {seed} by tolerance"
        elif args.strict:
            problems.append(f"not an exact repeat of seed {seed} (--strict)")
        else:
            note = (
                f"not an exact repeat of seed {seed}, within the tolerances: "
                f"numerics changed, consider `{SELF} --update {name}`"
            )
    print(f"{name}: {'FAILED' if problems else 'ok'} ({summary(result)})")
    for line in problems or [note]:
        print(f"    {line}")
    return bool(problems), bool(problems) and not result["problems"]


def check(
    name: str, baseline: dict, scratch: Path, args: argparse.Namespace
) -> tuple[bool, bool]:
    """Run an example against its baseline; return (failed, differs from baseline).

    A run that completes but compares badly is repeated once, since the
    searches are random, and so is one that stops because no search of the
    first step found an event. A run that crashes is not repeated. A seeded
    variant is checked by ``check_seeded``.
    """
    if "seeds" in baseline:
        return check_seeded(name, baseline, scratch, args)
    for again in ("", "_again"):
        folder = scratch / (name + again)
        result = run_example(name, baseline["steps"], folder, args.mpirun, args.timeout)
        crashed = bool(result["problems"]) and not result.get("no_events")
        problems = result["problems"] or compare(result, baseline)
        print(f"{name}: {'FAILED' if problems else 'ok'} ({summary(result)})")
        for problem in problems:
            print(f"    {problem}")
        if not problems or crashed or again:
            break
        print("    searches are random: running it a second time")
    return bool(problems), bool(problems) and not crashed


def main() -> int:
    """Run the chosen examples, then compare them with the baseline or rewrite it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("examples", nargs="*", help="example folders to run")
    parser.add_argument("--all", action="store_true", help="run every baseline example")
    parser.add_argument("--update", action="store_true", help="rewrite the baseline")
    parser.add_argument("--steps", type=int, help="steps to run, with --update")
    parser.add_argument(
        "--runs", type=int, default=DEFAULT_RUNS, help="runs to pool, with --update"
    )
    parser.add_argument("--mpirun", default="mpirun", help="MPI launcher")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per run")
    parser.add_argument("--keep", type=Path, help="folder to keep the runs in")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail a seeded variant that does not repeat its recording exactly",
    )
    args = parser.parse_args()

    data = json.loads(BASELINE.read_text())
    entries: dict[str, dict] = data["examples"]
    names = args.examples or (sorted(entries) if args.all else data["default"])
    unknown = [n for n in names if not is_known(n)]
    unknown += [n for n in names if n not in entries and not args.update]
    if unknown:
        print(
            f"Not an example or variant, or not in the baseline: {sorted(set(unknown))}"
        )
        return 2

    scratch = args.keep or Path(tempfile.mkdtemp(prefix="pykmc-examples-"))
    failed = differs = False
    for name in names:
        if not args.update:
            bad, different = check(name, entries[name], scratch, args)
            failed, differs = failed or bad, differs or different
            continue
        steps = args.steps or entries.get(name, {}).get("steps", DEFAULT_STEPS)
        seeds = load_variants().get(name, {}).get("seeds")
        if seeds:
            entry = seeded_entry(name, seeds, steps, scratch, args)
        else:
            entry = baseline_entry(name, steps, scratch, args)
        if "problems" in entry:
            print(f"{name}: FAILED, baseline entry not changed")
            for problem in entry["problems"]:
                print(f"    {problem}")
            failed = True
            continue
        old = entries.get(name, {}).get("first_barrier")
        if old and abs(old - entry["first_barrier"]) > BARRIER_TOLERANCE:
            print(f"    note: the baseline had a first barrier of {old} eV")
        entries[name] = entry
        data["examples"] = dict(sorted(entries.items()))
        BASELINE.write_text(json.dumps(data, indent=2) + "\n")
        print(f"{name}: baseline entry written from {entry['runs']} run(s)")

    if failed or args.keep:
        print(f"Run folders: {scratch}")
    else:
        shutil.rmtree(scratch)
    if differs:
        print(f"\nIf the change is intended, run `{SELF} --update` and commit it.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
