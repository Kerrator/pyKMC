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
pooled runs for the force calls and refinement attempts, never less than the
largest deviation, so every pooled run passes its own entry. An entry records
how many runs its tolerances came from. Wall time is recorded but never
checked.

Every tolerance is at least its counter's floor (``COUNTERS``), in the
counter's own units: max(measured spread, floor). A count's floor is
max(1, 5% of the median), converted to counts before the max is taken. A
check applies the floor to the stored entry too, so an entry recorded under
smaller floors is held to max(stored tolerance, floor) without re-recording.
Every floor is coarser than the precision ``pykmc.out`` prints, so the floor,
not that precision, is the smallest tolerance.

Event searches are random, so two runs of the same code differ, and now and
then a run never finds the event the others select first. The script allows
for both. A success count fails only when it is below what the baseline rate
can give by chance. An example that fails is run a second time before the
failure counts. A baseline entry pools several runs and keeps the ones that
agree on the first barrier pairwise: the largest set whose barriers are all
within ``BARRIER_TOLERANCE`` of each other, holding more than half the runs.
A tie between two such sets, or no majority, writes nothing.

A baseline entry can also name a variant from ``scripts/ratchet_variants.json``:
an example with some input keys set, such as another search style. The keys
are set the way ``n_steps`` is, with section names matched case-insensitively
and a missing section added.

A variant that lists ``seeds`` sets ``[Control] seed`` and is recorded per
seed: ``--update`` runs each seed twice and marks the seed exact only if the
two runs agree on every step row of ``pykmc.out``, every count and the total
force calls. It records at least ``--runs`` seeds, adding the next unused
seeds to the declared ones if there are fewer, and refuses to write an entry
that keeps fewer runs than that. Each entry lists its observations (seed,
first barrier, ranks, platform, kept or not).

With two runs (``--runs 2``, two scheduled seeds) whose first barriers
disagree, ``--update`` makes exactly one extra run before pooling: one more
run of an unseeded example, or the next unused seed of a seeded variant (run
twice like the others). Two of the three must agree; the entry keeps those
two and records the third as left out. If no barrier has a majority of the
three, nothing is written and the update fails: more independent runs and a
review are needed. No other extra run is ever made.

A check runs one recorded seed once, with no retry, and compares it with the
tolerances, measured across the seeds, on every platform. The platform (OS,
Python, LAMMPS, MPI, ranks) and whether the run repeats its recording are
reported, never used to choose the seed, skip a comparison or fail a run:
the seed run is the first kept one in recording order. ``--strict`` adds
a same-machine repeatability diagnostic: the seed is run a second time and
the two runs are compared exactly, field by field. It supplies no verdict.

A seeded dimer variant with ``record_saddles`` also checks its catalogued saddles
and dimer searches against the recorded seed: the same reference events and
number of searches; each barrier and saddle energy within ``BARRIER_TOLERANCE``;
each saddle coordinate within ``SADDLE_TOLERANCE``; each search's force calls
within ``SEARCH_CALLS_TOLERANCE`` (relative).

A variant's ``require`` can also hold it to another entry's counters:
``counters_of`` names that entry and the counters, and the run must be within
that entry's tolerances of its values (for a variant that changes how forces
are computed, not what they are), and run as many steps. A variant with ``needs`` runs only where
that optional part of pyKMC is built, and is skipped elsewhere with the reason:
``rust_eam`` is the Rust EAM library (``PYKMC_BUILD_RUST_EAM=1``), ``chemgp``
the ChemGP predictor library (``PYKMC_BUILD_CHEMGP=1``); a list needs each. A
library file that is there but does not load, or lacks a function pyKMC calls,
fails the variant instead.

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
stay under. These hard checks do not depend on the tolerance floors.

``require.same_events`` names another seeded variant (``entry``) that must
select the same events with the same seed on the checking host: the variant
is run, or reused from the same invocation, with the seed of this check, and
every step must have the same hop (central atom and reference event of the
selected event in ``pykmc.events``, ``Ref`` and ``Nmoved`` in ``pykmc.out``),
the same time draw (``dT * k_tot``, equal within ``DRAW_TOLERANCE``), and the
barrier, energy, drmax and drtot within ``EVENT_BOUNDS``. In a basin step
the hop compared from ``pykmc.events`` is the event selected before the basin
(its ``Selected=`` row), while ``pykmc.out`` records the basin exit's ``Ref``;
no current variant turns the basin on.
The draws of one step come one after the other from the run's generator, so
equal time draws mean the selection draw before each was equal too. A part of
the comparison that cannot be made is reported as missing coverage.

In a live check, a counter the entry holds that the run lacks, cannot read
or reads as non-finite is a failure (exit status 1). Missing coverage is
reported on its own line and makes the exit status 3 when nothing failed; it
is never reported as a pass. It is an entry lacking a ``CORE_COUNTERS`` value
(or every counter), a seeded entry with no kept seed, an event comparison
that could not be made (a step value either run lacks or prints unreadable,
or an audit-off run that failed), and, in ``--dry-check`` only, a stored
record that cannot give a value the entry holds (``refinements_run`` without
the cache). ``--dry-check`` of an unseeded entry that holds the core counters
has no stored run to compare: it prints "no stored run record" and counts as
0. A non-core counter the run measured but its entry has no value for
(``refinements_run``, ``cache_*``, ``recycled_rows``) is a note, not gated,
and leaves the exit status alone. ``recycled_rows`` counts the rows of
``pykmc.events`` marked ``RT`` (refined rows recycling carried), over the
steps; a run that carries none has no such counter.

The baseline file names two sets. ``--smoke`` runs ``smoke``, one entry per
code path, under a lighter verdict: a run fails if it does not finish, logs
an error, breaks a hard check (frozen atoms, a ``require`` bound) or has a
first barrier further than ``BARRIER_TOLERANCE`` from the baseline. Its
success counts and counters are printed, never judged, ``require.same_events``
is not run, and a run whose first event was not found (no event at step 1,
or another first barrier) runs once more: a seeded entry with its next kept
seed. ``--large`` runs ``large``, the production-size entries, under the full
verdict. The default is every entry not in ``large``.

``--cores CPUS`` (a list such as ``0-20`` or ``0,2,4-7``) checks the
selected entries side by side instead of one at a time. Each entry takes as
many of those CPUs as its input has MPI ranks (``n_sessions`` + 1, or the
ranks of the variant its ``require.same_events`` names, if more) and is
checked by a run of this script on that entry alone, so its verdict and its
output are those of a run one at a time. Entries start longest recorded
wall time first, whenever enough CPUs are free. On Linux each entry is pinned
to its CPUs (``taskset``, with ``mpirun --bind-to none``); macOS cannot pin,
so there the list only bounds how many ranks run at once. The exit status is
1 if an entry's was anything but 0 or 3, else 3 if one was 3, else 0. A
packed run holds ``LOCK`` and refuses to start (exit status 2) while another
holds it, or while the load average over the last minute is above the
number of CPUs not asked for. ``--update`` runs one at a time.

``SKIPPED`` lists entries that are skipped everywhere (default, named,
``--all``, ``--update``, ``--dry-check``), with the reason printed. A skip is
not a verdict and leaves the exit status alone: naming only skipped entries
runs nothing, says so, and exits 0.

``--update`` refuses an entry when a core counter is missing from some
retained run, warns when a non-core counter is (it is left out), and prints a
notice when the new entry keeps fewer runs than the one it replaces.

When a cached event fails endpoint validation, the summary gives the total and
any failures the engine attributed to a particular entry source.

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
Older recordings grouped refused cache hits and recycled rows with unrefined
rows. An exact comparison to such a recording uses their combined count.

Usage, from anywhere in the repository::

    python scripts/examples_ratchet.py                # every example but the large set
    python scripts/examples_ratchet.py --smoke        # one entry per code path
    python scripts/examples_ratchet.py --large        # the production-size entries
    python scripts/examples_ratchet.py --all          # every baseline example
    python scripts/examples_ratchet.py NAME [NAME ...]  # examples or variants
    python scripts/examples_ratchet.py --update       # rewrite their baseline
    python scripts/examples_ratchet.py --update --runs 1 NAME
    python scripts/examples_ratchet.py --strict       # also repeat a seed (diagnostic)
    python scripts/examples_ratchet.py --dry-check    # stored records, no run
    python scripts/examples_ratchet.py --cores 0-20   # side by side on CPUs 0-20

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

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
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


def load_variants() -> dict[str, dict]:
    """Return the variants of ``scripts/ratchet_variants.json`` by name."""
    return json.loads(VARIANTS.read_text())["variants"] if VARIANTS.is_file() else {}


def is_known(name: str) -> bool:
    """Whether ``name`` is an example folder or a variant of one."""
    variant = load_variants().get(name)
    return (EXAMPLES / (variant["base"] if variant else name)).is_dir()


def missing_need(name: str) -> tuple[str, str] | None:
    """Return whether a variant's ``needs`` is unmet in this checkout, and why.

    ``("skip", reason)`` when the optional part is not built, ``("error",
    reason)`` when it is there but unusable (a library that does not load or
    lacks a function pyKMC calls), None when the need is met or there is none.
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


def run_example(
    name: str,
    steps: int,
    folder: Path,
    mpirun: str,
    timeout: int,
    seed: int | None = None,
    cpus: str | None = None,
) -> dict:
    """Run one example or variant for ``steps`` steps in ``folder``; return what it did.

    ``seed``, if given, sets ``[Control] seed``. ``cpus``, if given (Linux,
    one entry of a packed run), pins the run to those CPUs with ``taskset``;
    ``--bind-to none`` keeps Open MPI from binding the ranks outside them.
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
    if cpus:
        command = ["taskset", "-c", cpus, mpirun, "--bind-to", "none", *command[1:]]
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
        moved = frozen_displacement(folder, frozen)
        result["frozen_displacement"] = moved
        if moved is None:
            problems.append("frozen atoms: no orthogonal trajectory to check")
        elif moved > FROZEN_TOLERANCE:
            problems.append(f"frozen atoms moved by up to {moved:.3g} A")
    result["seed"] = seed
    result["platform"] = platform_of(folder, mpirun, ranks)
    result["ranks"] = ranks
    result["selections"] = read_selections(folder)
    result["steps"] = steps
    problems += requirement_problems(variant.get("require", {}), result, seed)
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


def record(result: dict, expected: dict | None = None) -> dict:
    """Return a seed's exact-repeat record, using older refusal counts if expected."""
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
    """Return each catalogued reference event's barrier and saddle coordinates.

    Read from ``reference_table.pickle``, ordered by ``idx_ref``; coordinates
    are rounded to 1e-6 A, barriers to 1e-7 eV. Empty if the file is missing.
    """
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


def saddle_problems(result: dict, expected: dict) -> list[str]:
    """Compare a run's catalogued saddles and dimer searches with a recorded seed.

    Reference events and the number of searches must be equal; barriers and
    saddle energies within ``BARRIER_TOLERANCE``, coordinates within
    ``SADDLE_TOLERANCE`` and each search's force calls within
    ``SEARCH_CALLS_TOLERANCE`` (relative, at least one call).
    """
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
        if finite(energy, recorded_energy):
            if abs(energy - recorded_energy) > BARRIER_TOLERANCE:
                problems.append(
                    f"dimer search {number}: saddle energy {energy}, "
                    f"recorded {recorded_energy}"
                )
        elif (energy is None) != (recorded_energy is None):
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
        first, force_calls, force_call_searches, counts, refinements_run, cache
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
    force_calls: int,
    force_call_searches: int,
    counts: dict,
    refinements_run: int | None,
    cache: dict,
) -> dict:
    """Return the counters of a run from its first step row and its totals."""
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
        if cache.get("worst_audit_error") is not None:
            counters["cache_worst_audit_error"] = round(cache["worst_audit_error"], 7)
    return counters


def recycled_rows(folder: Path) -> int:
    """Return how many rows of ``pykmc.events``, over the steps, recycling carried.

    A carried refined row is marked ``RT`` in the last column. Zero if the
    file is missing.
    """
    path = folder / "pykmc.events"
    lines = path.read_text().splitlines() if path.is_file() else []
    return sum(1 for line in lines if line.split()[-1:] == ["RT"])


def read_selections(folder: Path) -> list[dict]:
    """Return the event each step selected, from ``pykmc.events``.

    One ``{"step", "atom", "ref"}`` per step: the central atom and the
    reference event of the row ``Selected=`` names in the step's table of
    applicable events. Empty if the file is missing.
    """
    path = folder / "pykmc.events"
    selections: list[dict] = []
    step = selected = None
    for line in path.read_text().splitlines() if path.is_file() else []:
        fields = line.split()
        if line.startswith("#Step:"):
            step, selected = int(fields[1]), None
        elif "Applicable Events (Selected=" in line:
            selected = line.split("Selected=")[1].split(")")[0]
        elif selected is not None and fields and fields[0] == selected:
            atom, ref = int(fields[2]), int(fields[3])
            selections.append({"step": step, "atom": atom, "ref": ref})
            selected = None
    return selections


def row_field(fields: list[str], index: int, kind: type) -> float | int | None:
    """Return field ``index`` of a step row as ``kind``, None if absent or unreadable.

    A non-finite number (``nan``, ``inf``) counts as unreadable.
    """
    try:
        value = kind(fields[index])
    except (IndexError, ValueError):
        return None
    return value if math.isfinite(value) else None


def event_trace(rows: list[str], selections: list[dict] | None) -> list[dict]:
    """Return each step's hop, time draw and state from its ``pykmc.out`` row.

    ``rows`` are the run's step rows (Step, dT, T, E, Ea, Ref, k_evt, k_tot,
    drmax, drtot, Nmoved). ``draw`` is ``dT * k_tot`` (s * ps-1, times 1e12),
    the ``-ln(1 - u)`` of the step's time draw ``u``. ``atom`` and ``event``
    come from ``selections``. A value that is absent or unreadable is None.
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
    """Compare two runs' hops, time draws and step states step by step.

    Rows are paired in order. The step number and the hop (``ref``,
    ``nmoved``, ``atom``, ``event``) must be equal, the time
    draw equal within ``DRAW_TOLERANCE`` (relative), and the barrier, energy,
    drmax and drtot within ``EVENT_BOUNDS``. Return the differences and,
    separately, what could not be compared (a run without step rows, or a
    value absent or unreadable in either run, such as the selected events of
    a missing ``pykmc.events``).
    """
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
    """Return the smallest success count still consistent with the baseline.

    The baseline rate is taken as ``(successes + 1) / (total + 2)``, so that a
    baseline of 38 out of 38 does not turn a single failure into an error. The
    count may then fall ``SIGMAS`` binomial standard deviations below its mean.
    """
    rate = (successes + 1) / (total + 2)
    spread = math.sqrt(new_total * rate * (1 - rate))
    return max(0, math.ceil(new_total * rate - SIGMAS * spread))


def finite(*values: float | None) -> bool:
    """Whether every value is a finite number (None is not)."""
    return all(v is not None and math.isfinite(v) for v in values)


def floor_of(name: str, centre: float) -> float:
    """Return a counter's tolerance floor at ``centre``, in the counter's units.

    A count floor ``(fraction, least)`` is converted to counts here,
    ``max(least, fraction * |centre|)``, so the tolerance is max(spread, floor)
    in one unit. A counter not in ``COUNTERS`` has no floor.
    """
    floor = COUNTERS.get(name, ("spread", 0.0))[1]
    if isinstance(floor, tuple):
        fraction, least = floor
        return max(least, fraction * abs(centre))
    return floor


def floors(results: list[dict]) -> dict[str, tuple[str, float]]:
    """Return each counter's spread rule and its floor at the runs' median.

    The median is taken without overflow (the middle pair halved first).
    """
    measured = {}
    for name, (rule, _) in COUNTERS.items():
        values = sorted(r["counters"][name] for r in results if name in r["counters"])
        middle = len(values) // 2
        if not values:
            centre = 0.0
        elif len(values) % 2:
            centre = values[middle]
        else:
            centre = values[middle - 1] / 2 + values[middle] / 2
        measured[name] = (rule, floor_of(name, centre))
    return measured


def coverage_gaps(expected: dict) -> list[str]:
    """List the ``CORE_COUNTERS`` an entry holds no value for: missing coverage.

    An entry recorded before the counters existed holds none of them.
    """
    if not expected:
        return ["the entry has no counters: " + ", ".join(CORE_COUNTERS) + " unchecked"]
    absent = [name for name in CORE_COUNTERS if name not in expected]
    return [f"core counter(s) {', '.join(absent)}: no baseline value"] if absent else []


def unbaselined(counters: dict, expected: dict) -> list[str]:
    """List the non-core counters a run measured that its entry has no value for.

    A note, not gated: such a counter (``refinements_run``, ``cache_*``) is
    checked once the entry is re-recorded. A missing core counter is coverage
    (``coverage_gaps``); a counter the entry holds but the run lacks fails in
    ``compare_counters``.
    """
    absent = [
        name
        for name in COUNTERS
        if name in counters and name not in expected and name not in CORE_COUNTERS
    ]
    if not absent:
        return []
    return [f"{', '.join(absent)}: measured, no baseline value (not gated)"]


def compare(result: dict, baseline: dict) -> list[str]:
    """List what a run did worse than its baseline entry."""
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

    A tolerance rounded down can fail the very runs it was measured on: a
    1.2e-6 eV spread must give 2e-6, not 1e-6. Working on the shortest
    decimal repr keeps a float already on the grid where it is: scaling in
    binary does not, since ``0.000123 * 1e6`` is 123.00000000000001 and
    ``math.ceil`` of it is 124. An int or a :class:`~fractions.Fraction` is
    taken exactly, and one a float cannot hold (an int above 2**53) gives the
    next float up, never the one below. The decimal context is widened to the
    digits ``places`` asks for. A negative ``places`` rounds up to tens,
    hundreds, ...

    Raises
    ------
    ValueError
        If ``value`` is not finite, ``places`` is past :data:`MAX_PLACES`
        either way, or the rounded value overflows a float.

    """
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"cannot round a non-finite tolerance: {value!r}")
    if not -MAX_PLACES <= places <= MAX_PLACES:
        raise ValueError(f"places = {places}: must be within +/-{MAX_PLACES}")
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


def deviation(value: float, centre: float) -> float | Fraction:
    """Return ``|value - centre|``: exactly for an int counter, as floats otherwise.

    An int counter above 2**53 loses units in float arithmetic, so it is
    taken as a :class:`~fractions.Fraction`; a float counter keeps its float
    difference, whose repr :func:`ceil_places` rounds on.
    """
    if isinstance(value, float):
        return abs(value - centre)
    return abs(Fraction(value) - Fraction(centre))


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
    return low / 2 + high / 2


def measure_tolerances(results: list[dict]) -> dict:
    """Return each counter's median and its tolerance, measured on ``results``.

    The tolerance is taken from the median as stored (rounded to 7 decimals),
    the value :func:`compare_counters` checks against. A "spread" tolerance is
    the largest deviation from it, a "sigma" one ``SIGMAS`` standard
    deviations but never less than that deviation; both are rounded up, then
    widened by a float step while :func:`compare_counters`'s own float
    arithmetic would fail a run, so every run of the pool passes its entry.

    Raises
    ------
    ValueError
        If a counter has a non-finite value or an integer one above 2**53, or
        its tolerance overflows a float.

    """
    # Before the floors, whose median would overflow on an int past the float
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
    for name, (rule, precision) in floors(results).items():
        values = [r["counters"][name] for r in results if name in r["counters"]]
        if not values or len(values) < len(results):
            continue
        centre = round(median(values), 7)
        spread = max(deviation(v, centre) for v in values)
        if rule == "sigma" and len(values) > 1:
            spread = max(spread, SIGMAS * statistics.stdev(values))
        entry = {
            "value": centre,
            "tolerance": ceil_places(max(spread, precision)),
            "runs": len(values),
        }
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


def pool(steps: int, results: list[dict]) -> dict:
    """Pool several runs of one example into a baseline entry.

    The entry keeps the runs of ``pairwise_majority`` and adds up their
    counts; its first barrier is that of the first kept run in recording
    order. It holds ``problems`` instead if there is no such majority.
    """
    kept = pairwise_majority(results)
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
    """Return the counters an entry pooled from ``kept`` would lack.

    (core counters missing from any retained run, non-core counters present in
    some retained runs but not all). ``measure_tolerances`` leaves both out.
    """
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

    Every kept barrier is within ``BARRIER_TOLERANCE`` of every other kept
    one (not linked through a chain of neighbours), by the same float test as
    every other barrier check, ``abs(a - b) <= BARRIER_TOLERANCE``: a window
    holds the barriers ``b >= low`` with ``b - low`` within the tolerance, not
    ``b <= low + BARRIER_TOLERANCE``, which admits 0.505 above 0.5 although
    ``abs(0.505 - 0.5)`` exceeds 0.005 in floats. The set is the largest
    such one; it must hold more than half the runs, hence at least two of two
    or more (a ``--runs 1`` update keeps its one run). Two different largest
    sets of the same size are a tie, not a majority: None, as when there is no
    majority. No tie-break rule is needed: a tie writes nothing.
    """
    barriers = [r["first_barrier"] for r in results]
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
    """Return the declared seeds, extended with the next unused ones to ``runs``."""
    schedule = list(seeds)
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
    """Name all three barriers when the automatic extra run left no majority.

    Without an extra run (``extra`` false) the entry is returned as it is.
    """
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
        result = run_example(name, steps, folder, args.mpirun, args.timeout)
        print(f"{name}, run {number}: {summary(result)}")
        if result["problems"]:
            return {"problems": result["problems"]}
        results.append(result)
    extra = needs_third_run(results, args.runs)
    if extra:
        barriers = [r["first_barrier"] for r in results]
        print(f"    the two runs disagree on the first barrier {barriers}: run 3 added")
        result = run_example(
            name, steps, scratch / f"{name}_3", args.mpirun, args.timeout
        )
        print(f"{name}, run 3: {summary(result)}")
        if result["problems"]:
            return {"problems": result["problems"]}
        results.append(result)
    return without_majority(pool(steps, results), results, extra)


def seeded_entry(
    name: str, seeds: list[int], steps: int, scratch: Path, args: argparse.Namespace
) -> dict:
    """Run each seed twice and record it, exact or not, with tolerances across seeds.

    At least ``args.runs`` seeds run (``seed_schedule``). The tolerances are
    measured on the first run of each seed, over the seeds that agree on the
    first barrier (``pool``). A seed outside that majority is kept with
    ``"kept": false`` and never checked. The second run of a seed only marks
    it exact; it adds no seed variation to the pool.
    """
    results, seeded, extra = [], {}, False
    schedule = seed_schedule(seeds, args.runs)
    while len(results) < len(schedule):
        seed = schedule[len(results)]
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
        if len(results) == len(schedule) and needs_third_run(results, args.runs):
            extra = True
            schedule = seed_schedule(schedule, 3)
            barriers = [r["first_barrier"] for r in results]
            print(
                f"    seeds {schedule[:2]} disagree on the first barrier {barriers}: "
                f"seed {schedule[2]} added"
            )
    entry = without_majority(pool(steps, results), results, extra)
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
    """Run one recorded seed once; return (failed, differs from baseline).

    The verdict is the tolerance comparison, the hard checks and, for a
    variant with ``require.same_events``, the event comparison, on every
    platform. A different platform or an inexact recording is reported but
    never skips the comparison or fails the run, and repeating the recorded
    record exactly does not replace the comparison. With ``--strict`` the
    seed is run a second time as a diagnostic that does not change the verdict.

    The seed run is the first kept seed in the entry's recording order (the
    declared seed schedule), whatever its ``exact`` flag or the platform:
    neither may choose what is checked. One seed keeps a check at one run
    (a Fe bivacancy run takes minutes); the tolerances already span the
    recorded seeds.
    """
    kept = {seed: item for seed, item in baseline["seeds"].items() if item["kept"]}
    if not kept:
        gap = "no kept seed to run: every recorded seed was left out"
        print(f"{name}: MISSING COVERAGE\n    missing coverage: {gap}")
        args.missing.append(f"{name}: {gap}")
        return False, False
    seed = next(iter(kept))
    steps = baseline["steps"]
    folder = scratch / f"{name}_seed{seed}"
    result = run_example(
        name, steps, folder, args.mpirun, args.timeout, int(seed), args.pin
    )
    args.seeded_runs[(name, int(seed), steps)] = result
    problems = result["problems"] or compare(result, baseline)
    expected = baseline.get("counters", {})
    gaps = [] if result["problems"] else coverage_gaps(expected)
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
    report(name, problems, gaps, result, notes)
    args.missing += [f"{name}: {gap}" for gap in gaps]
    print(f"    {provenance(result, baseline, kept[seed], seed)}")
    if args.strict:
        repeat = run_example(
            name,
            steps,
            scratch / f"{name}_seed{seed}_repeat",
            args.mpirun,
            args.timeout,
            int(seed),
            args.pin,
        )
        differences = record_differences(record(result), record(repeat))
        print(
            "    --strict diagnostic (no verdict): the repeat of seed "
            f"{seed} {'differs' if differences else 'matches exactly'}"
        )
        for line in differences:
            print(f"        {line}")
    return bool(problems), bool(problems) and not result["problems"]


def report(
    name: str,
    problems: list[str],
    gaps: list[str],
    result: dict,
    notes: list[str] = (),
) -> None:
    """Print a check's verdict, its problems, its missing coverage and its notes."""
    verdict = "FAILED" if problems else "MISSING COVERAGE" if gaps else "ok"
    print(f"{name}: {verdict} ({summary(result)})")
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
    expected = item.get("record")
    repeat = record(result, expected) == expected if expected is not None else None
    record_note = {
        True: "repeats the recorded record",
        False: "differs from the recorded record",
        None: "no recorded record",
    }[repeat]
    exact = "exact" if item.get("exact") else "not exact"
    return f"seed {seed} ({exact} when recorded): {platform_note}; {record_note}"


def record_differences(first: dict, second: dict) -> list[str]:
    """List the fields, rows and cache counts where two records differ."""
    lines = []
    for key in sorted(set(first) | set(second)):
        a, b = first.get(key), second.get(key)
        if a == b:
            continue
        if key == "rows" and isinstance(a, list) and isinstance(b, list):
            for number in range(max(len(a), len(b))):
                row_a = a[number] if number < len(a) else None
                row_b = b[number] if number < len(b) else None
                if row_a != row_b:
                    lines.append(f"row {number + 1}: {row_a} | {row_b}")
        elif isinstance(a, dict) and isinstance(b, dict):
            lines += [
                f"{key}.{k}: {a.get(k)} | {b.get(k)}"
                for k in sorted(set(a) | set(b))
                if a.get(k) != b.get(k)
            ]
        else:
            lines.append(f"{key}: {a} | {b}")
    return lines


def same_events(
    name: str, spec: dict, result: dict, scratch: Path, args: argparse.Namespace
) -> tuple[list[str], list[str]]:
    """Compare a seeded run's events with ``spec["entry"]`` run with its seed here.

    The other variant's run is reused if this invocation already ran it with
    the same seed and steps. Return (differences, missing coverage); a run of
    the other variant that fails is missing coverage, not a pass.
    """
    other, seed, steps = spec["entry"], result["seed"], result["steps"]
    sibling = args.seeded_runs.get((other, seed, steps))
    if sibling is None:
        print(f"    running {other}, seed {seed}, to compare the events with")
        folder = scratch / f"{other}_seed{seed}_for_{name}"
        sibling = run_example(
            other, steps, folder, args.mpirun, args.timeout, seed, args.pin
        )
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

    A run that completes but compares badly is repeated once, since the
    searches are random, and so is one that stops because no search of the
    first step found an event. A run that crashes is not repeated. A seeded
    variant is checked by ``check_seeded``.
    """
    if "seeds" in baseline:
        return check_seeded(name, baseline, scratch, args)
    for again in ("", "_again"):
        folder = scratch / (name + again)
        result = run_example(
            name, baseline["steps"], folder, args.mpirun, args.timeout, None, args.pin
        )
        crashed = bool(result["problems"]) and not result.get("no_events")
        problems = result["problems"] or compare(result, baseline)
        expected = baseline.get("counters", {})
        gaps = [] if result["problems"] else coverage_gaps(expected)
        report(name, problems, gaps, result, unbaselined(result["counters"], expected))
        if not problems or crashed or again:
            break
        print("    searches are random: running it a second time")
    args.missing += [f"{name}: {gap}" for gap in gaps]
    if args.strict:
        print("    --strict diagnostic: an unseeded entry has no seed to repeat")
    return bool(problems), bool(problems) and not crashed


def smoke_check(
    name: str, baseline: dict, scratch: Path, args: argparse.Namespace
) -> tuple[bool, bool]:
    """Run an entry under the smoke verdict; return (failed, differs from baseline).

    The verdict is the run's own problems and the first barrier; the counters
    are printed as notes. A run whose first event was not found runs once
    more, a seeded entry with its next kept seed (the same one if it has one).
    A smoke failure never asks for ``--update``.
    """
    seeds = [int(s) for s, item in baseline.get("seeds", {}).items() if item["kept"]]
    if "seeds" in baseline and not seeds:
        gap = "no kept seed to run: every recorded seed was left out"
        print(f"{name}: MISSING COVERAGE\n    missing coverage: {gap}")
        args.missing.append(f"{name}: {gap}")
        return False, False
    tries = (seeds * 2)[:2] if seeds else [None, None]
    for again, seed in enumerate(tries):
        label = name + ("" if seed is None else f"_seed{seed}") + ("_again" * again)
        result = run_example(
            name,
            baseline["steps"],
            scratch / label,
            args.mpirun,
            args.timeout,
            seed,
            args.pin,
        )
        barrier = [] if result["problems"] else barrier_problems(result, baseline)
        problems = result["problems"] or barrier
        counters = [] if result["problems"] else counter_problems(result, baseline)
        report(name, problems, [], result, [f"not judged: {c}" for c in counters])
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
    parser.read(input_file(EXAMPLES / variant.get("base", name)))
    set_keys(parser, variant.get("set", {}))
    return int(parser["Control"].get("n_sessions", "1")) + 1


def take_lock():
    """Hold ``LOCK`` for this process and return its file, or None if another holds it.

    The lock goes when the process ends, however it ends.
    """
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
    """Say why the machine is too busy to give runs ``cores`` CPUs, or None.

    Busy is a load average over the last minute above the CPUs not asked for.
    """
    load, total = os.getloadavg()[0], os.cpu_count() or 1
    if load <= total - cores:
        return None
    return (
        f"load average {load:.1f} over the last minute, above the "
        f"{total - cores} of {total} CPUs that --cores leaves free"
    )


def packed(names: list[str], entries: dict[str, dict], args: argparse.Namespace) -> int:
    """Check ``names`` side by side on ``args.cores``; return the exit status.

    Each entry is checked by a run of this script on that entry alone, with
    its share of the CPUs, and its output is printed when it ends.
    """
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
            command += ["--smoke"] * args.smoke + ["--strict"] * args.strict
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

    The counters come from the record's first step row and totals, by the code
    a run's are read with. The force calls per search are the total over the
    searches: equal to a run's mean when every search reports its force calls.
    There is no ``pykmc.events`` in a record, so the selected atoms are unknown.
    """
    stored = item["record"]
    counts = {key: stored[key] for key in COUNT_KEYS}
    first = stored["rows"][0].split() if stored["rows"] else []
    calls = stored.get("force_calls") or 0
    cache = stored.get("cache") or {}
    counters = run_counters(
        first,
        calls,
        stored["searches"] if calls else 0,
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
    """Compare every stored seed record with its own entry under the current gate.

    Nothing runs. Each kept seed's record must pass the entry's tolerances,
    success limits and ``require`` bounds; ``require.same_events`` is compared
    on the stored step rows of both variants (the selected atoms are not
    stored: missing coverage), and so is a counter the record cannot give
    (``refinements_run`` without the cache). An entry lacking counters is
    missing coverage, and an entry without seeds has no stored run to compare.
    Return the exit status as ``main`` does.
    """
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
            print(f"{name}: MISSING COVERAGE\n    missing coverage: {gap}")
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
            problems = compare(result, {**baseline, "counters": recorded})
            problems += requirement_problems(require, result, int(seed))
            gaps = coverage_gaps(expected)
            gaps += [f"{n}: not in the stored record" for n in unrecorded]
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
            verdict = "FAILED" if problems else "MISSING COVERAGE" if gaps else "ok"
            print(f"{name}, seed {seed}: {verdict} (stored record)")
            for line in problems:
                print(f"    {line}")
            for gap in gaps:
                print(f"    missing coverage: {gap}")
            for note in notes:
                print(f"    note: {note}")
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
        "--strict",
        action="store_true",
        help="same-machine repeatability diagnostic: run the checked seed of a "
        "seeded variant a second time and list where the two runs differ; it "
        "never changes the verdict, which is always the tolerance gate",
    )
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
