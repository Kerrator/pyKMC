"""Replay a cache-off run's record through the event cache, for a grid of radius and position_tol.

A run with ``[EventCache] record = True`` (and the cache off) writes the
folder ``event_cache_record``, one file per step (``pykmc.event_cache_record``).
For each setting of the grid this script builds the real ``EventCache`` and
gives it the record in the order a cache-on run would: per step, the lookup
before every refinement, then the store after every refinement that missed,
then the purge of the reference rows whose events failed. The atoms around
each site come from the step's positions through ``EventCache.sphere``, as in a
cache-on run. Each refinement in the record is the audit of the hit that would
have replaced it. Entries come from refined events only (``search``,
``reverse`` and ``reverse_from_hits`` off); ``centre``, ``lookup_centre``,
``orientation`` and ``max_entries`` are the recorded run's.

The default grid: ``radius`` at ``[AtomicEnvironment] rcut`` (the floor of an
entry's radius), at every whole angstrom above it, and at the largest radius
the cell allows (below half its narrowest periodic width); ``position_tol``
0.01, 0.02, 0.05 and 0.1 A.

Per setting it prints the refined events stored and those refused for an atom
outside the sphere (``outside``, and ``outside %``: the share the run's warning
reads), the hits (refinements a cache-on run skips), the refinements it still
runs (``run``) and the share saved, the worst error of a hit against the
recorded refinement (``worst meV``), the hits whose recorded refinement failed
(``failed``: no error is known for them), the entries stored at the end and
the mean lookup time. Per tolerance, the smallest radius that stores half, 90 % and all
of the refined events, in an empty cache.

The recommendation: among the settings whose worst error is under half the
line (``--line``, default 2.5 meV), the one that runs the fewest refinements;
ties go to the smaller tolerance, then the smaller radius. It is printed after
each recorded step and flagged as not settled if it changed in the last
``--settle`` steps: record more steps. The refinement's own noise is read
from the worst error at the largest radius, with the smallest tolerance that
has a hit there; when it is already over half the line, nothing is
recommended. The script also says
when a limit decides the answer (the cell's width, or the rcut floor) and when
no setting passes.

Usage, from anywhere::

    python scripts/event_cache_replay.py RUN_FOLDER/event_cache_record
    python scripts/event_cache_replay.py RECORD --radii 10 12 --tols 0.02
    python scripts/event_cache_replay.py RECORD --json replay.json   # every count, per step
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # this checkout's pyKMC, whatever is installed

from pykmc.config import EventCacheConfig  # noqa: E402
from pykmc.event_cache import EventCache, Sphere  # noqa: E402
from pykmc.event_cache_record import RECORD_FOLDER, read_step  # noqa: E402

TOLS = (0.01, 0.02, 0.05, 0.1)
LINE = 2.5  # meV: ruling 4 of the event cache tracker
SETTLE = 3  # steps the recommendation must hold
SHARES = (0.5, 0.9, 1.0)
# Counts summed over the steps for the table and the JSON totals
SUMMED = (
    "hits",
    "misses",
    "stored",
    "not_stored_outside",
    "not_stored_duplicate",
    "not_stored_full",
    "purged",
    "audited",
    "audit_failed",
)


# `EventCache` refuses a radius of half the cell width or more along a periodic
# axis: the largest radius of the grid is this far (A) below that.
CELL_SLACK = 1e-6
# Header values every step file of one record must share
HEADER = ("cell", "pbc", "rcut", "saddle_disp_thr")


def cell_limit(cell: np.ndarray, pbc: np.ndarray) -> float:
    """Return the largest cache radius the cell allows, A (inf with no periodic axis)."""
    cell = np.asarray(cell, dtype=float)
    volume = abs(np.linalg.det(cell))
    widths = [
        volume / np.linalg.norm(np.cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3]))
        for axis in range(3)
        if pbc[axis]
    ]
    return min(widths) / 2 - CELL_SLACK if widths else np.inf


def default_radii(rcut: float, limit: float) -> list[float]:
    """Return `rcut`, every whole angstrom above it below `limit`, and `limit`."""
    radii = [rcut] + [float(r) for r in range(math.floor(rcut) + 1, math.ceil(limit))]
    if limit - radii[-1] > 1e-3:
        radii.append(limit)
    return radii


def new_setting(config: dict, radius: float, tol: float, header: dict) -> dict:
    """Return a setting's state: its cache, an empty probe cache and its counts."""
    values = {
        **config,
        "enabled": True,
        "record": False,
        "audit": False,
        "search": False,
        "reverse": False,
        "reverse_from_hits": False,
        "radius": radius,
        "position_tol": tol,
    }
    caches = [
        EventCache(
            EventCacheConfig(**values),
            header["saddle_disp_thr"],
            header["cell"],
            header["pbc"],
            header["rcut"],
        )
        for _ in range(2)
    ]
    return {
        "radius": radius,
        "tol": tol,
        "cache": caches[0],
        "probe": caches[1],
        "steps": [],
        "rows": 0,
        "fits": [],
        "lookup_seconds": 0.0,
        "history": [],
    }


def replay_step(setting: dict, step: dict) -> None:
    """Give one step's record to a setting's cache, as a cache-on run would."""
    cache, probe = setting["cache"], setting["probe"]
    rows = step["refinements"]
    # One sphere per move atom and step, as `Refinement` keeps them
    spheres: dict[int, Sphere] = {}

    def sphere_of(atom: int) -> Sphere:
        if atom not in spheres:
            spheres[atom] = cache.sphere(step["positions"], step["types"], atom)
        return spheres[atom]

    hits = []
    for row in rows:
        sphere = sphere_of(row["atom"])
        start = time.perf_counter()
        hits.append(
            cache.lookup(
                row["reference"],
                sphere,
                row["neighbors"],
                row["final_displacements"],
                copy=row["copy"],
                saddle_displacements=row["saddle_guess"],
                barrier=row["reference_barrier"],
            )
        )
        setting["lookup_seconds"] += time.perf_counter() - start
    for row, hit in zip(rows, hits, strict=True):
        sphere = sphere_of(row["atom"])
        arguments = None
        if row["stored"]:
            saddle = np.zeros((len(step["positions"]), 3))
            saddle[row["saddle_atoms"]] = row["saddle_displacements"]
            arguments = (
                row["reference"],
                sphere,
                row["neighbors"],
                row["final_displacements"],
                saddle,
                row["refined_barrier"],
            )
            # Would an empty cache store it at this radius?
            probe.entries.clear()
            before = probe.counts["stored"]
            probe.store(*arguments)
            setting["fits"].append(probe.counts["stored"] > before)
        if hit is not None:
            refined = row["refined_barrier"]
            cache.record_audit(
                row["atom"],
                row["reference"],
                hit.barrier,
                refined if np.isfinite(refined) else None,
            )
        elif arguments is not None:
            cache.store(*arguments)
    cache.purge(step["purged"])
    info = cache.take_step_info()
    info["step"] = step["step"]
    setting["steps"].append(info)
    setting["rows"] += len(rows)
    hits_so_far = sum(s["hits"] for s in setting["steps"])
    worst = [
        s["worst_audit_error"] for s in setting["steps"] if "worst_audit_error" in s
    ]
    setting["history"].append(
        {
            "step": step["step"],
            "refinements": setting["rows"],
            "hits": hits_so_far,
            "run": setting["rows"] - hits_so_far,
            "worst": max(worst) if worst else None,
            "failed": sum(s["audit_failed"] for s in setting["steps"]),
        }
    )


def recommend(settings: list[dict], index: int, threshold: float) -> dict:
    """Return the recommendation from the record up to the `index`-th step.

    ``noise`` is the worst error at the largest radius, with the smallest
    tolerance that has a hit there (None without one); ``setting`` is None when
    the noise is over `threshold`, no setting passes or none has a hit.
    """
    largest = max(s["radius"] for s in settings)
    at_largest = sorted(
        (s for s in settings if s["radius"] == largest), key=lambda s: s["tol"]
    )
    noisy = next(
        (s for s in at_largest if s["history"][index]["worst"] is not None),
        at_largest[0],
    )
    noise = noisy["history"][index]["worst"]
    verdict = {
        "noise": noise,
        "noise_setting": (noisy["radius"], noisy["tol"]),
        "largest_best": min(
            (
                s["history"][index]["worst"]
                for s in at_largest
                if s["history"][index]["worst"] is not None
            ),
            default=None,
        ),
    }
    if noise is not None and noise >= threshold:
        return {**verdict, "setting": None, "why": "noise"}
    passing = [
        s
        for s in settings
        if s["history"][index]["worst"] is None
        or s["history"][index]["worst"] < threshold
    ]
    if not passing:
        return {**verdict, "setting": None, "why": "none passes"}
    best = min(
        passing, key=lambda s: (s["history"][index]["run"], s["tol"], s["radius"])
    )
    if best["history"][index]["hits"] == 0:
        return {**verdict, "setting": None, "why": "no hit"}
    return {**verdict, "setting": best, "why": None, **best["history"][index]}


def totals(setting: dict) -> dict:
    """Return a setting's counts over the whole record."""
    out = {key: sum(info.get(key, 0) for info in setting["steps"]) for key in SUMMED}
    worst = setting["history"][-1]["worst"] if setting["history"] else None
    refused = out["stored"] + out["not_stored_outside"]
    out.update(
        refinements=setting["rows"],
        run=setting["rows"] - out["hits"],
        worst_audit_error=worst,
        entries=setting["steps"][-1]["entries"] if setting["steps"] else 0,
        outside_share=out["not_stored_outside"] / refused if refused else 0.0,
        fits_share=float(np.mean(setting["fits"])) if setting["fits"] else None,
        lookup_seconds=setting["lookup_seconds"],
    )
    return out


def coverage(settings: list[dict], tol: float) -> dict:
    """Return, per share of `SHARES`, the smallest radius storing that share at `tol`."""
    rows = sorted((s for s in settings if s["tol"] == tol), key=lambda s: s["radius"])
    found = {}
    for share in SHARES:
        found[share] = next(
            (
                s["radius"]
                for s in rows
                if s["fits"] and np.mean(s["fits"]) >= share - 1e-12
            ),
            None,
        )
    return found


def meV(value: float | None) -> str:
    """Format an error in eV as meV, or '-' for none."""
    return "-" if value is None else f"{1000 * value:.4f}"


def main() -> int:
    """Replay the record for every setting of the grid and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("record", type=Path, help="the record folder, or the run's")
    parser.add_argument("--radii", type=float, nargs="+", help="radii, A")
    parser.add_argument("--tols", type=float, nargs="+", default=TOLS, help="A")
    parser.add_argument("--line", type=float, default=LINE, help="meV (default 2.5)")
    parser.add_argument("--settle", type=int, default=SETTLE, help="steps")
    parser.add_argument("--json", type=Path, help="write every count here")
    args = parser.parse_args()

    folder = args.record
    if (folder / RECORD_FOLDER).is_dir():
        folder = folder / RECORD_FOLDER
    paths = sorted(folder.glob("step_*.npz"))
    if not paths:
        print(f"No step files in {folder}")
        return 2
    first = read_step(paths[0])
    for number, path in enumerate(paths, start=first["step"]):
        if path.name != f"step_{number:06d}.npz":
            print(f"{folder}: the steps are not one run's (expected step {number})")
            return 2
    limit = cell_limit(first["cell"], first["pbc"])
    if args.radii is None and not np.isfinite(limit):
        print("The cell has no periodic axis: give the radii (--radii)")
        return 2
    radii = args.radii or default_radii(first["rcut"], limit)
    threshold = args.line / 2000  # eV
    config = first["config"]
    settings, skipped = [], []
    for radius in radii:
        for tol in args.tols:
            try:
                settings.append(new_setting(config, radius, tol, first))
            except ValueError as error:
                skipped.append(f"radius {radius:g}, position_tol {tol:g}: {error}")
    if not settings:
        print("No setting of the grid fits the cell:", *skipped, sep="\n  ")
        return 2

    history = []
    steps = 0
    for path in paths:
        step = read_step(path)
        if step["config"] != config or any(
            not np.array_equal(step[key], first[key]) for key in HEADER
        ):
            print(f"{path}: another run's cell, rcut or [EventCache] section")
            return 2
        for setting in settings:
            replay_step(setting, step)
        history.append(recommend(settings, steps, threshold))
        steps += 1

    print(
        f"Record: {folder}, {steps} steps, {settings[0]['rows']} refinements; "
        f"rcut {first['rcut']:g} A, cell limit {limit:.2f} A; centre "
        f"{config['centre']}, lookup_centre {config['lookup_centre']}, orientation "
        f"{config['orientation']}"
    )
    print(
        "  entries from refined events only: search, reverse and reverse_from_hits off"
    )
    for line in skipped:
        print(f"  skipped: {line}")
    print(
        f"\n{'radius':>7} {'tol':>5} {'stored':>7} {'outside':>8} {'outside%':>9} "
        f"{'hits':>6} {'run':>6} {'saved%':>7} {'worst meV':>10} {'failed':>7} "
        f"{'entries':>8} {'lookup ms':>10}"
    )
    for setting in sorted(settings, key=lambda s: (s["tol"], s["radius"])):
        t = totals(setting)
        lookups = t["hits"] + t["misses"]
        print(
            f"{setting['radius']:7.2f} {setting['tol']:5.2f} {t['stored']:7d} "
            f"{t['not_stored_outside']:8d} {100 * t['outside_share']:9.1f} "
            f"{t['hits']:6d} {t['run']:6d} "
            f"{100 * t['hits'] / max(t['refinements'], 1):7.1f} "
            f"{meV(t['worst_audit_error']):>10} {t['audit_failed']:7d} "
            f"{t['entries']:8d} "
            f"{1000 * t['lookup_seconds'] / max(lookups, 1):10.3f}"
        )

    print("\nSmallest radius that stores the refined events, in an empty cache:")
    reach = {}
    for tol in args.tols:
        reach[tol] = coverage(settings, tol)
        print(
            f"  position_tol {tol:g}: "
            + ", ".join(
                f"{'all' if share == 1 else f'{100 * share:.0f} %'} from "
                + ("none of the radii" if r is None else f"{r:.2f} A")
                for share, r in reach[tol].items()
            )
        )

    print(
        f"\nRecommendation after each step (worst error under {args.line / 2:g} meV):"
    )
    for verdict, info in zip(history, settings[0]["steps"], strict=True):
        print(f"  step {info['step']}: {describe(verdict)}")
    final = history[-1]
    changed = [
        h["setting"] is not final["setting"] for h in history[-args.settle - 1 : -1]
    ]
    settled = steps > args.settle and not any(changed)
    print(f"\nRecommendation: {describe(final)}")
    if final["setting"] is not None:
        if any(changed):
            print(
                f"  NOT SETTLED: it changed in the last {args.settle} steps; "
                f"record more steps"
            )
        elif not settled:
            print(
                f"  NOT SETTLED: the record has {steps} steps, and the "
                f"recommendation must hold for {args.settle} steps after the "
                f"first; record more steps"
            )
        else:
            print(f"  settled: the same for the last {args.settle + 1} steps")
        notes = limits(final["setting"], radii, limit, first["rcut"], reach)
        for note in notes:
            print(f"  {note}")

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "record": str(folder),
                    "steps": steps,
                    "line_meV": args.line,
                    "cell_limit": limit,
                    "rcut": first["rcut"],
                    "config": config,
                    "skipped": skipped,
                    "settings": [
                        {
                            "radius": s["radius"],
                            "position_tol": s["tol"],
                            "totals": totals(s),
                            "steps": s["steps"],
                        }
                        for s in settings
                    ],
                    "coverage": {
                        str(tol): {str(k): v for k, v in found.items()}
                        for tol, found in reach.items()
                    },
                    "recommendations": [
                        {
                            "step": info["step"],
                            "radius": h["setting"]["radius"] if h["setting"] else None,
                            "position_tol": h["setting"]["tol"]
                            if h["setting"]
                            else None,
                            "noise": h["noise"],
                            "why": h["why"],
                        }
                        for h, info in zip(history, settings[0]["steps"], strict=True)
                    ],
                    "settled": settled,
                },
                indent=1,
            )
            + "\n"
        )
        print(f"\nCounts per step and setting: {args.json}")
    return 0


def describe(verdict: dict) -> str:
    """Say what a recommendation is, or why there is none."""
    noise_radius, noise_tol = verdict["noise_setting"]
    if verdict["why"] == "noise":
        return (
            f"none: the refinement's own noise, {meV(verdict['noise'])} meV at "
            f"radius {noise_radius:.2f} A and position_tol {noise_tol:g} A, is "
            f"already over half the line"
        )
    if verdict["why"] == "none passes":
        return (
            "none: no setting's worst error is under half the line; at the "
            f"largest radius, the cell's limit or the grid's, the best is "
            f"{meV(verdict['largest_best'])} meV"
        )
    if verdict["why"] == "no hit":
        return "none yet: no setting has a hit"
    best = verdict["setting"]
    worst = (
        "no hit"
        if verdict["worst"] is None
        else f"worst error {meV(verdict['worst'])} meV"
    )
    noise = (
        f"no hit at radius {noise_radius:.2f} A and position_tol {noise_tol:g} A to read the noise from"
        if verdict["noise"] is None
        else f"noise {meV(verdict['noise'])} meV"
    )
    return (
        f"radius = {best['radius']:.2f}, position_tol = {best['tol']:g} "
        f"({verdict['run']} of {verdict['refinements']} refinements run, {worst}; "
        f"{noise})"
        + (
            f"; {verdict['failed']} of its hits have a failed refinement and no error"
            if verdict["failed"]
            else ""
        )
    )


def limits(
    best: dict, radii: list[float], limit: float, rcut: float, reach: dict
) -> list[str]:
    """Say which limit, if any, decides the recommended radius."""
    notes = []
    if best["radius"] == max(radii) and abs(best["radius"] - limit) < 1e-3:
        notes.append(
            f"the cell limit decides: the radius must stay below half the cell's "
            f"narrowest periodic width, {limit:.2f} A here; a wider cell might store "
            f"more events"
        )
    if best["radius"] == min(radii) and best["radius"] <= rcut + 1e-9:
        notes.append(
            "the rcut floor decides: an entry's radius is never below rcut (plus "
            "its centre's distance from the move atom), so a smaller radius gives "
            "the same cache"
        )
    if reach[best["tol"]][1.0] is None:
        notes.append(
            f"no radius of the grid stores every refined event at position_tol "
            f"{best['tol']:g}"
        )
    return notes


if __name__ == "__main__":
    sys.exit(main())
