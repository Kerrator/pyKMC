"""Check the records of Cu Frenkel pair runs and tabulate the runs that pass.

    python scripts/collect_cu_pairs.py --out results runs/500K-*/

Finished runs that pass are listed, whatever their outcome. An unfinished folder or a failed
check stops the collection. Kept rows are matched by label only, held lists are not checked,
and steps with a rejection in part. The mean time needs all runs of a temperature recombined
and made with cu_check_paths, no draw flagged or rejected, and all code and libraries known.
The volume needs --bulk-barrier-eV. See docs/cu_frenkel_pairs.md.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

KB = 8.6173303e-05  # eV/K, pykmc.constants.KB
OUTCOMES = (
    "recombined",
    "step_limit",
    "time_limit",
    "initially_perfect",
    "no_events",
    "no_valid_event",
    "unresolved",
    "refused",
    "invalid_clock",
    "ambiguous",
)
# The columns of the per-temperature tables, in their original order
LEGACY = [
    "run_number",
    "perfect_crystal",
    "recombination_distance_A",
    "sia_orientation",
    "sia_vacancy_displacement_A",
    "Ea_last_eV",
    "Ea_prev_eV",
    "dT_last_s",
    "dT_prev_s",
    "T_last_ps",
    "notes",
]
NATIVE = ("lammps", "partn", "ira")
# What a run was made with. One that is missing equals nothing, not even another
IDENTITY = (
    "pykmc_version",
    "code_sha256",
    *(f"{name}_{key}" for name in NATIVE for key in ("sha256", "wrapper_sha256")),
    "potential_sha256",
)
# Runs that differ in one of these are never pooled
SETTINGS = (
    *IDENTITY,
    "fire_mode",
    "neighbor_skin_A",
    "searches_per_label",
    "refine_attempts",
    "refine_evaluations",
    "refine_norm_A",
    "refine_atom_A",
    "retry_evaluations",
    "retry_norm_A",
    "retry_atom_A",
    "refine_thr",
    "refine_all",
    "check_paths",
    "check_rotations",
    "unique_fast",
    "unique_all",
    "hold",
    "mpi_sessions",
    "sites",
    "a_A",
    "k0_ps_inv",
    "kb_eV_K",
)
# Counted again from the steps and compared with the summary of the run
REVIEW = (
    "far_checks",
    "flagged_draws",
    "warned_draws",
    "rejected_placements",
    "failed_placements",
    "removed_paths",
    "settled_placements",
    "restored_paths",
    "merged_paths",
)
# The limits of pykmc.cu_pair
SAME_EV, SAME_A = 0.001, 0.01
MERGE_EV, CLOSE_A, MOVED_A, RETURN_A = 0.005, 0.4, 0.1, 0.05
FAST_EV, ROTATION_EV = 0.16, 0.35
ROTATIONS = ("+x", "-x", "+y", "-y", "+z", "-z")
PEAKS = (
    "peak_unplaced_rate_fraction",
    "peak_unrefined_rate_fraction",
    "peak_warned_rate_fraction",
    "peak_close_saddle_rate_fraction",
    "peak_merged_rate_fraction",
)
COLUMNS = [
    *LEGACY,
    "status",
    "temperature_K",
    "seed",
    "steps",
    *REVIEW,
    *PEAKS,
    "saddle_refined",
    "saddle_distance_A",
    "initial_sha256",
    *SETTINGS,
]


def number(value, name, *, positive=False):
    if (
        type(value) not in (float, int)
        or not math.isfinite(value)
        or value < 0
        or (positive and not value)
    ):
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def agree(actual, expected, name):
    if not math.isclose(number(actual, name), expected, rel_tol=1e-7, abs_tol=1e-300):
        raise ValueError(f"{name}: got {actual}, expected {expected}")


def audit_step(step, index, elapsed, run):
    """Check the draw, its rates and its clock. Return the elapsed time in ps."""
    if type(step["step"]) is not int or step["step"] != index:
        raise ValueError("missing or out-of-order accepted step")
    elapsed += number(step["dt_ps"], "dt_ps")
    agree(step["time_s"], elapsed * 1e-12, "time_s")
    candidates = step["candidates"]
    selected = step["selected"]
    if type(selected) is not int or not 0 <= selected < len(candidates):
        raise ValueError("invalid selected index")
    chosen = candidates[selected]
    for key in ("atom", "reference", "refined"):
        if step[key] != chosen[key]:
            raise ValueError(f"selected {key} mismatch")
    for key in ("rate_ps_inv", "barrier_eV"):
        agree(step[key], chosen[key], key)
    number(step["rate_ps_inv"], "selected rate", positive=True)
    kt = KB * run["temperature_K"]
    for candidate in candidates:
        if candidate["refined"] not in ("T", "F"):
            raise ValueError("a candidate was neither refined nor taken from its event")
        barrier = number(candidate["barrier_eV"], "candidate barrier")
        expected = run["k0_ps_inv"] * math.exp(-barrier / kt)
        agree(candidate["rate_ps_inv"], expected, "candidate Arrhenius rate")
    total = math.fsum(c["rate_ps_inv"] for c in candidates)
    agree(step["total_rate_ps_inv"], total, "total_rate_ps_inv")
    choice, wait = (number(u, "uniform") for u in step["uniforms"])
    if max(choice, wait) >= 1:
        raise ValueError("a random number of the draw is not below 1")
    agree(step["dt_ps"], -math.log(1 - wait) / total, "dt_ps against its random number")
    below = math.fsum(c["rate_ps_inv"] for c in candidates[:selected])
    above = below + chosen["rate_ps_inv"]
    if not below * (1 - 1e-9) <= choice * total <= above * (1 + 1e-9):
        raise ValueError("the random number of the draw selects another event")
    return elapsed


def moved_limit(rotation):
    """Return how far a further refinement may move a saddle: more for a turn."""
    if rotation is None:
        return MOVED_A
    if rotation not in ROTATIONS:
        raise ValueError(f"unknown on-site rotation: {rotation!r}")
    return CLOSE_A


def distance(path, name, limit):
    if number(path[name], name) > limit:
        raise ValueError(f"a removed path is not a copy: {name}")


def check_copy(path):
    """Check the recorded evidence that a removed path is a copy of its kept one."""
    for part in ("source", "saddle", "product"):
        distance(path, f"{part}_max_A", SAME_A)
        distance(path, f"group_{part}_max_A", SAME_A)
    if path["group_rows"] < 2 or path["group_barrier_eV"] > SAME_EV:
        raise ValueError("a removed path belongs to a group that disagrees")
    listed = path["barrier_eV"], path.get("kept_listed_barrier_eV", path["kept_barrier_eV"])  # fmt: skip
    if "refined_barrier_eV" not in path:
        if abs(listed[0] - listed[1]) > SAME_EV:
            raise ValueError("a removed path has another barrier")
        return
    refined = path["refined_barrier_eV"], path["kept_refined_barrier_eV"]
    if abs(refined[0] - refined[1]) > SAME_EV:
        raise ValueError("a removed path has another barrier")
    distance(path, "first_source_max_A", SAME_A)
    distance(path, "first_product_max_A", SAME_A)
    distance(path, "first_saddle_max_A", CLOSE_A)
    # Only the flat saddle of an on-site rotation may move farther than 0.1 A
    if path["rotation"] != path["kept_rotation"]:
        raise ValueError("a removed path is another rotation")
    limit = moved_limit(path["rotation"])
    distance(path, "moved_A", limit)
    distance(path, "kept_moved_A", limit)
    if max(abs(a - b) for a, b in zip(listed, refined, strict=True)) > MERGE_EV:
        raise ValueError("a further refinement left its path")
    if abs(path["kept_barrier_eV"] - refined[1]) > SAME_EV:
        raise ValueError("a kept path has the rate of another barrier")


def check_elsewhere(path):
    """Check that a failed path lies on a rotation's ridge, but starts elsewhere."""
    if min(number(path[k], k) for k in ("clear_A", "parted_A")) <= CLOSE_A:
        raise ValueError("a path that was dropped may start at the current minimum")
    # The predicted product is the kept rotation's own, or that of the next site
    if type(path["predicted_on_site"]) is not bool:
        raise ValueError("the site of a predicted product is not known")
    product = "kept" if path["predicted_on_site"] else "far"
    for name, limit in (
        ("near_side_max_A", SAME_A),
        ("saddle_max_A", CLOSE_A),
        (f"{product}_product_max_A", CLOSE_A),
    ):
        distance(path, name, limit)
    for name in ("far_product_max_A", "kept_product_max_A"):
        number(path[name], name)
    if not path["predicted_rotation"] == path["far_rotation"] == path["kept_rotation"]:
        raise ValueError("the kept path is another rotation than the predicted one")
    barriers = sorted((path["barrier_eV"], path["kept_barrier_eV"]))
    if (
        path["kept_rotation"] not in ROTATIONS
        or barriers[1] - barriers[0] > MERGE_EV
        or not FAST_EV <= path["kept_barrier_eV"] < ROTATION_EV
    ):
        raise ValueError("no rotation is kept for a path that starts elsewhere")


def check_merged(path):
    """Check the evidence for a row that is out, dropped by the engine or replaced."""
    if path["kind"] == "copy":
        check_copy(path)
    elif path["kind"] == "returns":
        distance(path, "source_max_A", SAME_A)
        distance(path, "return_max_A", RETURN_A)
    elif path["kind"] == "rotation":
        for name, limit in (("source", SAME_A), ("saddle", CLOSE_A), ("product", SAME_A)):  # fmt: skip
            distance(path, f"{name}_max_A", limit)
        # The kept row counts as it is drawn, whatever barrier it was listed with
        barriers = sorted((path["barrier_eV"], path["kept_barrier_eV"]))
        if (
            path["rotation"] not in ROTATIONS
            or path["rotation"] != path["kept_rotation"]
            or barriers[1] - barriers[0] > MERGE_EV
            or not FAST_EV <= barriers[0] <= barriers[1] < ROTATION_EV
        ):
            raise ValueError("a merged path is not the same rotation")
    else:
        raise ValueError(f"unknown reason to merge a path: {path['kind']!r}")


def check_settled(entry):
    """Check the recorded limits of a placement settled by a further refinement."""
    if entry.get("refined_again") and entry["outcome"] not in ("unresolved", "elsewhere"):  # fmt: skip
        if number(entry["moved_A"], "moved_A") > moved_limit(entry["rotation"]):
            raise ValueError("a failed placement was settled from another saddle")
        if abs(entry["refined_barrier_eV"] - entry["barrier_eV"]) > MERGE_EV:
            raise ValueError("a failed placement was settled over another barrier")
        if entry.get("retry") == "one step back" and (
            entry["moved_A"] > SAME_A or entry["rotation"] is None
        ):
            raise ValueError("a failed placement was moved to another saddle")


def check_filters(step, run):
    """Check the evidence of removed and merged paths, and look for matching labels."""
    reports = step["audit"]["filters"]
    if any(report["refused"] for report in reports) and not step["audit"]["flagged"]:
        raise ValueError("unreported refusal of a filter")
    choices = step["audit"].get("choices", ())
    if any(c["flagged"] for c in choices) and not step["audit"]["flagged"]:
        raise ValueError("another choice of the rows that return holds the list")
    removed = [path for report in reports for path in report["removed"]]
    total = None
    for report in reports:
        if report["removed"] and (
            not run["unique_fast"]
            or (report["kind"] == "all" and not run["unique_all"])
        ):
            raise ValueError("unexpected filter")
        if total is not None:
            agree(report["total_before_ps_inv"], total, "rate between filters")
        total = report["total_after_ps_inv"]
        rates = [
            number(path["rate_ps_inv"], "removed rate", positive=True)
            for path in report["removed"]
        ]
        resolved = [
            number(row["rate_ps_inv"], "listed rate") - row["new_rate_ps_inv"]
            for row in report["rerated"]
        ]
        expected = math.fsum([total, *rates, *resolved])
        agree(report["total_before_ps_inv"], expected, "removed rate")
    merged = step["audit"]["merged"]
    for report in reports:
        check = check_elsewhere if report["kind"] == "elsewhere" else check_copy
        for path in report["removed"]:
            check(path)
    for path in merged:
        check_merged(path)
    rows = Counter()
    for report in (r for r in reports if r["kind"] == "elsewhere"):
        rows.update((p["reference"], p["atom"], p["barrier_eV"]) for p in report["removed"])  # fmt: skip
    for entry in step["audit"]["settled"]:
        check_settled(entry)
        if entry["outcome"] == "elsewhere":
            rows[entry["reference"], entry["atom"], entry["barrier_eV"]] -= 1
    if any(rows.values()):
        raise ValueError("a path was dropped as one that starts elsewhere without its evidence")  # fmt: skip
    if not step["rejected"]:
        # With a rejection the list changed again after the filters
        for doubt in (doubt for report in reports for doubt in report["doubts"]):
            for row in doubt["rows"]:
                if not any(row.items() <= c.items() for c in step["candidates"]):
                    raise ValueError("a group in doubt lost a row")
        if total is not None:
            agree(total, step["total_rate_ps_inv"], "filtered rate")
        keys = ("atom", "reference", "rate_ps_inv")
        known = [[row[key] for key in keys] for row in step["candidates"] + removed]
        for path in removed + [m for m in merged if m["kind"] != "returns"]:
            if [path[f"kept_{key}"] for key in keys] not in known:
                raise ValueError("a kept path is missing from the draw")
        # What stands for a rotation is compared as it is drawn, so it has to be there
        keys = ("atom", "reference", "barrier_eV", "rate_ps_inv")
        turns = [(m, "kept") for m in merged if m["kind"] == "rotation"]
        turns += [(p, role) for r in reports if r["kind"] == "elsewhere" for p in r["removed"] for role in ("near", "kept")]  # fmt: skip
        for path, role in turns:
            final = [[row[key] for key in keys] for row in step["candidates"]]
            if [path[f"{role}_{key}"] for key in keys] not in final:
                kind = path.get("kind", "elsewhere")
                raise ValueError(f"the {role} path of a removed row ({kind}) is missing from the draw")  # fmt: skip
    return len(removed)


def review_step(step, run):
    """Count what the observer reported, and how much rate was left out or unrefined."""
    audit, placed = step["audit"], step["placements"]
    if audit.get("rotations", {}).get("flagged") and not audit["flagged"]:
        raise ValueError("rotation warning omitted from the draw audit")
    counts = Counter(
        far_checks=int(audit["distant"]),
        flagged_draws=int(audit["flagged"]),
        warned_draws=int(bool(audit["warnings"])),
        rejected_placements=len(step["rejected"]),
        failed_placements=sum(f["copies"] for f in placed["failed"]),
        removed_paths=check_filters(step, run),
        settled_placements=len(audit["settled"]),
        restored_paths=len(audit["restored"]),
        merged_paths=len(audit["merged"]),
    )
    total = step["total_rate_ps_inv"]
    unplaced = number(placed["unplaced_rate_ps_inv"], "unplaced rate")
    unrefined = number(placed["unrefined_rate_ps_inv"], "unrefined rate")
    stored = (c["rate_ps_inv"] for c in step["candidates"] if c["refined"] == "F")
    if not step["rejected"]:  # else the list changed again after the count
        agree(unrefined, math.fsum(stored), "unrefined rate")
        if unplaced + unrefined > (1 - run["refine_thr"]) * total * (1 + 1e-7):
            raise ValueError("less than refine_thr of the rate was refined")
    # The audit is of the list before the first draw, with the rows rejected since
    gone = [number(row["rate_ps_inv"], "rejected rate") for row in step["rejected"]]
    listed = math.fsum([total, *gone])
    if gone:
        first = step["rejected"][0]["total_rate_ps_inv"]
        agree(first, listed, "rate before the rejected draws")
    warned = 0.0
    for warning in audit["warnings"]:
        rate = number(warning["rate_ps_inv"], "warned rate")
        warned += rate
        share = rate / (listed + rate)
        if warning["kind"] == "lost_return":
            agree(warning.get("share", share), share, "share of a lost way back")
        if not audit["flagged"] and (
            warning["kind"] == "unresolved_exit"
            or (warning["kind"] == "lost_return" and share > 1 - run["refine_thr"])
        ):
            raise ValueError(f"{warning['kind']} did not flag the draw")
    # Only the path checks look for close saddles, so a step made without them has no list
    if not run["check_paths"] and "close_saddles" in audit:
        raise ValueError("close saddles recorded without the path checks")
    saddles = audit["close_saddles"] if run["check_paths"] else []
    if not isinstance(saddles, list):
        raise ValueError("close_saddles is not a list")
    turns = [path for path in audit["merged"] if path["kind"] == "rotation"]
    close, merged = (
        math.fsum(number(path["rate_ps_inv"], "close saddle rate") for path in paths)
        for paths in (saddles, turns)
    )
    shares = (
        unplaced / (total + unplaced),
        unrefined / total,
        warned / total,
        close / total,
        merged / (total + merged),
    )
    return counts, shares


def validate_run(run):
    agree(run["kb_eV_K"], KB, "kb_eV_K")
    for key in ("run_number", "seed", "steps", "sites"):
        if type(run[key]) is not int or run[key] < 0:
            raise ValueError(f"invalid {key}")
    for key in ("temperature_K", "k0_ps_inv", "sites", "a_A"):
        number(run[key], key, positive=True)
    if type(run["check_paths"]) is not bool:
        raise ValueError("invalid check_paths")
    if run["status"] not in OUTCOMES:
        raise ValueError(f"unfinished or unknown status: {run['status']!r}")
    if run["status"] == "initially_perfect" and run["steps"]:
        raise ValueError("initially perfect start has accepted steps")
    if run["status"] == "recombined":
        if not run["steps"]:
            raise ValueError("recombined requires at least one accepted step")
        for key in ("T_last_ps", "recombination_distance_A"):
            number(run[key], key, positive=True)


def check_inputs(folder):
    """Compare the inputs with the digests taken at preparation."""
    lines = (folder / "cu_inputs.sha256").read_text(encoding="utf-8").splitlines()
    expected = dict(reversed(line.split("  ", 1)) for line in lines)
    for name in ("initial_config.xyz", "Cu01.eam.alloy", "input.in"):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"changed input: {name}")
    return expected


def read_run(folder):
    run = json.loads((folder / "cu_pair.json").read_text(encoding="utf-8"))
    validate_run(run)
    counts = Counter()
    peaks = [0.0] * len(PEAKS)
    tail = deque(maxlen=2)
    elapsed = count = 0
    with (folder / "cu_pair_steps.jsonl").open(encoding="utf-8") as stream:
        try:
            for count, line in enumerate(stream, 1):
                step = json.loads(line)
                elapsed = audit_step(step, count, elapsed, run)
                found, shares = review_step(step, run)
                counts.update(found)
                peaks = [max(pair) for pair in zip(peaks, shares, strict=True)]
                tail.append(step)
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise ValueError(f"step {count}: {exc!r}") from exc
    if count != run["steps"]:
        raise ValueError(f"found {count} accepted steps, expected {run['steps']}")
    for key in REVIEW:
        if counts[key] != run[key]:
            raise ValueError(f"{key} disagrees with the steps")
    agree(run["T_last_ps"], elapsed, "T_last_ps")
    for tag in ("last", "prev"):
        dt, ea = f"dT_{tag}_s", f"Ea_{tag}_eV"
        if tail:
            event = tail.pop()
            agree(run[dt], event["dt_ps"] * 1e-12, dt)
            agree(run[ea], event["barrier_eV"], ea)
        elif run.get(dt) is not None or run.get(ea) is not None:
            raise ValueError(f"unexpected {tag} fields")
    inputs = check_inputs(folder)
    row = {key: run.get(key) for key in COLUMNS}
    row.update(
        zip(PEAKS, peaks, strict=True),
        potential_sha256=inputs["Cu01.eam.alloy"],
        **{
            f"{name}_{key}": (run["libraries"].get(name) or {}).get(key)
            for name in NATIVE
            for key in ("sha256", "wrapper_sha256")
        },
        initial_sha256=inputs["initial_config.xyz"],
        perfect_crystal=int(run["status"] == "recombined"),
    )
    notes = [] if row["perfect_crystal"] else [run["status"]]
    if held(row):
        notes.append("inspect flagged draws and rejected placements")
    if not row["check_paths"]:
        notes.append("paths not checked")
    if unknown(row):
        notes.append(f"unknown: {', '.join(unknown(row))}")
    row["notes"] = "; ".join(notes)
    vector = row["sia_vacancy_displacement_A"]
    if vector is not None:
        if len(vector) != 3 or not all(math.isfinite(x) for x in vector):
            raise ValueError("invalid displacement")
        row["sia_vacancy_displacement_A"] = str(tuple(vector))
    return row


def held(row):
    """A run whose draws need review holds the estimate of its temperature."""
    return bool(row["flagged_draws"] or row["rejected_placements"])


def unknown(row):
    """Name what the run does not say of its code. It cannot be pooled then."""
    return [key for key in IDENTITY if not row[key]]


def group_runs(folders):
    groups = defaultdict(list)
    seen = set()
    for folder in folders:
        try:
            row = read_run(folder)
            temperature = row["temperature_K"]
            for key in ("run_number", "seed"):
                if (temperature, key, row[key]) in seen:
                    raise ValueError(f"duplicate {key} at {temperature:g} K")
                seen.add((temperature, key, row[key]))
            first = (groups[temperature] or [row])[0]
            missing = {*unknown(row), *unknown(first)}  # these withhold the estimate
            mixed = [
                key for key in SETTINGS if key not in missing and row[key] != first[key]
            ]
            if mixed:
                raise ValueError(f"mixed settings: {', '.join(mixed)}")
            groups[temperature].append(row)
        except (OSError, ValueError, ArithmeticError, KeyError, TypeError) as exc:
            raise ValueError(f"{folder}: {exc}") from exc
    return groups


def summary(temperature, rows, barrier):
    counts = Counter(row["status"] for row in rows)
    first = rows[0]
    missing = {key for row in rows for key in unknown(row)}
    result = dict(
        temperature_K=temperature,
        total=len(rows),
        **{name: counts[name] for name in OUTCOMES},
        runs_to_review=sum(held(row) for row in rows),
        runs_of_unknown_code=sum(bool(unknown(row)) for row in rows),
        **{key: sum(row[key] for row in rows) for key in REVIEW},
        **{key: max(row[key] for row in rows) for key in PEAKS},
        bulk_barrier_eV=barrier,
        mean_ps=None,
        nu_path_ps_inv=None,
        V_rate_omega=None,
        **{key: None if key in missing else first[key] for key in SETTINGS},
    )
    if (
        counts["recombined"] == len(rows)
        and not result["runs_to_review"]
        and first["check_paths"]  # else no draw was checked, so none could be flagged
        and not missing
    ):
        mean = math.fsum(row["T_last_ps"] for row in rows) / len(rows)
        result["mean_ps"] = mean
        if barrier is not None:
            nu = first["k0_ps_inv"] * math.exp(-barrier / (KB * temperature))
            result["nu_path_ps_inv"] = number(nu, "bulk rate", positive=True)
            result["V_rate_omega"] = first["sites"] / (mean * nu)
    return result


def write_table(path, rows, columns=None):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=columns or list(rows[0]),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--bulk-barrier-eV", type=float, dest="barrier")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.barrier is not None:
            number(args.barrier, "bulk barrier", positive=True)
        groups = group_runs(args.folders)
        totals = [summary(t, groups[t], args.barrier) for t in sorted(groups)]
        args.out.mkdir(parents=True)
        for temperature, rows in groups.items():
            write_table(args.out / f"{temperature:g}K.csv", rows, LEGACY)
        rows = [row for t in sorted(groups) for row in groups[t]]
        write_table(args.out / "all_runs.csv", rows, COLUMNS)
        write_table(args.out / "summary.csv", totals)
    except (ValueError, ArithmeticError, OSError) as exc:
        parser.error(str(exc))
    for row in totals:
        volume = row["V_rate_omega"]
        print(
            f"{row['temperature_K']:g} K: {row['recombined']}/{row['total']} recombined, "
            f"{row['runs_to_review']} to review, V/Omega = "
            f"{'withheld' if volume is None else f'{volume:.4g}'}"
        )


if __name__ == "__main__":
    main()
