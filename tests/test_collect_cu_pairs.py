"""The Cu pair collector on written records, without the engine."""

import copy
import csv
import json
import math

import pytest

from scripts import collect_cu_pairs as collector

BARRIER, SLOW = 0.0978, 0.23


def rate(barrier, temperature=400.0, k0=1.0):
    return k0 * math.exp(-barrier / (collector.KB * temperature))


def records(run_id=1, status="recombined", temperature=400.0, k0=1.0):
    """The summary and the single step of a run that hops once in 3 ps."""
    library = dict(sha256="l", wrapper_sha256="w")
    run = dict.fromkeys(collector.SETTINGS) | dict(
        pykmc_version="1",
        code_sha256="c",
        run_number=run_id,
        seed=run_id,
        temperature_K=temperature,
        kb_eV_K=collector.KB,
        k0_ps_inv=k0,
        sites=8788,
        a_A=3.615,
        fire_mode="fire/artn",
        refine_thr=0.9999,
        retry_atom_A=0.4,
        status=status,
        steps=1,
        T_last_ps=3.0,
        libraries={name: dict(library) for name in collector.NATIVE},
        dT_last_s=3e-12,
        Ea_last_eV=BARRIER,
        recombination_distance_A=6.0,
        saddle_distance_A=None,
        far_checks=1,
        flagged_draws=0,
        warned_draws=0,
        rejected_placements=0,
        failed_placements=4,
        removed_paths=0,
        settled_placements=0,
        restored_paths=0,
        merged_paths=0,
        check_paths=True,
        unique_fast=True,
        unique_all=False,
    )
    fast = rate(BARRIER, temperature, k0)
    chosen = dict(atom=11, reference=8, rate_ps_inv=fast, barrier_eV=BARRIER, refined="T")  # fmt: skip
    slow = dict(chosen, atom=9, reference=7, barrier_eV=SLOW, rate_ps_inv=rate(SLOW, temperature, k0))  # fmt: skip
    rest = dict(slow, barrier_eV=0.7, rate_ps_inv=rate(0.7, temperature, k0), refined="F")  # fmt: skip
    total = fast + slow["rate_ps_inv"] + rest["rate_ps_inv"]
    step = dict(
        step=1,
        dt_ps=3.0,
        time_s=3e-12,
        selected=1,
        uniforms=[0.5, 1 - math.exp(-3.0 * total)],
        total_rate_ps_inv=total,
        candidates=[slow, chosen, rest],
        audit=dict(
            distant=True,
            flagged=False,
            filters=[],
            warnings=[],
            settled=[],
            merged=[],
            restored=[],
            close_saddles=[],
        ),
        rejected=[],
        placements=dict(
            failed=[dict(reference=5, atom=3, copies=4)],
            unplaced_rate_ps_inv=0.0,
            unrefined_rate_ps_inv=rest["rate_ps_inv"],
        ),
        **chosen,
    )
    return run, step


def group(source, saddle, product):
    """The evidence of a copy whose group has no other row."""
    gaps = dict(source_max_A=source, saddle_max_A=saddle, product_max_A=product)
    extent = {f"group_{key}": gap for key, gap in gaps.items()}
    return gaps | extent | dict(group_rows=2, group_barrier_eV=0.0)


def write(folder, run, step):
    folder.mkdir(exist_ok=True)
    (folder / "cu_pair.json").write_text(json.dumps(run))
    (folder / "cu_pair_steps.jsonl").write_text(json.dumps(step) + "\n")
    names = ("initial_config.xyz", "Cu01.eam.alloy", "input.in")
    for name in names:
        (folder / name).write_text(name)
    digest = collector.hashlib.sha256
    (folder / "cu_inputs.sha256").write_text(
        "".join(f"{digest(name.encode()).hexdigest()}  {name}\n" for name in names)
    )
    return folder


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def test_an_estimate_needs_every_run_closed_and_unflagged(tmp_path):
    """The volume follows from complete, unflagged runs only, and every run stays in the table.

    Gap: no example combines several trajectories.
    """
    a = write(tmp_path / "a", *records())
    b = write(tmp_path / "b", *records(2, "step_limit"))
    run, step = records(3)
    run["flagged_draws"], step["audit"]["flagged"] = 1, True
    c = write(tmp_path / "c", run, step)
    expected = 8788 / (3.0 * rate(BARRIER))
    for name, folders, volume in (("one", [a], expected), ("two", [a, b], None), ("three", [a, c], None)):  # fmt: skip
        out = tmp_path / name
        collector.main(["--bulk-barrier-eV", str(BARRIER), "--out", str(out), *map(str, folders)])  # fmt: skip
        (total,) = read(out / "summary.csv")
        assert int(total["total"]) == len(read(out / "all_runs.csv")) == len(folders)
        assert int(total["failed_placements"]) == 4 * len(folders)
        if volume is None:
            assert total["V_rate_omega"] == total["mean_ps"] == ""
        else:
            assert float(total["V_rate_omega"]) == pytest.approx(volume)
    (row,) = read(tmp_path / "one" / "400K.csv")
    assert list(row) == collector.LEGACY and row["Ea_prev_eV"] == ""
    assert [r["status"] for r in read(tmp_path / "two" / "all_runs.csv")] == ["recombined", "step_limit"]  # fmt: skip


@pytest.mark.parametrize(
    ("where", "key", "value"),
    [
        ("step", "selected", 0),
        ("step", "atom", 9),
        ("step", "uniforms", [0.0, 0.5]),
        ("step", "uniforms", [1e-6, "same"]),
        ("step", "time_s", 3.0),
        ("step", "total_rate_ps_inv", 1.0),
        ("candidate", "barrier_eV", 0.3),
        ("candidate", "refined", "C"),
        ("candidate", "refined", "F"),
        ("placements", "unplaced_rate_ps_inv", 0.01),
        ("audit", "rotations", {"flagged": True}),
        ("audit", "flagged", True),
        ("audit", "warnings", [dict(kind="slow_exit_not_placed", rate_ps_inv=0.1)]),
        ("audit", "warnings", [dict(kind="lost_return", rate_ps_inv=0.1)]),
        ("audit", "warnings", [dict(kind="unresolved_exit", rate_ps_inv=0.1)]),
        ("audit", "settled", [dict(outcome="copy")]),
        ("audit", "close_saddles", {}),
        ("audit", "close_saddles", ""),
        ("audit", "close_saddles", {"rate_ps_inv": 0.1}),
        ("audit", "close_saddles", "none"),
        ("run", "kb_eV_K", 8.617333262e-5),
        ("run", "status", "running"),
        ("run", "failed_placements", 0),
        ("run", "steps", 2),
    ],
)
def test_a_record_that_contradicts_itself_is_refused(tmp_path, where, key, value):
    """A wrong atom, rate, clock, outcome or count stops the collection.

    Gap: the ratchet checks executed barriers, never the exits that were not drawn.
    """
    run, step = records()
    assert collector.read_run(write(tmp_path / "run", run, step))
    target = dict(run=run, step=step, audit=step["audit"], placements=step["placements"], candidate=step["candidates"][0])  # fmt: skip
    if key == "uniforms":  # another wait, then another choice
        value = [value[0], step[key][1]] if value[1] == "same" else [0.5, value[1]]
    target[where][key] = value
    with pytest.raises(ValueError):
        collector.read_run(write(tmp_path / "run", run, step))


def test_a_run_without_path_checks_is_listed_and_gives_no_estimate(tmp_path):
    """With `cu_check_paths` off a step has no list of close saddles. The run is tabulated, and its estimate is withheld because no draw of it was checked.

    The same field is still required with the checks on, refused with them off, and so is
    a run that does not say which it was.
    Gap: every example that is collected has the checks on.
    """
    run, step = records()
    run.update(check_paths=False, unique_fast=False)
    del step["audit"]["close_saddles"]
    folder = write(tmp_path / "off", run, step)
    out = tmp_path / "out"
    collector.main(["--bulk-barrier-eV", str(BARRIER), "--out", str(out), str(folder)])
    (row,) = read(out / "all_runs.csv")
    assert (row["status"], row["check_paths"]) == ("recombined", "False")
    assert "not checked" in row["notes"]
    (total,) = read(out / "summary.csv")
    assert (total["recombined"], total["runs_to_review"]) == ("1", "0")
    assert total["mean_ps"] == total["V_rate_omega"] == ""

    for checked in (True, None):
        with pytest.raises(ValueError, match="check_paths" if checked is None else "close_saddles"):  # fmt: skip
            collector.read_run(write(folder, run | dict(check_paths=checked), step))
    del run["check_paths"]
    with pytest.raises(KeyError, match="check_paths"):
        collector.read_run(write(folder, run, step))
    run["check_paths"], step["audit"]["close_saddles"] = False, []
    with pytest.raises(ValueError, match="without the path checks"):
        collector.read_run(write(folder, run, step))
    del step["audit"]["close_saddles"], step["audit"]["merged"]
    with pytest.raises(ValueError, match="merged"):  # any other field is still required
        collector.read_run(write(folder, run, step))


@pytest.mark.parametrize(
    ("share", "recorded", "rejected", "reason"),
    [
        (0.0946, 0.0946, False, None),
        (0.1111, 0.1111, False, "did not flag"),
        (0.0946, 0.1111, False, "share of a lost way back"),
        (0.1111, 0.0946, True, None),
        (0.1111, 0.1111, True, "share of a lost way back"),
    ],
)
def test_the_share_of_a_lost_way_back_is_computed_again(
    share, recorded, rejected, reason
):
    """An unflagged draw needs a share of the lost way back within `1 - refine_thr`, of the list before any draw was rejected.

    ``share`` is that of the list that was drawn from. A row rejected before the draw
    lowers the one that the run judged.
    Gap: no example loses the way back of a hop.
    """
    run, step = records()
    run["refine_thr"], total = 0.9, step["total_rate_ps_inv"]
    lost = share / (1 - share) * total
    if rejected:  # what the list had more, so that the share was the recorded one
        more = lost / 0.0946 - lost - total
        step["rejected"] = [dict(rate_ps_inv=more, total_rate_ps_inv=total + more)]
    step["audit"]["warnings"] = [dict(kind="lost_return", rate_ps_inv=lost, share=recorded)]  # fmt: skip
    if reason is None:
        collector.review_step(step, run)
    else:
        with pytest.raises(ValueError, match=reason):
            collector.review_step(step, run)


def test_a_removed_path_must_be_a_copy_of_a_kept_one(tmp_path):
    """The rate, the geometry and the kept row of each removed path are checked again.

    Gap: a wrong removal lengthens the wait, and the drawn event does not show it.
    """
    run, step = records()
    chosen = step["candidates"][1]
    removed = dict(chosen, reference=24) | {
        f"kept_{key}": chosen[key]
        for key in ("atom", "reference", "barrier_eV", "rate_ps_inv")
    }
    removed.update(group(0.001, 0.004, 0.001))
    total = step["total_rate_ps_inv"]
    report = dict(
        kind="failed",
        refused=[],
        doubts=[],
        removed=[removed],
        rerated=[],
        total_before_ps_inv=total + chosen["rate_ps_inv"],
        total_after_ps_inv=total,
    )
    step["audit"]["filters"] = [report]
    run["removed_paths"] = 1
    assert collector.read_run(write(tmp_path / "run", run, step))["removed_paths"] == 1
    for target, key, value, reason in (
        (removed, "saddle_max_A", 0.012, "not a copy"),
        (removed, "group_source_max_A", 0.016, "not a copy"),
        (removed, "group_barrier_eV", 0.002, "group that disagrees"),
        (report, "doubts", [dict(rows=[dict(atom=9, reference=42)])], "lost a row"),
        (removed, "kept_barrier_eV", 0.12, "another barrier"),
        (removed, "kept_reference", 42, "kept path is missing"),
        (report, "total_before_ps_inv", total, "removed rate"),
        (report, "kind", "all", "unexpected filter"),
        (report, "refused", ["doubt"], "unreported refusal"),
        (run, "removed_paths", 0, "removed_paths disagrees"),
    ):
        old, target[key] = target[key], value
        with pytest.raises(ValueError, match=reason):
            collector.read_run(write(tmp_path / "run", run, step))
        target[key] = old
    # A further refinement gave the kept row the barrier it now has
    listed = dict(barrier_eV=BARRIER + 0.003, rate_ps_inv=rate(BARRIER + 0.003))
    removed.update(first_saddle_max_A=0.05, moved_A=0.05, kept_moved_A=0.0)
    removed.update(first_source_max_A=0.0, first_product_max_A=0.0)
    removed.update(rotation=None, kept_rotation=None)
    removed.update(refined_barrier_eV=BARRIER, kept_refined_barrier_eV=BARRIER)
    removed.update(kept_listed_barrier_eV=listed["barrier_eV"])
    report["rerated"] = [listed | dict(new_rate_ps_inv=chosen["rate_ps_inv"])]
    report["total_before_ps_inv"] += listed["rate_ps_inv"] - chosen["rate_ps_inv"]
    assert collector.read_run(write(tmp_path / "run", run, step))
    for target, key, value, reason in (
        (removed, "moved_A", 0.25, "not a copy"),
        (removed, "kept_moved_A", 0.25, "not a copy"),
        (removed, "first_product_max_A", 0.016, "not a copy"),
        (removed, "kept_rotation", "+y", "another rotation"),
        (removed, "refined_barrier_eV", BARRIER + 0.002, "another barrier"),
        (removed, "kept_listed_barrier_eV", BARRIER + 0.03, "left its path"),
        (report, "rerated", [], "removed rate"),
    ):
        old, target[key] = target[key], value
        with pytest.raises(ValueError, match=reason):
            collector.read_run(write(tmp_path / "run", run, step))
        target[key] = old
    # The flat saddle of a rotation may move farther, but only if the record names it
    removed["moved_A"] = 0.25
    removed.update(rotation="+y", kept_rotation="+y")
    assert collector.read_run(write(tmp_path / "run", run, step))
    for name in ("", "translation", "y"):
        removed.update(rotation=name, kept_rotation=name)
        with pytest.raises(ValueError, match="unknown on-site rotation"):
            collector.read_run(write(tmp_path / "run", run, step))
    del removed["rotation"]
    with pytest.raises(ValueError, match="rotation"):
        collector.read_run(write(tmp_path / "run", run, step))


def test_a_failed_placement_is_settled_only_from_its_own_saddle(tmp_path):
    """A placement that was refined again has to stay near the saddle that was installed.

    Gap: the drawn list does not show that an exit took the place of another one.
    """
    run, step = records()
    entry = dict(outcome="own_exit", refined_again=True, rotation=None, moved_A=0.05, barrier_eV=BARRIER, refined_barrier_eV=BARRIER)  # fmt: skip
    step["audit"]["settled"], run["settled_placements"] = [entry], 1
    assert collector.read_run(write(tmp_path / "run", run, step))
    for key, value in (("moved_A", 0.25), ("refined_barrier_eV", BARRIER + 0.006)):
        old, entry[key] = entry[key], value
        with pytest.raises(ValueError, match="settled"):
            collector.read_run(write(tmp_path / "run", run, step))
        entry[key] = old
    entry.update(moved_A=0.25, rotation="-z")
    assert collector.read_run(write(tmp_path / "run", run, step))
    entry["rotation"] = ""
    with pytest.raises(ValueError, match="unknown on-site rotation"):
        collector.read_run(write(tmp_path / "run", run, step))


def test_a_row_the_engine_dropped_needs_evidence_too(tmp_path):
    """A merged row is a copy, a close saddle of one rotation or a path back to the start. Nothing else may stay out.

    Gap: the engine drops rows before the list that is recorded.
    """
    run, step = records()
    kept = step["candidates"][0]
    merged = dict(
        kept, reference=24, kind="rotation", rotation="+y", kept_rotation="+y"
    ) | {  # fmt: skip
        f"kept_{key}": kept[key]
        for key in ("atom", "reference", "barrier_eV", "rate_ps_inv")
    }
    merged.update(source_max_A=0.001, saddle_max_A=0.3, product_max_A=0.001)
    step["audit"]["merged"] = [merged]
    run["merged_paths"] = 1
    row = collector.read_run(write(tmp_path / "run", run, step))
    assert row["peak_merged_rate_fraction"] > 0
    for key, value, reason in (
        ("rotation", None, "same rotation"),
        ("kept_rotation", "-y", "same rotation"),
        ("barrier_eV", SLOW + 0.006, "same rotation"),
        ("product_max_A", 0.02, "not a copy"),
        ("kept_reference", 42, "kept path is missing"),
        ("kind", "copy", "group"),
        ("kind", "close", "unknown reason"),
    ):
        old, merged[key] = merged[key], value
        with pytest.raises(ValueError, match=reason):
            collector.read_run(write(tmp_path / "run", run, step))
        merged[key] = old
    back = dict(kind="returns", rate_ps_inv=0.1, source_max_A=0.0, return_max_A=0.01)
    step["audit"]["merged"] = [back]
    assert collector.read_run(write(tmp_path / "run", run, step))
    back["return_max_A"] = 0.3
    with pytest.raises(ValueError, match="return_max_A"):
        collector.read_run(write(tmp_path / "run", run, step))


def test_a_run_of_unknown_code_gives_no_estimate(tmp_path):
    """A missing digest equals nothing, so the run is listed and the estimate is withheld.

    Gap: two missing digests are the same value.
    """
    folders = []
    for number in (1, 2):
        run, step = records(number)
        run["libraries"]["ira"] = None
        folders.append(str(write(tmp_path / str(number), run, step)))
    known = str(write(tmp_path / "3", *records(3)))
    for name, group in (("one", folders[:1]), ("two", folders), ("mixed", [known, *folders])):  # fmt: skip
        collector.main(["--out", str(tmp_path / name), *group])
        (total,) = read(tmp_path / name / "summary.csv")
        assert total["mean_ps"] == total["ira_sha256"] == ""
        assert int(total["runs_of_unknown_code"]) == len([f for f in group if f != known])  # fmt: skip
        rows = read(tmp_path / name / "all_runs.csv")
        assert len(rows) == len(group) and "ira_sha256" in rows[-1]["notes"]


def test_runs_are_pooled_only_with_the_same_code_and_settings(tmp_path):
    """Temperatures keep their own prefactor. Within one, any other setting, a repeated seed or a changed input is refused.

    Gap: no example compares two run folders.
    """
    a = write(tmp_path / "a", *records())
    b = write(tmp_path / "b", *records(1, temperature=500.0, k0=1.25))
    groups = collector.group_runs([a, b])
    assert {t: rows[0]["k0_ps_inv"] for t, rows in groups.items()} == {400: 1.0, 500: 1.25}  # fmt: skip
    with pytest.raises(ValueError, match="duplicate"):
        collector.group_runs([a, a])
    for key, value in (("fire_mode", "next_displ"), ("code_sha256", "other"), ("refine_thr", 0.05), ("refine_evaluations", 600), ("refine_norm_A", 0.8), ("refine_atom_A", 0.4), ("retry_evaluations", 900), ("retry_norm_A", 1.0), ("retry_atom_A", 0.15), ("partn_wrapper_sha256", "other")):  # fmt: skip
        run, step = copy.deepcopy(records(2))
        run[key] = value
        if key == "partn_wrapper_sha256":
            run["libraries"]["partn"]["wrapper_sha256"] = value
        with pytest.raises(ValueError, match=f"mixed settings: {key}"):
            collector.group_runs([a, write(tmp_path / "c", run, step)])
    (a / "input.in").write_text("changed")
    with pytest.raises(ValueError, match="changed input"):
        collector.group_runs([a])
