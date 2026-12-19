# Examples ratchet

`scripts/examples_ratchet.py` runs the examples for a few KMC steps and compares each
run with a committed baseline, `scripts/examples_baseline.json`. The variants that
baseline names are in `scripts/ratchet_variants.json`. Run `python
scripts/examples_ratchet.py --help` for the options; the script's docstring lists the
usual commands and the exit statuses.

An entry's base is an example folder: the script looks it up in `examples/`, then in
`tests/regression/`, where pyKMC 1.0 moved five older systems.

## What a check judges

Each selected example is copied to a scratch folder and its shipped input is run for a
few KMC steps under `mpirun`. The run passes if

- it completes every step and logs no error,
- the barrier of the first selected event is the baseline one, within
  `BARRIER_TOLERANCE` (0.005 eV),
- the event searches and the refinements succeed about as often as in the baseline,
- the state after step 1 (energy, k_tot/k_evt, Nmoved, drmax), the mean force calls per
  event search and the refinement attempts per run are within the tolerances stored in
  the baseline entry.

Event searches are random, so two runs of the same code differ, and now and then a run
never finds the event the others select first. A success count fails only when it is
below what the baseline rate can give by chance: the rate is taken as
`(successes + 1) / (total + 2)`, and the count may fall `SIGMAS` (3) binomial standard
deviations below its mean. An unseeded example that completes but compares badly, or
stops because no search of the first step found an event, is run a second time before
the failure counts. A run that crashes is not repeated.

## Tolerances and floors

Each tolerance is measured when the entry is written: the largest deviation from the
median over the pooled runs for the step-1 state, and `SIGMAS` standard deviations of
the pooled runs for the force calls and the counts, never less than the largest
deviation, so every pooled run passes its own entry. The deviations are taken from the
median as stored (rounded to 7 decimals), the value a check compares with. Each
tolerance is rounded up at 6 decimals and widened while the check's own float arithmetic
would fail a pooled run. An entry records how many runs its tolerances came from. Wall
time is recorded but never checked.

Every tolerance is at least its counter's floor (`COUNTERS`), in the counter's own
units: max(measured spread, floor).

| Counter | Rule | Floor |
|---|---|---|
| `energy_1` | spread | 1e-5 eV |
| `k_ratio_1` | spread | 1e-3 |
| `nmoved_1` | spread | 2 |
| `drmax_1` | spread | 0.02 Å |
| `force_calls_per_search` | sigma | 3.0 calls |
| `refinement_attempts`, `refinements_run`, `cache_hits`, `cache_misses`, `recycled_rows` | sigma | max(1, 5% of \|median\|) |
| `cache_worst_audit_error` | spread | 2e-4 eV |

A count's floor, max(1, 0.05 × |median|), is converted to counts before the max is
taken: at the raw median of the pooled runs when recording, at the stored value when
checking. A check applies the floor to the stored entry too, so an entry recorded under
smaller floors is held to max(stored tolerance, floor) without re-recording. Every floor
is coarser than the precision `pykmc.out` prints, so the floor, not that precision, is
the smallest tolerance. A check compares with a slack of 1e-9.

Measuring a tolerance raises `ValueError` on a non-finite counter, or on an integer
counter whose absolute value exceeds 2**53, which the check's float arithmetic cannot
hold exactly.

## Recording an entry

A baseline entry pools several runs (`--runs`, default 2) and keeps the ones that agree
on the first barrier pairwise: the largest set whose barriers are all within
`BARRIER_TOLERANCE` of each other, by the same float test as every barrier check,
holding more than half the runs. A tie between two such sets, or no majority, writes
nothing. The entry's first barrier is that of the first kept run in recording order.

When `--runs 2` schedules just two runs and their first barriers disagree, `--update`
makes one extra run before pooling. For a seeded variant it uses the next unused seed.
Two of the three must agree. The entry keeps those two and records the third as left
out. Without a majority the update fails and writes nothing for that entry. More
independent runs and a review are then needed. No other extra run is made.

`--update` refuses an entry when a core counter is missing from some retained run, warns
when a non-core counter is (it is left out), refuses an entry that keeps fewer runs than
`--runs`, and prints a notice when the new entry keeps fewer runs than the one it
replaces. `--update` runs one at a time and never pins.

### Records made before pyKMC 1.0

pyKMC 1.0 draws every random number of a step from `step_rng([Control] seed, step)`,
and each search and refinement gets its seed from that generator. A stored record made
before that change ran other draws for the same seed, so a check of it can fail without a
regression. The default set was re-recorded with 1.0 on 2026-12-18 (`--smoke`, then
`--update`, then one check of all 21 entries); the large set's five entries still
predate it and are re-recorded only on Stephen's word. Until then `--dry-check --all`
fails the large set's Rust entry, whose old records are held to the re-recorded LAMMPS
entry. The 1.0 templates ship `[Control] seed = 12345`; the script writes `seed = 0`
for an unseeded entry, so its pooled runs and retries each draw a new seed.
`tests/test_examples_ratchet.py` also writes every entry's input as a run does and
loads it, with no MPI: run it before the MPI runs.

## Variants

A baseline entry can name a variant from `scripts/ratchet_variants.json`: an example with
some input keys set, such as another search style. The keys are set the way `n_steps`
is, with section names matched case-insensitively and a missing section added.

### Seeded variants

For a variant that lists `seeds`, `--update` takes each distinct seed in order of first
appearance. It adds unused seeds until it has at least `--runs` distinct seeds, sets
`[Control] seed` for each and runs it once. A problem in any run stops the update for
that entry.

The tolerances come from the kept seeds. Each observation records the seed, first
barrier, ranks, platform and whether the run was kept. A seed outside the majority
stays in the entry with `"kept": false`.

A check runs the first kept seed in recording order once, without retry. It applies the
same tolerances on every platform and reports the seed and platform (OS, Python,
LAMMPS, MPI, ranks). Older records may include an `exact` flag. The ratchet ignores it
and omits it from new records.

### Dimer saddles

A seeded dimer variant with `record_saddles` also checks its catalogued saddles and dimer
searches against the recorded seed:

- the same reference events (`idx_ref`) and the same number of dimer searches;
- each catalogued barrier, rounded to 1e-7 eV, within `BARRIER_TOLERANCE`;
- each saddle, its coordinates rounded to 1e-6 Å, of the same shape and with its largest
  coordinate difference within `SADDLE_TOLERANCE` plus half the rounding step
  (0.001 + 5e-7 Å);
- each search's saddle energy within `BARRIER_TOLERANCE` when both energies are finite;
  otherwise it is a problem only when exactly one of them is missing (None), so a finite
  energy against NaN passes and None against NaN fails;
- each search's force calls, when both are finite, within `SEARCH_CALLS_TOLERANCE` of the
  recorded calls (1%, at least one call).

### `require`

A variant's `require` adds hard checks. `min`, `max` and `below` compare raw values and
use no tolerance floor; `counters_of` compares through `compare_counters`, so it applies
the other entry's stored tolerance widened to the counter's floor:

- `min` and `max` bound a count or counter: a value the run lacks fails `min` and passes
  `max`;
- `below` names another baseline entry whose counter (its median) the run must stay
  strictly under; a value the run lacks, or no stored value in that entry, fails;
- `counters_of` names another entry and some counters: the run must be within
  max(stored tolerance, floor) of that entry's values, as in a counter check (for a
  variant that changes how forces are computed, not what they are), and run as many
  steps;
- `same_events` names another seeded variant (`entry`) that must select the same events
  with the same seed on the checking host (below).

The obsolete key `same_rows` is refused: a variant that still holds it fails with
"require.same_rows (*entry*) is no longer a check: name the variant in
require.same_events".

### `needs`

A variant with `needs` runs only where that optional part of pyKMC is built, and is
skipped elsewhere with the reason: `rust_eam` is the Rust EAM library
(`PYKMC_BUILD_RUST_EAM=1`), `chemgp` the ChemGP predictor library
(`PYKMC_BUILD_CHEMGP=1`); a list needs each. A library file that is there but does not
load, or lacks a function pyKMC calls, fails the variant instead. A predicted force
(`force_calls_predicted`) is not counted as an engine force call.

### Frozen atoms

A variant with `[Frozen_Atoms] indices` must leave those atoms where they are in
`initial_config.xyz`, in every frame of `trajkmc.xyz`, within `FROZEN_TOLERANCE`
(1e-6 Å, minimum image in an orthogonal cell); this is a hard check, like a crash. The
trajectory must hold the initial frame plus one per completed step, as pyKMC writes it;
any other count, like a skew cell, leaves the move unmeasured and fails the run.

### `gate`

`"gate": "invariants"` judges a variant on its invariants alone: a clean run (no
error, the `pykmc.out` rows of steps 1 to N once each and in order, at least one search and at least one refinement the engine
ran, read from pykmc.info `n_run` and not from the attempts, whatever the baseline
holds) whose frozen atoms, measured from the run's trajectory, stay within
`FROZEN_TOLERANCE`. Every step row must hold its 11 finite values, the first barrier,
step-1 energy, k ratio and frozen move must be finite, and every trajectory frame must
declare and hold all the initial atoms with finite coordinates. `--update` keeps every scheduled seed without the first-barrier
majority and stores each seed's frozen move and engine refinement count. A check and
`--dry-check` judge those invariants, never the first barrier or a counter, which are
stored for reference only, and `--smoke` keeps them too; `--dry-check` wants the same
step rows in the stored record, and a record without the engine refinement count is missing coverage. Only
`Ni_fcc_2047at_monovacancy+dimer+partn+frozen` uses it (Stephen, 2026-12-18): under
pyKMC 1.0 its seeds select different first events. Every other entry keeps the full
verdict.

## Same events

`require.same_events` runs the named variant, or reuses its run from the same
invocation, with the seed of this check. Every step must have the same hop (central atom
and reference event of the selected event in `pykmc.events`, `Ref` and `Nmoved` in
`pykmc.out`), the same time draw (`dT * k_tot`, equal within `DRAW_TOLERANCE`, 1e-5
relative), and the barrier, energy, drmax and drtot within `EVENT_BOUNDS`: Ea 1e-6 eV,
E 1e-7 eV, drmax and drtot 0.01 Å, each plus half a printed unit. The time check
compares only the product of the printed `dT` and `k_tot`; it does not show that the
selection draw before it was the same (two different selection draws can print the same
time increment). The selected event is checked on its own, by the hop. In a basin step the hop compared from
`pykmc.events` is the event selected before the basin (its `Selected=` row), while
`pykmc.out` records the basin exit's `Ref`; no current variant turns the basin on. A
part of the comparison that cannot be made is reported as missing coverage.

## Event cache counts

With `[EventCache] enabled`, the run's cache counts (`event_cache_info` in `pykmc.info`)
are read: hits, misses, refinements run, and the worst audited barrier error; with
`orientation = any` also the hits that needed a turn (`turned_hits`) and the stored
entries that get no turns (`entries_without_turns`, the most at any step). Hits, misses
and the worst audited error join the counters; every count joins a seed's record. A
cached hit further than 0.0025 eV from a fresh refinement is listed. When a cached event
fails endpoint validation, the summary gives the total and any failures the engine
attributed to a particular entry source.

With `[EventCache] search` too, the counts of the entries stored from event searches are
read as well (`hits_search`, `search_stored`, `search_not_stored_*`), with the search
hits, the search entries stored and the refinements run at each step
(`search_hits_by_step`, `search_stored_by_step`, `refinements_run_by_step`).
`search_not_stored_not_finite` joins only when a step wrote it (not zero). A run without
search has none of these keys, so its record is unchanged.

With `[EventCache] reverse` too, the counts of the reverse entries are read as well
(`hits_reverse`, `reverse_stored`, `reverse_not_stored_*`, and `reverse_hits_by_step`).
The same holds for `reverse_from_hits` and the counts of the reverses of executed cache
hits (`hits_reverse_hit`, `reverse_hit_stored`, ...). `reverse_not_stored_not_finite` and
`reverse_hit_not_stored_not_finite` join only when a step wrote them. Older recordings
grouped refused cache hits and recycled rows with unrefined rows.

`recycled_rows` counts the rows of `pykmc.events` marked `RT` (refined rows recycling
carried), over the steps; a run that carries none has no such counter.

## Coverage

In a live check, a counter the entry holds that the run lacks, cannot read or reads as
non-finite is a failure (exit status 1). Missing coverage is reported on its own line
and makes the exit status 3 when nothing failed; it is never reported as a pass. It is

- an entry lacking a `CORE_COUNTERS` value (or every counter),
- a seeded entry with no kept seed,
- an event comparison that could not be made (a step value either run lacks or prints
  unreadable, or a run of the other variant that failed),
- in `--dry-check` only, a stored record that cannot give a value the entry holds
  (`refinements_run` without the cache).

`--dry-check` runs nothing: it compares each kept seed's stored record with its own entry
under the current gate. An unseeded entry that holds the core counters has no stored run
to compare: it prints "no stored run record" and counts as 0. A non-core counter the run
measured but its entry has no value for (`refinements_run`, `cache_*`, `recycled_rows`)
is a note, not gated, and leaves the exit status alone.

## Sets

The baseline file names two sets. `--smoke` runs `smoke`, one entry per code path, under
a lighter verdict: a run fails if it does not finish, logs an error, breaks a hard check
(frozen atoms, a `require` bound) or has a first barrier further than
`BARRIER_TOLERANCE` from the baseline. Its success counts and counters are printed,
never judged, `require.same_events` is not run, and a run whose first event was not found
(no event at step 1, or another first barrier) runs once more: a seeded entry with its
next kept seed. `--large` runs `large`, the production-size entries, under the full
verdict. The default is every entry not in `large`.

`SKIPPED` lists entries that are skipped everywhere (default, named, `--all`,
`--update`, `--dry-check`), with the reason printed. A skip is not a verdict and leaves
the exit status alone: naming only skipped entries runs nothing, says so, and exits 0.

## Packed runs

`--cores CPUS` (a list such as `0-20` or `0,2,4-7`) checks the selected entries side by
side instead of one at a time. Each entry takes as many of those CPUs as its input has
MPI ranks (`n_sessions` + 1, or the ranks of the variant its `require.same_events` names,
if more) and is checked by a run of the script on that entry alone, so its verdict and
its output are those of a run one at a time. Entries start longest recorded wall time
first, whenever enough CPUs are free. On Linux each entry is pinned to its CPUs
(`taskset`, with `mpirun --bind-to none`); macOS cannot pin, so there the list only
bounds how many ranks run at once. The exit status is 1 if an entry's was anything but 0
or 3, else 3 if one was 3, else 0. A packed run holds a lock file (`LOCK`) and refuses
to start (exit status 2) while another holds it, or while the load average over the last
minute is above the number of CPUs not asked for.
