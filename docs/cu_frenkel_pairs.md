# Cu Frenkel Pairs

This page describes the record of a run of one vacancy and one interstitial in fcc Cu, the checks
behind it and its file formats. The commands are in the
guide of the example, `examples/Cu_FP/README.md`.

`[Control] cu_pair_run_id` switches the record on. This key alone can already change the list of exits: if too
much of its rate is not refined, [slower events are refined as well](#placements-that-failed) before the draw.
With `cu_check_paths`, which a prepared input sets, the list is also checked before each draw. Before the draw,
only two things then change it: that further refinement, and the treatment of repeated and failed paths, which
includes the refined rows that the engine's own duplicate checks dropped. The cell must be a cubic,
periodic fcc Cu cell with an ideal site at the origin and 4n³ atoms. The run needs `[IRA] added_copies = True`, a nonzero seed, native pARTn, a constant
prefactor and fresh searches. Basins, recycling, event caches, active volumes, bias, loaded
catalogues and restarts are refused, because each of them can change the list of exits or the
clock of a step.

## Outcome

Every atom is assigned to its nearest ideal site. One empty site and one doubly occupied site make
a pair. The run ends as `recombined` only if an accepted event fills every site and the engine also
finds only crystalline environments. A tie, several defects or a disagreement of the two tests is
`ambiguous`. The other outcomes are `step_limit`, `time_limit`, `no_events`, `no_valid_event`,
`invalid_clock`, `refused`, `initially_perfect` and `unresolved`. The last one ends a run at a list in
doubt, or at a drawn exit that failed, before time passes. A status of `running` after the job ended means
an incomplete record.

## Checks of each draw

A pair is called distant if its defects are at least 18 Å apart and the cell has six environment
labels.

| Key | Candidates | What is checked |
|---|---|---|
| `cu_check_paths` | All below 0.16 eV. Of the others, the refined ones except the slowest of the list, which together carry at most `1 - refine_thr` of its rate | Each is reconstructed from the current minimum. A distant pair must have all eight translations, each once |
| `cu_check_rotations` | 0.16 to 0.35 eV, distant pairs | All four signed on-site rotations |

On this page, a range of 0.16 to 0.35 eV includes 0.16 eV and leaves out 0.35 eV.

Two candidates are the same path if all atoms of the cell agree within 0.01 Å at the start, at the
saddle and at the product, and their barriers within 1 meV. Every check for copies below uses this one
comparison. All paths selected for comparison are compared before any row is removed. These are the listed refined
rows except the slowest, every refined row that the engine dropped, the listed refined rows whose barrier is within
10 meV of a dropped one, and, for a distant pair with `cu_unique_fast`, every row below 0.16 eV. A failed row among
them takes part only if its path links the current minimum to another one. **Rows linked by a comparison form a
group, and a group loses copies only if every pair of it agrees.** Any other group stays whole and flags the list, whatever the order of its rows.
Two different saddles that reach one product are two paths. A path is `unresolved` if
its reconstruction fails, and a `source_mismatch` if it does not start within 0.01 Å of the current
minimum. Among the paths of the first check, a repeated one or one in either of these two states sets `flagged`,
unless the rules below settle it. Missing translations are looked for only if the pair is distant, and set it
too. For a distant pair with `cu_check_rotations`, on-site rotations that are missing, and candidates from 0.16
to 0.35 eV that fail but are too slow for the first check, set it only if together they would carry more than
`1 - refine_thr` of the rate.

**A flagged list is held.** No draw is made from it and no time passes. The run ends as `unresolved`,
with the list under `held_step` in `cu_pair.json`, the frames in `cu_pair_held.npz` and the catalogue in
`reference_table.pickle`.

A run is held after a draw in one case. The slowest candidates, and unrefined ones from 0.16 eV on, are not
part of the first check. If one of them is drawn and then fails its reconstruction, the draw was made, but no
time passes and the run ends as `unresolved` too. That candidate leaves the list, and `rejected` in `held_step` keeps it (see
[Files](#files)).

With `cu_hold = False` (`--no-hold`) a flagged list is drawn from and stays flagged, and a failed
candidate is rejected and the draw repeated from the candidates that remain. If none remains, the run ends as
`no_valid_event`, and if their rates give no finite clock, as `invalid_clock`. That is for tests: a run with a
flagged draw or a rejection gives no estimate.

These checks write to `audit.warnings` and to `pykmc.log`.

| Warning | Meaning | Flags the list |
|---|---|---|
| `unresolved_exit` | A candidate fails its reconstruction, and the rules below could not settle it. One of the slowest gets no such warning, but can still flag the list (see [below](#failed-placements-in-the-list)) | Yes |
| `lost_return` | No exit undoes the last hop through the same saddle. If the hop was an on-site rotation, told by the labels of its atoms, a saddle within 0.4 Å is enough. An atom that crosses the 9 Å shell can hide it | If its share of the rate is above `1 - refine_thr` |
| `slow_exit_not_placed` | With `cu_check_rotations`, for a pair that is not distant: an event from 0.16 to 0.35 eV could not be refined at an atom. It may not apply there | No |

There is no automatic cure for a lost return. `audit.way_back` names the exit that undoes the last hop.

## Failed placements in the list

A candidate fails if the relaxation from its saddle misses the end that its event predicts. Its rate
would still shorten the wait, even if another candidate is drawn. Where the relaxation went decides,
and `audit.settled` reports it. This covers the failures met while the list is settled. A row that first fails
in the later checks, or once it is drawn, is not settled.

| Outcome | Condition | Effect |
|---|---|---|
| `copy` | It is in a group in which every pair is a copy. If the direct comparison does not settle a pair with saddles up to 0.4 Å apart, both rows are first refined to a tenth of the force limit (see [Repeated paths](#repeated-paths), also for rotations). If the group holds two or more verified rows, `cu_unique_all` is needed too | It leaves the list, and one row of the group stays |
| `own_exit` | The path links the current minimum to another one, and no other candidate is linked to it. In a group of failed rows only, in which every pair is a copy, the one that is kept counts as this too | It stays, with the end that was measured |
| `elsewhere` | Its saddle is on the ridge of a rotation that the list holds, but joins two other minima (see below) | It leaves the list, and the rotation stays |
| `unresolved` | Anything else, also after one more refinement from its own saddle to a tenth of the force limit | It stays, and the list is flagged. For a row among the slowest, see below |

**A slow failed row can still count.** The slowest rows, which together carry at most `1 - refine_thr` of the
rate, are left out of the individual check, so such a row gives no `unresolved_exit` and does not flag the list
by that. The other [checks](#checks-of-each-draw) still see it. Below 0.16 eV a row that stays `unresolved`
flags the list. From 0.16 to 0.35 eV, for a distant pair with `cu_check_rotations`, its rate is added to that of
the missing rotations, and the sum can flag the list. If the row was compared with others, a group that agrees
only in part flags it too.

That one more refinement (`refined_again`) counts only if it is still the saddle that was installed. No
atom of the whole cell may be more than 0.1 Å from it, by minimum images, and the barrier may change by
5 meV at most. The limit is 0.4 Å if the event predicts an on-site rotation and the new path makes the
same one (`rotation`). `moved_A`, `moved_limit_A`, `refined_barrier_eV` and `retry` record the outcome.
`retry_error` and `retry_message` say why the new saddle gave no path.

**A rotation can fail at the next site.** The top of an on-site rotation is a flat ridge that runs on to
the neighbouring site. The energy changes by about 1 meV over 0.3 Å, so a refinement stops anywhere on it.
On the far part, the two sides are the neighbouring minimum, one 0.1 eV hop away, and the turned pair there.
Such a saddle is no exit of the current minimum. The row leaves the list only if all of this is measured,
and `audit.filters` keeps it under `elsewhere`:

| Field | Condition |
|---|---|
| `clear_A` | Relaxations from the saddle toward the start, at the push of a reconstruction and at a third of it, and to the other side all end more than 0.4 Å from the current minimum. So do those from its further refinement, if there is one |
| `parted_A` | The two sides are more than 0.4 Å apart |
| `near_side_max_A`, `near_*` | The near side is the end of a verified row that stays, within 0.01 Å. `near_atom`, `near_reference`, `near_barrier_eV` and `near_rate_ps_inv` name that row |
| `predicted_rotation`, `far_rotation` | The product that the event predicts and the far sides of both saddles stand for the same signed rotation of the current pair |
| `saddle_max_A`, `kept_rotation` | A verified row that stays makes that same signed rotation, within 0.4 Å of the saddle and 5 meV of its barrier |
| `kept_product_max_A` | If the event predicts a turn on the current site (`predicted_on_site`), its product is the one of the kept row, within 0.4 Å |
| `far_product_max_A` | Otherwise the predicted product lies on the far side, within 0.4 Å |

A product at the next site stands for a rotation as follows. At the top of a rotation the split axis lies
half way between the old and the new one, and the ridge follows it to the next site. The hop to that site,
the half-way axis there and the one of the rotation on the current site are then parallel. Only one of
the four signed rotations fits. If the three are not parallel, the row stays and the list is held.

The rows are compared as they would be drawn: without those that leave the list, and with the path and the
barrier that a further refinement gives a kept row. The collector checks that the near row and the
rotation are both among the candidates of the draw, unless a drawn candidate was rejected in that step.

**One step back.** A failed row can also be a turn on the current site that would be lost. The step is tried
for every row that still has no path and does not leave as `elsewhere`, if its event predicts an on-site
rotation. It needs a further refinement that found a saddle within 5 meV of the listed barrier and more than
0.01 Å from the installed one. The path from that saddle has to miss the start too, by more than the matching
threshold of the engine (`[PSR] matching_score_thr`), 0.4 Å in the prepared input. The installed saddle is moved
back along the ridge, straight away from the further refinement, until the atom that moves farthest has moved by
0.01 Å. That is the limit within which the saddles of two copies have to agree. If the path now starts at the
current minimum and makes the predicted turn, the row takes that path and keeps its listed barrier. Without such
a path it stays `unresolved`.

A path found in this way, or by the one more refinement above, does not yet decide whether the row stays. The
row is compared with the others, and the table above gives its outcome: it can stay as `own_exit`, leave as
`copy`, or stay `unresolved`, for example if its group agrees only in part. `retry` says how the path was found,
whatever the outcome. It is `one step back` here, and `further_moved_A` and `further_barrier_eV` keep what the
further refinement gave.

The step does not ask whether the list already holds that signed rotation. If it does and the two rows are
no copies, for example with saddles more than 0.01 Å apart, both can stay. The turn then has two rates in
the draw.

No catalogue event is purged for a failed placement, because it may hold at other atoms.
`cu_pair_failures.jsonl` keeps the start, saddle and landing of each failed path, for the atoms it moves.

## Repeated paths

Two catalogue events can describe one path. If both rows stay in the draw, that path counts twice
and the wait is too short. Rows are copies if they agree as above and their barriers differ by at
most 1 meV. A verified row is kept before a failed one. Among equals the lowest event number, then atom,
decides, whatever the rate.

| Key | Case | Rule |
|---|---|---|
| `cu_unique_fast` | Distant pair, more than eight rows under 0.16 eV | Every one of these rows must be refined and valid, all eight directions present, and every pair within a direction a copy. Otherwise nothing is removed |
| `cu_unique_all` | Any state, all paths selected for comparison | One row is kept of each group in which every pair is a copy. Without this key, such a group flags the list if two or more verified rows of it are left after the other rules |

`cu_unique_fast` also switches on all of [Failed placements in the list](#failed-placements-in-the-list), at
any separation. A prepared input sets both keys. A grown catalogue often holds several events for one hop. If
two or more listed rows of such a group are verified, only `cu_unique_all` removes the copies, except where
`cu_unique_fast` reduces a distant pair to its eight translations. A failed copy whose group has at most one
verified row leaves with `cu_unique_fast` alone, at any separation.

Two copies of a hop can stop up to about 0.01 Å apart at the force limit of a refinement. If the
saddles agree within 0.01 Å and the barriers within 1 meV, the direct comparison decides. If not, and two rows
reach one product through saddles up to 0.4 Å apart, both are refined further and compared again. Close
saddles of one on-site rotation are the exception (see below): they are refined further only to compare a
failed row with a listed one. A further refinement counts only if it
still describes the path it started from:

- The saddle moved by at most 0.1 Å, or 0.4 Å for a rotation, and its barrier by at most 5 meV.
- It is reconstructed again and has to link the same two minima.

The two starts, the two saddles and the two products are then compared again on these new paths. The starts
and products have to agree within 0.01 Å before and after. If one pair of a group needs the further
refinement, every pair of that group is compared on it. If a further refinement does not count, two rows of one
on-site rotation count as two paths. For any other pair the comparison is then not settled, and the list is held.
The kept row takes over the path that was compared, so the draw executes that one. If its
barrier is more than 1 meV from the listed one, it gets that barrier and its rate too (`rerated`).

**The engine removes duplicates first,** within its matching threshold, 0.4 Å in the prepared input, and, at one
atom, within 0.1 eV. Each refined row it drops is reconstructed and compared again, whatever its rate.
`audit.merged` lists every one of these that stays out, with its evidence. The collector checks each.

| `kind` | A dropped row stays out because |
|---|---|
| `copy` | It is a copy of the kept row, and so is every pair of its group |
| `rotation` | It makes the same signed on-site rotation as the kept row, told by the labels of the atoms. Start and product agree within 0.01 Å, the saddles within 0.4 Å and the barriers within 5 meV, both from 0.16 to 0.35 eV |
| `returns` | It is an added copy that starts at the current minimum and comes back within 0.05 Å |

A `rotation` is compared with the rows that stay, each with the path and the barrier that it has in the
draw. If a further refinement moved the kept row out of these limits and no other row that stays is within
them, the dropped row returns, and the whole list is judged again. If a row that stays can no longer be told
from the new path of a kept row, the list is held.

A row that returns can itself stand for other dropped rows. Two rows need not support each other, though both
are supported by a third, so more than one set of rows can be valid to return. For the same listed and dropped
rows, the set does not depend on the order of the table: rows are taken by event number, then atom. Which rows
the engine lists and which it drops can depend on that order, and that can change the set and the rate.

The other valid sets are then judged one after the other, until the first flagged list, either of the two limits
below, or until none is left. A flagged list ends the search and is the one that is left. If every set that was
judged is clean, the first one counts, also if they differ in the rows or the rate. `audit.choices` gives the
returned rows, the total rate and the flag of the sets that were judged, each different report once, if there
was more than one. It does not show that every valid set was tried.

**Two limits end this search. The first set is then left, and its list is flagged:**

- More than 64 different sets of rows that return.
- More than 1024 orders of the rows tried to find them. An order counts once for each series of choices that is
  possible, and several series can end in one set. So a list can be flagged here although every order that was
  judged gave the same set.

The report of kind `choices` in `audit.filters` then gives the reason in its field `refused`. `audit.choices`
can be empty in that case. For a held step, `audit` is under `held_step` in `cu_pair.json`.

Rows with the same event number, atom and barrier have a `tied_rank` in `restored`, `choices`, `merged` and
`removed` (`kept_tied_rank` for a kept row). It counts them from 0, added copies last, in an order set by their
positions, which does not depend on the table. It says which row is which within the step and is no ranking by
distance.

Any other refined row that the engine dropped returns to the list (`audit.restored`) and is judged with it. A
comparison that cannot be settled then holds the list. `placements.left_out` gives the engine's own reason for each added copy.

`audit.filters` lists each path removed later with its kept path, the distances, the rates that were
resolved, and the total rate before and after. A doubtful case is left whole, named in `refused`, and
flags the draw. For a group that disagrees, `doubts` gives its rows, each pair that is no copy, the reason
and the distances. The comparison never uses the destination alone.

| Field of a copy | Meaning |
|---|---|
| `source_max_A`, `saddle_max_A`, `product_max_A` | Largest atom distance to the kept path, on the paths that were compared last |
| `first_…` of the three | The same before the further refinement, if there was one |
| `moved_A`, `kept_moved_A` | How far that refinement moved each saddle. The limit is 0.4 Å for a rotation, else 0.1 Å |
| `rotation`, `kept_rotation` | Signed on-site rotation of each path, or empty |
| `refined_barrier_eV`, `kept_refined_barrier_eV`, `kept_listed_barrier_eV` | Barriers after it, and the listed one of a kept row that was rerated |
| `group_rows`, `group_…` | Number of rows in the group, and the largest distances and barrier difference of any pair |

**Rotations have close saddles.** The energy is nearly flat across the top of an on-site rotation.
Refinements of one rotation stop 0.1 to 0.3 Å apart. In the states examined, some of these pairs were
one saddle, some were two with a ridge of about 2 meV between them, and some lay on a stretch where
0.1 Å changes the energy by 0.01 meV, so that the count has no sharp answer. Verified rows of this kind
stay in the list and are named in `audit.close_saddles`. The engine merges others before (`audit.merged`),
so a rotation can count once or several times. At 500 K each row carries about 0.5 % of the rate, and
one saved list held eight extra rows, 4 % together. They leave the rate of each hop and
capture as it is. But they raise the total, which shortens each wait, and they make a turn more likely,
which changes the exits of the next step.

## Placements that failed

`placements` lists what never reached the draw.

| Field | Meaning |
|---|---|
| `failed` | Refinements without a candidate: event, atom, number of copies, stored barrier and rate, reason |
| `left_out` | Added symmetry copies dropped by their check, and stored placements they replaced |
| `refine_cut_ps_inv` | Rate under which no event was refined |
| `unplaced_rate_ps_inv` | Stored rate of the added copies under that cut. They are missing from the draw |
| `unrefined_rate_ps_inv` | Summed rate of the unrefined candidates of the final list. They are in the draw at their stored barrier |

The first cut comes from stored rates. Once the list is refined and its repeats are gone, the two
rates above are compared with its total. If they exceed `1 - refine_thr` of it, slower events are
refined as well, until they do not. This bounds what was found and left unrefined. It says nothing
about exits that no search found, or whose placement failed.

A failed placement is either an event that does not apply at that atom, or an exit that was lost.
The record cannot tell which. A stored capture event is tried at every distant interstitial with the
same 9 Å environment and fails there, so a steady number of failures is normal.

pARTn tries a refinement up to five times, each with a new seed. `--refine-attempts` sets another
number. Fewer tries are safe only if a later one never rescues an exit. That has not been checked with
the default driver, nor within 7.5 Å of the vacancy, so five stays the default. Runs with a different
number are not pooled.

To test what the cut leaves out, prepare the same start twice, with and without `--refine-all`. That
option refines every placement and places every added copy. Compare the candidates of the same step.

## Neighbour skin

`--skin` of the preparation script sets the distance LAMMPS adds to the potential cutoff when it
lists neighbours. It takes a length in Å, or `default` for LAMMPS's own 2.0 Å. The forces are the
same with either. The number of pairs, the rebuilds and the rounding differ, so two runs with
different skins can follow different searches. The prepared value is 0.5 Å. It has been compared with
2.0 Å on distant pairs only. `cu_pair.json` records the value in use as `neighbor_skin_A`, and runs
with different values are not pooled.

## Files

The preparation script writes these. The collector compares the first three with the digests.

| File | Content |
|---|---|
| `initial_config.xyz` | The start |
| `Cu01.eam.alloy` | The potential |
| `input.in` | The input |
| `cu_inputs.sha256` | SHA-256 of the three, taken at preparation |

The run writes these. The collector reads the first two.

| File | Content |
|---|---|
| `cu_pair.json` | Settings, digests, outcome, clock, last two holds and barriers, counts |
| `cu_pair_steps.jsonl` | One line per accepted step: geometry before the event, hold in ps, every candidate with its rate, the selected one, the two random numbers of the draw, `audit`, `rejected`, `placements` |
| `cu_pair_failures.jsonl` | One line per failed placement that was judged while the list was settled, or drawn, with its path if known. If the list is settled again after a further refinement, a placement can have several lines |
| `cu_pair_held.npz` | The minimum of a held step, the known paths of the unresolved candidates of its list (`row<n>_…`), and those of drawn candidates that failed and left the list (`rejected<n>_…`) |
| `cu_pair_transition.npz` | The cell before the last event, at its saddle and after it, once the pair closes |

Indices start at zero. `refined` is `T` for a candidate refined at its atom in this step, and `F` for one
that takes the barrier of its stored event.

`rejected` holds each candidate that was drawn and then failed its reconstruction: the row, its index in
the list it was drawn from, the reason, the two random numbers of that draw and the total rate it was
made from. With the hold on, it is in `held_step`, whose list no longer has that row. With `cu_hold = False`
the draw is repeated without the row, as long as a candidate remains, and the accepted hold uses the final list. A path that ended in a
non-finite energy has no frames.

**Digests.** `libraries` in `cu_pair.json` gives, for LAMMPS, pARTn and IRA, the file that was loaded, its
SHA-256 (`sha256`) and that of its Python wrapper (`wrapper_sha256`). The loader itself is asked for the
file. LAMMPS and pARTn are checked on every worker. An entry is empty if the file is not known or the
workers differ.

- **Recombination distance:** from the ideal vacancy site to the midpoint of the two atoms that
  share a site, before the last event.
- **Saddle distance:** from the vacancy site to the interstitial atom that fills it, at the refined
  saddle. It is empty if a chain of atoms fills the vacancy or if the saddle was not refined.

## Collecting runs

`scripts/collect_cu_pairs.py` reads the accepted steps. It recomputes the rate of every candidate and the total,
and repeats the accepted choice and wait from their random numbers. It checks the recorded evidence for the
removed, merged and settled paths, that a group in doubt is still whole, and that each kept row is in the draw
or left the list in turn. It also tests that the unplaced and the unrefined rate together stay within
`1 - refine_thr` of the total. Every finished run that passes is listed, whatever its outcome.

Some things are not checked:

- **A rejected draw** is counted, but its choice is not repeated. In a step with a rejection the list changed
  after it was settled, so these checks are left out for that step: that groups in doubt are whole, that kept
  rows are in the draw, that the total and the unrefined rate agree with the record from before the draw, and
  that the unplaced and the unrefined rate together stay within `1 - refine_thr` of the total.
- **The list under `held_step`** is never checked.

These stop the collection before any table is written, normally with an error that names the folder:

- A `status` that is still `running`, or unknown. A killed job leaves `running` if the first summary was written
  and no final status replaced it.
- A required file or field that is missing or cannot be read, or an input that differs from its digest in
  `cu_inputs.sha256`.
- A step that fails one of the checks above, or counts and times in `cu_pair.json` that disagree with the steps.
- A run number or a seed that occurs twice at one temperature.
- Different code or settings at one temperature (see below).

Leave an unfinished folder, or one that fails a check, out of the command, keep it, and report it separately.

**Runs that are not pooled.** Each run is compared with the first one given for its temperature, in the columns
under *Code and settings* below and in nothing else. Other options of the input, for example `push_fraction`,
are not compared. A difference stops the collection, so collect such runs apart. If the version or a digest of
the code, a native library or a wrapper is missing in either run, that column is not compared. The runs are
listed, and the estimate of their temperature is withheld. **Whether mixed code stops the collection can then
depend on the order of the folders:** if the first one has no code digest, two others with different ones are
both listed. If one of those two comes first, the other stops the collection. No estimate is given either way.

| Table | Content |
|---|---|
| `<T>K.csv` | The first block of columns below, one row per run |
| `all_runs.csv` | The first three blocks, one row per run |
| `summary.csv` | Counts, estimate and settings per temperature |

**Each run**

| Column | Meaning |
|---|---|
| `run_number` | `--run-id` |
| `perfect_crystal` | 1 if the run recombined |
| `recombination_distance_A` | See above |
| `sia_orientation` | Axis of the split interstitial before the last event: x, y or z |
| `sia_vacancy_displacement_A` | Vector from the vacancy site to the midpoint of the interstitial, before the last event |
| `Ea_last_eV`, `Ea_prev_eV` | Barriers of the last accepted event and of the one before |
| `dT_last_s`, `dT_prev_s` | Their holds in seconds |
| `T_last_ps` | Time after the last accepted event |
| `notes` | The outcome if not recombined, and what to inspect |

The three geometry columns are filled only if the pair closed.

**Outcome and counts,** in `all_runs.csv`. The counts and peaks cover the accepted steps, not a held one.

| Column | Meaning |
|---|---|
| `status`, `temperature_K`, `seed`, `steps` | Outcome, and number of accepted events |
| `far_checks` | Draws in which the pair was distant (`audit.distant`) |
| `flagged_draws`, `warned_draws` | Draws from a flagged list, and draws with any warning |
| `rejected_placements` | Drawn candidates that failed |
| `failed_placements` | Refinements without a candidate, counted per copy |
| `removed_paths` | Rows removed as copies or as `elsewhere` (`audit.filters`) |
| `settled_placements` | Failed rows that were judged (`audit.settled`) |
| `restored_paths`, `merged_paths` | Rows the engine dropped that returned, and that stayed out |
| `peak_unplaced_rate_fraction`, `peak_unrefined_rate_fraction` | Largest share in a step of the two rates of `placements` |
| `peak_warned_rate_fraction` | The same for the rates of the warnings |
| `peak_close_saddle_rate_fraction`, `peak_merged_rate_fraction` | The same for close saddles that count, and for rotations that were merged |
| `saddle_refined`, `saddle_distance_A` | Whether the last saddle was refined (`T`), and its distance |
| `initial_sha256` | Digest of the start |

**Code and settings,** in `all_runs.csv` and `summary.csv`

| Column | Meaning |
|---|---|
| `pykmc_version`, `code_sha256` | Version, and digest of the Python sources |
| `lammps_…`, `partn_…`, `ira_…` | `sha256` and `wrapper_sha256` of each |
| `potential_sha256` | Digest of the potential |
| `fire_mode`, `neighbor_skin_A`, `searches_per_label`, `refine_attempts` | `--driver`, `--skin`, `--searches`, `--refine-attempts` |
| `refine_thr`, `refine_all`, `check_paths`, `check_rotations`, `unique_fast`, `unique_all`, `hold` | The options of the same name |
| `mpi_sessions`, `sites`, `a_A`, `k0_ps_inv`, `kb_eV_K` | Workers, lattice sites, lattice constant, prefactor, Boltzmann constant |

**Each temperature,** in `summary.csv`: `total` is the number of runs. One column per outcome counts them by
`status`. The counts above are summed and the peaks are the largest.

| Column | Meaning |
|---|---|
| `runs_to_review` | Runs with a flagged draw or a rejected placement in an accepted step. A hold alone does not count. Check the column `unresolved` separately |
| `runs_of_unknown_code` | Runs with a missing version or identity digest |
| `mean_ps` | Mean time to recombination |
| `bulk_barrier_eV`, `nu_path_ps_inv` | `--bulk-barrier-eV`, and the rate of that one path |
| `V_rate_omega` | V/Ω |

The mean time is given only if every run at a temperature recombined, none has a flagged draw or a
rejected placement, and no version or identity digest is missing. With `--bulk-barrier-eV`, V/Ω is the number
of sites divided by the mean time and by the rate of one lone-interstitial path. The collector cannot know about a folder that is not
given to it. Keep a list of every planned start.
