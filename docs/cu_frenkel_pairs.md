# Cu Frenkel Pairs

This page describes the record of a run of one vacancy and one interstitial in fcc Cu, the checks
behind it and its file formats. The commands are in the
guide of the example, `examples/Cu_FP/README.md`.

`[Control] cu_pair_run_id` switches the record on. This key alone can already change the list of exits: if too
much of its rate is not refined, [slower events are refined as well](#placements-that-failed) before the first draw of
a step. With `cu_check_paths`, which a prepared input sets, the list is also checked before that draw. Up to then,
only two things change it: that further refinement, and the treatment of repeated and failed paths, which
includes the refined rows that the engine's own duplicate checks dropped. The cell must be a cubic,
periodic fcc Cu cell with an ideal site at the origin and 4n³ atoms. The run needs `[IRA] added_copies = True`, a nonzero seed, native pARTn for searches and
refinements, a constant prefactor, `[Control] refine_thr` above 0 and at most 1, the environment style `cna/graph`
and fresh searches. Basins, recycling, event caches, active volumes, an `[EventSearch] defect_volume_mode` other than
`off`, `[Reconstruction] preselect_directions`, bias, loaded catalogues or visited environments, and restarts are
refused, because each of them can change the list of exits or the clock of a step.

The key also changes what `refine_thr` means. In such a run the refined events carry that share of the summed rate. In
any other run a [single rate is compared with the total](general_algorithm.md#4-refinement), and slower events can
carry more than `1 - refine_thr` together.

**Keep `cu_check_paths` on for every run that you will collect.** With it off, no list is checked, so no draw can be
flagged. The collector lists such a run with the note `paths not checked`, and withholds the estimate of its
temperature. A prepared input has the key on.

## Outcome

Every atom is assigned to its nearest ideal site. One empty site and one doubly occupied site make
a pair. The run ends as `recombined` only if an accepted event fills every site and the engine also
finds only crystalline environments. A tie, several defects or a disagreement of the two tests is
`ambiguous`. The other outcomes are `step_limit`, `time_limit`, `no_events`, `no_valid_event`,
`invalid_clock`, `refused`, `initially_perfect` and `unresolved`. The last one ends a run at a list in
doubt, or at a drawn exit that failed, before time passes. A status of `running` after the job ended means
an incomplete record.

## Checks of each step

The list of a step is checked before its first draw only. A second draw in the same step, after a rejection, is
possible only if the hold is off. The rows that remain are then not checked again.

A pair is called distant if its defects are at least 18 Å apart and the cell has six environment
labels.

| Key | Candidates | What is checked |
|---|---|---|
| `cu_check_paths` | All below 0.16 eV. Of the others, the refined ones that are not among the slowest rows of the list. Those are taken in increasing rate order, refined or not, up to a cumulative share of `1 - refine_thr` of its rate | Each is reconstructed from its saddle and has to start at the current minimum. A distant pair must have all eight translations, each once |
| `cu_check_rotations` | 0.16 to 0.35 eV, distant pairs | All four signed on-site rotations |

On this page, a range of 0.16 to 0.35 eV includes 0.16 eV and leaves out 0.35 eV. A candidate is called refined if it is
marked `T`, and unrefined if it is marked `F`, also if a [later check](#files) refined it.

Two candidates are the same path if all atoms of the cell agree within 0.01 Å at the start, at the saddle and at the
product, and their barriers within 1 meV. Every check for copies below uses this one comparison. All paths selected for
comparison are compared before any row is removed. These are the listed refined rows except the slowest, every refined
row that the engine dropped, the listed refined rows whose barrier is within 10 meV of a dropped one, and, for a distant
pair with `cu_unique_fast`, every row below 0.16 eV. A failed row among them takes part only if its path starts at the
current minimum, and links that to another one or comes back to it. **Rows linked by a comparison form a group, and a
group loses copies only if every pair of it agrees.** Any other group stays whole and flags the list, whatever the order
of its rows. Two different saddles that reach one product are two paths. The label of a path that fails depends on the
check that it failed. An error of the engine's reconstruction gives `unresolved`, also if the engine rejects the start.
If the engine accepts the path but it starts more than 0.01 Å from the current minimum, it is a `source_mismatch`. So a
path that starts too far away can have either label. If it starts there and also ends within 0.05 Å of the current
minimum, it goes nowhere and is labelled `returns`. The engine accepts such a path if its event predicts a short move.
Among the paths of the first check, a repeated one or one in any of these three states sets `flagged`, unless the rules
below settle it. Missing translations are looked for only if the pair is distant, and set it too. For a distant pair
with `cu_check_rotations`, a repeated path from 0.16 to 0.35 eV sets it as well, also among rows that the first check
skips. On-site rotations that are missing, and candidates in that range that fail but are not part of the first check,
set it only if together they would carry more than `1 - refine_thr` of the rate.

**A flagged list is held.** No draw is made from it and no time passes. The run ends as `unresolved`,
with the list under `held_step` in `cu_pair.json`, the minimum and the available frames of its failed rows in
`cu_pair_held.npz` (see [Files](#files)) and the catalogue in `reference_table.pickle`.

A run is held after a draw in one case. From 0.16 eV on, the first check skips the unrefined candidates. It also skips
the slowest rows of the list, as defined in the table above. A row can be in both sets or in only one, and the limit of
`1 - refine_thr` holds for the slowest rows alone, not for the two sets together. The rate that is not refined or not
placed has [a limit of its own](#placements-that-failed). Later checks can still reach some of the skipped rows. If one
of them is drawn and then fails its reconstruction, or its path goes nowhere, the draw was made, but no time passes and
the run ends as `unresolved` too. That candidate leaves the list, and `rejected` in `held_step` keeps it (see
[Files](#files)).

Both stops need `cu_check_paths`. Without it nothing here is checked, and `cu_hold` has no effect. Such a run
can be collected, but it [gives no estimate](#collecting-runs).

With `cu_hold = False` (`--no-hold`) a flagged list is drawn from and stays flagged, and a failed
candidate is rejected and the draw repeated from the candidates that remain. If none remains, the run ends as
`no_valid_event`, and if their rates give no finite clock, as `invalid_clock`. That is for tests: a run with a
flagged draw or a rejected one withholds the estimate of its temperature.

The warnings below are kept in `audit.warnings`, and `pykmc.log` gives the summed rate of each kind. The other
reasons for a flag are not warnings. They are in `audit`, under `missing`, `repeated`, `overlapping_paths`,
`observations`, `rotations` and the `refused` of `filters`.

| Warning | Meaning | Flags the list |
|---|---|---|
| `unresolved_exit` | A refined candidate is `unresolved`, a `source_mismatch` or `returns`, or its barrier is negative or not finite, and the rules below did not settle it. An unrefined one gets no such warning, and neither does one of the slowest, unless it failed [while it was not among them](#second-tries-for-a-list-in-doubt) in this step, or when it was tried as the way back, or is an [added copy](#failed-placements-in-the-list) that fails. Without the warning it can still flag the list (see [below](#failed-placements-in-the-list)) | Yes |
| `lost_return` | No exit undoes the last hop. The way back has to be reconstructed with its barrier within 0.05 eV of the expected one, its saddle within 0.05 Å of the saddle of the hop and its product within 0.05 Å of the previous minimum. It has to end more than 0.05 Å from the current one. If the last step ended within 0.05 Å of its start, it returned there and no candidate counts as its way back. For an on-site rotation, told by the labels of its atoms, only the saddle limit widens, to 0.4 Å. An atom that crosses the 9 Å shell can hide it | If its `share` is above `1 - refine_thr`. That is its rate over the summed rate of the whole list and itself. The collector computes it again from the step |
| `slow_exit_not_placed` | With `cu_check_rotations`, for a pair that is not distant: an event with a stored barrier from 0.16 to 0.35 eV could not be placed at an atom. It may not apply there | No |

`audit.way_back` names an exit that undoes the last hop, if one was found.

### Second tries for a list in doubt

Before a flagged list is held, two things are tried, each at most once in a step. The second is tried if the list is
still flagged after the first, or if `lost_return` flagged an earlier list of the step and the way back is still lost.
So another exit that the first one adds cannot keep the way back from being tried. A list that was not flagged is
never changed by them.

1. **Failed rotations are refined again.** These are the placements in `placements.failed` with a stored barrier from
   0.16 to 0.35 eV for which pARTn gave no saddle within its limits. For a pair that is not distant, such a failure
   alone is only a warning, so something else has to flag the list. A pair in a strained cell can need more force
   calls, and many small shifts can add up to more than 0.4 Å over all atoms although the saddle is the right one. The
   second try allows 600 force calls (`r_nevalf_max`) and 0.8 Å over all atoms (`r_delr_sad_thr`), or the values of
   the input if they are larger. An atom that is 0.4 Å or more from where it started refuses the saddle, or a smaller
   `r_delr_sad_max_thr` of the input. That bounds the shifts and does not prove that it is the same saddle. The barrier
   must still be within `refined_energy_thr` of the stored one, and the list is checked again below. The force calls
   are per attempt of pARTn. With the default five attempts (`r_max_attempts`), one placement can use up to
   3,000, without the relaxation of the other atoms before the first.
2. **A lost way back is refined from the saddle of the hop.** An atom that crosses the 9 Å shell changes the label of
   the environment, so the stored reverse of the hop is no longer tried at its atom. The step before executed the hop,
   so its saddle and the minimum before it are known and are used instead, under the usual limits of the refinement.
   If the hop was marked `F`, that saddle can be the one of its stored event, matched onto the atoms and not refined
   there. The way back is refined and checked all the same. It is centred on the atom that moves most from the present
   minimum to that saddle, which can be another one than in the hop. The result carries the number of the stored
   reverse. If the catalogue has none, nothing is tried. If the path of that stored event, matched onto the present
   atoms around that centre, does not lead over the saddle to the minimum before the hop, nothing is refined. Labels
   are not compared for this. An event and its reverse that were stored together have swapped labels, but the reverse
   can also be an older event, which was linked by its starting label, its barrier and its path, whatever its label at
   the end. And the present label can have changed. If the last step ended within 0.05 Å of its start, nothing is
   refined either. The refined path is then reconstructed by itself. It joins the list only if it is an exit by the
   rule below, and its barrier, its saddle and its product, over the whole cell, are within the limits of
   `lost_return`. If that no longer holds once the list is settled, it is taken out again and the list is built
   without it.

If either gives a candidate, the list is built, compared and judged again from the start by the same rules, with the same
limits. If it is still flagged, it is held.

One rule decides what either try may add, which row can count as the way back at all, and which row is verified before
the draw. In the settled list, the barrier has to be finite and not negative, and the path has to pass its
reconstruction, start at the current minimum and end more than 0.05 Å from it. A draw executes that very path. If the
reconstruction fails, it does not count that the path landed at another minimum, unless [settling the
list](#failed-placements-in-the-list) gave the row that path (`own_exit`). A row of a second try that breaks the rule is
taken out, and the list is built and judged without it. Any other row that has to be verified and breaks it holds the
list (`unresolved_exit`). One of the slowest rows is not verified unless a check above asks for it. If it is drawn, it
has to start and end by this rule as well, before any time passes.

Any other row that a second try of a rotation found stays, also one close to the lost way back, and counts like a row
that was found at first. Its rate is in the draw and in the total for the `share` of a lost way back, so one list gets
one verdict, however its exits were found. Such a row can bring that share under the limit. The way back is then tried
all the same, and if that fails, the list is drawn from with the warning `lost_return`.

**A row that failed stays in question for the rest of the step.** A second try can raise the total rate, so that a
failed row is now among the slowest, whose paths are not checked one by one. A further refinement can also give it a
slower rate. Neither clears it. If a row was marked `T` and its path failed while it was not among the slowest, at the
rate that it was listed with or at a later one, or if its rate was part of what flagged the rotations of a distant pair,
it has to be settled or verified in that list and in every later one of the step, by the rule above. Otherwise it gives
an `unresolved_exit`. The search for the way back can also be the first to try one of the slowest rows. If that
row is marked `T` and fails, the list is settled again with it before anything is drawn.

The seeds of the second tries, and of every refinement that they cause later in the step, come from a stream of their
own, so the random numbers of the draw stay the same.

`audit.rescued` gives what was tried, by `kind`. A `retry` has the `placements` with their first reason, and `found`
counts those whose second try gave a candidate, less those taken out again by the rule above. It does not go down if
settling the list removes one, for example as a copy of another row. Such a row is named in `audit.merged` or in the
`removed` of `audit.filters`, so the try can have added fewer rows to the draw than `found` says. The ones taken out by
the rule are under `withdrawn`, each with the event, the atom, the symmetry of the event (`copy`) and the `reason`. The
last reason of one that failed again or was taken out is in `placements.failed`. A `way_back` has the event and the atom of the hop (`hop_reference`, `hop_atom`), the
stored reverse and the atom it was centred on (`reference`, `atom`), `found`, and the `reason` if it was not found.

The limits of a second try depend on the input. `cu_pair.json` records those of a first try (`refine_evaluations`,
`refine_norm_A`, `refine_atom_A`) and of a second one (`retry_evaluations`, `retry_norm_A`, `retry_atom_A`), and runs
that differ in any of them are not pooled.

Only the exits named above are recovered. Another exit that a changed label hides has no known saddle, and is
found only by the searches of the new label.

## Failed placements in the list

A candidate fails if the relaxations from its saddle miss the current minimum or the end that its event predicts, both
come back to the current minimum, or give a position or an energy that is not finite. Its rate would still shorten the
wait, even if another candidate is drawn. With `cu_unique_fast`, where the relaxations went decides, and `audit.settled`
reports the outcome. The rules for [repeated paths](#repeated-paths) that run after this do not change it. This covers
the failures met while the list that is left was settled. Rows that had the same event number, atom and barrier before
they were judged share one entry. A failed row that the engine had dropped and that stays out is in `audit.merged`
instead (see [Repeated paths](#repeated-paths)). A row that first fails in the later checks, or once it is drawn, is not
settled.

| Outcome | Condition | Effect |
|---|---|---|
| `copy` | It is in a group in which every pair is a copy. Some pairs are first refined to a tenth of the force limit (see [Repeated paths](#repeated-paths) for which). If the group holds two or more verified rows that are listed, `cu_unique_all` is needed too | It leaves the list, and one row of the group stays |
| `own_exit` | The path links the current minimum to another one, and no other candidate is linked to it. In a group whose listed rows all failed, and in which every pair is a copy, the one that is kept counts as this too, if its own path is such an exit | It stays, with the end that was measured |
| `elsewhere` | Its saddle is on the ridge of a rotation that the list holds, but joins two other minima (see below) | It leaves the list, and the rotation stays |
| `unresolved` | Anything else. A row whose path neither links the current minimum to another one nor comes back to it is first refined once more, from its own saddle to a tenth of the force limit | It stays, and the list is flagged. Two exceptions are below: a row that got a valid path, and one among the slowest |

**An `unresolved` row can have a valid path.** If two or more verified rows of its group are still listed and
`cu_unique_all` is off, a failed row does not leave as a `copy`. Its outcome is then `unresolved`, even if the one more
refinement gave it a valid path, that is one that passes its reconstruction. The filter that tries to reduce a distant
pair to eight translations (`cu_unique_fast`, see [Repeated paths](#repeated-paths)) then treats this row like a
verified one, except that a row whose first path held is kept before it. It can remove it, and the list can end without
a flag. If that filter removes nothing, the list is flagged. `audit.filters` names the removed rows, and `audit.flagged`
says whether the list was flagged.

**A slow failed row can still count.** The slowest rows, which together carry at most `1 - refine_thr` of the
rate, are left out of the individual check, so such a row gives no `unresolved_exit` and does not flag the list
by that, unless it [failed before in this step](#second-tries-for-a-list-in-doubt) while it was not among them, or when
it was tried as the way back of the last hop. An added symmetry copy that fails is no exception: the engine never draws
from one, so unless it is settled it gives an `unresolved_exit` at any rate. The other [checks](#checks-of-each-step) can still reach it. Below 0.16 eV
a row that stays `unresolved` and has no valid path flags the list. From 0.16 to 0.35 eV, for a distant pair with `cu_check_rotations`, the rate of
such a row is added to that of the missing rotations, and the sum can flag the list. If the row was compared with
others, a group that agrees only in part flags it too.

That one more refinement (`refined_again`) counts only if it is still the saddle that was installed. No
atom of the whole cell may be more than 0.1 Å from it, by minimum images, and the barrier may change by
5 meV at most. The limit is 0.4 Å if the event predicts an on-site rotation and the new path makes the
same one (`rotation`). If it also gives a path from the current minimum to another one, the row takes the new barrier
and its rate (`rerated` in `audit.filters`). If its path comes back here (`returns` in `retry`), that only serves to tell
which rows are copies of it. The row keeps its saddle, its barrier and its rate, and is no exit. `retry` records the
outcome, and if a saddle was found, `moved_A`, `moved_limit_A` and `refined_barrier_eV` do too. `retry_error` and `retry_message` say why the reconstruction from the
new saddle failed. A refinement that gives a position or an energy that is not finite is no saddle (`no finite saddle`),
and none of its numbers is used or recorded.

**A rotation can fail at the next site.** The top of an on-site rotation is a flat ridge that runs on to
the neighbouring site. The energy changes by about 1 meV over 0.3 Å, so a refinement can stop anywhere on it.
On the far part, the two sides are the neighbouring minimum, one 0.1 eV hop away, and the turned pair there.
Such a saddle is no exit of the current minimum. The row leaves the list only if all of this is measured,
and `audit.filters` keeps it under `elsewhere`:

| Field | Condition |
|---|---|
| `clear_A` | The smallest distance from the current minimum to the end of three relaxations: one toward the start, at the push of a reconstruction (the near side), and two to the other side, toward the predicted product and straight away from the near side. It has to be above 0.4 Å. If the further refinement found a saddle, the three from there count too |
| `parted_A` | The smallest distance between the near side and an end on the other side, for the same saddles. An end within 0.4 Å of the near side is left out, and for each saddle one has to remain |
| `near_side_max_A`, `near_*` | The near side of the installed saddle is the end of a verified row that stays, within 0.01 Å. `near_atom`, `near_reference`, `near_barrier_eV` and `near_rate_ps_inv` name that row |
| `predicted_rotation`, `far_rotation` | The product that the event predicts and the far sides of both saddles stand for the same signed rotation of the current pair |
| `saddle_max_A`, `kept_rotation` | A verified row that stays makes that same signed rotation, within 0.4 Å of the installed saddle and 5 meV of the listed barrier. Its own barrier is from 0.16 to 0.35 eV |
| `kept_product_max_A` | If the event predicts a turn on the current site (`predicted_on_site`), its product is the one of the kept row, within 0.4 Å for the neighbour atoms of the event |
| `far_product_max_A` | Otherwise the predicted product lies on the far side of the installed saddle, within 0.4 Å for the same atoms |

The other distances in this table are the largest of any atom of the cell. Three more conditions are not in the table.
Each of the three ends has to be a pair. A relaxation toward the start with a third of the push has to end within
0.01 Å of the near side. Its own distance from the current minimum is not part of `clear_A`. And if the further
refinement found a saddle, its barrier has to be within 5 meV of the listed one.

A product at the next site stands for a rotation as follows. At the top of a rotation the split axis lies
half way between the old and the new one, and the ridge follows it to the next site. The hop to that site,
the half-way axis there and the one of the rotation on the current site are then parallel. Only one of
the four signed rotations fits. If the three are not parallel, the row stays `unresolved`.

The rows are compared as they would be drawn, without those that leave the list. If a kept row was compared with its
copies after a further refinement, it takes the refined path, but keeps its listed barrier unless the two barriers
differ by more than 1 meV. For an accepted step, the collector looks for a candidate of the
draw with the label (atom, event, barrier and rate) of the near row, and for one with that of the rotation. It leaves
this out if a drawn candidate was rejected in that step.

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
`copy`, or stay `unresolved`, for example if its group agrees only in part, or if two or more verified rows of it are
still listed and `cu_unique_all` is off. `retry` says how the path was found,
whatever the outcome. It is `one step back` here, and `further_moved_A` and `further_barrier_eV` keep what the
further refinement gave.

The step does not ask whether the list already holds that signed rotation. If it does and the two rows are
no copies, for example with saddles more than 0.01 Å apart, both can stay. The turn then has two rates in
the draw.

No catalogue event is purged for a failed placement, because it may hold at other atoms.
`cu_pair_failures.jsonl` keeps the failed placements that `audit.settled` names and those that failed once drawn,
with the frames that are available. It does not hold every failed path (see [Files](#files)).

## Repeated paths

Two catalogue events can describe one path. If both rows stay in the draw, that path counts twice and the wait is too
short. Rows are copies if they agree as above and their barriers differ by at most 1 meV. One order decides which row is
kept, in every rule below: a verified row first, then a failed one that got a [valid
path](#failed-placements-in-the-list) while the list was settled, then any other failed one. Among equals, one that
undoes the last hop comes first. The rank decides the rest, and is set before failed placements are settled. It starts
with the lowest event number, then the lowest atom. In a tie a row that is no added copy comes first, then the lower
barrier, then an order of the stored geometry, and last the order of the table. A failed row never takes the place of a
verified one.

| Key | Case | Rule |
|---|---|---|
| `cu_unique_fast` | Distant pair, more than eight rows under 0.16 eV | Every one of these rows must be refined, valid (an `own_exit` counts, and so does a failed row that then got a valid path) and a translation, all eight directions present, and the rows of each direction in one group in which every pair is a copy. Otherwise this rule removes nothing and flags the list |
| `cu_unique_all` | Any state, all paths selected for comparison | One row is kept of each group in which every pair is a copy. Without this key, such a group flags the list if two or more verified rows of it are left after the other rules |

**The distant filter can leave fewer than eight directions below 0.16 eV.** For each direction it keeps the first row by
the order above that is left of the whole group, and removes the other ones below 0.16 eV. A group can span that limit.
If the kept row is at or above 0.16 eV, or gets such a barrier from a further refinement, the direction can disappear
from the rows below the limit. The other rules that remove copies can have the same effect. The [final direction
check](#checks-of-each-step) of `cu_check_paths` flags the list of a distant pair if a direction is missing.

**The way back of the last hop is kept before its copies.** Two rows can be one path by these limits, and only one of
them within those of `lost_return`. So among verified rows, one that undoes the last hop is kept before the others. It is
told by the path and the barrier that the draw would execute. If a further refinement changes them, the new ones count,
also for a row whose listed barrier is outside those limits. It is checked again once the list is settled.

**A better row that the engine dropped takes the place of the listed one.** The engine keeps the row that came first in
the table. If the dropped row comes before all listed rows that the engine could have dropped it for, by the order above,
it returns (`audit.restored`), and the rows that it replaces are judged as if they had been dropped instead. Two limits
keep this from removing a path or a rate that the settings protect:

- Without `cu_unique_all`, two verified copies that the engine could not have dropped for each other are both listed and
  flag the list, also if it had dropped one or both for a third row.
- One row stands for several dropped or replaced rotations only if these agree with each other too, however each of them
  came to be out. If two of them are 0.5 Å apart, a rotation between them stands for one, and the other one returns if no
  other row can stand for it.

**The order of the table does not decide what stays.** The rows that the engine listed and the refined ones that it dropped
are put in one order by their content. What the engine would have dropped in that order is worked out with its own
conditions, and all rules here start from that. The engine drops an added copy that fails or comes back to the start
whatever is near it. So these are told first, each by its own path, and no other row is dropped for one of them. The same rows with the same paths give the same list, the same total and the
same flag, however the catalogue was sorted. This is no statement about what the engine finds: another order can give
other random numbers to a refinement, and so another saddle. The event numbers are part of the content, so a catalogue
that numbers its events differently can keep other rows. Rows that are equal in all their content keep the order of the
table, and an unrefined row that the engine would drop in this order stays out without a look at its path.

`cu_unique_fast` also switches on all of [Failed placements in the list](#failed-placements-in-the-list), at
any separation. A prepared input sets both keys. A grown catalogue often holds several events for one hop. The
copies among them leave the list only if every pair of their group is a copy. If two or more verified rows of such a
group are listed, that also needs `cu_unique_all`, except for the rows that the distant filter removes. If at most
one is listed, `cu_unique_fast` alone removes the failed copies from the list, at any separation, except the row that
is kept. That is the verified one, or one of the failed ones if no verified row of the group is listed (`own_exit`).

Two copies of a hop can stop up to about 0.01 Å apart at the force limit of a refinement. Two rows are
compared as follows:

- **Two paths,** if their products are more than 0.1 Å or their saddles more than 0.4 Å apart.
- **Direct comparison,** if the saddles agree within 0.01 Å and the barriers within 1 meV. The rows are copies if
  their starts and products agree within 0.01 Å too. If not, the comparison is not settled. This pair does not ask
  for a further refinement.
- **Further refinement** of both rows in all other cases, that is with a saddle gap above 0.01 Å or a barrier gap
  above 1 meV. Rotations are the exception: two rows that make the same signed on-site rotation, both with barriers
  of at least 0.16 eV, are refined further only to compare a failed row with a listed one. Otherwise they count as
  two paths if their saddles are more than 0.01 Å apart, and the comparison is not settled if they are not.

A further refinement counts only if it still describes the path it started from:

- The saddle moved by at most 0.1 Å, or 0.4 Å for a rotation, and its barrier by at most 5 meV.
- It is reconstructed again and has to link the same two minima.

The two starts, the two saddles and the two products are then compared again on these new paths:

- Saddles within 0.01 Å: the rows are copies if their barriers agree within 1 meV, and their starts and products
  within 0.01 Å before and after. If not, the comparison is not settled.
- Saddles farther apart: the rows are two paths if the gap is above 0.1 Å, if the barriers differ by more than
  1 meV, or if they are a rotation as above. If not, the comparison is not settled.
- A further refinement that does not count: two rows of a rotation as above count as two paths. For any other pair
  the comparison is not settled.

A comparison that is not settled flags the list. If every pair of a group agrees and one of them needed the further
refinement, every pair of that group is compared on it. The kept row takes over the path that was compared, so the draw executes that one. If its
barrier is more than 1 meV from the listed one, it gets that barrier and its rate too (`rerated`).

**The engine removes duplicates first,** within its matching threshold, 0.4 Å in the prepared input. For ordinary rows
at the same atom it also requires a barrier difference below 0.1 eV. Its later check of added copies has no barrier
cutoff. The engine also drops an added copy that fails its reconstruction or comes back to the start. With
`cu_check_paths`, each refined row it dropped is reconstructed, whatever its rate, and compared again if that gives a
path.

**`audit.merged` lists the refined rows that are out in the end, with their evidence. It is not the list of what the engine
dropped.** A row that the engine had dropped can return, and is then in `audit.restored` instead. A row that the engine
had kept is in `audit.merged` if a dropped one took its place. Copies that a filter removed from the settled list are in
`audit.filters`, and those that left as failed copies too. The record does not say of a row in `audit.merged` which of
the two it was. The collector checks the recorded numbers of each merge in accepted steps. It skips the held list.

| `kind` | A row that was dropped or replaced stays out because |
|---|---|
| `copy` | It is a copy of the kept row, and so is every pair of its group |
| `rotation` | It makes the same signed on-site rotation as the kept row, told by the labels of the atoms. Start and product agree within 0.01 Å, the saddles within 0.4 Å and the barriers within 5 meV, both from 0.16 to 0.35 eV. Every pair of its own group is a copy |
| `returns` | It is an added copy that starts at the current minimum and comes back within 0.05 Å. No other row plays a part in this |

A `rotation` is compared with the rows that stay, each with the path and the barrier that it has in the draw. If a
further refinement moved the kept row out of these limits and no other row that stays is within them, the row returns,
and the whole list is judged again. Every way to share these rotations among the rows that stay is considered first, so
that as few as possible return. Rotations that share a row have to agree with each other. If their starts or products are
0.01 to 0.02 Å apart although each agrees with the shared row, they stay out but the list is flagged, as they
could be one path or two. That holds however little the rate depends on it. If a row that stays can no longer be told from the new path of a kept row, the list
is flagged.

A row that returns can itself stand for other dropped rows. Two rows need not support each other, though both are
supported by a third, so more than one set of rows can be valid to return. The first set is found by taking the rows by
the rank described above. If the cutoff for the [slowest rows](#checks-of-each-step) falls between two rows of equal
rate, the rank decides that too.

The other valid sets are then judged one after the other, until the first flagged list, either of the two limits
below, or until none is left. A flagged list ends the search and is the one that is left. If every set that was
judged is clean, the first one is left. A set is judged with its own reasons for a flag, also if these are only that it
leaves open which rotations share a row. **The list is flagged too if two sets leave different numbers of rows and their
totals differ by more than `1 - refine_thr` of the larger one,** because nothing measured tells which total is right. The
least and the largest total for each number of rows count, whenever they were found. The `refused` of a report of
kind `choices` in `audit.filters` then gives the two that differ most, their
difference as a share of the larger one, and the limit. Sets that leave equally many rows can still
differ in which row stands for a rotation, and so in its barrier, by up to the 5 meV of a merge. That is no reason for a
flag. `audit.choices` gives the returned rows, the total rate and the flag of the sets that were judged,
each different report once, if there was more than one. It does not show that every valid set was tried.

**Two limits end this search. The first set is then left, and its list is flagged:**

- More than 64 different sets of rows that return.
- More than 1024 orders of the rows tried to find them. An order counts once for each series of choices that is
  possible, and several series can end in one set. So a list can be flagged here although every order that was
  judged gave the same set.

The search for the row that stands for each rotation has a limit of its own, 4096 placements tried. Past it the best
one found is left and flagged. A report of kind `choices` gives each of these reasons in its field `refused`. `audit.choices`
can be empty in that case. For a held step, `audit` is under `held_step` in `cu_pair.json`.

Rows that share a label (event number, atom, barrier and rate) before failed placements are settled get a `tied_rank`. It
is given in `restored`, `choices`, `merged` and `removed` (`kept_tied_rank` for a kept row). It counts these rows from 0,
added copies last. The stored geometry orders rows that are otherwise equal. If that ties too, their order in the
assembled table decides, in which the listed rows come before those that the engine dropped. The rank is no ranking by
distance. A row keeps its rank, or stays without one, when its barrier changes. So two labels that become equal later
may have no ranks, or equal ones, and then the ranks do not tell them apart. The candidates of the draw, `doubts`,
`settled`, `rerated` and the `near_` labels have no rank. So it cannot say which of several candidates with one label is
meant.

Any other refined row that the engine dropped returns to the list (`audit.restored`) and is judged with it. A
comparison that cannot be settled then flags the list. `placements.left_out` gives the engine's own reason for each
added copy that it dropped, also for one that returned.

`audit.filters` lists each path removed later with its kept path, the distances, the rates that were
resolved, and the total rate before and after. A doubtful case is left whole, named in `refused`, and
flags the list. For a group that disagrees, `doubts` gives its rows, each pair that is no copy, the reason
and the distances. A common destination alone never makes two rows copies.

| Field of a copy | Meaning |
|---|---|
| `source_max_A`, `saddle_max_A`, `product_max_A` | Largest atom distance to the kept path, on the paths that were compared last |
| `first_…` of the three | The same before the further refinement, if there was one |
| `moved_A`, `kept_moved_A` | How far that refinement moved each saddle. The limit is 0.4 Å for a rotation, else 0.1 Å |
| `rotation`, `kept_rotation` | Signed on-site rotation of each path, or empty. Only given after a further refinement |
| `refined_barrier_eV`, `kept_refined_barrier_eV`, `kept_listed_barrier_eV` | Barriers after it, and the one that a kept row had before a comparison rerated it |
| `group_rows`, `group_…` | Number of rows in the group, and the largest distances and barrier difference of any pair |

**Rotations have close saddles.** The energy is nearly flat across the top of an on-site rotation.
Refinements of one rotation can stop 0.1 to 0.3 Å apart. In the states examined, some of these pairs were
one saddle, some were two with a ridge of about 2 meV between them, and some lay on a stretch where
0.1 Å changes the energy by 0.01 meV, so that the count has no sharp answer. Verified rows of this kind
stay in the list, and the engine drops others before, so a turn can contribute more than once.

The record does not count these turns completely. `audit.close_saddles` looks only at the refined rows that were
verified before the draw. These are the ones that are not among the slowest, and also a slow one that [failed before in
this step](#second-tries-for-a-list-in-doubt) while it was not among them, if they are exits now. For each it names at most one
earlier row, of any hop, with the product within 0.01 Å and the saddle more than 0.01 and up to 0.4 Å away.
`audit.merged` lists the refined rows that are out in the end because of the row that is kept, whichever of them the
engine had dropped. A turn that repeats can be missing from both, so no entry does not mean no repeat.

In the runs examined at 500 K each row carries about 0.5 % of the rate, and
one saved list held eight extra rows, 4 % together. They leave the rate of each hop and
capture as it is. But they raise the total, which shortens each wait, and they make a turn more likely,
which changes the exits of the next step.

## Placements that failed

`placements` records the placements that gave no candidate, the copies that the engine left out at first, and the
rates that were not placed or not refined.

| Field | Meaning |
|---|---|
| `failed` | Placements without a candidate, because the match to the site or the refinement failed: event, atom, number of copies, stored barrier and rate, reason, and which symmetry of the event (`copy`) if it was matched. A [second try](#second-tries-for-a-list-in-doubt) that fails, or whose candidate is taken out again, replaces its entry |
| `left_out` | Added symmetry copies dropped by the engine's check, and stored placements they replaced. The refined ones are [compared again](#repeated-paths), and one can return to the list (`audit.restored`) |
| `refine_cut_ps_inv` | Stored rate under which the ordinary refinement pass refined no event |
| `unplaced_rate_ps_inv` | Stored rate of the added copies under that cut. They are missing from the draw |
| `unrefined_rate_ps_inv` | Summed rate of the candidates marked `F`, as they stand before the first draw. A [later check](#files) can have changed the barrier and rate of one |

These values are from before the first draw of the step. After a rejection they are not computed again.

The first cut comes from stored rates. Once the list is refined and its repeats are gone, the sum of the two
rates above is compared with its total. If it exceeds `1 - refine_thr` of that, slower events are
refined as well, until it does not. Each time slower events are added, the list is built and settled again from the
start, with new reconstructions, and `audit` describes the last time only. A
[second try](#second-tries-for-a-list-in-doubt) that gives a candidate does the same. A new draw after a rejection does not
repeat this. The limit covers what was found and left unrefined or unplaced, before the first draw of the step. It
says nothing about exits that no search found, or whose placement failed.

A failed placement is either an event that does not apply at that atom, or an exit that was lost.
The record cannot tell which. A stored capture event is tried at every distant interstitial with the
same 9 Å environment and fails there, so a steady number of failures is normal.

In a prepared input, pARTn tries a refinement up to five times, each with a new seed. `--refine-attempts` sets another
number. Fewer tries are safe only if a later one never rescues an exit. That has not been checked with
the default driver, nor within 7.5 Å of the vacancy, so five stays the default. Runs with a different
number are not pooled.

To test what the cut leaves out, prepare the same start twice, with and without `--refine-all`. That
option tries to refine every placement, added copies included. Compare the candidates of the first step. Later steps
can start from different minima.

## Neighbour skin

`--skin` of the preparation script sets the distance LAMMPS adds to the potential cutoff when it
lists neighbours. It takes a length in Å, or `default` for LAMMPS's own 2.0 Å. The forces are the
same with either. The number of pairs, the rebuilds and the rounding differ, so two runs with
different skins can follow different searches. The prepared value is 0.5 Å. It has been compared with
2.0 Å on distant pairs only. `cu_pair.json` records the configured value as `neighbor_skin_A`, or 2.0 if none is set, and runs
with different values are not pooled.

## Files

The preparation script writes these. The collector compares the first three with the digests.

| File | Content |
|---|---|
| `initial_config.xyz` | The start |
| `Cu01.eam.alloy` | The potential |
| `input.in` | The input |
| `cu_inputs.sha256` | SHA-256 of the three, taken at preparation |
| `vacancy.txt` | Only with `--sia-data`: digest of the source, the deleted atom and its seed. The collector does not read it |

The run writes these. The collector reads the first two.

| File | Content |
|---|---|
| `cu_pair.json` | Settings, digests, outcome, clock, last two holds and barriers, counts, the last geometry if an accepted step filled every site, and `held_step` if the run was held |
| `cu_pair_steps.jsonl` | One line per accepted step: sites and axis of the pair before the event (no atom positions), hold in ps, every candidate of the accepted draw with its rate, the selected one, the two random numbers of the draw, `audit`, `rejected`, `placements`. After a rejection, `audit` with its row indices and `placements` still describe the list before the first draw |
| `cu_pair_failures.jsonl` | One line per failed placement that was judged while the list was settled, or drawn. One that first fails in the later checks and is not drawn has no line. The start, saddle and landing are given as far as they are known, for the atoms that one of them moves by more than 0.02 Å. The landing or all three can be missing. If the list is settled again because more events were refined, a placement can have several lines. If [several sets of returning rows](#repeated-paths) were tried, one that was judged only for a set that was not left has no line |
| `cu_pair_held.npz` | The minimum of a held step, the known frames of the candidates of its list that failed (`row<n>_…`), and those of drawn candidates that failed and left the list (`rejected<n>_…`). Rows that are in doubt for another reason have no frames here |
| `cu_pair_transition.npz` | The cell before the last event, at its saddle and after it. Written when an accepted step fills every site, even if the environment test then disagrees and the outcome is `ambiguous` |

Indices start at zero. `refined` is `T` for a candidate that was refined in this step before the list was settled: by
the ordinary refinement pass at its atom, by a [second try](#second-tries-for-a-list-in-doubt) of a failed rotation,
or as the way back from the saddle of the last hop. It is `F` for one under the rate cut. A row marked `F` starts with
the barrier of its stored event. A later check of the Cu paths can refine it and change its barrier and rate without
changing the `F`.

`rejected` holds each candidate that was drawn and then failed its reconstruction: the row, its index in
the list it was drawn from, the reason, the two random numbers of that draw and the total rate it was
made from. With the hold on, it is in `held_step`, whose list no longer has that row. With `cu_hold = False`
the draw is repeated without the row, as long as a candidate remains, and the accepted hold uses the rows that are left. If
the run ends in that step without an accepted draw, `unresolved_rejections` in `cu_pair.json` keeps the entries. A
path that ended in a non-finite energy has no frames.

**Digests.** `libraries` in `cu_pair.json` gives, for LAMMPS, pARTn and IRA, the file that was loaded, its
SHA-256 (`sha256`) and that of its Python wrapper (`wrapper_sha256`). The loader itself is asked for the
file. LAMMPS and pARTn are checked on every worker, IRA only on the driver. An entry is empty if the file is not known or the
workers differ.

- **Recombination distance:** from the ideal vacancy site to the midpoint of the two atoms that
  share a site, before the last event.
- **Saddle distance:** from the vacancy site to the interstitial atom that fills it, at the refined
  saddle. It is empty if a chain of atoms fills the vacancy or if the event is marked `F`.

Both are recorded when an accepted step fills every site, whatever the environment test then finds. So they do not
show by themselves that the pair recombined. Only the outcome `recombined` does.

## Collecting runs

`scripts/collect_cu_pairs.py` reads the accepted steps. It recomputes the rate of every candidate and the total,
and repeats the accepted choice and wait from their random numbers. It checks the recorded evidence for the
removed and merged paths, some limits of the further refinements by which failed placements were settled, and that
the removals and the settled placements of kind `elsewhere` agree in number for each label. It also tests that the
unplaced and the unrefined rate together stay within `1 - refine_thr` of the total. It compares recorded numbers with
their limits and reconstructs no path. Every finished run that passes is listed, whatever its outcome.

Without a rejection in the step, it also looks for matching labels:

| Row | Label | Where a match has to be |
|---|---|---|
| Each row of a group in doubt | event, atom, barrier, rate | Among the candidates of the draw |
| The kept row of each removed path, and of each merged `copy` or `rotation` | event, atom, rate | Among the candidates or the removed paths |
| The kept row of a merged `rotation`, and the near row and the rotation of a path removed as `elsewhere` | event, atom, barrier, rate | Among the candidates |

One match can satisfy several rows with the same label. So the collector cannot verify how many such rows there were,
that a group is still whole, or which of several equal rows was kept.

Some things are not checked:

- **A rejected draw** is counted, but its choice is not repeated. In a step with a rejection the list changed
  after it was settled, so these checks are left out for that step: the search for matching labels, that the total
  and the unrefined rate agree with the record from before the first draw, and that the unplaced and the unrefined
  rate together stay within `1 - refine_thr` of the total.
- **The outcome of a settled placement** is not compared with what became of its row, except for the numbers of
  `elsewhere`. For example, a `copy` without a removed path is not noticed.
- **The list under `held_step`** is never checked.
- **The flag of a draw** is tested against refused filters, flagged choices, the flag of the rotations and the
  warnings that have to set it. It is not tested against `missing`, `repeated`, `overlapping_paths` or
  `observations`.
- **`cu_pair_failures.jsonl`** and the frames are not read.

These stop the collection before any table is written, normally with an error that names the folder:

- A `status` that is still `running`, or unknown. A killed job leaves `running` if the first summary was written
  and no final status replaced it.
- A required file or field that is missing or cannot be read. `audit.close_saddles` has to be a list in every
  accepted step of a run with `cu_check_paths` on, and is refused with it off (`--no-check-paths`), as such a run
  never writes it.
- An input that differs from its digest in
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

The three geometry columns are filled only if an accepted step filled every site. That includes a run that ended as
`ambiguous` because the environment test disagreed, so use `perfect_crystal` to tell which runs recombined.

**Outcome and counts,** in `all_runs.csv`. The counts and peaks cover the accepted steps only. In a step with a
rejection, the peaks take rates from before the first draw and the total of the accepted draw.

| Column | Meaning |
|---|---|
| `status`, `temperature_K`, `seed`, `steps` | Outcome, and number of accepted events |
| `far_checks` | Steps in which the pair was distant (`audit.distant`) |
| `flagged_draws`, `warned_draws` | Steps whose list was flagged before the first draw, and steps with any warning |
| `rejected_placements` | Drawn candidates that failed |
| `failed_placements` | Placements without a candidate (`placements.failed`), counted per copy |
| `removed_paths` | Rows removed as copies or as `elsewhere` (`audit.filters`) |
| `settled_placements` | Entries of `audit.settled`: failed rows that were judged, those that had the same event number, atom and barrier before that once |
| `restored_paths` | Entries of `audit.restored`: refined rows that the engine had dropped and that came back into the list before the filters after that. These can still remove one, as a failed copy, as a repeat in a distant pair or in general, or as a placement settled `elsewhere`. It is then in the `removed` of `audit.filters` too, so an entry does not show that the row is in the draw |
| `merged_paths` | Entries of `audit.merged`: refined rows that are out in the end for a kept row, or as `returns`. That includes rows that the engine had listed and that a dropped one replaced, so the two counters need not add up to what the engine dropped |
| `peak_unplaced_rate_fraction`, `peak_unrefined_rate_fraction` | Largest share in a step of the two rates of `placements` |
| `peak_warned_rate_fraction` | The same for the rates of the warnings |
| `peak_close_saddle_rate_fraction`, `peak_merged_rate_fraction` | The same for the rows in `audit.close_saddles`, and for the rotations in `audit.merged`. Neither covers every [repeated turn](#repeated-paths) |
| `saddle_refined`, `saddle_distance_A` | If an accepted step filled every site: the `refined` marker of its event (`T` or `F`), and the [saddle distance](#files) if there is one. Otherwise both are blank, whatever the marker of the last event |
| `initial_sha256` | Digest of the start |

**Code and settings,** in `all_runs.csv` and `summary.csv`

| Column | Meaning |
|---|---|
| `pykmc_version`, `code_sha256` | Version, and digest of the Python sources |
| `lammps_…`, `partn_…`, `ira_…` | `sha256` and `wrapper_sha256` of each |
| `potential_sha256` | Digest of the potential |
| `fire_mode`, `neighbor_skin_A`, `searches_per_label`, `refine_attempts` | `--driver`, `--skin`, `--searches`, `--refine-attempts` |
| `refine_evaluations`, `refine_norm_A`, `refine_atom_A` | Limits of a refinement: `r_nevalf_max` per attempt, `r_delr_sad_thr`, `r_delr_sad_max_thr` (blank if unset) |
| `retry_evaluations`, `retry_norm_A`, `retry_atom_A` | The same limits of a [second try](#second-tries-for-a-list-in-doubt) |
| `refine_thr`, `refine_all`, `check_paths`, `check_rotations`, `unique_fast`, `unique_all`, `hold` | The options of the same name. `hold` is true only if `check_paths` is too |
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

The mean time is given only if every run at a temperature recombined with `cu_check_paths` on, none has a flagged draw or a
rejected placement, and no version or identity digest is missing. With `--bulk-barrier-eV`, V/Ω is the number
of sites divided by the mean time and by the rate of one lone-interstitial path. The collector cannot know about a folder that is not
given to it. Keep a list of every planned start.
