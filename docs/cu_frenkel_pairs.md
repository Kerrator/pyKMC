# Cu Frenkel Pairs

This page describes the record of a run of one vacancy and one interstitial in fcc Cu, the checks
behind it and its file formats. The commands are in the
guide of the example, `examples/Cu_FP/README.md`.

`[Control] cu_pair_run_id` switches the record on. The list of exits is checked before each draw. Only
the treatment of repeated and failed paths, described below, changes it. The cell must be a cubic, periodic fcc Cu cell with an ideal site at the origin and
4n³ atoms. The run needs `[IRA] added_copies = True`, a nonzero seed, native pARTn, a constant
prefactor and fresh searches. Basins, recycling, event caches, active volumes, bias, loaded
catalogues and restarts are refused, because each of them can change the list of exits or the
clock of a step.

## Outcome

Every atom is assigned to its nearest ideal site. One empty site and one doubly occupied site make
a pair. The run ends as `recombined` only if an accepted event fills every site and the engine also
finds only crystalline environments. A tie, several defects or a disagreement of the two tests is
`ambiguous`. The other outcomes are `step_limit`, `time_limit`, `no_events`, `no_valid_event`,
`invalid_clock`, `refused`, `initially_perfect` and `unresolved`. The last one ends a run at a list in
doubt, before a draw is made from it. A status of `running` after the job ended means
an incomplete record.

## Checks of each draw

A pair is called distant if its defects are at least 18 Å apart and the cell has six environment
labels.

| Key | Candidates | What is checked |
|---|---|---|
| `cu_check_paths` | all but the slowest, which together carry at most `1 - refine_thr` of the rate | Each is reconstructed from the current minimum. A distant pair must have all eight translations, each once |
| `cu_check_rotations` | 0.16 to 0.35 eV, distant pairs | All four signed on-site rotations |

Two candidates are the same path if all atoms of the cell agree within 0.01 Å at the saddle and at
the product. Two different saddles that reach one product are two paths. A path is `unresolved` if
its reconstruction fails, and a `source_mismatch` if it does not start within 0.01 Å of the current
minimum. A missing, repeated or unresolved path sets `flagged`.

**A flagged list is held.** No draw is made and no time passes. The run ends as `unresolved`, with the
list under `held_step` in `cu_pair.json`, the frames in `cu_pair_held.npz` and the catalogue in
`reference_table.pickle`. With `cu_hold = False` (`--no-hold`) the draw is made and stays flagged. That
is for tests: a flagged run gives no estimate.

These checks write to `audit.warnings` and to `pykmc.log`.

| Warning | Meaning | Flags the list |
|---|---|---|
| `unresolved_exit` | A candidate fails its reconstruction, and the rules below could not settle it | Yes |
| `lost_return` | No exit undoes the last hop through the same saddle, or a rotation through a close one. An atom that crosses the 9 Å shell can hide it | If its share of the rate is above `1 - refine_thr` |
| `slow_exit_not_placed` | A pair closer than 18 Å: an event from 0.16 to 0.35 eV could not be refined at an atom. It may not apply there | No |

There is no automatic cure for a lost return.

## Failed placements in the list

A candidate fails if the relaxation from its saddle misses the end that its event predicts. Its rate
would still shorten the wait, even if another candidate is drawn. Where the relaxation went decides,
and `audit.settled` reports it.

| Outcome | Condition | Effect |
|---|---|---|
| `copy` | Exactly one verified candidate has the same start, saddle and product within 0.01 Å and the same barrier within 1 meV. Saddles up to 0.4 Å apart are first refined to a tenth of the force limit | It leaves the list |
| `own_exit` | No verified candidate does, and the path links the current minimum to another one | It stays, with the end that was measured |
| `unresolved` | Anything else, also after one more refinement from its own saddle to a tenth of the force limit | The list is held |

No catalogue event is purged for a failed placement, because it may hold at other atoms.
`cu_pair_failures.jsonl` keeps the start, saddle and landing of each failed path, for the atoms it moves.

## Repeated paths

Two catalogue events can describe one path. If both rows stay in the draw, that path counts twice
and the wait is too short. Rows are copies if they agree as above and their barriers differ by at
most 1 meV. The row with the lowest event number, then atom, is kept whatever its rate.

| Key | Case | Rule |
|---|---|---|
| `cu_unique_fast` | Distant pair, more than eight rows under 0.16 eV | Every row must be refined and valid, all eight directions present, and every pair within a direction a copy. Otherwise nothing is removed |
| `cu_unique_all` | Any state, all checked rows | One row is kept of each set in which every pair is a copy. Without this key, such a set flags the list |

A prepared input sets both keys. A grown catalogue often holds several events for one hop, and at
less than 18 Å only `cu_unique_all` removes the copies.

Two copies of a translation or a capture can stop up to about 0.01 Å apart at the force limit of a
refinement. If two rows under 0.16 eV reach one product through saddles 0.01 to 0.4 Å apart, both are
refined further and compared again.

**The engine removes duplicates first,** within 0.4 Å and, at one atom, within 0.1 eV. Each refined row it
drops is therefore reconstructed and compared again, down to the share of the rate that `refine_thr`
allows. A copy stays out. A row under 0.16 eV through another saddle, or one to another product,
returns to the list (`audit.restored`). A slower row to the same product through a saddle within 0.4 Å
and 5 meV stays out, and `audit.merged` gives its rate. An added copy that is no exit stays out and is
in `placements.left_out`.

`audit.filters` lists each removed path with its kept path, the distances, and the total rate
before and after. A doubtful case is left whole, named in `refused`, and flags the draw. The
comparison never uses the destination alone.

**Rotations have close saddles.** The energy is nearly flat across the top of an on-site rotation.
Refinements of one rotation stop 0.1 to 0.3 Å apart. In the states examined, some of these pairs were
one saddle, some were two with a ridge of about 2 meV between them, and some lay on a stretch where
0.1 Å changes the energy by 0.01 meV, so that the count has no sharp answer. Verified rows of this kind
stay in the list and are named in `audit.close_saddles`. The engine merges others before (`audit.merged`),
so a rotation can count once or several times. At 500 K each row carries about 0.5 % of the rate, and
one saved list held eight extra rows, 4 % together. They turn the interstitial on its site and do not
move it, so they leave the rates of the hops and captures as they are.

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

| File | Content |
|---|---|
| `cu_pair.json` | Settings, digests of the Python sources and of the LAMMPS, pARTn and IRA libraries, outcome, clock, last two holds and barriers |
| `cu_pair_steps.jsonl` | One line per accepted step: geometry before the event, hold in ps, every candidate with its rate, the selected one, the two random numbers of the draw, `audit`, `rejected`, `placements` |
| `cu_pair_failures.jsonl` | One line per failed placement that was settled or held, with its path |
| `cu_pair_held.npz` | The minimum of a held step, and the paths of its unresolved candidates |
| `cu_pair_transition.npz` | The cell before the last event, at its saddle and after it, once the pair closes |

Indices start at zero. `rejected` holds placements that were drawn, failed their reconstruction and
were removed before the draw was repeated. This happens with `cu_hold = False` only. The accepted hold
uses the final list.

- **Recombination distance:** from the ideal vacancy site to the midpoint of the two atoms that
  share a site, before the last event.
- **Saddle distance:** from the vacancy site to the interstitial atom that fills it, at the refined
  saddle. It is empty if a chain of atoms fills the vacancy or if the saddle was not refined.

## Collecting runs

`scripts/collect_cu_pairs.py` recomputes every rate and total. From the recorded random numbers it also
repeats each choice and each wait. It checks the input digests and keeps every folder it is given. It
refuses to pool runs with different code, native libraries or settings.

| Table | Content |
|---|---|
| `<T>K.csv` | Eleven columns per run |
| `all_runs.csv` | Outcome, counts, settings and digests per run |
| `summary.csv` | Outcomes and counts per temperature, and the estimate |

`peak_warned_rate_fraction`, `peak_close_saddle_rate_fraction` and `peak_merged_rate_fraction` are the
largest summed rates of the warnings, of the close saddles that count and of those that were merged in a
step, relative to its total. The mean time is given only if every run at a temperature recombined and none has a flagged draw or
a rejected placement. With `--bulk-barrier-eV`, V/Ω is the number of sites divided by the mean time
and by the rate of one lone-interstitial path. The collector cannot know about a folder that is not
given to it. Keep a list of every planned start.
