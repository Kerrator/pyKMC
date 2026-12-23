# Cu Frenkel Pairs

This page describes the record of a run of one vacancy and one interstitial in fcc Cu, the checks
behind it and its file formats. The commands are in the
guide of the example, `examples/Cu_FP/README.md`.

`[Control] cu_pair_run_id` switches the record on. It reads the run and changes no rate, no draw
and no clock. Only the removal of repeated paths, described below, changes the list. The cell must be a cubic, periodic fcc Cu cell with an ideal site at the origin and
4n³ atoms. The run needs `[IRA] added_copies = True`, a nonzero seed, native pARTn, a constant
prefactor and fresh searches. Basins, recycling, event caches, active volumes, bias, loaded
catalogues and restarts are refused, because each of them can change the list of exits or the
clock of a step.

## Outcome

Every atom is assigned to its nearest ideal site. One empty site and one doubly occupied site make
a pair. The run ends as `recombined` only if an accepted event fills every site and the engine also
finds only crystalline environments. A tie, several defects or a disagreement of the two tests is
`ambiguous`. The other outcomes are `step_limit`, `time_limit`, `no_events`, `no_valid_event`,
`invalid_clock`, `refused` and `initially_perfect`. A status of `running` after the job ended means
an incomplete record.

## Checks of each draw

A pair is called distant if its defects are at least 18 Å apart and the cell has six environment
labels.

| Key | Candidates | What is checked |
|---|---|---|
| `cu_check_paths` | barriers under 0.16 eV | Each is reconstructed from the current minimum. A distant pair must have all eight translations, each once |
| `cu_check_rotations` | 0.16 to 0.35 eV, distant pairs | All four signed on-site rotations |

Two candidates are the same path if all atoms of the cell agree within 0.01 Å at the saddle and at
the product. Two different saddles that reach one product are two paths. A path is `unresolved` if
its reconstruction fails, and a `source_mismatch` if it does not start at the current minimum. A
missing, repeated or unresolved path sets `flagged`.

Two more checks cover states where no fixed set of exits is expected. They write to
`audit.warnings` and to `pykmc.log`, and never change the list.

| Warning | Meaning | Flags the draw |
|---|---|---|
| `lost_return` | No exit undoes the last hop through the same saddle. An atom that crosses the 9 Å shell can hide it | If its share of the rate is above `1 - refine_thr` |
| `slow_exit_unresolved` | A pair closer than 18 Å: a candidate from 0.16 to 0.35 eV fails its reconstruction but still counts in the wait | Yes |
| `slow_exit_not_placed` | The same pair: an event of that band could not be refined at an atom. It may not apply there | No |

There is no automatic cure for a lost return. Inspect the state before using the clock of that run.

## Repeated paths

Two catalogue events can describe one path. If both rows stay in the draw, that path counts twice
and the wait is too short. Rows are copies if they agree as above and their barriers differ by at
most 1 meV. The row with the lowest event number, then atom, is kept whatever its rate.

| Key | Case | Rule |
|---|---|---|
| `cu_unique_fast` | Distant pair, more than eight rows under 0.16 eV | Every row must be refined and valid, all eight directions present, and every pair within a direction a copy. Otherwise nothing is removed |
| `cu_unique_fast` | Any other state | A placement that misses its product is removed if it lands on the perfect crystal along a path that another event verifies at the same atom, with no third row near in barrier |
| `cu_unique_all` | Any state, valid rows under 0.35 eV | One row is kept of each set in which every pair is a copy |

`cu_unique_all` is experimental and off by default. It closes a known gap: near the vacancy, two
valid copies of one path both count. It has not yet been checked on saved states whose paths end
in different products.

`audit.filters` lists each removed path with its kept path, the distances, and the total rate
before and after. A doubtful case is left whole, named in `refused`, and flags the draw. The
comparison never uses the destination alone.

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

pARTn tries a refinement up to five times, each with a new seed. `--refine-attempts 1` stops after
the first try, which shortens every step that has failed placements. It is safe only if a later try
never rescues an exit. That has not been checked with the default driver, nor within 7.5 Å of the
vacancy, so five stays the default. Runs with a different number are not pooled.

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
| `cu_pair.json` | Settings, code digest, outcome, clock, last two holds and barriers |
| `cu_pair_steps.jsonl` | One line per accepted step: geometry before the event, hold in ps, every candidate with its rate, the selected one, `audit`, `rejected`, `placements` |
| `cu_pair_transition.npz` | The cell before the last event, at its saddle and after it, once the pair closes |

Indices start at zero. `rejected` holds placements that were drawn, failed their reconstruction and
were removed before the draw was repeated. The accepted hold uses the final list.

- **Recombination distance:** from the ideal vacancy site to the midpoint of the two atoms that
  share a site, before the last event.
- **Saddle distance:** from the vacancy site to the interstitial atom that fills it, at the refined
  saddle. It is empty if a chain of atoms fills the vacancy or if the saddle was not refined.

## Collecting runs

`scripts/collect_cu_pairs.py` recomputes every rate, total and clock, checks the input digests and
keeps every folder it is given. It refuses to pool runs with different code or settings.

| Table | Content |
|---|---|
| `<T>K.csv` | Eleven columns per run |
| `all_runs.csv` | Outcome, counts, settings and digests per run |
| `summary.csv` | Outcomes and counts per temperature, and the estimate |

`peak_warned_rate_fraction` is the largest summed rate of the warnings of a step, relative to its
total. The mean time is given only if every run at a temperature recombined and none has a flagged draw or
a rejected placement. With `--bulk-barrier-eV`, V/Ω is the number of sites divided by the mean time
and by the rate of one lone-interstitial path. The collector cannot know about a folder that is not
given to it. Keep a list of every planned start.
