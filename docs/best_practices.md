# Best Practices

This page collects parameter choices that have been measured, and says on which systems.
It complements the [parameter reference](parameters.md), which lists every key and its default.

The numbers come from benchmark campaigns run in November 2026 on bulk fcc Ni (EAM, 2000 to 4000 atoms) and bulk
bcc Fe (EAM, 2000 to 16,000 atoms) with vacancies and self-interstitials, on 8 MPI ranks of one workstation, plus
100-step runs of the shipped [examples](https://github.com/hugomoison/pyKMC/tree/develop/examples), and a December 2026
scan of the pARTn settings on the fcc Cu vacancy example.
**A setting measured on one kind of system is not evidence for another.**
Nothing here was measured on alloys, surfaces, grain boundaries or silicon, and copper only for the pARTn settings
of one vacancy example; for the rest, treat the values in the examples as starting points.

## Summary

| Setting | Recommendation | Measured on |
|---|---|---|
| MPI size | `n_sessions = 7`, `mpirun -n 8` | every run |
| `[RateConstant]` | `style = constant`, `k0 = 10` | every run |
| `[AtomicEnvironment]` | fcc Ni: `rnei = 3.0`, `rcut = 6.5`; bcc Fe: `rnei = 3.46`, `rcut = 6.5` | Ni, Fe |
| `[EventSearch] nsearch` | 10 to 20 for isolated point defects | Ni, Fe |
| `[EventSearch] active_volume` | `True` from about 2000 atoms, with localized defects | Ni, Fe |
| `[EventSearch] rmov`, `rbuff` | fcc Ni: `rmov = 9`, `rbuff = 7`; bcc Fe vacancy: `rmov = 7.7`, `rbuff = 6.3` or 9 / 7 | Ni, Fe |
| `[pARTn]` | defaults for fcc Ni; for bcc Fe and the fcc Cu vacancy the block [below](#partn-settings-for-bcc-fe) | Ni, Fe, Cu vacancy |
| `[Control] basin` | `False` unless the system flickers and you have checked the basin run | Fe and NiCr examples |
| `[Control] recycle` | `False` by default; see [below](#event-recycling) | Ni, Fe |

## Parallel size

All timings on this page are for `n_sessions = 7` on 8 MPI ranks (one driver rank plus one rank per session).
Event searches and refinements are distributed one per session, so the wall time of a step falls with the number of
sessions until there are fewer tasks than sessions.
The number of sessions was not varied in the benchmarks: 7 is the measured configuration, not a tuned optimum.

```bash
mpirun -n 8 python -m pykmc -in input.in
```

For timings, pin the run to cores of one kind and keep the rest of the machine idle: on a hybrid CPU, load on the
other cores slowed pinned runs by 10 to 24 %.

## What a step costs

For an isolated defect in a bulk crystal, event searches happen on the first step (and on the first visit to each
new environment).
After that a step is the refinement of the known events: about 0.05 s per refined event in fcc Ni on 7 sessions, so
the step time grows linearly with the number of defects (0.80, 1.40, 2.37 and 4.63 s for 1, 2, 4 and 8 Ni vacancies
in 4000 atoms).
Search cost returns when defects interact or when a defect keeps meeting new environments: a vacancy plus a
self-interstitial in bcc Fe at 800 K found 181 new environments in 100 steps, and searching was most of the run.

## Event search

`nsearch` is the number of searches launched for each new environment.
With 10 to 20 searches the catalogue of an isolated vacancy was complete in both fcc Ni (12 hops) and bcc Fe (8 hops),
even where most searches failed.
In the fcc Cu vacancy example it was not: with the default pARTn settings, 10 searches missed the hop in some runs
([below](#partn-settings-for-the-fcc-cu-vacancy)).
No convergence study against `nsearch` was made for interstitials or interacting defects.

The default `[pARTn]` settings work for vacancies and self-interstitials in fcc Ni.
In bcc Fe they do not: 69 to 73 % of the searches stopped with `EIGENVALUE LOST`, for the vacancy, for the
split-vacancy state and for the dumbbell.
A failed search costs about half a successful one, so the catalogue was still correct, at roughly three times the
search cost.
This depends on the potential: those runs used the Ackland 2004 Fe potential, while the `Fe_bcc_1999at_monovacancy`
example (Becquart FeC potential) loses 8 % of its searches with the same defaults.
Count the `EIGENVALUE LOST` messages of a short run before changing anything.

A key placed in the wrong section is ignored without a warning.
`nnewchance`, `r_nnewchance` and the other pARTn keys belong in `[pARTn]`, not in `[EventSearch]`.

pARTn's `zseed` is no longer an input: every search and refinement gets its own seed from the step's generator
(`[Control] seed`), so the searches launched from one atom follow different paths. A `zseed` key left in `[pARTn]`
is ignored.

### pARTn settings for bcc Fe

**For vacancies only.** In a cell with a self-interstitial dumbbell this block gave a wrong rate table: the same
dumbbell hop was stored under two or three central atoms and counted once per copy (16 to 20 hop rows per step
instead of 8, in four of seven runs), and the steps were 3 to 12 times slower. Keep the defaults for interstitials.

```ini
[pARTn]
push_dist_thr = 4.0
push_step_size = 0.3
eigval_thr = -0.5
nnewchance = 3
```

With the defaults (`push_dist_thr = 1.0`, `push_step_size = 0.4`, `eigval_thr = -0.01`, `nnewchance = 0`) only the
central atom is pushed, and a search ends the first time the curvature turns positive after it has left the basin.
The block above pushes the central atom together with its first and second neighbours, asks for a clearly negative
curvature before following it, and allows three retries.

Measured on 120 searches per state, 7 sessions, with an active volume:

| State | Searches giving an event of the starting state | Wall time per 120 such events |
|---|---|---|
| vacancy, defaults | 20 to 22 % | 22 to 24 s |
| vacancy, block above | 58 to 60 % | 23.5 s |
| split vacancy, defaults | 20 to 24 % | 21 to 26 s |
| split vacancy, block above | 84 % | 10.5 s |

Things to know before using it:

- The three changes go together. `nnewchance` alone raised the number of saddles found to 80 to 95 % but not the
  number of events of the starting state, at 2 to 2.4 times the cost per event. A wide push with the default
  `eigval_thr` and an active volume returned wrong barriers (the 0.64 eV vacancy hop reported between 0.9 and
  1.2 eV).
- Each launched search is 1.7 to 2.9 times slower, and more events reach the catalogue, so the steps that search are
  slower (13.7 s against 4.6 s for the two searching steps of a one-vacancy run with `nsearch = 10`). Steps without
  searches are unchanged. With most searches now useful `nsearch` can probably be lowered; that was not measured.
- On the two bcc Fe examples (another potential, no active volume) the block lowered the failed searches from 8 % to
  1 % and from 73 % to 20 %, found more events, and made the runs 1.3 and 4.7 times longer with the same executed
  events.
- For an isolated vacancy the defaults already give the complete set of hops with 10 to 20 searches, so the block
  buys no better catalogue there: at the same `nsearch` a 100-step run was 1.1 to 1.5 times longer, and with
  `nsearch = 5` it cost the same as the defaults with 10.
- Tuned for one or two vacancies with one EAM potential. In the four-vacancy example the events below 1.5 eV and
  the total rate were the same as with the defaults, in the two states that run visits. Not measured: other potentials, vacancy
  clusters, other values of `push_dist_thr` between 3.0 and 5.7 Å, and the block without an active volume.

### pARTn settings for the fcc Cu vacancy

Use the bcc Fe block above for the `Cu_fcc_2047at_monovacancy` example (Mishin 2001 EAM potential, no active
volume).
With the defaults only 16 to 28 % of its first-step searches returned the vacancy hop from the starting state.
The others stopped with `EIGENVALUE LOST`, found a second hop whose two minima both lie away from the start (rejected),
or found a 4.2 eV saddle that creates a close Frenkel pair.
With `nsearch = 10`, 1 run in 4 to 1 in 13 found no hop at the first step and executed the 4.2 eV event.

Measured on one-step runs of the example, 6 sessions, 200 searches per setting (800 for the last two rows):

| `[pARTn]` setting | Searches giving the vacancy hop | Runs without the hop | Force calls per search |
|---|---|---|---|
| defaults | 16 % | 5 of 20 | 382 |
| `eigval_thr = -0.5` | 21 % | 4 of 20 | 410 |
| `nnewchance = 3` | 27 % | 2 of 20 | 679 |
| `push_dist_thr = 4.0`, `push_step_size = 0.3` | 50 % | 0 of 80 | 330 |
| bcc Fe block | 64 % | 0 of 80 | 590 |

- The wider push does most of the work, and makes a search cheaper; `eigval_thr` and `nnewchance` help only on top of
  it. `nnewchance` alone turned lost searches into rejected second hops.
- The barrier (0.6751 eV), energy, `Nmoved` and `drmax` of the first executed event did not change.
- `push_dist_thr = 3.0` (first neighbours only) gave 45 and 60 % in place of 50 and 64 %. `forc_thr = 0.003` saved
  4 to 9 % of the force calls and lost no hops.
- Python ARTn (`style = py_artn`) gave 43 and 65 % with the same two settings, and 23 % with the defaults.
- Measured for this vacancy cell only. Not measured: interstitials, other copper potentials, an active volume.

## Active volume

See [Active Volumes](active_volumes.md) for how the feature works.

Use it when the cell is large compared with the region a defect disturbs.
In bcc Fe a search on the whole 1999-atom cell cost 2.2 to 2.4 times a search in a 7.7 / 14 Å active volume, and with
the volume fixed a cell 4.6 times larger cost 1.5 times more per step.

Choosing the radii:

- `rmov` must be at least `rcut` of `[AtomicEnvironment]`, otherwise refinements fail.
- `rbuff` must be at least the cutoff of the interatomic potential, so that movable atoms feel correct forces.
- `rmov + rbuff` must be smaller than half of the shortest periodic cell length.
- Measured values: `rmov = 9`, `rbuff = 7` (fcc Ni and bcc Fe, `rcut = 6.5`); `rmov = 7.7`, `rbuff = 6.3` (bcc Fe
  vacancy); `rmov = 11.4`, `rbuff = 5.6` (bcc Fe dumbbell, one search batch).

The radii were not swept. The energy barriers obtained with them agree with full-cell runs to within 5 meV for the
bcc Fe vacancy.
Neither radius has a default: `active_volume = True` needs both keys.

A small cell cannot hold an active volume: the 2047-atom Ni example has a half cell length of 14 Å, below
`rmov + rbuff = 16`.

## Event caching in bcc Fe

Start with `[EventCache] enabled = False` on a saved minimum. For Python
ARTn refinement, [adaptive_check](adaptive_event_cache.md) compares both
starts and keeps the ordinary result. In direct mode, even an audited hit
uses the cached result. Check the mapped saddle and both relaxed ends
before trusting a match, especially for a dumbbell or loop.

See [Checking the event cache in bcc Fe](fe_event_cache.md) for a displacement
check and measured refinement work on vacancy and mixed-defect inputs. The
experimental savings came from refining again with a saved starting guess.

## Event recycling

See [Event Recycling](recycling.md) for how the feature works.

Recycling carries refined events from one step to the next, so it saves refinements, never searches.
It does nothing for a single defect (every event is within `distance_thr` of the executed one).
With several vacancies far apart and an active volume, the step time fell to 0.58, 0.37 and 0.21 of the
non-recycled value for 2, 4 and 8 vacancies in fcc Ni, and to 0.71, 0.45 and 0.23 in bcc Fe, with the same catalogue
and the same total rate.

The examples ship with `recycle = False`.
The gain above was measured only for bulk vacancies that stay farther apart than `distance_thr`, and only with the
active volume on.
Without an active volume, and when two defects approach each other, recycled runs lost events in the benchmarks.
`distance_thr` was not calibrated; do not lower it below the default.

## Basin acceleration

See [Basins](basins.md).
Keep `basin = False` unless the run flickers between a few states, and check a basin run before trusting it: with
`basin = True` the Fe four-vacancy example needed many hours for its first steps, and in the NiCr slab example most
basin exits failed, so little time was gained.

## Checking a run

A run that ends with exit code 0 is not necessarily healthy.
Check at least:

- the number of steps written to `pykmc.out` (a run whose first searches all fail stops at step 1 with code 0);
- `Reconstruction fails` lines in `pykmc.log`;
- `EIGENVALUE LOST` in the pARTn output, as a share of the searches;
- `k_tot` against what the defects should give (for isolated vacancies, the number of hops per vacancy times the
  hop rate): a value that jumps by a factor of 1.5 or 2 means duplicated events;
- that the energy barriers of the executed events are the ones you expect for the defect.
