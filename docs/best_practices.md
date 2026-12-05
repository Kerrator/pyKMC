# Best Practices

This page collects parameter choices that have been measured, and says on which systems.
It complements the [parameter reference](parameters.md), which lists every key and its default.

The numbers come from benchmark campaigns run in November 2026 on bulk fcc Ni (EAM, 2000 to 4000 atoms) and bulk
bcc Fe (EAM, 2000 to 16,000 atoms) with vacancies and self-interstitials, on 8 MPI ranks of one workstation, plus
100-step runs of the shipped [examples](https://github.com/hugomoison/pyKMC/tree/develop/examples).
**A setting measured on one kind of system is not evidence for another.**
Nothing here was measured on alloys, surfaces, grain boundaries, silicon or copper; for those, treat the values in
the examples as starting points.

## Summary

| Setting | Recommendation | Measured on |
|---|---|---|
| MPI size | `n_sessions = 7`, `mpirun -n 8` | every run |
| `[RateConstant]` | `style = constant`, `k0 = 10` | every run |
| `[AtomicEnvironment]` | fcc Ni: `rnei = 3.0`, `rcut = 6.5`; bcc Fe: `rnei = 3.46`, `rcut = 6.5` | Ni, Fe |
| `[EventSearch] nsearch` | 10 to 20 for isolated point defects | Ni, Fe |
| `[EventSearch] active_volume` | `True` from about 2000 atoms, with localized defects | Ni, Fe |
| `[EventSearch] rmov`, `rbuff` | fcc Ni: `rmov = 9`, `rbuff = 7`; bcc Fe vacancy: `rmov = 7.7`, `rbuff = 6.3` or 9 / 7 | Ni, Fe |
| `[pARTn]` | defaults for fcc Ni; for bcc Fe the block [below](#partn-settings-for-bcc-fe) | Ni, Fe |
| `[Control] basin` | `False` unless the system flickers and you have checked the basin run | Fe and NiCr examples |
| `[Control] recycle` | `False` by default; see [below](#event-recycling) | Ni, Fe |
| `[EventCache] radius`, `position_tol` | pick them for your system with the benchmark [below](#picking-the-event-cache-radius) | not yet measured |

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

Leave `zseed` at its default of 0 for production runs.
A fixed nonzero `zseed` reseeds pARTn before every search, so all the searches launched from one atom follow the same
path and `nsearch` buys nothing.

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

## Picking the event cache radius

The event cache (`[EventCache] enabled = True`) stores each refined event with the atoms within `radius` of it, and
serves it again at another site whose atoms pair with those within `position_tol`.
An event whose saddle moves an atom outside the sphere by more than `position_tol` is not stored, so too small a
radius saves nothing; too wide a tolerance can serve a barrier that is wrong for the site.
The radius an event needs depends on the defect, the potential, `rcut` and, with the active volume on, `rmov`, so
pick it on your own system.
One run without the cache gives every setting.

1. Record a short run with the cache off. Add to the input:

    ```ini
    [EventCache]
    record = True
    ```

    The run is unchanged. It writes the folder `event_cache_record`, one file per step, and refuses to start if
    that folder already holds a record.

2. Replay the record:

    ```bash
    python scripts/event_cache_replay.py event_cache_record
    ```

    The script runs the real cache over the record, in the order a cache-on run would, for `radius` at `rcut`, at
    every whole ångström above it and at the largest radius the cell allows (below half its narrowest periodic
    width), and for `position_tol` 0.01, 0.02, 0.05 and 0.1 Å.
    `--radii` and `--tols` choose others; `--json` writes every count of every step.
    Each refinement in the record is the audit of the cache hit that would have replaced it.

3. Read the table, one row per setting:

    | Column | Meaning |
    |---|---|
    | `stored`, `outside`, `outside%` | refined events stored; refused because the saddle moves an atom outside the sphere by more than `position_tol`; the share refused |
    | `hits`, `run`, `saved%` | refinements a cache-on run would skip and still run, and the share skipped |
    | `worst meV` | the largest difference between a hit's barrier and the fresh refinement at its site |
    | `failed` | hits whose refinement failed in the recorded run, so their error is unknown |
    | `entries`, `lookup ms` | events stored at the end, and the mean time of a lookup |

    Below the table come the smallest radius that stores half, 90 % and all of the refined events, and the
    recommendation after each step: among the settings whose worst error is under half the 2.5 meV line (`--line`),
    the one that runs the fewest refinements.
    Use it once it says `settled`; while it says `NOT SETTLED`, record more steps.
    It recommends nothing when the refinement's own noise, the worst error at the largest radius, is already over
    half the line, and it says when the cell's width or the `rcut` floor decides the radius.

The replay assumes that a cache-on run follows the same trajectory as the recorded one.
A hit's barrier differs from the fresh refinement by its error, which can change the event selected or its time,
and the steps after such a change are not the record's.

A cache-on run writes one line to `pykmc.log` when more than 20 % of its refined events so far were refused for an
atom outside the sphere: a sign to run this benchmark.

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
