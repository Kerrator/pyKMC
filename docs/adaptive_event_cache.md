# Adaptive refinement starts

Use this experimental option to test whether a **new** Python ARTn refinement
can start closer to the target saddle. The cache stores positions and
displacements. It never supplies an energy. A successful warm refinement
uses its own new barrier and follows the usual execution path.

## Choose a mode

Start with an ordinary saved input. Keep its force model, convergence
settings, minimum, atom order and seed. Try the following in a separate
directory. Merge these keys into existing sections.

```ini
[EventSearch]
refine_style = py_artn
py_artn_forces = full

[EventCache]
enabled = True
strategy = adaptive_check
orientation = any
```

Before enabling the cache, check the input with the **same interpreter,
environment and working directory** as the simulation. Older builds can
ignore an unknown strategy and enable direct reuse. On this build a
misspelled cache key, an invalid strategy or a second cache section is
an error. Put the strategy in `[EventCache]`. Omitting it when enabling
the cache still selects the direct default and prints a startup warning.

```sh
python -c 'from pykmc.config import Config
c = Config.from_ini_file("input.in").eventcache
if not c.enabled or getattr(c, "strategy", None) != "adaptive_check":
    raise SystemExit("Expected adaptive_check. Check the installed version and input.")
print(c.strategy)'
```

Verify the effective strategy in `pykmc.log` as well. For a subsequent
`adaptive_refine` trial, change the expected strategy in the check too.

| Choice | What can enter the active table on a match |
|---|---|
| `enabled = False`, default | Ordinary output. No cache is built. |
| `strategy = direct`, default when enabled | The [stored saddle and barrier](event_cache.md), including when `audit = True`. |
| `strategy = adaptive_check` | Ordinary output. Also try the warm start while its entry is valid. |
| `strategy = adaptive_refine` | An eligible fresh warm result after the checks below. `audit = True` keeps the ordinary result throughout. |

Both adaptive strategies require exact LAMMPS forces on the full system,
one MPI rank per worker session, the full worker group, fully periodic
orthorhombic cells and a constant prefactor. For five sessions use six
ranks including the coordinator. An active volume can restrict movable
atoms with `py_artn_forces = full`. Frozen indices and species must be
fixed. Geometry-dependent freezing is unsupported.

Set finite, positive `rcut` and `rnei` in `[AtomicEnvironment]`.
Leave `centre = move_atom`, `lookup_centre = stored` and `radius` at
their defaults. Use `position_tol` of at most 0.02 Å. Turn off search
and reverse cache entries, recycling and bias. Leave basins off unless
you opt in as [below](#alongside-local-basins). A restart builds
a new cache. The options do not change which low-rate events the ordinary
algorithm would leave unrefined.

## Alongside local basins

A run with `[Control] basin = True` and an adaptive strategy is refused
unless both `[Experimental] local_basins = true` and
`[Experimental] adaptive_basins = true` are set. Then every warm start
of an ordinary event is paired with an ordinary refinement. A warm
result must also keep the strict `[Basin] energy_thr` decision and the
retained outer atom IDs of the ordinary one. A disagreement withdraws
the entry and keeps the ordinary result.

The local one-event explorer with `d_exit` builds a fresh graph. Internal
transitions retain their generic rates. For outgoing transitions it can
read individual starts from a snapshot of the run's adaptive cache.
It first submits the ordinary Python ARTn job for every exit. For a
match it tries the warm start with the same seed list. It compares both
relaxed products to the already built target on every atom ID and checks
the energy of the saddle assembled with the execution threshold.

Only `adaptive_refine` with a previously qualified orientation can supply
a fresh warm saddle and barrier. Keep the ordinary result for a deferred
frontier, repeated source and destination pair, first comparison, audit
or failed warm check. A mismatch withdraws related proposals in this
build, including earlier ones, before installing rates. Exit checks
cannot train or evict entries in the ordinary table. A failed ordinary
exit still prevents the hold.

The draw retains the selected channel's geometry. A selected warm exit
also retains its own checked endpoints across steps. At firing, require
agreement on the protected atoms and the same displacements elsewhere,
allowing prior independent motion. Compare the energy drop and both
barriers at the assembled saddle within 2.5 meV. A mismatch stops the
run before installing a product or charging time. These checks cover
the selected channel. They cannot prove that a different channel has
kept its rate. No solved basin, exit distribution or draw enters the
event cache.

## What varies with each event

Only a successful ordinary refinement can supply a provisional entry.
The cache uses the minimum-image displacement of each atom from the
initial state to the full refined saddle in the simulation frame.

| Decision | Rule |
|---|---|
| Matching region | Include the entire `rcut` core and the first complete 1 Å shell containing at least 90% of squared motion. |
| Stored motion | Keep the core and every vector longer than the smaller of `saddle_disp_thr` and 0.001 Å. Keep additional vectors until the **sum** of omitted squared lengths is at most 0.0001 Å². Keep complete ties at the boundary. |
| Validation region | Cover the match, retained vectors and any movable radius. Add `rnei` and round up to whole Å. If this reaches half the shortest box width, validate the whole periodic cell. |

The extra per-vector condition prevents a small total omission from
hiding motion the execution code would keep. Raising the execution
threshold does not loosen the 0.001 Å protection. The **fresh result**
is still executed with the configured reconstruction threshold.

The entry keeps positions, species and mobility for the validated sites.
For the displacement vectors, it uses the smaller of a Boolean mask over
those sites and a sorted list of local indices. A tie uses indices.
Both preserve vector precision and site order. Entries live in memory
for one run. A smaller entry can change which later starts fit under
the byte limit.

A collective saddle can require almost the whole system. See the
[37-interstitial example](fe_event_cache.md#how-much-motion-would-adaptive-storage-keep).

## When a start is usable

1. Look only at earlier ordinary entries for the same reference. Require
   a one-to-one periodic pairing with matching species, movable and frozen
   status, and exact membership of the two regions. The core must follow
   the registered permutation. Mapped final displacements must agree to
   0.01 Å per component.
2. `orientation = same` permits translation and wrapping only. `any` uses
   the relative rotation or reflection of the two registered copies on
   the entire field. A whole-cell map needs a signed axis permutation
   preserving the cell. Snap a fit to that permutation only if the norm
   of the correction times the cell diagonal is at most 1% of
   `position_tol`. Check every atom again with that transform.
3. Require the mapped core within 0.02 Å of the requested saddle. If
   several starts qualify, their validated regions must each contain
   every retained target atom. A missing vector is bounded by its entry's
   protected threshold. Refuse if any atom's component-wise range has
   diagonal above 0.02 Å. Otherwise use the closest core and break ties
   in insertion order. This test bounds individual atoms. A collective
   difference spread across many atoms can still matter.
4. Pre-relax with the original held core and minimisation settings.
   Validate convergence, negative curvature, barrier consistency and
   the returned saddle against the registered path and starting field.
   Use the actual reconstruction pushes, including the retained exterior,
   on a separate LAMMPS instance. Require a distinct product, positive
   forward and reverse barriers, and maximum mobile endpoint forces
   below 0.001 eV/Å. Check the full initial return and the mapped product
   core within 0.05 Å or the tighter input tolerance.
5. For each entry and orientation, the first use requires an ordinary
   control and keeps its result. `adaptive_refine` samples 10% of eligible
   subsequent starts from a separate random stream. Both runs use the
   same ordinary seed list and different starts. Compare the entire
   saddle within 0.02 Å, both endpoints within 0.05 Å and both barriers
   within 2.5 meV. Protect possible duplicate channels with an ordinary
   control. A discrepancy withdraws the reference. Resolve outstanding
   proposals against withdrawals before inserting results.
6. Before advancing the clock or installing a selected warm event, compare
   both full worker endpoints with the checked pair using the same atom
   order and periodic images. Require agreement within 0.05 Å or the
   tighter input tolerance. Require distinct minima, unchanged frozen
   sites, the intended product core within the same tolerance, a positive
   reverse barrier and an energy drop within 2.5 meV
   of the checked drop. A common energy offset cancels. When the ordinary
   control is retained after an agreement, record the same comparison
   for diagnosis. A discrepancy withdraws that reference from future cache
   use. Keep the ordinary result unless a warm rate for the same reference
   also influenced the draw. In that case stop before installing the event.

A successful warm result has refinement label `T` and cache source
`adaptive`. A rejected, ambiguous or withdrawn start yields the original
ordinary request or its already available result. A failed ordinary
refinement is still a failure. A warm start never teaches a new entry.

**A failure after selection is different.** If reconstruction fails
and the active table contains a warm result for any reference that the
pending removals would retire, the run stops before another draw. This
includes a backward partner removed with the failed reference. On this branch,
the catalogue also retires a backward partner used by other references. Removing only one row could leave a
second untrusted rate in the table. Read `pykmc.log` for the reference,
the steps with unchecked uses across all its entries and the earliest
suspect step. These diagnostics survive even if the step has no normal
output. Review the trajectory from that step. Repeat from a trusted
state with the cache disabled before using affected results.

## Reading the evidence

In `pykmc.info`, read `event_cache_info` for each step.

- `hits` counts proposed starts. `first_checks` counts requests for an
  unverified orientation, including any withdrawn before comparison.
  `paired_pass` counts agreements. `accepted` counts fresh warm results
  actually supplied to the table before deduplication. `unpaired` counts
  acceptances without an ordinary comparison.
- `adaptive_rows` lists the warm rows still in the active table after
  duplicate removal. Each includes the source entry ID, reference,
  centre, fresh barrier, rate and whether it was selected. `active_index`
  refers to the unsorted table. Empty lists are omitted from the YAML.
- `execution_checks` reports the selected comparison when available.
  Inspect `source_error_A`, `product_error_A`, `target_error_A` and the signed difference
  `drop_error_eV` in initial minus final energy. A discrepancy between
  engines alone cannot identify which relaxation is correct. The firing
  comparison measures geometry and energy drop. Only the independent
  pre-selection checks measure endpoint forces. Include
  stopped runs when reporting failure rates.
- `adaptive_stores` records radii, coverage, retained vectors and omissions.
  `index_format` is `mask` or `indices`. `index_bytes` counts only the
  selector array data already included in `entry_bytes`.
  `adaptive_choices` records the source entry, applied turn, path gap,
  available force checks, comparison and result. `fallbacks` includes
  `stale` proposals whose source was withdrawn by another request.
  `adaptive_alerts` and `suspect_since_step` flag earlier unpaired uses.
  Treat a flagged trajectory as suspect from that step. The code cannot
  undo earlier decisions. Inspect minimiser stops in `lammps.log.adaptive`
  with LAMMPS logging enabled.
- Only with basins: `different_saddle`, `different_barrier`,
  `different_trigger`, `different_exterior`, `different_endpoints` and
  `invalid_control` name why a paired start disagreed.
  `basin_hits`, `basin_paired_pass`, `basin_accepted` and `basin_fallbacks`
  refer only to exit refinement. `basin_exit_checks` records choices and
  withdrawals for each build. The source, target, reference, centre and
  symmetry identify a channel within a build. Acceptance precedes the
  draw. Look for `basin_exit` in `execution_checks` at firing. Exit
  `basin_ordinary_calls` covers controls on matched requests only.
  Omitted counts are zero. See `pykmc.log` for stopped draws.
- Count `ordinary_calls` and `candidate_calls` together. Include
  `prerelax_iterations`, `endpoint_minimizations`, `endpoint_force_checks`
  and `mapping_ns` separately. The endpoint force checks exclude the
  internal evaluations of each minimisation. Read those in the LAMMPS
  log. `peak_entry_bytes` estimates entry memory only. Storage stops at
  `max_entries` or 64 MiB of entries. `endpoint_array_bytes` separately
  counts the full coordinate arrays and frozen indices held for this
  step, capped at another 64 MiB (`endpoint_array_limit`). Reserve this
  space in submission order. A check repeated with identical inputs in
  one batch reuses the first result, held only while it fits beside these
  arrays and dropped before them. When the arrays do not fit, keep the
  ordinary result and count `guard_capacity`. If this happens on a first
  comparison, repeat the paired check before allowing a warm result for
  that orientation. Working arrays, bookkeeping and the extra LAMMPS
  instance also use memory. Each exit batch has a separate 64 MiB limit
  on endpoint arrays. Only the selected warm channel can retain its pair
  for the lifetime of the hold. These limits do not cap process memory.

**Research limits.** A passing self-check cannot prove a unique saddle
or exclude a different product outside the core. Negative curvature alone
does not establish saddle index. Check both directions, channel counts and
total rates independently before relying on a workload. Use
`adaptive_check` for a new system. No live speedup is established, and
basin kinetics with warm exits have not been validated against ordinary
calculations.
