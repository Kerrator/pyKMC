# Known issues

Two catalogue problems can arise with the optional settings left at their defaults. Start with [event selection](#event-selection) if an alloy refinement keeps failing or a concerted hop appears twice. Default exposure remains unknown for the Python ARTn loop searches and the Fe launch failures on Windows Subsystem for Linux (WSL).

**Defaults** refers to optional simulation settings. The search method and number of searches are required inputs. For platform and example checks, the label describes the input needed to reproduce the reported case. Each measurement applies only to the stated cell and settings.

## Event selection

### A false alloy event repeatedly consumes the refinement budget

**Defaults — possible.** The default acceptance thresholds `[EventSearch] emin_event = 0.0` eV and `delr_thr = 0.5` Å can admit an event whose two minima both lie near the starting state. Its estimated rate can set the refinement cutoff even if every refinement fails.

On a 1,791-atom NiCr vacancy slab with `style = py_artn`, `refine_style = py_artn` and `[Control] refine_thr = 0.9999`, one 0.025 meV row contributed 9.99 of 10.5 ps⁻¹ and consumed 1,500 of about 1,600 force calls per step. Those costs were measured with Python ARTn refinement. [#74](https://github.com/Kerrator/ai-workflow-engineering/issues/74)

### A concerted hop can contribute to the total rate twice

**Defaults — possible.** When the two largest displacements nearly tie, the choice of central atom can change. The duplicate checks miss pairs that differ in both central atom and reference ID. Loading an older catalogue via `[Control] reference_table` can also retain duplicates.

Before the key selection fix, 9 of 10 pARTn runs on a 447-atom NiCr slab listed a 37-atom motion twice. One step-1 total was 0.1619 ps⁻¹. Dropping Cr 422 (reference 148) and keeping Ni 421 (reference 150) with all other rates fixed would give 0.1223 ps⁻¹. Any residual rate error is unmeasured. [#15](https://github.com/Kerrator/ai-workflow-engineering/issues/15)

## Event recycling

Both problems require `[Control] recycle = True`, which is off by default.

### A recycled barrier can be stale

**Defaults — no.** With `[EventRecycling] style = displacement`, the default movement and distance checks look only at the event centre. It must move less than 0.02 Å and end more than 10 Å from the executed centre. A recycled event can keep its old geometry, barrier and rate even if its neighbours moved.

On the 235,335-atom Fe loop at 750 K (seed 2), two step-2 barriers were 3.3 and 4.1 meV above the fresh values. The selected event’s rate was 4.92% lower and the total rate was 5.56% lower. Both runs selected atom 198423, reference 109, at step 2. The selections first differed at step 3. [#204](https://github.com/Kerrator/ai-workflow-engineering/issues/204)

### An old event can move a newly frozen atom

**Defaults — no.** A stored event can remain eligible after an atom crosses a freezing plane. A controlled example used `[EventRecycling] style = shell_displacement`, `shell_thr = 0.05` Å (default 0.005 Å) and a plane freezing atoms above x = 6.19 Å.

An atom moved from x = 6.18 to 6.20 Å. The 0.020 Å shift would disqualify that stored shell at the default threshold. With the larger threshold and a stand-in minimizer, the reconstructed atom moved 0.034 Å in the initial minimum and 0.043 Å in the final minimum. With `[Control] basin = True`, a basin entered here inherits the displacement in the initial minimum. [#200](https://github.com/Kerrator/ai-workflow-engineering/issues/200)

## Basin acceleration

These four cases require `[Control] basin = True` and actual entry into a basin. Basin handling is off by default. The forward and backward barriers must both fall below `[Basin] energy_thr`, which defaults to 0.0 eV.

### Multiple transitions to one exit can use the wrong saddle

**Defaults — no.** The basin can use the last transition's saddle with the first transition's atom order. A three-atom test used `[frozen_atoms] indices = 0`, `[Reconstruction] push_fraction = 0.95` (default 0.15) and the default `[PSR] matching_score_thr = 0.1`. With stand-in engine operations the endpoint check accepted a 0.060 Å displacement of the frozen atom. [#198](https://github.com/Kerrator/ai-workflow-engineering/issues/198)

### A moving shell can release frozen atoms

**Defaults — no.** The minimizer can recompute frozen membership after the shell centre moves. In a test using `[Basin] style = global` and a shell around atom 0 with radii 1.0 and 1.3 Å, the number of frozen atoms fell from three to zero. The state retained a 0.020 Å displacement from a stand-in minimizer. [#199](https://github.com/Kerrator/ai-workflow-engineering/issues/199)

### State construction can wrap an open axis

**Defaults — no.** The basin assumes periodicity on all axes when constructing a state or preparing an exit refinement. In a 10 Å slab with an open z axis, the frozen atom at index 1 moved from near z = 10 Å to z = 0 Å even with an identity minimizer. [#201](https://github.com/Kerrator/ai-workflow-engineering/issues/201)

### Freezing by type can stop state construction

**Defaults — no.** With `[frozen_atoms] types = Fe`, both `global` and `global/reconstruction` basin styles omitted the atom types needed for selection. The test raised `NotImplementedError` before returning a state. The pARTn exit-refinement path also omits types when `refine_style = partn` and `active_volume = False`. [#202](https://github.com/Kerrator/ai-workflow-engineering/issues/202)

## Python ARTn

### A local push can miss the relevant loop motion

**Defaults — unknown.** With `[EventSearch] style = py_artn`, a search can lose negative curvature during the climb. One 4 Å loop-centred case used `[pARTn] push_mode = rad`, `push_step_size = 0.3`, `eigval_thr = -0.05` and `nnewchance = 3`. The default radial push uses a 1 Å radius, step size 0.4, threshold −0.01 and zero retries.

On the 8,536-atom MCM2011 Fe loop, 48 of 70 searches across seven settings ended in eigenvalue loss. On a separate 2,009-atom Fe loop with nine interstitials, a 2.6 Å radial push found the target in 4 of 100 searches. The test harness used a push covering the loop motion and found it in 23 of 100. These are distinct measurements. [#208](https://github.com/Kerrator/ai-workflow-engineering/issues/208)

## Event cache

### Refusal counts can obscure the reason a lookup failed

**Defaults — no.** These cases require `[EventCache] enabled = True`. With `reverse = True`, an energy mismatch can hide a nonfinite system or saddle coordinate in the refusal counts. A nonfinite backward reference minimum takes priority. The cache refused all eight synthetic combinations of four NaN locations and two energy settings. It reported five nonfinite values and three energy mismatches.

With `search = True`, a NaN in a mapped final displacement can consume a search before storage fails. A later valid copy then misses. A nonfinite mapped saddle leaves the search available.

No synthetic case produced an incorrect hit. In two separate `centre = midpoint` checks (default `move_atom`), the computed extents of 4.000000001 and 4.0000000006 Å both exceeded the 4 Å reach. The cache correctly refused both. The setup used two Ni atoms in a 20 Å cell and a 2 Å radius. In a Mac cutoff check, the distance between the two absolute positions was 2.500000000000001 Å. The relative coordinates used for the cutoff gave exactly 2.5 Å. [#134](https://github.com/Kerrator/ai-workflow-engineering/issues/134)

## Platform and example checks

### Fe and Ni examples can differ across platforms

**Defaults — no.** These examples used Python ARTn for both search and refinement. They set `[EventSearch] refine_style = py_artn` instead of the usual pARTn refiner. In the 6,746-atom Fe bivacancy case, Linux reported 395 refinement attempts and macOS 446, both at a first barrier of 0.5703 eV. This difference remains unresolved. A later Mac reference of 536 attempts used different geometry settings and cannot resolve the earlier discrepancy. In the 4,001-atom Ni interstitial cache audit, Linux and macOS counted 39 and 41 moved atoms at step 1, both at 0.2092 eV. [#105](https://github.com/Kerrator/ai-workflow-engineering/issues/105)

The three Ni cache-audit variants now set `[Lammps] minimize = 0.0 1e-4 10000 100000`. The template still uses `1e-10 1e-12 10000 10000`. For the base cache-audit variant with seed 1, the Mac and a Linux host (Legion) both counted 43 moved atoms at the new setting. The first barrier rose by 0.000333 eV relative to the template, within the 0.005 eV tolerance. The Mac and Legion runs with the override both failed against the old records. On the Mac, both settings selected atom 1867 and reference 0, but from different rows. Row 0 with the template gave an x displacement of −0.761 Å. Row 5 with the override gave +0.761 Å. The corresponding direction on Legion is unverified. See the [related saddle-order check](#different-saddle-row-orders-can-produce-a-false-mismatch).

### An Fe example can stop during its first parallel search on WSL

**Defaults — unknown.** The 1,999-atom Fe monovacancy example used pARTn, 10 searches per environment and seven sessions on eight MPI ranks on the WSL host (White). Three of 18 launches across different revisions and controls recorded only step 0. The paired successes reported 0.6494 eV. The cause remains unknown. The rank-zero and worker exception handlers now try to print and flush Python tracebacks before MPI abort. A native exit can bypass them.

In two synthetic cases the example checker printed `FAILED` when a simulated launcher exited with status 1 and the log also said `No events have been found`. A successful retry then gave a passing result. This can affect unseeded checks and smoke checks. The saved Fe failures show no such combination. [#106](https://github.com/Kerrator/ai-workflow-engineering/issues/106)

### Different saddle row orders can produce a false mismatch

**Defaults — no.** In an earlier 19-entry Linux check at `7b7825bb`, three Ni cache-audit entries and the 1,999-atom Fe dimer entry failed. The Fe case enabled active volume and selected Python ARTn refinement. Its discrepancy was in the comparison of saved results. Comparing its saddle rows in file order gave apparent discrepancies of 6.2 Å for reference 0 and 5.7 Å for reference 1. [#168](https://github.com/Kerrator/ai-workflow-engineering/issues/168)

A later 21-entry check at `2faf80ee` also included the 3,457-atom Fe dimer case. Legion and White each passed 16 of 21 entries. Rechecking those saved results with one-to-one saddle pairing within each reference (0.001 Å tolerance) resolved both Fe dimer failures on each host. Each then passed 18 of 21. The three Ni step-1 energy checks still failed. This replay covered the 21-entry check only. The original verdicts are preserved. [#257](https://github.com/Kerrator/ai-workflow-engineering/issues/257)

## Previously reported problems

- **Dimer startup and saddle order.** A stationary start can stall. `ecfcaf6e` allows up to three steps along the search mode to leave it. An analytic example previously admitted a saddle with two unstable directions and a barrier near 1 eV. By default, `b634edd4` estimates the second curvature in the projected subspace. It rejects the saddle if the estimate is unresolved or below −0.01 eV/Å². Explicit `[Dimer] seakmc_acceptance = True` bypasses this check. [#13](https://github.com/Kerrator/ai-workflow-engineering/issues/13)
- **Cu vacancy example.** The shipped pARTn settings in `7c048b62` use a 4 Å push, step 0.3, eigenvalue threshold −0.5 and three retries. A separate check at `84c7116a` used those tuned settings with the input guard removed. It found the vacancy hop in 60 of 60 runs. Stock pARTn settings can still miss it. [#101](https://github.com/Kerrator/ai-workflow-engineering/issues/101)
- **Offline rank test.** In the saved Linux failure, wrapping one row alone put the expected saddle x coordinate about 1.78 × 10⁻¹⁵ Å below the stored value. `2e5d7c97` wraps the full array before selecting the moving atom and keeps the exact assertion. No simulation setting was involved. [#102](https://github.com/Kerrator/ai-workflow-engineering/issues/102)
