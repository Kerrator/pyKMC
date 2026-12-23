# Known issues

Five event-selection problems and one ARTn problem can arise with the optional settings left at their defaults. Start with [event selection](#event-selection) if an alloy refinement keeps failing, a concerted hop appears twice or the time scale matters. Default exposure remains unknown for the Python ARTn loop searches and the Fe launch failures on Windows Subsystem for Linux (WSL).

**Defaults** refers to optional simulation settings. The search method and number of searches are required inputs. For platform and example checks, the label describes the input needed to reproduce the reported case. Each measurement applies only to the stated cell and settings.

## Event selection

### A false alloy event repeatedly consumes the refinement budget

**Defaults — possible.** The default acceptance thresholds `[EventSearch] emin_event = 0.0` eV and `delr_thr = 0.5` Å can admit an event whose two minima both lie near the starting state. Its estimated rate can set the refinement cutoff even if every refinement fails.

On a 1,791-atom NiCr vacancy slab with `style = py_artn`, `refine_style = py_artn` and `[Control] refine_thr = 0.9999`, one 0.025 meV row contributed 9.99 of 10.5 ps⁻¹ and consumed 1,500 of about 1,600 force calls per step. Those costs were measured with Python ARTn refinement. [#74](https://github.com/Kerrator/ai-workflow-engineering/issues/74)

### A concerted hop can contribute to the total rate twice

**Defaults — possible.** When the two largest displacements nearly tie, the choice of central atom can change. A placement is one catalogue event applied at one atom in one orientation; in a symmetric environment, one atom can hold several. The duplicate checks miss pairs that differ in both central atom and reference ID, and copies of one reference event on different atoms when no atom holds two or more placements of it. Loading an older catalogue via `[Control] reference_table` can also retain duplicates.

Before the key selection fix, 9 of 10 pARTn runs on a 447-atom NiCr slab listed a 37-atom motion twice. One step-1 total was 0.1619 ps⁻¹. Dropping Cr 422 (reference 148) and keeping Ni 421 (reference 150) with all other rates fixed would give 0.1223 ps⁻¹. Any residual rate error is unmeasured. The duplicate filter can also merge events whose saddles differ by less than `[PSR] matching_score_thr`. On one central atom their endpoints must match within it too, and their barriers within 0.1 eV. For one reference event on different central atoms, the filter compares only the saddle positions of shared atoms, and only when some atom holds two or more placements of that event. With one placement per atom, copies are not compared and each one counts. Settings above the default 0.1 Å make a merge more likely, which can [lose a real event](#a-distinct-event-can-be-lost-as-a-duplicate), and do not catch the missed copies, which are never compared. To count each path once, use [directional selection](user_guide.md#directional-selection) where its limits allow. Whether the merged pairs are one path or two is not settled. [#15](https://github.com/Kerrator/ai-workflow-engineering/issues/15)

### A wrong placement still counts in the total rate

**Defaults — possible.** pyKMC draws one placement from the full rate table and checks only that one, to within `[PSR] matching_score_thr` per atom (default 0.1 Å). If it misses the expected minima by more than that, it is removed and the draw is repeated, but the time of the rejected draw is not kept. A wrong placement that misses by less is run, and nothing in the log shows it. Placements that are never drawn stay in the total rate, so waiting times are too short on average. If a placement that is always rejected when drawn carries a share *p* of the table's total rate, and *R* is the correct total without it, the mean waiting time is [1 − *p*(1 − *p*)] / *R* instead of 1 / *R*. With several such placements that carry *p* together, the wait can be short by up to *p*. A rejected draw affects only the time of its step, not the odds between the correct events. But when the placement's start is wrong inside `rcut`, or its end is wrong on the stored neighbours, pyKMC also deletes the catalogue event, and its linked reverse unless another event still uses it. Only the failed event's environment is searched again, so their correct placements can stay missing until a search finds the event.

Each rejected draw is logged as `Reconstruction fails` in `pykmc.log`, except at `[Control] verbosity = 0`. The share of steps with such a line estimates the average *p*. Wrong placements are more likely around extended defects, where atoms beyond the cutoff move. Most example inputs, and the sample in the user guide, set `matching_score_thr` to 0.3 or 0.4 Å. `[Reconstruction] preselect_directions = true` checks every placement before the draw, and checks the start to within `direction_position_thr` (0.05 Å). It needs `saddle_disp_thr = 0`, a fully periodic orthorhombic cell, and basins, recycling, bias and the event cache off. See [directional selection](user_guide.md#directional-selection).

### A reverse link can name the wrong event

**Defaults — possible.** Each reference event stores `idx_backward`, the event that returns from its product. A new event is linked to the first stored event that matches its reverse: same starting environment ID, barrier within 0.25 eV, and separate saddle and final-state fits. The stored event's starting positions and final environment ID are not compared, so it can lead to a different state. When an event's reverse is removed but the event stays, it is relinked to the lowest-index remaining event that links to it, with no endpoint check. An event with the same environment at both ends is stored once, as its own reverse, when its two barriers differ by less than `[EventSearch] self_reverse_energy_thr = 0.25` eV.

Three places use a stored link only when the linked event starts in the atomic environment where this one ends, and ends where it starts: basin detection, the basin connectivity table, and the `dE backward`, `dE asym` and `dra_f` columns of `pykmc.events`. Any other link counts as not known: no basin starts from it, inside a basin the state it leads to counts as an exit unless that state is already in the basin, and those columns are NaN (only `dra_f` with `preselect_directions = true`). NaN means that pyKMC does not know the reverse, not that there is none: a correct link is refused too when its start and end environment IDs are not this event's end and start IDs, for example when two atoms move almost equally far and two searches centred the path on different ones. With `[Control] basin = True`, the first drawn event refused for this reason is logged as `No basin: the selected event's stored reverse is not known` (the log calls the environment IDs labels), and the total is logged when the run closes. Refusals inside a basin are not counted. Other places follow the link without this check: the event cache with `[EventCache] reverse = True`, which compares the barrier and the positions instead, the experimental basin export, and the removal of a failed event. When a failed event is removed from the catalogue, the event it links to and the events that link to it are removed too, each unless another event links to it. Only the failed event's environment is searched again.

A link that passes can still name the wrong event. Two different paths A→B and B→A pass as each other's reverse, and so do any two events that start and end in one and the same environment. An event stored as its own reverse uses its forward barrier for both directions, so with basins on, a pair whose two barriers straddle `[Basin] energy_thr` can start a basin its true reverse would not. With basins and the event cache off, the link itself changes only those log columns and which events a failed reconstruction removes. But a wrong link can also mean that the event's own reverse was never stored. Its rate is then missing from the state it starts from. With `preselect_directions = true`, `dE backward` and `dE asym` are measured instead. A catalogue loaded via `[Control] reference_table` keeps its old links. If you load an old catalogue and the total logged at the end of a basin run is a large share of its steps, start again with neither `reference_table` nor `visited_environments`: with the second alone, pyKMC does not search those environments again.

### A distinct event can be lost as a duplicate

**Defaults — possible.** Two events can pass through nearly the same saddle and end in different minima. A new event with the same starting environment ID as a stored one and a barrier within 0.25 eV of it is refused as already known if separate fits of its saddle and of its final minimum both match within `[PSR] matching_score_thr` (default 0.1 Å). The two fits may use different rotations or mirrors, so a rotated or mirrored copy of a stored event is refused. pyKMC makes these copies itself, but only if the stored start is symmetric within `[IRA] sym_thr` (default 0.01 Å). If the event is first found where a small strain, for example from another defect, breaks that symmetry, the copies can be missing at every atom with that environment. `[IRA] added_copies = true` (off by default) makes them too, for new events and for a loaded catalogue, and checks each one on the live minimum before the draw. Directions can still be missing with `[Reconstruction] preselect_directions`, or at a site whose start no longer fits the stored event within `matching_score_thr`. A basin that would need added copies in an explored state is left as an ordinary draw, so basins may accelerate less. The duplicate filter of each step can also drop a placement. When one catalogue event is placed on several atoms and some atom holds two or more of its placements, the filter compares only the saddles. The dropped placement cannot be chosen in that step. `[Reconstruction] preselect_directions = true` replaces this step filter by one that also compares both ends, but it does not restore a copy the catalogue never made. Either loss makes the total rate too low, and a larger `matching_score_thr` makes it more likely. Most example inputs, and the sample in the user guide, set 0.3 or 0.4 Å. Low return barriers alone remove no event at the `[EventSearch]` defaults `emin_event = 0.0` and `backward_emin_event = 0.0` eV; whether a second minimum with a very small return barrier is a separate state or a shoulder of the first is not known.

## Event recycling

Both problems require `[Control] recycle = True`, which is off by default.

### A recycled barrier can be stale

**Defaults — no.** With `[EventRecycling] style = displacement`, the default movement and distance checks look only at the event centre. It must move less than 0.02 Å and end more than 10 Å from the executed centre. A recycled event can keep its old geometry, barrier and rate even if its neighbours moved.

On the 235,335-atom Fe loop at 750 K (seed 2), two step-2 barriers were 3.3 and 4.1 meV above the fresh values. The selected event’s rate was 4.92% lower and the total rate was 5.56% lower. Both runs selected atom 198423, reference 109, at step 2. The selections first differed at step 3. [#204](https://github.com/Kerrator/ai-workflow-engineering/issues/204)

### An old event can move a newly frozen atom

**Defaults — no.** A stored event can remain eligible after an atom crosses a freezing plane. A controlled example used `[EventRecycling] style = shell_displacement`, `shell_thr = 0.05` Å (default 0.005 Å) and a plane freezing atoms above x = 6.19 Å.

An atom moved from x = 6.18 to 6.20 Å. The 0.020 Å shift would disqualify that stored shell at the default threshold. With the larger threshold and a stand-in minimizer, the reconstructed atom moved 0.034 Å in the initial minimum and 0.043 Å in the final minimum. With `[Control] basin = True`, a basin entered here inherits the displacement in the initial minimum. [#200](https://github.com/Kerrator/ai-workflow-engineering/issues/200)

## Basin acceleration

These three cases require `[Control] basin = True` and actual entry into a basin. Basin handling is off by default. The event's barrier and that of its own stored reverse must both fall below `[Basin] energy_thr`, which defaults to 0.0 eV.

### Multiple transitions to one exit can use the wrong saddle

**Defaults — no.** Without `[Experimental] local_basins`, the basin can use the last transition's saddle with the first transition's atom order. With the key on, each exit keeps its own saddle. A three-atom test used `[frozen_atoms] indices = 0`, `[Reconstruction] push_fraction = 0.95` (default 0.15) and the default `[PSR] matching_score_thr = 0.1`. With stand-in engine operations the endpoint check accepted a 0.060 Å displacement of the frozen atom. [#198](https://github.com/Kerrator/ai-workflow-engineering/issues/198)

### A moving shell can release frozen atoms

**Defaults — no.** The minimizer can recompute frozen membership after the shell centre moves. In a test using `[Basin] style = global` and a shell around atom 0 with radii 1.0 and 1.3 Å, the number of frozen atoms fell from three to zero. The state retained a 0.020 Å displacement from a stand-in minimizer. [#199](https://github.com/Kerrator/ai-workflow-engineering/issues/199)

### Basins are refused in a cell with an open axis

**Defaults — no.** Unlike the other cases in this section, this one needs no entry into a basin: a run with `[Control] basin = True` stops when it reads an initial configuration whose cell has an open axis, before an engine starts, with a message that names the axis. The reason: the basin builds and compares its states as if every axis were periodic, so an atom near an open face could be wrapped across the cell (in a 10 Å slab with an open z axis, an atom near z = 10 Å moved to z = 0 Å even with an identity minimizer), and two states that differ only across the open face could be merged. To run basins on a slab, declare the axis periodic and leave a vacuum gap larger than the cutoffs. A LAMMPS text dump whose box line has no boundary flags is read as open on every axis; a periodic dump needs `pp pp pp` there. Without basins, a cell with an open axis is read with one warning: neighbour lists and stored events treat the open axis as periodic too, so atoms on opposite faces can pair unless the vacuum gap stays larger than `[AtomicEnvironment] rnei`, `rcut` and any active-volume radius. Nothing checks that gap, and an atom outside the box along the open axis still stops the run. [#201](https://github.com/Kerrator/ai-workflow-engineering/issues/201)

## pARTn and Python ARTn

### A local push can miss the relevant loop motion

**Defaults — unknown.** With `[EventSearch] style = py_artn`, a search can lose negative curvature during the climb. One 4 Å loop-centred case used `[pARTn] push_mode = rad`, `push_step_size = 0.3`, `eigval_thr = -0.05` and `nnewchance = 3`. The default radial push uses a 1 Å radius, step size 0.4, threshold −0.01 and zero retries.

On the 8,536-atom MCM2011 Fe loop, 48 of 70 searches across seven settings ended in eigenvalue loss. On a separate 2,009-atom Fe loop with nine interstitials, a 2.6 Å radial push found the target in 4 of 100 searches. The test harness used a push covering the loop motion and found it in 23 of 100. These are distinct measurements. [#208](https://github.com/Kerrator/ai-workflow-engineering/issues/208)

### A search can return a point that is not a first-order saddle

**Defaults — possible.** In every ARTn search and refinement, with pARTn (`partn`, the default refiner) as with Python ARTn (`py_artn`), the climb ends on the force test alone. The reported curvature is the lowest one, measured before the last move and relaxation. It can be negative even when the point is a minimum, and no second curvature is checked. An event that passes the endpoint and barrier checks still gets a rate. With `[RateConstant] style = htst`, `pykmc.log` warns `saddle has N negative modes (expected 1)` and the event uses `k0`. With `style = constant` the curvature is never checked.

This can happen when the climb starts close to a saddle, as a refinement does. A tighter `[pARTn] forc_thr` (`r_forc_thr` for refinement) makes it less likely but does not rule it out. To check new reference events, use `[RateConstant] style = htst`, which counts their negative modes; it needs LAMMPS with the PHONON package and changes the rates (see [HTST prefactors](htst.md)). Or search with `style = dimer`, which rejects a second unstable direction by default; its refinements still use ARTn. No setting counts the negative modes of a refined saddle.

## Event cache

### Refusal counts can obscure the reason a lookup failed

**Defaults — no.** These cases require `[EventCache] enabled = True`. With `reverse = True`, an energy mismatch can hide a nonfinite system or saddle coordinate in the refusal counts. A nonfinite backward reference minimum takes priority. The cache refused all eight synthetic combinations of four NaN locations and two energy settings. It reported five nonfinite values and three energy mismatches.

With `search = True`, a NaN in a mapped final displacement can consume a search before storage fails. A later valid copy then misses. A nonfinite mapped saddle leaves the search available.

No synthetic case produced an incorrect hit. In two separate `centre = midpoint` checks (default `move_atom`), the computed extents of 4.000000001 and 4.0000000006 Å both exceeded the 4 Å reach. The cache correctly refused both. The setup used two Ni atoms in a 20 Å cell and a 2 Å radius. In a Mac cutoff check, the distance between the two absolute positions was 2.500000000000001 Å. The relative coordinates used for the cutoff gave exactly 2.5 Å. [#134](https://github.com/Kerrator/ai-workflow-engineering/issues/134)

## Active volumes

This problem needs `[EventSearch] active_volume = True`, or `defect_volume_mode` set to `union`, `centred` or `shaped`. Both are off by default.

### A barrier found with one set of moving atoms can be refined with another

**Defaults — no.** A search moves the atoms around the atom it starts from. The event is stored under the atom that moves most, and refinement moves the atoms around that atom at its new site. With `active_volume = True` the two sets differ whenever these are two different atoms. With a whole-defect mode, a search that starts on an atom that is not one of the defect's own centres, such as one added by `neighbors_add`, moves a sphere, while refinement can move the whole-defect volume.

The barrier can then change. If it changes by more than `refined_energy_thr` (default 0.05 eV), the refinement is rejected. The event is then missing from that step's rates, and the log shows `Refinement mismatch`. A smaller change is accepted. An event that `refine_thr` leaves unrefined keeps the stored barrier. To avoid the problem, leave both settings off. On a large cell, where an active volume is [recommended](best_practices.md#active-volume), look for `Refinement mismatch` in `pykmc.log`: each such line marks a rejected refinement, although another placement may still supply the same event.

## Platform and example checks

### Fe and Ni examples can differ across platforms

**Defaults — no.** These examples used Python ARTn for both search and refinement. They set `[EventSearch] refine_style = py_artn` instead of the usual pARTn refiner. In the 6,746-atom Fe bivacancy case, Linux reported 395 refinement attempts and macOS 446, both at a first barrier of 0.5703 eV. This difference remains unresolved. A later Mac reference of 536 attempts used different geometry settings and cannot resolve the earlier discrepancy. In the 4,001-atom Ni interstitial cache audit, Linux and macOS counted 39 and 41 moved atoms at step 1, both at 0.2092 eV. [#105](https://github.com/Kerrator/ai-workflow-engineering/issues/105)

The three Ni cache-audit variants now set `[Lammps] minimize = 0.0 1e-4 10000 100000`. The template still uses `1e-10 1e-12 10000 10000`. For the base cache-audit variant with seed 1, the Mac and a Linux host both counted 43 moved atoms at the new setting. The first barrier rose by 0.000333 eV relative to the template, within the 0.005 eV tolerance. The Mac and Linux runs with the override both failed against the old records. On the Mac, both settings selected atom 1867 and reference 0, but from different rows. Row 0 with the template gave an x displacement of −0.761 Å. Row 5 with the override gave +0.761 Å. The corresponding direction on Linux is unverified. See the [related saddle-order check](#different-saddle-row-orders-can-produce-a-false-mismatch).

### An Fe example can stop during its first parallel search on WSL

**Defaults — unknown.** The 1,999-atom Fe monovacancy example used pARTn, 10 searches per environment and seven sessions on eight MPI ranks on a WSL host. Three of 18 launches across different revisions and controls recorded only step 0. The paired successes reported 0.6494 eV. The cause remains unknown. The rank-zero and worker exception handlers now try to print and flush Python tracebacks before MPI abort. A native exit can bypass them.

In two synthetic cases the example checker printed `FAILED` when a simulated launcher exited with status 1 and the log also said `No events have been found`. A successful retry then gave a passing result. This can affect unseeded checks and smoke checks. The saved Fe failures show no such combination. [#106](https://github.com/Kerrator/ai-workflow-engineering/issues/106)

### Different saddle row orders can produce a false mismatch

**Defaults — no.** In an earlier 19-entry Linux check at `7b7825bb`, three Ni cache-audit entries and the 1,999-atom Fe dimer entry failed. The Fe case enabled active volume and selected Python ARTn refinement. Its discrepancy was in the comparison of saved results. Comparing its saddle rows in file order gave apparent discrepancies of 6.2 Å for reference 0 and 5.7 Å for reference 1. [#168](https://github.com/Kerrator/ai-workflow-engineering/issues/168)

A later 21-entry check at `2faf80ee` also included the 3,457-atom Fe dimer case. A Linux and a WSL host each passed 16 of 21 entries. Rechecking those saved results with one-to-one saddle pairing within each reference (0.001 Å tolerance) resolved both Fe dimer failures on each host. Each then passed 18 of 21. The three Ni step-1 energy checks still failed. This replay covered the 21-entry check only. The original verdicts are preserved. [#257](https://github.com/Kerrator/ai-workflow-engineering/issues/257)

## Previously reported problems

- **Basins in earlier versions.** In 1.0.0 and in builds up to `70a6e5ce`, a basin run without `[Experimental] local_basins` drew its exits from the wrong probabilities, choosing exits that open early too often, and could start a basin on an event that does not return. Repeat earlier basin runs whose path matters.
- **Dimer startup and saddle order.** A stationary start can stall. `ecfcaf6e` allows up to three steps along the search mode to leave it. An analytic example previously admitted a saddle with two unstable directions and a barrier near 1 eV. By default, `b634edd4` estimates the second curvature in the projected subspace. It rejects the saddle if the estimate is unresolved or below −0.01 eV/Å². Explicit `[Dimer] seakmc_acceptance = True` bypasses this check. [#13](https://github.com/Kerrator/ai-workflow-engineering/issues/13)
- **Cu vacancy example.** The shipped pARTn settings in `7c048b62` use a 4 Å push, step 0.3, eigenvalue threshold −0.5 and three retries. A separate check at `84c7116a` used those tuned settings with the input guard removed. It found the vacancy hop in 60 of 60 runs. Stock pARTn settings can still miss it. [#101](https://github.com/Kerrator/ai-workflow-engineering/issues/101)
- **Offline rank test.** In the saved Linux failure, wrapping one row alone put the expected saddle x coordinate about 1.78 × 10⁻¹⁵ Å below the stored value. `2e5d7c97` wraps the full array before selecting the moving atom and keeps the exact assertion. No simulation setting was involved. [#102](https://github.com/Kerrator/ai-workflow-engineering/issues/102)
