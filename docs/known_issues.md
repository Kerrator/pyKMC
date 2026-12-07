# Known Issues

The measurements below apply to the named cells and settings. `[EventSearch] style` is required, so a run still chooses a search method when it uses the defaults for optional settings.

## Event catalogue

- **Repeated refinement of a false event in an alloy.** The catalogue can keep a near-zero-barrier candidate whose two minima are both near the starting state. Its rate can set the refinement cutoff even while the refinement fails on every step.
  The default `[EventSearch] emin_event = 0.0` eV and `delr_thr = 0.5` Å allow such a candidate. The recorded run used `style = py_artn` and `refine_style = py_artn`, with the default `[Control] refine_thr = 0.9999`.
  In a 1,791-atom NiCr vacancy slab, the 0.025 meV row contributed 9.99 of 10.5 ps⁻¹ to the estimated total rate and used 1,500 of about 1,600 force calls per step. <https://github.com/Kerrator/ai-workflow-engineering/issues/74>

- **A concerted transition can be counted twice.** Two copies can survive when they have different central atoms and different reference events. New searches key each direction from its own initial minimum, but near-ties between the two largest movers can still split the keys.
  There is no switch for this case. Default optional settings can allow it on a concerted event. A pre-fix catalogue loaded with `[Control] reference_table = <path>` can also retain its duplicates. That key is unset by default.
  Before the keying fix, `[EventSearch] style = partn` on the 447-atom NiCr vacancy slab counted one 37-atom transition twice in 9 of 10 runs. The step-1 total rate rose from 0.1223 to 0.1619 ps⁻¹. The remaining cases have no measured rate error. <https://github.com/Kerrator/ai-workflow-engineering/issues/15>

## Event recycling

Both cases require `[Control] recycle = True`. The default is `False`.

- **Recycled barriers can be stale.** The displacement rule carries the previous step's barrier and rate even when a fresh refinement in the new state would give different values.
  Seen with `[EventRecycling] style = displacement`, `movement_thr = 0.02` Å and `distance_thr = 10.0` Å. These are the default thresholds once this style is selected.
  In a 235,335-atom Fe loop cell, two barriers carried into step 2 were 3.3 and 4.1 meV too high. The rate of the event that executed was about 5% too low at 750 K. <https://github.com/Kerrator/ai-workflow-engineering/issues/204>

- **Event execution can move a newly frozen atom.** A recycled row can survive an atom crossing into a frozen region and still apply its stored saddle and final positions. If a basin is entered, its starting state already contains the displacement.
  The probe used `[EventRecycling] style = shell_displacement` and `shell_thr = 0.05` Å (default 0.005 Å). It used `[frozen_atoms] region_type = plane`, `normal = x`, `side = above` and `threshold = 6.19` Å. Basin entry also requires `[Control] basin = True`.
  In the frozen-plane probe with a stubbed minimizer, an atom crossing from `x = 6.18` to `6.20` Å moved another 0.034 Å in the reconstructed initial minimum and 0.043 Å in the final minimum. <https://github.com/Kerrator/ai-workflow-engineering/issues/200>

## Basin acceleration

These cases require `[Control] basin = True` (default `False`) and entry into a basin. Entry requires a forward and a backward barrier below `[Basin] energy_thr` (default 0.0 eV).

- **Two transitions to one exit can use the wrong saddle.** When two transitions connect the same pair of states, the basin keeps the last saddle but uses the first transition's atom order for event execution.
  The probe used `[frozen_atoms] indices = 0`, `[Reconstruction] push_fraction = 0.95` (default 0.15) and the default `[PSR] matching_score_thr = 0.1`.
  In a three-atom probe with stubbed engine operations, endpoint validation accepted a 0.060 Å displacement of the frozen atom. <https://github.com/Kerrator/ai-workflow-engineering/issues/198>

- **A moving frozen region can release atoms frozen at basin entry.** The minimizer recomputes membership after the region's centre moves, so it can relax an atom that the basin recorded as frozen.
  The probe used `[Basin] style = global` (the basin style default) and `[frozen_atoms] region_type = shell`, `center_atom = 0`, `inner_radius = 1.0` Å and `radius = 1.3` Å.
  In the moving-shell probe on the refinement test cell, the group went from three atoms to zero. The returned basin state retained a 0.020 Å displacement from the stubbed minimizer. <https://github.com/Kerrator/ai-workflow-engineering/issues/199>

- **Basin state construction can wrap an open axis.** The basin treats all three axes as periodic when it builds a state or prepares to refine an exit.
  The trigger is a nonperiodic axis in the structure read from `[Control] initial_config`, such as `pbc = (True, True, False)` for a slab. The probe froze the affected atom with `[frozen_atoms] indices = 1`.
  In a 10 Å slab probe with an identity minimizer, a frozen atom near `z = 10` Å ended up at `z = 0` Å. <https://github.com/Kerrator/ai-workflow-engineering/issues/201>

- **Freezing atoms by type can stop basin state construction.** Both basin styles omit the types needed by the frozen-atom selector, so the engine raises `NotImplementedError`.
  The probe used `[frozen_atoms] types = Fe` with `[Basin] style = global` or `global/reconstruction`. The pARTn exit-refinement path also omits types with `[EventSearch] refine_style = partn` and `active_volume = False`, both usual defaults.
  Both styles failed on the refinement test cell before returning a state, so there is no measured displacement. <https://github.com/Kerrator/ai-workflow-engineering/issues/202>

## Python ARTn search

- **Local pushes can miss Fe loop events.** Python ARTn can lose negative curvature during the climb and stop after using its retries. A short radial push can also miss the atoms involved in the loop hop.
  This requires `[EventSearch] style = py_artn`. The 4 Å baseline used `[pARTn] push_mode = rad`, `push_dist_thr = 4.0`, `push_step_size = 0.3`, `eigval_thr = -0.05` and `nnewchance = 3`. The defaults are `rad`, 1.0 Å, 0.4, −0.01 and 0 retries. The loss rate with all defaults is unknown.
  On the 8,536-atom MCM2011 Fe loop cell, 48 of 70 searches lost the eigenvalue across the tested pushes and thresholds. On a separate 2,009-atom, 9-interstitial Fe loop, a 2.6 Å radial push found the target hop in 4 of 100 searches, compared with 23 of 100 when the push covered the loop motion. <https://github.com/Kerrator/ai-workflow-engineering/issues/208>

## Event cache

- **Some cache entries are refused or counted under a different reason.** A reverse entry with nonfinite system coordinates and an out-of-tolerance barrier can be counted as an energy refusal. A mapped copy with nonfinite final displacements can claim a search that the cache then refuses, and a midpoint sphere can be refused at the edge of its reach.
  These cases need `[EventCache] enabled = True` and, respectively, `reverse = True`, `search = True`, or `centre = midpoint`. The cache, reverse and search options default to `False`, and `centre` defaults to `move_atom`.
  The midpoint refusal occurs in a window of about 10⁻⁹ Å, illustrated on a synthetic two-atom Ni cell 20 Å wide with `radius = 2.0` Å. The audit reported no wrong cache hits. <https://github.com/Kerrator/ai-workflow-engineering/issues/134>

## Test and platform differences

- **Fe bivacancy and Ni interstitial ratchet counts differ across platforms.** The Fe searches diverged after small differences in the starting positions. The Ni runs selected the same first event, then stopped the relaxation at different iterations.
  The recorded variants used `[EventSearch] style = py_artn` and `refine_style = py_artn`, with `[EventCache] enabled = True` and `audit = True` for Ni and cache off or on for Fe. The Ni input set `[Lammps] minimize = 1e-10 1e-12 10000 10000`. These are named ratchet inputs.
  The 6,746-atom Fe bivacancy cell had 395 versus 446 refinement attempts on Linux and macOS, with a first barrier of 0.5703 eV on both. The 4,001-atom Ni interstitial cell counted 39 versus 41 moved atoms at step 1, with a first barrier of 0.2092 eV on both. <https://github.com/Kerrator/ai-workflow-engineering/issues/105>

- **The Fe monovacancy example can stop during its first parallel search on WSL.** The aborted runs stopped before any search result returned. The cause is still unknown.
  The stock 1,999-atom Fe monovacancy input was affected with `[EventSearch] style = partn`, `nsearch = 10` and `[Control] n_sessions = 7` on eight MPI ranks.
  The report records 3 crashes in 18 runs on that host, each leaving only the step-0 output row. The runs that finished in the paired reruns gave a first barrier of 0.6494 eV. <https://github.com/Kerrator/ai-workflow-engineering/issues/106>

- **Four Mac-recorded ratchet entries failed on Linux.** Three 4,001-atom Ni interstitial variants failed the step-1 energy check. In the 1,999-atom Fe dimer variant, two catalogued saddles differed from the recording by as much as 6.2 and 5.7 Å, with the same counts and a first barrier of 0.651 eV.
  The Ni variants used `[EventSearch] style = py_artn`, `refine_style = py_artn`, and `[EventCache] enabled = True`, `audit = True`, with `centre = move_atom` or `midpoint` and `lookup_centre = stored` or `mapped`. The Fe variant used `[EventSearch] style = dimer`, `refine_style = py_artn` and `active_volume = True`. These are named ratchet inputs. <https://github.com/Kerrator/ai-workflow-engineering/issues/168>
