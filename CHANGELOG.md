# Changelog

All notable changes to pyKMC are listed in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version numbers follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- LAMMPS no longer loses an atom when many ranks minimize one cell together in thin domains and an atom moved far between two minimizations. New positions now hand every atom to its domain.
- XYZ trajectories are written by rank zero alone. The writer no longer starts an ASE broadcast that the workers can mistake for a pyKMC message.
- A refinement that ends in an invalid minimum is counted in `pykmc.info`. The count used a missing key and would have stopped the run.

### Added

- `[Control] refine_all` refines every placement whatever `refine_thr`, as a slow reference to compare a run with.
- `[IRA] added_copies` (off by default) also places each refined event along the symmetries found within `[PSR] matching_score_thr`. Each added copy is refined, reconstructed on the live minimum before the draw and dropped if it fails or repeats a kept placement. A basin that would need added copies is left as an ordinary draw.
- `[pARTn] fire_mode = fire/artn` drives native pARTn with its single-evaluation minimizer, for a plugin that has it. `[pARTn] neighbor_skin` sets the Verlet skin of those LAMMPS instances. Both keep their earlier behaviour when unset.
- Experimental `[pARTn] fire_mode = next_displ` steps pARTn's own FIRE with LAMMPS forces, for searches and refinements. It refuses movable atoms of different masses.
- `[Control] cu_pair_run_id` records a run of one Frenkel pair in fcc Cu, including the placements that gave no candidate, and with `cu_check_paths` checks the list of each step before its first draw. `scripts/prepare_cu_pair.py` prepares a run and `scripts/collect_cu_pairs.py` audits and tabulates a campaign, with an estimate only from runs made with `cu_check_paths` ([guide](examples/Cu_FP/README.md), [checks and files](docs/cu_frenkel_pairs.md)).
- `[Control] cu_unique_fast` tries to reduce the exits below 0.16 eV of a distant pair (at least 18 Å apart, six environment labels) to eight translations, if there are more, all are refined and valid, all eight directions are present, and the rows of each direction are in one group in which every pair is a copy. The row it keeps for a direction can be at or above 0.16 eV. The final direction check of `cu_check_paths` flags a direction that is then missing below 0.16 eV. At any separation it also judges the placements that fail while the list is settled. `cu_unique_all` also removes copies from groups with two or more verified rows still listed once the rows that the engine dropped have been judged again, at any separation, if every pair of the group agrees. A prepared input sets both.
- With `[Control] cu_pair_run_id`, `[Control] refine_thr` refines the events that together carry that fraction of the total rate, each counted once per placement. If placements fail, further events are refined until the rest carries it again. Every other run keeps the earlier rule, now documented as it works: it takes the largest rate of a single event below that fraction of the total, or `k0` if there is none, and refines the events whose rate is at least exp(-0.1 eV / kBT) times that. If the prefactors are equal, this is a margin of 0.1 eV in barrier, so at the default 0.9999 usually only the exits within about 0.1 eV of the fastest one are refined.
- Such a run refines further events if the list before the first draw of a step, after its refinement and its duplicate checks, still leaves more than `1 - refine_thr` of its rate unrefined or, for added copies, not placed.
- With `cu_check_paths` and `cu_unique_fast`, such a run reconstructs before the first draw of each step every candidate below 0.16 eV, and of the others the refined ones except those among the slowest rows of the list. That exception does not hold for an added copy that fails, or for a row that failed earlier in the step while it had to be verified or when it was tried as the way back of the last hop. It judges the placements that fail while the list is settled. One leaves the list if it repeats a path, its whole group agrees and another row is kept for the group, or if its saddle is measured to belong to a rotation at the neighbouring site and the list keeps the same signed rotation. If two or more verified rows of the group are still listed once the rows that the engine dropped have been judged again, this step removes a repeat only with `cu_unique_all`. Without that key, a repeat whose further refinement gave a valid path can still take part in the attempt to reduce the list to eight translations, which can keep or remove it. A path to another minimum can come from its relaxation, a further refinement or a step of 0.01 Å back along the ridge. The placement keeps it only if it also passes the comparison with the other rows. A placement that none of this settles ends the run as `unresolved` before time passes (`[Control] cu_hold`). Such a placement among the slowest, which together carry at most `1 - refine_thr` of the rate, skips this individual check with the same exceptions, but can still count toward others: it holds the run if it is below 0.16 eV, and from 0.16 eV up to but not including 0.35 eV for a distant pair with `cu_check_rotations`, its rate adds to that of the missing rotations, which holds the run above `1 - refine_thr`. The run also ends if the lost way back of the last hop would carry more than `1 - refine_thr` of the rate.
- The record of such a run names the loaded LAMMPS, pARTn and IRA libraries and their Python wrappers by digest, and a run with an unknown one gives no estimate. It keeps the random numbers of each accepted draw and of each draw rejected during reconstruction. The collector repeats the accepted choice and wait for each accepted step.
- With `cu_check_paths`, such a run reconstructs every refined row that the engine's duplicate checks dropped, and compares it again if that gives a path to another minimum. A row returns to the list unless its whole group agrees and it is a copy of a listed row or a close saddle of a rotation that the list holds, or it is an added copy that comes back to its start. A dropped row takes the place of a listed one if it is verified and that one is not, if it undoes the last hop and that one does not, or if it comes first by event and atom. The same rows with the same paths give the same list in every order of the table. No failed row takes the place of a verified one, and one row stands for several rotations only if these agree with each other. If the rows can be merged in ways that leave different numbers of rates, with totals that differ by more than `1 - refine_thr` of the larger one, the list is flagged. It is also flagged if a way that is tried is in doubt by itself. An added copy that comes back to its start stays out whatever other row is near it. A path that ends within 0.05 Å of the current minimum is no exit: such a row holds the list, or is refused when drawn, before time passes. Each row that is out in the end is reported with its evidence, and a comparison that cannot be settled flags the list.
- Before such a run is held on a list in doubt, it refines failed rotations once more under wider limits, at least 600 force calls per attempt, and a lost way back from the saddle of the last hop. That way back counts only if its barrier is not negative and its own reconstruction leads over that saddle to the minimum before the hop. What either gives has to pass its reconstruction and lead from the current minimum to another one, more than 0.05 Å away. A rotation found by its second try that is another exit counts like one found at first, and does not stop the way back from being tried. A row whose path failed while it had to be verified cannot be cleared by the larger total that a second try gives or by a slower rate of its own, a step that ended where it started has no way back, and of two copies the one that undoes the last hop stays. A stricter limit of the input for one atom is kept. The list is then judged again by the same rules, and the random numbers of the draw stay the same. `cu_pair.json` records the limits of both tries, and `scripts/collect_cu_pairs.py` pools only runs that share them ([details](docs/cu_frenkel_pairs.md#second-tries-for-a-list-in-doubt)).
- `[pARTn] r_delr_sad_max_thr` (off by default) also limits how far any one atom may be from its start in a refined saddle, so that a larger `r_delr_sad_thr`, the norm over all atoms, still refuses a saddle with one large shift. It bounds displacements only: another saddle within both limits passes.
- If the session leader cannot read pARTn's refined saddle, every rank of the session now stops with that error. The other ranks used to wait for ever.
- `scripts/prepare_cu_pair.py --refine-attempts` sets the tries per refinement. The default stays five.
- `scripts/prepare_cu_pair.py --skin` sets the neighbour skin of a run, or `default` for LAMMPS's own. The prepared value stays 0.5 Å.
- Event searches with the dimer method (`[EventSearch] style = dimer`) and with Python ARTn (`style = py_artn`), which can also refine events (`refine_style = py_artn`).
- Event cache (`[EventCache]`) and a second recycling rule (`[EventRecycling] style = shell_displacement`).
- Experimental: whole-defect volumes (`[EventSearch] defect_volume_mode`) with a scaled search budget (`search_budget = scaled`), local basins (`[Experimental] local_basins`), HTST prefactors (`[RateConstant] style = htst`) and directional selection (`[Reconstruction] preselect_directions`).

### Changed

The same input and seed can take another path than in 1.0.0.

- Reconstruction: a drawn event is also rejected when atoms outside the cutoff do not return to their start.
- Reconstruction also moves atoms outside `rcut` whose refined saddle displacement exceeds `[Reconstruction] saddle_disp_thr`.
- Reconstruction, bias distances and displacement recycling respect open axes.
- pARTn refinement retries start from a fresh pARTn state.
- Active-volume pARTn refinement relaxes the reference minimum first, and frozen atoms keep their current positions in refinement.
- A step ends the run on a non-positive or non-finite total rate or a non-finite wait.
- A run with `[Control] basin = True` stops when it reads an initial configuration whose cell has an open axis (issue 201, see the known issues). Without basins, a cell with an open axis is read with one warning: neighbour lists and stored events treat the open axis as periodic. A LAMMPS text dump without boundary flags is read as open; a periodic dump needs `pp pp pp`.
- Basins: with the bisection solver, the exit state is drawn from the flux into each exit at the exit time.
- Basins: `[frozen_atoms]` selected by type works in both basin styles. The first reconstruction push now targets each frozen shell atom's current position.
- Basins without `[Experimental] local_basins` log a warning when several exit rows share one pair of states (see the known issues).
- Basins: only an event's own stored reverse counts as its way back. If it is not known, no basin starts from that event.
- `pykmc.events`: `dE backward`, `dE asym` and `dra_f` are `NaN` when the reverse is not known (only `dra_f` with directional selection).
- `pykmc.info`: also holds the number of refinements run and one record per search. The record's mode lists only the atoms whose vector is at least 1 % of the longest one.

## [1.0.0] - 2026-12-17

First public release.

pyKMC is an adaptive kinetic Monte Carlo (aKMC) code. At each step, it identifies the
local atomic environment of every atom. Around atoms whose environment has not been seen
before, it searches new events and stores them as generic events in a reference
catalogue. On later steps, the catalogue is reused: generic events are reconstructed and
refined on the current configuration, and one event is selected with a rejection-free
algorithm.

pyKMC relies on external codes for three tasks. In this version:

- energies and forces are computed by an engine, currently
  [LAMMPS](https://github.com/lammps/lammps),
- saddle points are searched and refined with
  [pARTn](https://gitlab.com/mammasmias/artn-plugin) `v1.1.0`,
- generic events are mapped onto the current configuration by point set registration,
  with [IRA](https://github.com/mammasmias/IterativeRotationsAssignments).

### Features

- Atomic environments: common neighbor analysis, graphs (nauty), coordination, and their
  combinations (`cna/graph`, `diamond/graph`, `coordination/graph`).
- Event search and refinement, with symmetry detection of generic events.
- Rate constants with a constant prefactor.
- Basin acceleration with first passage time analysis.
- Recycling of events between steps.
- Active volumes, to run searches and refinements on a subset of the system.
- Regions (sphere, shell, box, plane) to define inactive and frozen atoms.
- Biased event selection (direction, point, topology).
- MPI parallelism: searches and refinements are distributed over several engine instances.
- Reproducible runs with a global seed (`[Control] seed`), and restart files.
- `pykmc.log` records the pyKMC version, git branch and commit of each run.
