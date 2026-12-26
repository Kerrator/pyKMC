## `Control` Section (mandatory)

<details><summary>Section Overview</summary>
  Core simulation control parameters.
</details>

- **`initial_config`** : `str`, mandatory
  <details><summary>Description</summary>
  File path for the initial atomic structure. This file should be parseable by `ase.io.read()` and contain atom types, positions, simulation cell, and periodic boundary conditions.
  </details>
- **`trajectory_output`** : `str`, default = `'./trajkmc.xyz'`
  <details><summary>Description</summary>
  File path where the simulation trajectory will be saved. The file should be writable by `ase.io.write` using `append=True `
  </details>
- **`reference_table_output`** : `str`, default = `'./reference_table.pickle'`
  <details><summary>Description</summary>
  File path where the reference table will be store in pickle format.
  </details>
- **`visited_environments_output`** : `str`, default = `'./visited_environments.pickle'`
  <details><summary>Description</summary>
  File path where the list of atomic environments that have been explored will be sore in pickle format.
  </details>
- **`reference_table`** : `str`, optional
  <details><summary>Description</summary>
  Path to a reference table generated from a previous simulation.
  </details>
- **`visited_environments`** : `str`, optional
  <details><summary>Description</summary>
  Path to a list of visited environment generated from a previous simulation.
  </details>
- **`restart_file`** : `str`, optional
  <details><summary>Description</summary>
  File with restart informations.
  </details>
- **`reconstruction`** : `bool`, default = `True`
  <details><summary>Description</summary>
  If at each KMC step we reconstruct generic events.
   NOT WORKING
  </details>
- **`cu_pair_run_id`** : `int`, optional
  <details><summary>Description</summary>
  Record a run of one Frenkel pair in a full cubic fcc Cu cell under this number (see the Cu Frenkel pairs page). Writing the record changes no rate and no draw, but the key does more. If the list before the first draw of a step leaves more than 1 - refine_thr of its rate unrefined or, for added copies, not placed, slower events are refined as well, which can change rates and the draw. The key also makes refine_thr a share of the summed rate (see refine_thr). A drawn placement that fails is removed alone, and its catalogue event is not purged.
  </details>
- **`cu_check_paths`** : `bool`, default = `False`
  <details><summary>Description</summary>
  With cu_pair_run_id, reconstruct before the first draw of each step every candidate below 0.16 eV, and of the others the refined ones except those among the slowest rows of the list, which together carry at most 1 - refine_thr of its rate. That exception does not hold for an added symmetry copy that fails, or for a candidate that failed earlier in the step while it had to be verified or when it was tried as the way back of the last hop. Flag repeated and unresolved paths among them, and missing translations of a distant pair (at least 18 Angstroms apart, six environment labels). Also look for the way back of the last hop, and flag the list if a missing one would carry more than 1 - refine_thr of the rate. Keep this on for runs to be collected: scripts/collect_cu_pairs.py lists a run made without it but gives no estimate from it.
  </details>
- **`cu_check_rotations`** : `bool`, default = `False`
  <details><summary>Description</summary>
  With cu_check_paths, also check the exits from 0.16 eV up to but not including 0.35 eV: the on-site rotations of a distant pair (at least 18 Angstroms apart, six environment labels). Repeated paths in this range flag the list. Two paths can make the same signed rotation. Missing rotations and failed candidates in this range flag it if together they would carry more than 1 - refine_thr of the rate. For any other pair, warn of the events in this range that could not be placed at an atom.
  </details>
- **`cu_unique_fast`** : `bool`, default = `False`
  <details><summary>Description</summary>
  With cu_check_paths, try to reduce the candidates below 0.16 eV of a distant pair (at least 18 Angstroms apart, six environment labels) to eight translations, if there are more than eight. All of them have to be refined and valid, all eight directions present, and the rows of each direction in one group in which every pair is a copy. Otherwise this rule removes none and flags the list. It removes no slower candidate, but the one it keeps for a direction can be at or above 0.16 eV. The final direction check of cu_check_paths flags a direction that is then missing below 0.16 eV. At any separation, also judge each placement that fails while the list is settled. It is removed if it repeats a path, every pair of its group agrees and another row is kept for the group, or if its saddle is measured to join two other minima on the ridge of a rotation that the list keeps. If two or more verified rows of the group are still listed once the rows that the engine dropped have been judged again, this step removes a repeat only with cu_unique_all. Without that key, a repeat whose further refinement gave a valid path can still take part in the attempt to reduce the list to eight translations, which can keep or remove it. A path to another minimum can come from its relaxation, a further refinement or a step of 0.01 Angstroms back along its ridge. The placement keeps that path only if it also passes the comparison with the other candidates. If all listed rows of an agreeing group failed, one of them stays with its measured path. Any other flags the list, which cu_hold then holds. One among the slowest candidates, which together carry at most 1 - refine_thr of the rate, skips this individual check, unless it is an added symmetry copy, or failed earlier in the step while it had to be verified or when it was tried as the way back of the last hop. One that skips it can still count toward others: below 0.16 eV it flags the list, and from 0.16 eV up to but not including 0.35 eV, for a distant pair with cu_check_rotations, its rate adds to that of the missing rotations, which flags the list above 1 - refine_thr.
  </details>
- **`cu_unique_all`** : `bool`, default = `False`
  <details><summary>Description</summary>
  With cu_unique_fast, also remove copies from groups with two or more verified rows still listed once the rows that the engine dropped have been judged again, at any separation, if every pair of the group agrees. One listed row of each group stays. Without it such a group flags the list if two or more verified rows of it remain after the other rules.
  </details>
- **`cu_hold`** : `bool`, default = `True`
  <details><summary>Description</summary>
  With cu_check_paths, end a run as `unresolved` before a draw from a flagged list. A drawn candidate that then fails its reconstruction ends the run too. If False, a flagged list is drawn from and stays flagged, and a failed draw is repeated as long as a candidate remains, without another check of the list. Without cu_check_paths this option has no effect.
  </details>
- **`n_steps`** : `int`, mandatory
  <details><summary>Description</summary>
  Total number of simulation steps to run.
  </details>
- **`engine`** : `Literal['lammps']`, mandatory
  <details><summary>Description</summary>
  Which E/F Engine to use. Note : Only lammps is implemented.
  </details>
- **`n_sessions`** : `int`, default = `1`
  <details><summary>Description</summary>
  Number of Sessions
  </details>
- **`group_size`** : `int`, default = `-1`
  <details><summary>Description</summary>
  Number of MPI worker ranks in the group communicator (replaces old global mode). -1 means all worker ranks.
  </details>
- **`engine_use_rank_0`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Deprecated : If use mpi rank 0 or not.
  </details>
- **`verbosity`** : `int`, default = `1`
  <details><summary>Description</summary>
  Controls the level of detail in the simulation output.
  </details>
- **`seed`** : `int`, default = `0`
  <details><summary>Description</summary>
  Seed of the random number generator (event selection, choice of the atoms searched, basin exit, and the pARTn zseed of each search and refinement). 0 draws a random seed, which is written in the log so the run can be replayed. Repeating a run needs the same resolved seed, the same MPI layout (number of ranks, n_sessions, group_size) and the same commit, and rounding can still change the path. On a restart, 0 takes the saved seed and any other value replaces it. The seed has to be at most 2^32-1.
  </details>
- **`disp_thr`** : `float`, default = `0.05`
  <details><summary>Description</summary>
  Angstroms. Atoms displaced by more than this between two KMC steps are counted as moved in the output file.
  </details>
- **`refine_thr`** : `float`, default = `0.9999`
  <details><summary>Description</summary>
  Fraction of the total rate that sets which reference events are refined on the current configuration. The total counts every placement. The cut is the largest rate of a single event below this fraction of the total, or k0 if there is none. An event is refined if its rate is at least exp(-0.1 eV / kBT) times the rate of the cut. If the prefactors are equal, that is a margin of 0.1 eV in barrier. If they differ, the rate decides, and an event with a lower barrier can be left out. The others keep the barrier of the reference event, and together they can carry more than the rest of the fraction. With cu_pair_run_id, the events are instead taken by decreasing rate, counting every placement, until they carry this fraction, and the cut is the rate of the last one, with the same factor.
  </details>
- **`refine_all`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Refine every placement of every event, whatever refine_thr. Slow. It is the reference to compare a refine_thr run with.
  </details>
- **`basin`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Basin mode
  </details>
- **`recycle`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Recycle non-perturbed events from the previous KMC step instead of refining them again. Requires an [EventRecycling] section.
  </details>
- **`bias`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Enable event selection bias. Requires a [Bias] section.
  </details>
- **`max_physical_time`** : `float`, optional
  <details><summary>Description</summary>
  Maximum physical (simulated) time in ps. If set, the simulation stops once this value is reached. Defaults to None (no time limit).
  </details>

---

## `Atomicenvironment` Section (mandatory)

<details><summary>Section Overview</summary>
  Atomic environments parameters.
</details>

- **`style`** : `Literal['cna', 'graph', 'cna/graph', 'diamond/graph', 'coordination', 'coordination/graph']`, mandatory
  <details><summary>Description</summary>
  Method used to characterize and assign an ID to an atom's local atomic environment. 'coordination' classifies atoms based on nearest-neighbor count against a threshold. 'coordination/graph' first filters by coordination, then computes graph IDs for non-crystal atoms.
  </details>
- **`rnei`** : `float`, mandatory
  <details><summary>Description</summary>
  Radius cutoff (in Angstrom) for defining the first nearest neighbors of an atom. Atoms within this distance are considered direct neighbors.
  </details>
- **`rcut`** : `float`, optional
  <details><summary>Description</summary>
  Radius cutoff (in Angstrom) for defining the local atomic environment.
  </details>
- **`neighbors_add`** : `int`, default = `0`
  <details><summary>Description</summary>
  When `style` is 'cna/graph', specifies the N-th shell of neighbors whose graph IDs should also be computed.
  </details>
- **`coordination_threshold`** : `int`, optional
  <details><summary>Description</summary>
  When style is 'coordination' or 'coordination/graph', atoms with fewer neighbors (within rnei) than this value are classified as 'noncrystal'. Atoms with this many or more neighbors are classified as 'crystal'. Required when style is 'coordination' or 'coordination/graph'.
  </details>
- **`atom_coloring_mode`** : `Literal['grey', 'full']`, default = `'full'`
  <details><summary>Description</summary>
  Controls whether element types are used in environment matching. Defaults to 'full' (species-resolved). 'grey': all atoms treated identically (grey alloy approximation). 'full': element types used in graph hashing, PSR matching, and symmetry detection.
  </details>

---

## `Eventsearch` Section (mandatory)

<details><summary>Section Overview</summary>
  Event search parameters.
</details>

- **`style`** : `Literal['partn', 'dimer', 'py_artn']`, mandatory
  <details><summary>Description</summary>
  Method used to find events: 'partn', 'dimer' (requires both a [Dimer] and a [pARTn] section), or 'py_artn' (Python ARTn, using the [pARTn] parameters and [Control] seed; neigen other than 1 is logged as ignored for searches). `refine_style` chooses the refiner for every search style.
  </details>
- **`refine_style`** : `Literal['partn', 'py_artn']`, default = `'partn'`
  <details><summary>Description</summary>
  Event refiner for any search style. Defaults to 'py_artn' with a whole-defect volume, or when the active volume is enabled and the search instance requests a Kokkos GPU and can minimize under KOKKOS ([Lammps] min_style = cg with -sf kk), and to 'partn' otherwise. Both use the [pARTn] r_* parameters. Python ARTn stops at the saddle and seeds its first attempt with the refinement's seed drawn from the step's generator ([Control] seed), and each retry with the next integer. It ignores r_neigen values other than 1 and logs them.
  </details>
- **`nsearch`** : `int`, mandatory
  <details><summary>Description</summary>
  Number of event searches to perform per unique atomic environment.
  </details>
- **`search_budget`** : `Literal['legacy', 'scaled']`, default = `'legacy'`
  <details><summary>Description</summary>
  With 'legacy', draw nsearch sites per new environment. With 'scaled', keep those requests and seeds, then supplement physical defect components containing eligible new sites. Requires an enabled defect volume, C_ref and B_max.
  </details>
- **`C_ref`** : `int`, optional
  <details><summary>Description</summary>
  Reference number of defect centres for the scaled budget. For a component of C centres the target is ceil(sqrt(nsearch**2 * max(C, C_ref) / C_ref)), never below nsearch before the cap.
  </details>
- **`B_max`** : `int`, optional
  <details><summary>Description</summary>
  Cap on the scaled target per physical component. Legacy searches are always retained, even when their count exceeds this cap.
  </details>
- **`emax_event`** : `float`, default = `5.0`
  <details><summary>Description</summary>
  Maximum energy barrier (in eV) for an event to be added to the reference table.
  </details>
- **`emin_event`** : `float`, default = `0.0`
  <details><summary>Description</summary>
  Minimum energy forward and backward barrier (in eV) for an event to be added to the reference table.
  </details>
- **`backward_emin_event`** : `float`, default = `0.0`
  <details><summary>Description</summary>
  To be used with `energy_assymetry`.
  </details>
- **`energy_asymmetry`** : `int`, default = `5`
  <details><summary>Description</summary>
  Prevent highly asymmetric event to be added to the reference table.The con
  </details>
- **`self_reverse_energy_thr`** : `float`, default = `0.25`
  <details><summary>Description</summary>
  An event with the same atomic environment ID at both ends is stored as its own backward event (one row) only if its forward and backward barriers differ by less than this value (in eV). Otherwise its backward event is stored as a second row.
  </details>
- **`refined_minimum_delr_thr`** : `float`, default = `0.1`
  <details><summary>Description</summary>
  Refinement is accepted only if the central atom moves less than this distance between the current position and the refined minimum.
  </details>
- **`refined_energy_thr`** : `float`, default = `0.05`
  <details><summary>Description</summary>
  Maximumallowed difference (in eV) between a reference event's initial barrier energy and its refined barrier energy.
  </details>
- **`delr_thr`** : `float`, default = `0.5`
  <details><summary>Description</summary>
  delr threshold between one minima and the intial configuration to consider the event valid.
  </details>
- **`active_volume`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Run event searches and refinements in a sphere around the central atom. Requires `rmov` and `rbuff` unless `defect_volume_mode` overrides it.
  </details>
- **`rmov`** : `float`, optional
  <details><summary>Description</summary>
  Active volume: radius (in Angstrom) of the movable atoms around the central atom. Also the default defect volume radius, and the sphere radius for a site that is not one of a defect's centres.
  </details>
- **`rbuff`** : `float`, optional
  <details><summary>Description</summary>
  Active volume: thickness (in Angstrom) of the fixed buffer around the movable atoms. The active volume radius is `rmov + rbuff`. Only used for a per-atom active volume with `defect_volume_mode = off`.
  </details>
- **`defect_volume_mode`** : `Literal['off', 'union', 'centred', 'shaped']`, default = `'off'`
  <details><summary>Description</summary>
  Share a fixed movable set for Python ARTn or a local Dimer search and Python ARTn refinement. Use 'union' for balls around sites labelled noncrystalline before `neighbors_add`, 'centred' for a circumscribing sphere, or 'shaped' for a PCA disc or capsule. An ambiguous fit falls back to 'union'. Enabled modes override `active_volume` and require exact CPU LAMMPS EAM forces. Dimer searches require `[Dimer] local_system = True`.
  </details>
- **`defect_volume_radius`** : `float`, optional
  <details><summary>Description</summary>
  Outward offset in Angstrom from the fitted defect or sites. Defaults to `rmov`. If only this radius is given it also sets the per-atom fallback outside defect components. Launch settings remain independent.
  </details>
- **`defect_volume_margin`** : `float`, default = `4.0`
  <details><summary>Description</summary>
  Allowed excursion in Angstrom beyond the movable boundary. The retained shell extends two force cutoffs beyond this margin.
  </details>
- **`py_artn_forces`** : `Literal['full', 'av']`, optional
  <details><summary>Description</summary>
  With a whole-defect volume, 'full' keeps the selected movable set and evaluates full-cell forces. 'av' or omission selects the fixed-shell crop when useful. With a per-atom active volume, 'full' uses the full system with atoms beyond `rmov` held fixed. 'av' uses pARTn's active volume, which contains the atoms within `rmov + rbuff` and applies zero force to the buffer beyond `rmov`. When omitted (None), both use 'av' on a Kokkos GPU search instance that can minimize under KOKKOS ([Lammps] min_style = cg with -sf kk) and 'full' otherwise. 'av' needs an orthogonal cell with its edges along x, y and z in this per-atom mode.
  </details>
- **`py_artn_hold_buffer`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Whole-defect modes always hold the shell fixed. With Python ARTn on a per-atom active volume (`py_artn_forces = av`), keep the buffer (beyond `rmov`) out of the atoms the search moves, as pARTn's own buffer is with if_pos = 0. False moves it as pARTn's fix artn does: the random first Lanczos vector and the eigenvector pushes then displace buffer atoms that no force moves back, which can shift the start, saddle and minima together. Searches and refinements; no effect on the full force region.
  </details>
- **`py_artn_force_backend`** : `Literal['lammps', 'rust']`, default = `'lammps'`
  <details><summary>Description</summary>
  Where Python ARTn searches and refinements get their forces: 'lammps' (the default) or 'rust', an EAM evaluator in pyKMC (one force worker by default; the optional environment variable PYKMC_RUST_EAM_THREADS sets 1 to 1024) that must be built at install time with PYKMC_BUILD_RUST_EAM=1 (user guide, 'Python ARTn forces from Rust'). 'rust' supplies forces only to the Python ARTn stages: searches with `style = py_artn` and refinements with `refine_style = py_artn`, on the full system including the refinement's minimum energy. With `refine_style = partn`, the default, refinement stays on pARTn and LAMMPS; the default is `refine_style = py_artn` instead, so refinement gets Rust forces too, when the active volume is enabled on a Kokkos GPU search instance that can minimize under KOKKOS. The refinement's pre-relaxation, the initial minimization and event execution stay on LAMMPS. It needs `style` or `refine_style` = py_artn, `pair_style eam/alloy` with one `pair_coeff * * <file> <elements>` naming every species in alphabetical order (each type takes its element's tables and mass from the file, as LAMMPS maps them), or `pair_style eam/fs` with one species and one `pair_coeff * * <file> <element>`, a fully periodic orthorhombic cell with the potential cutoff plus 0.5 A under half its shortest edge, and one MPI rank per session. With `py_artn_forces = av` the active volume, its pre-relaxation and the refinement's minimum energy (E_init) stay on LAMMPS.
  </details>
- **`py_artn_force_predictor`** : `Literal['exact', 'reuse', 'chemgp']`, default = `'exact'`
  <details><summary>Description</summary>
  Whether Python ARTn's perpendicular relaxation may use a predicted force in place of some exact force calls: 'exact' (the default) never does; 'reuse' returns the last exact force again; 'chemgp' predicts with a Gaussian process (ChemGP) fitted to the last three exact energies and forces, and needs the ChemGP library built at install time with PYKMC_BUILD_CHEMGP=1 (user guide, 'Predicted forces in Python ARTn'). The start, the pushes, every Lanczos probe, every uphill move, the relaxations to the minima and every relaxation exit stay exact, so saddles and barriers come from exact forces; a single search may still reach another event. It needs `py_artn_force_backend = rust`; 'chemgp' is refused with `py_artn_forces = av`.
  </details>

---

## `Psr` Section (mandatory)

<details><summary>Section Overview</summary>
  Point set registration parameters.
</details>

- **`style`** : `Literal['ira']`, mandatory
  <details><summary>Description</summary>
  Method used for the point set registration (shape matching) between reference events and atomic environment of an atom having the same atomic environement ID of the event. This method is also used to find atomic environment symmetries.
  </details>
- **`matching_score_thr`** : `float`, default = `0.1`
  <details><summary>Description</summary>
  Maximum value of the registration score. Reconstruction also uses this
  threshold in angstroms for the largest per-atom minimum-image deviation.
  The recovered source must match the whole cell in atom order. The product
  check uses the neighbours with stored final positions.
  </details>

---

## `Rateconstant` Section (mandatory)

<details><summary>Section Overview</summary>
  Rate constant computation parameters.
</details>

- **`style`** : `Literal['constant', 'htst']`, mandatory
  <details><summary>Description</summary>
  Method used to compute the prefactor of the rate constant. 'constant': k = k0 exp(-dE/(kb T)). 'htst' (experimental, off unless selected): k = nu0 exp(-dE/(kb T)) with a harmonic (Vineyard) nu0 per reference event from LAMMPS dynamical_matrix (needs the PHONON package); a reference event without a nu0 uses k0. See the HTST prefactors page.
  </details>
- **`k0`** : `float`, default = `1.0`
  <details><summary>Description</summary>
  When `style` is set to **'constant'**, this value is used directly as the pre-exponential factor ($k_0$) 
  $$ k = k_{0} \exp\left(-\frac{\Delta E}{k_{b}T}\right) $$
  Under 'htst', k0 (ps^-1) is the prefactor of every reference event whose nu0 could not be computed; values above 1000 ps^-1 are refused.
  </details>
- **`T`** : `float`, default = `300`
  <details><summary>Description</summary>
  Temperature (in Kelvin) used for computing rate constants.
  </details>
- **`rmov`** : `float`, default = `8.0`
  <details><summary>Description</summary>
  'htst': radius (Angstrom) of the sphere of displaced atoms around the moving atom's saddle position. It is separate from [EventSearch] rmov: the Hessian region is the same with or without the active volume. Converge it on the events of your system before a long run.
  </details>
- **`rbuff`** : `float`, optional
  <details><summary>Description</summary>
  'htst': thickness (Angstrom) of the frozen shell kept around the displaced sphere (separate from [EventSearch] rbuff); atoms beyond are left out. Default: two force cutoffs read from LAMMPS at startup.
  </details>
- **`hessian_dir`** : `str`, optional
  <details><summary>Description</summary>
  'htst': directory for the Hessian scratch files (pykmc_htst_*, each deleted after its event). Default: the system temp directory (honours $TMPDIR). A relative path is taken from the run directory. Created if missing.
  </details>
- **`fd_step`** : `float`, default = `0.01`
  <details><summary>Description</summary>
  'htst': finite-difference displacement (Angstrom) for dynamical_matrix. Do not go below 0.01 with tabulated EAM potentials.
  </details>

---

## `Lammps` Section (optional)

<details><summary>Section Overview</summary>
  Lammps parameters.
</details>

- **`pair_style`** : `str`, mandatory
  <details><summary>Description</summary>
  Lammps pair_style command.
  </details>
- **`pair_coeff`** : `list[str]`, mandatory
  <details><summary>Description</summary>
  Lammps pair_coeff command. Several commands are written as a list, one pair_coeff command per element, in order; e.g. with pair_style = hybrid/overlay eam/alloy zbl 1.0 2.0: [* * eam/alloy ./Cu01.eam.alloy Cu, 1 1 zbl 29.0 29.0]. A value without brackets is one command, kept as written.
  </details>
- **`min_style`** : `str`, default = `'cg'`
  <details><summary>Description</summary>
  Lammps min_style command.
  </details>
- **`minimize`** : `str`, default = `'1.0e-6 1.0e-8 1000 1000'`
  <details><summary>Description</summary>
  Lammps minimize command
  </details>
- **`frz_min`** : `str`, default = `'1.0e-6 1.0e-8 10 10'`
  <details><summary>Description</summary>
  LAMMPS minimize command with frozen core. Whole-defect refinement uses guarded FIRE for this short pre-relaxation. It uses the force tolerance, iteration limit and evaluation limit, ignoring the energy tolerance.
  </details>
- **`verbosity`** : `int`, optional
  <details><summary>Description</summary>
  LAMMPS log verbosity. None inherits control.verbosity. 0 disables log file.
  </details>
- **`library`** : `str`, optional
  <details><summary>Description</summary>
  Name of the LAMMPS shared library to open, the `name` argument of `lammps(...)`: `mtpkk` opens `liblammps_mtpkk.so`. None opens the default `liblammps.so`.
  </details>
- **`cmdargs`** : `list[str]`, optional
  <details><summary>Description</summary>
  Extra LAMMPS command-line arguments for every LAMMPS instance of the run, written as on a command line and added after pyKMC's own `-screen none -log <file>`. KOKKOS arguments belong in `search_cmdargs` and `group_cmdargs`.
  </details>
- **`search_cmdargs`** : `list[str]`, optional
  <details><summary>Description</summary>
  LAMMPS arguments added after `cmdargs` on the private force instance for dimer and Python ARTn searches. Python ARTn active-volume refinement also uses this instance for pre-relaxation and saddle refinement. For KOKKOS active-volume refinement, set `min_style = cg` and include `-sf kk` in these arguments: without them a GPU input keeps the pARTn refiner, and an explicit `py_artn_forces = av` refinement is refused.
  </details>
- **`search_pair_style`** : `str`, optional
  <details><summary>Description</summary>
  Lammps pair_style command for the LAMMPS instance a `dimer` or `py_artn` search makes for its force calls, when it must differ from `pair_style`; `pair_coeff` is shared. E.g. `mtp/small pot.mtp chunksize 32768` with KOKKOS in `search_cmdargs`: `mtp/small/kk` is the fast style for a few hundred to a few thousand atoms and has no CPU version. None uses `pair_style`.
  </details>
- **`group_cmdargs`** : `list[str]`, optional
  <details><summary>Description</summary>
  LAMMPS command-line arguments added, after `cmdargs`, only for the group instance (`lammps.log.0`), which does the full-cell minimizations: the first one and those of event execution. It never runs pARTn, so KOKKOS arguments can go here, e.g. `-k on g 1 -sf kk -pk kokkos newton on neigh half`; they need `-sf kk`, `min_style = cg` (the only minimizer KOKKOS has) and, on one GPU, `[Control] group_size = 1`.
  </details>
- **`group_pair_style`** : `str`, optional
  <details><summary>Description</summary>
  Lammps pair_style command for the group instance (`lammps.log.0`, the full-cell minimizations), when it must differ from `pair_style`; `pair_coeff` is shared. E.g. `mtp/small pot.mtp chunksize 32768` with KOKKOS in `group_cmdargs`. None uses `pair_style`.
  </details>

---

## `Partn` Section (optional)

<details><summary>Section Overview</summary>
  pARTn parameters.
</details>

- **`fire_mode`** : `Literal['fire', 'fire/artn', 'next_displ']`, default = `'fire'`
  <details><summary>Description</summary>
  Native pARTn only. What drives searches and refinements. `fire` is the standard LAMMPS minimizer. `fire/artn` is pARTn's single-evaluation variant and needs a plugin that has it. `next_displ` (experimental) steps pARTn's own FIRE with LAMMPS forces. It needs movable atoms of one mass, and ignores `dmax` and `r_dmax`.
  </details>
- **`neighbor_skin`** : `float`, optional
  <details><summary>Description</summary>
  Native pARTn only. Verlet skin (Angstroms) of the LAMMPS instances. Unset keeps the engine's own value.
  </details>
- **`verbosity`** : `int`, default = `2`
  <details><summary>Description</summary>
  pARTn verbosity
  </details>
- **`delr_thr`** : `float`, default = `0.1`
  <details><summary>Description</summary>
  Threshold at which an atom is considered to have moved. This threshold affects the npart parameter in the artn.out output.
  </details>
- **`push_mode`** : `Literal['list', 'rad']`, default = `'rad'`
  <details><summary>Description</summary>
  Determines how the initial atomic displacement (push) is generated around the central atom of the currently explored environment:
  - **'list'**: The push is applied *only* to the central atom.
  - **'rad'**: The push is applied to *all atoms* within a specified radial distance (`push_dist_thr`) from the central atom.
  </details>
- **`push_dist_thr`** : `float`, default = `1.0`
  <details><summary>Description</summary>
  If `push_mode` is **'rad'**, this defines the radial cutoff (in Angstrom) from the central atom within which all atoms receive an initial displacement.
  </details>
- **`push_step_size`** : `float`, default = `0.4`
  <details><summary>Description</summary>
  Maximum size of a component in the initial displacement vector.
  </details>
- **`ninit`** : `int`, default = `2`
  <details><summary>Description</summary>
  Specify the minimal number of pushes with the initial push vector.
  </details>
- **`lanczos_min_size`** : `int`, default = `10`
  <details><summary>Description</summary>
  Enforce Lanczos to always do at least this number of iterations.
  </details>
- **`lanczos_max_size`** : `int`, default = `20`
  <details><summary>Description</summary>
  Maximum number of Lanczos iterations.
  </details>
- **`lanczos_disp`** : `float`, default = `0.0005`
  <details><summary>Description</summary>
  Scaling factor for displacement during the Lanczos algorithm
  </details>
- **`lanczos_eval_conv_thr`** : `float`, default = `0.001`
  <details><summary>Description</summary>
  Threshold for convergence of eigenvalue in Lanczos. Once convergence is reached, the Lanczos scheme exits.
  </details>
- **`eigval_thr`** : `float`, default = `-0.01`
  <details><summary>Description</summary>
  Threshold for eigenvalue, which determines when to start following the eigenvector
  </details>
- **`eigen_step_size`** : `float`, default = `0.2`
  <details><summary>Description</summary>
  The limit to the maximum size of the displacement with eigenvector.
  </details>
- **`nsmooth`** : `int`, default = `3`
  <details><summary>Description</summary>
  Number of smoothing steps from initial displacement to eigenvector.
  </details>
- **`neigen`** : `int`, default = `1`
  <details><summary>Description</summary>
  Number of pushes along the eignevector before starting a perpendicular relax.
  </details>
- **`alpha_mix_cr`** : `float`, default = `0.2`
  <details><summary>Description</summary>
  This is the mixing coefficient used to create the push vector when the system enters into a convex region, i.e. when the negative curvature is lost. 
  </details>
- **`nnewchance`** : `int`, default = `0`
  <details><summary>Description</summary>
  Number of times a research is allowed to cross a convex region (without counting the starting convex region).
  </details>
- **`nperp`** : `int`, default = `3`
  <details><summary>Description</summary>
  Control the perpendicular relaxation.
  </details>
- **`nperp_limitation`** : `list[int]`, default = `[4, 8, 12, 16, -1]`
  <details><summary>Description</summary>
  Limit of perpendicular relaxation steps for each ARTn step. More ARTn goes far from the basin more perpendicular relaxation are needed. This option allows the user to customize the number of perp relax. The value -1 means no limitation and -2 represent NULL.
  </details>
- **`forc_thr`** : `float`, default = `0.001`
  <details><summary>Description</summary>
  The configuration has converged to either a saddle point, or a minimum, when the sum of the parallel and perpendicular components of the atomic forces is lower than this value.
  </details>
- **`convergence_property`** : `Literal['maxval', 'norm']`, default = `'maxval'`
  <details><summary>Description</summary>
  Specify how to test convergence of the forces. 'maxval': the convergence will be tested by MAXVAL( ABS( force ) ); 'norm' the convergence will be tested by NORM2( force ).
  </details>
- **`nevalf_max`** : `int`, default = `9999`
  <details><summary>Description</summary>
  Stop an artn search before end when the number of force evaluations by the force engine is greater to nevalf_max
  </details>
- **`push_over`** : `float`, default = `1.0`
  <details><summary>Description</summary>
  Factor that scales the displacement vector used to push the system from the saddle point towards a local energy minimum. 
  $$ \text{displacement} = \text{push_factor} \times v_0 \times \text{eigen_step_size} \times \text{push_over} \times 0.8 $$
  </details>
- **`dmax`** : `float`, default = `6.0`
  <details><summary>Description</summary>
  dmax parameter used in fix ID all artn dmax value lammps command. should be higher than push_step_size.
  </details>
- **`fire_step_scale`** : `float`, default = `1.0`
  <details><summary>Description</summary>
  Python ARTn searches only: factor on FIRE's step per unit force (dt0^2/m) in the perpendicular relaxation and the relaxation to the minima. 1 is LAMMPS FIRE as pARTn's fix runs it; pARTn's own FIRE (next_displ) is about 52 for Fe. pARTn searches and refinements ignore it.
  </details>
- **`r_nevalf_max`** : `int`, default = `300`
  <details><summary>Description</summary>
  Stop an artn refinement before end when the number of force evaluations by the force engine is greater to nevalf_max.
  </details>
- **`r_max_attempts`** : `int`, default = `5`
  <details><summary>Description</summary>
  When adjusting the saddle energy and positions, in some rare cases partn has trouble finding the saddle point and goes back to the minium.In that case, we do another attempt with a different seed.
  </details>
- **`r_delr_sad_thr`** : `float`, default = `0.4`
  <details><summary>Description</summary>
  Acceptance threshold (in Angstrom) for a refined saddle point. A refinement run starts from the expected saddle position, and artn delr_sad measures how far the converged saddle has moved from that starting configuration. If delr_sad is strictly below this threshold (delr_sad < r_delr_sad_thr), the refined saddle stayed close to the expected saddle and is accepted; otherwise (e.g. the search fell back to the minimum), a new attempt is made, up to r_max_attempts.
  </details>
- **`r_delr_sad_max_thr`** : `float`, optional
  <details><summary>Description</summary>
  Upper bound (in Angstrom, finite) on the distance of any one atom from its starting position in a refined saddle point: a refinement is refused if one atom is this far away or farther. It applies on top of r_delr_sad_thr, which limits the norm over all atoms. Many small shifts add up in that norm, so a strained cell can need a larger r_delr_sad_thr, and this limit then still refuses a saddle with one large shift. It bounds displacements only: another saddle within both limits passes. None (default) sets no such limit. Native pARTn refinement only.
  </details>
- **`r_push_mode`** : `Literal['list', 'rad']`, default = `'list'`
  <details><summary>Description</summary>
  Determines how the initial atomic displacement (push) is generated around the central atom of the currently explored environment:
  - **'list'**: The push is applied *only* to the central atom.
  - **'rad'**: The push is applied to *all atoms* within a specified radial distance (`r_push_dist_thr`) from the central atom.
  </details>
- **`r_push_dist_thr`** : `float`, default = `1.0`
  <details><summary>Description</summary>
  If `r_push_mode` is **'rad'**, this defines the radial cutoff (in Angstrom) from the central atom within which all atoms receive an initial displacement.
  </details>
- **`r_push_step_size`** : `float`, default = `0.0001`
  <details><summary>Description</summary>
  Maximum size of a component in the initial displacement vector.
  </details>
- **`r_ninit`** : `int`, default = `0`
  <details><summary>Description</summary>
  Refinement: Specify the minimal number of pushes with the initial push vector.
  </details>
- **`r_lanczos_min_size`** : `int`, default = `20`
  <details><summary>Description</summary>
  Refinement: Enforce Lanczos to always do at least this number of iterations.
  </details>
- **`r_lanczos_max_size`** : `int`, default = `50`
  <details><summary>Description</summary>
  Refinement: Maximum number of Lanczos iterations.
  </details>
- **`r_lanczos_disp`** : `float`, default = `0.0005`
  <details><summary>Description</summary>
  Refinement: Scaling factor for displacement during the Lanczos algorithm
  </details>
- **`r_lanczos_eval_conv_thr`** : `float`, default = `0.001`
  <details><summary>Description</summary>
  Threshold for convergence of eigenvalue in Lanczos. Once convergence is reached, the Lanczos scheme exits.
  </details>
- **`r_eigval_thr`** : `float`, default = `-0.01`
  <details><summary>Description</summary>
  Refinement: threshold for eigenvalue, which determines when to start following the eigenvector
  </details>
- **`r_eigen_step_size`** : `float`, default = `0.005`
  <details><summary>Description</summary>
  Refinement: The limit to the maximum size of the displacement with eigenvector.
  </details>
- **`r_nsmooth`** : `int`, default = `0`
  <details><summary>Description</summary>
  Refinement: Number of smoothing steps from initial displacement to eigenvector.
  </details>
- **`r_neigen`** : `int`, default = `1`
  <details><summary>Description</summary>
  Refinement: Number of pushes along the eignevector before starting a perpendicular relax.
  </details>
- **`r_alpha_mix_cr`** : `float`, default = `0.2`
  <details><summary>Description</summary>
  Refinement: This is the mixing coefficient used to create the push vector when the system enters into a convex region, i.e. when the negative curvature is lost. 
  </details>
- **`r_nnewchance`** : `int`, default = `0`
  <details><summary>Description</summary>
  Refinement: Number of times a research is allowed to cross a convex region (without counting the starting convex region).
  </details>
- **`r_nperp`** : `int`, default = `3`
  <details><summary>Description</summary>
  Refinement: Control the perpendicular relaxation.
  </details>
- **`r_nperp_limitation`** : `list[int]`, default = `[100]`
  <details><summary>Description</summary>
  Refinement: Limit of perpendicular relaxation steps for each ARTn step. More ARTn goes far from the basin more perpendicular relaxation are needed. This option allows the user to customize the number of perp relax. The value -1 means no limitation and -2 represent NULL.
  </details>
- **`r_forc_thr`** : `float`, default = `0.001`
  <details><summary>Description</summary>
  Refinement: The configuration has converged to either a saddle point, or a minimum, when the sum of the parallel and perpendicular components of the atomic forces is lower than this value.
  </details>
- **`r_dmax`** : `float`, default = `1.0`
  <details><summary>Description</summary>
  Refinement: dmax parameter used in fix ID all artn dmax value lammps command. should be higher than push_step_size.
  </details>

---

## `Dimer` Section (optional)

<details><summary>Section Overview</summary>
  Dimer parameters, used when `[EventSearch] style = dimer`.

  The dimer moves the selected defect volume, a sphere of radius `rmov` when
  `[EventSearch] active_volume = True`, or the whole system. Atoms in
  `[frozen_atoms]` never move. The refiner reads the `[pARTn]` section.
</details>

- **`start`** : `Literal['local', 'region']`, default = `'local'`
  <details><summary>Description</summary>
  How the starting direction is drawn: 'local' on the movable atoms within `start_radius` of the central atom, 'region' on all movable atoms.
  </details>
- **`start_radius`** : `float`, optional
  <details><summary>Description</summary>
  Radius (in Angstrom) of the 'local' start, around the central atom. Required when `start = local`.
  </details>
- **`convergence`** : `Literal['max_component', 'norm']`, default = `'max_component'`
  <details><summary>Description</summary>
  Force measure for convergence, over the movable atoms: 'max_component', the largest absolute force component (as pARTn's `forc_thr`), or 'norm', the 3N norm of the force.
  </details>
- **`force_tolerance`** : `float`, default = `0.001`
  <details><summary>Description</summary>
  Convergence threshold (in eV/Angstrom) on that measure, for the saddle and for both minima. A saddle also needs a negative curvature, unless `seakmc_acceptance` is set.
  </details>
- **`separation`** : `float`, default = `0.005`
  <details><summary>Description</summary>
  Distance (in Angstrom) from the dimer centre to the evaluated image.
  </details>
- **`trial_step`** : `float`, default = `0.015`
  <details><summary>Description</summary>
  Trial translation step (in Angstrom). Must be smaller than `max_step`.
  </details>
- **`max_step`** : `float`, default = `0.05`
  <details><summary>Description</summary>
  Largest translation step (in Angstrom).
  </details>
- **`step_decay`** : `Literal['fixed', 'staircase', 'exponential']`, default = `'fixed'`
  <details><summary>Description</summary>
  SEAKMC DecayStyle for nonnegative curvature. Use 'fixed' for constant steps, 'staircase' to decrease them every decay_steps, or 'exponential' to decrease them at every translation.
  </details>
- **`decay_steps`** : `int`, default = `20`
  <details><summary>Description</summary>
  Translation steps per decay period.
  </details>
- **`decay_rate`** : `float`, default = `0.71`
  <details><summary>Description</summary>
  Step-size multiplier per decay period.
  </details>
- **`min_trial_step`** : `float`, default = `0.003`
  <details><summary>Description</summary>
  Trial-step floor (in Angstrom) added to the decaying trial step. The maximum-step floor has the same maximum-to-trial ratio.
  </details>
- **`perpendicular_relaxation`** : `float`, default = `0.0`
  <details><summary>Description</summary>
  SEAKMC PerpRelax4posDC. For positive curvature, multiply the trial-point force perpendicular to the dimer by this coefficient (Angstrom²/eV) and add that displacement after the secant step, capped in the full movable space.
  </details>
- **`trans_horizon`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Enable SEAKMC's translation horizon. After the dimer leaves its initial basin, it can move along the force perpendicular to its mode when rotational curvature becomes positive again.
  </details>
- **`horizon_energy`** : `float`, default = `0.1`
  <details><summary>Description</summary>
  Minimum energy above the initial state (eV) at the final rotation image for the translation horizon to activate.
  </details>
- **`seakmc_acceptance`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Accept the converged dimer centre as the saddle as SEAKMC does: no final rotation, no curvature test and no saddle order check. Use it to compare with SEAKMC; the default checks reject higher-order and unverified saddles.
  </details>
- **`order_max_iterations`** : `int`, default = `40`
  <details><summary>Description</summary>
  Iterations (one force call each) the saddle order check may take to show that the converged saddle has no second negative curvature. A saddle whose check does not settle within them is rejected as `saddle_order_unverified`. The check stops once it settles, so a larger value costs calls only where needed. Large active volumes need more: the Fe interstitial loop settles in 39 to 98 iterations, and its inputs set 150. Ignored with `seakmc_acceptance`.
  </details>
- **`measured_curvature`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Translate with the curvature measured before the last rotation of each step, as SEAKMC does, instead of the value fitted along the new direction. Use it to follow SEAKMC's search path.
  </details>
- **`negative_curvature_step`** : `float`, optional
  <details><summary>Description</summary>
  SEAKMC Stepsize4negDC. At negative curvature use this maximum step (in Angstrom) and scale the trial step in the original ratio. Omit to use the original trial and maximum steps in this stage.
  </details>
- **`dav`** : `bool`, default = `True`
  <details><summary>Description</summary>
  Dynamic active volume (SEAKMC, Liang and Xu 2023): while the dimer climbs out of the basin, its direction is weighted atom by atom towards the atoms that move most. It never adds or removes atoms, and it is separate from `[EventSearch] active_volume`.
  </details>
- **`angle_check`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Stop a dimer search whose displacement points towards a saddle already found from the same state and movable atom set.
  </details>
- **`angle_cut`** : `float`, default = `2.0`
  <details><summary>Description</summary>
  Strict angular threshold in degrees for the dimer angle check.
  </details>
- **`angle_check_steps`** : `int`, default = `50`
  <details><summary>Description</summary>
  Check the displacement on each multiple of this many translations after the initial convergence delay. The Fe loop uses 20.
  </details>
- **`dav_ras_ratio`** : `float`, optional
  <details><summary>Description</summary>
  With DAV enabled, also weight the direction by initial distance rank in the active volume (SEAKMC LOGVNRAS). The value sets the midpoint of the rank sigmoid, measured from the outermost atom toward the centre. Omit for ordinary LOGN weighting. The Fe loop benchmark uses 0.3.
  </details>
- **`reuse_neighbor_list`** : `bool`, default = `True`
  <details><summary>Description</summary>
  Reuse the LAMMPS neighbor list between dimer force evaluations. Supported for the eam/alloy, eam/fs, mtp, mtp/small and sw pair styles and their KOKKOS (/kk) variants. With another pair style the default is off, and setting `True` is an error.
  </details>
- **`local_system`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Run on movable atoms and a fixed shell extending two force cutoffs beyond the allowed excursion, cut once per search or per volume with `angle_check`. In whole-defect modes, use the shared defect surface and `defect_volume_margin`. Crossing the excursion boundary ends the search with `left_active_volume`. Search energies are relative to the starting minimum. Supported for native eam/alloy and eam/fs.
  </details>
- **`local_system_margin`** : `float`, default = `0.5`
  <details><summary>Description</summary>
  With `local_system`, how far (in Angstrom) a movable atom may move beyond the movable atoms' starting radius around the central atom before the search ends with `left_active_volume`. The local system's fixed shell is widened by the same amount. Whole-defect modes use `defect_volume_margin` even for a per-site fallback.
  </details>

---

## `Ira` Section (optional)

<details><summary>Section Overview</summary>
  IRA parameters.
</details>

- **`kmax_factor`** : `float`, default = `1.8`
  <details><summary>Description</summary>
  Multiplicative factor that needs to be larger than 1.0. Larger value increases the search space of the rotations.
  </details>
- **`sym_thr`** : `float`, default = `0.01`
  <details><summary>Description</summary>
  Threshold in terms of the Hausdorff distance. If an operation returns a distance value beyond sym_thr, then SOFI will not consider that operation as a symmetry operation.
  </details>
- **`added_copies`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Also copy each event by the symmetries SOFI finds within `[PSR] matching_score_thr`, where no copy made at `sym_thr` has both its saddle and its end within that distance. An event first found at a slightly distorted site then keeps all its directions. A loaded catalogue gets its copies again. An added copy is placed only if `[Control] refine_thr` or `refine_all` refines its event. It is refined, reconstructed on the live minimum before the draw, and dropped if that fails or if its saddle and end repeat a kept row. A stored placement of the same hop that fails its reconstruction is left out for that step without a purge. A basin whose explored states need added copies is left as an ordinary draw. `[Reconstruction] preselect_directions` leaves them out.
  </details>

---

## `Basin` Section (optional)

<details><summary>Section Overview</summary>
  Basin parameters.
</details>

- **`style`** : `Literal['global', 'global/reconstruction']`, default = `'global'`
  <details><summary>Description</summary>
  Basin style used.
  </details>
- **`energy_thr`** : `float`, default = `0.0`
  <details><summary>Description</summary>
  Energy threshold
  </details>

---

## `Experimental` Section (optional)

<details><summary>Section Overview</summary>
  Opt-in keys of experimental features. All are off unless set true, and an
  unknown key is refused. A deck that sets a key's selection without the key
  is refused when it is read. The adaptive `[EventCache]` strategies,
  `[RateConstant] style = htst`, `[Reconstruction] preselect_directions` and
  `[EventSearch] defect_volume_mode` with `search_budget` are experimental
  too: each is off unless its own selector is set, and needs no key here. A run logs every experimental feature it uses.
</details>

- **`local_basins`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Permit the local-basin keys of [Basin]: chain lookup (style = chain_detect_placeholder, chain_detect_base_style), max_states, solver, max_failed_fraction, explore_atoms, whole_defect_volume_placeholder, d_exit, one_event_placeholder and one_event_truncate_cap. Without it a [Control] basin run explores and solves as it did before local basins, except that the backward barrier is that of the event's own stored reverse. Its bisection solver draws the exit state from the flux at the exit time, with or without the key.
  </details>
- **`adaptive_basins`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Permit an adaptive [EventCache] strategy in a run with [Control] basin = True, for ordinary events and the exits of live displacement basins. Needs local_basins.
  </details>

---

## `Reconstruction` Section (mandatory)

<details><summary>Section Overview</summary>
  Reconstruction parameters.
</details>

- **`push_fraction`** : `float`, default = `0.15`
  <details><summary>Description</summary>
  Fraction used to push the system from the saddle point toward each minimum during reconstruction.
  </details>
- **`saddle_disp_thr`** : `float`, default = `0.001`
  <details><summary>Description</summary>
  Angstroms. An atom outside rcut that the refined saddle displaces from the initial minimum by more than this is kept with the event and moved to the saddle when the event is executed.
  The source check includes even atoms below this threshold. If the neighbours
  match but the exterior fails, ordinary KMC drops that active placement and
  draws again from the remaining rates. The reference, its reverse and the
  visited environment stay available. Cache withdrawal checks still apply.
  </details>
- **`preselect_directions`** (bool, default `False`)
  <details><summary>Description</summary>
  Experimental, off unless set. Refine every proposed placement, reconstruct it before sampling and use
  one rate per distinct directed path. This overrides the generic-rate
  shortcut in `Control.refine_thr`. Requires `saddle_disp_thr = 0`, a fully
  periodic orthorhombic cell and ordinary KMC without bias, recycling,
  basins or an event cache. See [directional selection](user_guide.md#directional-selection).
  </details>
- **`direction_position_thr`** (positive float, default `0.05` Å)
  <details><summary>Description</summary>
  Maximum single-atom minimum-image distance at the source and between
  corresponding sources, saddles and products. The local product check
  still uses `PSR.matching_score_thr`.
  </details>
- **`direction_energy_thr`** (positive float, default `0.005` eV)
  <details><summary>Description</summary>
  Maximum source energy mismatch and maximum difference between copies
  in either energy drop or the forward barrier.
  </details>
- **`direction_rate_rtol`** (float in [0, 1), default `0.001`)
  <details><summary>Description</summary>
  Relative tolerance on both rates and prefactors of copies of a path.
  </details>

---

## `Eventrecycling` Section (optional)

<details><summary>Section Overview</summary>
  Event recycling parameters. Required when control.recycle = True.
</details>

- **`style`** : `Literal['displacement', 'shell_displacement']`, mandatory
  <details><summary>Description</summary>
  Method used to decide which events can be recycled. 'displacement' = central atom moved less than movement_thr AND is farther than distance_thr from the executed event. 'shell_displacement' = no atom within rcut of the central atom has moved more than shell_thr since the event was refined.
  </details>
- **`movement_thr`** : `float`, default = `0.02`
  <details><summary>Description</summary>
  Angstroms. Central atoms whose displacement from pre- to post-execution is below this are considered 'unmoved'.
  </details>
- **`distance_thr`** : `float`, default = `10.0`
  <details><summary>Description</summary>
  Angstroms. Candidate events whose central atom is farther than this (PBC-aware minimum-image) from the executed event's central atom pass the distance check.
  </details>
- **`shell_thr`** : `float`, default = `0.005`
  <details><summary>Description</summary>
  Angstroms. Used by style = shell_displacement: an event can be recycled while every atom within rcut of its central atom is closer than this (PBC-aware minimum-image) to where it was when the event was refined.
  </details>

---

## `Eventcache` Section (optional)

<details><summary>Section Overview</summary>
  Event cache parameters (`pykmc.event_cache`).
</details>

- **`strategy`** : `Literal['direct', 'adaptive_check', 'adaptive_refine']`, default = `'direct'`
  <details><summary>Description</summary>
  With enabled = True, direct uses a cached saddle and barrier. Experimental adaptive_check compares fresh warm and ordinary Python ARTn refinements and keeps the ordinary result. Experimental adaptive_refine can use the fresh warm result after path and endpoint checks. It checks each entry's first hit in each orientation and samples 10% thereafter. With audit = True both adaptive strategies keep the ordinary result on every hit.
  </details>
- **`enabled`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Enable the selected strategy. With direct, store each refined event with the atoms around it, and put it into the active table with no refinement when the same reference event meets the same atoms at another site. With `[frozen_atoms]`, a hit that would move a frozen atom is refused and the event is refined.
  </details>
- **`radius`** : `float`, default = `10.0`
  <details><summary>Description</summary>
  Direct strategy only. Leave this at its default with adaptive strategies. Angstroms. The atoms within this distance of the event's centre are stored and compared. An event's own radius is raised to [AtomicEnvironment] rcut plus the distance of its centre from the move atom when that is larger, so no rcut atom is outside its sphere.
  </details>
- **`position_tol`** : `float`, default = `0.02`
  <details><summary>Description</summary>
  Angstroms. A hit pairs every stored atom with a current atom of the same species within this distance, and leaves no current atom unpaired (with lookup_centre = stored; 'mapped' lets atoms near a sphere's surface go unpaired).
  </details>
- **`centre`** : `Literal['move_atom', 'midpoint']`, default = `'move_atom'`
  <details><summary>Description</summary>
  Centre of the compared sphere: 'move_atom' = the move atom at the initial minimum; 'midpoint' = the mean, weighted by displacement, of the initial and final positions of the atoms the reference event moves, as mapped onto the site.
  </details>
- **`lookup_centre`** : `Literal['stored', 'mapped']`, default = `'stored'`
  <details><summary>Description</summary>
  Where a lookup centres the site's sphere: 'stored' = on each stored event's own centre, and every atom must pair; 'mapped' = on the site's own centre, from the reference event mapped onto it. The two centres differ a little, so an atom within position_tol, plus the distance between the two centres, plus the difference of the two radii, of its own sphere's surface may go unpaired, if the event's final positions do not move it and its saddle does not move it by more than position_tol. Centres over 0.1 A apart do not pair.
  </details>
- **`orientation`** : `Literal['same', 'any']`, default = `'same'`
  <details><summary>Description</summary>
  Copies that match: 'same' = translation and periodic wrap only; 'any' = rotated and mirrored copies as well. 'any' needs centre = move_atom and lookup_centre = stored.
  </details>
- **`audit`** : `bool`, default = `False`
  <details><summary>Description</summary>
  With either adaptive strategy, always compare both starts and keep the ordinary result. With direct, attempt a fresh refinement on each hit. Successful audits record the absolute barrier error. Failed audits increment `audit_failed`. The run still uses the cached event.
  </details>
- **`max_entries`** : `int`, default = `10000`
  <details><summary>Description</summary>
  Stored events at most; later events are not stored.
  </details>
- **`search`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Also store each event search of the step at its own move atom, under the reference row and copy it is, so the refinement of that row at that atom in the same step is a hit: the search's saddle and barrier are used as they are. Needs [EventSearch] style = py_artn and refine_style = py_artn with [pARTn] forc_thr <= r_forc_thr, so the search is converged as a refinement would be. With the active volume on, only a search centred on its move atom is stored: another search moved other atoms than the refinement of that atom would.
  </details>
- **`reverse`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Also store the reverse of each executed event, at the state it leads to: the same saddle, and the forward barrier less the energy difference of the two minima. Only an event refined in the step it is executed in gives one, unless `reverse_from_hits` is set. The step's `reverse_not_stored_hit`, `reverse_not_stored_recycled` and `reverse_not_stored_unrefined` count refused cache hits (C), recycled refinements (RT) and unrefined rows (F), respectively. With the active volume on, the barrier is an active-volume one and the energy difference a full-system one, so the stored barrier is off by the difference of the active volume's error on the two barriers. No bound on it is known: on Fe with two vacancies and `py_artn_forces = av` it measured 2.84 to 2.87 meV, over the 2.5 meV audit tolerance of the examples ratchet (a test tolerance, not a pyKMC setting). `audit` reports the error of each successfully audited hit.
  </details>
- **`reverse_from_hits`** : `bool`, default = `False`
  <details><summary>Description</summary>
  With `reverse`: an executed event that was itself a cache hit gives a reverse too. Its barrier is the cached barrier less the energy difference of the two minima, so the error of the hit goes into it. No effect without `reverse`.
  </details>

---

## `Inactive_atoms` Section (optional)

<details><summary>Section Overview</summary>
  Selects atoms by type, index, or geometric region (union semantics).

  Used for ``inactive_atoms`` and ``frozen_atoms`` config sections.
  The selection itself is done by :class:`pykmc.region.Region`.
</details>

- **`region_type`** : `Literal['sphere', 'shell', 'box', 'plane']`, optional
  <details><summary>Description</summary>
  Shape of the geometric region.
  </details>
- **`center`** : `list[float]`, optional
  <details><summary>Description</summary>
  Fixed center [x, y, z] for sphere or shell regions. Mutually exclusive with center_atom.
  </details>
- **`center_atom`** : `int`, optional
  <details><summary>Description</summary>
  0-based index of the atom used as center for sphere or shell regions; the region follows that atom. Mutually exclusive with center.
  </details>
- **`radius`** : `float`, optional
  <details><summary>Description</summary>
  Outer radius for sphere or shell regions.
  </details>
- **`inner_radius`** : `float`, optional
  <details><summary>Description</summary>
  Inner (hollow) radius for shell regions.
  </details>
- **`lo`** : `list[float]`, optional
  <details><summary>Description</summary>
  Lower corner [xlo, ylo, zlo] for box regions.
  </details>
- **`hi`** : `list[float]`, optional
  <details><summary>Description</summary>
  Upper corner [xhi, yhi, zhi] for box regions.
  </details>
- **`normal`** : `Literal['x', 'y', 'z']`, optional
  <details><summary>Description</summary>
  Axis normal to the cutting plane.
  </details>
- **`threshold`** : `float`, optional
  <details><summary>Description</summary>
  Position along the normal axis defining the plane.
  </details>
- **`side`** : `Literal['inside', 'outside', 'above', 'below']`, default = `'inside'`
  <details><summary>Description</summary>
  Membership side: 'inside'/'outside' for sphere/shell/box, 'above'/'below' for plane.
  </details>
- **`types`** : `list[str]`, default = `PydanticUndefined`
  <details><summary>Description</summary>
  Chemical symbols of atom types to select (e.g. ['Fe', 'O']).
  </details>
- **`indices`** : `list[int]`, default = `PydanticUndefined`
  <details><summary>Description</summary>
  0-based atom indices to select.
  </details>

---

## `Frozen_atoms` Section (optional)

<details><summary>Section Overview</summary>
  Selects atoms by type, index, or geometric region (union semantics).

  Used for ``inactive_atoms`` and ``frozen_atoms`` config sections.
  The selection itself is done by :class:`pykmc.region.Region`.
</details>

- **`region_type`** : `Literal['sphere', 'shell', 'box', 'plane']`, optional
  <details><summary>Description</summary>
  Shape of the geometric region.
  </details>
- **`center`** : `list[float]`, optional
  <details><summary>Description</summary>
  Fixed center [x, y, z] for sphere or shell regions. Mutually exclusive with center_atom.
  </details>
- **`center_atom`** : `int`, optional
  <details><summary>Description</summary>
  0-based index of the atom used as center for sphere or shell regions; the region follows that atom. Mutually exclusive with center.
  </details>
- **`radius`** : `float`, optional
  <details><summary>Description</summary>
  Outer radius for sphere or shell regions.
  </details>
- **`inner_radius`** : `float`, optional
  <details><summary>Description</summary>
  Inner (hollow) radius for shell regions.
  </details>
- **`lo`** : `list[float]`, optional
  <details><summary>Description</summary>
  Lower corner [xlo, ylo, zlo] for box regions.
  </details>
- **`hi`** : `list[float]`, optional
  <details><summary>Description</summary>
  Upper corner [xhi, yhi, zhi] for box regions.
  </details>
- **`normal`** : `Literal['x', 'y', 'z']`, optional
  <details><summary>Description</summary>
  Axis normal to the cutting plane.
  </details>
- **`threshold`** : `float`, optional
  <details><summary>Description</summary>
  Position along the normal axis defining the plane.
  </details>
- **`side`** : `Literal['inside', 'outside', 'above', 'below']`, default = `'inside'`
  <details><summary>Description</summary>
  Membership side: 'inside'/'outside' for sphere/shell/box, 'above'/'below' for plane.
  </details>
- **`types`** : `list[str]`, default = `PydanticUndefined`
  <details><summary>Description</summary>
  Chemical symbols of atom types to select (e.g. ['Fe', 'O']).
  </details>
- **`indices`** : `list[int]`, default = `PydanticUndefined`
  <details><summary>Description</summary>
  0-based atom indices to select.
  </details>

---

## `Bias` Section (optional)

<details><summary>Section Overview</summary>
  Event selection bias parameters.
</details>

- **`style`** : `Literal['direction', 'point', 'topo']`, mandatory
  <details><summary>Description</summary>
  Bias style: 'direction' (DirectionBias), 'point' (PointBias), or 'topo' (TopoBias).
  </details>
- **`mode`** : `Literal['filter', 'boost']`, default = `'filter'`
  <details><summary>Description</summary>
  Selection mode. 'filter': rejection-loop removes non-accepted events. 'boost': multiplies desired event rates by a dynamic factor so they fire with probability bias_weight, without blocking other events.
  </details>
- **`bias_weight`** : `float`, default = `0.5`
  <details><summary>Description</summary>
  Target probability in (0, 1) that a desired event is selected at each step. Only used in boost mode.
  </details>
- **`pass_unlisted`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Whether atoms not in atom_indices pass through the bias predicate unchanged. False (default): non-listed atoms are rejected/undesired. True: non-listed atoms always pass; only valid in filter mode.
  </details>
- **`require_center`** : `bool`, default = `False`
  <details><summary>Description</summary>
  Whether only the central atom of an event is tested against the bias predicate. False (default): the predicate is satisfied by any atom of atom_indices found in the event neighbourhood. Only meaningful when atom_indices is set.
  </details>
- **`thr_boost`** : `float`, optional
  <details><summary>Description</summary>
  Barrier cutoff in eV above which a desired event is excluded from the boost, keeping its unmodified rate. None (default) disables the cutoff. Only used in boost mode.
  </details>
- **`direction`** : `list[float]`, optional
  <details><summary>Description</summary>
  Direction vector [x, y, z] for 'direction' bias.
  </details>
- **`target_point`** : `list[float]`, optional
  <details><summary>Description</summary>
  Target point [x, y, z] for 'point' bias.
  </details>
- **`atom_indices`** : `list[int]`, optional
  <details><summary>Description</summary>
  Global atom indices to bias. None means all atoms.
  </details>
- **`threshold`** : `float`, default = `0.0`
  <details><summary>Description</summary>
  Minimum projection onto the bias direction for acceptance.
  </details>
- **`atom_source_idx`** : `int`, optional
  <details><summary>Description</summary>
  Atom index for 'topo' bias. The topology ID of this atom at initialisation is used as the source topology for the remainder of the simulation.
  </details>
- **`atom_target_idx`** : `int`, optional
  <details><summary>Description</summary>
  Atom index for 'topo' bias (two-index mode). The topology ID of this atom at initialisation is used as the target topology. When absent, direction mode is active and a direction vector must be provided.
  </details>

---
