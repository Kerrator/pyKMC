# User Guide 

pyKMC is an on-the-fly kinetic Monte Carlo (KMC) program.

At each step, if a new atomic environment is encountered, pyKMC performs event searches and adds the resulting generic events to a reference event table.
When a previously visited environment is found again, pyKMC refines the stored reference events to account for elastic deformations, and builds an active event table specific to the current state.

An event is then selected from this active table based on the chosen KMC algorithm and applied to the system, advancing the simulation.

To start a simulation, pyKMC requires a configuration file in the INI format. This file contains general simulation parameters, as well as tool-specific settings needed to run the different stages of the simulation workflow. 

## Control 

The first section of the INI configuration file, called [Control], defines general simulation parameters.
You must provide an initial atomic configuration file, readable by ase.io.read, which includes atomic positions, cell parameters, and periodic boundary conditions (PBC). For example, if using an XYZ file, it should look like:

```bash 
2047
Lattice="28.16 0.0 0.0 0.0 28.16 0.0 0.0 0.0 28.16" pbc="T T T"
Ni       0.00000000       0.00000000       0.00000000       
Ni       0.00000000       1.76000000       1.76000000       
... 
``` 
The path to this file should be provided using the `initial_config` key. 
You must also specify : 
- the number of KMC steps to run with `n_steps`
- the simulation engine to use to compute energy, forces and perform event searches/refinements (e.g., lammps) with the `engine` key

A minimal example of a `[Control]` section would be:
```INI 
[Control] 
initial_config = myconfig.xyz 
n_steps = 100 
engine = lammps
``` 
Additional options in this section allow you to customize output filenames (see the full parameter documentation).
pyKMC also saves the reference event table and the list of visited environments as .pickle files. To reuse them in a new simulation, simply provide their paths:

```INI 
reference_table = my_reference_table.pickle 
visited_environments = my_visited_environments_list.pickle
```  
Alternatively, you may provide only a list of visited environments if you wish to exclude certain environments from being explored.

## Engine 

The INI configuration file must also include a section specific to the engine you selected in the `[Control]` section.
For example, if you set `engine = lammps`, your file should include a `[Lammps]` section.

### Lammps 

When using LAMMPS, you need to specify the potential parameters.
Currently, only pair potentials are supported. You must provide the `pair_style` and `pair_coeff` keys

Additionally, you can change default parameters used during system minimization (see the full parameter documentation). 

A minimal `[Lammps]` section might look like:
```INI 
[Lammps]
pair_style = eam/alloy 
pair_coeff = * * my_file.eam Ni 
``` 

`pair_coeff` can also be a list in square brackets, with elements separated by commas: pyKMC sends one
`pair_coeff` command per element, in order. Hybrid styles need this, since LAMMPS loads them with several
`pair_coeff` lines, each naming its sub-style. `pair_style` is written as in a LAMMPS input.
```INI
[Lammps]
pair_style = hybrid/overlay eam/alloy zbl 1.0 2.0
pair_coeff = [* * eam/alloy my_file.eam Ni, 1 1 zbl 28.0 28.0]
```
sends
```
pair_style hybrid/overlay eam/alloy zbl 1.0 2.0
pair_coeff * * eam/alloy my_file.eam Ni
pair_coeff 1 1 zbl 28.0 28.0
```
A value without brackets is one `pair_coeff` command, sent as written.

#### Another LAMMPS library, and searches and minimizations on a GPU

Six optional keys choose how LAMMPS is opened. With all of them unset pyKMC opens the default library as before.

- `library` : the LAMMPS shared library to open. `library = mtpkk` opens `liblammps_mtpkk.so`, which must be on
  the library path (`LD_LIBRARY_PATH`).
- `cmdargs` : extra LAMMPS command-line arguments for every LAMMPS instance of the run.
- `search_cmdargs` : arguments added only for the instance a `dimer` or `py_artn` search makes for its force calls.
- `search_pair_style` : the `pair_style` of that instance, when it must differ from `pair_style`.
- `group_cmdargs` : arguments added only for the group instance (`lammps.log.0`), which does the full-cell
  minimizations: the first one and those of event execution.
- `group_pair_style` : the `pair_style` of that instance, when it must differ from `pair_style`.

For example, these settings in a Python ARTn input run the search force calls, active-volume refinement and
full-cell minimizations on one GPU. The Python ARTn search uses its default full cell.

```INI
[Control]
group_size = 1

[EventSearch]
active_volume = True
rmov = 6.0
rbuff = 5.7
style = py_artn
nsearch = 2

[Lammps]
pair_style = mtp ./Zr.mtp chunksize 32768
pair_coeff = * *
min_style = cg
library = mtpkk
search_cmdargs = -k on g 1 -sf kk -pk kokkos newton on neigh half
search_pair_style = mtp/small ./Zr.mtp chunksize 32768
group_cmdargs = -k on g 1 -sf kk -pk kokkos newton on neigh half
group_pair_style = mtp/small ./Zr.mtp chunksize 32768
```
- Put KOKKOS arguments in `search_cmdargs` and `group_cmdargs`. Workers that run pARTn searches or refinements
  use the CPU because pARTn requires the FIRE minimizer. With the active volume enabled, a search instance
  that requests a KOKKOS GPU also pre-relaxes and refines the saddle by default. Use `-sf kk` in
  `search_cmdargs` and `min_style = cg`, including when the group instance uses the CPU.
- The group instance never runs pARTn, so `group_cmdargs` also works with `style = partn`. With KOKKOS on it
  needs `-sf kk` and `min_style = cg` (KOKKOS has no other minimizer). Set `group_size = 1` on one GPU: with more
  ranks they share the card, which works but is slower. Give `search_cmdargs` and `group_cmdargs` the same
  `-k on ...` arguments: KOKKOS starts once per process.
- `-sf kk` turns an instance's pair style into its `/kk` variant. Without `search_pair_style` or
  `group_pair_style` that is `pair_style`, so one line must be valid for both: `mtp/kk` needs the `chunksize`
  argument and the CPU `mtp` accepts it. `mtp/small/kk`, the style for a few hundred to a few thousand atoms, has
  no CPU version, which is what the two keys are for. `pair_coeff` is shared.
- LAMMPS has no type labels with KOKKOS on, so pyKMC does not send its `labelmap` command to such an instance
  and `pair_coeff` cannot use type labels there.
- When the GPU pays. The card serves one process at a time, so every worker opens the same GPU and a force call
  takes about N times longer with N workers searching at once: the GPU gives a fixed number of calls per second
  however many workers share it. Measured with a level-28 Zr MTP on an RTX 3090 against one Zen 2 core, per call:

  | atoms | CPU `mtp` | `mtp/kk` | `mtp/small/kk` | `mtp/kk`, 6 workers | `mtp/small/kk`, 6 workers |
  |---:|---:|---:|---:|---:|---:|
  | 448 | 136 ms | 76 ms | 8 ms | 437 ms | 45 ms |
  | 1,440 | 432 ms | 79 ms | 17 ms | 449 ms | 96 ms |

  `mtp/kk` costs about 75 ms per chunk of atoms whatever the chunk holds, so on an active volume of a few hundred
  atoms it is slower than the CPU as soon as two workers share the card; use `mtp/small/kk` there.
- The group instance has the card to itself: pyKMC never runs a full-cell minimization while workers search.
  On the same machine one minimization of a 1,441-atom Zr cell (61 iterations) takes 44 s on a core, 12.5 s with
  `mtp/kk` and 2.5 s with `mtp/small/kk`, and ends at the same minimum.

## Atomic Environment 

During the simulation, at each step, pyKMC assigns an atomic environment ID to every atom in the system.
This ID serves as a unique fingerprint of the atom’s local environment, allowing pyKMC to identify recurring configurations.

Each reference event is also tagged with an environment ID, corresponding to the initial local configuration of the event’s central atom—the atom that moves the most during the transition. For events, IDs are always computed using the graph style (see below).

To determine whether a stored reference event can be reused, pyKMC compares the event's environment ID with those computed in the current system.

Different ID generation strategies (called styles) are available to define atomic environments. 

To define parameters related to the generation of those IDs, the INI configuration file should contain an `[AtomicEnvironment]` section. 

The two main parameters are specified by the `rnei` and `rcut` keys. `rnei` defines the first nearest neighbors of an atom. Atoms within this distance are considered direct neighbors. `rcut`defines the atomic environment sphere, atoms in this sphere are part of the local atomic environment. 

You can select the method (or style) used to assign an atomic environment ID to each atom.
The available styles are:
- cna : 
In this mode, pyKMC counts the number of neighbors around each atom and checks whether it matches a typical crystalline coordination number (6, 8, or 12).
    - if the atom has one of these neighbor counts, it is labeled "crystal".
    - Otherwise, it is labeled "noncrystal".
<div style="display: flex; align-items: center; justify-content: center; gap: 20px;">
  <img src="images/atomic_env_base.png" width="220" />
  <div style="text-align: center; font-weight: bold;">
    Using style=cna gives: 
  </div>
  <img src="images/atomic_env_cna.png" width="300" />
</div>

- graph : 
In this style, pyKMC constructs a graph from each atom's environment using pyNauty. 
A unique, canonical certificate (a binary) is then computed using pyNauty, serving as the atom’s environment ID.
<div style="display: flex; align-items: center; justify-content: center; gap: 20px;">
  <img src="images/atomic_env_base.png" width="220" />
  <div style="text-align: center; font-weight: bold;">
    Using style=graph gives: 
  </div>
  <img src="images/atomic_env_graph.png" width="300" />
</div>

- cna/graph : 
In large systems, many atoms are in a perfect crystalline environment. Computing graph-based IDs for all of them is inefficient.
This hybrid mode provides a compromise: 
    - First, a CNA classification is performed. 
    - If an atom is labeled "crystal", it keeps this simple ID. 
    - If it is labeled "noncrystal", a graph-based ID is computed. 
<div style="display: flex; align-items: center; justify-content: center; gap: 20px;">
  <img src="images/atomic_env_base.png" width="220" />
  <div style="text-align: center; font-weight: bold;">
    Using style=cna/graph gives: 
  </div>
  <img src="images/atomic_env_cnagraph.png" width="300" />
</div>

When searching for an event around a "noncrystal" atom, it may happen that another atom ends up being the one that moves the most. In this case, the resulting event will be tagged with the graph ID of that other atom.
If this ID corresponds to a "crystal" atom in the current system, that event will never be selected. 

To avoid this issue, you can instruct pyKMC to expand the graph style to the nth neighbors of the "noncrystal" atom using the `neighbors_add` key. 

For example, when looking at a vacancy with `neighbors_add = 1` it gives: 

<div style="text-align: center;">
<img src="images/atomic_env_radd.png" width="400" />
</div>

Finally, the `[AtomicEnvironment]` section of the INI configuration file will look like this : 
```INI 
[AtomicEnvironment] 
style = cna/graph
rnei = 3.0 
rcut = 6.5 
neighbors_add = 1 
``` 
## Event Search 

The `[EventSearch]` section lets you define:
- the algorithm used to search for new events,
- the criteria used to keep or discard events in the reference event table,
- if a refinement is successful.

This section requires two mandatory keys:
- `style` : the algorithm used to perform event searches: `partn`, `dimer` (see [Dimer](#dimer) below) or `py_artn`
  (see [Python ARTn in pyKMC](#python-artn-in-pykmc) below).
- `nsearch` : number of event searches to perform per atomic environment.

A minimal `[EventSearch]` section looks like:
```INI 
[EventSearch] 
style = partn 
nsearch = 50 
``` 

When an event is found, it is characterized by two energy barriers, a forward energy barrier $dE_{forward}$ and an inverse energy barrier $dE_{backward}$ : 
<div style="text-align: center;">
  <img src="images/pesevent.png" width="400" />
  <div style="font-size: 0.9em; color: gray; margin-top: 5px;">
    Potential energy surface
  </div>
</div>

The event is added to the reference table only if it satisfies all the following conditions:

- $dE_{forward}$ < `emax_event` 
- $dE_{forward}$ > `emin_event` 
- $dE_{backward}$ > `emin_event` 
- it is not highly asymmetric: the event is rejected if both $dE_{forward}$ > `energy_asymmetry` x `backward_emin_event` and $dE_{backward}$ < `backward_emin_event`. 

An event whose initial and final atomic environments have the same ID is stored as its own backward event when its two barriers differ by less than `self_reverse_energy_thr` (default 0.25 eV). Otherwise its backward event is stored as a second reference event.

Once a reference event is reused, it is refined to adapt to the current atomic configuration. The refinement is considered successful if:
- The central atom moves less than `refined_minimum_delr_thr` between the current position and the refined minimum.
- The difference in energy barriers between the generic and refined events is less than `refined_energy_thr`.
These thresholds ensure that the refined event remains consistent with the original.
Each refinement whose barrier differs from the reference one by more than `refined_energy_thr`, or that gives up
because its refined saddle moved `r_delr_sad_thr` or more (in `[pARTn]`), is written to the log with its reference
event and the size of the difference.

Each event search is also recorded in the info file (`pykmc.info`), under `reference_event_searches` at the end of
its step, in search order. A record holds the central atom and what the search reported: the backend (`dimer` or
`partn`), its seed, the failure reason of a failed search, the energies of the initial minimum, the saddle and the
final minimum (eV), the force calls up to the saddle (or the failure) and after it, the curvature at the saddle
(eV/Å²), and the unstable mode at the saddle, a unit vector pointing from the initial minimum to the saddle,
written as one row `[atom, x, y, z]` per atom whose vector is at least 1 % of the longest one. The other atoms are
left out and the rows are not rescaled. In 6,295 records of saved runs the rows held at least 98.6 % of the squared
mode, but the rule sets no such limit. A left-out atom can still move a little, and the full vector cannot be rebuilt
from the file. A successful search has no failure reason.
With `verbosity = 2` the log also has one line per search, with the mode's largest atoms, at most three; with
`verbosity = 0` no record is written. pARTn reports the seed of the search (drawn from the step's generator), and as curvature and mode
its last Lanczos eigenvalue and vector, not recomputed at the converged saddle. The number of rows depends on how
far the event spreads, not on the number of movable atoms: usually tens to a few hundred, about 50 bytes each. A mode
that spreads over the cell, as for a dislocation loop with every atom movable, can still have a thousand rows or more.
These records are not read back by pyKMC: the reference table and restart files do not change.

For large systems, event searches and refinements can be performed in an active volume around the central atom instead of the full system, by setting `active_volume = True` together with `rmov` (radius of the movable atoms) and `rbuff` (thickness of the fixed buffer around them):
```INI
[EventSearch]
style = partn
nsearch = 50
active_volume = True
rmov = 15
rbuff = 6
```
When `active_volume = True`, `rmov` and `rbuff` are required and `rmov + rbuff` must be larger than `rcut`. With `active_volume = False` (default) and `defect_volume_mode = off`, `rmov` and `rbuff` are ignored. A whole-defect mode still reads `rmov`. See [Active volumes](active_volumes.md) for details.

With `defect_volume_mode` on (experimental), other rules replace the ones on this page for the movable atoms, the force region, the default refiner, the pre-relaxation of a refinement and the dimer's margin and angle check: see [Whole-defect volumes](active_volumes.md#whole-defect-volumes-with-python-artn-or-dimer).

To further control the behavior of the selected event search algorithm (style), you must define a separate section matching the algorithm name. For instance, if you choose `style = partn` you must also include a `[pARTn]` section in your INI file to configure specific parameters for the pARTn method. 

### pARTn 

All other parameters have default values (see the full parameter documentation), but depending on your system, you may need to adjust some of them for optimal performance.
Parameters related to refinements are prefixed with r_

A minimal `[pARTn]` section will look like this : 
```INI 
[pARTn] 
delr_thr = 0.1
r_eigval_thr = -0.02
```

For a detailed explanation of the pARTn algorithm and its parameters, please refer to the official pARTn documentation.

### Dimer

With `style = dimer`, pyKMC finds new events with the dimer method (ported from SEAKMC, Liang and Xu 2023).
A dimer run needs both a `[Dimer]` section for the search and a `[pARTn]` section for the refiner's `r_`
parameters. See [Refinement with Python ARTn](#refinement-with-python-artn).

Each search starts from a random direction, drawn from a seed. With `seed` set in `[Control]`, the run draws
the same seeds in the same order whatever the number of LAMMPS instances.

The atoms a dimer search may move follow the active volume setting: with `[EventSearch] active_volume = True`,
the atoms within `rmov` of the central atom move; otherwise every atom moves. Atoms in `[frozen_atoms]` never move.
The dimer keeps the whole system's coordinates, with the other atoms held fixed. By default its force
calculation also uses the full cell. On a large cell with every atom movable, the dimer can follow the
cell's soft long-wavelength modes instead of a local event, so the active volume is recommended there.

A minimal `[Dimer]` section looks like:
```INI
[Dimer]
start = local
start_radius = 3.0
```

- `start` : `local` (default) draws the starting direction on the movable atoms within `start_radius` (in Å) of the
  central atom; `region` draws it on all movable atoms. `start_radius` is required with `local`.
- `convergence` and `force_tolerance` : the search has converged when the largest force component
  (`max_component`, the default, as pARTn's `forc_thr`) or the 3N force norm (`norm`) is below `force_tolerance`
  (default 1e-3 eV/Å), and the curvature at the saddle is negative.
- `separation`, `trial_step` and `max_step` : the dimer's half-length and its two translation step sizes, in Å
  (defaults 0.005, 0.015 and 0.05).
- Use `step_decay = staircase` or `exponential` to reduce the translation steps at nonnegative
  curvature. The staircase changes every `decay_steps` translations. The exponential schedule
  changes at every translation. Each period multiplies the original steps by `decay_rate`.
  Both schedules add `min_trial_step` to the decayed trial step and add a proportional
  floor to the maximum step. The default schedule is `fixed`.
- Set `perpendicular_relaxation = 0.04` for the MCM2011 loop's positive-curvature rule.
  It adds the perpendicular trial-point force times this coefficient (Å²/eV) after
  the secant step, limiting its total displacement to the current maximum step. Zero disables it.
- Set `trans_horizon = True` to use SEAKMC's translation horizon on later positive-curvature
  stretches. Once a translation has used negative rotational curvature, the horizon activates
  when the previous line-search curvature is below −0.01 eV/Å², the current rotational
  curvature exceeds 0.01 eV/Å², and the last rotation image exceeds the starting energy by
  more than `horizon_energy` (default 0.1 eV). The centre uses the preceding horizon flag
  and the trial point uses the new flag. While active at positive curvature, the dimer
  translates along the part of the physical force perpendicular to its mode. The separate
  `perpendicular_relaxation` correction resumes when the horizon turns off.
- Set `seakmc_acceptance = True` to accept the converged centre as SEAKMC does. The final
  rotation, the negative-curvature test and the saddle order check are skipped, so the saddle
  keeps the direction and curvature of the last translation step and costs no extra force
  calls. Barrier, displacement and endpoint tests still apply where the caller makes them.
- Set `order_max_iterations` to give the saddle order check more iterations (one force
  call each). A centre whose second-lowest curvature does not settle within them is
  rejected as `saddle_order_unverified`. The default, 40, is too few on large active
  volumes: on the Fe interstitial loop the check settles in 39 to 98 iterations, so loop
  inputs set `order_max_iterations = 150`. The check stops once it settles, so the larger
  value costs calls only on saddles that need them, and it keeps the guarantee that every
  accepted saddle is first-order, which `seakmc_acceptance` gives up.
- Set `measured_curvature = True` to translate with the curvature measured before each
  step's last rotation, as SEAKMC does, instead of the value fitted along the new direction.
  Where the two differ in sign a different step rule applies, so set it, with
  `seakmc_acceptance`, to follow SEAKMC's search path.
- Use `negative_curvature_step = 0.025` for the Ackland loop's negative-curvature rule.
  This sets the maximum step in Å and scales the trial step by the same factor.
  Omit it for the original fixed negative-curvature step sizes.
- `dav` : SEAKMC's dynamic active volume (Liang and Xu 2023), on by default. While the dimer climbs out of the
  basin, its direction is weighted atom by atom towards the atoms that move most. The weights come from the movable
  atoms only; DAV never adds or removes atoms and is separate from `[EventSearch] active_volume`.
- Set `angle_check = True` to abandon repeated search directions in one active volume. Every
  `angle_check_steps` translations (default 50, Fe loop 20), the search compares each sampled
  displacement from the initial minimum to earlier saddle displacements. A signed angle strictly
  below `angle_cut` (default 2 degrees) stops the search with `known_saddle`. Opposite directions
  have an angle of 180 degrees. The initial convergence delay also applies.
  Requests from one state with the same movable atoms run in seed-request order on one worker;
  separate volumes can run concurrently. A different local push centre can share the same volume.
  A new KMC search batch starts with empty history. A first-order saddle with two relaxed endpoints
  enters the history before event-table filtering, including a disconnected endpoint pair.
  Two candidates within 0.1 eV in barrier and 0.1 Å in every displacement component contribute one
  history entry. These are SEAKMC's default within-volume tolerances. SEAKMC can apply additional
  catalogue screening from its input. The ordinary pyKMC event table still evaluates every result.
- Set `dav_ras_ratio = 0.3` to use the Fe-loop benchmark's LOGVNRAS weighting. Each movable
  atom receives the smaller of its mode-amplitude weight and a sigmoid of its initial distance
  rank. The ratio gives the midpoint from the outermost atom toward the centre. Leaving it
  unset gives LOGN. The rank weight is one for fewer than 41 movable atoms.
  For an atom-centred search, positions relative to the central atom are wrapped to the minimum
  image, rounded to 0.3 Å bins and sorted by squared bin distance, then by x, y and z.
  For an imported merged SEAKMC volume, pass its saved active-atom ranks to the dimer core.
  SEAKMC forms the union of the constituent volumes and orders their atoms about the final
  constituent defect in its traversal. This order applies to every starting direction.
- `reuse_neighbor_list` : reuse LAMMPS neighbor lists between dimer force evaluations, on by default
  with the `eam/alloy`, `eam/fs`, `mtp`, `mtp/small` or `sw` pair style (and their KOKKOS `/kk` variants). Each
  search starts with a fresh list.
  LAMMPS checks subsequent displacements against its neighbor skin. The option applies only to the
  dimer worker's private LAMMPS instance. With another pair style the default is off, and
  `reuse_neighbor_list = True` is an error.
- Set `local_system = True` to run each dimer search on a local system instead of the full cell,
  with native `eam/alloy` or `eam/fs`. The worker cuts the movable atoms and a fixed shell around
  them out of the cell: the shell reaches two force cutoffs plus `local_system_margin` (default
  0.5 Å) beyond the movable atom farthest from the central atom. The force cutoff is read once per
  worker. The cut is made once per search, or once per volume with `angle_check`, and the result
  is written back into the full cell once, at the end; no full-cell LAMMPS instance is built. A
  search in which a movable atom moves more than the margin beyond that farthest starting radius
  ends with the failure reason `left_active_volume`, recorded in the search details; there is no
  fall-back to the full cell. If the shell reaches every atom, the local system is the whole cell
  and no search ends that way. With the key on, the search energies stored in the search details
  are relative to the starting minimum (0 there), not full-cell totals; barriers are unchanged.
  The option defaults to `False` and can be combined with `reuse_neighbor_list = True`. It replaces
  `eam_force_crop`, which is refused.

Each dimer search runs on one LAMMPS instance of its own, on the first rank of its session. A session with several
ranks therefore gets no speed-up on dimer force calls: its other ranks wait while the search runs. Use more
sessions with fewer ranks each instead.

### Python ARTn in pyKMC

With `style = py_artn`, new events are found by Python ARTn, pyKMC's Python port of pARTn v1.1.0 (Poberznik et al.
2024). The search reads its parameters from the `[pARTn]` section. Each search counts every force call and runs on a private LAMMPS instance using all ranks
of its worker. As for the dimer, the movable atoms are those within `rmov` of the central atom with the active
volume on and all atoms otherwise, excluding `[frozen_atoms]` in both cases. For `eam/alloy`, `eam/fs`, `mtp`,
`mtp/small` and `sw`, every worker reuses neighbor lists between force calls, as the dimer does by default. The input file cannot
change this.

Each search gets a task seed drawn from the step's generator, which `seed` in `[Control]` starts, as pARTn and dimer
searches do, so a run with the same seed draws the same search seeds whatever the number of LAMMPS instances.

On leaving the basin, the first `nsmooth` pushes blend the last basin push into the first uphill eigenvector.
With `nsmooth = 0` the pushes follow the eigenvector from the start. The core builds a sequence of perpendicular
FIRE step limits from `nperp` and `nperp_limitation`. Each relaxation out of the basin uses the next limit, and
the last limit repeats once the sequence runs out. A limit of `-1` leaves the step count uncapped.
If the lowest eigenvalue becomes positive after leaving the basin, `nnewchance` allows that many new attempts
with the initial push mixed with a random direction. The log names, once, each `[pARTn]` setting that the Python ARTn
search ignores.

`fire_step_scale` in `[pARTn]` multiplies the step per unit force of the search's FIRE relaxations (perpendicular
and to the minima). The default, 1, is LAMMPS FIRE as pARTn's `fix artn` runs it; pARTn's own FIRE takes a step about
52 times longer for Fe. Longer steps need fewer force calls. On 320 Fe vacancy searches (FeP_mm, active volume
10.7/14.2 Å, buffer held as below), `fire_step_scale = 50` took 0.53 of the default's force calls per vacancy hop
and found 243 hops against 213, with the same hop barriers. On eight Zr interstitial searches (MTP, buffer held) it took 0.54
of the calls. 50 is the recommended value with `py_artn_hold_buffer = True`. pARTn searches and refinements ignore it.

With the active volume on, `py_artn_forces` in `[EventSearch]` chooses where the Python ARTn search evaluates forces:

- `full` (the default, except on a KOKKOS GPU as below) uses the full system, as for the dimer. Atoms beyond `rmov` stay fixed and see zero force.
- `av`: pARTn's active volume, built as for `style = partn`: only the atoms within `rmov + rbuff` of the central atom,
  in a periodic box with the cell's edges, and zero force on those beyond `rmov`. As under pARTn, the search still
  moves those atoms slightly (by about 1e-4 Å), and the energies are the active volume's. The forces are then pARTn's.
  It is the default when the search instance runs on a KOKKOS GPU (next section): there each session's GPU instance
  holds only the active volume, which is faster and fits more sessions on one GPU. It needs an orthogonal cell with its edges along x, y and
  z. As for the dimer, each active-volume search runs on the first rank of its session. A session with several
  ranks therefore gets no speed-up: its other ranks wait while the search runs. Use more sessions with fewer ranks
  each instead. For `eam/alloy`, `eam/fs`, `mtp`, `mtp/small` and `sw` it reuses neighbor lists between force calls too,
  which changes the cost of a force call and not the search.

On the active volume the search moves the buffer by default, as pARTn's `fix artn` does: the random first Lanczos
vector covers the buffer, so the eigenvector and the pushes along it move buffer atoms, and no force moves them back.
The strain shifts the start, the saddle and both minima together. On the Fe vacancy above the shift was 2 to 13 meV
in 12 of 320 searches at a step scale of 52, and up to 0.5 eV in 87 of 320 with `eigval_thr = -0.25` at the default
step. `py_artn_hold_buffer = True`
keeps the buffer still in Python ARTn searches and refinements on the active volume. Set it whenever
`fire_step_scale` is above 1. The full force region has no buffer to move.

```ini
[EventSearch]
active_volume = True
rmov = 10.7
rbuff = 3.5
py_artn_forces = av
py_artn_hold_buffer = True
```

### Refinement with Python ARTn

When `[EventSearch] active_volume = True` and the private search instance requests at least one KOKKOS GPU,
pyKMC defaults to its Python ARTn refiner, and Python ARTn searches and refinements to the active volume. The search instance receives `cmdargs` followed
by `search_cmdargs`. This refiner pre-relaxes on that instance, so the default needs `[Lammps] min_style = cg`
and `-sf kk` in those arguments (KOKKOS minimizes only with `cg/kk`); without them pyKMC keeps pARTn and logs
why. The default elsewhere is pARTn, including runs that request a GPU only in `group_cmdargs`.

For any search style, `[EventSearch] refine_style = partn` or `py_artn` explicitly selects the refiner.
Both read the `r_` parameters of `[pARTn]`. With `py_artn_forces` omitted, Python ARTn searches and refinements
use the active volume under the GPU conditions above and the full cell elsewhere. On a 12 GiB laptop GPU a
1,729-atom Si cell with full-cell searches ran out of GPU memory with six sessions. Setting `[EventSearch] py_artn_forces` to `full` or `av` selects that region for both
Python ARTn operations when the active volume is enabled.

The Python ARTn refiner sets
the rcut atoms at the reference saddle, relaxes the other atoms but `[frozen_atoms]` with LAMMPS (`min_style`,
`frz_min`; with the active volume on, only those within `rmov`), then runs Python ARTn from there, stopping at the saddle, up to
`r_max_attempts` times. A saddle closer than `r_delr_sad_thr` to the start is accepted. Each attempt starts
afresh with its own seed: the refinement's task seed, drawn from the step's generator that `seed` in `[Control]`
starts, plus the attempt number, so the seeds do not depend on the number of LAMMPS instances. `r_neigen` other
than 1 is logged as ignored. The barrier is the saddle's potential energy minus the minimum's,
with or without the active volume. For refinement on the active volume, the first rank of each session builds
the same active volume as pARTn. It relaxes the active volume at the minimum with the buffer and any
`[frozen_atoms]` held (`min_style`, `minimize`) and takes the minimum energy there, sets the rcut atoms at the
reference saddle, and holds them, the buffer and the `[frozen_atoms]` fixed while the remaining atoms relax.
Pre-relaxation and saddle refinement both use the search instance and its `search_cmdargs` and `search_pair_style`.
A frozen atom inside `rmov` therefore keeps its position in the minimum: neither relaxation nor the Python ARTn
iterations move it.

```ini
[EventSearch]
style = py_artn
nsearch = 50
refine_style = py_artn
```

### Python ARTn forces from Rust

`[EventSearch] py_artn_force_backend = rust` gives the Python ARTn search and refinement their forces from an
EAM evaluator written in Rust and shipped with pyKMC (`native/fixed-background-eam`), instead of a LAMMPS
instance. It runs on one core unless `PYKMC_RUST_EAM_THREADS` asks for more (below). The default, `lammps`, leaves everything as it was. With `rust`:

- The Python ARTn search (`style = py_artn`) and the Python ARTn refinement (`refine_style = py_artn`) use the
  Rust evaluator, and on the full system so does the minimum's energy that the refined barrier is measured from
  (on the active volume that energy, `E_init`, comes from LAMMPS: see below). The refinement's
  pre-relaxation, the first minimization, event execution and everything else stay on LAMMPS.
- On the full system (`py_artn_forces = full`, or the active volume off), the atoms a search may not move (beyond
  `rmov` with the active volume on, and `[frozen_atoms]`) are a fixed background: they get zero force and never
  move, as on the LAMMPS path.
- On the active volume (`py_artn_forces = av`), LAMMPS still builds the active volume, pre-relaxes a refinement and
  gives the refinement's minimum energy (`E_init`); the Rust evaluator gives the forces and energies of the same
  atoms in the same box. The search moves the buffer atoms (beyond `rmov`) slightly though they get zero force, as
  on the LAMMPS path, so the evaluator follows them: only `[frozen_atoms]` are its fixed background (with
  `py_artn_hold_buffer = True` the buffer does not move and joins that background). Measured on
  `Ni_fcc_2047at_monovacancy` (`rmov = 9` Å, `rbuff = 7` Å, 1,125 buffer atoms), the buffer atoms move up to
  2.1e-5 Å during Lanczos probes, at most 5.57e-6 Å (1.46e-6 Å RMS) at 7 search saddles and at most 4.2e-9 Å at
  36 refinement saddles; atoms beyond 16 Å (`rmov + rbuff`) move 0.0 Å.
- The evaluator keeps its own neighbour list, with a 0.5 Å skin, and lists the pairs again when an atom has moved
  more than half of it. pyKMC's neighbour-list reuse settings for the LAMMPS search instance do not apply.
- A force call at a geometry with no finite answer ends that one search, as a non-finite LAMMPS force does: a NaN
  or infinite coordinate, a coordinate more than 10⁶ box lengths from the origin, two atoms at one point, or a
  non-finite energy or force.
- The evaluator runs on one core by default. The optional environment variable `PYKMC_RUST_EAM_THREADS` gives
  it more force workers: a positive integer from 1 to 1024; unset means 1, and an empty, non-integer or larger
  value is refused when the first Rust evaluator is built (the first Rust search or refinement). The summation order does not depend on the worker count. It is not an
  input key and is not written to `pykmc.log`.

The library is not built by default: `pip install` needs no Rust unless you ask for it. To build it:

1. Install Rust 1.90 or later, which provides `cargo` (for example with [rustup](https://rustup.rs)), and check
   that `cargo --version` works in the shell you install pyKMC from.
2. In the pyKMC checkout, with pyKMC's virtual environment active, reinstall pyKMC with the build variable set:

   ```bash
   cd /path/to/pyKMC
   PYKMC_BUILD_RUST_EAM=1 pip install -e .
   ```

   Cargo builds the crate offline (it has no dependencies) and the install puts the library,
   `libfixed_background_eam.so` (`.dylib` on macOS), into the `pykmc` package folder: the checkout's `pykmc/`
   for `pip install -e .`, the environment's `site-packages/pykmc/` for `pip install .`.
3. Check that pyKMC loads it, with the check pyKMC makes at start-up (the library must load, export the
   functions pyKMC calls and be built from the same pyKMC revision):

   ```bash
   python -c "from pykmc.engine.rust_eam import missing_library_message as m; print(m() or 'Rust EAM library loads')"
   ```

Run the same install command again after updating a checkout whose `native/` folder changed. An install without
`PYKMC_BUILD_RUST_EAM=1` does not remove a library built earlier in an editable checkout; delete
`pykmc/libfixed_background_eam.*` to remove it.

pyKMC refuses an input the backend cannot run when it reads the input, before any engine starts, and names the
reason. The backend needs:

- one `pair_coeff` element per species of the initial configuration, in alphabetical order of the species (the
  order pyKMC numbers LAMMPS types in), each one the potential file holds; each type then takes its element's
  tables and mass from the file, as LAMMPS maps them, and FIRE gets those masses. The file may hold more elements
  than the run uses. `NULL` is refused, as plain `eam/alloy` and `eam/fs` refuse it;
- a well-formed setfl (`eam/alloy`) or `eam/fs` file in `metal` units: a `UNITS:` tag naming other units in its
  comment lines is refused, and so are conflicting tags (in a `metal` run LAMMPS's EAM reader converts a `real`
  file and rejects other unit styles; the Rust evaluator converts nothing);
- `pair_style eam/alloy` or `eam/fs` on the search instance (`search_pair_style` if set, else `pair_style`) with
  one `pair_coeff = * * <file> <element> ...`; not `hybrid` or several tables. With `eam/fs`, one species only
  (e.g. `pair_coeff = * * FeP_mm.eam.fs Fe`): there the density an atom gets depends on both elements of a pair,
  and the evaluator holds one density table per element;
- an orthorhombic cell, periodic along x, y and z, with the potential's cutoff plus 0.5 Å under half its shortest
  edge;
- one MPI rank per session: launch `n_sessions + 1` ranks, e.g. `mpirun -n 8` for `n_sessions = 7`;
- `style` or `refine_style` set to `py_artn`.

If the library was not built, or does not load, pyKMC stops at start-up with a message naming
`PYKMC_BUILD_RUST_EAM=1`.

```ini
[EventSearch]
style = py_artn
nsearch = 50
refine_style = py_artn
py_artn_force_backend = rust
```

### Predicted forces in Python ARTn

`[EventSearch] py_artn_force_predictor` lets Python ARTn's perpendicular relaxation use a predicted force in place
of some exact force calls of the Rust backend. It needs `py_artn_force_backend = rust`. The default, `exact`,
leaves everything as it was. The other values are:

- `reuse`: the last exact force again, with the energy extrapolated linearly from it. No extra build.
- `chemgp`: a Gaussian process (ChemGP's Cartesian kernel) fitted to the last three exact energies and the forces
  on the movable atoms, predicting at the new positions. It needs the ChemGP library, built as below. It is refused with
  `py_artn_forces = av`: on the active volume the buffer atoms move with zero force, and the fit has not been
  validated there.

Only the steps of a perpendicular relaxation can be predicted, and only after its first three exact steps, never
two in a row, and only while the step stays small and the force is well above `forc_thr`. A prediction that is not
finite or would change the force by more than half is dropped and the call is made exactly. Everything else stays
exact: the start, the pushes, every Lanczos probe, every uphill move, the relaxations to the minima and the
refinement's minimum energy. A relaxation that stops on a predicted force is checked again with an exact force at
the same positions, and that check decides, so saddles, their energies and barriers come from exact forces. A
single search can still take another path and reach another event than it would with exact forces. In the info
file and the log, `force_calls_predicted` counts the predicted calls, which are also counted among the force calls.

The ChemGP library is not built by default. With Rust 1.90 or later on PATH, reinstall pyKMC with the build variable
set (with `PYKMC_BUILD_RUST_EAM=1` too, for the Rust backend it needs):

```bash
cd /path/to/pyKMC
PYKMC_BUILD_RUST_EAM=1 PYKMC_BUILD_CHEMGP=1 pip install -e .
```

The crate, `native/chemgp-predictor`, depends on ChemGP at the commit pinned in its `Cargo.lock`, so Cargo downloads
ChemGP and its packages the first time (set `CARGO_NET_OFFLINE=true` to build from Cargo's cache only). The library,
`libpykmc_chemgp_predictor.so` (`.dylib` on macOS), goes into the `pykmc` package folder. Check that it loads:

```bash
python -c "from pykmc.force_predictor import chemgp_library_problem as m; print(m() or 'ChemGP library loads')"
```

If it was not built, or does not load, pyKMC stops at start-up with a message naming `PYKMC_BUILD_CHEMGP=1`.

```ini
[EventSearch]
style = py_artn
refine_style = py_artn
py_artn_force_backend = rust
py_artn_force_predictor = reuse
```

## Rate Constant 

Each time an event is added to either the reference or the active event table, a rate constant is computed. The method used to compute this rate is defined in the [RateConstant] section of the INI configuration file.

Two styles are implemented. `style = htst` computes a harmonic prefactor $\nu_{0}$ per reference event from LAMMPS Hessians, with $k = \nu_{0} e^{-\frac{dE_{forward}}{{k_{b}T}}}$; it is described on the [HTST prefactors](htst.md) page. `style = constant` computes the rate constant using the following equation.

$$
k = k_{0} e^{-\frac{dE_{forward}}{{k_{b}T}}}
$$
Where:
- $k$ is the rate constant,
- $k_{0}$ is a user-defined pre-exponential factor (typically $10^{13}s^{-1}=10ps^{-1}$),
- $T$ is the system temperature, defined by the user.
- $dE_{forward}$ is the forward energy barrier,
- $k_{b}$​ is the Boltzmann constant.

All parameters must be provided in LAMMPS metal units ($k_{0}$ in $ps^{-1}$, $T$ in K).

Typically, it gives:

```INI 
[RateConstant]
style = constant 
k0 = 10
T = 300 
``` 

### Directional selection

Several local placements can describe a single transition. A local match
can also start at a different minimum when atoms beyond the cutoff move.
To check both before calculating the total rate and the time increment,
enable the experimental ordinary KMC mode with

```ini
[Reconstruction]
saddle_disp_thr = 0
preselect_directions = true
```

This refines even the slow placements and performs up to two additional
minimizations per candidate. It keeps the full saddles and endpoints in
memory until selection. Use fully periodic orthorhombic cells with bias,
event recycling, the event cache and basins disabled.

Each surviving placement must relax back to the live system in atom order,
match the local product target and connect different minima with positive
energy drops on both sides. The source check includes the energy. A failed
placement leaves the catalogue, its reverse links and visited environments
intact. The ordinary draw and clock use the same filtered list. The chosen
event reuses its measured endpoints.

With directional selection enabled, `pykmc.events` reports `dE backward` for
each retained path as the live source energy plus its forward barrier minus
its relaxed product energy. The `dE asym` column uses that same reverse
barrier. Both values are computed after sampling. Paths that share a
reference may have different reverse barriers. With the option off, the
backward column uses the event's stored reverse, but only if that event starts
in the atomic environment where this one ends, and ends where it starts.
Otherwise `dE backward` and `dE asym` are NaN. The `dra_i` column describes the
reference event in either mode, and `dra_f` its stored reverse under the same
check.

Copies must agree on the recovered source, saddle and product under periodic
wrapping with fixed atom identities. Two paths to the same product can have
different saddles and each contributes a rate. The first occurrence sets a
group's position in the list. The lowest reference ID, then centre, barrier
and rate select one member with its own rate and geometry. A chain of
partial matches, conflicting barriers, energy drops, rates or prefactors,
or an empty list ends the run with an error before sampling. A placement whose rate
underflows to zero with a valid prefactor is excluded without a
reconstruction. This ends the run only if no positive rate survives. The log
records exclusions and the original rows of each retained direction. See the
[reconstruction tolerances](parameters_details.md#reconstruction-section-mandatory).

This check depends on the proposals and the accuracy of the refinements and
minimizations. It does not certify the saddle index or catalogue completeness.
With the option off, pyKMC retains its usual local duplicate filter and
reconstruction after the draw.

With the option off, which is the default, pyKMC checks only the event it
draws. A drawn event that does not connect the expected minima is removed
and the draw repeated, without keeping the rejected draw's time. Undrawn
events of that kind still count in the total rate. Waiting times are then
too short on average. See the
[known issue](known_issues.md#a-wrong-placement-still-counts-in-the-total-rate)
for the cause. Copies of one path placed on different central atoms can also
be counted more than once. The option is experimental and costs more, and the
run ends with an error, and writes no restart file, if copies of one
path disagree (by default by more than 0.1 % in rate, `direction_rate_rtol`). Within the limits
above, turn it on:

- when the time scale or the rates are the result (diffusion coefficients,
  time spent in a state, rate comparisons);
- when `pykmc.log` often reports `Reconstruction fails`;
- for extended defects whose atoms beyond the cutoff move.

## PSR 

When applying a reference event to a system for refinement, pyKMC performs a point set registration (also known as shape matching) to align the atomic positions from the reference event with the local atomic environment of the atom currently targeted for refinement.

You can define the algorithm to use with the `style` key. _Currently only 'ira' is implemented_.  This is the only mandatory parameter. 

You may also want to adjust the default value of matching_score_thr, which sets the maximum allowed matching score for a successful registration. The default is 0.1 Å; the sample below uses 0.3 Å. A larger value also loosens the check on each executed event, and makes it more likely that a distinct event is lost as a duplicate: see [Known issues](known_issues.md#a-distinct-event-can-be-lost-as-a-duplicate).
For `style = ira`, the matching score corresponds to the Hausdorff distance between the two point sets.

This gives:
```INI 
[PSR]
style = ira 
matching_score_thr = 0.3 
``` 

As with the Engine and EventSearch parts, you must also include a dedicated section for the selected point set registration method.

### IRA 

When using IRA, you can change the default parameters. For a full explanation, please refer to the full parameters documentation and the IRA documentation. 
To ensure access to default values, the section must be present in the configuration file, even if it's empty.

## Final configuration file 

Finally, based on the previous examples, a complete INI configuration file would look like this:

```INI 
[Control] 
initial_config = myconfig.xyz 
n_steps = 100 
engine = lammps

[Lammps]
pair_style = eam/alloy 
pair_coeff = * * my_file.eam Ni 

[AtomicEnvironment] 
style = cna/graph
rnei = 3.0 
rcut = 6.5 
neighbors_add = 1  

[EventSearch] 
style = partn 
nsearch = 50  

[pARTn] 
delr_thr = 0.1
r_eigval_thr = -0.02

[RateConstant]
style = constant 
k0 = 10 
T = 300  

[PSR]
style = ira 
matching_score_thr = 0.3  

[IRA] 
```

## How to restart a simulation

When a simulation completes its `n_steps` KMC steps, pyKMC writes a restart file named `restart_<last_step>.npz` (e.g. `restart_100.npz`). This file stores the last KMC step, the simulated time reached and the elapsed wall time.

During the simulation, pyKMC also writes:

- the trajectory (`trajkmc.xyz` by default, see `trajectory_output`),
- the reference event table (`reference_table.pickle` by default, see `reference_table_output`),
- the list of visited environments (`visited_environments.pickle` by default, see `visited_environments_output`).

To restart, give the restart file with the `restart_file` key in the `[Control]` section. You can set `initial_config` directly to the trajectory file: pyKMC always reads the last configuration of the file. To reuse the events and environments that were already explored, also give the reference table and the visited environments:

```INI 
[Control] 
initial_config = trajkmc.xyz 
restart_file = restart_100.npz 
reference_table = reference_table.pickle 
visited_environments = visited_environments.pickle 
n_steps = 100 
engine = lammps
``` 

On restart:

- `n_steps` is the number of **additional** steps to run. In the example above, the simulation continues from step 101 to step 200.
- The step counter, the simulated time and the wall time continue from the values in the restart file.
- The system is not minimized again: the positions read from `initial_config` are kept as they are.
- The trajectory and output files are appended to instead of being overwritten.

_A restart file is written only when all `n_steps` steps are completed. It is not written if the simulation stops earlier._

## Reproducing a simulation

Random numbers are used to select the events, to choose the atoms on which event searches are run, to exit basins, and to set the seed of each pARTn search and refinement. They all come from the `seed` key of the `[Control]` section:

```INI
[Control]
...
seed = 12345
```

With the default `seed = 0`, pyKMC draws a random seed and writes it in `pykmc.log`, so any run can be replayed afterwards by setting `seed` to that value. The seed must be at most 2^32-1.

A run can be repeated only with the same resolved seed, the same MPI layout (same number of ranks, `n_sessions` and `group_size`) and the same commit (`Git commit` in `pykmc.log`), and even then rounding differences can change the path. On a restart, `seed = 0` takes the saved seed and any other value replaces it. The seed is also saved in the restart file, so a restarted simulation keeps the same random sequence.

## Running a simulation

pyKMC requires MPI and must be run with at least two MPI ranks: rank 0 runs the main KMC loop, and the other ranks run the LAMMPS instance(s).

Once both the input file and the initial configuration file are ready, launch the simulation by executing:

```bash 
mpirun -n 2 python -m pykmc -in <your_input_file_name> 
``` 

## Using multiple lammps instances 

To speed up event searches and the refinement part of the KMC loop, it is possible to use multiple LAMMPS instances.
Each instance runs independently on a separate set of cores.

The number of instances is defined by the `n_sessions` parameter in the `[Control]` section of the input file.
The main KMC loop always runs on rank 0, and the LAMMPS instances share the remaining ranks. You therefore need at least `n_sessions + 1` MPI ranks.

For example, if you have 8 cores available and want to run 4 LAMMPS instances, your input file should contain the following parameters:

```INI 
[Control]
...
n_sessions = 4 
... 
``` 

You can then start the simulation with:
```bash 
mpirun -n 8 python -m pykmc -in <your_input_file> 
``` 
The available cores will be automatically split according to your configuration.
In this example, the LAMMPS instances will run on ranks 1–2, 3–4, 5–6, and 7, while the main KMC loop runs on rank 0.















