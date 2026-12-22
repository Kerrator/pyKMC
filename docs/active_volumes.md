# Active Volumes

## Whole-defect volumes with Python ARTn or Dimer

Use `[EventSearch] defect_volume_mode` to share a movable set across
searches and refinements on a defect in one relaxed KMC state. For example,

```INI
[EventSearch]
style = py_artn
nsearch = 10
defect_volume_mode = shaped
defect_volume_radius = 10
defect_volume_margin = 4
```

For a Dimer search, enable the local system. Here the centred sphere
extends 10 Å beyond the farthest defect site. Each search starts with
a random direction on movable atoms within 3 Å of its site.

```INI
[EventSearch]
style = dimer
nsearch = 10
defect_volume_mode = centred
defect_volume_radius = 10

[Dimer]
local_system = True
start = local
start_radius = 3
```

Both methods use Python ARTn refinement and need a `[pARTn]`
section, exact CPU LAMMPS forces with `eam/alloy` or `eam/fs`, and event
caching and recycling off. `[Experimental] local_basins` is refused with a
whole-defect mode. Whole-defect modes override `active_volume`,
`rbuff` and `[Dimer] local_system_margin`. The default `defect_volume_mode = off`
keeps the per-atom and full-system choices below.

Whole-defect volumes are experimental. They need no `[Experimental]` key,
and the run log lists them among the experimental features in use.

### Choosing the movable set

The centres are the atoms labelled noncrystalline before `neighbors_add`.
Centres linked within `[AtomicEnvironment] rnei` form a physical defect.
For each defect the mode defines a core. Any atom within
`defect_volume_radius` Å of that core can move unless explicitly frozen.

- `union` uses the sites themselves. Each site contributes a ball.
- `centred` unwraps the sites along neighbour bonds and takes the smallest
  ball about their mean that contains all the sites. The movable radius
  is the farthest site distance from the mean plus `defect_volume_radius`.
- `shaped` uses the largest gap between consecutive PCA eigenvalues to
  choose a plane or line. It limits the centred ball to the slab about
  that plane or the tube about that line just thick enough to contain
  the sites. Expanding this core gives a rounded disc or capsule. The
  resulting volume includes the union and stays inside the centred sphere.

A degenerate PCA fit, an ambiguous periodic bond or a chain winding around
the cell causes a fallback to `union` for that component. The selection
and the run log record the reason. Physical defects share an execution
group when their movable or excursion regions touch or overlap. The
group uses the union of the fitted volumes. Overlapping fixed shells
alone keep the groups separate.

The radius defaults to `rmov`. Launch settings such as `push_dist_thr` and
`[Dimer] start_radius` are independent. To compare radii, hold the seed,
site and launch support fixed. Use a radial Python ARTn push or Dimer
`start = local` with the support inside every movable set. Dimer
`start = region` draws over the entire movable set.

A site that is not one of the defect's centres, such as an atom added by
`neighbors_add`, uses a sphere of radius `rmov` around that site, or
`defect_volume_radius` if `rmov` is absent. This holds even inside a group's
movable volume; see the
[known issue](known_issues.md#a-barrier-found-with-one-set-of-moving-atoms-can-be-refined-with-another). Python ARTn
evaluates that sphere with full-cell forces. Dimer uses its local system.
This applies to every site when the classifier reports no centres.

### Search count

The default `search_budget = legacy` draws `nsearch` sites for each new
environment. With a whole-defect mode enabled, you can set `search_budget = scaled`;
it needs both `C_ref` and `B_max` as positive integer counts in
`[EventSearch]`. These names are case sensitive.

For a physical component with `C` centres and at least one eligible site
with a new environment, the total request count is

```text
max(legacy_count, min(B_max, ceil(sqrt(nsearch**2 * max(C, C_ref) / C_ref))))
```

All legacy requests retain their order and seeds, even if they exceed
`B_max`. Child stream 1 of the step generator selects additional
sites with replacement among eligible centres with new environments and
supplies their search seeds. It draws nothing from the step generator
itself. Later draws match those of a legacy run as long as the step makes
the same later requests, which extra events can change (see
[random numbers](dev_random.md)). The count applies to each physical component
even when multiple components share a worker volume.

### Excursion and force evaluation

The centres and membership remain fixed during the step. A mapped
generic event uses the group at the destination site. At every force
evaluation, a movable atom may travel up to `defect_volume_margin` Å
(default 4 Å) beyond the selected surface. Leaving that region ends the
attempt with `left_active_volume`. The fixed shell extends two additional
force cutoffs beyond the margin, using the bound from the LAMMPS search
potential.

Dimer keeps the atoms inside this shell for the search. With
`angle_check = True`, starts in the same execution group share a local
system and saddle history. The shared margin also applies to per-site
fallbacks. With `defect_volume_mode = off`, Dimer uses its usual
`local_system_margin` (default 0.5 Å).

`py_artn_forces` controls Python ARTn searches and refinements. With
`py_artn_forces = av` or the setting omitted, the worker
crops to this shell when it saves at least 10% of the atoms. Otherwise
it evaluates the full cell. Set `py_artn_forces = full` to use the full
cell explicitly. Both paths keep the same movable atoms and guard.

Whole-defect refinement starts with a short pre-relaxation using the dimer's
FIRE routine so the worker can check the surface before each force call.
It uses the force tolerance and both work limits from `[Lammps] frz_min`,
ignoring its energy tolerance and `min_style` for this stage. Reaching a
work limit ends pre-relaxation. ARTn must still converge to the saddle.

## Per-atom active volumes

Active Volumes (AV) are used by the event searches and refinements when `active_volume = True` is set in the
`[EventSearch]` section of the input file. Two parameters are then required:

- `rmov`: radius (Angstrom) of the movable atoms around the central atom,
- `rbuff`: thickness (Angstrom) of the fixed buffer around the movable atoms.

The total radius of the AV is `rmov + rbuff`. If one of them is missing, the input file is refused. With
`active_volume = False` (default) and `defect_volume_mode = off`, no AV is used and `rmov` and `rbuff` are ignored,
so the AV can be switched off without removing them. A whole-defect mode still reads `rmov`. See also the
[known issue](known_issues.md#a-barrier-found-with-one-set-of-moving-atoms-can-be-refined-with-another) on barriers refined with other moving atoms.

Example:

```INI
[EventSearch]
style = partn
nsearch = 50
active_volume = True
rmov = 15
rbuff = 6
```

*Note: the AV radius `rmov + rbuff` must be larger than `rcut` (`[AtomicEnvironment]`), otherwise the input file is refused.*

---

## General Idea

In very large systems with many defects, it can become memory intensive and slow to run event searches on the entire system. 
AV's define a region around a defect where searches and refinements will be performed without needing to use the entire system.
The AV has two parameters, the movable radius `rmov` and the buffer thickness `rbuff`. The movable radius is where atoms
are allowed to be moved during event searches and refinement. Around it, a frozen buffer of thickness `rbuff` is kept in
order to accurately model the forces between atoms near the boundary. All the atoms within `rmov + rbuff` of the central
atom are included in the AV.

<p align="center">
  <img src="images/activevolume.png" width="400"/>
</p>

## Algorithm
1. **Reset LAMMPS Instance**: LAMMPS is cleared to prevent carry over of previous AV conditions
2. **AV Definition**: Find which atoms are to be included in AV, and which are movable
3. **Atom Map**: Create map between full system and AV system atom index's, types and positions
4. **AV Creation**: Atoms are created within AV

This then branches depending on if it is an Event Search step or Refinement step

**Event Search**: Event search continues the same as without AV's. Once results are obtained, the positions are mapped 
back to those of the full system.

**Refinement**: Unlike a non-AV refinement, the positions sent for refinement are not at the saddle point. First, the 
system in its current state is sent, the AV defined and relaxed with the buffer and any `[frozen_atoms]` held
(`[Lammps]` `min_style` and `minimize`), then the potential energy `E_init` is calculated. The relaxation is needed because atoms near `rmov` miss
their neighbours beyond `rmov + rbuff`, so the minimum of the full system is not a minimum of the AV, while the saddle is
relaxed on the AV. Taking `E_init` on the AV is needed as
regular refinements compare the saddle point energy to that of the full system, however in the AV the saddle point 
energy is in reference to that within the AV, not the full system. The event being refined is then applied to the atoms
saved in the local atomic environment, then the system is refined. The refined activation energy is then calculated from
`E_saddle - E_init` and the positions mapped back to the full system. 


If the movable radius `rmov` is less than the cut-off radius `rcut` for the local atomic environment, the refinements 
will fail. Similarly, if the active volume radius `rmov + rbuff` is less than `rcut`, the Event Searches will fail: this
case is refused when the input file is read.

The buffer thickness `rbuff` should be at least the cutoff of the potential. Otherwise, the movable atoms next to the
buffer do not see all their neighbors and experience improper forces. This can be fixed by increasing `rbuff`.

