# Checking the event cache in bcc Fe

**Start with the cache off and save an ordinary result on the same minimum.**
The best evidence for starting a refinement from a saved saddle comes from
an isolated vacancy. Test interstitials and loops separately. A cache hit
alone tells you that the configured matching rules passed.

## Start with a paired check

For exact full-system LAMMPS forces with Python ARTn refinement, use the
[experimental paired mode](adaptive_event_cache.md) on the same input as
your ordinary run. For these bcc Fe cells, allow registered rotations.
The first use of a stored field in each orientation needs both starts.
A match never installs a stored barrier in either adaptive mode.

```ini
[EventCache]
enabled = True
strategy = adaptive_check
orientation = any
```

Keep the ordinary engine and worker settings fixed. Use one rank per
refinement session, the full worker group and a fully periodic orthorhombic
box. Disable basins, recycling and bias. Read `paired_pass`, `fallbacks`
and `adaptive_alerts` as well as `hits`. Report the number of distinct
sites and reference families that passed. Symmetry copies are correlated.

## How to check the direct cache

1. Fix the potential, input minimum, atom IDs, boundary conditions, movable
   region, search and refinement settings, seeds and worker count. Save the
   *full* refined saddle before reducing it to the core and outer atoms.
   Record both relaxed ends, both barriers, solver stops and residual forces.
   Start each comparison with an empty cache. Keep recycling and basin
   acceleration off to isolate this effect.
2. For a diagnostic with the [direct cache](event_cache.md), use the block
   below. Leave search and reverse entries off. A hit **uses the stored
   saddle and barrier**. An audit runs an additional refinement and keeps
   the cached event even if the comparison fails. Use the ordinary
   run to check the path. Compare the same inputs before event selection,
   since trajectories can diverge after a single selection.

    ```ini
    [EventCache]
    enabled = True
    strategy = direct
    audit = True
    radius = 10.0
    position_tol = 0.02
    ```

3. Read `event_cache_info` in `pykmc.info`. Count `stored`, `hits` and
   `misses` alongside `not_stored_outside` and `stored_outer_dropped`.
   A refused entry cannot serve a future hit. A stored entry with dropped
   motion can. Check `audit_failed` separately from numeric `audit_errors`
   and from `failed_cached`, which records downstream endpoint rejection.
   A small `worst_audit_error` says nothing about failed audits.
4. Compare the mapped **saddle**, both ends and both barriers at fixed atom
   IDs under periodic boundaries. If several paths share a destination,
   keep the candidates separate and use ordinary refinement until the path
   is resolved. Two Fe vacancy–dumbbell pairs still differed by 0.0690–0.0696 Å
   at the saddle with all atoms movable, despite endpoint differences below
   0.0011 Å and forward barriers within 0.028 meV. These are maximum
   per-atom distances. They do not determine the number of rate channels.
5. Check individual rates, total rate and channel counts at the same
   temperature. Include failed attempts and independent checks in the cost.
   With direct reuse, `n_run` alone omits audit submissions. Track peak cache bytes and
   end-to-end time separately. Treat an energy-tolerance stop with appreciable
   residual force as a reason to repeat both descents with the same force
   criterion and the energy stop disabled.

## Check how far the saddle moves atoms

With the default move-atom centre, run this on finite, untruncated arrays
in a common frame and atom order. `cell` is a 3 × 3 matrix, `pbc` has
three flags and `move_atom` is a zero-based index. Supply the run's actual
`rcut`, `radius`, `position_tol` and `saddle_disp_thr` in Å.

```python
import numpy as np

from pykmc.config import EventCacheConfig
from pykmc.event_cache import EventCache
from pykmc.utils.geometry import minimum_image


def outside_motion(
    initial,
    saddle,
    species,
    cell,
    pbc,
    move_atom,
    rcut=6.5,
    radius=10.0,
    position_tol=0.02,
    saddle_disp_thr=0.001,
):
    cfg = EventCacheConfig(enabled=True, radius=radius, position_tol=position_tol)
    cache = EventCache(cfg, saddle_disp_thr, cell, pbc, rcut)
    sphere = cache.sphere(initial, species, move_atom)
    _, lengths = minimum_image(saddle - initial, cell, pbc)
    if not sphere.finite or not np.isfinite(lengths).all():
        raise ValueError("Non-finite geometry")
    outside = lengths > saddle_disp_thr
    outside[sphere.indices] = False
    moved = lengths[outside]
    return {
        "above_tolerance": int(np.count_nonzero(moved > position_tol)),
        "within_tolerance": int(np.count_nonzero(moved <= position_tol)),
        "largest_A": float(moved.max(initial=0.0)),
    }
```

Any `above_tolerance` count prevents storage. Otherwise `within_tolerance`
counts exterior vectors the cache would omit if the entry passes its other
checks. Widening `position_tol` also loosens atom matching. Changing
`saddle_disp_thr` cannot recover motion outside the sphere. Keep the radius
strictly below half the cell width in **each** periodic direction. The cache
sphere, the reconstruction core and the [active volume](active_volumes.md)
serve different purposes.

**Scope of the results below.** These measurements come from the development
stack and saved configurations. They do not validate this branch. Follow
the [supported options for this worker](adaptive_event_cache.md) for a new run.

## Checks of the adaptive implementation

A six-rank development replay used `adaptive_refine` with
`orientation = any` on two exposed three-step inputs per system. It
kept the original placements and seeds and made no KMC selections.
The scorer checked the saved ordinary results, including the full
initial return and both barriers. It also rebuilt the study's protected
rate tables. These are checks on the implementation under development,
separate from the fixed-policy measurements below.

| System | Queries | Proposed | First comparisons passed | Warm results used | Ordinary / paid refinement calls | Extra endpoint evaluations |
|---|---:|---:|---:|---:|---:|---:|
| Fe vacancy | 36 | 16 | 16 | 0 | 3,412 / 4,403 | 2,720 |
| Fe vacancy + dumbbell | 44 | 4 | 0 | 0 | 4,385 / 4,454 | 85 |
| Ni interstitial | 48 | 16 | 0 | 0 | 5,558 / 5,758 | 211 |

**Vacancy.** First uses kept the ordinary results. The warm attempts
themselves took 991 calls against 1,520 ordinary calls for those 16
placements. Repeating the last eight requests from the first input
once exercised the verified path. All eight supplied fresh warm
results. The largest full-saddle difference was below 0.000363 Å and the
total rate changed by 0.127%. The repeat adds no independent coverage.
It cost 495 warm calls and 285 ordinary calls for three sampled checks,
compared with 760 ordinary calls alone. Replaying the independent audit
stream confirmed checks on requests 2, 3 and 4. The repeat also used 935 endpoint
evaluations and 22 residual force checks. **No net saving was measured.**

**Mixed Fe and Ni.** The first proposed Fe return exceeded the 0.001
eV/Å force limit at 0.00204 eV/Å. Withdrawing the reference suppressed
the next three proposals. Both Ni inputs also triggered the guard and
suppressed seven more proposals each. The corresponding ordinary
returns also exceeded the force limit. All three pairs stopped on
energy tolerance. This rules out attributing these stops to the cache
alone. Try matched force-based endpoint checks before relying on either
start. Leave the cache off for these workloads outside diagnostics.

Paid counts include comparisons and fallback. Additional residual checks
on the original inputs numbered 64, 1 and 2 respectively. The independent
scoring pass is excluded. Passing tables with ordinary results retained
does not demonstrate successful transfer. This replay preceded the final
same-batch withdrawal check and tighter near-origin and missing-vector
guards. The regression tests exercise those changes separately.

### Interpreting an early energy stop

One mixed Fe rejection was replayed with its original pushes, seeds
and movable atoms. Both first returns exceeded 0.001 eV/Å. The peak
per-atom norms were 0.002018 for ordinary and 0.002037 for warm. All
four directed endpoints stopped on energy tolerance. The endpoint
calculation allowed all atoms to move.

In a separate diagnostic we disabled only the CG energy criterion.
Both original pairs of pushes and restarts from their returned positions
reached force tolerance, as did the current minimum in each group.
The two methods agreed within 0.00000225 Å on the endpoints and
0.000229 meV on both barriers. The original stops differed from the
tighter results by at most 0.000164 Å and 0.00304 meV. Those shifts
were small for this event with barriers near 310 meV.

For a failed guard, read the minimiser stop and the largest force norm
on a movable atom. Check ordinary on the same query. Compare both
directions with independently relaxed endpoints and compare the energy
change with the actual reverse barrier. A shallow state can be much
more sensitive. Keep limit stops unresolved. Six of twenty changed Ni
minimisations reached their evaluation limit. This diagnostic neither
reinstates the withdrawn starts nor justifies changing a default.

### Native CLI checks

Three-step runs on one exposed input per Fe system compared the
unmodified stack, the branch with the cache off and the enabled branch.
Within each system all three produced identical event and trajectory
files, four frames and all eleven non-timing output columns.

- On the vacancy input `adaptive_check` paired eight starts and kept
  the ordinary results.
- On the mixed Fe input `adaptive_refine` rejected one endpoint at
  0.00203 eV/Å and withdrew seven proposals. All eight fell back.
  **The predicted count of four proposals failed.** It came from the
  replay, whose table preserves additional competing channels. Even
  before the first cache proposal, the pilot and the native baseline
  had different total rates and a maximum periodic atom difference
  of 0.390 Å after step one. Matching inputs and seeds did not give
  identical later requests.

These checks cover ordinary output and fallback on two specific inputs.
Neither selected a warm result. They preceded the separate stop on
withdrawal after selection, which is covered by regression tests.

### Does an accepted start reach the native table?

A separate test repeated the third Fe vacancy batch with the same seeds
on a copy of the verified cache. Both native tables had 38 rows after
duplicate removal. All eight warm results survived and the log identified
the selected entry. The same random draw chose the same row. The original
trajectory still used ordinary results and matched the baseline files.

| Maximum paired difference over eight placements | Value |
|---|---:|
| Reconstructed saddle | 0.001184 Å |
| Return to the starting minimum relative to that minimum | 0.000486 Å |
| Two reconstructed products | 0.000011 Å |
| Forward or reverse barrier | 0.0342 meV |
| Individual rate | 0.133% |

The saddle comparison here includes reconstruction at the execution
threshold. The smaller difference above compares the full refined
positions. Both are upper bounds rounded up. Total rate decreased by
0.127%. As in the pilot repeat, 495 warm calls plus 285 ordinary checks
exceeded the 760 ordinary calls before endpoint work. The exact repeat
exercises integration. It provides no estimate of how often a natural
trajectory can use a warm result.

### Checking the smaller entries

After the physics checks, a recorder compared local indices with the
smaller per-entry representation on the same six inputs. This check
kept each saved ordinary field and did no new refinement. With `same`
and `any` orientations, all 256 decisions over 128 requests agreed.
The 68 proposed starts had identical atom IDs, core coordinates and
exterior coordinates. Peak entry bytes per input and orientation fell
by 2.9–6.7%. All 188 new entries used masks. The capacity limit never
bound. These proposals can include starts that a live check would
withdraw. They are separate from the verified counts above.

## Earlier fixed-policy Fe replays

An experimental harness used a saved saddle as the **starting guess for a
new Python ARTn refinement** on the target. These measurements used
fixed storage policies in a replay harness. The new adaptive strategies
have different storage and audit rules. Both fixed layouts kept the core.
Compact kept outer
vectors over 0.001 Å within 10 Å. Whole kept all nonzero vectors and checked
the full cell. The comparison
used two exposed three-step inputs per system with the original ordinary
event selection and 10% sampling for extra independent checks.

| System | Method | Verified starts / queries | Refinement force calls | Extra endpoint evaluations | Peak entry bytes |
|---|---|---:|---:|---:|---:|
| Vacancy, 1,999 atoms | Off | — / 36 | 3,412 | 0 | 0 |
| | Compact | 16 / 36 | 3,490 | 340 | 310,364 |
| | Whole | 16 / 36 | 2,450 | 340 | 1,543,800 |
| Vacancy + dumbbell, 3,456 atoms | Off | — / 44 | 4,385 | 0 | 0 |
| | Compact | 12 / 44 | 4,505 | 659 | 627,192 |
| | Whole | 4 / 44 | 4,248 | 0 | 4,044,496 |

Counts include ordinary work on misses and refusals and any sampled checks.
Independent scoring of every result is excluded. Peak bytes cover cache
entries only. The vacancy used FeC-Becquart2013 at 300 K with Python ARTn
search. The mixed defect used FeP_mm at 800 K with dimer search and an
active volume. Both used a 6.5 Å core and a 15% push.

- **Vacancy.** Whole saved 962 refinement calls (28.2%) including 190 audit
  calls. On the same 16 starts, retaining even the outer motions at or below
  0.001 Å saved 741 calls relative to a field cut at that threshold.
- **Vacancy plus dumbbell.** All 137 calls saved by whole came from one
  family on one input. No whole hit was sampled for an extra audit.
  Compact confirmed eight more starts and cost 120 calls more than off.
  All methods agreed with the ordinary tables under the replay checks.
  Physical multiplicities remain a separate question.

These small replays measure work, with different costs per operation.
Live speed and transfer to new configurations remain open.

## Collective motion in a 37-interstitial loop

The [37-SIA glide study](https://github.com/Kerrator/ai-workflow-engineering/issues/351)
recovered two independent saddle images by placing the initial minimum,
saddle and product in the same frame. Use one mapping fitted to the initial
minimum for all three. Two possible move atoms need not imply two events.

With 3,493 atoms and a 33.78 Å periodic cube, offering the two saved saddles
at each of the two candidate move atoms to the direct cache gave four
refusals at 10 Å. Measured from the shared search start, 457–468 atoms
outside the sphere moved more than 0.02 Å. Even beyond half the box width,
79–82 did. These are offline storage checks. Discovery ran with caching off.

### Using the tight Fe search settings

The [tight input for this loop](https://github.com/Kerrator/ai-workflow-engineering/blob/c2f5bc9990a8c2497ccafeda7cd66ce1655ad47d/outputs/issue351/settings/fe_tight.in)
uses four single-rank ARTn sessions. **Appending an adaptive cache
section alone will fail at startup.** The input sets `group_size = 1`.
Adaptive endpoint checks require the full worker group. With five MPI
ranks, use the following settings in the existing control section for
every comparison, including the new cache-off control.

```ini
[Control]
n_sessions = 4
group_size = -1
```

One rank coordinates. Each of the four remaining ranks runs one search
session. All four participate in collective minimisation. The parser
and launch checks preserved the search and refinement options with
this layout. They did not start an engine. Changing the group can
change the relaxed minimum and catalogue. Verify atom IDs, initial
energy and the relaxed source again before pairing results.

Keep `minimize` and `frz_min` at `0.0 1.0e-8 1000 1000` for this
profile. The search cap of 9,999 differs from the 300 calls per
refinement attempt. The [search study](https://github.com/Kerrator/ai-workflow-engineering/blob/c2f5bc9990a8c2497ccafeda7cd66ce1655ad47d/outputs/issue351/settings/NOTE.md)
tested discovery at a specific minimum. Its one-step example starts
without a cache history. Test reuse on a later matching request. Leave
the separate rigid-image recovery experiment disabled.

### How much motion would adaptive storage keep?

A separate check used **one** re-relaxed 12³ saddle with one negative mode.
Both signs at two amplitudes connected the two endpoints. The forward and
reverse barriers were 42.971 and 4.605 meV. The same two move-atom choices
gave the counts below. Reversing the reference changes the field.

| Direction | Core | Match radius | Validated atoms | Stored vectors | Largest omitted |
|---|---:|---:|---:|---:|---:|
| Forward | 105 | 15 Å | 3,493 | 3,491 | 0.000668 Å |
| Reverse | 103 | 9 Å | 3,493 | 2,754 | 0.000493 Å |

On this forward field, 472 atoms beyond 10 Å moved more than 0.02 Å.
A bound of 0.0001 Å² on total omitted squared motion alone would still
discard 45 vectors above the 0.001 Å execution threshold. The additional
per-vector rule protects all 45. Removing the mean translation left both
counts unchanged. The omitted fractions of squared motion were 0.000019%
forward and 0.079% in reverse. These fractions describe storage, not a
bound on barrier error.

**Implications for basins.** This one event requires nearly the full
field forward and a full-cell map both ways. A larger box can accommodate
a wider sphere, but the stationary point needs to be checked again.
Padding to 20³ with one loop and 16,037 mobile atoms led both guesses to
a point with positive lowest internal curvatures. The original saddle
cannot be assumed to transfer. In 32³ with 65,573 atoms, the first
curvature solve exhausted its budget. A separate check on that saved
root reproduced its force and energy. The lowest two internal curvatures
were +0.02306 and +0.02912 eV/Å² after projecting out translation. Both
residuals were below 0.00000225 eV/Å² at both difference steps. These
larger-cell points give no glide barrier. Other paths remain possible.

### Can the same small-box glide be reconstructed from a second image?

A geometry check gave the two saved 12³ images a shared reference in
one atom frame. We stored each image and queried the other in both
directions at both move atoms. With `orientation = any`, all eight
lookups proposed starts. A cubic reflection that permuted the axes,
combined with translation and atom renumbering, preserved the result. The largest error in the actual proposed start
relative to the other full saddle was 0.003870 Å forward and 0.003935 Å
reverse. Both maxima came from retained atoms. The reverse entries
differed on 133 retained IDs. No omitted site needed more than 0.001 Å
in the other image. These tests supplied the identity and measured core
saddle. They check the mapping of one path without running refinement.

**Whole-cell coverage still permits collective differences.** In a
synthetic copy, moving 1,639–1,640 distant sites by alternating ±0.0199 Å
preserved the proposal, even though the norm of the combined change
was about 0.806 Å. At ±0.0201 Å the map refused it. The 0.02 Å check
applies per atom. The frequency and physical effect of such changes are
unknown. Check the refined saddle, both endpoints and both energy drops.
A match alone cannot establish basin equivalence. Leave basin reuse off.

### Five known pairs in the small cell

The [full-cell catalogue control](https://github.com/Kerrator/ai-workflow-engineering/blob/18d4219b48520b7dc91bb2c1eeb909cc384671f4/workflows/pykmc-local-basins/checks/whole37-protocol.md)
supplies five paired templates. For each direction, centre the 6.5 Å core
on the largest initial-to-saddle mover. Use `rnei = 3.46` Å and an execution
threshold of 0.001 Å. Read each pair of numbers as forward / reverse.
Each row represents one known pair. All ten maps cover 3,493 sites.

| Forward ID | Match radius (Å) | Saddle vectors | Additional sites with product motion |
|---|---:|---:|---:|
| 96 | 14 / 14 | 3,360 / 3,079 | 93 / 372 |
| 98 | 15 / 11 | 3,488 / 2,870 | 3 / 621 |
| 100 | 14 / 14 | 3,463 / 3,438 | 23 / 49 |
| 102 | 8 / 9 | 2,734 / 2,788 | 92 / 62 |
| 104 | 16 / 14 | 3,259 / 3,419 | 212 / 52 |

The last column counts atoms moving over 0.001 Å from that direction's
source to its product outside the retained saddle sites. Recompute the
endpoints from the refined saddle. Using the saddle field as a complete
record of the product would miss motion in every direction.

**Would another centre help?** Even without the core, accuracy budget
or neighbour shell, the 0.001 Å threshold alone puts 532–1,643 vectors
beyond the half-width of 16.889 Å from the largest mover. Trying every
atom as the centre leaves 373–1,628 vectors outside at best, depending
on direction. The smallest covering radii are 21.20–27.70 Å.

An unrestricted centre also falls short. Divide the cell into 12³ equal
cubes. Each sphere of radius half the cell width is contained in one at
the nearest midpoint with its radius enlarged by half a cube diagonal
(to 19.326342 Å). Even the best enlarged sphere leaves at least 80
above-threshold vectors outside in every direction. For this small box,
support outside a single matching sphere is essential to keep the
protected motion. This says nothing about which vectors control the
endpoint or whether a different box has the same saddle.

The 10 Å direct store refused six directions. The four it admitted
omitted 1,357–2,099 exterior vectors each between 0.001 and 0.02 Å.
The adaptive store retained 31,898 vectors. Replaying the same geometries
with both index formats gave identical mapped vectors. On this 64-bit
build, masks reduced the sum of ten entry sizes from 2,231,876 to
2,011,622 bytes (9.87%). Sparse fields that use indices save nothing.
This measures entry storage only. These checks used no live events.

These measurements used no basins. Starts for ordinary events and
local exit refinement can be used
[alongside local basins](adaptive_event_cache.md#alongside-local-basins).
Before using them to infer basin kinetics, compare each direction
at distinct visited minima, verify the saddle and both connected states,
and reconcile internal transitions, exit multiplicities and total rates
with ordinary calculations. Matching the same saved field twice does
not establish transfer to another minimum.
