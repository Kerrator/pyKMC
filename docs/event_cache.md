# Event Cache

The cache starts empty and is off by default. With `enabled = True`,
`strategy = direct` is the original behaviour described below.
The [experimental adaptive strategies](adaptive_event_cache.md) use
stored displacements to start a new Python ARTn refinement. Use
`adaptive_check` to compare starts while retaining the ordinary result.

## Direct reuse

The direct cache keeps refined events in memory for one run and reuses them at other sites.
When a refinement converges an event at a site, the cache stores the species and positions of every atom within the event's radius of its centre, relative to the move atom, with the saddle displacements and the barrier.
Before a later refinement of the same reference event is submitted, the cache is asked for an entry whose atoms pair one to one with the atoms around the new site.
On a hit the event goes into the active table with the cached saddle and barrier, and no refinement runs unless `audit` is on (below), when the refinement only checks the cached barrier.

For a diagnostic on vacancies, dumbbells or loops, see [Checking the event cache in bcc Fe](fe_event_cache.md).

The settings are in the `[EventCache]` section; every key is listed in [KMC Parameters](parameters.md).

```INI
[EventCache]
enabled = True
strategy = direct
radius = 10.0
position_tol = 0.02
audit = False
```

The code is `pykmc/event_cache.py`. The refinement asks the cache before each refinement and stores each refined event; the KMC step hands over the step's searches and the executed events.

---

## Where entries come from

- **Refined events** (always): each refined event that passes the energy check is offered to the cache.
- **`search`**: an event search of the step also gives an entry, at its own move atom and under the reference row and copy it is. The refinement of that row at that atom in the same step is then a hit. Until the step's searches are released, the entry serves only its own site and the copy it was stored as (no copy only no copy). After the release it serves wherever it pairs, ahead of a reverse entry, and later searches that pair with it count as duplicates.
- **`reverse`**: an executed event refined in the step it is executed in also gives an entry, its reverse, at the state it leads to and under the backward reference row: the same saddle, and the executed barrier less the energy difference of the two minima. A cache hit (unless `reverse_from_hits`), a recycled refinement or an unrefined row gives none, and is counted (`reverse_not_stored_hit`, `reverse_not_stored_recycled`, `reverse_not_stored_unrefined`).
- **`reverse_from_hits`** (with `reverse`): an executed event that was itself a cache hit gives a reverse too.

## Centres and spheres

Positions are always compared relative to the move atom, so a hit is a translation that brings the two move atoms together. The centre only decides which atoms are compared.

- `centre = move_atom`: the sphere is centred on the move atom at the initial minimum.
- `centre = midpoint`: the centre is the mean, weighted by displacement length, of the points halfway along the final displacements of the rcut atoms the mapped reference event moves by more than `saddle_disp_thr`. A centre a radius or more from the move atom, or set by an atom outside the atoms held around the site, is out of reach, and the event is not stored.

An entry keeps its centre relative to its move atom and the radius of its sphere: `radius`, raised to `rcut` plus the centre's distance from the move atom (plus a slack of 1e-9 A) when that is larger, so no rcut atom is outside, one at exactly `rcut` included.
With a midpoint centre the atoms held around a move atom reach twice as far, and an event whose sphere would reach further, or across half the cell, is not stored (`not_stored_outside`).

A lookup takes the site's sphere in one of two ways (`lookup_centre`):

- `stored`: around each entry's own centre, with the entry's radius. The two spheres cannot differ by how the centre was worked out at each site, and every atom must pair.
- `mapped`: around the site's own centre, worked out from the reference event mapped onto it as at the store. The two centres then differ a little, and atoms near the surface of either sphere may go unpaired. The edge band is `position_tol`, plus the distance between the two centres, plus the difference of the two radii: an atom deeper than that has its partner inside the other sphere whatever the offset. Centres more than 0.1 A apart do not pair, so the band stays thin. An unpaired atom counts as not moved on the other side: its final displacement may not exceed the copy tolerance (below), and an unpaired atom the saddle displaces by more than `position_tol` refuses the pairing. Below that, a hit leaves it at the minimum, as for an atom outside the sphere at the store.

## When two sites pair

With `lookup_centre = stored`, a pairing exists when every stored atom has a current atom of the same species closer than `position_tol`, no current atom is left unpaired, and no component of the final displacements differs by more than 0.01 A. With `mapped`, atoms in the edge band of either sphere may also go unpaired, as above.
The final displacements tell the symmetric copies of one reference event apart; 0.01 A is the tolerance `pykmc.symmetries.unique_symmetries` tells copies apart with.

At the store, every atom inside the sphere that the saddle displaces by more than `saddle_disp_thr` is kept. Outside it, an atom displaced by more than `position_tol` refuses the event; smaller displacements there are below what the cache resolves and are left out (`stored_outer_dropped`). A hit leaves those atoms at the minimum.

## Rotated and mirrored copies (`orientation = any`)

With `orientation = any` an entry may also be turned about the centre: a rotation, a mirror, or both. It is built for `centre = move_atom` and `lookup_centre = stored` only: with `enabled = True` the config refuses any other combination, and a config that skips validation reaches the cache constructor, which raises `NotImplementedError`. It is meant for `position_tol` up to about 0.25 A: the pairing of a turned entry comes from the nearest site atoms, which needs the site atoms well over twice `position_tol` apart.

**Starting turns.** The turns come from the atom positions, as in SOFI (Gunde et al., J. Chem. Phys. 161, 062503 (2024)).
When an entry is stored, up to three pairs of its atoms near the centre, not in line with it, are kept as seeds. A first atom with the fewest atoms of its species at its distance from the centre comes first: it has the fewest site candidates. Its partner leaves the fewest candidate pairs, preferring one more than 30 degrees off the line. Each seed atom lies at least five `position_tol` from the centre, and its partner at least five `position_tol` off the line, so noise within `position_tol` turns the frame they fix by a bounded angle.
At a lookup, every pair of site atoms with the species, the distances from the centre and the distance apart of a seed's atoms gives two starting turns, a rotation and its mirror image. A starting turn that carries the entry's atom with the largest final displacement onto no site displacement like it is dropped, and starting turns of all the seeds that agree to 1e-6 are tried once.
An entry with no two atoms out of line with the centre has no seeds and gets no turns; the step record counts those entries (`entries_without_turns`).

**Inner atoms first.** Each starting turn is checked first on the 18 atoms nearest the centre (with the rest of that shell) and the atoms the final positions move. It pairs them with the nearest site atoms; the starting turns with the same pairing and hand form a group. The candidates are the starting turn itself, the least-squares fits (Kabsch, keeping the starting turn's hand) of the positions alone and of the positions with the final displacements, and, when none of those fits, a minimax fit, unless re-weighted fits show that no turn fits.
A candidate that pairs the inner atoms within the tolerances is checked on the whole sphere, with the least-squares fits over the whole sphere (and, when none of those fits, a minimax fit over it) as further candidates. A group with no hit is paired again from its fit and fitted once more, if the inner atoms keep their pairing.
A turn is a hit under the conditions of an unturned one, and the unturned entry is a candidate too. The saddle displacements of a hit are the stored ones turned by it.

**Picking one hit.** The entries of a reference row are tried in the order they were stored, and the first that pairs serves; with `search` on, a search entry that pairs is served ahead of a reverse entry that paired first. Of the hits of that entry's turns, one is picked by a key that is a function of the geometry only, never of the order of the atoms:

1. the largest position error, then the largest final-displacement component error, both rounded to 1e-4 A;
2. rotations before mirrors;
3. the turn's distance from no turn (rounded to 1e-6);
4. the turned saddle: the moved atoms' turned positions and turned saddle displacements, rounded to 1e-4 A and sorted;
5. the turn itself, rounded to 1e-6.

The group of the best candidate (by its errors on the inner atoms, then hand and distance from no turn) is checked on the whole sphere first, then the others together, less those whose lower bounds (below) put every hit they can give behind the best so far. So the hit picked is the best of all the groups'. An unturned pairing whose errors round to zero is picked at once, as no turn can beat it. A value within rounding of half a grid step can still round either way.

### Lower bounds on a group's hits

A group's hits are turns of its hand that keep its pairing of the inner atoms, whatever pairs the other atoms. Over the m inner atoms (positions x, final displacements f) and their site partners (y, g), a hit R with position error P and final-displacement component error F has:

- P at least the weighted root mean square of |x R - y| under any weights summing to one, so at least its least value over the turns, which the weighted least-squares fit gives (uniform weights, then two of Lawson's re-weightings);
- J, the least value over the turns of the sum of |x R - y|^2 + w |f R - g|^2, at most m P^2 + 3 k w F^2, where k inner atoms have a final displacement in the entry or at the site (w is 1, 100 and 10,000 times (`position_tol` / 0.01 A)^2);
- R within (sqrt(m) P + sqrt(S)) / sqrt(l) (Frobenius) of the least-squares turn R0 of the positions, whose sum of squares is S, where l is the least eigenvalue of the sum of x^T x; so |R - 1| is at least |R0 - 1| less that.

A hit whose position error rounds to the best's or less has P at most half a grid step above it, which bounds F and |R - 1|. The cheap bounds come first; the re-weighted fits and J only for the groups those leave open.

### Minimax fit and the no-turn certificate

The minimax fit makes the largest error least, by linear programs. About the current turn, each distance of an atom from its partner (over `position_tol`, to first order) and each component difference of the final displacements (over 0.01 A) is linear in a small rotation. The rotation within a trust region that makes the largest least is taken if it lowers the largest exact error; if not, the region shrinks. It stops at the first turn that is a hit, or after eight programs. The first program looks at rotation vectors about the least-squares turn with each component within 0.05 rad, so its rotation angle can reach sqrt(3) times 0.05 rad. Rows that cannot reach the largest within the region are left out and the rest are sorted by value, so the order of the atoms matters only where rows tie to 1e-12.

Before a minimax fit, re-weighted fits look for proof that no turn fits. Under a hit every distance over `position_tol` is below 1, and every final-displacement difference over sqrt(3) times 0.01 A at most 1; so is any weighted mean of their squares, and so is the least of that mean over the turns, which the weighted least-squares fit gives. Lawson's re-weighting (each weight times its term) over eight fits looks for a mean above 1.

## Refusals and counts

The step record (`pykmc.info`, `event_cache_info`) counts hits, misses and every store outcome: `stored`, `stored_outer_dropped`, `not_stored_outside`, `not_stored_duplicate` and `not_stored_full`. A duplicate is refused before a full cache. Entries from a search, a reverse or a reverse hit are counted under their own prefix (`search_stored`, `reverse_not_stored_outside`, ...), so the counts of refined events keep their meaning. Counts that are rarely non-zero are written only when they are not zero.

- A non-finite position, final displacement or supplied saddle displacement makes a lookup miss, and the event is not stored (`not_stored_not_finite`). A non-finite reference row barrier is refused before matching (`lookup_refused_barrier_not_finite`). Neither case serves a cached event.
- With `[frozen_atoms]`, a hit moves exactly the site atoms its saddle displacements are mapped onto; when one of them is frozen, the lookup is refused (`lookup_refused_frozen`) and the event is refined, which never moves a frozen atom. Frozen atoms the hit leaves at the minimum do not refuse it: like any other difference between two sites, a frozen atom at one site and a free one at the other changes the barrier only as far as the audit shows.
- A cached event that fails endpoint validation counts `failed_cached` (and `failed_cached_<source>`), and the entries of its reference row go at once. Removed entries other than the one that served the event count as `purged_collateral`; when the serving entry is not known, all of them count as `purged_unattributed`. The entries of a purged reference row go too (`purged`).
- With `orientation = any`, `turned_hits` counts the hits that needed a turn. These are not a `same` run's misses: that run stores the turned copies this one refuses as duplicates.
- With `audit`, the run attempts a fresh refinement for each hit and still uses the cached event. Successful comparisons count as `audited`. Only those comparisons contribute to `audit_errors`, which lists [atom, reference event, absolute barrier error in eV], and to `worst_audit_error`. With `orientation = any`, `audit_records` also gives the source and whether the hit was turned. A failed audit increments `audit_failed`. It gives no numeric error and does not replace the hit. Audit does not check endpoint connectivity.
