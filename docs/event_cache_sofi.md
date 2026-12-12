# Volume-Level SOFI Symmetry for the Event Cache

Design note for Phase 1 of issue #298 (event cache scope), for decision before adoption.

## 1. What pyKMC already covers

1. **Per-event local SOFI** (`pykmc/symmetries.py:unique_symmetries`, called in `pykmc/event_table.py:588-594, 632-638`): each new generic event runs `ira_mod.SOFI().compute` on the `rcut` sphere centred on the *single moving atom* (`sym_thr` default `0.01` A, dedup via `np.allclose(atol=1e-2)`). In `Refinement.refine_single`, pyKMC then maps each generic event via IRA PSR to every atom sharing its `event_id` and applies those local symmetries.
   - *Limit:* around one moving atom, SOFI sees only the site stabiliser ($C_{3v}$ 6 vs $O_h$ 48 for a bcc monovacancy; $C_s$ 2 vs $D_{3d}$ 12 for a 1NN divacancy; $C_{2v}$ 4 vs $D_{4h}$ 16 for a 2NN divacancy; $C_1$ 1 vs $D_{4h}$ 16 for a rim atom of the 37-SIA loop). It cannot relate events centred on *different* atoms of a defect volume.
2. **Event cache `orientation = any`** (`pykmc/event_cache.py`): already matches rotated and mirrored copies of a stored entry across sites (including different atoms of the same defect and later translated steps) using its own geometric solver (`Turns`: seed pairs, Kabsch fits, branch-and-bound `Floors`, minimax HiGHS LPs). Because `store()` checks `_find()` first, `orientation = any` already deduplicates an entire orbit to **one stored entry** per reference event when `centre = move_atom` and `lookup_centre = stored`.

## 2. What volume-level SOFI adds beyond that

Across pyKMC, the real value of volume-level SOFI splits into four items:

- **(a) Search-push pruning** *(outside event cache)*: skip ARTn/dimer initial searches on symmetry-equivalent atoms/directions of the same defect volume, or discard searches whose saddle lands in a known orbit.
- **(b) One saddle refinement + one Hessian/prefactor per orbit** *(outside event cache, ties to #269)*: in `Refinement.execute()`, all sites of a step are currently submitted into `all_futures` before any completes and calls `store()`, so cold-step refinements still run for every equivalent site (e.g. all 8 vacancy neighbours or all 16 loop sites). Orbit-level grouping in the refinement scheduler is what eliminates those refinements and redundant HTST Hessians.
- **(c) Rate multiplicity for extended defects** *(outside event cache)*: on extended defects (e.g. 37-SIA `<100>` loop, $D_{4h}$ 16 ops), per-atom local clusters miss the volume symmetry ($C_1$) and slightly distorted rim sites can split into distinct graph IDs; volume-level SOFI recovers the full orbit multiplicity from one representative.
- **(d) Event-cache keys and matching beyond `orientation = any`** *(this Phase 2 change)*: compute the defect volume's point group $G = \{M_g\}$ ($\le 48$ ops) once per step (~1-36 ms), canonicalize stored entries over $G$, and match/map cached events directly using $G$ (filtered by lead displacement) instead of running `orientation = any`'s per-entry seed-pair/LP search. This also works with `centre = midpoint` (which `orientation = any` refuses).
  - **Honest assessment:** this cache-only change **does not cut the refinement count** (`Refinement.execute()` still submits every site of a step before any `store()` completes). On the 3-step seeded `Fe_bcc_1999at_monovacancy` (`py_artn`, `audit = True`, `seed = 2`) smoke, `orientation = same` gave 8 hits / 10 entries / 10 refinements, whereas `orientation = any` and `symmetry = sofi` gave the **exact same counts: 8 hits / 2 entries / 10 refinements** (`worst_audit_error = 2.38e-7` eV; SOFI found `Oh` 48 in 6.1 ms and `D3d` 12 in 2.8 ms, avg 5.0 ms/call). Whether `_pair_sofi` is faster than `orientation = any`'s seed-pair/LP matcher is **unmeasured** (not benchmarked here). Beyond `centre = midpoint` support, the cache-only flag adds little over `orientation = any`; the major computational savings lie in **(a)-(c)**.

## 3. Minimal cache integration (default off)

- **Config (`pykmc/config.py`, `EventCacheConfig`):**
  - `symmetry: Literal["none", "sofi"] = "none"` (default off; byte-identical path when `"none"`).
  - `sofi_sym_thr: float = 0.1` (`0 < sofi_sym_thr <= 0.5` A, Hausdorff threshold for SOFI).
  - `sofi_cut_radius: float = 4.4` (`> 0` A, union-of-spheres cut around defect atoms; 4.4 A sits in the bcc Fe 3NN/4NN gap).
  - **Named config refusals** (when `enabled = True` and `symmetry = sofi`): refuse `orientation != "same"` (redundant with `Turns`), `lookup_centre != "stored"`, `[AtomicEnvironment] style = graph` (cannot label `"crystal"` atoms), `search = True` under dimer audit, or `2 * sofi_cut_radius >=` periodic cell width.
- **Volume extraction (`pykmc/symmetries.py`):**
  - `compute_volume_symmetries(positions, types, defect_atoms, cell, pbc, cut_radius, sym_thr)`: clusters `defect_atoms` (non-`"crystal"` atoms from `AtomicEnvironment`) into connected components within `2 * cut_radius` (PBC minimum-image, guaranteeing disjoint cluster cuts), unwraps each cluster via BFS, sets **origin = centroid of the cluster's defect atoms** (guaranteed to lie on all mirror planes for symmetric defects, unlike an inserted-atom subset), cuts the union of spheres of radius `cut_radius`, calls `ira_mod.SOFI().compute(..., origin=0)`, and verifies every returned matrix maps the cut bijectively onto itself within `sym_thr`.
  - **Self-checks and named runtime refusals** (falling back safely to identity `{I}` and logged when non-zero): `no_defect_atoms`, `all_atoms_noncrystal`, `cluster_spans_cell`, `volume_spans_cell`, `not_finite`, `too_few_atoms`, `sofi_failed` / `sofi_overflow` (400-op buffer), `invalid_group_order` (`n_sym` not in `{1, 2, 3, 4, 6, 8, 12, 16, 24, 48}` or inconsistent with unique matrices), `non_orthogonal`, `cut_mapping_failed`, `overlapping_cuts`.
- **Cache hook (`pykmc/event_cache.py`, 1 guarded call in `pykmc/refinement.py`):**
  - `Refinement.execute()` calls `event_cache.set_volume_symmetry(positions, types, env_ids)` once per step *only* when `event_cache.symmetry == "sofi"` and logs any refusals. Zero edits to `kmc.py` and `event_table.py`.
  - On `store()`: canonicalizes `(positions, final_displacements, saddle_displacements, centre)` by the deterministic `canon_op` in the site's own volume SOFI group $G$ (held `"search"` entries remain site-bound until `release()`), and stores `canon_op` on `Entry` (never mixing op sets across clusters).
  - On `_find()` / `lookup()`: filters candidate `op` in the site's own volume group $G$ (plus `canon_op.T` if absent, so a canonicalized entry still matches its own unrotated orientation on a `C1` fallback) by lead final displacement, checks exact pairing (`position_tol`, species bijection, `COPY_ATOL`), optionally performs one Kabsch `_handed_fit` when the volume has slight noise (still strictly gated on `position_tol` and `COPY_ATOL`), breaks ties by the same geometry-only `Solution` key as `orientation = any`, and maps `saddle_displacements @ op` back to the site.
  - Step telemetry (emitted *only* when `symmetry == "sofi"`): `sofi_hits`, `sofi_calls`, `sofi_group_sizes`, `sofi_point_groups`, `sofi_time_ms`, and `sofi_refusals` (when non-zero).

## 4. Origin and tolerance rules

- **Origin:** centroid of all non-crystal atoms in each connected defect cluster (never a labelled subset such as inserted atoms alone, which can sit off a mirror plane and silently halve the group).
- **Tolerance:** `sofi_sym_thr` should be ~6x the per-component position noise (`0.1` A default for relaxed minima; up to `0.3` A for force-limited states; hard cap `0.5` A to avoid merging distinct structures or hitting SOFI's 400-op cap). Every cache hit still enforces `position_tol` and `COPY_ATOL` on the full cache sphere, so a loose `sofi_sym_thr` cannot create a false cache hit.

## 5. Open decisions for Stephen

1. **Adopt in EventCache or focus directly on (a)-(c)?** Since `orientation = any` already gives the same hit/entry counts for `centre = move_atom`, and any lookup-time difference is unmeasured, decide whether to keep `[EventCache] symmetry = sofi` (for `centre = midpoint` support) or move directly to orbit-level refinement/prefactor grouping (b) and search pruning (a), reusing `compute_volume_symmetries`.
2. **Within-step orbit deduplication in `Refinement.execute()`:** submitting one representative per volume SOFI orbit in cold steps (b) requires touching `Refinement.execute()`'s batching/future fan-out; approve scope before changing refinement scheduling.
3. **Cut shape for extended loops:** union of spheres (`4.4` A) has small boundary margins (0.006-0.038 A) on the 37-SIA loop compared to a centroid sphere/cylinder (0.12-0.30 A); decide whether a `sofi_cut_style = union | sphere` option is warranted after measuring on rung 3.
4. **Noisy start states (`sofi_sym_thr`):** rung-3 ARTn endpoints can sit 0.24 A off the relaxed loop (requiring `0.3` A); confirm whether `0.1` A default + user override up to `0.5` A is right, or whether auto-stepping should be avoided.

## 6. ARTn push de-duplication (proposal, not implemented)

- **Rule:** within one active volume, using the state's volume SOFI operations $G = \{M_g\}$, skip a candidate initial ARTn push *only* if a symmetry-equivalent push with **both the same direction and the same size** (the full push displacement vector / magnitude matching within tolerance after mapping by an operation $M_g \in G$) has already been tried for that state. Pushes along a symmetry-equivalent direction with a **different size** (different push magnitude) are *still sent*, because a larger or smaller push can escape into a different basin/saddle.
- **Where it plugs in:** push generation in event search (`EventSearch`), keyed per KMC state (cleared whenever the minimum changes).
- **What it needs:** (1) the per-state volume SOFI operations already computed by `pykmc.symmetries.compute_volume_symmetries`, and (2) explicit tolerances for "same direction" (angular or vector-component tolerance) and "same size" (push-magnitude tolerance).
- **Status:** proposal only (no code); pending Stephen's confirmation before implementation.
