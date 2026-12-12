"""Tests for volume-level IRA SOFI symmetry and its EventCache integration."""

from __future__ import annotations

import concurrent.futures
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

import pykmc.symmetries as sym_mod
from pykmc.atomic_environment import AtomicEnvironment
from pykmc.config import EventCacheConfig, IraConfig
from pykmc.event_cache import EventCache
from pykmc.event_table import EventRefinementOutput
from pykmc.refinement import Refinement
from pykmc.result import Ok
from pykmc.symmetries import compute_volume_symmetries
from pykmc.utils.geometry import minimum_image

A0 = 2.8553  # bcc Fe lattice parameter, A
CELLS = 8  # 8 x 8 x 8 cubic cells (1024 sites, box = 22.8424 A)
RNEI = 3.46  # bcc Fe CNA neighbor cutoff, A


def _bcc_with_vacancies(
    vacancies_frac: list[tuple[float, float, float]],
    cells: int = CELLS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build a periodic bcc Fe supercell with the listed vacancy sites removed."""
    grid = np.array(
        [[i, j, k] for i in range(cells) for j in range(cells) for k in range(cells)],
        dtype=float,
    )
    sites = np.concatenate([grid, grid + 0.5]) * A0
    keep = np.ones(len(sites), dtype=bool)
    vac_coords = [np.array(v, dtype=float) * A0 for v in vacancies_frac]
    for vac in vac_coords:
        keep &= np.linalg.norm(sites - vac, axis=1) > 1e-6
    positions = sites[keep]
    cell = np.eye(3, dtype=float) * cells * A0
    pbc = np.array([True, True, True])
    types = np.array(["Fe"] * len(positions))

    box = [cell[0, 0], cell[1, 1], cell[2, 2]]
    tree = cKDTree(positions % np.array(box), boxsize=box)
    nl = tree.query_ball_point(positions % np.array(box), RNEI)
    for i, nbrs in enumerate(nl):
        if i in nbrs:
            nbrs.remove(i)
    ae = AtomicEnvironment(style="cna", neighbors_list=nl)
    return positions, cell, pbc, types, ae.atomic_environment_list


def _defect_indices(env_ids: list[str]) -> np.ndarray:
    """Return full-system indices of non-crystal atoms."""
    return np.array([i for i, eid in enumerate(env_ids) if eid != "crystal"], dtype=int)


def _assert_matrices_map_cut_onto_itself(
    positions: np.ndarray,
    types: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    vol: sym_mod.VolumeSymmetry,
    tol: float = 1e-6,
) -> None:
    """Verify every symmetry matrix in ``vol`` bijectively maps its cut onto itself."""
    rel_cut, _ = minimum_image(positions[vol.cut_atoms] - vol.origin, cell, pbc)
    cut_types = types[vol.cut_atoms]
    tree = cKDTree(rel_cut)
    eye = np.eye(3)
    for mat in vol.matrices:
        np.testing.assert_allclose(mat.T @ mat, eye, atol=1e-6)
        dists, idx = tree.query(rel_cut @ mat.T, distance_upper_bound=tol)
        assert np.all(np.isfinite(dists))
        assert len(np.unique(idx)) == len(rel_cut)
        assert np.all(cut_types[idx] == cut_types)


def test_bcc_fe_single_vacancy_sofi_oh_48() -> None:
    """Volume-level SOFI on a bcc Fe single vacancy returns Oh with 48 orthogonal operations that each map the cut onto itself about the vacancy centroid.

    Gap: lint and the examples ratchet never call volume-level SOFI or verify
    the point-group order, defect-centroid origin, and bijective cut mapping on
    a single vacancy.
    """
    vac = (4.0, 4.0, 4.0)
    positions, cell, pbc, types, env_ids = _bcc_with_vacancies([vac])
    defects = _defect_indices(env_ids)
    assert len(defects) == 14  # 8 1NN + 6 2NN non-bcc atoms

    volumes = compute_volume_symmetries(
        positions, types, defects, cell, pbc, cut_radius=4.4, sym_thr=0.1
    )
    assert len(volumes) == 1
    vol = volumes[0]
    assert vol.refusal is None
    assert vol.point_group == "Oh"
    assert vol.n_sym == 48
    assert vol.matrices.shape == (48, 3, 3)
    np.testing.assert_allclose(vol.origin, np.array(vac) * A0, atol=1e-6)
    np.testing.assert_allclose(vol.matrices[0], np.eye(3), atol=1e-12)
    _assert_matrices_map_cut_onto_itself(positions, types, cell, pbc, vol, tol=1e-6)


def test_bcc_fe_1nn_divacancy_sofi_d3d_12() -> None:
    """Volume-level SOFI on a bcc Fe 1NN divacancy returns D3d with 12 orthogonal operations that each map the cut onto itself about the divacancy midpoint.

    Gap: no examples-ratchet entry runs a 1NN divacancy or verifies volume-level
    SOFI cut-mapping on overlapping vacancy shells.
    """
    v1, v2 = (4.0, 4.0, 4.0), (4.5, 4.5, 4.5)
    positions, cell, pbc, types, env_ids = _bcc_with_vacancies([v1, v2])
    defects = _defect_indices(env_ids)
    assert len(defects) == 20

    volumes = compute_volume_symmetries(
        positions, types, defects, cell, pbc, cut_radius=4.4, sym_thr=0.1
    )
    assert len(volumes) == 1
    vol = volumes[0]
    assert vol.refusal is None
    assert vol.point_group == "D3d"
    assert vol.n_sym == 12
    assert vol.matrices.shape == (12, 3, 3)
    expected_origin = 0.5 * (np.array(v1) + np.array(v2)) * A0
    np.testing.assert_allclose(vol.origin, expected_origin, atol=1e-6)
    np.testing.assert_allclose(vol.matrices[0], np.eye(3), atol=1e-12)
    _assert_matrices_map_cut_onto_itself(positions, types, cell, pbc, vol, tol=1e-6)


@pytest.mark.parametrize("centre", ["move_atom", "midpoint"])
def test_sofi_event_cache_symmetric_image_round_trip(centre: str) -> None:
    """Storing one two-atom 1NN divacancy hop hits all 12 D3d images (including self and spectator atom), deduplicates all 12 to one entry, and misses a same-length hop outside the orbit.

    Gap: the examples ratchet does not enable `[EventCache] symmetry = sofi`,
    and its audit checks barriers only, not all 12 orbit images, two-atom
    saddle mapping, or rejection of an out-of-orbit same-length hop.
    """
    v1, v2 = (4.0, 4.0, 4.0), (4.5, 4.5, 4.5)
    positions, cell, pbc, types, env_ids = _bcc_with_vacancies([v1, v2])
    v1_pos = np.array(v1) * A0

    # Base hop: 1NN atom at v1 + (0.5, -0.5, -0.5)*a0 hops into v1.
    hop0 = np.array([-0.5, 0.5, 0.5]) * A0
    src0 = v1_pos - hop0
    atom0 = int(np.argmin(np.linalg.norm(positions - src0, axis=1)))
    # Asymmetric spectator atom off the (01-1) mirror plane so all 12 D3d ops
    # generate 12 distinct two-atom events (trivial stabiliser).
    spec0_pos = src0 + np.array([0.0, 1.0, 0.0]) * A0
    spec0 = int(np.argmin(np.linalg.norm(positions - spec0_pos, axis=1)))
    spec_final0 = np.array([0.05, -0.08, 0.02])
    spec_saddle0 = np.array([0.03, -0.04, 0.01])

    cache = EventCache(
        EventCacheConfig(
            enabled=True,
            radius=6.0,
            centre=centre,
            orientation="same",
            symmetry="sofi",
            sofi_sym_thr=0.1,
            sofi_cut_radius=4.4,
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=pbc,
        rcut=4.5,
    )
    vols = cache.set_volume_symmetry(positions, types, env_ids=env_ids)
    assert len(vols) == 1 and vols[0].n_sym == 12
    vol = vols[0]

    ref = 3

    def make_event(
        move_atom: int,
        move_hop: np.ndarray,
        spectator: int,
        s_final: np.ndarray,
        s_saddle: np.ndarray,
    ):
        sp = cache.sphere(positions, types, move_atom)
        final = np.zeros_like(sp.positions)
        final[sp.local([move_atom])[0]] = move_hop
        final[sp.local([spectator])[0]] = s_final
        saddle = np.zeros_like(positions)
        saddle[move_atom] = 0.5 * move_hop
        saddle[spectator] = s_saddle
        return sp, final, saddle

    sp0, final0, saddle0 = make_event(atom0, hop0, spec0, spec_final0, spec_saddle0)
    cache.store(ref, sp0, sp0.indices, final0, saddle0, barrier=0.61)
    assert len(cache) == 1

    # Generate and verify ALL 12 D3d images (including the just-stored event).
    rel_src0 = positions[atom0] - vol.origin
    rel_spec0 = positions[spec0] - vol.origin
    distinct_images: set[tuple[int, int]] = set()
    turned_count = 0
    for mat in vol.matrices:
        img_src = vol.origin + rel_src0 @ mat
        img_spec = vol.origin + rel_spec0 @ mat
        _, d_src = minimum_image(positions - img_src, cell, pbc)
        _, d_spec = minimum_image(positions - img_spec, cell, pbc)
        t_atom = int(np.argmin(d_src))
        t_spec = int(np.argmin(d_spec))
        assert d_src[t_atom] < 1e-6 and d_spec[t_spec] < 1e-6
        distinct_images.add((t_atom, t_spec))

        t_hop = hop0 @ mat
        t_sfinal = spec_final0 @ mat
        t_ssaddle = spec_saddle0 @ mat
        sp_t, final_t, saddle_t = make_event(t_atom, t_hop, t_spec, t_sfinal, t_ssaddle)

        hit = cache.lookup(ref, sp_t, sp_t.indices, final_t)
        assert hit is not None
        assert hit.barrier == pytest.approx(0.61, abs=1e-12)
        disp_by_atom = {
            int(a): d for a, d in zip(hit.atoms, hit.displacements, strict=True)
        }
        assert set(disp_by_atom) == {t_atom, t_spec}
        np.testing.assert_allclose(disp_by_atom[t_atom], 0.5 * t_hop, atol=1e-6)
        np.testing.assert_allclose(disp_by_atom[t_spec], t_ssaddle, atol=1e-6)
        if hit.turned:
            turned_count += 1

        # Every orbit image offered to store() must be refused as a duplicate.
        cache.store(ref, sp_t, sp_t.indices, final_t, saddle_t, barrier=0.61)
        assert len(cache) == 1

    assert len(distinct_images) == 12
    assert turned_count == 11  # 1 matches canonical orientation unturned, 11 turned

    # Same-length hop outside the D3d orbit (wrong <111> direction at atom0) must miss.
    non_orbit_hop = np.array([0.5, 0.5, 0.5]) * A0
    assert np.linalg.norm(non_orbit_hop) == pytest.approx(np.linalg.norm(hop0))
    sp_miss, final_miss, _ = make_event(
        atom0, non_orbit_hop, spec0, spec_final0, spec_saddle0
    )
    assert cache.lookup(ref, sp_miss, sp_miss.indices, final_miss) is None

    info = cache.take_step_info()
    assert info["entries"] == 1
    assert info["hits"] == 12
    assert info["misses"] == 1
    assert info["sofi_hits"] == 11
    assert info["not_stored_duplicate"] == 12
    assert info["sofi_calls"] == 1
    assert info["sofi_group_sizes"] == [12]
    assert info["sofi_point_groups"] == ["D3d"]
    assert info["sofi_time_ms"] >= 0.0


def test_refinement_execute_drives_sofi_volume_symmetry_and_dedups_orbit() -> None:
    """`Refinement.execute` calls `set_volume_symmetry`, deduplicating all 8 monovacancy hops to one entry on step 1 and serving all 8 from the cache on a shifted vacancy with zero engine calls.

    Gap: calling `EventCache.set_volume_symmetry` directly in tests would pass
    even if the production hook inside `Refinement.execute` were deleted.
    """
    vac1 = (4.0, 4.0, 4.0)
    positions1, cell, pbc, types, env_ids1 = _bcc_with_vacancies([vac1])
    v1_pos = np.array(vac1) * A0
    rcut = 4.5
    box = [cell[0, 0], cell[1, 1], cell[2, 2]]

    def build_env_and_nl(pos: np.ndarray, raw_env: list[str], vac_pos: np.ndarray):
        _, d_vac = minimum_image(pos - vac_pos, cell, pbc)
        first_nn = set(np.flatnonzero(np.abs(d_vac - np.sqrt(3) * 0.5 * A0) < 1e-4))
        # Label 1NN vacancy neighbours with a shared event_id and keep bulk "crystal".
        env_list = [
            "vac_1nn" if i in first_nn else ("vac_2nn" if e != "crystal" else "crystal")
            for i, e in enumerate(raw_env)
        ]
        tree = cKDTree(pos % np.array(box), boxsize=box)
        rcut_lists = [
            np.asarray(tree.query_ball_point(p % np.array(box), rcut), dtype=int)
            for p in pos
        ]
        nl = SimpleNamespace(get_neighbors=lambda kind, idx: rcut_lists[idx])
        ae = SimpleNamespace(
            atomic_environment_list=env_list,
            get_atoms_with_id=lambda eid: [
                i for i, e in enumerate(env_list) if e == eid
            ],
        )
        return nl, ae, sorted(first_nn)

    nl1, ae1, first_nn1 = build_env_and_nl(positions1, env_ids1, v1_pos)
    assert len(first_nn1) == 8

    # Build a single-row reference event for the 1NN -> vacancy hop from atom0.
    atom0 = first_nn1[0]
    nbr0 = nl1.get_neighbors("rcut", atom0)
    init0, _ = minimum_image(positions1[nbr0] - positions1[atom0], cell, pbc)
    hop0, _ = minimum_image(v1_pos - positions1[atom0], cell, pbc)
    move_local = int(np.where(nbr0 == atom0)[0][0])
    final0 = init0.copy()
    final0[move_local] += hop0
    saddle0 = init0.copy()
    saddle0[move_local] += 0.5 * hop0
    df_ref = pd.DataFrame(
        [
            {
                "idx_ref": 0,
                "event_id": "vac_1nn",
                "initial_positions": init0,
                "saddle_positions": saddle0,
                "final_positions": final0,
                "types": list(types[nbr0]),
                "energy_barrier": 0.65,
                "k": 1.0,
                "move_atom_idx": move_local,
                "sym_matrix": np.eye(3)[None, :, :],
                "sym_perm": np.arange(len(nbr0))[None, :],
            }
        ]
    )

    cache = EventCache(
        EventCacheConfig(
            enabled=True,
            radius=6.0,
            orientation="same",
            symmetry="sofi",
            sofi_sym_thr=0.1,
            sofi_cut_radius=4.4,
        ),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=pbc,
        rcut=rcut,
    )
    config = SimpleNamespace(
        frozen_atoms=None,
        atomicenvironment=SimpleNamespace(atom_coloring_mode="full", rcut=rcut),
        psr=SimpleNamespace(style="ira", matching_score_thr=0.3),
        ira=IraConfig(kmax_factor=2.0),
        eventsearch=SimpleNamespace(
            refine_style="partn",
            active_volume=False,
            refined_energy_thr=0.05,
        ),
        rateconstant=SimpleNamespace(T=300.0, k0=10.0),
        reconstruction=SimpleNamespace(saddle_disp_thr=0.001),
        partn=SimpleNamespace(r_delr_sad_thr=2.0),
        control=SimpleNamespace(recycle=False, refine_thr=0.0),
    )
    loggers = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        progress_bar=lambda *args, **kwargs: None,
    )

    class StubManager:
        def partn_refine(self, config, central_atom_idx, positions, types, saddle_idx):
            fut = concurrent.futures.Future()
            fut.set_result(
                Ok(
                    EventRefinementOutput(
                        central_atom_index=central_atom_idx,
                        saddle_positions=positions.copy(),
                        E_saddle=0.65,
                        refined="T",
                    )
                )
            )
            return fut

    def make_system(pos: np.ndarray):
        sys_obj = SimpleNamespace(
            positions=pos.copy(), types=types.copy(), cell=cell, pbc=pbc
        )

        def update_positions(new_positions, atom_idx=None):
            if atom_idx is None:
                sys_obj.positions = new_positions.copy()
            else:
                sys_obj.positions[atom_idx] = new_positions

        sys_obj.update_positions = update_positions
        return sys_obj

    # Step 1 (cold cache): Refinement.execute computes Oh (48) via the hook and
    # deduplicates all 8 refined hops down to 1 canonical entry.
    ref1 = Refinement(
        config,
        loggers,
        make_system(positions1),
        nl1,
        ae1,
        StubManager(),
        event_cache=cache,
    )
    ref1.execute(df_ref, total_energy=0.0)
    assert ref1.n_run == 8
    assert len(cache) == 1
    info1 = cache.take_step_info()
    assert info1["sofi_calls"] == 1
    assert info1["sofi_group_sizes"] == [48]
    assert info1["stored"] == 1
    assert info1["not_stored_duplicate"] == 7

    # Step 2 (vacancy shifted to another lattice site): all 8 neighbours hit the
    # single stored canonical entry with zero engine refinements submitted.
    vac2 = (4.5, 4.5, 4.5)
    positions2, _, _, _, env_ids2 = _bcc_with_vacancies([vac2])
    nl2, ae2, _ = build_env_and_nl(positions2, env_ids2, np.array(vac2) * A0)
    ref2 = Refinement(
        config,
        loggers,
        make_system(positions2),
        nl2,
        ae2,
        StubManager(),
        event_cache=cache,
    )
    ref2.execute(df_ref, total_energy=0.0)
    assert ref2.n_run == 0
    assert len(cache) == 1
    info2 = cache.take_step_info()
    assert info2["hits"] == 8
    assert info2["misses"] == 0
    assert info2["sofi_calls"] == 1
    assert info2["sofi_group_sizes"] == [48]


def test_sofi_flag_off_path_unchanged() -> None:
    """With default `symmetry = none`, `EventCache` skips SOFI, hits the stored event itself, misses rotated copies under `orientation = same`, and emits no `sofi_*` keys.

    Gap: the examples ratchet compares against recorded baselines only for
    enabled variants and would not catch stray `sofi_*` keys or accidental SOFI
    matching leaking into the default `symmetry = none` path.
    """
    vac = (4.0, 4.0, 4.0)
    positions, cell, pbc, types, env_ids = _bcc_with_vacancies([vac])
    v_pos = np.array(vac) * A0

    hop0 = np.array([0.5, 0.5, 0.5]) * A0
    atom0 = int(np.argmin(np.linalg.norm(positions - (v_pos - hop0), axis=1)))
    hop1 = np.array([-0.5, -0.5, -0.5]) * A0
    atom1 = int(np.argmin(np.linalg.norm(positions - (v_pos - hop1), axis=1)))

    cfg = EventCacheConfig(enabled=True, radius=6.0)
    assert cfg.symmetry == "none"
    cache = EventCache(cfg, saddle_disp_thr=0.001, cell=cell, pbc=pbc, rcut=4.5)
    assert cache.set_volume_symmetry(positions, types, env_ids=env_ids) == []

    sp0 = cache.sphere(positions, types, atom0)
    final0 = np.zeros_like(sp0.positions)
    final0[sp0.local([atom0])[0]] = hop0
    saddle0 = np.zeros_like(positions)
    saddle0[atom0] = 0.5 * hop0
    cache.store(1, sp0, sp0.indices, final0, saddle0, barrier=0.65)

    # Self-lookup of the just-stored event must hit cleanly.
    self_hit = cache.lookup(1, sp0, sp0.indices, final0)
    assert self_hit is not None
    assert self_hit.barrier == pytest.approx(0.65)
    assert self_hit.atoms.tolist() == [atom0]
    np.testing.assert_allclose(self_hit.displacements, [0.5 * hop0], atol=1e-12)

    sp1 = cache.sphere(positions, types, atom1)
    final1 = np.zeros_like(sp1.positions)
    final1[sp1.local([atom1])[0]] = hop1
    saddle1 = np.zeros_like(positions)
    saddle1[atom1] = 0.5 * hop1

    # Flag off with orientation = same must miss the inverted image and store it.
    assert cache.lookup(1, sp1, sp1.indices, final1) is None
    cache.store(1, sp1, sp1.indices, final1, saddle1, barrier=0.65)
    assert len(cache) == 2

    info = cache.take_step_info()
    assert not any(k.startswith("sofi_") for k in info)
    assert (info["hits"], info["misses"], info["stored"], info["entries"]) == (
        1,
        1,
        2,
        2,
    )


def test_sofi_named_refusals_fall_back_to_c1_and_keep_cache_functional(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Volume SOFI refuses every degenerate or invalid SOFI return with a named reason, falls back to C1, and keeps subsequent cache store/self-lookup working.

    Gap: well-behaved examples never trigger SOFI geometry, library-error, or
    bad-matrix refusals, so unhandled crashes or silent corruption would go
    unnoticed without unit coverage.
    """
    vac = (4.0, 4.0, 4.0)
    positions, cell, pbc, types, env_ids = _bcc_with_vacancies([vac])
    defects = _defect_indices(env_ids)

    # Hard threshold/radius validation raises ValueError.
    with pytest.raises(ValueError, match="sym_thr"):
        compute_volume_symmetries(positions, types, defects, cell, pbc, sym_thr=0.6)
    with pytest.raises(ValueError, match="cut_radius"):
        compute_volume_symmetries(positions, types, defects, cell, pbc, cut_radius=0.0)

    # 1. not_finite
    bad_pos = positions.copy()
    bad_pos[0, 0] = np.nan
    vols = compute_volume_symmetries(bad_pos, types, defects, cell, pbc)
    assert len(vols) == 1 and vols[0].refusal == "not_finite" and vols[0].n_sym == 1

    # 2. cluster_spans_cell (asymmetric connected cluster whose max radius
    # from its own centroid exceeds L/2 without short-circuiting across PBC)
    head = np.array([[0.0, (k - 5) * 0.4, 0.0] for k in range(11)], dtype=float)
    tail = np.array([[x, 0.0, 0.0] for x in (2.5, 5.0, 7.5, 10.0, 12.5, 15.0)])
    line_pos = np.vstack([head, tail])
    line_types = np.array(["Fe"] * len(line_pos))
    line_cell = np.eye(3, dtype=float) * 20.0
    vols = compute_volume_symmetries(
        line_pos,
        line_types,
        np.arange(len(line_pos)),
        line_cell,
        pbc,
        cut_radius=1.5,
        sym_thr=0.1,
    )
    assert (
        len(vols) == 1
        and vols[0].refusal == "cluster_spans_cell"
        and vols[0].n_sym == 1
    )

    # 3. volume_spans_cell
    vols = compute_volume_symmetries(
        positions, types, defects, cell, pbc, cut_radius=10.5, sym_thr=0.1
    )
    assert (
        len(vols) == 1 and vols[0].refusal == "volume_spans_cell" and vols[0].n_sym == 1
    )

    # 4. too_few_atoms (single isolated atom in box)
    single_pos = np.array([[5.0, 5.0, 5.0]], dtype=float)
    vols = compute_volume_symmetries(
        single_pos, ["Fe"], np.array([0]), cell, pbc, cut_radius=3.0, sym_thr=0.1
    )
    assert len(vols) == 1 and vols[0].refusal == "too_few_atoms" and vols[0].n_sym == 1

    # 5-9. Stubbed ira_mod.SOFI returns: sofi_failed, sofi_overflow,
    # invalid_group_order, non_orthogonal, and cut_mapping_failed.
    def _run_with_stub_sofi(compute_fn):
        class StubSOFI:
            compute = staticmethod(compute_fn)

        monkeypatch.setattr(sym_mod.ira_mod, "SOFI", StubSOFI)
        return compute_volume_symmetries(
            positions, types, defects, cell, pbc, cut_radius=4.4, sym_thr=0.1
        )

    def _raise_generic(*_args, **_kwargs):
        raise ValueError("nonzero error value obtained from libira_compute_all()")

    vols = _run_with_stub_sofi(_raise_generic)
    assert len(vols) == 1 and vols[0].refusal == "sofi_failed" and vols[0].n_sym == 1

    def _raise_overflow(*_args, **_kwargs):
        raise ValueError("Number of symm operations exceeds the list size (400)")

    vols = _run_with_stub_sofi(_raise_overflow)
    assert len(vols) == 1 and vols[0].refusal == "sofi_overflow" and vols[0].n_sym == 1

    def _bad_order(*_args, **_kwargs):
        return SimpleNamespace(
            n_sym=5,
            matrix=np.repeat(np.eye(3)[None], 5, axis=0),
            pg="C5",
            dHausdorff=np.zeros(5),
        )

    vols = _run_with_stub_sofi(_bad_order)
    assert (
        len(vols) == 1
        and vols[0].refusal == "invalid_group_order"
        and vols[0].n_sym == 1
    )

    def _non_ortho(*_args, **_kwargs):
        return SimpleNamespace(
            n_sym=2,
            matrix=np.array([np.eye(3), 2.0 * np.eye(3)]),
            pg="Cs",
            dHausdorff=np.zeros(2),
        )

    vols = _run_with_stub_sofi(_non_ortho)
    assert len(vols) == 1 and vols[0].refusal == "non_orthogonal" and vols[0].n_sym == 1

    # Orthogonal 30-degree z-rotation does NOT map the bcc cut onto itself.
    theta = np.deg2rad(30.0)
    rot30 = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    def _bad_cut_map(*_args, **_kwargs):
        return SimpleNamespace(
            n_sym=2,
            matrix=np.array([np.eye(3), rot30]),
            pg="C2",
            dHausdorff=np.zeros(2),
        )

    vols = _run_with_stub_sofi(_bad_cut_map)
    assert (
        len(vols) == 1
        and vols[0].refusal == "cut_mapping_failed"
        and vols[0].n_sym == 1
    )

    # Restore real SOFI for cache-level refusals and verify post-refusal C1 store/lookup.
    monkeypatch.undo()
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=6.0, symmetry="sofi"),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=pbc,
        rcut=4.5,
    )
    cache.set_volume_symmetry(positions, types, env_ids=["crystal"] * len(positions))
    cache.set_volume_symmetry(positions, types, env_ids=["defect"] * len(positions))
    assert cache.last_sofi_refusals == {"all_atoms_noncrystal": 1}

    # After refusal, storing an event and looking up itself still hits (C1),
    # while looking up its inverted image misses cleanly.
    v_pos = np.array(vac) * A0
    hop0 = np.array([0.5, 0.5, 0.5]) * A0
    atom0 = int(np.argmin(np.linalg.norm(positions - (v_pos - hop0), axis=1)))
    hop1 = -hop0
    atom1 = int(np.argmin(np.linalg.norm(positions - (v_pos - hop1), axis=1)))
    sp0 = cache.sphere(positions, types, atom0)
    final0 = np.zeros_like(sp0.positions)
    final0[sp0.local([atom0])[0]] = hop0
    saddle0 = np.zeros_like(positions)
    saddle0[atom0] = 0.5 * hop0
    cache.store(1, sp0, sp0.indices, final0, saddle0, barrier=0.65)

    hit = cache.lookup(1, sp0, sp0.indices, final0)
    assert hit is not None and hit.atoms.tolist() == [atom0]
    sp1 = cache.sphere(positions, types, atom1)
    final1 = np.zeros_like(sp1.positions)
    final1[sp1.local([atom1])[0]] = hop1
    assert cache.lookup(1, sp1, sp1.indices, final1) is None

    info = cache.take_step_info()
    assert info["sofi_refusals"] == {
        "no_defect_atoms": 1,
        "all_atoms_noncrystal": 1,
    }


def test_sofi_overlapping_cuts_merge_and_disjoint_clusters_never_mix_ops() -> None:
    """Defects whose cut shells overlap merge into one volume, while disjoint clusters keep separate per-cluster op sets without cross-cluster mixing.

    Gap: single-defect smokes never test overlapping defect cuts or two
    disjoint defects with different point groups (Oh vs D3d) in one cell.
    """
    # 1. Two vacancies 3*a0 (8.57 A) apart: non-bcc atoms are < 2*4.4 A apart,
    # so their cut spheres overlap and must merge into one D4h (16-op) volume.
    pos_near, cell_near, pbc, types_near, env_near = _bcc_with_vacancies(
        [(3.0, 4.0, 4.0), (6.0, 4.0, 4.0)], cells=10
    )
    vols_near = compute_volume_symmetries(
        pos_near,
        types_near,
        _defect_indices(env_near),
        cell_near,
        pbc,
        cut_radius=4.4,
        sym_thr=0.1,
    )
    assert len(vols_near) == 1
    assert vols_near[0].refusal is None
    assert vols_near[0].point_group == "D4h"
    assert vols_near[0].n_sym == 16

    # 2. A monovacancy (Oh, 48) and a 1NN divacancy (D3d, 12) well separated in
    # a 12x12x12 cell: cuts are strictly disjoint and each cluster keeps only
    # its own op set in EventCache.
    v_mono = (2.0, 2.0, 2.0)
    v_div = ((8.0, 8.0, 8.0), (8.5, 8.5, 8.5))
    pos_far, cell_far, pbc, types_far, env_far = _bcc_with_vacancies(
        [v_mono, v_div[0], v_div[1]], cells=12
    )
    cache = EventCache(
        EventCacheConfig(
            enabled=True,
            radius=6.0,
            orientation="same",
            symmetry="sofi",
            sofi_sym_thr=0.1,
            sofi_cut_radius=4.4,
        ),
        saddle_disp_thr=0.001,
        cell=cell_far,
        pbc=pbc,
        rcut=4.5,
    )
    vols_far = cache.set_volume_symmetry(pos_far, types_far, env_ids=env_far)
    assert len(vols_far) == 2
    assert all(v.refusal is None for v in vols_far)
    assert sorted(v.n_sym for v in vols_far) == [12, 48]
    assert set(vols_far[0].cut_atoms).isdisjoint(set(vols_far[1].cut_atoms))

    mono_atom = int(
        np.argmin(
            np.linalg.norm(
                pos_far - (np.array(v_mono) + np.array([0.5, 0.5, 0.5])) * A0, axis=1
            )
        )
    )
    div_atom = int(
        np.argmin(
            np.linalg.norm(
                pos_far - (np.array(v_div[0]) + np.array([0.5, -0.5, -0.5])) * A0,
                axis=1,
            )
        )
    )
    assert len(cache._ops_for_sphere(cache.sphere(pos_far, types_far, mono_atom))) == 48
    assert len(cache._ops_for_sphere(cache.sphere(pos_far, types_far, div_atom))) == 12
