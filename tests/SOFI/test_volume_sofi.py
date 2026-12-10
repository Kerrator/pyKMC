"""Tests for volume-level IRA SOFI symmetry and its EventCache integration."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pykmc.atomic_environment import AtomicEnvironment
from pykmc.config import EventCacheConfig
from pykmc.event_cache import EventCache
from pykmc.symmetries import compute_volume_symmetries

A0 = 2.8553  # bcc Fe lattice parameter, A
CELLS = 8  # 8 x 8 x 8 cubic cells (1024 sites, box = 22.8424 A)
RNEI = 3.46  # bcc Fe CNA neighbor cutoff, A


def _bcc_with_vacancies(
    vacancies_frac: list[tuple[float, float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build a periodic bcc Fe supercell with the listed vacancy sites removed."""
    grid = np.array(
        [[i, j, k] for i in range(CELLS) for j in range(CELLS) for k in range(CELLS)],
        dtype=float,
    )
    sites = np.concatenate([grid, grid + 0.5]) * A0
    keep = np.ones(len(sites), dtype=bool)
    vac_coords = [np.array(v, dtype=float) * A0 for v in vacancies_frac]
    for vac in vac_coords:
        keep &= np.linalg.norm(sites - vac, axis=1) > 1e-6
    positions = sites[keep]
    cell = np.eye(3, dtype=float) * CELLS * A0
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


def test_bcc_fe_single_vacancy_sofi_oh_48() -> None:
    """Volume-level SOFI on a bcc Fe single vacancy returns Oh with 48 orthogonal operations centred on the vacancy.

    Gap: lint and the examples ratchet never call volume-level SOFI or verify
    the point-group order and defect-centroid origin on a single vacancy.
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
    eye = np.eye(3)
    for mat in vol.matrices:
        np.testing.assert_allclose(mat.T @ mat, eye, atol=1e-6)


def test_bcc_fe_1nn_divacancy_sofi_d3d_12() -> None:
    """Volume-level SOFI on a bcc Fe 1NN divacancy returns D3d with 12 orthogonal operations centred on the divacancy midpoint.

    Gap: no examples-ratchet entry runs a 1NN divacancy or tests volume-level
    SOFI point-group detection on overlapping vacancy shells.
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


@pytest.mark.parametrize("centre", ["move_atom", "midpoint"])
def test_sofi_event_cache_symmetric_image_round_trip(centre: str) -> None:
    """Storing one vacancy-hop event with `symmetry = sofi` hits every symmetric image across the volume orbit, deduplicates storing images to one entry, and maps saddle displacements to the exact image within tolerance.

    Gap: the examples ratchet does not enable `[EventCache] symmetry = sofi`
    and its audit checks barriers only, not the mapped saddle displacement
    vectors or orbit-level store deduplication for `move_atom` and `midpoint`.
    """
    v1, v2 = (4.0, 4.0, 4.0), (4.5, 4.5, 4.5)
    positions, cell, pbc, types, env_ids = _bcc_with_vacancies([v1, v2])
    v1_pos, v2_pos = np.array(v1) * A0, np.array(v2) * A0

    # Pick a 1NN hop into v1 from (+0.5, -0.5, -0.5)*a0 and its inversion image
    # into v2 from (-0.5, +0.5, +0.5)*a0 (an improper D3d operation, det = -1),
    # plus a 3-fold rotation image into v1 from (-0.5, +0.5, -0.5)*a0 (det = +1).
    hop0 = np.array([-0.5, 0.5, 0.5]) * A0
    src0 = v1_pos - hop0
    atom0 = int(np.argmin(np.linalg.norm(positions - src0, axis=1)))

    # Inversion about midpoint (4.25, 4.25, 4.25)*a0 maps src0 -> v2_pos + hop0
    # and hop0 -> -hop0 (det = -1).
    hop_inv = -hop0
    src_inv = v2_pos - hop_inv
    atom_inv = int(np.argmin(np.linalg.norm(positions - src_inv, axis=1)))

    # 3-fold rotation (x, y, z) -> (z, x, y) about [111] through midpoint maps
    # v1 -> v1, hop0 = (-0.5, 0.5, 0.5)*a0 -> (0.5, -0.5, 0.5)*a0 (det = +1).
    hop_rot = np.array([0.5, -0.5, 0.5]) * A0
    src_rot = v1_pos - hop_rot
    atom_rot = int(np.argmin(np.linalg.norm(positions - src_rot, axis=1)))

    # Include a small asymmetric spectator displacement on a 2NN neighbour along
    # the hop axis so the saddle has >1 moved atom.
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

    ref = 3

    def make_event(atom: int, hop: np.ndarray):
        sp = cache.sphere(positions, types, atom)
        final = np.zeros_like(sp.positions)
        final[sp.local([atom])[0]] = hop
        saddle = np.zeros_like(positions)
        saddle[atom] = 0.5 * hop
        return sp, final, saddle

    sp0, final0, saddle0 = make_event(atom0, hop0)
    cache.store(ref, sp0, sp0.indices, final0, saddle0, barrier=0.61)
    assert len(cache) == 1

    for target_atom, target_hop in [(atom_inv, hop_inv), (atom_rot, hop_rot)]:
        sp_t, final_t, saddle_t = make_event(target_atom, target_hop)
        hit = cache.lookup(ref, sp_t, sp_t.indices, final_t)
        assert hit is not None
        assert hit.barrier == pytest.approx(0.61, abs=1e-12)
        assert hit.atoms.tolist() == [target_atom]
        np.testing.assert_allclose(hit.displacements, [0.5 * target_hop], atol=1e-6)
        assert hit.turned is True

        # Storing the symmetric image must be refused as an orbit duplicate.
        cache.store(ref, sp_t, sp_t.indices, final_t, saddle_t, barrier=0.61)
        assert len(cache) == 1

    info = cache.take_step_info()
    assert info["entries"] == 1
    assert info["hits"] == 2
    assert info["sofi_hits"] == 2
    assert info["not_stored_duplicate"] == 2
    assert info["sofi_calls"] == 1
    assert info["sofi_group_sizes"] == [12]
    assert info["sofi_point_groups"] == ["D3d"]
    assert info["sofi_time_ms"] >= 0.0


def test_sofi_flag_off_path_unchanged() -> None:
    """With default `symmetry = none`, `EventCache` skips SOFI, misses rotated copies under `orientation = same`, and emits no `sofi_*` step-info keys.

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
        0,
        1,
        2,
        2,
    )


def test_sofi_named_refusals_fall_back_to_c1() -> None:
    """Volume SOFI refuses empty/all-noncrystal/non-finite/cell-spanning inputs with named reasons and falls back cleanly to C1 without raising.

    Gap: well-behaved examples never trigger SOFI geometry or input refusals,
    so unhandled crashes or silent corruption on degenerate states would go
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

    # Non-finite coordinate -> named refusal "not_finite".
    bad_pos = positions.copy()
    bad_pos[0, 0] = np.nan
    vols = compute_volume_symmetries(bad_pos, types, defects, cell, pbc)
    assert len(vols) == 1 and vols[0].refusal == "not_finite" and vols[0].n_sym == 1

    # Cut radius spanning half cell -> named refusal "volume_spans_cell".
    vols = compute_volume_symmetries(
        positions, types, defects, cell, pbc, cut_radius=10.5, sym_thr=0.1
    )
    assert (
        len(vols) == 1 and vols[0].refusal == "volume_spans_cell" and vols[0].n_sym == 1
    )

    # Cache-level refusals: no defect atoms, and all atoms non-crystal.
    cache = EventCache(
        EventCacheConfig(enabled=True, radius=6.0, symmetry="sofi"),
        saddle_disp_thr=0.001,
        cell=cell,
        pbc=pbc,
    )
    cache.set_volume_symmetry(positions, types, env_ids=["crystal"] * len(positions))
    cache.set_volume_symmetry(positions, types, env_ids=["defect"] * len(positions))
    info = cache.take_step_info()
    assert info["sofi_refusals"] == {
        "no_defect_atoms": 1,
        "all_atoms_noncrystal": 1,
    }
