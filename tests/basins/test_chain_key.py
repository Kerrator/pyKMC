"""Tests of pykmc.basins.chain_key: key invariance, no false hit, footprint refusal."""

import numpy as np
import pytest

from pykmc.basins.chain_key import (
    CUBIC_OPS,
    ChainStore,
    cubic_index,
    footprint_geometry,
    record_build_site,
    translation_residual,
)
from pykmc.basins.chain_solver import (
    Exit,
    Saddle,
    State,
    SuperbasinEntry,
    read_entry,
    write_entry,
)
from pykmc.utils.geometry import minimum_image

A0 = 2.87
NC = 10
L = NC * A0
CELL = np.eye(3) * L
PBC = np.array([True, True, True])
ROW = 7
MARGIN = 2.7
# Static distortions inside the key sphere (lattice offset in A0 -> shift, A):
# they leave the entry state with no symmetry, so its turn is unique.
DISTORT = {
    (1.0, 0.0, 0.0): (0.06, -0.03, 0.04),
    (0.5, -0.5, 0.5): (-0.05, 0.02, 0.07),
    (0.0, 1.0, 1.0): (0.03, 0.08, -0.02),
    (-1.5, 0.5, -0.5): (0.04, 0.05, 0.06),
}
FAR = (3.5, 0.5, 0.5)  # a core atom outside the 10 A key sphere (10.25 A)
# An improper cubic operation (det -1) and a shift that puts footprint atoms
# across one periodic face. The same pair is the harness's applied map.
FACE_G = CUBIC_OPS[8].copy()
FACE_T = np.array([6.0, -0.4, 0.7])
FACE_SEED = 3


def site_index(positions, offset, anchor_pos):
    target = anchor_pos + A0 * np.asarray(offset)
    d = minimum_image(positions - target, CELL, PBC)[1]
    return int(np.argmin(d))


def build():
    """bcc Fe-like cell: a vacancy next to the anchor, distortions, the entry and one exit."""
    g = np.arange(NC)
    cube = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T * A0
    pos = np.vstack([cube, cube + A0 / 2])
    anchor_pos = np.full(3, NC / 2 * A0)
    anchor = site_index(pos, (0, 0, 0), anchor_pos)
    vac = site_index(pos, (0.5, 0.5, 0.5), anchor_pos)
    for off, shift in DISTORT.items():
        pos[site_index(pos, off, anchor_pos)] += shift
    keep = np.setdiff1d(np.arange(len(pos)), [vac])
    vac_pos = pos[vac].copy()
    pos = pos[keep]
    anchor = int(np.flatnonzero(keep == anchor)[0])
    types = np.ones(len(pos), dtype=int)
    final = pos.copy()
    final[anchor] = vac_pos
    final[site_index(pos, FAR, anchor_pos)] += (0.3, 0.0, 0.0)
    entry = SuperbasinEntry(
        entry_id="synthetic-vacancy-hop",
        entry_state=0,
        states=[State(0.0, True), State(-0.01, False)],
        saddles=[Saddle(0, 1, 0.6, 1e13, 1e13)],
        exits=[Exit(state=1, reason="test hop", field="field_state_0")],
        footprint={"margin_A": MARGIN, "disp_thr_A": 0.1, "coverage": "full"},
    )
    entry.geometry.update(
        footprint_geometry(pos, types, anchor, [final], CELL, PBC, 0.1, MARGIN)
    )
    store = ChainStore(CELL, PBC)
    assert store.store(entry, ROW, pos, types, anchor)
    return store, entry, pos, types, anchor, final, anchor_pos


def wrap(x):
    return np.mod(x, L)


def translate(pos, anchor, anchor_pos):  # a lattice vector
    return wrap(pos + A0 * np.array([2.0, -3.0, 1.0])), anchor, None


def turn(pos, anchor, anchor_pos):  # a cubic operation about the anchor
    op = CUBIC_OPS[29]
    return wrap(anchor_pos + (pos - anchor_pos) @ op), anchor, op


def rigid_shift(pos, anchor, anchor_pos):
    return wrap(pos + np.array([0.37, -1.1, 2.2])), anchor, None


def permute(pos, anchor, anchor_pos):
    order = np.random.default_rng(3).permutation(
        len(pos)
    )  # new index i holds old order[i]
    return pos[order], int(np.flatnonzero(order == anchor)[0]), None


def _applied_permutation(n, seed=FACE_SEED):
    """Return old-to-new indices. New index i holds old order[i]."""
    order = np.random.default_rng(seed).permutation(n)
    pi = np.empty(n, dtype=int)
    pi[order] = np.arange(n)
    return pi


def improper_across_a_face(pos, anchor, anchor_pos):
    order = np.random.default_rng(FACE_SEED).permutation(len(pos))
    wrapped = np.mod(pos @ FACE_G + FACE_T, L)
    return wrapped[order], int(np.flatnonzero(order == anchor)[0]), FACE_G


TRANSFORMS = {
    "lattice_translation": translate,
    "cubic_operation": turn,
    "rigid_shift": rigid_shift,
    "permutation": permute,
    "improper_across_a_face": improper_across_a_face,
}


@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_lookup_is_invariant_and_maps_the_same_final_positions(name):
    """After a lattice translation, a cubic operation, an atom permutation, a rigid
    shift, or an improper turn that crosses a periodic face, a lookup returns the
    same entry and the mapped exit field gives the same final positions. The
    face-crossing copy's index, translation and footprint pairing are the applied map.

    Gap: no lint or ratchet runs the chain key; the event cache's own tests key
    events, not state-level chains with a footprint.
    """
    store, entry, pos, types, anchor, final, anchor_pos = build()
    if name == "improper_across_a_face":
        record_build_site(entry, pos[anchor], CELL)
    transform = TRANSFORMS[name]
    pos_b, anchor_b, op = transform(pos, anchor, anchor_pos)
    # the same transform applied to the exit state (same index map)
    final_b = transform(final, anchor, anchor_pos)[0]
    hit, outcome = store.lookup(ROW, pos_b, types, anchor_b)
    assert outcome == "match" and hit.entry is entry
    if op is not None:
        assert np.allclose(hit.turn, op, atol=1e-2)
    atoms, field = store.map_field(hit, entry.geometry["field_state_0"])
    predicted = pos_b[atoms] + field
    err = minimum_image(predicted - final_b[atoms], CELL, PBC)[1]
    assert err.max() < 0.03  # within the pairing tolerance plus the fit
    if name == "improper_across_a_face":
        fp = np.asarray(entry.geometry["footprint_indices"])
        turned = pos @ FACE_G
        raw = turned + FACE_T
        assert np.linalg.det(FACE_G) < 0
        assert not np.any((turned[fp] < 0.0) | (turned[fp] >= L))
        assert np.any((raw[fp] < 0.0) | (raw[fp] >= L))
        assert hit.turn_index == cubic_index(FACE_G)[0]
        assert hit.translation is not None
        assert translation_residual(hit.translation, FACE_T, CELL, PBC) < (
            store.position_tol
        )
        assert np.array_equal(hit.footprint_atoms, _applied_permutation(len(pos))[fp])


def test_recorded_build_site_survives_store_and_reload(tmp_path):
    """A recorded build anchor and cell are unchanged by store and by store_saved.
    Gap: lint and the ratchet never write or reload a chain entry.
    """
    _, entry, pos, types, anchor, _, _ = build()
    record_build_site(entry, pos[anchor], CELL)
    fresh = ChainStore(CELL, PBC)
    assert fresh.store(entry, ROW, pos, types, anchor)
    _same_build_site(entry, pos[anchor])
    write_entry(entry, tmp_path / "entry")
    loaded = read_entry(tmp_path / "entry")
    _same_build_site(loaded, pos[anchor])
    reloaded = ChainStore(CELL, PBC)
    assert reloaded.store_saved(loaded)
    kept = reloaded.buckets[ROW][0][1]
    _same_build_site(kept, pos[anchor])
    _same_build_site(loaded, pos[anchor])


def test_a_hit_with_no_build_site_reports_an_unknown_translation():
    """A hit on an entry with no recorded build site carries no translation.
    Gap: lint and the ratchet never look a chain up.
    """
    store, entry, pos, types, anchor, _, _ = build()
    assert "build_anchor_A" not in entry.provenance
    hit, outcome = store.lookup(ROW, pos, types, anchor)
    assert outcome == "match" and hit.translation is None


def _same_build_site(entry, anchor_position):
    assert np.allclose(entry.provenance["build_anchor_A"], anchor_position, atol=1e-9)
    assert np.allclose(entry.provenance["build_cell_A"], CELL, atol=1e-9)


def far_site(pos, anchor_pos, offset):
    return site_index(pos, np.add(FAR, offset), anchor_pos)


def drop_key_atom(pos, types, anchor, anchor_pos):
    i = site_index(pos, (1.0, 1.0, 0.0), anchor_pos)
    keep = np.setdiff1d(np.arange(len(pos)), [i])
    return pos[keep], types[keep], int(np.flatnonzero(keep == anchor)[0])


def swap_species(pos, types, anchor, anchor_pos):
    types = types.copy()
    types[site_index(pos, (0.0, 1.0, 0.0), anchor_pos)] = 2
    return pos, types, anchor


def shift_key_atom(pos, types, anchor, anchor_pos):
    pos = pos.copy()
    pos[site_index(pos, (-1.0, 0.0, 1.0), anchor_pos)] += (0.0, 0.05, 0.0)
    return pos, types, anchor


def drop_footprint_atom(pos, types, anchor, anchor_pos):  # 12.2 A out, past the key
    i = far_site(pos, anchor_pos, (0.5, 0.5, 0.5))
    keep = np.setdiff1d(np.arange(len(pos)), [i])
    return pos[keep], types[keep], int(np.flatnonzero(keep == anchor)[0])


def extra_footprint_atom(pos, types, anchor, anchor_pos):  # octahedral site, 11.7 A out
    extra = anchor_pos + A0 * np.array(FAR) + np.array([A0 / 2, 0.0, 0.0])
    return np.vstack([pos, wrap(extra)]), np.append(types, 1), anchor


CHANGES = {
    "one_atom_missing": (drop_key_atom, "miss key_unpaired"),
    "one_species": (swap_species, "miss key_unpaired"),
    "one_atom_past_position_tol": (shift_key_atom, "miss key_unpaired"),
    "footprint_atom_missing": (drop_footprint_atom, "refused footprint_unpaired"),
    "extra_atom_in_footprint": (extra_footprint_atom, "refused footprint_extra_atom"),
}


@pytest.mark.parametrize("name", list(CHANGES))
def test_no_hit_on_a_changed_site(name):
    """A site that differs by one atom, one species or more than position_tol in the
    key sphere misses; one that differs in the footprint past the key is refused.

    Gap: no lint or ratchet runs the chain key or its footprint refusal.
    """
    store, entry, pos, types, anchor, final, anchor_pos = build()
    change, expected = CHANGES[name]
    hit, outcome = store.lookup(ROW, *change(pos, types, anchor, anchor_pos))
    assert hit is None and outcome == expected
    assert store.lookup(ROW + 1, pos, types, anchor)[1] == "miss no_entry_for_row"


# Sparse probes in a 30 A periodic cube (review 1, findings 3 and 4): an anchor,
# a small key cluster around it and one core atom outside the 10 A key sphere.
L30 = 30.0
CELL30 = np.eye(3) * L30
ORIGIN = np.array([7.0, 15.0, 15.0])
ASYMMETRIC = [
    (2.1, 0.3, -0.4),
    (-0.5, 2.4, 0.7),
    (0.2, -0.6, 2.2),
    (-1.9, -1.2, 0.1),
    (1.0, 1.5, 1.8),
    (-0.8, 0.9, -2.0),
]
C2Z_PAIRS = [(2.1, 0.4, 0.3), (0.5, 2.3, -0.6), (1.2, -1.0, 1.9)]
C2Z = np.diag([-1.0, -1.0, 1.0])


def sparse(key, core, margin, shift=(0.5, 0.0, 0.0), shell=()):
    """Store a sparse entry; `shell` holds (position, transient move) pairs."""
    rel = np.array([(0.0, 0.0, 0.0), *key, *[p for p, _ in shell], core])
    pos = np.mod(ORIGIN + rel, L30)
    types = np.ones(len(pos), dtype=int)
    final = pos.copy()
    final[-1] += shift
    for k, (_, move) in enumerate(shell):
        final[1 + len(key) + k] += move
    entry = SuperbasinEntry(
        entry_id="sparse",
        entry_state=0,
        states=[State(0.0, True), State(-0.01, False)],
        saddles=[Saddle(0, 1, 0.6, 1e13, 1e13)],
        exits=[Exit(state=1, reason="test", field="field_state_0")],
        footprint={"margin_A": margin, "coverage": "full"},
    )
    entry.geometry.update(
        footprint_geometry(pos, types, 0, [final], CELL30, PBC, 0.1, margin)
    )
    store = ChainStore(CELL30, PBC)
    assert store.store(entry, ROW, pos, types, 0)
    return store, entry, rel, types


def with_atom(rel, types, x):
    return np.mod(ORIGIN + np.vstack([rel, [x, 0.0, 0.0]]), L30), np.append(types, 1)


@pytest.mark.parametrize(
    "x, expected",
    [
        (
            -14.0,
            "refused footprint_extra_atom",
        ),  # 2 A from the core across the boundary
        (11.01, "refused footprint_extra_atom"),  # 2.99 A from the core, margin 3 A
        (10.98, "refused footprint_boundary_ambiguous"),
    ],  # 3.02 A: within position_tol of the margin
    ids=["across_periodic_boundary", "just_inside_margin", "boundary_band"],
)
def test_extra_atom_near_a_footprint_core_is_refused_by_minimum_image(x, expected):
    """An atom within the margin of a footprint core, by minimum-image distance and
    with no margin shrink, refuses the lookup; one in the position_tol band past the
    margin refuses as ambiguous.

    Gap: no lint or ratchet runs the footprint refusal.
    """
    store, entry, rel, types = sparse(ASYMMETRIC, (14.0, 0.0, 0.0), 3.0)
    assert store.lookup(ROW, np.mod(ORIGIN + rel, L30), types, 0)[1] == "match"
    pos, ty = with_atom(rel, types, x)
    assert store.lookup(ROW, pos, ty, 0)[1] == expected


def test_footprint_decides_a_turn_the_key_cannot():
    """A key symmetric under a 180 degree turn about z, with a footprint atom past it,
    still hits after the whole site is turned 180 degrees, with that turn, and maps
    the exit field onto the turned site.

    Gap: no lint or ratchet runs the chain key on a symmetric key.
    """
    key = [p for x, y, z in C2Z_PAIRS for p in ((x, y, z), (-x, -y, z))]
    store, entry, rel, types = sparse(key, (12.0, 0.0, 0.0), 2.5)
    turned = rel @ C2Z
    hit, outcome = store.lookup(ROW, np.mod(ORIGIN + turned, L30), types, 0)
    assert outcome == "match"
    np.testing.assert_allclose(hit.turn, C2Z, atol=1e-6)
    atoms, field = store.map_field(hit, entry.geometry["field_state_0"])
    np.testing.assert_allclose(field[-1], np.array([0.5, 0.0, 0.0]) @ C2Z, atol=1e-9)


def test_a_second_entry_with_the_same_id_is_not_stored():
    """An entry whose id is already stored is refused at insert, under any row, so no
    lookup or sampler can serve one chain's draw for another.

    Gap: no lint or ratchet stores two chains.
    """
    store, entry, pos, types, anchor, final, anchor_pos = build()
    twin = SuperbasinEntry(
        entry_id=entry.entry_id,
        entry_state=0,
        states=[State(0.0, True), State(-0.01, False)],
        saddles=[Saddle(0, 1, 0.9, 1e13, 1e13)],
        exits=[Exit(state=1, reason="test")],
        footprint=dict(entry.footprint),
        geometry=dict(entry.geometry),
    )
    assert not store.store(twin, ROW + 5, pos, types, anchor)
    assert store.take_step_info()["not_stored_duplicate_id"] == 1


@pytest.mark.parametrize(
    "change, expected",
    [
        ("translated_permuted", "same"),
        ("energy_off", "energy"),
        ("atom_shifted", "unpaired"),
    ],
)
def test_same_state_pairs_spheres_and_checks_energy(change, expected):
    """Two states are the same when their key spheres pair one to one in any
    orientation at position_tol and their energies agree within the tolerance.

    Gap: no lint or ratchet compares two states with the shared matcher.
    """
    store, entry, pos, types, anchor, final, anchor_pos = build()
    pos_b, anchor_b, _ = permute(*translate(pos, anchor, anchor_pos)[:2], anchor_pos)
    energy_b = -3.0 + (2e-3 if change == "energy_off" else 0.0)
    if change == "atom_shifted":
        pos_b, _, anchor_b = shift_key_atom(pos, types, anchor, anchor_pos)
    same, reason, _ = store.same_state(
        (pos, types, anchor, -3.0), (pos_b, types, anchor_b, energy_b), energy_tol=1e-3
    )
    assert reason == expected and same == (expected == "same")


def test_validity_region_covers_where_a_transient_state_puts_a_core():
    """An extra atom near where a transient state moves a core (+11 to +14 A) is
    refused, although it is far from the core's entry-state position.

    Gap: no lint or ratchet runs the footprint refusal.
    """
    store, entry, rel, types = sparse(
        ASYMMETRIC, (11.0, 0.0, 0.0), 1.0, (3.0, 0.0, 0.0)
    )
    assert store.lookup(ROW, np.mod(ORIGIN + rel, L30), types, 0)[1] == "match"
    pos, ty = with_atom(rel, types, 14.6)  # 0.6 A from the core's transient place
    assert store.lookup(ROW, pos, ty, 0)[1] == "refused footprint_extra_atom"


def _empty_footprint(e):
    g = e.geometry
    for key in ("footprint_positions", "footprint_species", "footprint_core"):
        g[key] = g[key][:0]


def _field_wrong_shape(e):
    g = e.geometry
    g["field_state_0"] = g["field_state_0"][:-1]


def _no_validity_cores(e):
    del e.geometry["validity_cores"]


def _exit_field_is_not_a_field(e):
    e.exits[0].field = "footprint_species"  # present, but (f,) and not a field_


@pytest.mark.parametrize(
    "breaker",
    [
        _empty_footprint,
        _field_wrong_shape,
        _no_validity_cores,
        _exit_field_is_not_a_field,
    ],
)
def test_entry_with_unusable_footprint_geometry_is_not_stored(breaker):
    """An entry whose footprint geometry or fields have the wrong shape, are empty or
    are missing, or whose exit points at an array that is not a (f, 3) field, is
    refused at insert, so it can never be checked as covered or mapped.

    Gap: no lint or ratchet stores a malformed chain.
    """
    store, entry, rel, types = sparse(ASYMMETRIC, (14.0, 0.0, 0.0), 3.0)
    twin = SuperbasinEntry(
        entry_id="twin",
        entry_state=0,
        states=[State(0.0, True), State(-0.01, False)],
        saddles=[Saddle(0, 1, 0.6, 1e13, 1e13)],
        exits=[Exit(state=1, reason="test", field="field_state_0")],
        footprint=dict(entry.footprint),
        geometry=dict(entry.geometry),
    )
    breaker(twin)
    pos = np.mod(ORIGIN + rel @ np.diag([1.0, 1.0, -1.0]), L30)  # another key
    assert not store.store(twin, ROW + 1, pos, types, 0)
    assert store.take_step_info()["not_stored_bad_geometry"] == 1


def test_footprint_keeps_a_valid_turn_the_matcher_ranks_second():
    """When the key alone fits the wrong turn exactly and the right 180 degree turn
    within 0.006 A (under position_tol), the footprint still finds the right turn,
    with its own pairing.

    Gap: no lint or ratchet runs the chain key on a near-symmetric key.
    """
    d = np.array([0.006, 0.0, 0.0])
    p1 = np.array(C2Z_PAIRS[0])
    others = [p for x, y, z in C2Z_PAIRS[1:] for p in ((x, y, z), (-x, -y, z))]
    key = [tuple(p1 + d), tuple(p1 @ C2Z), *others]
    store, entry, rel, types = sparse(key, (12.0, 0.0, 0.0), 2.5)
    # the turned site: its key is the stored key set (identity fits exactly),
    # its far core is turned 180 degrees about z
    site = np.vstack([rel[:-1], rel[-1] @ C2Z])
    hit, outcome = store.lookup(ROW, np.mod(ORIGIN + site, L30), types, 0)
    assert outcome == "match"
    np.testing.assert_allclose(hit.turn, C2Z, atol=1e-6)


def test_shell_atom_that_a_transient_state_brings_within_the_margin_is_stored():
    """An atom 2.72 A from a core in the entry state that a transient state brings
    within the 2.65 A margin (+ band) of that core is in the footprint, so a site
    missing it is refused.

    Gap: no lint or ratchet runs the footprint refusal.
    """
    core = np.array([12.0, 0.0, 0.0])
    shell = [(tuple(core + (0.0, 2.72, 0.0)), (0.0, -0.08, 0.0))]  # outside the key
    store, entry, rel, types = sparse(
        ASYMMETRIC, tuple(core), 2.65, (0.0, 0.0, 0.5), shell
    )
    assert store.lookup(ROW, np.mod(ORIGIN + rel, L30), types, 0)[1] == "match"
    keep = np.arange(len(rel)) != 1 + len(ASYMMETRIC)  # drop the shell atom
    hit, outcome = store.lookup(ROW, np.mod(ORIGIN + rel[keep], L30), types[keep], 0)
    assert outcome == "refused footprint_unpaired"


def test_truncated_validity_cores_cannot_hide_a_transient_core():
    """With validity_cores cut to the entry-state core, the transient core centres
    recomputed from the recorded transient field still refuse an extra atom near
    them, and the entry's coverage is unknown, not full.

    Gap: no lint or ratchet runs the footprint refusal.
    """
    from pykmc.basins.chain_key import footprint_coverage

    store, entry, rel, types = sparse(
        ASYMMETRIC, (11.0, 0.0, 0.0), 1.0, (3.0, 0.0, 0.0)
    )
    assert footprint_coverage(entry) == "full"
    entry.geometry["validity_cores"] = entry.geometry["validity_cores"][:1]
    assert footprint_coverage(entry) == "unknown"
    pos, ty = with_atom(rel, types, 14.6)  # 0.6 A from the core's transient place
    assert store.lookup(ROW, pos, ty, 0)[1] == "refused footprint_extra_atom"


def test_one_keys_failed_turn_does_not_hide_another_keys_valid_turn():
    """Two keys in one bucket 0.030 A apart at one atom: a site within 0.015 A of
    both whose footprint is only the second entry's matches the second entry,
    with the first still stored.

    Gap: no lint or ratchet stores two chains under one row.
    """
    store, first, rel, types = sparse(ASYMMETRIC, (14.0, 0.0, 0.0), 3.0)
    # radial offsets: the least-squares refit of either key is the identity
    radial = np.array(ASYMMETRIC[0]) / np.linalg.norm(ASYMMETRIC[0])
    key_b = list(ASYMMETRIC)
    key_b[0] = tuple(np.array(key_b[0]) + 0.030 * radial)
    core_b = (0.0, -13.0, 0.0)
    rel_b = np.array([(0.0, 0.0, 0.0), *key_b, core_b])
    pos_b = np.mod(ORIGIN + rel_b, L30)
    final_b = pos_b.copy()
    final_b[-1] += (0.5, 0.0, 0.0)
    second = SuperbasinEntry(
        entry_id="second",
        entry_state=0,
        states=[State(0.0, True), State(-0.01, False)],
        saddles=[Saddle(0, 1, 0.6, 1e13, 1e13)],
        exits=[Exit(state=1, reason="test", field="field_state_0")],
        footprint={"margin_A": 3.0, "coverage": "full"},
    )
    second.geometry.update(
        footprint_geometry(pos_b, types, 0, [final_b], CELL30, PBC, 0.1, 3.0)
    )
    assert store.store(second, ROW, pos_b, types, 0) and len(store) == 2
    mid = rel_b.copy()
    mid[1] -= 0.015 * radial  # 0.015 A from either key
    hit, outcome = store.lookup(ROW, np.mod(ORIGIN + mid, L30), types, 0)
    assert outcome == "match" and hit.entry is second


def test_footprint_finds_a_key_symmetry_in_any_site_orientation():
    """The near-symmetric 180 degree case, with the whole site turned another 17
    degrees about z, still matches with the composed turn.

    Gap: no lint or ratchet runs the chain key on a near-symmetric key.
    """
    d = np.array([0.006, 0.0, 0.0])
    p1 = np.array(C2Z_PAIRS[0])
    others = [p for x, y, z in C2Z_PAIRS[1:] for p in ((x, y, z), (-x, -y, z))]
    key = [tuple(p1 + d), tuple(p1 @ C2Z), *others]
    store, entry, rel, types = sparse(key, (12.0, 0.0, 0.0), 2.5)
    a = np.radians(17.0)
    r17 = np.array(
        [[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0, 0, 1]]
    )
    site = np.vstack([rel[:-1], rel[-1] @ C2Z]) @ r17
    hit, outcome = store.lookup(ROW, np.mod(ORIGIN + site, L30), types, 0)
    assert outcome == "match"
    np.testing.assert_allclose(hit.turn, C2Z @ r17, atol=1e-6)


def test_identical_site_matches_its_entry_with_atoms_near_a_transient_core():
    """A site identical to the entry state matches, also when an atom lies near
    where a transient state puts a core but moves away in that state.

    Gap: no lint or ratchet stores a chain whose cores move between states.
    """
    # 0.98 A from the core's transient place (13.5 A) at entry; it moves 0.09 A
    # (under disp_thr) away in that state, to 1.07 A, past the margin + band
    shell = [((14.48, 0.0, 0.0), (0.09, 0.0, 0.0))]
    store, entry, rel, types = sparse(
        ASYMMETRIC, (10.5, 0.0, 0.0), 1.0, (3.0, 0.0, 0.0), shell
    )
    assert store.lookup(ROW, np.mod(ORIGIN + rel, L30), types, 0)[1] == "match"
