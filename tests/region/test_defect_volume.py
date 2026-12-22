"""Geometry of the per-state defect selections."""

import pickle

import numpy as np
import pytest

from pykmc.region.defect_volume import build_defect_volumes


def _line(*xs: float) -> np.ndarray:
    return np.column_stack((xs, np.zeros((len(xs), 2))))


def test_grouping_keeps_physical_components_and_each_fixed_shell() -> None:
    """Only touching excursion balls merge groups. Both groups retain shared shell atoms.

    Gap: lint and the ratchet miss execution groups linked only by a fixed shell.
    """
    x = _line(0, 1, 7, 13, 20, 16, 17, 27, 21, 28, 39)
    volumes = build_defect_volumes(
        x,
        40 * np.eye(3),
        True,
        [0, 1, 2, 3, 4, 10],
        radius=2,
        margin=1,
        cutoff=2,
        component_radius=1.1,
        frozen=[8],
    )
    assert volumes.components == ({0, 1, 10}, {2}, {3}, {4})
    left, right = volumes.groups
    assert left.component_ids == (0, 1, 2)
    assert right.component_ids == (3,)
    assert volumes.for_site(10) is volumes.for_site(3) is left
    assert volumes.for_site(4) is right
    # Even an atom inside a core follows the per-site fallback if it is not a centre.
    assert volumes.for_site(8) is None
    np.testing.assert_array_equal(left.movable, [0, 1, 2, 3, 10])
    np.testing.assert_array_equal(left.frozen, [4, 5, 6])
    np.testing.assert_array_equal(right.movable, [4])
    np.testing.assert_array_equal(right.frozen, [3, 5, 6, 7, 8])
    np.testing.assert_array_equal(right.atom_map, [3, 4, 5, 6, 7, 8])


@pytest.mark.parametrize(
    ("target", "allowed"),
    [
        ((0.0, 0.0, 0.0), True),  # inward, displacement exceeds the initial slack
        ((0.0, 2.0, 0.0), True),  # tangential to the original surface
        ((5.0, 0.0, 0.0), True),  # in the second ball
        ((18.0, 0.0, 0.0), True),  # across the x face
        ((0.0, 18.0, 0.0), False),  # y is open
        ((0.0, 3.0, 0.0), True),
        ((0.0, 3.1, 0.0), False),
        ((8.1, 0.0, 0.0), False),
    ],
)
def test_guard_uses_the_union_surface(target, allowed) -> None:
    """Every trial within the excursion envelope is permitted by the guard.

    Gap: a displacement-only rule passes the ratchet but rejects inward steps.
    """
    cell = 20 * np.eye(3)
    pbc = np.array([True, False, True])
    x = _line(0, 5, 2)
    (group,) = build_defect_volumes(
        x, cell, pbc, [0, 1], radius=2, margin=1, cutoff=2, component_radius=1
    ).groups
    trial = x.copy()
    trial[2] = target
    assert group.within_margin(trial, x, cell, pbc) is allowed


def test_selection_is_immutable_after_dispatch() -> None:
    """A worker receives the same fixed geometry and cannot mutate its atom map.

    Gap: a frozen dataclass alone leaves writable arrays after MPI serialization.
    """
    x = _line(0, 1, 2, 3)
    cell = 20 * np.eye(3)
    (group,) = build_defect_volumes(
        x, cell, True, [0], radius=1, margin=1, cutoff=2, component_radius=1
    ).groups
    x[0] = 5.0
    restored = pickle.loads(pickle.dumps(group))
    assert restored.key == group.key
    for g in (group, restored):
        np.testing.assert_allclose(g.centres, [[0.0, 0.0, 0.0]], atol=1e-6)
        np.testing.assert_array_equal(g.movable, [0, 1])
        np.testing.assert_array_equal(g.frozen, [2, 3])
        for arr in (g.atom_map, g.movable, g.frozen, g.centres):
            with pytest.raises(ValueError):
                arr.flags.writeable = True


@pytest.mark.parametrize("kind", ["disc", "capsule"])
def test_fitted_surfaces_are_nested_and_guard_the_same_shell(kind) -> None:
    """The three offsets of a wrapped disc or capsule lie between union and sphere.

    Gap: a spherical guard can admit off-axis probes outside the fitted surface
    even when the initial movable set is correct.
    """
    cell = 20 * np.eye(3)
    pbc = np.array([True, False, False])
    tips = [[18, 0, 0], [2, 0, 0]]
    if kind == "disc":
        tips.extend([[0, 2, 0], [0, -2, 0]])
    probes = [[0, 0, z] for z in (0, 1, 1.01, 1.5, 1.51, 3, 3.5, 3.51, 5.5, 5.51)]
    x = np.array([*tips, *probes, [0, 2.5, 0], [19, 0, 0]], float)
    groups = {}
    for mode in ("union", "shaped", "centred"):
        (groups[mode],) = build_defect_volumes(
            x,
            cell,
            pbc,
            range(len(tips)),
            radius=1,
            margin=0.5,
            cutoff=1,
            component_radius=4.1,
            mode=mode,
            frozen=[len(x) - 1],
        ).groups
    union, shaped, centred = groups.values()
    assert shaped.surfaces[0].kind == kind
    assert shaped.fallback_reason is None
    assert set(union.movable) < set(shaped.movable) < set(centred.movable)
    assert set(union.atom_map) <= set(shaped.atom_map) < set(centred.atom_map)
    assert (len(x) - 2 in shaped.movable) == (kind == "disc")
    for selection, height in ((shaped, 1), (centred, 3)):
        selection = pickle.loads(pickle.dumps(selection))
        assert len(x) - 1 in selection.frozen
        start = x[selection.movable]
        for i, (_, _, z) in enumerate(probes, len(tips)):
            assert (i in selection.movable) == (z <= height)
            assert (i in selection.atom_map) == (z <= height + 2.5)
            trial = start.copy()
            trial[0] = x[i]
            assert selection.within_margin(trial, start, cell, pbc) == (
                z <= height + 0.5
            )


@pytest.mark.parametrize(
    ("points", "link", "reason"),
    [
        (_line(0), 1, "degenerate"),
        (np.vstack((np.eye(3), -np.eye(3))), 2, "degenerate"),
        (_line(0, 3, 6, 9), 3, "periodic"),  # winding cycle
        (_line(0, 5), 5, "periodic"),  # tied bond
    ],
)
def test_ambiguous_fit_preserves_union_and_records_reason(points, link, reason) -> None:
    """A failed fit uses the original site balls and identifies the affected component.

    Gap: a bad unwrap still yields a finite centroid and can pass a smoke run.
    """
    x = np.vstack((points, _line(0.2, 1.5, 2.1, 4.5, 9.75)))

    def group(mode):
        return build_defect_volumes(
            x,
            10 * np.eye(3),
            True,
            range(len(points)),
            radius=0.5,
            margin=0.25,
            cutoff=0.5,
            component_radius=link,
            mode=mode,
        ).groups[0]

    union, fitted = group("union"), group("shaped")
    assert fitted.mode == "union" and reason in fitted.fallback_reason
    np.testing.assert_array_equal(fitted.movable, union.movable)
    np.testing.assert_array_equal(fitted.atom_map, union.atom_map)


def test_tilted_capsule_can_be_closer_in_another_image() -> None:
    """The nearest periodic tip may belong to a farther centroid.

    Gap: per-centroid wrapping can lose a member of the union on a tilted axis.
    """
    # The probe is 3.1 from the translated left tip and over 4 from
    # the segment in the image with the closest centroid.
    x = np.array([[-2, -2, 0], [0, 0, 0], [2, 2, 0], [4.9, -2, 0]])
    cell = np.array([[10, 0, 0], [3, 12, 0], [0, 0, 20]])
    (group,) = build_defect_volumes(
        x,
        cell,
        np.array([True, True, False]),
        [0, 1, 2],
        radius=3.2,
        margin=0,
        cutoff=1,
        component_radius=3,
        mode="shaped",
    ).groups
    assert group.surfaces[0].kind == "capsule"
    np.testing.assert_array_equal(group.movable, [0, 1, 2, 3])


@pytest.mark.parametrize(
    ("mode", "count"), [("union", 3), ("shaped", 2), ("centred", 1)]
)
def test_overlap_uses_the_fitted_excursion_regions(mode, count) -> None:
    """Only actual excursion contact joins physical components.

    Gap: neither the site balls nor circumscribing spheres decide contact for
    two segments whose nearest points lie between sites.
    """
    x = np.array(
        [[i, 0, 0] for i in (-2, 0, 2)]
        + [[1, j, 2.5] for j in (-3, -1, 1, 3)]
        + [[i, 0, 6] for i in (-2, 0, 2)],
        float,
    )
    volumes = build_defect_volumes(
        x,
        30 * np.eye(3),
        False,
        range(len(x)),
        radius=1,
        margin=0.25,
        cutoff=2,
        component_radius=2.1,
        mode=mode,
    )
    assert len(volumes.components) == 3
    assert len(volumes.groups) == count
    if mode == "shaped":
        assert volumes.groups[0].component_ids == (0, 1)
        assert volumes.for_site(9) is volumes.groups[1]


@pytest.mark.parametrize("mode", ["centred", "shaped"])
def test_fitted_boundary_includes_the_extreme_site_ball(mode) -> None:
    """An atom on a site ball stays inside after translating to the centroid.

    Gap: roundoff at a closed boundary can silently lose a mobile atom.
    """
    x = _line(0, 3.2, 6.4, 6.4001)
    cell = 20 * np.eye(3)
    (group,) = build_defect_volumes(
        x,
        cell,
        False,
        [0, 1],
        radius=3.2,
        margin=0,
        cutoff=1,
        component_radius=3.3,
        mode=mode,
    ).groups
    np.testing.assert_array_equal(group.movable, [0, 1, 2])
    trial = x[:3].copy()
    trial[0] = x[2]
    assert group.within_margin(trial, x[:3], cell, False)


@pytest.mark.parametrize(
    ("kind", "points"),
    [
        ("disc", [[x, y, z] for x in (-3, 3) for y in (-4, 4) for z in (-1, 1)]),
        ("capsule", [[x, y, 0] for x in (-5, 5) for y in (-1, 1)]),
    ],
)
def test_fit_encloses_thick_defects_without_exceeding_the_ball(kind, points) -> None:
    """An off-plane or off-axis defect uses a rounded edge at the circumball.

    Gap: a flat disc or line can omit valid probes near a thick defect.
    """
    # The closest core point for both probes is (5, 0, 1), on both boundaries.
    x = np.array([*points, [5.625, 0, 1.75], [5.75, 0, 1.75]])
    ids = range(len(points))
    for mode, accepted in (("union", 0), ("shaped", 1), ("centred", 2)):
        (group,) = build_defect_volumes(
            x,
            30 * np.eye(3),
            False,
            ids,
            radius=1,
            margin=0.5,
            cutoff=1,
            component_radius=11,
            mode=mode,
        ).groups
        if mode == "shaped":
            assert group.surfaces[0].kind == kind
        np.testing.assert_array_equal(group.movable, np.arange(len(ids) + accepted))
