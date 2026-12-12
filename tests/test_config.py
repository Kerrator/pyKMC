import configparser
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from pykmc.config import Config, EventCacheConfig, EventSearchConfig


def test_active_volume_requires_rmov_and_rbuff():
    with pytest.raises(ValidationError, match="requires rbuff"):
        EventSearchConfig(style="partn", nsearch=10, active_volume=True, rmov=15.0)


def test_event_cache_any_orientation_refuses_a_midpoint_or_mapped_centre():
    """An enabled `[EventCache]` with `orientation = any` and `centre = midpoint` or `lookup_centre = mapped` is a config error; disabled, or with `move_atom` and `stored`, it is accepted.

    Gap: before this check the refusal came only from `EventCache.__init__`
    inside `KMC.run`, after LAMMPS setup and the first minimization; every
    examples-ratchet variant uses a cache that constructs.
    """
    for centre, lookup_centre in [
        ("midpoint", "stored"),
        ("move_atom", "mapped"),
        ("midpoint", "mapped"),
    ]:
        with pytest.raises(
            ValidationError,
            match=f"orientation = any with centre = {centre}, "
            f"lookup_centre = {lookup_centre}",
        ):
            EventCacheConfig(
                enabled=True,
                orientation="any",
                centre=centre,
                lookup_centre=lookup_centre,
            )
    for enabled, centre, lookup_centre in [
        (False, "midpoint", "mapped"),
        (True, "move_atom", "stored"),
    ]:
        config = EventCacheConfig(
            enabled=enabled,
            orientation="any",
            centre=centre,
            lookup_centre=lookup_centre,
        )
        assert (config.centre, config.lookup_centre) == (centre, lookup_centre)


_INPUT = Path(__file__).parent / "data" / "input.in"
_DIMER_AUDIT = {
    "EventSearch": {
        "style": "dimer",
        "refine_style": "py_artn",
        "active_volume": "True",
        "rmov": "9.0",
        "rbuff": "7.0",
    },
    "Dimer": {"start_radius": "3.0"},
    "EventCache": {"enabled": "True", "search": "True", "audit": "True"},
}
_PY_ARTN = {
    "EventSearch": {"style": "py_artn", "refine_style": "py_artn"},
    "EventCache": {"enabled": "True", "search": "True"},
}
_DIMER_NEEDS = "[EventCache] search = True with [EventSearch] style = dimer needs "


def _merged(keys: list[dict]) -> dict[str, dict]:
    """The keys of each dict by section, a later dict's value replacing an earlier one."""
    merged: dict[str, dict] = {}
    for update in keys:
        for section, values in update.items():
            merged.setdefault(section, {}).update(values)
    return merged


def _config_with(tmp_path: Path, *keys: dict) -> Config:
    """Read `tests/data/input.in` with the keys of each dict set, by section."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    parser.read(_INPUT)
    for section, values in _merged(list(keys)).items():
        found = [s for s in parser.sections() if s.strip() == section]
        if not found:
            parser.add_section(section)
        for key, value in values.items():
            parser[found[0] if found else section][key] = value
    path = tmp_path / "input.in"
    with path.open("w") as handle:
        parser.write(handle)
    return Config.from_ini_file(str(path))


@pytest.mark.parametrize(
    ("keys", "refusal"),
    [
        # Dimer search entries: audit only, centred, at the move atom, converged.
        ([_DIMER_AUDIT], None),
        ([_DIMER_AUDIT, {"EventSearch": {"refine_style": "partn"}}], None),
        (
            [_DIMER_AUDIT, {"EventCache": {"audit": "False"}}],
            _DIMER_NEEDS + "[EventCache] audit = True",
        ),
        (
            [_DIMER_AUDIT, {"EventCache": {"centre": "midpoint"}}],
            _DIMER_NEEDS + "[EventCache] centre = move_atom",
        ),
        (
            [_DIMER_AUDIT, {"EventCache": {"orientation": "any"}}],
            _DIMER_NEEDS + "[EventCache] orientation = same",
        ),
        (
            [_DIMER_AUDIT, {"EventCache": {"symmetry": "sofi"}}],
            _DIMER_NEEDS + "[EventCache] symmetry = none",
        ),
        (
            [_DIMER_AUDIT, {"EventCache": {"reverse": "True"}}],
            _DIMER_NEEDS + "[EventCache] reverse = False",
        ),
        (
            [_DIMER_AUDIT, {"EventSearch": {"active_volume": "False"}}],
            _DIMER_NEEDS + "[EventSearch] active_volume",
        ),
        (
            [_DIMER_AUDIT, {"Dimer": {"seakmc_acceptance": "True"}}],
            _DIMER_NEEDS + "[Dimer] seakmc_acceptance = False",
        ),
        (
            [_DIMER_AUDIT, {"Dimer": {"convergence": "norm"}}],
            _DIMER_NEEDS + "[Dimer] convergence = max_component",
        ),
        # forc_thr differs from r_forc_thr, so a check on the wrong key fails.
        (
            [
                _DIMER_AUDIT,
                {"Dimer": {"force_tolerance": "0.002"}},
                {"pARTn": {"forc_thr": "0.01", "r_forc_thr": "0.001"}},
            ],
            _DIMER_NEEDS + "[Dimer] force_tolerance <= [pARTn] r_forc_thr: "
            "a search converged less than a refinement cannot stand for one",
        ),
        (
            [
                _DIMER_AUDIT,
                {"Dimer": {"force_tolerance": "0.001"}},
                {"pARTn": {"forc_thr": "0.0005", "r_forc_thr": "0.002"}},
            ],
            None,
        ),
        (
            [_DIMER_AUDIT, {"pARTn": {"r_forc_thr": "nan"}}],
            _DIMER_NEEDS + "[Dimer] force_tolerance <= [pARTn] r_forc_thr: "
            "a search converged less than a refinement cannot stand for one",
        ),
        # Without search, or with the cache off, a dimer run is not checked.
        (
            [_DIMER_AUDIT, {"EventCache": {"search": "False", "audit": "False"}}],
            None,
        ),
        ([_DIMER_AUDIT, {"EventCache": {"enabled": "False", "audit": "False"}}], None),
        # The py_artn rule is unchanged.
        ([_PY_ARTN], None),
        (
            [_PY_ARTN, {"EventSearch": {"style": "partn"}}],
            "[EventCache] search = True needs [EventSearch] style = py_artn "
            "and refine_style = py_artn",
        ),
        (
            [_PY_ARTN, {"EventSearch": {"refine_style": "partn"}}],
            "[EventCache] search = True needs [EventSearch] style = py_artn "
            "and refine_style = py_artn",
        ),
        (
            [_PY_ARTN, {"pARTn": {"forc_thr": "0.002"}}],
            "[EventCache] search = True needs [pARTn] forc_thr <= r_forc_thr: "
            "a search converged less than a refinement cannot stand for one",
        ),
    ],
)
def test_event_cache_search_refuses_a_search_that_cannot_stand_for_a_refinement(
    tmp_path: Path, keys: list[dict], refusal: str | None
) -> None:
    """`[EventCache] search` is accepted for py_artn searches refined by py_artn, and for dimer searches only under audit, on the active volume, at the move atom, with the same orientation, no reverse, and convergence at least as tight as a refinement; every other combination is refused with its own message.

    Gap: the ratchet runs only accepted combinations, so no entry reaches a
    refusal, and a refusal that slipped would let an unaudited or uncentred
    dimer search stand for a refinement in a run that still finishes.
    """
    if refusal is None:
        config = _config_with(tmp_path, *keys)
        read = {
            "EventSearch": config.eventsearch.model_dump(),
            "EventCache": config.eventcache.model_dump(),
        }
        for section in read:
            for key, value in _merged(keys).get(section, {}).items():
                assert str(read[section][key]) == value
        return
    with pytest.raises(ValueError, match=re.escape(refusal)):
        _config_with(tmp_path, *keys)


def test_event_cache_sofi_symmetry_validation() -> None:
    """An enabled `[EventCache]` with `symmetry = sofi` refuses `orientation = any`, `lookup_centre = mapped`, and out-of-range SOFI thresholds, while accepting `move_atom` or `midpoint` with `orientation = same` and `lookup_centre = stored`.

    Gap: no examples-ratchet entry sets `symmetry = sofi`, so invalid SOFI
    settings would only fail at runtime if not guarded in `EventCacheConfig`.
    """
    with pytest.raises(
        ValidationError, match="symmetry = sofi requires orientation = same"
    ):
        EventCacheConfig(enabled=True, symmetry="sofi", orientation="any")
    with pytest.raises(
        ValidationError, match="symmetry = sofi requires lookup_centre = stored"
    ):
        EventCacheConfig(enabled=True, symmetry="sofi", lookup_centre="mapped")
    for bad_thr in (0.0, -0.05, 0.51):
        with pytest.raises(ValidationError):
            EventCacheConfig(enabled=True, symmetry="sofi", sofi_sym_thr=bad_thr)
    with pytest.raises(ValidationError):
        EventCacheConfig(enabled=True, symmetry="sofi", sofi_cut_radius=0.0)

    for centre in ("move_atom", "midpoint"):
        cfg = EventCacheConfig(
            enabled=True,
            symmetry="sofi",
            orientation="same",
            centre=centre,
            lookup_centre="stored",
        )
        assert (cfg.symmetry, cfg.centre) == ("sofi", centre)

    disabled = EventCacheConfig(
        enabled=False, symmetry="sofi", orientation="any", lookup_centre="mapped"
    )
    assert disabled.symmetry == "sofi"


def test_event_cache_sofi_refuses_graph_environment_style_and_init_agrees(
    tmp_path: Path,
) -> None:
    """`Config` refuses `[EventCache] symmetry = sofi` with `[AtomicEnvironment] style = graph`, and `EventCache.__init__` enforces the same SOFI orientation, lookup-centre, and half-cell cut checks.

    Gap: `style = graph` emits nauty hashes without `"crystal"` labels, so
    without a startup refusal SOFI would silently skip every step; the
    half-cell `sofi_cut_radius` check in `EventCache.__init__` is not reached
    by schema validation or the examples ratchet.
    """
    import numpy as np

    from pykmc.event_cache import EventCache

    with pytest.raises(
        ValueError,
        match=re.escape(
            "[EventCache] symmetry = sofi requires an [AtomicEnvironment] style "
            "that labels crystal atoms (cannot use style = graph)"
        ),
    ):
        _config_with(
            tmp_path,
            {"AtomicEnvironment": {"style": "graph"}},
            {"EventCache": {"enabled": "True", "symmetry": "sofi"}},
        )

    for style in ("cna/graph", "cna"):
        cfg = _config_with(
            tmp_path,
            {"AtomicEnvironment": {"style": style}},
            {"EventCache": {"enabled": "True", "symmetry": "sofi"}},
        )
        assert cfg.eventcache.symmetry == "sofi"

    # EventCache.__init__ refuses incompatible combinations even if constructed
    # directly with a disabled config, and enforces 2 * sofi_cut_radius < cell width.
    cell = np.eye(3, dtype=float) * 20.0
    pbc = np.array([True, True, True])
    with pytest.raises(ValueError, match="symmetry = sofi requires orientation = same"):
        EventCache(
            EventCacheConfig(enabled=False, symmetry="sofi", orientation="any"),
            saddle_disp_thr=0.001,
            cell=cell,
            pbc=pbc,
        )
    with pytest.raises(
        ValueError, match="symmetry = sofi requires lookup_centre = stored"
    ):
        EventCache(
            EventCacheConfig(enabled=False, symmetry="sofi", lookup_centre="mapped"),
            saddle_disp_thr=0.001,
            cell=cell,
            pbc=pbc,
        )
    with pytest.raises(ValueError, match="sofi_cut_radius"):
        EventCache(
            EventCacheConfig(
                enabled=True, radius=6.0, symmetry="sofi", sofi_cut_radius=10.0
            ),
            saddle_disp_thr=0.001,
            cell=cell,
            pbc=pbc,
        )
