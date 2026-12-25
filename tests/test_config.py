import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from pykmc.config import (
    BasinConfig,
    Config,
    EventCacheConfig,
    EventSearchConfig,
    RateConstantConfig,
    rust_eam_potential,
)


def test_active_volume_requires_rmov_and_rbuff():
    with pytest.raises(ValidationError, match="requires rbuff"):
        EventSearchConfig(style="partn", nsearch=10, active_volume=True, rmov=15.0)


def test_the_farthest_atom_limit_needs_the_refiner_that_reads_it(
    config_Cu: Config,
) -> None:
    """`r_delr_sad_max_thr` is refused unless native pARTn refines, which alone applies it, and has to be a finite length.

    Gap: every example leaves it unset, so an ignored limit would show nowhere.
    """
    data = config_Cu.model_dump(exclude_unset=True)
    data["partn"] = {**data["partn"], "r_delr_sad_max_thr": 0.4}
    data["eventsearch"]["refine_style"] = "partn"
    assert Config.model_validate(data).partn.r_delr_sad_max_thr == 0.4
    for value in (float("inf"), float("nan"), 0.0):
        bad = {**data, "partn": {**data["partn"], "r_delr_sad_max_thr": value}}
        with pytest.raises(ValidationError, match="r_delr_sad_max_thr"):
            Config.model_validate(bad)
    data["eventsearch"]["refine_style"] = "py_artn"
    with pytest.raises(ValidationError, match="r_delr_sad_max_thr"):
        Config.model_validate(data)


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
_PY_ARTN = "style = py_artn\nrefine_style = py_artn\npy_artn_force_backend = rust\n"


@pytest.mark.parametrize(
    ("section", "changes", "reason"),
    [
        ("eventsearch", {"rmov": None}, "defect_volume_radius or rmov"),
        ("eventsearch", {"rmov": float("inf")}, "finite rmov"),
        ("eventsearch", {"defect_volume_radius": 0}, "defect_volume_radius"),
        ("eventsearch", {"defect_volume_margin": -1}, "defect_volume_margin"),
        ("eventsearch", {"search_budget": "scaled", "B_max": 5}, "C_ref"),
        ("eventsearch", {"search_budget": "scaled", "C_ref": 2}, "B_max"),
        ("eventsearch", {"search_budget": "scaled", "C_ref": 0, "B_max": 5}, "C_ref"),
        ("eventsearch", {"search_budget": "scaled", "C_ref": 2, "B_max": 0}, "B_max"),
        (
            "eventsearch",
            {
                "search_budget": "scaled",
                "C_ref": 2,
                "B_max": 5,
                "defect_volume_mode": "off",
            },
            "defect_volume_mode",
        ),
        (
            "eventsearch",
            {"defect_volume_mode": "centred", "style": "dimer"},
            "local_system",
        ),
        (
            "eventsearch",
            {"defect_volume_mode": "shaped", "style": "dimer"},
            "local_system",
        ),
        ("eventsearch", {"style": "partn"}, "style = py_artn"),
        ("eventsearch", {"style": "dimer"}, "local_system = True"),
        ("dimer", {"local_system": False}, "local_system = True"),
        ("dimer", {"force_backend": "rust"}, "force_backend = lammps"),
        ("eventsearch", {"refine_style": "partn"}, "refine_style = py_artn"),
        ("eventcache", {"enabled": True, "search": True}, "EventCache"),
        ("control", {"recycle": True}, "recycle"),
        ("experimental", {"local_basins": True}, "local_basins"),
        ("eventsearch", {"py_artn_force_backend": "rust"}, "exact CPU LAMMPS"),
        ("lammps", {"search_cmdargs": ["-k", "on", "g", "1"]}, "exact CPU LAMMPS"),
        ("lammps", {"search_cmdargs": ["-sf", "gpu"]}, "exact CPU LAMMPS"),
        ("lammps", {"pair_style": "lj/cut 6.0"}, "pair_style eam"),
    ],
)
def test_defect_union_rejects_incompatible_input(
    section: str, changes: dict, reason: str
) -> None:
    """Defect volumes require a finite radius, exact EAM forces and fresh events.

    Gap: the examples exercise valid inputs and cannot catch a rejected mode
    silently falling through to per-atom forces or reusing a different domain.
    """
    data = Config.from_ini_file(str(_INPUT)).model_dump(exclude_unset=True)
    data["eventsearch"].update(style="py_artn", defect_volume_mode="union", rmov=2.5)
    if section == "dimer":
        data["eventsearch"]["style"] = "dimer"
        data["dimer"] = {"start": "region", "local_system": True}
    data.setdefault(section, {}).update(changes)
    with pytest.raises(ValidationError, match=reason):
        Config.model_validate(data)


@pytest.mark.parametrize(
    ("event_search", "lammps", "refused"),
    [
        (_PY_ARTN, {}, None),
        ("style = partn\npy_artn_force_backend = rust\n", {}, "neither style"),
        (
            _PY_ARTN + "active_volume = True\nrmov = 6.0\nrbuff = 4.0\n"
            "py_artn_forces = av\n",
            {},
            None,
        ),
        (_PY_ARTN, {"pair_style": "eam/fs"}, None),
        (
            _PY_ARTN,
            {"pair_style": "eam/fs", "pair_coeff": "* * a.eam.fs Cr Ni"},
            "eam/fs with one element mapped",
        ),
        (_PY_ARTN, {"pair_style": "eam/alloy zbl"}, "the search pair style is"),
        (
            _PY_ARTN,
            {"pair_coeff": "[* * a.eam Ni, * * b.eam Ni]"},
            "a single pair_coeff",
        ),
        (_PY_ARTN, {"pair_coeff": "* * a.eam Cr Ni"}, None),
        (_PY_ARTN, {"pair_coeff": "* * a.eam Cr NULL"}, "maps a type to NULL"),
        (_PY_ARTN, {"pair_coeff": "* * a.eam"}, "a single pair_coeff"),
        (_PY_ARTN + "py_artn_force_predictor = reuse\n", {}, None),
        (
            "style = py_artn\nrefine_style = py_artn\npy_artn_force_predictor = chemgp\n",
            {},
            "needs py_artn_force_backend = rust",
        ),
        (
            _PY_ARTN + "py_artn_force_predictor = chemgp\nactive_volume = True\n"
            "rmov = 6.0\nrbuff = 4.0\npy_artn_forces = av\n",
            {},
            "chemgp is not validated on the active volume",
        ),
    ],
    ids=[
        "supported",
        "no_py_artn",
        "supported_on_the_active_volume",
        "eam_fs",
        "eam_fs_two_species",
        "another_pair_style",
        "two_tables",
        "two_species",
        "null_type",
        "no_element",
        "predictor_on_rust",
        "predictor_without_rust",
        "chemgp_on_the_active_volume",
    ],
)
def test_rust_force_backend_is_refused_when_the_input_is_read(
    tmp_path: Path, event_search: str, lammps: dict, refused: str | None
) -> None:
    """`py_artn_force_backend = rust` loads only on an input it can run, else names why.

    Gap: the ratchet runs supported inputs only, and lint never reads an input.
    """
    text = _INPUT.read_text().replace("style = partn\n", event_search)
    for key, value in lammps.items():
        text = re.sub(rf"^{key} = .*$", f"{key} = {value}", text, flags=re.M)
    path = tmp_path / "input.in"
    path.write_text(text)
    if refused is None:
        config = Config.from_ini_file(str(path))
        assert config.eventsearch.py_artn_force_backend == "rust"
        return
    with pytest.raises(ValueError, match=re.escape(refused)):
        Config.from_ini_file(str(path))


def test_rust_force_backend_help_says_refinement_stays_on_partn() -> None:
    """The Rust backend's help, and its generated docs entry, say refinement stays on pARTn.

    Gap: lint and the ratchet read no help text, and nothing compares the
    description with docs/parameters_details.md.
    """
    fields = EventSearchConfig.model_fields
    description = fields["py_artn_force_backend"].description
    assert fields["refine_style"].default == "partn"
    for claim in (
        "'rust' supplies forces only to the Python ARTn stages",
        "With `refine_style = partn`, the default, refinement stays on pARTn and LAMMPS",
        "the default is `refine_style = py_artn` instead, so refinement gets Rust "
        "forces too, when the active volume is enabled on a Kokkos GPU search "
        "instance",
    ):
        assert claim in description
    docs = Path(__file__).parents[1] / "docs" / "parameters_details.md"
    assert description in docs.read_text()


@pytest.mark.parametrize(
    ("pair_coeff", "outcome"),
    [
        ("* * missing\\Ni.eam Ni", ("missing\\Ni.eam", ["Ni"], "setfl")),
        ('* * "my pots/Ni.eam" Ni', ("my pots/Ni.eam", ["Ni"], "setfl")),
        ("* * pots/ Ni", "ends in a path separator"),
        ("* * NiFeCr.eam Cr Ni", ("NiFeCr.eam", ["Cr", "Ni"], "setfl")),
    ],
    ids=["backslash_kept", "quoted_space", "trailing_slash", "two_elements"],
)
def test_rust_potential_is_read_from_pair_coeff_as_lammps_reads_it(
    pair_coeff: str, outcome: tuple[str, list[str], str] | str
) -> None:
    """The Rust backend's potential file and elements are the words LAMMPS reads.

    A backslash stays (a Windows path is not a shell escape); quotes group;
    a name ending in a path separator, a directory, is refused as LAMMPS does;
    the elements are every word after the file, one per atom type.

    Gap: the ratchet's inputs give plain POSIX paths, and lint reads no input.
    """
    lammps = SimpleNamespace(pair_style="eam/alloy", pair_coeff=[pair_coeff])
    if isinstance(outcome, tuple):
        assert rust_eam_potential(lammps) == outcome
        return
    with pytest.raises(ValueError, match=outcome):
        rust_eam_potential(lammps)


def test_htst_defaults() -> None:
    config = RateConstantConfig(style="htst")

    assert config.rmov == 8.0
    assert config.rbuff is None
    assert config.hessian_dir is None
    assert config.fd_step == 0.01


@pytest.mark.parametrize(
    ("key", "value"),
    [("rmov", value) for value in ["0", "-1", "nan", "inf", "full", "av"]]
    + [(key, value) for key in ("rbuff", "fd_step") for value in ["0", "nan", "inf"]],
)
def test_radii_and_fd_step_are_positive_and_finite(key: str, value: str) -> None:
    assert RateConstantConfig(style="htst", rmov="6.5").rmov == 6.5
    with pytest.raises(ValidationError, match=key):
        RateConstantConfig(style="htst", **{key: value})


@pytest.mark.parametrize("value", [1e13, 0.0, -1.0, float("nan")])
def test_htst_refuses_a_k0_in_hz_or_not_positive(value: float) -> None:
    assert RateConstantConfig(style="constant", k0=1e13).k0 == 1e13
    with pytest.raises(ValidationError, match="k0"):
        RateConstantConfig(style="htst", k0=value)


@pytest.mark.parametrize(
    "key",
    [
        "premin",
        "nu0_zone_radius",
        "require_one_negative_mode",
        "nu0_min_THz",
        "nu0_max_THz",
        "free_radius",
        "shell_width",
    ],
)
def test_removed_htst_keys_are_refused_by_name(tmp_path: Path, key: str) -> None:
    """A [RateConstant] key of an earlier HTST version is refused by name, under
    style = constant as under style = htst; an input without it still loads.

    Gap: the ratchet runs current inputs only, and lint never reads an input.
    """
    path = tmp_path / "input.in"
    for style, k0 in (("constant", "1e12"), ("htst", "10.0")):
        text = _INPUT.read_text().replace(
            "style = constant\nk0 = 1e12\n", f"style = {style}\nk0 = {k0}\n"
        )
        path.write_text(text)
        assert Config.from_ini_file(str(path)).rateconstant.style == style
        path.write_text(text.replace("T = 300.0\n", f"T = 300.0\n{key} = 1\n"))
        with pytest.raises(ValueError, match=key):
            Config.from_ini_file(str(path))


def test_one_event_without_a_clock_is_refused():
    """A one-event basin names its clock, or the configuration is refused.

    Gap: lint does not load a deck, and no ratchet entry sets this key.
    """
    with pytest.raises(ValidationError, match="one_event_clock_placeholder"):
        BasinConfig(one_event_placeholder=True)
    for clock in ("rate", "queue"):
        named = BasinConfig(
            one_event_placeholder=True, one_event_clock_placeholder=clock
        )
        assert named.one_event_clock_placeholder == clock
    BasinConfig()


@pytest.mark.parametrize(
    ("basin_keys", "experimental", "outcome"),
    [
        ("", "", []),
        ("", "local_basins = false\n", []),
        ("", "no_such_feature = true\n", "no_such_feature"),
        ("max_states = 8\n", "", "set [Experimental] local_basins = true"),
        ("solver = auto\n", "", "set [Experimental] local_basins = true"),
        ("solver = auto\n", "local_basins = true\n", ["local_basins"]),
        (
            "one_event_placeholder = True\none_event_clock_placeholder = rate\n"
            "one_event_truncate_cap = 4\n",
            "",
            "[Basin] one_event_truncate_cap",
        ),
        ("", "adaptive_basins = true\n", "needs [Experimental] local_basins"),
        (
            "chain_detect_base_style = global/reconstruction\n",
            "",
            "set [Experimental] local_basins = true",
        ),
        ("d_exit = 1.0\n", "local_basins = true\n", "d_exit needs the whole-defect"),
        (
            "max_states = 8\n",
            "local_basins = true\nadaptive_basins = true\n",
            ["local_basins", "adaptive_basins"],
        ),
    ],
    ids=[
        "legacy",
        "explicit_false",
        "unknown_key",
        "selected_without_key",
        "solver_without_key",
        "solver_with_key",
        "truncate_cap_without_key",
        "missing_dependency",
        "base_style_without_key",
        "d_exit_without_volume",
        "combination",
    ],
)
def test_experimental_keys_permit_only_their_own_selection(
    tmp_path: Path, basin_keys: str, experimental: str, outcome: list | str
) -> None:
    """An experimental selection needs its own true key and the keys it depends on.

    Gap: no ratchet entry or lint step reads an [Experimental] section.
    """
    from pykmc.experimental import active

    text = _INPUT.read_text().replace("[Basin]\n", "[Basin]\n" + basin_keys)
    if experimental:
        text += "\n[Experimental]\n" + experimental
    path = tmp_path / "input.in"
    path.write_text(text)
    if isinstance(outcome, str):
        with pytest.raises(ValueError, match=re.escape(outcome)):
            Config.from_ini_file(str(path))
        return
    assert active(Config.from_ini_file(str(path))) == outcome


def test_dimer_dav_local_basins_and_adaptive_cache_combine(tmp_path: Path) -> None:
    """The dimer with DAV, local basins and the adaptive cache combine only when opted in.

    Gap: no ratchet entry or lint step reads a deck with all four features on.
    """
    from pykmc.basins.local_loop import LocalBasinLoop
    from pykmc.experimental import active, in_use, step_hooks

    text = (
        _INPUT.read_text()
        .replace("style = partn", "style = dimer\nrefine_style = py_artn")
        .replace("nsearch = 10", "nsearch = 10\npy_artn_forces = full")
        .replace(
            "energy_thr = 0.5",
            "energy_thr = 0.5\none_event_placeholder = True\n"
            "one_event_clock_placeholder = rate",
        )
    )
    text += (
        "\n[Dimer]\nstart_radius = 3.0\ndav = True\n\n[EventCache]\nenabled = True\n"
    )
    text += "strategy = adaptive_check\n"
    path = tmp_path / "input.in"
    path.write_text(text)
    with pytest.raises(ValueError, match="basins"):
        Config.from_ini_file(str(path))
    path.write_text(text + "\n[Experimental]\nlocal_basins = true\n")
    with pytest.raises(ValueError, match="Adaptive cache"):
        Config.from_ini_file(str(path))
    path.write_text(
        text + "\n[Experimental]\nlocal_basins = true\nadaptive_basins = true\n"
    )
    config = Config.from_ini_file(str(path))
    assert (config.eventsearch.style, config.dimer.dav) == ("dimer", True)
    assert config.dimer.reuse_neighbor_list
    assert config.control.basin and config.basin.one_event_placeholder
    assert config.eventcache.strategy == "adaptive_check"
    assert active(config) == ["local_basins", "adaptive_basins"]
    assert in_use(config) == ["local_basins", "adaptive_basins", "adaptive_cache"]
    assert [type(hook) for hook in step_hooks(config)] == [LocalBasinLoop]
    # Directed rates stay refused beside the combination's basins and cache.
    path.write_text(
        path.read_text()
        + "\n[Reconstruction]\npreselect_directions = True\nsaddle_disp_thr = 0.0\n"
    )
    with pytest.raises(ValueError, match="preselect_directions"):
        Config.from_ini_file(str(path))


@pytest.mark.parametrize(
    ("control", "extra", "refusal"),
    [
        ("bias = True", "\n[Bias]\nstyle = direction\ndirection = 1 0 0\n", "bias"),
        ("restart_file = restart_4.npz", "", "restart_file"),
    ],
    ids=["bias", "restart"],
)
def test_live_basins_refuse_what_they_cannot_carry(
    tmp_path: Path, control: str, extra: str, refusal: str
) -> None:
    """A run holding live basins refuses selection bias and a restart file.

    Gap: no ratchet entry holds a live basin. Its selection skipped the bias,
    and a restart file dropped the held draws, both without a word.
    """
    text = (
        _INPUT.read_text().replace("basin = True", "basin = True\n" + control)
        + extra
        + "\n[Experimental]\nlocal_basins = true\n"
    )
    path = tmp_path / "input.in"
    path.write_text(text)
    Config.from_ini_file(str(path))
    path.write_text(
        text.replace(
            "energy_thr = 0.5",
            "energy_thr = 0.5\none_event_placeholder = True\n"
            "one_event_clock_placeholder = rate",
        )
    )
    with pytest.raises(ValueError, match=f"\\[Control\\] {refusal}"):
        Config.from_ini_file(str(path))


@pytest.mark.parametrize(
    ("section", "keys", "feature"),
    [
        (None, {}, None),
        ("rateconstant", {"style": "htst", "k0": 10.0}, "htst"),
        (
            "reconstruction",
            {"preselect_directions": True, "saddle_disp_thr": 0.0},
            "preselect_directions",
        ),
        (
            "eventsearch",
            {"style": "py_artn", "defect_volume_mode": "union", "rmov": 3.0},
            "defect_volumes",
        ),
    ],
    ids=["default", "htst", "directions", "defect_volumes"],
)
def test_selected_experiments_need_no_key(
    config_Cu: Config, section: str | None, keys: dict, feature: str | None
) -> None:
    """A feature chosen by its own default-off selector is experimental with no key.

    Gap: no ratchet entry or lint step reads which experimental features a deck uses.
    """
    from pykmc.experimental import in_use

    data = config_Cu.model_dump(exclude_unset=True)
    if section is not None:
        data[section] = {**data.get(section, {}), **keys}
    config = Config.model_validate(data)
    assert in_use(config) == ([] if feature is None else [feature])


def test_directional_selection_compatibility(config_Cu: Config) -> None:
    """Require complete saddles and a fresh unbiased ordinary event list.

    The event cache is refused with every strategy, direct or adaptive.

    Gap: The standard examples never combine these options.
    """
    data = config_Cu.model_dump(exclude_unset=True)
    data["reconstruction"] = {"preselect_directions": True}
    with pytest.raises(ValidationError, match="saddle_disp_thr"):
        Config.model_validate(data)
    data["reconstruction"]["saddle_disp_thr"] = 0.0
    data["eventrecycling"] = {"style": "displacement"}
    data["bias"] = {"style": "direction", "direction": [1, 0, 0]}
    Config.model_validate(data)
    for section, keys in (
        ("control", {"basin": True}),
        ("control", {"bias": True}),
        ("control", {"recycle": True}),
        ("eventcache", {"enabled": True}),
        ("eventcache", {"enabled": True, "strategy": "adaptive_check"}),
        ("eventcache", {"enabled": True, "strategy": "adaptive_refine"}),
    ):
        options = {**data.get(section, {}), **keys}
        with pytest.raises(ValidationError, match="preselect_directions"):
            Config.model_validate({**data, section: options})
