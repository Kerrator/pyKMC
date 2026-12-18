"""Tests for `[EventSearch] style = dimer` and the `[Dimer]` section."""

from pathlib import Path

import pytest

from pykmc.config import Config, DimerConfig
from pykmc.dimer import _DimerSearch, dimer_search

from .test_dimer import public_options

INPUT = Path(__file__).parent / "data" / "input.in"


def _write_input(
    tmp_path: Path,
    style: str = "dimer",
    dimer: str | None = "start_radius = 3.0",
    partn: bool = True,
) -> str:
    text = INPUT.read_text().replace("style = partn", f"style = {style}")
    if not partn:
        text = text.replace("[pARTn] \n", "")
        assert "[pARTn]" not in text
    if dimer is not None:
        text += f"\n[Dimer]\n{dimer}\n"
    path = tmp_path / "input.in"
    path.write_text(text)
    return str(path)


def test_dimer_defaults_follow_the_design_record(tmp_path: Path) -> None:
    dimer = Config.from_ini_file(_write_input(tmp_path)).dimer

    # Decision 12: the local start is the default.
    assert dimer.start == "local"
    # Decision 15: the largest force component, below 1e-3 eV/Å.
    assert dimer.convergence == "max_component"
    assert dimer.force_tolerance == 1e-3
    # Decision 14: SEAKMC's separation and step sizes.
    assert dimer.separation == 0.005
    assert dimer.trial_step == 0.015
    assert dimer.max_step == 0.05
    # DAV is on unless the input turns it off.
    assert dimer.dav is True


def test_dimer_algorithm_options_match_the_core_keywords_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker consumes the engine option and forwards the algorithm options."""
    defaults = public_options(monkeypatch, _DimerSearch, dimer_search)
    section = DimerConfig(start_radius=3.0).model_dump()

    assert section.pop("reuse_neighbor_list") is True
    assert section.pop("local_system") is False
    assert section.pop("local_system_margin") == 0.5
    assert section.pop("force_backend") == "lammps"
    # Each passed explicitly reaches the search; omitted, each is the default.
    given = public_options(monkeypatch, _DimerSearch, dimer_search, **section)
    for name, value in section.items():
        assert given[name] == value
        if name != "start_radius":
            assert defaults[name] == value


def test_dimer_reuses_neighbor_lists_by_default_and_crop_is_opt_in(
    tmp_path: Path,
) -> None:
    settings = Config.from_ini_file(_write_input(tmp_path)).dimer.model_dump()
    assert settings["reuse_neighbor_list"] is True
    assert settings["local_system"] is False


@pytest.mark.parametrize(
    ("option", "value"), [("reuse_neighbor_list", False), ("local_system", True)]
)
def test_dimer_worker_optimizations_follow_the_input(
    tmp_path: Path, option: str, value: bool
) -> None:
    path = _write_input(tmp_path, dimer=f"start_radius = 3.0\n{option} = {value}")

    assert Config.from_ini_file(path).dimer.model_dump()[option] is value


@pytest.mark.parametrize("option", ["reuse_neighbor_list", "local_system"])
def test_dimer_rejects_unsupported_worker_optimizations_before_dispatch(
    tmp_path: Path,
    option: str,
) -> None:
    path = Path(_write_input(tmp_path))
    hybrid = path.read_text().replace("eam/alloy", "hybrid/overlay eam/alloy zbl 1 2")
    path.write_text(hybrid)
    assert Config.from_ini_file(str(path)).dimer.model_dump()[option] is False

    path.write_text(hybrid + f"{option} = True\n")
    with pytest.raises(ValueError, match=f"{option} requires pair_style"):
        Config.from_ini_file(str(path))


def test_region_start_needs_no_radius(tmp_path: Path) -> None:
    config = Config.from_ini_file(_write_input(tmp_path, dimer="start = region"))

    assert config.dimer.start == "region"
    assert config.dimer.start_radius is None


@pytest.mark.parametrize(
    "settings, option",
    [
        ({"dimer": None}, "dimer"),
        ({"partn": False}, "partn"),
        ({"dimer": "start = local"}, "start_radius"),
        ({"dimer": "start_radius = 3.0\ntrial_step = 0.05"}, None),
        ({"dimer": "start_radius = 0"}, None),
        ({"dimer": "start_radius = 3.0\nforce_tolerance = 0"}, None),
        ({"dimer": "start_radius = 3.0\nconvergence = rms"}, None),
        ({"dimer": "start = sphere\nstart_radius = 3.0"}, None),
    ],
    ids=[
        "no-dimer",
        "no-partn",
        "no-radius",
        "step",
        "radius",
        "force",
        "rms",
        "start",
    ],
)
def test_malformed_dimer_section_fails(tmp_path: Path, settings, option) -> None:
    """Reject missing sections and invalid dimer options before dispatch."""
    with pytest.raises(ValueError, match=option):
        Config.from_ini_file(_write_input(tmp_path, **settings))


def test_partn_input_needs_no_change() -> None:
    config = Config.from_ini_file(str(INPUT))

    assert config.eventsearch.style == "partn"
    assert config.dimer is None


def test_partn_does_not_need_a_dimer_section_and_ignores_one(tmp_path: Path) -> None:
    config = Config.from_ini_file(_write_input(tmp_path, style="partn"))

    assert config.eventsearch.style == "partn"


@pytest.mark.parametrize(
    ("pair_style", "supported"),
    [
        ("eam/alloy", True),
        ("eam/fs", True),
        ("eam/fs/kk", True),
        ("mtp pot.mtp chunksize 32768", True),
        ("mtp/small pot.mtp chunksize 32768", True),
        ("mtp/kk pot.mtp chunksize 32768", True),
        ("sw", True),
        ("mtp/extrapolation pot.almtp", False),
        ("hybrid/overlay eam/alloy zbl 1 2", False),
        ("lj/cut 6.0", False),
    ],
)
def test_neighbor_reuse_goes_by_the_first_word_of_pair_style(
    pair_style: str, supported: bool
) -> None:
    from pykmc.config import supports_neighbor_reuse, validate_dimer_neighbor_reuse

    assert supports_neighbor_reuse(pair_style) is supported
    if supported:
        validate_dimer_neighbor_reuse(pair_style)
    else:
        with pytest.raises(ValueError, match="reuse_neighbor_list requires pair_style"):
            validate_dimer_neighbor_reuse(pair_style)
