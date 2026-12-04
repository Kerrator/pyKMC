import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from pykmc.config import Config, EventSearchConfig, rust_eam_potential


def test_active_volume_requires_rmov_and_rbuff():
    with pytest.raises(ValidationError, match="requires rbuff"):
        EventSearchConfig(style="partn", nsearch=10, active_volume=True, rmov=15.0)


_INPUT = Path(__file__).parent / "data" / "input.in"
_PY_ARTN = "style = py_artn\nrefine_style = py_artn\npy_artn_force_backend = rust\n"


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
        (_PY_ARTN, {"pair_style": "eam/fs"}, "the search pair style is 'eam/fs'"),
        (
            _PY_ARTN,
            {"pair_coeff": "[* * a.eam Ni, * * b.eam Ni]"},
            "a single pair_coeff",
        ),
        (_PY_ARTN, {"pair_coeff": "* * a.eam Ni Cr"}, "one species"),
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
        "two_tables",
        "two_species",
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
        ("* * missing\\Ni.eam Ni", ("missing\\Ni.eam", "Ni")),
        ('* * "my pots/Ni.eam" Ni', ("my pots/Ni.eam", "Ni")),
        ("* * pots/ Ni", "ends in a path separator"),
    ],
    ids=["backslash_kept", "quoted_space", "trailing_slash"],
)
def test_rust_potential_is_read_from_pair_coeff_as_lammps_reads_it(
    pair_coeff: str, outcome: tuple[str, str] | str
) -> None:
    """The Rust backend's potential file is the word LAMMPS reads from pair_coeff.

    A backslash stays (a Windows path is not a shell escape); quotes group;
    a name ending in a path separator, a directory, is refused as LAMMPS does.

    Gap: the ratchet's inputs give plain POSIX paths, and lint reads no input.
    """
    lammps = SimpleNamespace(pair_style="eam/alloy", pair_coeff=[pair_coeff])
    if isinstance(outcome, tuple):
        assert rust_eam_potential(lammps) == outcome
        return
    with pytest.raises(ValueError, match=outcome):
        rust_eam_potential(lammps)
