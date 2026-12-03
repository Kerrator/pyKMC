import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from pykmc.config import Config, EventSearchConfig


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
            "does not support py_artn_forces = av",
        ),
        (
            _PY_ARTN + "py_artn_forces = av\n",
            {},
            "does not support py_artn_forces = av",
        ),
        (_PY_ARTN, {"pair_style": "eam/fs"}, "the search pair style is 'eam/fs'"),
        (
            _PY_ARTN,
            {"pair_coeff": "[* * a.eam Ni, * * b.eam Ni]"},
            "a single pair_coeff",
        ),
        (_PY_ARTN, {"pair_coeff": "* * a.eam Ni Cr"}, "one species"),
    ],
    ids=[
        "supported",
        "no_py_artn",
        "av",
        "av_with_active_volume_off",
        "eam_fs",
        "two_tables",
        "two_species",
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
