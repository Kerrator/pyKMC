"""pyKMC loads and runs without pypARTn, pARTn's Python module, unless pARTn is asked for.

Only `[EventSearch] style = partn` and `refine_style = partn` (the default) run
pARTn. A run that asks for it where pypARTn does not import stops once the input
is read, before any engine starts, and the message names pypARTn. No LAMMPS:
the engine module is imported with an empty stand-in for LAMMPS's module.
"""

import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

import pykmc.run as run
from pykmc.config import Config, check_pypartn

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path(__file__).parent / "data" / "input.in"

# pypARTn blocked from import; LAMMPS's module replaced by an empty one.
_NO_PYPARTN = (
    "import sys, types; sys.modules['pypARTn'] = None; "
    "lmp = types.ModuleType('lammps'); lmp.lammps = object; "
    "sys.modules['lammps'] = lmp; "
)


def _input(tmp_path: Path, style: str, refine_style: str | None) -> str:
    """tests/data/input.in with the search style and, if given, refine_style."""
    text = INPUT.read_text().replace("style = partn", f"style = {style}")
    if refine_style is not None:
        text = text.replace(
            "emin_event = 0.0", f"emin_event = 0.0\nrefine_style = {refine_style}"
        )
    if style == "dimer":
        text += "\n[Dimer]\nstart_radius = 3.0\n"
    path = tmp_path / "input.in"
    path.write_text(text)
    return str(path)


@pytest.fixture
def no_pypartn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import pypARTn`` fail, as where it is not installed."""
    monkeypatch.setitem(sys.modules, "pypARTn", None)


def test_pykmc_and_its_lammps_engine_import_without_pypartn() -> None:
    """The engine, the active-volume setup and the Python ARTn extension import."""
    code = _NO_PYPARTN + (
        "import pykmc, pykmc.engine.lammps, pykmc.activevolume.active_volume, "
        "pykmc.engine.py_artn_search; "
        "from pykmc.engine.lammps import LammpsEngine; "
        "from pykmc.activevolume.active_volume import partn_search_AV; "
        "from pykmc.engine.py_artn_search import PyArtnSearchExtension; "
        "assert sys.modules['pypARTn'] is None"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


@pytest.mark.parametrize(
    "style, refine_style, installed, needs",
    [
        ("partn", None, False, ("style", "refine_style")),
        ("partn", "py_artn", False, ("style",)),
        ("py_artn", None, False, ("refine_style",)),
        ("dimer", "partn", False, ("refine_style",)),
        ("py_artn", "py_artn", False, None),
        ("dimer", "py_artn", False, None),
        ("partn", None, True, None),
    ],
)
def test_pypartn_requirement_by_search_and_refinement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    style: str,
    refine_style: str | None,
    installed: bool,
    needs: tuple[str, ...] | None,
) -> None:
    """Only a search or refinement using pARTn requires its Python module."""
    module = types.ModuleType("pypARTn") if installed else None
    monkeypatch.setitem(sys.modules, "pypARTn", module)
    config = Config.from_ini_file(_input(tmp_path, style, refine_style))
    if needs is None:
        check_pypartn(config)
        return
    with pytest.raises(ValueError, match="pypARTn") as err:
        check_pypartn(config)
    assert ("refine_style" in config.eventsearch.model_fields_set) == (
        refine_style is not None
    )
    for option in needs:
        assert re.search(rf"\b{option}\s*=\s*partn\b", str(err.value))


def test_run_stops_before_any_engine_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_pypartn: None
) -> None:
    """run.main refuses a pARTn input before it builds the engine factory."""
    built = []
    monkeypatch.setattr(run, "EngineManagerFactory", lambda **kw: built.append(kw))
    monkeypatch.setattr(
        sys, "argv", ["pykmc", "-in", _input(tmp_path, "py_artn", None)]
    )
    with pytest.raises(ValueError, match="pypARTn"):
        run.main()
    assert built == []
