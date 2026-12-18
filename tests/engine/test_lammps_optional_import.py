"""The LAMMPS engine module imports without LAMMPS and loads it only to start an engine."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run(code: str) -> dict:
    """Run `code` in a fresh interpreter from the checkout and return its JSON."""
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_engine_module_imports_where_lammps_is_missing() -> None:
    """With `lammps` blocked, the module imports, registers, and starting fails clearly."""
    code = (
        "import json, sys, types\n"
        "sys.modules['lammps'] = None\n"
        "import pykmc\n"
        "import pykmc.engine.lammps as module\n"
        "from pykmc.engine import Engine\n"
        "engine = module.LammpsEngine(config=types.SimpleNamespace(verbosity=0))\n"
        "try:\n"
        "    engine.start()\n"
        "    error = None\n"
        "except ImportError as exc:\n"
        "    error = str(exc)\n"
        "print(json.dumps({'file': pykmc.__file__,"
        " 'registered': 'lammps' in Engine._registry,"
        " 'import_errors': sorted(Engine._import_errors),"
        " 'error': error}))\n"
    )
    got = _run(code)

    assert Path(got["file"]).is_relative_to(ROOT)
    assert got["registered"]
    assert got["import_errors"] == []
    assert got["error"] is not None
    assert "LAMMPS Python module ('lammps')" in got["error"]


def test_import_pykmc_leaves_lammps_unloaded() -> None:
    """`import pykmc` does not load LAMMPS's Python module."""
    code = (
        "import json, sys\n"
        "import pykmc, pykmc.engine.lammps\n"
        "print(json.dumps({'lammps': 'lammps' in sys.modules}))\n"
    )

    assert _run(code) == {"lammps": False}
