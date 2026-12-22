"""The parameter log written by `pykmc.log.LogKMC.write_parameters`."""

import io
import json
import logging
from pathlib import Path

import pytest

from pykmc.config import Config
from pykmc.log import LogKMC, _git_info

INPUT = Path(__file__).parent / "data" / "input.in"


def _capture(write: object) -> str:
    """Return the text `write(logs)` sends to the "log" logger, line endings kept."""
    stream = io.StringIO()
    handler = {"class": "logging.StreamHandler", "stream": stream, "formatter": "m"}
    logger = logging.getLogger("log")
    saved = (logger.handlers[:], logger.level, logger.propagate)
    try:
        logs = LogKMC(
            {
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {"m": {"format": "%(message)s"}},
                "handlers": {"s": handler},
                "loggers": {"log": {"handlers": ["s"], "level": "INFO"}},
            }
        )
        write(logs)
    finally:
        logger.handlers[:], logger.level, logger.propagate = saved
    return stream.getvalue()


def _parameter_log(tmp_path: Path, backend: str) -> list[str]:
    """The parameter log lines of tests/data/input.in with a Python ARTn refiner."""
    text = INPUT.read_text().replace(
        "style = partn\n",
        f"style = partn\nrefine_style = py_artn\npy_artn_force_backend = {backend}\n",
    )
    path = tmp_path / f"{backend}.in"
    path.write_text(text)
    config = Config.from_ini_file(str(path))
    return _capture(lambda logs: logs.write_parameters("log", config)).splitlines()


def test_the_default_force_backend_is_left_out_of_the_parameter_log(
    tmp_path: Path,
) -> None:
    """py_artn_force_backend is logged only when it is not the default, lammps.

    The rust log is the default log plus exactly that one line, with the
    padding of every other line unchanged, so a default run's log is the one
    pyKMC wrote before the option existed.

    Gap: the examples ratchet compares pykmc.out and run counts, not
    pykmc.log, and lint runs no code.
    """
    default = _parameter_log(tmp_path, "lammps")
    rust = _parameter_log(tmp_path, "rust")
    assert not any("py_artn_force_backend" in line for line in default)
    added = [line for line in rust if line not in default]
    assert [line.split() for line in added] == [["py_artn_force_backend", ":", "rust"]]
    assert [line for line in rust if line not in added] == default


@pytest.mark.parametrize("preselect", [False, True])
def test_the_events_header_changes_only_with_preselected_directions(
    preselect: bool,
) -> None:
    """Without preselect_directions the events header is the base header.

    With it, only the backward-barrier line says the reverse barrier comes
    from the reconstructed path.

    Gap: the examples ratchet compares pykmc.out, not the events file.
    """
    header = _capture(
        lambda logs: logs.events_file_header("log", preselect_directions=preselect)
    ).splitlines()
    base = _capture(lambda logs: logs.events_file_header("log")).splitlines()
    backward = [line for line in header if "#dE backward" in line]
    if preselect:
        assert backward == [
            "\t #dE backward: Reverse barrier of the reconstructed path (eV)."
        ]
        assert [line for line in header if line not in backward] == [
            line for line in base if "#dE backward" not in line
        ]
    else:
        assert backward == [
            "\t #dE backward: Energy barrier of the backward reaction (eV)."
        ]
    assert header[0] == "#Actif Events Informations File"


def _write_parameters(tmp_path: Path, text: str) -> str:
    """The parameter log of the input `text`, line endings kept."""
    path = tmp_path / "run.in"
    path.write_text(text)
    config = Config.from_ini_file(str(path))
    return _capture(lambda logs: logs.write_parameters("log", config))


_ORDINARY = (
    INPUT.read_text()
    .replace("basin = True\n", "")
    .replace("[Basin]\nenergy_thr = 0.5\n", "")
)


@pytest.mark.parametrize("run", ["ordinary", "basin"])
def test_a_run_without_experimental_options_logs_the_base_parameters(
    tmp_path: Path, run: str
) -> None:
    """With every experimental option off, the parameter log is the one the base wrote.

    The expected files are the logs of the landing on pyKMC 1.0 (one
    [Control] seed, no [pARTn] zseed), padding included, of
    tests/data/input.in without a basin and with a plain [Control] basin,
    kept as JSON lists of lines so the padding survives git's whitespace
    check; joined with newlines they are the logs byte for byte.

    Gap: the examples ratchet compares pykmc.out and run counts, not
    pykmc.log, and lint runs no code.
    """
    text = _ORDINARY if run == "ordinary" else INPUT.read_text()
    expected = json.loads((INPUT.parent / "parameter_log" / f"{run}.json").read_text())
    assert _write_parameters(tmp_path, text) == "\n".join(expected)


def test_an_enabled_experimental_option_is_logged(tmp_path: Path) -> None:
    """An experimental option that is on is in the parameter log, with its settings.

    Gap: the examples ratchet compares pykmc.out and run counts, not
    pykmc.log, and lint runs no code.
    """
    local = INPUT.read_text().replace(
        "energy_thr = 0.5\n", "energy_thr = 0.5\nmax_states = 50\n"
    )
    lines = _write_parameters(
        tmp_path, local + "\n[Experimental]\nlocal_basins = True\n"
    ).splitlines()
    assert [line.split() for line in lines if "local_basins" in line] == [
        ["local_basins", ":", "True"]
    ]
    assert "experimental" in lines
    assert [line.split() for line in lines if "max_states" in line] == [
        ["max_states", ":", "50"]
    ]
    directions = _ORDINARY + (
        "\n[Reconstruction]\npreselect_directions = True\nsaddle_disp_thr = 0\n"
    )
    lines = _write_parameters(tmp_path, directions).splitlines()
    assert [line.split()[0] for line in lines if "direction" in line] == [
        "preselect_directions",
        "direction_position_thr",
        "direction_energy_thr",
        "direction_rate_rtol",
    ]
    union = _ORDINARY.replace(
        "style = partn", "style = py_artn\ndefect_volume_mode = union\nrmov = 2.5"
    )
    lines = _write_parameters(tmp_path, union).splitlines()
    keys = [line.split()[0] for line in lines if line.split()]
    assert [k for k in keys if k in ("search_budget", "C_ref", "B_max")] == [
        "search_budget",
        "C_ref",
        "B_max",
    ]
    assert [k for k in keys if k.startswith("defect_volume")] == [
        "defect_volume_mode",
        "defect_volume_radius",
        "defect_volume_margin",
    ]


def test_git_info_outside_repository(tmp_path: Path) -> None:
    assert _git_info(str(tmp_path)) == ("unknown", "unknown")
