"""The parameter log written by `pykmc.log.LogKMC.write_parameters`."""

import io
import logging
from pathlib import Path

from pykmc.config import Config
from pykmc.log import LogKMC

INPUT = Path(__file__).parent / "data" / "input.in"


def _parameter_log(tmp_path: Path, backend: str) -> list[str]:
    """The parameter log lines of tests/data/input.in with a Python ARTn refiner."""
    text = INPUT.read_text().replace(
        "style = partn\n",
        f"style = partn\nrefine_style = py_artn\npy_artn_force_backend = {backend}\n",
    )
    path = tmp_path / f"{backend}.in"
    path.write_text(text)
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
        logs.write_parameters("log", Config.from_ini_file(str(path)))
    finally:
        logger.handlers[:], logger.level, logger.propagate = saved
    return stream.getvalue().splitlines()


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
