"""Constructing KMC with a seed must make Python's and numpy's RNG reproducible."""

import random
import textwrap
from types import SimpleNamespace
import numpy as np
import pytest
from pykmc.atomic_environment import AtomicEnvironment
from pykmc.config import Config
from pykmc.kmc import KMC

from tests.test_config_seed import _MINIMAL_INI


def _config_with_seed(tmp_path, seed_line):
    ini_text = _MINIMAL_INI.replace("seed = 12345\n", seed_line)
    ini = tmp_path / "input.in"
    ini.write_text(textwrap.dedent(ini_text))
    return Config.from_ini_file(str(ini))


def test_seed_makes_random_reproducible(tmp_path):
    config = _config_with_seed(tmp_path, "seed = 777\n")
    KMC(config)
    first = [random.random() for _ in range(5)]
    first_np = np.random.random(5).tolist()
    KMC(config)
    second = [random.random() for _ in range(5)]
    second_np = np.random.random(5).tolist()
    assert first == second
    assert first_np == second_np


def test_no_seed_does_not_pin_rng(tmp_path):
    # With no seed, KMC.__init__ must not call random.seed or np.random.seed (so a
    # pre-set state survives).
    config = _config_with_seed(tmp_path, "")
    random.seed(999)
    np.random.seed(999)
    sentinel = random.random()
    sentinel_np = np.random.random()
    random.seed(999)
    np.random.seed(999)
    KMC(config)
    assert random.random() == sentinel  # KMC did not reseed
    assert np.random.random() == sentinel_np


def test_new_environments_are_sorted():
    # Set order follows Python's per-process string hashing. Without the sort, the
    # central atoms would be drawn in a different order in every run, seed or not.
    ids = [f"env{k:02d}" for k in range(12)]
    stub = SimpleNamespace(atomic_environment_list=ids[::-1] * 3)
    visited = {"env03", "env07"}
    new = AtomicEnvironment.get_new_environments(stub, visited)
    assert new == [i for i in ids if i not in visited]


def test_restart_continues_driver_streams(tmp_path, monkeypatch):
    """Restart resumes both driver streams, including cached Gaussian draws.

    Gap: startup seeding tests and ratchets do not load a saved checkpoint.
    """
    monkeypatch.chdir(tmp_path)
    config = _config_with_seed(tmp_path, "seed = 0\n")
    kmc = KMC(config)
    kmc.loggers = SimpleNamespace(_start_wall_time=0.0)
    # A Gaussian draw leaves a cached value in each generator.
    random.gauss(0, 1)
    np.random.normal()
    kmc._save_restart_file(7, 1.25)

    expected = (
        random.gauss(0, 1),
        random.random(),
        np.random.normal(),
        *np.random.random(4),
    )
    config.control.restart_file = str(tmp_path / "restart_7.npz")
    resumed = KMC(config)
    resumed.loggers = SimpleNamespace(_start_wall_time=0.0)
    step, time = resumed._load_restart_file(str(tmp_path / "restart_7.npz"))
    assert step == 7
    assert time == pytest.approx(1.25)
    assert (
        random.gauss(0, 1),
        random.random(),
        np.random.normal(),
        *np.random.random(4),
    ) == pytest.approx(expected)


def test_legacy_restart_keeps_startup_streams(tmp_path):
    """Old checkpoints restore clock information without changing RNG state.

    Gap: current-format replay does not exercise legacy checkpoints.
    """
    config = _config_with_seed(tmp_path, "seed = 0\n")
    archive = tmp_path / "legacy.npz"
    np.savez(archive, last_step=5, last_time=0.5, total_wall_time=3.0)
    config.control.restart_file = str(archive)
    kmc = KMC(config)
    kmc.loggers = SimpleNamespace(_start_wall_time=20.0)
    step, time = kmc._load_restart_file(str(archive))
    assert step == 5
    assert time == pytest.approx(0.5)
    assert kmc.loggers._start_wall_time == pytest.approx(17.0)
    assert random.random() == pytest.approx(random.Random(0).random())
    assert np.random.random() == pytest.approx(np.random.RandomState(0).random())
