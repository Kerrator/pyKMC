"""KMC draws from its own step generators, never from the global ones."""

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


@pytest.mark.parametrize("seed_line", ["", "seed = 777\n"])
def test_kmc_leaves_the_global_generators_alone(tmp_path, seed_line):
    # Every draw of a run comes from step_rng([Control] seed, step): KMC.__init__
    # must not seed Python's or numpy's global generator, with or without a seed.
    config = _config_with_seed(tmp_path, seed_line)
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
