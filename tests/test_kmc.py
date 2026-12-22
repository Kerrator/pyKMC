"""Check search logging and restart data in the KMC loop."""

from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pykmc.config import Config
from pykmc.eventsearch import EventSearch
from pykmc.info_simulation import info_event_search_records
from pykmc.kmc import KMC
from pykmc.rng import draw_seed, step_rng
from .eventsearch.test_eventsearch import StubLoggers, StubStrategy, _system
from .test_search_rules import _searches


def test_scaled_budget_preserves_legacy_requests_and_seeds(tmp_path: Path) -> None:
    """Scale per physical defect and keep the legacy sites, seeds and later draws.

    Gap: the examples do not share new labels across merged components or
    check the step generator's state after supplemental searches.
    """

    class Manager:
        def submit(self, *args, **kwargs):
            cutoff = Future()
            cutoff.set_result(1.0)
            return cutoff

    # Six components in one execution group, then a per-site fallback.
    # Centre 13 has a new label but is inactive.
    x = [0, 1, 2, 6, 7, 11, 12, 13, 14, 15, 16, 17, 21, 25, 29, 33]
    labels = list("aao" + "bc" + "aoooooo" + "o" + "a" + "a" + "d")
    original = (Path(__file__).parent / "data" / "input.in").read_text()
    path = tmp_path / "input.in"

    def run(budget: str):
        path.write_text(
            original.replace("style = partn", "style = py_artn")
            .replace("n_steps = 10", "seed = 72\nn_steps = 10")
            .replace(
                "nsearch = 10",
                "nsearch = 3\ndefect_volume_mode = union\nrmov = 2\n" + budget,
            )
        )
        kmc = KMC(Config.from_ini_file(str(path)))
        kmc.system = _system(len(x))
        kmc.system.positions = np.zeros((len(x), 3))
        kmc.system.positions[:, 0] = x
        kmc.system.cell = np.eye(3) * 100
        kmc.atomic_environment = Mock(
            noncrystal_ids=list(range(15)), atomic_environment_list=labels
        )
        kmc.inactive_ae = Mock(get_atoms_with_id=lambda _: [13])
        kmc.loggers = StubLoggers()
        kmc.manager = Manager()
        strategy = StubStrategy()
        kmc.event_search = EventSearch(strategy)
        batches = []
        for step in (1, 2):
            kmc.rng = step_rng(72, step)
            atoms, batch = kmc.search_new_environments(list("abcd"))
            assert batch.results == atoms
            requests = strategy.calls[-1][0]
            # The next draw of the step, as event selection would make it.
            following = kmc.rng.random()
            batches.append(([(r.central_atom, r.seed) for r in requests], following))
        return batches

    scaled = "search_budget = scaled\nC_ref = 2\nB_max = 5"
    additions = run(scaled)
    assert additions == run(scaled)
    legacy_run = run("search_budget = legacy")
    for step, (legacy, expanded) in enumerate(
        zip(legacy_run, additions, strict=True), start=1
    ):
        rng = step_rng(72, step)
        atoms = [
            int(rng.choice(ids))
            for ids in ([0, 1, 5, 14], [3], [4], [15])
            for _ in range(3)
        ]
        assert expanded[0][:12] == legacy[0] == [(i, draw_seed(rng)) for i in atoms]
        assert expanded[1] == legacy[1] == rng.random()
        sites = [i for i, _ in expanded[0]]
        # Rounded up, above cap already, capped, below reference, fallback.
        assert len(sites) == 21
        assert sites.count(0) + sites.count(1) == 4
        assert sites.count(3) == sites.count(4) == 3
        assert sites.count(5) == 5
        assert sites.count(14) == sites.count(15) == 3


@pytest.mark.parametrize("verbosity", [0, 2])
def test_kmc_logs_one_line_per_search_at_verbosity_2_and_no_records_at_0(
    verbosity: int,
) -> None:
    """At verbosity 2 each search gets a log line with every field it set and returns its record; at verbosity 0 no record is built.

    Gap: the ratchet runs at verbosity 1 and reads the records, never the log.
    """
    lines = []
    control = SimpleNamespace(verbosity=verbosity)
    kmc = SimpleNamespace(
        loggers=SimpleNamespace(debug=lambda name, line: lines.append((name, line))),
        config=SimpleNamespace(control=control),
    )

    records = KMC.log_event_searches(kmc, *_searches())

    if verbosity == 0:
        assert (records, lines) == ([], [])
        return
    assert records == info_event_search_records(*_searches())
    # Each line: its atom, backend and seed, the reason, the energies, the
    # curvature, the force calls up to the saddle (or failure) + after it, and
    # the mode's atoms by row norm (atom 3, 0.515, then atom 1).
    assert lines == [
        (
            "log",
            "\t :=> Search atom 4 (dimer, seed 7): saddle -9.400000 eV, initial "
            "-10.000000 eV, final -9.800000 eV, curvature -2.0000 eV/A^2, force "
            "calls 100 + 50, mode 3 0.515, 1 0.000",
        ),
        (
            "log",
            "\t :=> Search atom 0 (dimer, seed 8): failed: max_iterations, force "
            "calls 40 + 0",
        ),
        (
            "log",
            "\t :=> Search atom 2 (dimer, seed 9): failed: "
            "minima_not_matching_positions, saddle -9.100000 eV, curvature "
            "-1.0000 eV/A^2, force calls 90 + 60",
        ),
        ("log", "\t :=> Search atom 1"),
    ]


def test_the_restart_file_takes_no_search_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The restart file takes the clock and the run seed, no search data."""
    monkeypatch.chdir(tmp_path)
    kmc = SimpleNamespace(loggers=SimpleNamespace(_start_wall_time=0.0), seed=7)

    KMC._save_restart_file(kmc, 3, 1.5)

    assert set(np.load(tmp_path / "restart_3.npz").files) == {
        "last_step",
        "last_time",
        "total_wall_time",
        "seed",
    }


_FEATURE_MODULES = (
    "pykmc.adaptive_cache",
    "pykmc.event_cache",
    "pykmc.basins.basin_overlap",
    "pykmc.basins.chain_detect",
    "pykmc.basins.chain_key",
    "pykmc.basins.chain_solver",
    "pykmc.basins.closed_export",
    "pykmc.basins.defect_volume",
    "pykmc.basins.live_basin",
    "pykmc.basins.local_loop",
    "pykmc.basins.shared_pool",
    "pykmc.basins.truncated",
    "pykmc.direction_selection",
    "pykmc.region.defect_surface",
    "pykmc.region.defect_volume",
)


def test_a_default_run_loads_no_feature_module() -> None:
    """A plain basin run with every option off loads no optional feature module.

    An exploration error in that plain basin propagates and loads none either.
    A constant rate keeps HTST registered and loads none of its implementation.

    Gap: lint and smoke import everything they run, so they cannot see a
    default run pulling in feature code it never uses.
    """
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    script = f"""
import sys
from pykmc.config import Config
from pykmc.kmc import KMC
from pykmc.refinement import Refinement, is_adaptive_cache

config = Config.from_ini_file({str(root / "tests" / "data" / "input.in")!r})
assert config.control.basin and not config.eventcache.enabled
sim = KMC(config)
assert not sim.hooks
refinement = Refinement.__new__(Refinement)
refinement.event_cache = None
refinement._take_searches()
assert not is_adaptive_cache(object())
from pykmc.basins.basin import BasinsGenericEvents

basin = BasinsGenericEvents(config, None, set(), None, None)


def fail(_system):
    raise RuntimeError("exploration failed")


basin._initialize = fail
try:
    basin._open_and_explore(None)
except RuntimeError:
    pass
else:
    raise AssertionError("a legacy exploration error was swallowed")
loaded = [name for name in {_FEATURE_MODULES!r} if name in sys.modules]
from pykmc.event_cache import EventCache
assert not is_adaptive_cache(EventCache.__new__(EventCache))
loaded += [name for name in ("pykmc.adaptive_cache",) if name in sys.modules]
from pykmc.rate_constant.rate_constant import RateConstant
from pykmc.rate_constant.request import RateRequest
from pykmc.rate_constant.strategies import RateConstantStrategy

rc = config.rateconstant
assert rc.style == "constant" and "htst" in RateConstantStrategy._registry
rate = RateConstant.create(rc.style, T=rc.T, config=rc)
assert rate.compute([RateRequest(dE=0.5)])[0].is_ok()
loaded += [name for name in sys.modules if "._htst" in name]
print(loaded)
"""
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
