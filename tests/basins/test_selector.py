"""The exit state a basin draws, on the selector the basin builds for itself."""

from collections.abc import Iterable, Iterator
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm

from pykmc.basins import BasinStatesConnectivity
from pykmc.basins.basin import BasinsGenericEvents
from pykmc.config import BasinConfig
from pykmc.result import ErrorType
from pykmc.system import System

# Two transient states and two exits with unequal exit rates. Exit 2 opens from
# the entry state at once; exit 3 is reached only through state 1, so later.
#   0 -> 1: 19    1 -> 0: 0.5    0 -> 2: 1    1 -> 3: 4    (ps^-1)
RATES = {(0, 1): 19.0, (1, 0): 0.5, (0, 2): 1.0, (1, 3): 4.0}
DRAWS = 100
# Exit-time draw that gives t_exit = 0.03 ps on RATES
EARLY = 0.04959448406555


def _chain(rates: dict[tuple[int, int], float]) -> BasinStatesConnectivity:
    n_transient = len({i for i, _ in rates})
    table = BasinStatesConnectivity()
    table.df = pd.DataFrame(
        [
            dict(
                state=i, state_connexion=j, event_connexion=n, central_atom=0, sym=0,
                transient=j < n_transient, dE_forward=0.1, k_forward=k,
                dE_backward=0.1, k_backward=0.0,
            )
            for n, ((i, j), k) in enumerate(rates.items())
        ]
    )  # fmt: skip
    return table


def _generator() -> tuple[np.ndarray, np.ndarray]:
    """Transient generator (columns leave a state) and exit rates of RATES."""
    inside, leave = np.zeros((2, 2)), np.zeros((2, 2))
    for (i, j), k in RATES.items():
        inside[i, i] -= k
        if j < 2:
            inside[j, i] += k
        else:
            leave[j - 2, i] = k
    return inside, leave


class Draws:
    """Stands in for the run's generator and hands out prepared numbers."""

    def __init__(self, numbers: Iterable[float]) -> None:
        self.numbers: Iterator[float] = iter(numbers)
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        return next(self.numbers)


def _even_draws() -> Iterator[float]:
    """Exit-time draws at the middles of DRAWS equal slices, state draws spread evenly."""
    for pair in range(DRAWS):
        yield (pair + 0.5) / DRAWS
        yield (0.5 + pair * 0.6180339887498949) % 1.0


def _basin(local_basins: bool, numbers: Iterable[float]) -> BasinsGenericEvents:
    """Build a basin as a run does, with only the settings its start reads."""
    config = SimpleNamespace(
        basin=BasinConfig(style="global"),
        frozen_atoms=None,
        atomicenvironment=SimpleNamespace(atom_coloring_mode="full", style="cna"),
        eventsearch=SimpleNamespace(),
    )
    if local_basins:
        config.experimental = SimpleNamespace(local_basins=True)
    basin = BasinsGenericEvents(
        config,
        SimpleNamespace(table=pd.DataFrame()),
        set(),
        manager=None,
        rate_constant=None,
        rng=Draws(numbers),
    )
    basin._initialize(
        System(
            positions=np.zeros((1, 3)),
            types=["Fe"],
            cell=np.diag([10.0, 10.0, 10.0]),
            pbc=np.array([True, True, True]),
            index=np.arange(1),
        )
    )
    return basin


@pytest.mark.parametrize(
    "local_basins", [False, True], ids=["ordinary", "local-basins"]
)
def test_a_basin_draws_its_exit_from_the_flux_at_the_exit_time(
    local_basins: bool,
) -> None:
    """After a bisection solve, the exit is drawn in proportion to the flux into each exit at the exit time.

    At one exit time the share of exit 2 is k02 p0 / (k02 p0 + k13 p1). Over
    all exit times the exits come out with the chain's absorption
    probabilities. The absorbed probability, the time-integrated flux and the
    transient probabilities without their rates each give another exit at
    0.03 ps for one of the two state draws below.
    Gap: no example or ratchet entry turns the basin on, and the selector is
    built inside the basin, so only a basin built the run's way shows its rule.
    """
    inside, leave = _generator()
    table = _chain(RATES)

    # One exit time, two state draws on either side of exit 2's share
    basin = _basin(local_basins, [EARLY, 0.15, EARLY, 0.40])
    first = basin.selector.select_from_connectivity(table).ok_value()
    second = basin.selector.select_from_connectivity(table).ok_value()
    assert first.t_exit == pytest.approx(0.03, rel=1e-3)
    flux = leave @ expm(inside * first.t_exit)[:, 0]
    assert flux[0] / flux.sum() == pytest.approx(0.2569, abs=1e-3)
    assert (first.exit_state, second.exit_state) == (2, 3)

    # All exit times: the shares are the absorption probabilities
    exact = leave @ np.linalg.solve(-inside, np.eye(2)[0])
    assert exact == pytest.approx([4.5 / 80.5, 76 / 80.5])
    basin = _basin(local_basins, _even_draws())
    exits = {2: 0, 3: 0}
    for _ in range(DRAWS):
        exits[basin.selector.select_from_connectivity(table).ok_value().exit_state] += 1
    assert basin.rng.calls == 2 * DRAWS
    assert np.array([exits[2], exits[3]]) / DRAWS == pytest.approx(exact, abs=0.03)


def test_an_exit_with_no_share_is_never_reported() -> None:
    """The basin reports an exit only if that exit has a positive share of the flux.

    Gap: no example or ratchet entry turns the basin on.
    """
    table = _chain(RATES)

    # No flux left at a very late time: no exit, with or without an exclusion
    basin = _basin(False, [EARLY, 0.5])
    assert basin.selector.select_from_connectivity(table).is_ok()
    assert basin.selector.select_absorbing_state(1000.0) is None
    assert basin.selector.select_absorbing_state(1000.0, excluded_states={2}) is None
    assert basin.rng.calls == 2  # nothing drawn for an exit that cannot be chosen

    # Every exit excluded: the selection fails as a basin error
    basin = _basin(False, [EARLY])
    result = basin.selector.select_from_connectivity(table, excluded_states={2, 3})
    assert result.err_value().type == ErrorType.BASIN_NO_VIABLE_EXIT

    # A state draw of exactly zero does not land on an excluded first exit
    basin = _basin(False, [EARLY, 0.0])
    result = basin.selector.select_from_connectivity(table, excluded_states={2})
    assert result.ok_value().exit_state == 3

    # 32 equal exits at the smallest normal rate: rate times probability
    # underflows, and the 0.801 draw still lands on the 26th exit of 32
    tiny = 2.0**-1022
    rates = {(0, 1): 32 * tiny, (1, 0): 32 * tiny}
    rates.update({(i, j): tiny for i in (0, 1) for j in range(2, 34)})
    basin = _basin(False, [1 - 2.0**-53, 0.801])
    drawn = basin.selector.select_from_connectivity(_chain(rates)).ok_value()
    assert drawn.exit_state == 27
