"""Shared inputs and results for HTST tests. No engine imports."""

from concurrent.futures import Future
from typing import TypeVar

import ase.build
import numpy as np

from pykmc._core.result import ErrorInfo, Ok, Result

T = TypeVar("T")


class VacancyHop:
    """First-neighbour hop into a vacancy at the origin of an fcc Ni cell."""

    def __init__(self, repeats: int) -> None:
        atoms = ase.build.bulk("Ni", "fcc", a=3.52, cubic=True).repeat(repeats)
        self.cell = atoms.cell
        vacancy, positions = atoms.positions[0], atoms.positions[1:]
        self.mover = int(np.argmin(np.linalg.norm(positions - vacancy, axis=1)))
        self.min1 = positions.copy()
        self.min2 = positions.copy()
        self.min2[self.mover] = vacancy
        self.saddle = (self.min1 + self.min2) / 2


def completed(value: T) -> Future[T]:
    """Return the same kind of future as the Manager, already resolved."""
    future: Future[T] = Future()
    future.set_result(value)
    return future


def expect_ok(result: Result[T, ErrorInfo]) -> T:
    """Require a computed result and show the full error on failure."""
    assert isinstance(result, Ok), result
    return result.ok_value()
