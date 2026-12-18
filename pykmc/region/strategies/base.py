"""Base class for geometric region strategies."""

from __future__ import annotations

from abc import abstractmethod
from typing import Sequence

import numpy as np

from pykmc._core import Registrable

from ..labels import Label


class RegionStrategy(Registrable, root=True):
    """Base class for the geometric shapes of a region.

    A strategy only answers the geometric question: which positions lie inside
    the shape, and in which zone (:meth:`labels`). Selection by type or index,
    and the ``outside`` inversion, are done by the
    :class:`~pykmc.region.Region` facade.

    A concrete strategy declares its own config `Protocol` and stores it in
    `self.config`.
    """

    def labels(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None = None,
        *,
        pbc: bool | Sequence[bool] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the zone of each position, as a :class:`~pykmc.region.Label`.

        By default, ``INSIDE`` where :meth:`contains` is True and ``OUTSIDE``
        elsewhere. With a cell, `pbc` selects periodic vectors (default all).
        A shape with sub-zones overrides this method.

        Returns
        -------
        np.ndarray of int8, shape (N,)

        """
        inside = (
            self.contains(positions, cell)
            if pbc is None
            else self.contains(positions, cell, pbc=pbc)
        )
        return np.where(inside, Label.INSIDE, Label.OUTSIDE).astype(np.int8)

    @abstractmethod
    def contains(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None = None,
        pbc: bool | Sequence[bool] | np.ndarray = True,
    ) -> np.ndarray:
        """Return which positions lie inside the shape.

        Parameters
        ----------
        positions : np.ndarray, shape (N, 3)
            Cartesian positions.
        cell : np.ndarray, shape (3, 3), optional
            Simulation cell. When given, periodic boundary conditions are
            applied along the periodic cell vectors (`pbc`). When None,
            positions are used as they are.
        pbc : bool or sequence of 3 bool, optional
            Which cell vectors are periodic when `cell` is given. Default: all.

        Returns
        -------
        np.ndarray, shape (N,)
            Boolean mask, True for positions inside the shape.

        """
