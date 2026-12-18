"""Input of the rate constant computation."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True, eq=False)
class RateRequest:
    """Data required to compute the rate constant of one event.

    Only `dE` is always needed, the configuration is read by the strategies that use it.

    Attributes
    ----------
    dE : float
        The energy barrier from the initial minimum to the saddle (eV).
    initial_positions : np.ndarray, optional
        Positions of the whole system at the initial minimum, shape (N, 3).
    saddle_positions : np.ndarray, optional
        Positions of the whole system at the saddle, shape (N, 3).
    central_atom : int, optional
        Index of the atom that moves the most during the event.
    prefactor : float, optional
        A prefactor known for this event (ps^-1). Its use depends on the
        strategy: the constant strategy uses it instead of `k0`, a strategy that
        computes the prefactor from the geometry may use it as backup.
    saddle_center : int, optional
        Atom at the saddle used to select a common region for both directions.
        Defaults to this direction's `central_atom` when omitted.

    """

    dE: float
    initial_positions: Optional[np.ndarray] = None
    saddle_positions: Optional[np.ndarray] = None
    central_atom: Optional[int] = None
    prefactor: Optional[float] = None
    saddle_center: Optional[int] = None
