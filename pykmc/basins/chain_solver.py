"""Local absorbing Markov chains: the `superbasin-entry/1` format, solve and sampler.

A pure module: it imports no engine and no LAMMPS, so a saved entry can be
solved outside a run.

Entry (`superbasin-entry/1`)
    The raw graph only, nothing that depends on temperature:

    - ``states``: energy relative to the entry state (eV), transient or
      absorbing, copy count ``g`` (the number of symmetric copies the state
      stands for), whether it was expanded.
    - ``saddles``: one saddle energy per pair of states, so the two directions
      share it; per direction a prefactor (s^-1) and a copy count ``m`` (the
      number of copies of the target one copy of the source reaches);
      ``prefactor_source``; the reference row and whether the barrier was
      refined at the site.
    - ``exits``: one record per absorbing state: net displacement (A), cell
      shift and the reason it absorbs.
    - ``leads``, ``status`` (the grade: ``incomplete``, ``provisional``,
      ``complete`` or ``invalid``), ``validity``, ``footprint``, the
      reference-table identity and the rows used, and build provenance.
    - Geometry (key sphere, footprint, displacement fields) in an NPZ file
      beside the JSON file.

    A file is refused on load (:class:`EntryError`) when it breaks balance:
    the two rates of an edge must come from one saddle energy that is not
    below either end, and the copy counts must satisfy g_i m_ij = g_j m_ji.

Solve at T
    k_ij = m_ij nu_ij exp(-(E_saddle - E_i) / kT). Q is the transient block
    (diagonal = minus the total out-rate, exits included), R the
    transient-to-absorbing block. With N = (-Q)^-1: tau = N 1 (mean exit time
    from every transient state), B = N R (exit probabilities from every
    transient state) and the second moment of the exit time 2 N tau. All three
    come from one subtraction-free (Grassmann-Taksar-Heyman) elimination
    (:class:`GTHFactor`): only sums, products and quotients of non-negative
    numbers, so a stiff chain (rate ratios of 1e12 and more) keeps full
    relative accuracy. Float64 LU (:func:`lu_solve`) is a cross-check only.
    The same elimination gives n-bar = N q - 1, the expected internal hops
    per exit, with q_i the total rate of leaving state i (provisional, OQ15).

Factorise at T
    :class:`ChainFactor` keeps, per temperature, the eigendecomposition of Q
    symmetrised by the detailed-balance weights, Q = D^-1 V Lambda V^T D, and
    the quasi-stationary distribution (QSD). It gives the conditional
    occupation alpha(t) = alpha exp(Q t) / (alpha exp(Q t) 1) (the restart of a
    disturbed basin, spec section 4a) as two matrix-vector products and n
    exponentials, scaled by the slowest mode so that it stays finite when the
    survival underflows. When the spectral form fails its check against GTH
    (a stiff chain, or one that is not reversible) it takes the QSD route: the
    slowest mode from N = (-Q)^-1 formed by GTH (no subtraction), its left
    Perron vector the QSD. The QSD stands in for alpha(t) only past
    `QSD_RELAX_TIMES` relaxation times (an upper bound of it where the slow gap
    is beyond double precision); before that alpha(t) is propagated exactly,
    scaled by the slowest mode (#301 contract "The quasi-stationary shortcut
    is conditional").

Sample
    :class:`FirstPassageSampler` draws (exit time, exit) from an entry state,
    or from any start distribution alpha over the transient states (a T6 hit,
    a restarted basin), by one of four routes, recorded as :attr:`mode`
    (#301 contract "No silent fallback"):

    - ``"spectral"`` (exact, reversible chains): the joint law
      p(t, e) = [alpha exp(Q t) R]_e is a sum of exponentials (spectral form
      of the symmetrised Q); it draws the exit from B, then inverts that
      exit's conditional time distribution.
    - ``"qsd"`` (the stiff route, #301; spec section 2: "There the slowest
      mode carries the survival"): the exit from B (exact), the time from an
      exponential law with the slowest decay rate (from N by GTH). Taken only
      when, from the start, the mean exit time given every reachable exit and
      the second moment agree with GTH to `SPECTRAL_RTOL` (provisional rule
      for a partly stiff chain).
    - ``"walk"`` (exact, any chain): hop by hop until absorption, when the
      expected hops per draw (n-bar) are at most `WALK_MAX_HOPS`.
    - ``"fallback"``: none of the above holds. The exit from B and an
      exponential time with the exact mean tau, independent of the exit:
      right exit probabilities and mean time, not the time law
      (``live_basin.form_basin`` refuses it).

    :attr:`reason` says why each earlier route was not taken. The sampler
    takes an explicit ``numpy.random.Generator`` and never touches a global
    stream.

:func:`bkl_walk` walks the same rates hop by hop (residence-time / BKL): the
``"walk"`` route, and evidence.

Units: energies in eV, prefactors and rates in s^-1, times in s.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import scipy.linalg

FORMAT = "superbasin-entry/1"
KB = 8.617333262e-5  # eV/K
GRADES = ("incomplete", "provisional", "complete", "invalid")
# The grade that may advance the KMC clock. Whether `provisional` may too
# (slicing record, review point 2) is owed Stephen's ruling.
CLOCK_GRADES = ("complete",)
# Grades whose clock use is not ruled: reported as "unruled", never True.
UNRULED_GRADES = ("provisional",)
# A saddle below an end by more than this (eV) breaks balance.
SADDLE_TOL = 1e-9
# The entry state's energy is the zero of the entry, to this (eV).
ENTRY_ENERGY_TOL = 1e-12
# The spectral sampler is used only while its symmetrised Q is symmetric to
# this (relative), and its tau and B agree with the GTH solve to SPECTRAL_RTOL.
SYMMETRY_TOL = 1e-10
SPECTRAL_RTOL = 1e-9
# Power iteration for the QSD on the QSD route stops when the left Perron
# vector of N (scaled to max 1) changes by less than this; past QSD_MAX_ITER
# the QSD is not trusted (ArithmeticRange on use).
QSD_TOL = 1e-14
QSD_MAX_ITER = 10000
# The QSD stands in for alpha(t) only from this many relaxation times on,
# where the next mode has decayed to SPECTRAL_RTOL (where the slow gap is
# beyond double precision the relaxation time is an upper bound, so the next
# mode has decayed at least as far).
QSD_RELAX_TIMES = -math.log(SPECTRAL_RTOL)
# The walk route is taken while the expected internal hops per draw (n-bar)
# stay at or below this (provisional).
WALK_MAX_HOPS = 1e4
# Balance on load: the two prefactors of a constant-prefactor edge agree, and
# the prefactor ratios close around every cycle, to this (relative / in log).
BALANCE_RTOL = 1e-9


class ArithmeticRange(ValueError):
    """Rates whose ratios leave float64 range during the GTH elimination."""


class EntryError(ValueError):
    """A `superbasin-entry/1` record that is malformed or breaks balance."""


@dataclass
class State:
    """One state of an entry.

    Attributes
    ----------
    energy : float
        Energy relative to the entry state, eV.
    transient : bool
        True for a transient state, False for an absorbing one.
    copies : int
        Number of symmetric copies the state stands for (g).
    expanded : bool
        Whether the builder expanded it (searched or mapped its events).
    label : str
        A name for reports.

    """

    energy: float
    transient: bool
    copies: int = 1
    expanded: bool = False
    label: str = ""


@dataclass
class Saddle:
    """The saddle between two states, shared by both directions.

    Attributes
    ----------
    a, b : int
        The two states (indices into ``states``).
    energy : float
        Saddle energy relative to the entry state, eV.
    prefactor_ab, prefactor_ba : float
        Prefactor of each direction, s^-1.
    copies_ab, copies_ba : int
        Copies of the target one copy of the source reaches (m).
    prefactor_source : str
        ``"constant"`` (a deck constant or a placeholder) or ``"htst"``.
    reference_row : Optional[int]
        The reference row the edge came from, or None.
    refined : bool
        Whether the barrier was refined at the site.
    label : str
        A name for reports.

    """

    a: int
    b: int
    energy: float
    prefactor_ab: float
    prefactor_ba: float
    copies_ab: int = 1
    copies_ba: int = 1
    prefactor_source: str = "constant"
    reference_row: Optional[int] = None
    refined: bool = False
    label: str = ""


@dataclass
class Exit:
    """What an absorbing state means for the system.

    Attributes
    ----------
    state : int
        The absorbing state (index into ``states``).
    displacement : list
        Net displacement of the defect, A, (3,).
    cell_shift : list
        Lattice-vector shift of the exit relative to the entry, integers (3,).
    reason : str
        Why it absorbs: over the threshold, frontier at the cap, unvisited
        topology, a completed hop.
    field : Optional[str]
        Key of its displacement field in the geometry, or None.

    """

    state: int
    displacement: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    cell_shift: list = field(default_factory=lambda: [0, 0, 0])
    reason: str = ""
    field: Optional[str] = None


@dataclass
class SuperbasinEntry:
    """A local absorbing chain, raw graph only (`superbasin-entry/1`).

    Attributes
    ----------
    entry_id : str
        Identity of the entry.
    entry_state : int
        The transient state the chain is entered from.
    states, saddles, exits : list
        See :class:`State`, :class:`Saddle`, :class:`Exit`.
    leads : list
        Open leads (dicts), as #243 section 5.
    status : str
        The grade, one of `GRADES`.
    validity : dict
        Potential, cutoff, engine, stack and temperature domain.
    footprint : dict
        Scalars of the footprint (the atoms displaced in any state and the
        shell around them); its geometry is in ``geometry``.
    reference : dict
        Reference-table identity and the rows used.
    provenance : dict
        Builder, code SHA, cap n, `energy_thr`, key radius, trigger row.
    geometry : dict
        Arrays written to the NPZ file (key sphere, footprint, fields).

    """

    entry_id: str
    entry_state: int
    states: list
    saddles: list
    exits: list
    leads: list = field(default_factory=list)
    status: str = "incomplete"
    validity: dict = field(default_factory=dict)
    footprint: dict = field(default_factory=dict)
    reference: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)

    @property
    def transient(self) -> list[int]:
        """Return the transient states, the entry state first."""
        rest = [
            i
            for i, s in enumerate(self.states)
            if s.transient and i != self.entry_state
        ]
        return [self.entry_state, *rest]

    @property
    def absorbing(self) -> list[int]:
        """Return the absorbing states in order."""
        return [i for i, s in enumerate(self.states) if not s.transient]

    @property
    def may_advance_clock(self) -> bool:
        """Return whether the grade may advance the clock (`CLOCK_GRADES`)."""
        return self.status in CLOCK_GRADES

    @property
    def clock_eligibility(self) -> bool | str:
        """Return whether the grade may advance the clock: True, False or ``"unruled"``.

        True only for `CLOCK_GRADES`; ``"unruled"`` for `UNRULED_GRADES`
        (owed Stephen's ruling); False otherwise. A grade, not a decision
        about any one observation.
        """
        if self.status in CLOCK_GRADES:
            return True
        if self.status in UNRULED_GRADES:
            return "unruled"
        return False

    def check(self) -> None:
        """Raise :class:`EntryError` if the entry is malformed or breaks balance."""
        n = len(self.states)
        if self.status not in GRADES:
            raise EntryError(f"status {self.status!r} is not one of {GRADES}")
        if not 0 <= self.entry_state < n or not self.states[self.entry_state].transient:
            raise EntryError("the entry state is not a transient state")
        if abs(self.states[self.entry_state].energy) > ENTRY_ENERGY_TOL:
            raise EntryError("the entry state's energy is not zero")
        for i, s in enumerate(self.states):
            if not math.isfinite(s.energy) or s.copies < 1:
                raise EntryError(f"state {i}: energy not finite or copies < 1")
        pairs = set()
        for k, sd in enumerate(self.saddles):
            if not (0 <= sd.a < n and 0 <= sd.b < n) or sd.a == sd.b:
                raise EntryError(f"saddle {k}: bad states {sd.a}, {sd.b}")
            pair = (min(sd.a, sd.b), max(sd.a, sd.b))
            if pair in pairs:
                raise EntryError(f"saddle {k}: a second saddle for the pair {pair}")
            pairs.add(pair)
            sa, sb = self.states[sd.a], self.states[sd.b]
            if not (sa.transient or sb.transient):
                raise EntryError(f"saddle {k}: joins two absorbing states")
            if (
                not math.isfinite(sd.energy)
                or sd.energy < max(sa.energy, sb.energy) - SADDLE_TOL
            ):
                raise EntryError(
                    f"saddle {k}: energy {sd.energy} is below an end "
                    f"({sa.energy}, {sb.energy}): the two rates do not share it"
                )
            for nu in (sd.prefactor_ab, sd.prefactor_ba):
                if not (math.isfinite(nu) and nu > 0):
                    raise EntryError(f"saddle {k}: prefactor {nu} not finite positive")
            if sd.copies_ab < 1 or sd.copies_ba < 1:
                raise EntryError(f"saddle {k}: copy count below 1")
            if sa.copies * sd.copies_ab != sb.copies * sd.copies_ba:
                raise EntryError(
                    f"saddle {k}: copies break balance, g_a m_ab = "
                    f"{sa.copies * sd.copies_ab} != g_b m_ba = "
                    f"{sb.copies * sd.copies_ba}"
                )
        exits = [e.state for e in self.exits]
        if sorted(exits) != self.absorbing:
            raise EntryError("exits must hold exactly one record per absorbing state")
        self.log_vibration()

    def log_vibration(self) -> np.ndarray:
        """Return ln z_i per state, the factor that makes the prefactors balance.

        Detailed balance, pi_a k_ab = pi_b k_ba with pi_i = g_i z_i
        exp(-E_i / kT), holds for one saddle energy per edge and
        g_a m_ab = g_b m_ba when z_a nu_ab = z_b nu_ba. z is built outward from
        the entry state (z = 1 there), and from a root of its own in every
        other connected component, and must close around every cycle of every
        component: the product of nu_ab / nu_ba around any cycle is 1. A constant-prefactor
        edge (``prefactor_source = "constant"``) must have nu_ab = nu_ba.

        Raises
        ------
        EntryError
            If a constant-prefactor edge has two prefactors, or a cycle does
            not close (to `BALANCE_RTOL`).

        """
        log_z = np.full(len(self.states), np.nan)
        log_z[self.entry_state] = 0.0
        links: dict[int, list[tuple[int, float, int]]] = {}
        for k, sd in enumerate(self.saddles):
            if sd.prefactor_source == "constant" and not math.isclose(
                sd.prefactor_ab, sd.prefactor_ba, rel_tol=BALANCE_RTOL
            ):
                raise EntryError(
                    f"saddle {k}: constant prefactors differ ({sd.prefactor_ab} vs "
                    f"{sd.prefactor_ba}): the edge breaks detailed balance"
                )
            ratio = math.log(sd.prefactor_ab) - math.log(sd.prefactor_ba)
            links.setdefault(sd.a, []).append((sd.b, ratio, k))
            links.setdefault(sd.b, []).append((sd.a, -ratio, k))
        # every connected component, the entry state's first (z = 1 at its root)
        others = [i for i in range(len(self.states)) if i != self.entry_state]
        for root in [self.entry_state, *others]:
            if root != self.entry_state and not np.isnan(log_z[root]):
                continue  # already reached from an earlier root
            log_z[root] = 0.0
            self._close_cycles(root, log_z, links)
        return log_z

    @staticmethod
    def _close_cycles(
        root: int, log_z: np.ndarray, links: dict[int, list[tuple[int, float, int]]]
    ) -> None:
        """Spread ln z from `root` over its component; raise where a cycle fails."""
        frontier = [root]
        while frontier:
            a = frontier.pop()
            for b, ratio, k in links.get(a, []):
                # z_b = z_a nu_ab / nu_ba
                value = log_z[a] + ratio
                if np.isnan(log_z[b]):
                    log_z[b] = value
                    frontier.append(b)
                elif abs(log_z[b] - value) > BALANCE_RTOL * max(1.0, abs(value)):
                    raise EntryError(
                        f"saddle {k}: prefactor ratios do not close around a cycle "
                        f"(ln z mismatch {log_z[b] - value:.3e}): detailed balance "
                        "is broken"
                    )

    def rates(self, temperature: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the rates at `temperature` (K), s^-1.

        Returns
        -------
        K : np.ndarray
            Transient-to-transient rates, zero diagonal, in the order of
            :attr:`transient`, (n, n).
        X : np.ndarray
            Transient-to-absorbing rates, columns in the order of
            :attr:`absorbing`, (n, m).

        """
        if not temperature > 0:
            raise ValueError(f"temperature {temperature} K is not positive")
        kt = KB * temperature
        ti = {s: i for i, s in enumerate(self.transient)}
        ai = {s: j for j, s in enumerate(self.absorbing)}
        K = np.zeros((len(ti), len(ti)))
        X = np.zeros((len(ti), len(ai)))
        for sd in self.saddles:
            for src, dst, nu, m in (
                (sd.a, sd.b, sd.prefactor_ab, sd.copies_ab),
                (sd.b, sd.a, sd.prefactor_ba, sd.copies_ba),
            ):
                if src not in ti:
                    continue
                k = m * nu * math.exp(-(sd.energy - self.states[src].energy) / kt)
                if dst in ti:
                    K[ti[src], ti[dst]] += k
                else:
                    X[ti[src], ai[dst]] += k
        return K, X

    def log_weights(self, temperature: float) -> np.ndarray:
        """Return ln(g_i z_i exp(-E_i / kT)) over the transient states, max 0."""
        kt = KB * temperature
        log_z = self.log_vibration()
        log_w = np.array(
            [
                math.log(self.states[i].copies) + log_z[i] - self.states[i].energy / kt
                for i in self.transient
            ]
        )
        return log_w - log_w.max()

    def weights(self, temperature: float) -> np.ndarray:
        """Return g_i z_i exp(-E_i / kT) over the transient states, scaled to max 1.

        Formed in log space, so a low temperature cannot overflow; a weight
        below the float range comes back as 0 and sends the sampler to its
        fallback.
        """
        return np.exp(self.log_weights(temperature))

    def balance_residual(self, temperature: float) -> float:
        """Return the largest relative detailed-balance residual over the edges.

        pi_a k_ab against pi_b k_ba with pi_i = g_i z_i exp(-E_i / kT)
        (:meth:`log_vibration`). The saddle energy is shared, so it cancels and
        the residual does not depend on `temperature` (kept for the call).
        """
        log_z = self.log_vibration()
        worst = 0.0
        for sd in self.saddles:
            sa, sb = self.states[sd.a], self.states[sd.b]
            log_f = math.log(sa.copies * sd.copies_ab * sd.prefactor_ab) + log_z[sd.a]
            log_r = math.log(sb.copies * sd.copies_ba * sd.prefactor_ba) + log_z[sd.b]
            worst = max(worst, abs(math.expm1(log_r - log_f)))
        return worst

    def solve(self, temperature: float) -> ChainSolution:
        """Return :func:`solve_chain` at `temperature`, with its :class:`ChainFactor`.

        Keep the solution to keep the factorisation for that temperature.
        """
        return solve_chain(*self.rates(temperature), self.log_weights(temperature))

    def sampler(
        self, temperature: float, start: int | np.ndarray = 0
    ) -> FirstPassageSampler:
        """Return the first-passage sampler at `temperature` from `start`.

        `start` is a position in :attr:`transient` (0, the default, is the
        entry state) or a start distribution over :attr:`transient`.
        """
        K, X = self.rates(temperature)
        return FirstPassageSampler(K, X, start, self.weights(temperature))


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
@dataclass
class ChainSolution:
    """Exit statistics of an absorbing chain from every transient state.

    Attributes
    ----------
    tau : np.ndarray
        Mean exit time from each transient state, (n,).
    B : np.ndarray
        Exit probabilities from each transient state, (n, m).
    second_moment : np.ndarray
        E[T^2] from each transient state, (n,).
    method : str
        ``"gth"`` or ``"lu"``.
    hops : Optional[np.ndarray]
        n-bar, the expected internal hops per exit from each transient state,
        N q - 1 with q_i = -Q_ii, the total rate of leaving state i, exits
        included (provisional, OQ15: with q the total exit rate, alpha N q - 1
        is identically zero); from alpha, alpha hops. (n,).
    factor : Optional[ChainFactor]
        The per-temperature factorisation of Q, for alpha(t) and the QSD;
        None when no reversible weights were given.

    """

    tau: np.ndarray
    B: np.ndarray
    second_moment: np.ndarray
    method: str = "gth"
    hops: Optional[np.ndarray] = None
    factor: Optional[ChainFactor] = None


def _in_range(
    product: np.ndarray, left: np.ndarray, right: np.ndarray, state: int
) -> None:
    """Raise ArithmeticRange if a product of positive factors left float64 range.

    `product` is the outer (or elementwise) product of `left` and `right`; a
    term that should be positive and came out 0 (underflow) or not finite
    (overflow) is lost, whatever the state order.
    """
    positive = np.multiply.outer(np.asarray(left) > 0, np.asarray(right) > 0)
    positive = positive.reshape(np.shape(product))
    if np.any(positive & ~(np.isfinite(product) & (product > 0))):
        raise ArithmeticRange(
            f"arithmetic_range: eliminating transient state {state} loses a term "
            "to float64 under- or overflow (rate ratios beyond range), not a "
            "closed class"
        )


class GTHFactor:
    """Subtraction-free elimination of the transient states of a chain.

    States are eliminated in index order. Eliminating k folds its rates into
    every remaining state: K_ij += K_ik K_kj / out_k (and X likewise), where
    out_k is the sum of k's remaining rates, so no diagonal is ever formed by
    subtraction. :meth:`solve` applies the same reduction to a non-negative
    right-hand side b and back-substitutes, giving x = (-Q)^-1 b.

    Parameters
    ----------
    K : np.ndarray
        Transient-to-transient rates, (n, n); the diagonal is ignored.
    X : np.ndarray
        Transient-to-absorbing rates, (n, m).

    Raises
    ------
    ValueError
        On a negative or non-finite rate, or a closed class (a state with no
        way out once eliminated: absorption is not certain).
    ArithmeticRange
        When a total out-rate or an elimination multiplier overflows float64
        (rate ratios around 1e300 and beyond); not scaled, see the report.

    """

    def __init__(self, K: np.ndarray, X: np.ndarray) -> None:
        K = np.array(K, dtype=float)
        X = np.array(X, dtype=float)
        if K.ndim != 2 or K.shape[0] != K.shape[1] or X.shape[0] != K.shape[0]:
            raise ValueError("K must be (n, n) and X (n, m)")
        np.fill_diagonal(K, 0.0)
        if (K < 0).any() or (X < 0).any() or not np.isfinite(K).all():
            raise ValueError("negative or non-finite rate")
        if not np.isfinite(X).all():
            raise ValueError("negative or non-finite rate")
        n = len(K)
        self.n = n
        self.X = X
        exit_total = X.sum(axis=1)
        self.multipliers: list[np.ndarray] = []
        self.rows: list[np.ndarray] = []
        self.out = np.empty(n)
        self.exit_reduced = np.zeros_like(X)
        Xr = X.copy()
        for k in range(n):
            rem = np.arange(k + 1, n)
            out = K[k, rem].sum() + exit_total[k]
            if not np.isfinite(out):
                raise ArithmeticRange(
                    f"arithmetic_range: total out-rate of transient state {k} is "
                    f"{out} (rates beyond float64 range)"
                )
            if not out > 0:
                raise ValueError(
                    f"transient state {k} cannot reach an exit: absorption is not certain"
                )
            self.out[k] = out
            self.rows.append(K[k, rem].copy())
            self.exit_reduced[k] = Xr[k]
            with np.errstate(over="ignore", under="ignore"):
                f = K[rem, k] / out
                _in_range(f, K[rem, k], np.array([1.0 / out]), k)
                self.multipliers.append(f)
                if rem.size:
                    gain = np.outer(f, K[k, rem])
                    _in_range(gain, f, K[k, rem], k)
                    K[np.ix_(rem, rem)] += gain
                    K[rem, rem] = 0.0
                    passed = f * exit_total[k]
                    _in_range(passed, f, np.array([exit_total[k]]), k)
                    exit_total[rem] += passed
                    folded = np.outer(f, Xr[k])
                    _in_range(folded, f, Xr[k], k)
                    Xr[rem] += folded

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Return x = (-Q)^-1 b for a non-negative b, (n,) or (n, k)."""
        b = np.array(b, dtype=float)
        if (b < 0).any():
            raise ValueError("GTH solves only a non-negative right-hand side")
        squeeze = b.ndim == 1
        if squeeze:
            b = b[:, None]
        n = self.n
        for k in range(n - 1):
            b[k + 1 :] += np.outer(self.multipliers[k], b[k])
        x = np.empty_like(b)
        for k in range(n - 1, -1, -1):
            x[k] = (b[k] + self.rows[k] @ x[k + 1 :]) / self.out[k]
        return x[:, 0] if squeeze else x

    def absorption(self) -> np.ndarray:
        """Return B = (-Q)^-1 R, from the reduced exit rates (no subtraction)."""
        n, m = self.X.shape
        B = np.empty((n, m))
        for k in range(n - 1, -1, -1):
            B[k] = (self.exit_reduced[k] + self.rows[k] @ B[k + 1 :]) / self.out[k]
        return B


def solve_chain(
    K: np.ndarray, X: np.ndarray, log_weights: Optional[np.ndarray] = None
) -> ChainSolution:
    """Return tau, B and the second moment from every transient state, by GTH.

    Parameters
    ----------
    K : np.ndarray
        Transient-to-transient rates, (n, n); the diagonal (self-loops) is
        ignored.
    X : np.ndarray
        Transient-to-absorbing rates, (n, m).
    log_weights : Optional[np.ndarray]
        ln pi of the reversible weights of the transient states, (n,). When
        given, the solution carries its :class:`ChainFactor`.

    """
    gth = GTHFactor(K, X)
    with np.errstate(over="ignore", under="ignore"):
        tau = gth.solve(np.ones(gth.n))
        solution = ChainSolution(
            tau=tau,
            B=gth.absorption(),
            second_moment=2.0 * gth.solve(tau),
            method="gth",
            hops=gth.solve(_leave_rates(K, X)) - 1.0,
        )
    for name in ("tau", "B", "second_moment", "hops"):
        if not np.all(np.isfinite(getattr(solution, name))):
            raise ArithmeticRange(
                f"arithmetic_range: solved {name} is not finite (times or "
                "moments beyond float64 range)"
            )
    if log_weights is not None:
        solution.factor = ChainFactor(K, X, log_weights, gth=gth, tau=solution.tau)
    return solution


def slowest_mode(N: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the slowest mode of a chain from N = (-Q)^-1 (non-negative, by GTH).

    Power iteration on N, left and right, until the vector (scaled to max 1)
    changes by less than `QSD_TOL`. No reversibility is assumed.

    Returns
    -------
    tuple
        The QSD (left Perron vector of N, summing to one), the right Perron
        vector h (max 1) and the slowest decay rate mu_1 (s^-1), the inverse
        of N's Perron root. From a start alpha the slowest mode carries
        c_1 = (alpha h) / (QSD h) of the survival: P(T > t) ~ c_1 exp(-mu_1 t).

    Raises
    ------
    ArithmeticRange
        If either iteration does not converge in `QSD_MAX_ITER` steps (the
        slowest modes degenerate or nearly so).

    """
    vectors, root = [], math.nan
    for side in ("left", "right"):
        x = np.ones(len(N))
        with np.errstate(over="ignore", under="ignore"):
            for _ in range(QSD_MAX_ITER):
                nx = x @ N if side == "left" else N @ x
                root = nx.max()
                nx = nx / root
                change = float(np.max(np.abs(nx - x)))
                x = nx
                if change <= QSD_TOL:
                    break
            else:
                raise ArithmeticRange(
                    f"arithmetic_range: {side} power iteration on N not converged in "
                    f"{QSD_MAX_ITER} steps (change {change:.1e}): slowest modes "
                    "degenerate or nearly so"
                )
        vectors.append(x)
    return vectors[0] / vectors[0].sum(), vectors[1], float(1.0 / root)


class ChainFactor:
    """Per-temperature factorisation of Q, for the conditional occupation alpha(t).

    Q is the transient block of the generator (S in the spec). Detailed
    balance makes D Q D^-1 symmetric, D = diag(sqrt(pi)), so
    Q = D^-1 V Lambda V^T D with real Lambda (eigh) and

        alpha exp(Q t) = (alpha D^-1 V) exp(Lambda t) (V^T D).

    The slowest mode lambda_1 is factored out before summing, so alpha(t) and
    ln P(T > t) stay finite when the survival underflows: alpha(t) then
    equals the QSD, the left eigenvector of the slowest mode.

    The spectral route is used only when D Q D^-1 is symmetric to
    `SYMMETRY_TOL`, every eigenvalue is negative and its mean exit time from
    every state agrees with GTH to `SPECTRAL_RTOL`. Otherwise (a stiff chain,
    weights out of float range, no reversibility) it takes the QSD route:
    N = (-Q)^-1 formed column by column by GTH (non-negative, no
    subtraction), the slowest mode by :func:`slowest_mode` (the weights are
    not used, so it holds for a non-reversible chain too), and the relaxation
    time from N's second eigenvalue. On that route the QSD stands in for
    alpha(t) only past the relaxation time (:meth:`_shortcut`; #301: "It
    stands in for alpha(t) only past the relaxation time or on a stiff
    chain"); before that alpha(t) is propagated exactly as
    alpha exp((Q + mu_1 I) t), scaled by the slowest mode so the survival
    cannot underflow (spec section 4a). If the slowest mode does not converge, :attr:`qsd`,
    :meth:`occupation`, :meth:`log_survival` and :meth:`draw_state` raise
    :class:`ArithmeticRange`.

    Parameters
    ----------
    K, X : np.ndarray
        As for :func:`solve_chain`.
    log_weights : np.ndarray
        ln pi of the reversible weights of the transient states, (n,), any
        additive constant (:meth:`SuperbasinEntry.log_weights`).
    gth : Optional[GTHFactor]
        The elimination of (K, X), if already built.
    tau : Optional[np.ndarray]
        The GTH mean exit times, if already solved.

    Attributes
    ----------
    route : str
        ``"spectral"`` or ``"qsd"``.
    reason : str
        Why the QSD route was taken (empty for ``"spectral"``).
    qsd : np.ndarray
        The quasi-stationary distribution, (n,).
    decay_rate : float
        The slowest decay rate, -lambda_1, s^-1.
    relaxation_time : float
        1 / (lambda_1 - lambda_2), s, the time alpha(t) takes to approach the
        QSD (0 for one state). On the QSD route from N's two largest
        eigenvalues in modulus; where the second is below its rounding
        (n eps / mu_1) it is floored there, so the time is an upper bound.
    stiff : bool
        Whether the slow gap is beyond double precision: on the QSD route,
        N's second eigenvalue is below its rounding (n eps of the Perron
        root), so :attr:`relaxation_time` is an upper bound. False on the
        spectral route.

    """

    def __init__(
        self,
        K: np.ndarray,
        X: np.ndarray,
        log_weights: np.ndarray,
        gth: Optional[GTHFactor] = None,
        tau: Optional[np.ndarray] = None,
    ) -> None:
        K = np.array(K, dtype=float)
        np.fill_diagonal(K, 0.0)
        X = np.array(X, dtype=float)
        self.n = len(K)
        lw = np.asarray(log_weights, dtype=float)
        if lw.shape != (self.n,) or not np.all(np.isfinite(lw)):
            raise ValueError("log weights must be finite, one per transient state")
        gth = gth if gth is not None else GTHFactor(K, X)
        tau = tau if tau is not None else gth.solve(np.ones(self.n))
        self._leave = _leave_rates(K, X)
        self._Q = K - np.diag(self._leave)
        self.route = "qsd"
        self.relaxation_time = 0.0
        self.decay_rate = math.nan
        self.stiff = False
        self._qsd: Optional[np.ndarray] = None
        self.reason = self._spectral(K, X, lw, tau)
        if not self.reason:
            self.route = "spectral"
        else:
            self._qsd_by_gth(gth)

    @property
    def qsd(self) -> np.ndarray:
        """Return the QSD; raise :class:`ArithmeticRange` if it did not converge."""
        if self._qsd is None:
            raise ArithmeticRange(f"arithmetic_range: no QSD ({self.reason})")
        return self._qsd

    def _spectral(
        self, K: np.ndarray, X: np.ndarray, lw: np.ndarray, tau: np.ndarray
    ) -> str:
        """Build the spectral form; return why it cannot be trusted, or ""."""
        d = np.exp(0.5 * (lw - lw.max()))
        if not np.all(d > 0):
            return "reversible weights not representable"
        Q = K.copy()
        np.fill_diagonal(Q, -(K.sum(axis=1) + X.sum(axis=1)))
        with np.errstate(over="ignore", invalid="ignore"):
            S = (d[:, None] * Q) / d[None, :]
        if not np.all(np.isfinite(S)):
            return "symmetrised generator not representable"
        asym = float(np.max(np.abs(S - S.T)) / np.max(np.abs(S)))
        if not asym <= SYMMETRY_TOL:
            return f"not reversible (symmetry residual {asym:.2e})"
        lam, V = np.linalg.eigh(0.5 * (S + S.T))
        if not np.all(lam < 0):
            return "a non-negative eigenvalue"
        left = V / d[:, None]  # D^-1 V
        right = V.T * d[None, :]  # V^T D
        tau_spectral = left @ ((right @ np.ones(self.n)) / -lam)
        off = np.abs(tau_spectral - tau) / tau
        if not np.all(off <= SPECTRAL_RTOL):
            return f"spectral mean time off GTH by {off.max():.2e} (stiff)"
        self.lam, self.left, self.right = lam, left, right
        qsd = np.abs(V[:, -1] * d)
        self._qsd = qsd / qsd.sum()
        self.decay_rate = float(-lam[-1])
        if self.n > 1:
            self.relaxation_time = float(1.0 / (lam[-1] - lam[-2]))
        return ""

    def _qsd_by_gth(self, gth: GTHFactor) -> None:
        """Set the slowest mode and relaxation time from N = (-Q)^-1 (GTH)."""
        with np.errstate(over="ignore", under="ignore"):
            N = gth.solve(np.eye(self.n))
        try:
            self._qsd, self._h, self.decay_rate = slowest_mode(N)
        except ArithmeticRange as err:
            self.reason += f"; {err}"
            self.relaxation_time = math.inf
            return
        if self.n > 1:
            modulus = np.sort(np.abs(np.linalg.eigvals(N)))[::-1]
            # below its rounding (n eps of the Perron root) N's second
            # eigenvalue is not resolved: floor it there, an upper bound
            floor = self.n * np.finfo(float).eps * modulus[0]
            self.stiff = bool(modulus[1] <= floor)
            gap = 1.0 / max(modulus[1], floor) - self.decay_rate
            self.relaxation_time = float(1.0 / gap) if gap > 0 else math.inf

    def _propagate(self, alpha: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
        """Return alpha exp(Q dt) / exp(lambda_1 dt) (spectral) and lambda_1 dt."""
        scale = np.exp((self.lam - self.lam[-1]) * dt)
        return ((alpha @ self.left) * scale) @ self.right, float(self.lam[-1] * dt)

    def _start(self, start: int | np.ndarray, dt: float) -> np.ndarray:
        if not (math.isfinite(dt) and dt >= 0):
            raise ValueError(f"elapsed time {dt} is not finite and non-negative")
        return start_vector(start, self.n)

    def _shortcut(self, dt: float) -> bool:
        """Whether the QSD stands in for alpha(dt) on the QSD route.

        Only past the relaxation time: dt >= `QSD_RELAX_TIMES` relaxation
        times (an upper bound of it where the slow gap is beyond double
        precision, :attr:`stiff`); never at dt = 0.
        """
        _ = self.qsd  # raises ArithmeticRange if it did not converge
        return dt > 0 and dt >= QSD_RELAX_TIMES * self.relaxation_time

    def _exact(self, alpha: np.ndarray, dt: float) -> np.ndarray:
        """Return alpha exp(Q dt) e^(mu_1 dt) on the QSD route (finite at any dt)."""
        G = self._Q + self.decay_rate * np.eye(self.n)
        return alpha @ scipy.linalg.expm(G * dt)

    def occupation(self, start: int | np.ndarray, dt: float) -> np.ndarray:
        """Return alpha(dt) = alpha exp(Q dt) / (alpha exp(Q dt) 1), (n,).

        The distribution over the transient states after `dt` (s) from
        `start` (a state or a distribution, :func:`start_vector`), given no
        exit yet. Finite and summing to one at any `dt`; the QSD once the
        survival underflows, and on the QSD route when :meth:`_shortcut`
        holds (past the relaxation time).
        """
        alpha = self._start(start, dt)
        if dt == 0:
            return alpha
        if self.route != "spectral":
            if self._shortcut(dt):
                return self.qsd.copy()
            p = self._exact(alpha, dt)
        else:
            p, _ = self._propagate(alpha, dt)
        p = np.clip(p, 0.0, None)
        total = p.sum()
        if not (np.isfinite(total) and total > 0):
            raise ArithmeticRange("arithmetic_range: alpha(t) lost its slowest mode")
        return p / total

    def log_survival(self, start: int | np.ndarray, dt: float) -> float:
        """Return ln P(T > dt) = ln(alpha exp(Q dt) 1) from `start`.

        Zero at dt = 0. On the QSD route where :meth:`_shortcut` holds: the
        slowest mode's share, ln c_1 - decay_rate dt with
        c_1 = (alpha h) / (QSD h) (:func:`slowest_mode`); before that exact,
        ln(alpha exp((Q + mu_1 I) dt) 1) - mu_1 dt.
        """
        alpha = self._start(start, dt)
        if dt == 0:
            return 0.0
        if self.route != "spectral":
            if self._shortcut(dt):
                c_1 = (alpha @ self._h) / (self.qsd @ self._h)
                return math.log(c_1) - self.decay_rate * dt
            total = float(self._exact(alpha, dt).sum())
            if not (math.isfinite(total) and total > 0):
                raise ArithmeticRange(
                    "arithmetic_range: survival lost its slowest mode"
                )
            return math.log(total) - self.decay_rate * dt
        p, log_scale = self._propagate(alpha, dt)
        return log_scale + math.log(float(p.sum()))

    def draw_state(
        self, start: int | np.ndarray, dt: float, rng: np.random.Generator
    ) -> int:
        """Draw one transient state from :meth:`occupation`: one uniform, a cumsum."""
        c = np.cumsum(self.occupation(start, dt))
        return int(
            min(np.searchsorted(c, rng.random() * c[-1], side="right"), self.n - 1)
        )


def _leave_rates(K: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Return q_i = -Q_ii, the total rate of leaving each transient state."""
    K = np.array(K, dtype=float)
    np.fill_diagonal(K, 0.0)
    return K.sum(axis=1) + np.asarray(X, dtype=float).sum(axis=1)


def lu_solve(K: np.ndarray, X: np.ndarray) -> ChainSolution:
    """Return the same statistics by float64 LU on -Q: a cross-check only."""
    K = np.array(K, dtype=float)
    np.fill_diagonal(K, 0.0)
    A = np.diag(K.sum(axis=1) + X.sum(axis=1)) - K
    tau = np.linalg.solve(A, np.ones(len(A)))
    return ChainSolution(
        tau=tau,
        B=np.linalg.solve(A, X),
        second_moment=2.0 * np.linalg.solve(A, tau),
        method="lu",
        hops=np.linalg.solve(A, _leave_rates(K, X)) - 1.0,
    )


# ---------------------------------------------------------------------------
# Sample
# ---------------------------------------------------------------------------
def start_vector(start: int | np.ndarray, n: int) -> np.ndarray:
    """Return a start distribution over `n` transient states, summing to one.

    `start` is a transient state (index) or a non-negative weight per
    transient state, (n,), normalised here.
    """
    if np.ndim(start) == 0:
        i = int(start)
        if not 0 <= i < n:
            raise ValueError(f"start state {i} is not one of {n} transient states")
        alpha = np.zeros(n)
        alpha[i] = 1.0
        return alpha
    alpha = np.array(start, dtype=float)
    if alpha.shape != (n,):
        raise ValueError(f"start distribution of shape {alpha.shape}, not ({n},)")
    if not (np.all(np.isfinite(alpha)) and np.all(alpha >= 0) and alpha.sum() > 0):
        raise ValueError("start distribution not finite, non-negative and non-zero")
    return alpha / alpha.sum()


class FirstPassageSampler:
    """Draw (exit time, exit) from a start distribution over the transient states.

    Parameters
    ----------
    K, X : np.ndarray
        As for :func:`solve_chain`.
    entry : int or np.ndarray
        The transient state the walk starts from, or a start distribution
        alpha over the transient states, (n,) (normalised here; see
        :func:`start_vector`). From alpha the joint law is
        [alpha exp(Q t) R]_e: the survival alpha exp(Q t) 1 and the exit
        probabilities alpha B.
    weights : Optional[np.ndarray]
        Reversible weights pi of the transient states (pi_i Q_ij =
        pi_j Q_ji), or None. The spectral route needs them; without them,
        when they do not symmetrise Q, or when they are not representable (a
        zero, inf or NaN weight), the sampler tries the later routes.

    Attributes
    ----------
    entry : Optional[int]
        The start state, or None when the start is a distribution.
    alpha : np.ndarray
        The start distribution, (n,) (one-hot for a start state).
    mode : str
        The route every draw takes: ``"spectral"``, ``"qsd"``, ``"walk"`` or
        ``"fallback"`` (module docstring, "Sample").
    reason : str
        Why each earlier route was not taken, ``"; "``-joined (empty for
        ``"spectral"``).
    tau : float
        Mean exit time from the start, alpha tau (GTH).
    B : np.ndarray
        Exit probabilities from the start, alpha B (GTH), (m,).
    hops : float
        n-bar from the start, alpha N q - 1 (GTH; provisional, OQ15, see
        :class:`ChainSolution`).
    law_mean, law_second_moment : float
        Mean and second moment of the time law the route draws from: equal
        to GTH's on ``"walk"``, to `SPECTRAL_RTOL` on ``"spectral"`` and
        ``"qsd"`` (their checks), tau and 2 tau^2 on ``"fallback"``.
    decay_rate : float
        The slowest decay rate mu_1 (s^-1) on ``"qsd"``, whose times are
        exponential at that rate; NaN on the other routes.
    last_fallback : bool
        Whether the last :meth:`sample` used the fallback for any draw:
        always in ``"fallback"`` mode, and in ``"spectral"`` mode when an
        inversion did not reach its residual.
    last_hops : int
        Internal hops walked by the last :meth:`sample` (``"walk"``; else 0).

    Notes
    -----
    The spectral form is used only when its mean time agrees with GTH and
    every reachable exit's probability agrees with GTH on that exit's own
    scale, |B_spectral - B_gth| <= `SPECTRAL_RTOL` B_gth (a rare exit that
    the spectral sums cannot resolve sends the sampler to the next route).

    The ``"qsd"`` route draws the time from exp(-mu_1 t) whatever the exit.
    Its check, from the start: for every reachable exit e the mean time given
    e, E[T 1_e] / B_e = (alpha N B)_e / B_e (GTH), is 1 / mu_1 to
    `SPECTRAL_RTOL`, and the second moment alpha 2 N tau is 2 / mu_1^2 to
    `SPECTRAL_RTOL`. A chain that fails it (partly stiff: a fast exit, or a
    slow mode that does not carry the survival) goes to the walk.

    """

    def __init__(
        self,
        K: np.ndarray,
        X: np.ndarray,
        entry: int | np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> None:
        K = np.array(K, dtype=float)
        np.fill_diagonal(K, 0.0)
        X = np.array(X, dtype=float)
        self._K, self._X = K, X
        gth = GTHFactor(K, X)
        solution = solve_chain(K, X)
        self.alpha = start_vector(entry, len(K))
        self.entry = int(entry) if np.ndim(entry) == 0 else None
        self.tau = float(self.alpha @ solution.tau)
        self.B = self.alpha @ solution.B
        self.hops = float(self.alpha @ solution.hops)
        second_moment = float(self.alpha @ solution.second_moment)
        self.last_fallback = False
        self.last_hops = 0
        self.decay_rate = math.nan
        why = [self._spectral(K, X, weights)]
        if not why[0]:
            self.mode, self.reason = "spectral", ""
            return
        why.append(self._slowest(gth, solution, second_moment))
        if not why[1]:
            self.mode, self.reason = "qsd", why[0]
            return
        if self.hops <= WALK_MAX_HOPS:
            self.mode, self.reason = "walk", "; ".join(why)
            self.law_mean, self.law_second_moment = self.tau, second_moment
            return
        why.append(f"walk: {self.hops:.2e} hops per draw > {WALK_MAX_HOPS:.0e}")
        self.mode, self.reason = "fallback", "; ".join(why)
        self.law_mean, self.law_second_moment = self.tau, 2.0 * self.tau**2

    def _spectral(
        self, K: np.ndarray, X: np.ndarray, weights: Optional[np.ndarray]
    ) -> str:
        """Build the spectral law; return why it cannot be trusted, or ""."""
        if weights is None:
            return "no reversible weights given"
        w = np.asarray(weights, dtype=float)
        if not (np.all(np.isfinite(w)) and np.all(w > 0)):
            return "reversible weights not representable"
        d = np.sqrt(w / np.sum(w))
        if not np.all(d > 0):
            return "reversible weights not representable"
        Q = K.copy()
        np.fill_diagonal(Q, -(K.sum(axis=1) + X.sum(axis=1)))
        S = (d[:, None] * Q) / d[None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            H = 0.5 * (S + S.T)  # not finite if S is not, or if S + S.T overflows
        if not np.all(np.isfinite(H)):
            return "symmetrised generator not representable"
        asym = float(np.max(np.abs(S - S.T)) / np.max(np.abs(S)))
        if not asym <= SYMMETRY_TOL:
            return f"not reversible (symmetry residual {asym:.2e})"
        lam, V = np.linalg.eigh(H)
        mu = -lam
        if not np.all(mu > 0):
            return "a non-negative eigenvalue"
        u = (self.alpha / d) @ V
        W = V.T * d[None, :]
        c = u[:, None] * (W @ X)
        cs = u * W.sum(axis=1)
        B = (c / mu[:, None]).sum(axis=0)
        tau = float((cs / mu).sum())
        if not abs(tau - self.tau) <= SPECTRAL_RTOL * self.tau:
            return f"spectral mean time off GTH by {abs(tau - self.tau) / self.tau:.2e}"
        for e in np.flatnonzero(self.B > 0):
            if not abs(B[e] - self.B[e]) <= SPECTRAL_RTOL * self.B[e]:
                return (
                    f"exit {e}: spectral probability {B[e]:.3e} vs GTH "
                    f"{self.B[e]:.3e} (not resolved on its own scale)"
                )
        self.mu, self.c, self.cs = mu, c, cs
        self.law_mean = tau
        self.law_second_moment = float(2.0 * (cs / mu / mu).sum())  # mu**2 overflows
        return ""

    def _slowest(
        self, gth: GTHFactor, solution: ChainSolution, second_moment: float
    ) -> str:
        """Check the ``"qsd"`` route (class Notes); return why it fails, or ""."""
        with np.errstate(over="ignore", under="ignore"):
            N = gth.solve(np.eye(gth.n))
            joint = self.alpha @ gth.solve(solution.B)  # E[T 1_e]
        try:
            _, _, mu_1 = slowest_mode(N)
        except ArithmeticRange as err:
            return f"slowest mode: {err}"
        reach = np.flatnonzero(self.B > 0)
        off = np.abs(joint[reach] / self.B[reach] * mu_1 - 1.0)
        worst = int(np.argmax(off))
        if not off[worst] <= SPECTRAL_RTOL:
            return (
                f"slowest mode: mean time given exit {reach[worst]} off 1 / decay "
                f"rate by {off[worst]:.2e}"
            )
        with np.errstate(over="ignore"):
            law_m2 = float(2.0 / np.square(mu_1))
        if not (law_m2 > 0 and second_moment > 0):
            return "slowest mode: second moment not representable"
        off_m2 = abs(law_m2 - second_moment) / second_moment
        if not off_m2 <= SPECTRAL_RTOL:
            return f"slowest mode: second moment off GTH by {off_m2:.2e}"
        self.decay_rate = mu_1
        self.law_mean, self.law_second_moment = 1.0 / mu_1, law_m2
        return ""

    def cdf_exit(self, t: np.ndarray, e: int) -> np.ndarray:
        """Return P(T <= t, exit e) of the route's law.

        Spectral: the sum of exponentials; ``"qsd"``: B_e (1 - e^-mu_1 t);
        ``"walk"``: the chain's, alpha (I - exp(Q t)) B (``expm``);
        fallback: B_e (1 - e^-t/tau).
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if self.mode == "spectral":
            return (-np.expm1(-np.outer(t, self.mu)) / self.mu) @ self.c[:, e]
        if self.mode == "qsd":
            return self.B[e] * -np.expm1(-t * self.decay_rate)
        if self.mode == "walk":
            Q = self._K - np.diag(_leave_rates(self._K, self._X))
            b = solve_chain(self._K, self._X).B[:, e]
            return np.array(
                [self.B[e] - self.alpha @ scipy.linalg.expm(Q * s) @ b for s in t]
            )
        return self.B[e] * -np.expm1(-t / self.tau)

    def sample(
        self, rng: np.random.Generator, n: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `n` exit times (s) and exits (column indices of X).

        ``"walk"``: hop by hop from the start (a state drawn from alpha when
        the start is a distribution). Otherwise the exit is drawn from B
        first, then the time given the exit. A spectral inversion that misses
        its residual (1e-10 of the exit's probability) gives that draw the
        fallback time and sets :attr:`last_fallback`.
        """
        self.last_hops = 0
        if self.mode == "walk":
            self.last_fallback = False
            starts = (
                np.full(n, self.entry)
                if self.entry is not None
                else rng.choice(len(self.alpha), size=n, p=self.alpha)
            )
            times, exits, hops = bkl_walk(self._K, self._X, starts, n, rng)
            self.last_hops = int(hops.sum())
            return times, exits
        p = np.clip(self.B, 0.0, None)
        exits = rng.choice(len(p), size=n, p=p / p.sum())
        u = rng.random(n)
        if self.mode == "qsd":
            self.last_fallback = False
            return -np.log1p(-u) / self.decay_rate, exits
        fallback_times = -self.tau * np.log1p(-u)
        if self.mode != "spectral":
            self.last_fallback = True
            return fallback_times, exits
        times = np.empty(n)
        converged = np.ones(n, dtype=bool)
        for j in np.unique(exits):
            sel = np.flatnonzero(exits == j)
            times[sel], converged[sel] = self._invert(u[sel] * self.B[j], j)
        self.last_fallback = bool(not converged.all())
        times[~converged] = fallback_times[~converged]
        return times, exits

    def _invert(self, target: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
        """Solve G_j(t) = target by safeguarded Newton (bisection fallback).

        Returns the times and whether each met the residual |G_j(t) - target|
        <= 1e-10 B_j.
        """
        mu, c = self.mu, self.c[:, j]
        tmax = 80.0 / mu.min()
        grid = np.concatenate([[0.0], np.geomspace(1e-6 / mu.max(), tmax, 400)])
        G = np.maximum.accumulate((-np.expm1(-np.outer(grid, mu)) / mu) @ c)
        t = np.interp(target, G, grid)
        lo = np.zeros_like(target)
        hi = np.full_like(target, tmax)
        for _ in range(100):
            E = np.exp(-np.outer(t, mu))
            g = ((1.0 - E) / mu) @ c - target
            f = E @ c
            lo = np.where(g < 0, t, lo)
            hi = np.where(g > 0, t, hi)
            tn = t - g / np.where(f > 0, f, np.inf)
            bad = ~((tn > lo) & (tn < hi))
            tn = np.where(bad, 0.5 * (lo + hi), tn)
            done = np.abs(g) <= 1e-13 * self.B[j]
            t = np.where(done, t, tn)
            if done.all():
                break
        residual = np.abs(((-np.expm1(-np.outer(t, mu))) / mu) @ c - target)
        ok = np.isfinite(t) & (t >= 0) & (residual <= 1e-10 * self.B[j])
        return t, ok


def bkl_walk(
    K: np.ndarray,
    X: np.ndarray,
    entry: int | np.ndarray,
    n: int,
    rng: np.random.Generator,
    batch: int = 20000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Walk the chain hop by hop (residence-time / BKL) until absorption.

    Every hop, flickers included, is drawn: exact for any chain, at a cost of
    n-bar + 1 hops per walk. `entry` is the start state of every walk, or one
    start state per walk, (n,).

    Returns
    -------
    tuple
        Exit times (s), exits (column indices of X) and hop counts, each (n,).

    """
    K = np.array(K, dtype=float)
    np.fill_diagonal(K, 0.0)
    m_t = len(K)
    rates = np.hstack([K, X])
    total = rates.sum(axis=1)
    cum = np.cumsum(rates / total[:, None], axis=1)[:, :-1]
    times, exits, hops = [], [], []
    starts = np.broadcast_to(np.asarray(entry, dtype=np.int64), (n,))
    done = 0
    while done < n:
        size = min(batch, n - done)
        state = starts[done : done + size].copy()
        t = np.zeros(size)
        h = np.zeros(size, dtype=np.int64)
        ex = np.full(size, -1)
        active = np.arange(size)
        while active.size:
            s = state[active]
            t[active] += rng.exponential(1.0 / total[s])
            nxt = (rng.random(active.size)[:, None] >= cum[s]).sum(axis=1)
            h[active] += 1
            out = nxt >= m_t
            ex[active[out]] = nxt[out] - m_t
            state[active[~out]] = nxt[~out]
            active = active[~out]
        times.append(t)
        exits.append(ex)
        hops.append(h)
        done += size
    return np.concatenate(times), np.concatenate(exits), np.concatenate(hops)


# ---------------------------------------------------------------------------
# Write and read
# ---------------------------------------------------------------------------
def _scalar_dict(entry: SuperbasinEntry) -> dict[str, Any]:
    """Return the JSON part of an entry."""
    return {
        "format": FORMAT,
        "entry_id": entry.entry_id,
        "entry_state": entry.entry_state,
        "status": entry.status,
        "states": [asdict(s) for s in entry.states],
        "saddles": [asdict(s) for s in entry.saddles],
        "exits": [asdict(e) for e in entry.exits],
        "leads": entry.leads,
        "validity": entry.validity,
        "footprint": entry.footprint,
        "reference": entry.reference,
        "provenance": entry.provenance,
        "geometry_keys": sorted(entry.geometry),
    }


def entry_digest(entry: SuperbasinEntry) -> str:
    """Return a sha256 of an entry's JSON part (graph, grade, provenance).

    An identity that follows the content, not the display ``entry_id``.
    """
    text = json.dumps(_scalar_dict(entry), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def write_entry(entry: SuperbasinEntry, path: str | Path) -> Path:
    """Write an entry as ``<path>.json`` and ``<path>.npz``; return the JSON path.

    The entry is checked first (:meth:`SuperbasinEntry.check`).
    """
    entry.check()
    stem = Path(path).with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    scalars = _scalar_dict(entry)
    scalars["geometry_file"] = stem.name + ".npz"
    np.savez(str(stem) + ".npz", **entry.geometry)
    out = stem.with_suffix(".json")
    out.write_text(json.dumps(scalars, indent=1, sort_keys=True) + "\n")
    return out


def entry_from_dict(
    data: dict[str, Any], geometry: Optional[dict] = None
) -> SuperbasinEntry:
    """Build and check an entry from its JSON part and geometry arrays."""
    if data.get("format") != FORMAT:
        raise EntryError(f"format {data.get('format')!r} is not {FORMAT!r}")
    entry = SuperbasinEntry(
        entry_id=data["entry_id"],
        entry_state=int(data["entry_state"]),
        states=[State(**s) for s in data["states"]],
        saddles=[Saddle(**s) for s in data["saddles"]],
        exits=[Exit(**e) for e in data["exits"]],
        leads=data.get("leads", []),
        status=data.get("status", "incomplete"),
        validity=data.get("validity", {}),
        footprint=data.get("footprint", {}),
        reference=data.get("reference", {}),
        provenance=data.get("provenance", {}),
        geometry=dict(geometry or {}),
    )
    missing = set(data.get("geometry_keys", [])) - set(entry.geometry)
    if missing:
        raise EntryError(f"geometry arrays missing: {sorted(missing)}")
    entry.check()
    return entry


def read_entry(path: str | Path) -> SuperbasinEntry:
    """Read and check an entry written by :func:`write_entry`."""
    path = Path(path).with_suffix(".json")
    data = json.loads(path.read_text())
    geometry: dict = {}
    name = data.get("geometry_file")
    if name:
        with np.load(path.parent / name, allow_pickle=False) as npz:
            geometry = {k: npz[k] for k in npz.files}
    return entry_from_dict(data, geometry)
