"""Exit time from a basin by bisection on the absorption probability."""

import numpy as np
from numpy.linalg import eig, inv
from pykmc.result import (
    Result,
    Ok,
    Err,
    ErrorInfo,
    ErrorType,
    BasinExitTimeSolverOutput,
)
from .utils import solve_master_equation_last_value

# TODO : Use an abstract Solver (if implement new one)
# TODO : Might need to move solve_master_equation and solve_master_equation_last_value has independant function (if implement new solver)
# TODO : max_iterations and tolerance use their default values, they should be set from the config.


class BisectionSolver:
    """
    Exit time solver by bisection.

    Find the exit time `t_exit` such that:

        p_abs(t_exit) = p[-1](t_exit) = r

    where p(t) = exp(-M t) p0 is the solution of the master equation.
    The method proceeds in two steps:

        1. Determine a finite upper bound t_max for which p_abs(t_max) >= r
        2. Use bisection on [0, t_max] to solve p_abs(t) = r

    Assumptions
    -----------
    - M is a generator matrix: diagonal entries >= 0, off-diagonal entries <= 0.
    - All absorbing probabilities are grouped into the last state.
      Meaning M sould be a (n_transient_states+1)x(n_transient_states+1) matrix.
      i.e. p_abs(t) = p[-1] is the probability of being absorbed.

    Parameters
    ----------
    M : np.ndarray
        Generator matrix of shape (n, n).
    p0 : np.ndarray
        Initial probability distribution vector of size n.
    r : float
        Target absorbed probability (0 <= r < 1).
    spectral_decomposition : bool, default=True
        If True, computes exp(-Mt)p0 using eigen decomposition of M,
        else falls back to scipy.linalg.expm.
    tolerance : float, default=1e-3
        Relative tolerance on interval width for bisection.

    Notes
    -----
    The exit time is stored internally in `self.t_exit` and is returned, by solve(),
    wrapped in a `Result` object.
    """

    def __init__(
        self,
        M: np.ndarray,
        p0: np.ndarray,
        r: float,
        spectral_decomposition: bool = True,
        tolerance: float = 1e-3,
    ) -> None:

        self.M = M
        self.p0 = p0
        self.spectral_decomposition = spectral_decomposition
        self.r = r
        self.tolerance = tolerance

        # Initialization
        self.t_max = 0
        self.t_min = 0
        self.t_exit = -1

        # Compute only one time eigen values/vector of M when using spectral decomposition
        if self.spectral_decomposition:
            self.Valeig, self.Veceig = eig(self.M)
            self.Veceiginv = inv(self.Veceig)

    def solve(self) -> Result[BasinExitTimeSolverOutput, ErrorInfo]:
        """
        Compute the exit time `t_exit`.

        Calls determine_tmax() then determine_texit().

        Returns
        -------
        Result[BasinExitTimeSolverOutput, ErrorInfo]
            - Ok(BasinExitTimeSolverOutput) on success, where BasinExitTimeSolverOutput.t_exit contains the exit time
            - Err(ErrorInfo) if any step fails
        """
        result = self.determine_tmax()
        if not result.is_ok():
            return result  # Determine t_max Err

        result = self.determine_texit()
        if not result.is_ok():
            return result  # Determine t_exit Err

        return Ok(BasinExitTimeSolverOutput(t_exit=self.t_exit))

    def determine_tmax(self, max_iterations: int = 2000) -> Result[None, ErrorInfo]:
        """
        Find a finite upper bound t_max such that p_abs(t_max) >= r.

        p_abs(t) is the absorbing probability p(t)[-1].

        Strategy:
        ----------
        - Start from t_max = 1 / sum(diag(M))
        - Double t_max until p_abs(t_max) >= r or max_iterations reached

        Parameters
        ----------
        max_iterations : int
            Maximum number of doubling steps.

        Returns
        -------
        Result[None, ErrorInfo]
            - Ok(None) if t_max successfully found
            - Err(ErrorInfo) if no suitable t_max is found
        """
        # first guess
        self.t_max = 1.0 / np.sum(np.diag(self.M))

        iterations = 0
        while iterations < max_iterations:
            p_abs = solve_master_equation_last_value(
                M=self.M,
                t=self.t_max,
                p0=self.p0,
                spectral_decomposition=self.spectral_decomposition,
                Valeig=self.Valeig,
                Veceig=self.Veceig,
                Veceiginv=self.Veceiginv,
            )
            if p_abs - self.r > 0:
                break
            else:
                self.t_max *= 2
            iterations += 1
        else:  # No breack so we reached max_iterations
            return Err(
                ErrorInfo(
                    type=ErrorType.BASIN_TEXIT_NOT_FOUND,
                    message=(
                        "Basin: could not find t_max using bisection method after {} iterations".format(
                            iterations
                        )
                    ),
                )
            )
        return Ok(None)

    def determine_texit(self, max_iterations: int = 50000) -> Result[None, ErrorInfo]:
        """
        Compute t_exit such that p_abs(t_exit) = r using bisection.

        The algorithm assumes:
        - p_abs(t_min) <= r
        - p_abs(t_max) >= r
        which is guaranteed if determine_tmax() succeeded.

        Parameters
        ----------
        max_iterations : int
            Maximum number of bisection iterations.

        Returns
        -------
        Result[None, ErrorInfo]
            - Ok(None) on success (t_exit stored in self.t_exit)
            - Err(ErrorInfo) if tolerance not reached after max_iterations
        """
        iterations = 0

        while iterations < max_iterations:
            t_mid = (self.t_min + self.t_max) / 2

            if (
                abs(self.t_max - self.t_min) / ((self.t_max + self.t_min) / 2)
                < self.tolerance
            ):  # tmax and tmin good
                break

            p_abs = solve_master_equation_last_value(
                M=self.M,
                t=t_mid,
                p0=self.p0,
                spectral_decomposition=self.spectral_decomposition,
                Valeig=self.Valeig,
                Veceig=self.Veceig,
                Veceiginv=self.Veceiginv,
            )

            if p_abs - self.r < 0:
                self.t_min = t_mid
            else:
                self.t_max = t_mid

            iterations += 1
        else:  # No break so we reached max_iterations
            return Err(
                ErrorInfo(
                    type=ErrorType.BASIN_TEXIT_NOT_FOUND,
                    message=(
                        "Basins: could not find t_exit using bisection method after {} iterations".format(
                            iterations
                        )
                    ),
                    variables={
                        "tmin": self.t_min,
                        "tmax": self.t_max,
                        "tmid": t_mid,
                        "r": self.r,
                    },
                )
            )

        self.t_exit = t_mid
        return Ok(None)


# Relative residual |Q tau - p0| / |p0| above which the direct solve is not trusted and
# the GTH reduction takes over. The residual tracks eps * cond(Q), so this is a
# conditioning test, not a stiffness test.
MFPT_RESIDUAL_TOL = 1.0e-5


def occupation_times_gth(M: np.ndarray, p0: np.ndarray) -> "np.ndarray | None":
    """Transient occupation times tau = Q^-1 p0 by GTH state reduction.

    Never subtracts two positive numbers, so it is accurate to about n * eps at any
    stiffness. Rates come from the off-diagonals only (k(i->j) = -M[j, i],
    gamma_i = -M[-1, i]) and every total out-rate is rebuilt as a sum, never read
    from the diagonal, which has already lost escapes below eps * d_i. Eliminating
    state m folds paths through it into the survivors (Grassmann, Taksar, Heyman);
    back-substitution recovers tau_m. O(n^3) in a Python loop, so it is the
    fallback, not the default.

    Parameters
    ----------
    M : np.ndarray
        Reduced generator, transient states first and one absorbing state last.
    p0 : np.ndarray
        Initial distribution; only the first n entries are used.

    Returns
    -------
    np.ndarray or None
        tau, or None when some state has no outgoing rate (no escape reachable).

    """
    n = len(M) - 1
    if n < 1:
        return None
    k = np.maximum(-np.asarray(M[:n, :n], dtype=np.float64).T, 0.0)
    np.fill_diagonal(k, 0.0)
    gamma = np.maximum(-np.asarray(M[-1, :n], dtype=np.float64), 0.0)
    p = np.maximum(np.asarray(p0[:n], dtype=np.float64), 0.0).copy()
    d = gamma + k.sum(axis=1)
    kin_at: "list[np.ndarray | None]" = [None] * n
    p_at = np.zeros(n)
    d_at = np.zeros(n)
    for m in range(n - 1, 0, -1):
        d_m = d[m]
        if not (d_m > 0.0) or not np.isfinite(d_m):
            return None
        kin = k[:m, m].copy()  # k(i -> m)
        kout = k[m, :m].copy()  # k(m -> j)
        kin_at[m], p_at[m], d_at[m] = kin, p[m], d_m
        k = k[:m, :m] + np.outer(kin, kout) / d_m
        np.fill_diagonal(k, 0.0)
        gamma = gamma[:m] + kin * (gamma[m] / d_m)
        p = p[:m] + kout * (p[m] / d_m)
        d = gamma + k.sum(axis=1)
    if not (d[0] > 0.0) or not np.isfinite(d[0]):
        return None
    tau = np.empty(n)
    tau[0] = p[0] / d[0]
    for m in range(1, n):
        tau[m] = (p_at[m] + float(kin_at[m] @ tau[:m])) / d_at[m]
    if not np.all(np.isfinite(tau)):
        return None
    return tau


class MFPTSolver:
    """Exit time from the mean first-passage time (MFPT), for stiff generators.

    With Q the transient block of the reduced generator (dp/dt = -Q p), the mean
    time spent in each transient state before absorption, starting from p0, is
    tau = Q^-1 p0, and the MFPT is sum(tau). The exit time is drawn from an
    exponential of mean MFPT, so k_eff = 1 / MFPT; that is exact in the stiff
    limit, where the first-passage time is exponential. ``occupation`` holds tau
    normalised to one: weighting the absorbing rates by it gives the exact
    absorption probabilities sum_i tau_i k_(i->j).

    Parameters
    ----------
    M : np.ndarray
        Reduced generator, transient states first and one absorbing state last.
    p0 : np.ndarray
        Initial distribution over the reduced states.
    r : float
        Uniform random number in [0, 1).

    """

    def __init__(self, M: np.ndarray, p0: np.ndarray, r: float) -> None:
        self.M = M
        self.p0 = p0
        self.r = r
        self.occupation: "np.ndarray | None" = None
        self.k_eff = 0.0
        self.t_exit = -1.0
        self.method: "str | None" = None  # "direct" or "gth"

    def solve(self) -> Result[BasinExitTimeSolverOutput, ErrorInfo]:
        """Solve tau = Q^-1 p0 and draw t_exit with mean sum(tau).

        Returns
        -------
        Result[BasinExitTimeSolverOutput, ErrorInfo]
            Ok with t_exit, or Err(BASIN_TEXIT_NOT_FOUND) when no positive finite
            MFPT exists (no reachable escape).

        """
        n = len(self.M) - 1
        Q = np.asarray(self.M[:n, :n], dtype=np.float64)
        p0_t = np.asarray(self.p0[:n], dtype=np.float64)
        self.method = "direct"
        try:
            tau = np.linalg.solve(Q, p0_t)
            residual = np.linalg.norm(Q @ tau - p0_t) / np.linalg.norm(p0_t)
        except np.linalg.LinAlgError:
            tau, residual = np.full(n, np.nan), np.inf
        mfpt = float(np.sum(tau))
        if (
            not residual <= MFPT_RESIDUAL_TOL
            or not np.isfinite(mfpt)
            or mfpt <= 0
            or np.any(tau < -1e-12 * abs(mfpt))
        ):
            # ill-conditioned: the same tau by cancellation-free reduction
            self.method = "gth"
            tau = occupation_times_gth(self.M, self.p0)
            mfpt = float(np.sum(tau)) if tau is not None else np.nan
        if tau is None or not np.isfinite(mfpt) or mfpt <= 0:
            return Err(
                ErrorInfo(
                    type=ErrorType.BASIN_TEXIT_NOT_FOUND,
                    message="MFPT solver: no positive finite mean first-passage time",
                )
            )
        self.occupation = np.maximum(tau, 0.0) / mfpt
        self.k_eff = 1.0 / mfpt
        self.t_exit = -np.log(1.0 - self.r) / self.k_eff
        return Ok(BasinExitTimeSolverOutput(t_exit=self.t_exit))
