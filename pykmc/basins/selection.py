"""Exit state and exit time selection (first passage time analysis)."""

import numpy as np
from .exit_time_solver import BisectionSolver, MFPTSolver
from .connectivity import StatesConnectivity
from .utils import solve_master_equation
from pykmc.result import (
    Result,
    Ok,
    Err,
    ErrorInfo,
    ErrorType,
    BasinSelectorOutput,
    BasinExitTimeSolverOutput,
)

# TODO : Use a Abstract Selector (if implement a new one, eg MRT)
# TODO : For the moment spectral decomposition=True is hardcoded, and it is assumed that we use BisectionSolver, need to modify if use different (and use builder)


class FPTASelector:
    """
    Selector implementing First Passage Time Analysis (FPTA) to determine the exit time and absorbing state of a basin.

    This class follows the procedure described in Ref. [1, 2]:

        1. Build the full generator matrix.
        2. Construct a reduced generator matrix where all absorbing states are collapsed into a single effective absorbing state.
        3. Use a numerical solver to compute the exit time from the reduced system.
        4. Select the exit state. After bisection: in proportion to the flux into each original absorbing state at the exit time. After MFPT: in proportion to the rates times the expected residence times.

    Attributes
    ----------
    M_abs : np.ndarray or None
        Full absorbing generator matrix (transient + absorbing states).
    M_abs_reduced : np.ndarray or None
        Reduced matrix where all absorbing states are merged into a single one.
    rng : np.random.Generator
        Generator used to draw the exit time and the exit state. A fresh
        unseeded one is used if None is given.

    References
    ----------
    [1] doi.org/10.1063/1.3369627
    [2] doi.org/10.1063/5.0015039
    """

    def __init__(
        self,
        solver: str = "bisection",
        rng: np.random.Generator | None = None,
    ) -> None:

        self.M_abs = None  # Absorbing Markov chain generator matrix
        self.M_abs_reduced = None  # Reduced absorbing markoc chain generator matrix
        self.solver = solver  # "auto", "bisection" or "mfpt"
        self.solver_used = None  # solver that produced the last t_exit
        self._occupation = None  # MFPT occupation weights, set when mfpt was used
        self.rng = rng if rng is not None else np.random.default_rng()

    def select_from_connectivity(
        self,
        connectivity_table: StatesConnectivity,
        excluded_states: "set[int] | None" = None,
    ) -> Result[BasinSelectorOutput, ErrorInfo]:
        """
        Find both an exit time and an exit absorbing state from a `StatesConnectivity` object.

        Parameters
        ----------
        connectivity_table : StatesConnectivity
            StatesConnectivity object.
        excluded_states : set[int], optional
            Absorbing states the exit draw must skip. Their rates still enter the
            generator, so t_exit is unchanged; only the landing draw is conditioned.

        Returns
        -------
        Result[BasinSelectorOutput, ErrorInfo]
            - Ok(BasinSelectorOutput(t_exit, exit_state) ) on success.
            - Err(ErrorInfo) if exit time solver failed or no exit can be drawn.
        """
        # Number of transient states
        n_transient_states = len(set(connectivity_table.df["state"]))

        # Build generator matrix
        self.build_absorbing_matrix_from_connectivity(connectivity_table)
        # Build reduced matrix (all absorbing states as one)
        self.build_reduced_matrix(n_transient_states)

        # Find exit time :
        result = self.get_exit_time()
        if not result.is_ok():  # Solver Err when determining t_exit
            return result
        t_exit = result.ok_value().t_exit

        # Find exit state
        exit_state = self.select_absorbing_state(
            t_exit=t_exit, excluded_states=excluded_states
        )
        if exit_state is None:
            return Err(
                ErrorInfo(
                    type=ErrorType.BASIN_NO_VIABLE_EXIT,
                    message="no exit to draw: every absorbing exit is excluded "
                    "or has no flux at the exit time",
                )
            )

        return Ok(BasinSelectorOutput(t_exit=t_exit, exit_state=exit_state))

    def build_absorbing_matrix_from_connectivity(
        self, connectivity_table: StatesConnectivity
    ) -> None:
        """
        Construct the full generator matrix M_abs from a `StatesConnectivity` object.

        The matrix is defined as:
            - M_ij = -k_ji for i ≠ j
            - M_ii = -sum_{j≠i} M_ij
        where k are the rates.

        We force the absorbing -> transient rate to be equal to 0.

        Parameters
        ----------
        connectivity_table : StatesConnectivity
            StatesConnectivity object with forward/backward rates.

        Returns
        -------
        None
        """
        # Build empty Absorbin markoc chain transition matrix
        n_states = (
            max(
                set(connectivity_table.df["state"])
                | set(connectivity_table.df["state_connexion"])
            )
            + 1
        )
        self.M_abs = np.zeros((n_states, n_states))

        # Non diagonal elements : M_ij = -k_ji
        for _, row in connectivity_table.df.iterrows():
            # for each row we find
            i = row["state"]
            j = row["state_connexion"]

            self.M_abs[j, i] -= row["k_forward"]
        # Absorbing columns will always be O since we initialize M as a Null matrix and absorbing state are never in ['state']

        # Diagonal elements : M_ii = sum_j k_ij
        for i in range(
            len(set(connectivity_table.df["state"]))
        ):  # only diag for transient states
            # since M_ij has kj->i elements
            self.M_abs[i, i] = -sum(
                [self.M_abs[j, i] for j in range(n_states) if j != i]
            )

    def build_reduced_matrix(self, n_transient_states: int) -> None:
        """
        Build the reduced generator matrix where all absorbing states are collapsed into a single absorbing state.

        Parameters
        ----------
        n_transient_states : int
            Number of transient states.

        Returns
        -------
        None

        Notes
        -----
        Reducing the absorbing block reduces the matrix size and accelerates computation of exp(-M_abs * t).
        """
        self.M_abs_reduced = np.zeros((n_transient_states + 1, n_transient_states + 1))
        # Copy the transient part
        self.M_abs_reduced[:n_transient_states, :n_transient_states] = self.M_abs[
            :n_transient_states, :n_transient_states
        ]

        ## Sum the rates of absorbing states only line is affected, last row should be = 0
        for i in range(n_transient_states):
            self.M_abs_reduced[-1, i] = self.M_abs[n_transient_states:, i].sum()

    def get_exit_time(self) -> Result[BasinExitTimeSolverOutput, ErrorInfo]:
        """
        Use Solver to find the exit time form the reduced matrix.

        Returns
        -------
        Result[BasinExitTimeSolverOutput, ErrorInfo]
            - Ok(result) containing t_exit on success.
            - Err(ErrorInfo) if solver failed.
        """
        # Initialize
        p0 = np.zeros(len(self.M_abs_reduced))
        p0[0] = 1  # we are always in state 0 when entering the basin

        # Pick random number between [0,1) representing the probability of being in an absorbing states after time t
        r1 = self.rng.random()
        self.solver_used = None
        self._occupation = None

        if self.solver == "auto":
            n = len(self.M_abs_reduced) - 1
            max_transient_rate = np.max(np.diag(self.M_abs_reduced)[:n])
            max_absorbing_rate = np.max(np.abs(self.M_abs_reduced[-1, :n]))
            stiffness = (
                max_transient_rate / max_absorbing_rate
                if max_absorbing_rate > 0
                else np.inf
            )
            # a failed MFPT means no reachable escape: never hand that to bisection
            order = ["mfpt"] if stiffness > 1e6 else ["bisection", "mfpt"]
        else:
            order = {"bisection": ["bisection"], "mfpt": ["mfpt"]}[self.solver]

        for name in order:
            if name == "mfpt":
                mfpt = MFPTSolver(self.M_abs_reduced, p0, r1)
                result = mfpt.solve()
                if result.is_ok():
                    self._occupation = mfpt.occupation
                    name = "mfpt" if mfpt.method == "direct" else "mfpt-gth"
            else:
                result = BisectionSolver(self.M_abs_reduced, p0, r1).solve()
            if result.is_ok():
                self.solver_used = name
                return result
        return result

    def select_absorbing_state(
        self, t_exit: float, excluded_states: "set[int] | None" = None
    ) -> "int | None":
        """Find which absorbing state is reached at the given exit time.

        Parameters
        ----------
        t_exit : float
            Exit time.
        excluded_states : set[int], optional
            Absorbing states (full-matrix numbering) whose probability is zeroed
            before the draw.

        Returns
        -------
        int or None
            Index of the absorbing state selected (matching the original
            numbering of the full matrix M_abs), or None when no exit has a
            positive finite weight: every exit is excluded, or the flux at
            ``t_exit`` is zero.
        """
        n_transient = len(self.M_abs_reduced) - 1
        if self._occupation is not None:
            # MFPT: p_j proportional to sum_i tau_i k_(i->j), the exact absorption
            # probabilities; exp(-Mt) is unreliable on the stiff chains that use it
            p_absorbing = np.abs(self.M_abs[n_transient:, :n_transient]) @ (
                self._occupation
            )
        else:
            # Compute full probability vector
            # initial vector
            p0 = np.zeros(len(self.M_abs))
            p0[0] = 1  # always at state 0 when entering the basin

            # compute P = ext(-Mt)p0
            p = solve_master_equation(self.M_abs, t_exit, p0)

            # Exit given T = t_exit: the flux into each absorbing state at
            # t_exit, sum_i k_(i->j) p_i(t_exit). The probability already
            # absorbed by t_exit (p[n_transient:]) also counts earlier exits.
            p_transient = np.maximum(np.real(p[:n_transient]), 0.0)
            # Only the shares matter. Scaling by the largest keeps a tiny rate
            # times a tiny probability from rounding to zero.
            largest = np.max(p_transient)
            if largest > 0:
                p_transient = p_transient / largest
            p_absorbing = np.abs(self.M_abs[n_transient:, :n_transient]) @ p_transient
        if excluded_states:
            for j in excluded_states:
                if 0 <= j - n_transient < len(p_absorbing):
                    p_absorbing[j - n_transient] = 0.0
        total = np.sum(p_absorbing)
        if not (np.isfinite(total) and total > 0):
            return None
        # asjust so sum gives 1
        p_absorbing = p_absorbing / total

        # choose exit state: the first bin whose cumulative share is above r2,
        # so an exit with no share is never drawn, even for r2 = 0
        p_absorbing_cumul = np.cumsum(p_absorbing)
        r2 = self.rng.random()
        state_exit = min(
            np.searchsorted(p_absorbing_cumul, r2, side="right"),
            np.flatnonzero(p_absorbing)[-1],
        )

        return state_exit + len(self.M_abs_reduced) - 1
