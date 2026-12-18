"""Opt-in absorbing frontier for a live basin that has not closed.

``one_event_truncate_cap`` is off by default. While it is off, a chain that
passes ``max_states`` dissolves through :func:`past_ceiling`, as before. While
it is on, a live basin that has explored that many states with the frontier
still open builds each open frontier state and folds it: a return to an
explored state stays an internal transition, duplicate geometries share one
exit, and a new geometry is an absorbing exit. The chain is then drawn once
and is not cached. The cap has to be below ``max_states``: the ceiling
dissolves the next transient state, and a cap that is not smaller never
gets there.
"""

from __future__ import annotations

from typing import Literal

from pykmc.basins.closed_export import past_ceiling

UNCACHEABLE = "truncated basin is live-only and is not cached"
OpenStep = Literal["continue", "truncate", "dissolve"]
OpenEnd = Literal["closed", "truncated", "dissolved"]


def chain_is_cacheable(provenance: dict) -> bool:
    """Return whether a chain may be written and stored.

    Missing ``cacheable`` is cacheable. A truncated basin sets it false.

    Parameters
    ----------
    provenance : dict
        The entry's provenance.

    Returns
    -------
    bool
        False only when provenance records ``cacheable`` as false.

    """
    return provenance.get("cacheable", True) is not False


def step_open_chain(  # noqa: PLR0913 (the counters, the ceiling and the cap)
    *,
    n_explored: int,
    n_transient: int,
    frontier_open: bool,
    ceiling: int | None,
    cap: int | None,
    built_new: bool,
) -> OpenStep:
    """Return what one step of an open chain does.

    Called twice, in this order, which :func:`open_frontier_outcome` repeats.
    Before a state is built (``built_new`` false): a set ``cap`` truncates
    once ``n_explored`` reaches it while the frontier is open. After a new
    transient state has been built (``built_new`` true): that state dissolves
    the basin when it passes ``ceiling``. ``cap`` None never truncates, so
    the dissolve branch is :func:`past_ceiling`.

    Parameters
    ----------
    n_explored : int
        Transient states already expanded.
    n_transient : int
        Transient states if the one just built is kept.
    frontier_open : bool
        Whether a state is still unexpanded.
    ceiling : int or None
        ``max_states`` when the displacement exit is on, else None.
    cap : int or None
        ``one_event_truncate_cap``. None leaves the ceiling in place.
    built_new : bool
        True after a new transient state was added, before it is expanded.

    Returns
    -------
    str
        ``continue``, ``truncate`` or ``dissolve``.

    """
    if built_new and past_ceiling(n_transient, ceiling):
        return "dissolve"
    if (
        cap is not None
        and frontier_open
        and not built_new
        and int(n_explored) >= int(cap)
    ):
        return "truncate"
    return "continue"


def open_frontier_outcome(
    n_states: int, ceiling: int | None, cap: int | None
) -> OpenEnd:
    """Return how a never-closing chain of ``n_states`` transient states ends.

    The entry is already built. Each later state is built, then expanded.
    The frontier stays open until every state has been expanded. ``cap`` None
    dissolves on the transient that passes ``ceiling``. A cap absorbs the
    frontier once that many states have been expanded, which is before the
    ceiling when the cap is smaller. A chain that runs out of states at the
    cap has closed, and is not truncated.

    Parameters
    ----------
    n_states : int
        Transient states the chain would hold if it were fully expanded.
    ceiling : int or None
        ``max_states``. None is no ceiling.
    cap : int or None
        ``one_event_truncate_cap``. None never truncates.

    Returns
    -------
    str
        ``closed``, ``truncated`` or ``dissolved``.

    """
    if n_states < 1:
        raise ValueError(f"n_states {n_states} is below 1")
    explored = 0
    transient = 1
    while explored < n_states:
        action = step_open_chain(
            n_explored=explored,
            n_transient=transient,
            frontier_open=True,
            ceiling=ceiling,
            cap=cap,
            built_new=False,
        )
        if action == "truncate":
            return "truncated"
        if action == "dissolve":
            return "dissolved"
        if explored > 0:
            transient += 1
            built = step_open_chain(
                n_explored=explored,
                n_transient=transient,
                frontier_open=True,
                ceiling=ceiling,
                cap=cap,
                built_new=True,
            )
            if built == "dissolve":
                return "dissolved"
        explored += 1
    return "closed"
