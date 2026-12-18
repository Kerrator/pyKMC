"""Optional per-step hooks of the KMC loop.

The loop in :mod:`pykmc.kmc` calls these points on one :class:`HookChain`. With
no hooks every call is a no-op and returns the value that leaves the loop
unchanged, so a run without an experimental feature takes exactly the path it
took before these points existed. A feature implements :class:`StepHooks` in
its own module, and :mod:`pykmc.experimental` imports it only when its
``[Experimental]`` key is true.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .kmc import KMC


class StepHooks:
    """Points a feature may override. Each default leaves the step unchanged."""

    def attach(self, kmc: KMC) -> None:
        """Bind the KMC object whose state the hooks read."""
        self.kmc = kmc

    def setup(self) -> None:
        """Build state that needs the cell, once, before the first step."""

    def before_selection(self, total_time: float) -> None:
        """See the clock (s) before the step's event is selected."""
        del total_time

    def select(self, active_table: Any) -> Optional[tuple]:
        """Select and reconstruct the step's event, or return None to leave it to the loop.

        A returned tuple has the shape of :meth:`pykmc.kmc.KMC.reconstruction`.
        """
        del active_table
        return None

    def stopped(self) -> bool:
        """Return whether the run must end before the clock advances."""
        return False

    def purge(self, removed_refs: set[int]) -> None:
        """Forget state tied to reference events removed this step."""
        del removed_refs

    def basin_detection_allowed(self) -> bool:
        """Return whether the selected event may trigger basin detection."""
        return True

    def basin_step(
        self,
        step: int,
        total_time: float,
        delta_t: float,
        selected: tuple,
        triggered: bool,
    ) -> Optional[float]:
        """Handle the step's basin move, returning its increment (ps), or None.

        None leaves the step to the loop's own basin and ordinary paths.
        """
        del step, total_time, delta_t, selected, triggered
        return None

    def basin_observed(self, step: int, row: Any, result_reconstruction: Any) -> None:
        """See a triggered basin before the loop explores it."""
        del step, row, result_reconstruction

    def basin_built(self, basin: Any, row: Any) -> None:
        """Adjust the loop's basin explorer before it runs."""
        del basin, row

    def basin_executed(self, basin: Any, step: int, result: Any) -> None:
        """See the loop's basin explorer after it ran."""
        del basin, step, result

    def basin_saved(self, basin: Any, step: int) -> None:
        """Write extra basin records beside the loop's connectivity table."""
        del basin, step


class HookChain(StepHooks):
    """Call each hook in order. The first non-default answer wins."""

    def __init__(self, hooks: list[StepHooks]) -> None:
        self.hooks = list(hooks)

    def __bool__(self) -> bool:
        """Return whether any hook is installed."""
        return bool(self.hooks)

    def attach(self, kmc: KMC) -> None:
        """Bind every hook to `kmc`."""
        for hook in self.hooks:
            hook.attach(kmc)

    def setup(self) -> None:
        """Run every hook's setup."""
        for hook in self.hooks:
            hook.setup()

    def before_selection(self, total_time: float) -> None:
        """Pass the clock to every hook."""
        for hook in self.hooks:
            hook.before_selection(total_time)

    def select(self, active_table: Any) -> Optional[tuple]:
        """Return the first hook's selection, or None."""
        for hook in self.hooks:
            picked = hook.select(active_table)
            if picked is not None:
                return picked
        return None

    def stopped(self) -> bool:
        """Return whether any hook ends the run."""
        return any(hook.stopped() for hook in self.hooks)

    def purge(self, removed_refs: set[int]) -> None:
        """Pass the removed references to every hook."""
        for hook in self.hooks:
            hook.purge(removed_refs)

    def basin_detection_allowed(self) -> bool:
        """Return whether every hook allows basin detection."""
        return all(hook.basin_detection_allowed() for hook in self.hooks)

    def basin_step(
        self,
        step: int,
        total_time: float,
        delta_t: float,
        selected: tuple,
        triggered: bool,
    ) -> Optional[float]:
        """Return the first hook's basin increment, or None."""
        for hook in self.hooks:
            handled = hook.basin_step(step, total_time, delta_t, selected, triggered)
            if handled is not None:
                return handled
        return None

    def basin_observed(self, step: int, row: Any, result_reconstruction: Any) -> None:
        """Show the triggered basin to every hook."""
        for hook in self.hooks:
            hook.basin_observed(step, row, result_reconstruction)

    def basin_built(self, basin: Any, row: Any) -> None:
        """Let every hook adjust the explorer."""
        for hook in self.hooks:
            hook.basin_built(basin, row)

    def basin_executed(self, basin: Any, step: int, result: Any) -> None:
        """Show the executed explorer to every hook."""
        for hook in self.hooks:
            hook.basin_executed(basin, step, result)

    def basin_saved(self, basin: Any, step: int) -> None:
        """Let every hook write its basin records."""
        for hook in self.hooks:
            hook.basin_saved(basin, step)
