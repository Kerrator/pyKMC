"""Regression test for the end-of-step ordering in ``KMC.run``.

The step-output log reads the executed event's row from the active table
(``active_table.table.loc[idx_selected_event]``). Pruning the table for
recycling must therefore happen AFTER that read: with no recycler attached
(``recycle = False``, the default) ``prune_for_recycling`` clears the whole
table, and with a recycler attached the executed row is always dropped, so a
prune placed before the log raises ``KeyError`` on the first executed step.

The test drives one real ``KMC.run`` step with the engine-, search- and
refinement-stages stubbed out, and asserts the step line was written from the
still-live row and that the prune still ran afterwards.
"""

from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

import pykmc.kmc as kmc_module
from pykmc.kmc import KMC
from pykmc.result import Err, ErrorInfo, ErrorType, EventRefinementOutput

from .conftest import make_rate_constant


class _FakeManager:
    """Engine-pool stand-in exposing the calls ``KMC.run`` makes."""

    def initialize_sessions(self, config: Any, system: Any) -> None:
        """Pretend to boot the session pool."""

    def use_local(self) -> None:
        """Pretend to switch engines to local mode."""

    def use_global(self) -> None:
        """Pretend to switch engines to global mode."""

    def set_all_positions(self, positions: Optional[np.ndarray] = None) -> None:
        """Pretend to broadcast positions to the engines."""

    def broadcast(self, *args: Any, **kwargs: Any) -> None:
        """Pretend to broadcast a call to the engines."""

    def close_all(self) -> None:
        """Pretend to shut the pool down."""


class _RecordingLoggers:
    """No-op logger that records the step-output line arguments.

    ``KMC.run`` evaluates ``active_table.table.loc[idx_selected_event]``
    while building the arguments for ``table_line_info_kmc`` — the exact
    expression that raises ``KeyError`` if the table was pruned too early —
    so recording the received values proves the row was still live.
    """

    def __init__(self) -> None:
        self.step_lines: list[dict[str, Any]] = []

    def info(self, *args: Any, **kwargs: Any) -> None:
        """Swallow info messages."""

    def debug(self, *args: Any, **kwargs: Any) -> None:
        """Swallow debug messages."""

    def error(self, *args: Any, **kwargs: Any) -> None:
        """Swallow error messages."""

    def events_file_step_first_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow events-file header lines."""

    def events_applicable_info_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow events-file applicable-event lines."""

    def events_basin_info_line(self, *args: Any, **kwargs: Any) -> None:
        """Swallow events-file basin lines."""

    def table_line_info_kmc(
        self,
        name: str,
        step: int,
        delta_t: float,
        total_time: float,
        total_energy: Any,
        energy_barrier: Any,
        num_reference_event: Any,
        k_event: Any,
        k_tot: Any,
        disp_max: float,
        disp_tot: float,
        n_moved: int,
        step_wall_time: float,
    ) -> None:
        """Record the step line exactly as ``KMC.run`` evaluated it."""
        self.step_lines.append(
            {
                "step": step,
                "num_reference_event": num_reference_event,
                "energy_barrier": energy_barrier,
                "k": k_event,
            }
        )


class _FakeOkResult:
    """Minimal Ok-result wrapper matching the interface ``run`` uses."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def is_ok(self) -> bool:
        """Mirror the result protocol."""
        return True

    def ok_value(self) -> Any:
        """Return the wrapped reconstruction output."""
        return self._value


class _FakeEventSearch:
    """Event-search output with no successful searches: every search failed."""

    def __init__(self, atoms: Any = ()) -> None:
        self.results = [
            Err(ErrorInfo(type=ErrorType.EVENT_NOT_FOUND, message="fake search"))
            for _ in atoms
        ]

    def get_successes_results(self) -> list[Any]:
        """No new generic events this step."""
        return []


class _FakeRefinement:
    """Refinement output carrying one pre-built successful event."""

    def __init__(self, outputs: list[EventRefinementOutput]) -> None:
        self._outputs = outputs
        self.results: list[Any] = []
        self.n_run = 0

    def get_successes_results(self) -> list[EventRefinementOutput]:
        """Return the canned refined events."""
        return self._outputs


def _stubbed_kmc(
    config: Any,
    fixtures: tuple[Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    n_steps: int,
) -> tuple[KMC, int, np.ndarray]:
    """Return a KMC whose engine, searches, refinements and output are stubbed."""
    system, reference_table, visited = fixtures
    config.control.n_steps = n_steps
    config.control.basin = False
    config.control.recycle = False
    sim = KMC(config)
    sim.system = system
    sim.manager = _FakeManager()
    sim.loggers = _RecordingLoggers()
    sim.rate_constant = make_rate_constant(config)
    sim.reference_table = reference_table
    sim.visited_environments = visited
    # The fake table predates the idx_ref and k_pref columns add_events reads.
    reference = reference_table.table
    reference["idx_ref"] = reference.index
    reference["k_pref"] = config.rateconstant.k0
    ref_idx = int(reference.index[0])
    positions = np.array(system.positions, copy=True)
    refined_event = EventRefinementOutput(
        central_atom_index=0,
        saddle_positions=positions.copy(),
        E_saddle=1.0,
        min2_positions=positions.copy(),
        dE_forward=0.5,
        num_reference_event=ref_idx,
        refined="T",
    )
    monkeypatch.setattr(sim, "minimize_system", lambda: None)
    monkeypatch.setattr(
        sim, "execute_event_searches", lambda atoms: _FakeEventSearch(atoms)
    )
    monkeypatch.setattr(sim, "add_reference_events", lambda results: [])
    monkeypatch.setattr(
        sim,
        "execute_refinements",
        lambda subset, existing_pairs=None: _FakeRefinement([refined_event]),
    )
    monkeypatch.setattr(sim, "_save", lambda: None)
    monkeypatch.setattr(sim, "_append_snapshot_to_trajectory", lambda: None)
    monkeypatch.setattr(sim, "_save_restart_file", lambda *args: None)
    monkeypatch.setattr(sim, "_close", lambda *_: None)
    monkeypatch.setattr(
        kmc_module,
        "info_active_events",
        lambda *args, **kwargs: SimpleNamespace(
            output_msg=lambda selected: (selected, "")
        ),
    )
    return sim, ref_idx, positions


def test_step_log_reads_executed_row_before_prune(
    config_Cu: Any,
    system_Cu: Any,
    reference_table_Cu_fake: Any,
    visited_environments_Cu: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """One executed step must log the event's row, then prune the table."""
    sim, ref_idx, positions = _stubbed_kmc(
        config_Cu,
        (system_Cu, reference_table_Cu_fake, visited_environments_Cu),
        monkeypatch,
        1,
    )
    reconstruction_output = SimpleNamespace(
        min2_positions=positions.copy(), min2_etot=-1.0
    )
    monkeypatch.setattr(
        sim,
        "reconstruction",
        lambda table: (_FakeOkResult(reconstruction_output), 1.0, 1.0, 0, [], []),
    )
    monkeypatch.chdir(tmp_path)
    sim.run()

    # The step line was written from the still-live executed row.
    assert len(sim.loggers.step_lines) == 1
    line = sim.loggers.step_lines[0]
    assert line["num_reference_event"] == ref_idx
    assert line["energy_barrier"] == pytest.approx(0.5)

    # The prune still ran after the log: with no recycler attached the
    # persistent active table is cleared for the next step.
    assert len(sim.active_table.table) == 0


def test_a_refused_step_writes_no_restart_file(
    config_Cu: Any,
    system_Cu: Any,
    reference_table_Cu_fake: Any,
    visited_environments_Cu: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """A step a hook refuses ends the run without a restart file naming it complete.

    Gap: smoke never refuses a step. The refused step's number was saved as
    the last completed step, and a restart would have skipped it.
    """
    from pykmc.step_hooks import HookChain, StepHooks

    sim, _ref_idx, _positions = _stubbed_kmc(
        config_Cu,
        (system_Cu, reference_table_Cu_fake, visited_environments_Cu),
        monkeypatch,
        3,
    )

    class _Refusing(StepHooks):
        def select(self, active_table: Any) -> tuple:
            refusal = ErrorInfo(type=ErrorType.BASIN_NO_VIABLE_EXIT, message="no")
            return Err(refusal), 0.0, 0.0, 0, [], []

        def stopped(self) -> bool:
            return True

    sim.hooks = HookChain([_Refusing()])
    saved: list[tuple] = []
    errors: list[str] = []
    monkeypatch.setattr(sim, "_save_restart_file", lambda *args: saved.append(args))
    monkeypatch.setattr(
        sim.loggers, "error", lambda name, message: errors.append(message)
    )
    monkeypatch.chdir(tmp_path)
    sim.run()

    assert saved == []
    assert not sim.loggers.step_lines
    assert any("no restart file" in message for message in errors)
