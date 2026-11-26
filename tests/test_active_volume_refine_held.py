"""``partn_refine_AV`` holds the ``held_idx`` atoms while it relaxes the AV's minimum.

``E_init`` is taken on the active volume relaxed at the minimum. The saddle
keeps ``held_idx`` (the `[frozen_atoms]`) fixed, so the minimum's relaxation
holds them too, as it holds the buffer. No LAMMPS: the engine records the
commands it is sent.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pykmc.activevolume import active_volume as av

ATOM_MAP = np.array([5, 2, 9, 7, 3])  # full-system index of each AV atom
CONFIG = SimpleNamespace(
    lammps=SimpleNamespace(
        min_style="cg", minimize="1e-10 1e-12 100 1000", frz_min="1e-4 1e-6 10 100"
    ),
    activevolume=SimpleNamespace(rmov=3.0, ract=6.0, AV_debug=False),
)


class _Recorder:
    def __init__(self) -> None:
        self.commands: list[str] = []

    def command(self, cmd: str) -> None:
        self.commands.append(cmd)


@pytest.fixture
def refine(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run ``partn_refine_AV`` on a recording engine; return its commands."""
    monkeypatch.setattr(av, "partn_search_AV", lambda *a: (ATOM_MAP, np.array([1])))
    monkeypatch.setattr(av, "get_potential_energy", lambda engine: -1.0)
    monkeypatch.setattr(av, "set_positions", lambda engine, x: None)

    def _refine(held_idx: Any) -> list[str]:
        engine = _Recorder()
        positions = np.zeros((10, 3))
        av.partn_refine_AV(
            engine,
            CONFIG,
            5,
            positions,
            np.eye(3) * 10.0,
            ["Ni"] * 10,
            np.array([5]),
            np.zeros((1, 3)),
            held_idx=held_idx,
        )
        return engine.commands

    return _refine


def _minimum_relaxation(commands: list[str]) -> list[str]:
    """The commands up to and including the relaxation of the minimum."""
    end = commands.index(f"minimize {CONFIG.lammps.minimize}")
    return commands[: end + 2]


def test_the_minimum_relaxation_holds_the_held_atoms(refine: Any) -> None:
    """The held atoms in the AV (LAMMPS ids 3 and 4) are fixed while the minimum relaxes."""
    commands = refine(np.array([9, 7, 8]))  # 8 is not in the AV
    head = _minimum_relaxation(commands)
    assert head[:2] == ["group held id 3 4", "fix f_held held setforce 0.0 0.0 0.0"]
    assert head[-1] == "unfix f_held"
    # The pre-relaxation holds them with the rcut atom (id 1).
    assert "group core id 1 3 4" in commands


def test_without_held_atoms_the_commands_are_unchanged(refine: Any) -> None:
    """No held atoms in the AV: no hold, as before."""
    for held_idx in (None, np.array([8])):
        commands = refine(held_idx)
        assert not any("held" in c for c in commands)
        assert _minimum_relaxation(commands)[:2] == [
            "min_style cg",
            f"minimize {CONFIG.lammps.minimize}",
        ]
        assert "group core id 1" in commands
