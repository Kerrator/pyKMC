"""Driver tests with array-valued LAMMPS and pARTn substitutes."""

from types import SimpleNamespace
import numpy as np
import pytest
from pykmc.engine.partn_step import run_steps


@pytest.mark.parametrize("stop", ["success", "cap", "nan", "mass", "worker_error"])
def test_step_driver_restores_coordinates(stop):
    """Move only mobile atoms and restore the starting state on every exit.

    Gap: the existing refinement retry test stubs the force loop. It cannot catch
    stale coordinates, a wrong mass scale, or accepting an exhausted attempt.
    """
    x0 = np.arange(9, dtype=float)
    x = x0.copy()
    arrays = dict(x=x, type=np.array([1, 2, 1], dtype=np.intc), f=np.ones(9))
    commands = []
    settings = {}
    snapshots = []

    def scatter(name, kind, width, data):
        x[:] = np.ctypeslib.as_array(data)

    def force_step(n, en, forces, types, pos, box, mask):
        snapshots.append(pos.copy())
        np.testing.assert_array_equal(mask[:, 0], [1, 1 if stop == "mass" else 0, 1])
        assert (n, en, forces.shape) == (3, 42.0, (3, 3))
        np.testing.assert_array_equal(
            box, [[9.0, 0.0, 0.0], [1.0, 8.0, 0.0], [3.0, 2.0, 7.0]]
        )
        if stop == "worker_error":
            raise ValueError("callback error")
        return (np.nan if stop == "nan" else 0.1) * mask, stop == "success" and len(
            snapshots
        ) == 2

    lmp = SimpleNamespace(
        get_natoms=lambda: 3,
        gather_atoms=lambda name, *_: arrays[name],
        has_id=lambda _, g: g == "g_frozen" and stop != "mass",
        gather=lambda *_: np.array([0, 2, 0], float),
        scatter_atoms=scatter,
        extract_box=lambda: (
            [0.0, 0.0, 0.0],
            [9.0, 8.0, 7.0],
            1.0,
            2.0,
            3.0,
            None,
            None,
        ),
        extract_global=lambda key: 0.001,
        numpy=SimpleNamespace(extract_atom=lambda key: np.array([0.0, 64.0, 30.0])),
        command=commands.append,
        get_thermo=lambda key: 42.0,
    )
    artn = SimpleNamespace(
        set=settings.__setitem__,
        fire_set=settings.__setitem__,
        next_displ=force_step,
        clean=lambda: commands.append("clean"),
    )
    comm = (
        SimpleNamespace(
            Get_size=lambda: 2, Get_rank=lambda: 0, bcast=lambda msg, root: msg
        )
        if stop == "worker_error"
        else None
    )
    if stop == "success":
        run_steps(lmp, artn, comm, 3)
        assert settings["dt_init"] == pytest.approx(0.001 / 4.83776865317143e-5 / 8)
        assert settings["nmin"] == 10 and settings["nevalf_max"] == 2
        assert commands[-3:] == ["run 0 post no", "run 1 pre no post no", "clean"]
        np.testing.assert_allclose(
            snapshots[1] - snapshots[0], np.repeat([[0.1], [0.0], [0.1]], 3, axis=1)
        )
    else:
        message = {
            "mass": "common mass",
            "cap": "terminal status",
            "nan": "invalid displacement",
            "worker_error": "session leader",
        }[stop]
        with pytest.raises((RuntimeError, ValueError), match=message):
            run_steps(lmp, artn, comm, 3)
    assert commands[-1] == "clean"
    np.testing.assert_array_equal(x, x0)
