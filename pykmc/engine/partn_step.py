"""Step pARTn with LAMMPS energies and forces in atom-ID order."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..search_rules import lammps_box

# Rydberg time in ps, AU_PS in pARTn's h_artn_units.f90.
_AU_PS = 4.83776865317143e-5


def _movable(lmp: Any, n: int) -> np.ndarray:
    """Use the same fixed atoms as the LAMMPS fix, including AV buffers."""
    mask = np.ones((n, 3), dtype=np.intc)
    for group in ("buffer", "g_frozen"):
        if lmp.has_id("group", group):
            lmp.command(f"compute nd_ids {group} property/atom id")
            try:
                ids = np.ctypeslib.as_array(lmp.gather("c_nd_ids", 1, 1))
                mask[ids > 0] = 0
            finally:
                lmp.command("uncompute nd_ids")
    return mask


def _fire(artn: Any, dt_ps: float, masses: np.ndarray) -> None:
    """Match the initial FIRE scale to one movable species in metal units."""
    if not masses.size or not np.isfinite(masses).all() or masses[0] <= 0:
        raise ValueError("next_displ needs movable atoms with positive masses")
    if not np.all(masses == masses[0]):
        raise ValueError("next_displ requires a common mass for movable atoms")
    # The internal FIRE uses a unit mass. It enters perpendicular relaxation
    # with five positive steps already counted, so a delay of five uses ten.
    artn.fire_set("dt_init", float(dt_ps / _AU_PS / np.sqrt(masses.mean())))
    for key, value in (
        ("alpha_init", 0.1),
        ("falpha", 0.99),
        ("f_inc", 1.1),
        ("f_dec", 0.5),
        ("dt_max_f", 10.0),
        ("nmin", 10),
    ):
        artn.fire_set(key, value)


def run_steps(lmp: Any, artn: Any, comm: Any, limit: int) -> None:
    """Drive one search or refinement and restore the input even after a failure.

    Only the session leader advances pARTn. All ranks share the same displacement
    and stop signal. Terminal calls also include pARTn errors, which the caller
    reads with get_error() before accepting a saddle or retrying.
    """
    if not all(
        callable(getattr(artn, key, None))
        for key in ("next_displ", "fire_set", "clean")
    ):
        raise RuntimeError("next_displ needs a compatible pypARTn wrapper and library")
    if limit < 2:
        raise ValueError("next_displ needs at least two force evaluations")
    parallel = comm is not None and comm.Get_size() > 1
    leader = not parallel or comm.Get_rank() == 0
    n = lmp.get_natoms()
    start = np.ctypeslib.as_array(lmp.gather_atoms("x", 1, 3)).copy()
    typ = np.ctypeslib.as_array(lmp.gather_atoms("type", 0, 1)).copy()
    box = lammps_box(*lmp.extract_box()[:5])
    mask = _movable(lmp, n)
    masses = lmp.numpy.extract_atom("mass")[typ][mask[:, 0] == 1]
    dt = lmp.extract_global("dt")
    # pARTn tests istep + 1 > nevalf_max. Leave the last call for its error.
    artn.set("nevalf_max", limit - 1)
    x = start
    try:
        for step in range(limit):
            lmp.scatter_atoms("x", 1, 3, np.ctypeslib.as_ctypes(x))
            lmp.command("run 1 pre no post no" if step else "run 0 post no")
            energy = lmp.get_thermo("pe")
            forces = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).reshape(n, 3)
            positions = np.ctypeslib.as_array(lmp.gather_atoms("x", 1, 3)).reshape(n, 3)
            dr, done, error = None, False, None
            if leader:
                try:
                    if not step:
                        _fire(artn, dt, masses)
                    dr, done = artn.next_displ(
                        n, energy, forces, typ, positions, box, mask
                    )
                    if not done and (dr.shape != (n, 3) or not np.isfinite(dr).all()):
                        raise ValueError("invalid displacement")
                except Exception as exc:
                    if not parallel:
                        raise
                    error = str(exc)
            if parallel:
                dr, done, error = comm.bcast((dr, done, error), root=0)
            if error is not None:
                raise RuntimeError(f"next_displ failed on the session leader: {error}")
            if done:
                return
            x = (positions + dr).ravel()
        raise RuntimeError(
            "next_displ did not return a terminal status at the force limit"
        )
    finally:
        try:
            if leader:
                artn.clean()
        finally:
            lmp.scatter_atoms("x", 1, 3, np.ctypeslib.as_ctypes(start))
