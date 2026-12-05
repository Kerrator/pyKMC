"""Record of a cache-off run's refinements, for the cache benchmark (`[EventCache] record`).

For every refinement the run submits, :class:`EventCacheRecorder` keeps what
:meth:`EventCache.lookup <pykmc.event_cache.EventCache.lookup>` would have been
given before it and what :meth:`EventCache.store
<pykmc.event_cache.EventCache.store>` would have been given after it, and
writes one file per step to `RECORD_FOLDER`. ``scripts/event_cache_replay.py``
reads the record back (:func:`read_step`) and runs the cache over it for a grid
of `radius` and `position_tol`.

A step's file, ``step_<step>.npz`` (no pickled objects), holds:

- the run: ``n_atoms``, ``cell``, ``pbc``, ``rcut``, ``saddle_disp_thr``,
  ``config`` (the `[EventCache]` section as JSON) and ``radius``, the record's
  own: the largest radius the cell allows (:func:`cell_limit`), or `rcut`
  if that is larger;
- per move atom refined in the step (``sphere_atoms``), the atoms within
  ``radius`` of it at the step's minimum, as :meth:`EventCache.sphere` takes
  them: full-system indices, minimum-image positions relative to the move
  atom, their lengths and species (``sphere_*``; atom ``i`` has rows
  ``sphere_start[i]`` to ``sphere_start[i + 1]``), and ``sphere_finite``;
- per refinement, in the order the run submitted them: the move atom, the
  reference row, the copy, the row's barrier, the rcut atoms with their final
  displacements and the copy's saddle displacements (``saddle_guess``), as
  `lookup` takes them; then the refined barrier (NaN when the refinement
  failed), whether `store` would have been called (``stored``: the refinement
  converged within `refined_energy_thr`), and the atoms the refined saddle
  displaces by more than `saddle_disp_thr`, with those displacements
  (``saddle_*``);
- ``purged``: the reference rows purged after the step's reconstruction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from .config import EventCacheConfig
from .event_cache import RCUT_SLACK, _finite
from .utils.geometry import minimum_image

RECORD_FOLDER = "event_cache_record"
# The record reaches this far (A) short of half the narrowest periodic width:
# `EventCache` refuses a radius of half that width or more.
CELL_SLACK = 1e-6
# Per-refinement arrays of a step file, and the ragged ones with their starts
_ROWS = ("atom", "reference", "copy", "reference_barrier", "refined_barrier", "stored")
_RAGGED = {
    "neighbors": ("neighbors", "final_displacements", "saddle_guess"),
    "saddle": ("saddle_atoms", "saddle_displacements"),
}


def cell_limit(cell: np.ndarray, pbc: np.ndarray) -> float:
    """Return the largest cache radius the cell allows, A (inf with no periodic axis).

    `EventCache` refuses a radius of half the cell width or more along a
    periodic axis; this is `CELL_SLACK` below half the narrowest one.
    """
    cell = np.asarray(cell, dtype=float)
    pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))
    volume = abs(np.linalg.det(cell))
    widths = [
        volume / np.linalg.norm(np.cross(cell[(axis + 1) % 3], cell[(axis + 2) % 3]))
        for axis in range(3)
        if pbc[axis]
    ]
    return min(widths) / 2 - CELL_SLACK if widths else np.inf


def _starts(parts: list[np.ndarray]) -> np.ndarray:
    """Return the row where each part starts in their concatenation, and the end."""
    return np.concatenate([[0], np.cumsum([len(part) for part in parts])]).astype(int)


def _joined(parts: list[np.ndarray], empty: np.ndarray) -> np.ndarray:
    """Concatenate `parts`, or return `empty` when there are none."""
    return np.concatenate(parts) if parts else empty


class EventCacheRecorder:
    """Keep the refinements of a step and write them at its end.

    Parameters
    ----------
    config : EventCacheConfig
        The `[EventCache]` settings, written with the record.
    saddle_disp_thr : float
        `[Reconstruction] saddle_disp_thr`, as for `EventCache`.
    cell : np.ndarray
        The simulation cell, (3, 3).
    pbc : np.ndarray
        Periodicity per axis.
    rcut : float
        `[AtomicEnvironment] rcut`.
    n_atoms : int
        Atoms in the system.
    folder : str or Path
        Where the step files go.

    """

    def __init__(
        self,
        config: EventCacheConfig,
        saddle_disp_thr: float,
        cell: np.ndarray,
        pbc: np.ndarray,
        rcut: float,
        n_atoms: int,
        folder: str | Path = RECORD_FOLDER,
    ) -> None:
        self.config = config.model_dump_json()
        self.saddle_disp_thr = float(saddle_disp_thr)
        self.cell = np.asarray(cell, dtype=float)
        self.pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,)).copy()
        self.rcut = float(rcut)
        self.n_atoms = int(n_atoms)
        # Holds the atoms `EventCache.sphere` holds for any radius the cell allows
        self.radius = max(cell_limit(self.cell, self.pbc), self.rcut + RCUT_SLACK)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._spheres: dict[int, tuple] = {}
        self._rows: list[dict] = []
        self._purged: list[int] = []

    def _sphere(self, positions: np.ndarray, types: np.ndarray, atom: int) -> tuple:
        """Return the atoms within the record's radius of `atom`, as `EventCache.sphere` does."""
        species = np.asarray(types)
        empty = (np.empty(0, dtype=int), np.empty((0, 3)), np.empty(0), species[:0])
        if not _finite(positions):
            return (*empty, False)
        relative, distances = minimum_image(
            positions - positions[atom], self.cell, self.pbc
        )
        if not _finite(relative, distances):
            return (*empty, False)
        inside = np.flatnonzero(distances < self.radius)
        return inside, relative[inside], distances[inside], species[inside], True

    def lookup(
        self,
        atom: int,
        positions: np.ndarray,
        types: np.ndarray,
        reference: int,
        copy: Optional[int],
        barrier: float,
        neighbors: np.ndarray,
        final_displacements: np.ndarray,
        saddle_displacements: np.ndarray,
    ) -> int:
        """Keep what `EventCache.lookup` would be given; return the refinement's number.

        Parameters
        ----------
        atom : int
            The move atom.
        positions, types : np.ndarray
            The system at the step's minimum: the move atom's sphere is taken
            from them once per step.
        reference, copy, barrier, neighbors, final_displacements, saddle_displacements
            As `EventCache.lookup` takes them.

        """
        if atom not in self._spheres:
            self._spheres[atom] = self._sphere(positions, types, atom)
        self._rows.append(
            {
                "atom": int(atom),
                "reference": int(reference),
                "copy": -1 if copy is None else int(copy),
                "reference_barrier": float(barrier),
                "neighbors": np.asarray(neighbors, dtype=int).copy(),
                "final_displacements": np.asarray(final_displacements, float).copy(),
                "saddle_guess": np.asarray(saddle_displacements, float).copy(),
                "refined_barrier": np.nan,
                "stored": False,
                "saddle_atoms": np.empty(0, dtype=int),
                "saddle_displacements": np.empty((0, 3)),
            }
        )
        return len(self._rows) - 1

    def result(
        self,
        number: int,
        barrier: float,
        stored: bool,
        saddle_displacements: Optional[np.ndarray],
    ) -> None:
        """Keep a converged refinement: its barrier, and what `EventCache.store` would be given.

        Parameters
        ----------
        number : int
            The refinement's number (:meth:`lookup`).
        barrier : float
            The refined barrier, eV, before the `refined_energy_thr` check.
        stored : bool
            Whether the run would store it in the cache.
        saddle_displacements : Optional[np.ndarray]
            With `stored`: the full-system displacement from the minimum to the
            refined saddle, (n_atoms, 3). Only the rows that `store` reads are
            kept: those longer than `saddle_disp_thr`, or not finite.

        """
        row = self._rows[number]
        row["refined_barrier"] = float(barrier)
        row["stored"] = bool(stored)
        if stored and saddle_displacements is not None:
            lengths = np.linalg.norm(saddle_displacements, axis=1)
            moved = np.flatnonzero(~(lengths <= self.saddle_disp_thr))
            row["saddle_atoms"] = moved
            row["saddle_displacements"] = np.asarray(saddle_displacements)[moved].copy()

    def purge(self, references: set[int] | list[int]) -> None:
        """Keep the reference rows purged in this step, after its refinements."""
        self._purged.extend(int(reference) for reference in references)

    def write(self, step: int) -> None:
        """Write the step's file and start an empty step."""
        atoms = sorted(self._spheres)
        spheres = [self._spheres[atom] for atom in atoms]
        rows = self._rows
        arrays: dict[str, np.ndarray] = {
            "step": np.array(step),
            "n_atoms": np.array(self.n_atoms),
            "cell": self.cell,
            "pbc": self.pbc,
            "rcut": np.array(self.rcut),
            "saddle_disp_thr": np.array(self.saddle_disp_thr),
            "radius": np.array(self.radius),
            "config": np.array(self.config),
            "sphere_atoms": np.array(atoms, dtype=int),
            "sphere_finite": np.array([s[4] for s in spheres], dtype=bool),
            "sphere_start": _starts([s[0] for s in spheres]),
            "sphere_indices": _joined([s[0] for s in spheres], np.empty(0, int)),
            "sphere_positions": _joined([s[1] for s in spheres], np.empty((0, 3))),
            "sphere_distances": _joined([s[2] for s in spheres], np.empty(0)),
            "sphere_species": _joined([s[3] for s in spheres], np.empty(0, str)),
            "purged": np.array(self._purged, dtype=int),
        }
        for key in _ROWS:
            arrays[key] = np.array([row[key] for row in rows])
        for start, keys in _RAGGED.items():
            arrays[f"{start}_start"] = _starts([row[keys[0]] for row in rows])
            for key in keys:
                shape = (0, 3) if key.endswith(("displacements", "guess")) else (0,)
                empty = np.empty(shape, dtype=int if len(shape) == 1 else float)
                arrays[key] = _joined([row[key] for row in rows], empty)
        np.savez_compressed(self.folder / f"step_{step:06d}.npz", **arrays)
        self._spheres, self._rows, self._purged = {}, [], []


def read_step(path: str | Path) -> dict:
    """Read one step file back.

    Returns the run's values under their names (``config`` as a dict),
    ``spheres`` (per move atom: indices, positions, distances, species and
    whether finite), ``refinements`` (one dict per refinement, in run order,
    with the keys :meth:`EventCacheRecorder.lookup` and
    :meth:`EventCacheRecorder.result` keep; ``copy`` None when it was) and
    ``purged``.
    """
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    starts = arrays["sphere_start"]
    spheres = {
        int(atom): tuple(
            arrays[f"sphere_{key}"][starts[i] : starts[i + 1]]
            for key in ("indices", "positions", "distances", "species")
        )
        + (bool(arrays["sphere_finite"][i]),)
        for i, atom in enumerate(arrays["sphere_atoms"])
    }
    refinements = []
    for i in range(len(arrays["atom"])):
        row = {key: arrays[key][i].item() for key in _ROWS}
        row["copy"] = None if row["copy"] < 0 else row["copy"]
        for start, keys in _RAGGED.items():
            first, last = arrays[f"{start}_start"][i : i + 2]
            row.update({key: arrays[key][first:last] for key in keys})
        refinements.append(row)
    return {
        "step": int(arrays["step"]),
        "n_atoms": int(arrays["n_atoms"]),
        "cell": arrays["cell"],
        "pbc": arrays["pbc"],
        "rcut": float(arrays["rcut"]),
        "saddle_disp_thr": float(arrays["saddle_disp_thr"]),
        "radius": float(arrays["radius"]),
        "config": json.loads(str(arrays["config"])),
        "spheres": spheres,
        "refinements": refinements,
        "purged": arrays["purged"],
    }
