"""Record of a cache-off run's refinements, for the cache benchmark (`[EventCache] record`).

For every refinement the run submits, :class:`EventCacheRecorder` keeps what
:meth:`EventCache.lookup <pykmc.event_cache.EventCache.lookup>` would have been
given before it and what :meth:`EventCache.store
<pykmc.event_cache.EventCache.store>` would have been given after it, and
writes one file per step to `RECORD_FOLDER`. ``scripts/event_cache_replay.py``
reads the record back (:func:`read_step`) and runs the cache over it for a grid
of `radius` and `position_tol`: it takes each site's atoms from the step's
positions with :meth:`EventCache.sphere <pykmc.event_cache.EventCache.sphere>`,
as a cache-on run would, so the record holds every atom any radius, centre or
cell can need.

A step's file, ``step_<step>.npz`` (no pickled objects), holds:

- the run: ``cell``, ``pbc``, ``rcut``, ``saddle_disp_thr`` and ``config``
  (the `[EventCache]` section as JSON);
- ``positions`` and ``types``: the system at the step's minimum, from which
  every refinement of the step started (empty when none ran);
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

RECORD_FOLDER = "event_cache_record"
# Per-refinement arrays of a step file, and the ragged ones with their starts
_ROWS = ("atom", "reference", "copy", "reference_barrier", "refined_barrier", "stored")
_RAGGED = {
    "neighbors": ("neighbors", "final_displacements", "saddle_guess"),
    "saddle": ("saddle_atoms", "saddle_displacements"),
}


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
    folder : str or Path
        Where the step files go.

    Raises
    ------
    FileExistsError
        If `folder` holds step files already: a replay would mix two runs.

    """

    def __init__(
        self,
        config: EventCacheConfig,
        saddle_disp_thr: float,
        cell: np.ndarray,
        pbc: np.ndarray,
        rcut: float,
        folder: str | Path = RECORD_FOLDER,
    ) -> None:
        self.config = config.model_dump_json()
        self.saddle_disp_thr = float(saddle_disp_thr)
        self.cell = np.asarray(cell, dtype=float)
        self.pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,)).copy()
        self.rcut = float(rcut)
        self.folder = Path(folder)
        if any(self.folder.glob("step_*.npz")):
            raise FileExistsError(
                f"[EventCache] record: {self.folder} holds a record already; move it "
                "away first (after a restart, replay the two parts apart)"
            )
        self.folder.mkdir(parents=True, exist_ok=True)
        self._positions: Optional[np.ndarray] = None
        self._types: Optional[np.ndarray] = None
        self._rows: list[dict] = []
        self._purged: list[int] = []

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
            The system at the step's minimum, kept once per step: the cache
            takes the site's atoms from them (`EventCache.sphere`).
        reference, copy, barrier, neighbors, final_displacements, saddle_displacements
            As `EventCache.lookup` takes them.

        """
        if self._positions is None:
            self._positions = np.array(positions, dtype=float)
            self._types = np.asarray(types).copy()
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
        """Write the step's file and start an empty step.

        The file appears under its name only once complete.
        """
        rows = self._rows
        positions = np.empty((0, 3)) if self._positions is None else self._positions
        types = np.empty(0, str) if self._types is None else self._types
        arrays: dict[str, np.ndarray] = {
            "step": np.array(step),
            "cell": self.cell,
            "pbc": self.pbc,
            "rcut": np.array(self.rcut),
            "saddle_disp_thr": np.array(self.saddle_disp_thr),
            "config": np.array(self.config),
            "positions": positions,
            "types": types,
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
        name = f"step_{step:06d}.npz"
        partial = self.folder / f".{name}"
        np.savez_compressed(partial, **arrays)
        partial.replace(self.folder / name)
        self._positions, self._types, self._rows, self._purged = None, None, [], []


def read_step(path: str | Path) -> dict:
    """Read one step file back.

    Returns the run's values under their names (``config`` as a dict), the
    step's ``positions`` and ``types``, ``refinements`` (one dict per
    refinement, in run order, with the keys :meth:`EventCacheRecorder.lookup`
    and :meth:`EventCacheRecorder.result` keep; ``copy`` None when it was) and
    ``purged``.
    """
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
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
        "cell": arrays["cell"],
        "pbc": arrays["pbc"],
        "rcut": float(arrays["rcut"]),
        "saddle_disp_thr": float(arrays["saddle_disp_thr"]),
        "config": json.loads(str(arrays["config"])),
        "positions": arrays["positions"],
        "types": arrays["types"],
        "refinements": refinements,
        "purged": arrays["purged"],
    }
