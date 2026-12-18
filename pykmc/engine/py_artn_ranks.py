"""Keep ARTn vectors in each rank's initial row order as atoms migrate.

Exchange participating rows with current LAMMPS owners at each evaluation.
Only rank zero assembles the final geometries.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from ase.cell import Cell
from mpi4py import MPI

from ..py_artn import (
    DrawOrder,
    NumpyVectorSpace,
    _draw_rows,
    _wrap_result_positions,
    py_artn_search,
)
from ..config import (
    search_pair_style,
    supports_neighbor_reuse,
    validate_dimer_eam_style,
    validate_dimer_neighbor_reuse,
)
from ..dimer import SearchStart, _wrap
from .dimer_forces import (
    ForceQuery,
    _NEIGHBOR_SKIN,
    _crop_selection,
    _interaction_bound,
    configure_neighbor_reuse,
)

if TYPE_CHECKING:
    from .lammps import LammpsEngine


class DistributedSpace(NumpyVectorSpace):
    """Reduce over worker ranks with fixed home rows sorted by full-system atom ID."""

    def __init__(
        self,
        comm: MPI.Intracomm,
        home: np.ndarray,
        mask: np.ndarray,
        start: np.ndarray,
        participants: np.ndarray | None = None,
    ) -> None:
        self.comm = comm
        self.home = np.sort(home)
        self.mask = mask
        self.start = start
        self.participants = mask if participants is None else participants
        # Split the directory from atom ID to home rank over the ranks. Every
        # rank has the worker request, but no rank gathers the owners or forces.
        size = comm.Get_size()
        rank = comm.Get_rank()
        outgoing = [self.home[self.home % size == r] for r in range(size)]
        self.registrations = comm.alltoall(outgoing)
        registered = np.concatenate(self.registrations)
        expected = np.flatnonzero(self.participants[rank::size]) * size + rank
        if not self.all_true(np.array_equal(np.sort(registered), expected)):
            raise ValueError("participating atoms must each have one initial owner")
        self.directory = np.full(len(mask[rank::size]), -1, dtype=int)
        for owner, ids in enumerate(self.registrations):
            self.directory[ids // size] = owner

    def owners(self, ids: np.ndarray) -> np.ndarray:
        """Return each atom's home rank, from the directory for other ranks' atoms."""
        comm = self.comm
        size = comm.Get_size()
        result = np.full(len(ids), comm.Get_rank(), dtype=int)
        unknown = ~np.isin(ids, self.home)
        if not self.all_true(not unknown.any()):
            selectors = [
                np.flatnonzero(unknown & (ids % size == r)) for r in range(size)
            ]
            requests = comm.alltoall([ids[selection] for selection in selectors])
            replies = comm.alltoall([self.directory[req // size] for req in requests])
            for selection, owner in zip(selectors, replies, strict=True):
                result[selection] = owner
        return result

    def atom_count(self, local: int) -> int:
        """Count all atoms, including frozen atoms absent from the local rows."""
        return len(self.mask)

    def count(self, local: int) -> int:
        """Sum a count over all ranks."""
        return self.comm.allreduce(local, op=MPI.SUM)

    def all_true(self, local: bool) -> bool:
        """Return whether a condition holds on every rank."""
        return self.comm.allreduce(bool(local), op=MPI.LAND)

    def dot(self, a: np.ndarray, b: np.ndarray) -> float:
        """Sum the local dot products of all ranks."""
        return self.comm.allreduce(float(np.vdot(a, b)), op=MPI.SUM)

    def max_abs(self, a: np.ndarray) -> float:
        """Return the largest component over all ranks.

        A rank with no rows takes part, and a non-finite value counts as infinite.
        """
        local = super().max_abs(a)
        return self.comm.allreduce(local if np.isfinite(local) else np.inf, op=MPI.MAX)

    def draw_orders(
        self, start: SearchStart, push_mode: str, radius: float
    ) -> tuple[DrawOrder, DrawOrder]:
        """Split the serial draw order, offset ties included, among the home ranks."""
        comm = self.comm
        size = comm.Get_size()
        orders = (
            _draw_rows(
                start._replace(positions=self.start, movable=self.mask),
                push_mode,
                radius,
            )
            if comm.Get_rank() == 0
            else (None, None)
        )

        def distribute(order: np.ndarray | None) -> DrawOrder:
            # Rank zero already has the input geometry. Send the integer draw
            # ordinals through the directory to the home rank of each atom.
            partitions = None
            if order is not None:
                ordinals = np.full(len(self.mask), -1, dtype=int)
                ordinals[order] = np.arange(len(order))
                partitions = [(ordinals[r::size], len(order)) for r in range(size)]
            shard, total = comm.scatter(partitions, root=0)
            requests = [
                np.column_stack((ids, shard[ids // size])) for ids in self.registrations
            ]
            mapped = np.concatenate(comm.alltoall(requests))
            drawn = mapped[mapped[:, 1] >= 0]
            drawn = drawn[np.argsort(drawn[:, 1])]
            return DrawOrder(
                np.searchsorted(self.home, drawn[:, 0]), drawn[:, 1], total
            )

        return distribute(orders[0]), distribute(orders[1])

    def collect_result(self, result: Any, cell: np.ndarray, pbc: np.ndarray) -> Any:
        """Assemble available geometries in pyKMC order on rank zero.

        Frozen rows retain wrapped starting positions and zero mode unless
        they participate in a replay. Other ranks return None.
        """
        names = [
            k
            for k in ("saddle_positions", "min1_positions", "min2_positions", "mode")
            if getattr(result, k, None) is not None
        ]
        if not names:
            return result if self.comm.Get_rank() == 0 else None
        parts = self.comm.gather(
            (self.home, [getattr(result, k) for k in names]), root=0
        )
        if parts is None:
            return None
        fields = {
            k: (
                np.zeros_like(self.start)
                if k == "mode"
                else _wrap_result_positions(self.start, cell, pbc)
            )
            for k in names
        }
        for ids, arrays in parts:
            for name, values in zip(names, arrays, strict=True):
                fields[name][ids] = values
        return result._replace(**fields)


class OwnedRows:
    """Send a row between its LAMMPS owner and its home rank only when they differ."""

    def __init__(self, space: DistributedSpace) -> None:
        self.space = space
        self.previous: np.ndarray | None = None

    def update(self, ids: np.ndarray) -> None:
        """Rebuild the routes when the atoms' owners or local order change."""
        space = self.space
        if space.all_true(
            self.previous is not None and np.array_equal(ids, self.previous)
        ):
            return
        self.previous = ids.copy()
        rank = space.comm.Get_rank()
        owner = space.owners(ids)
        self.engine_rows = [
            np.flatnonzero(owner == r) for r in range(space.comm.Get_size())
        ]
        self.remote = not space.all_true(bool(np.all(owner == rank)))
        # For each current engine rank, the home rows requested by that rank.
        requests = [ids[rows] for rows in self.engine_rows]
        if self.remote:
            own = requests[rank]
            requests[rank] = ids[:0]
            requests = space.comm.alltoall(requests)
            requests[rank] = own
        received = np.concatenate(requests)
        if not space.all_true(np.array_equal(np.sort(received), space.home)):
            raise RuntimeError("lost or duplicate movable atom after LAMMPS migration")
        self.home_rows = [np.searchsorted(space.home, req) for req in requests]

    def transfer(self, values: np.ndarray, *, to_home: bool) -> np.ndarray:
        """Copy per-atom rows from current owners to home ranks or vice versa."""
        rank = self.space.comm.Get_rank()
        src, dst = (
            (self.engine_rows, self.home_rows)
            if to_home
            else (self.home_rows, self.engine_rows)
        )
        out = np.empty((sum(map(len, dst)), *values.shape[1:]), dtype=values.dtype)
        out[dst[rank]] = values[src[rank]]
        if self.remote:
            chunks = [
                values[rows] if r != rank else values[:0] for r, rows in enumerate(src)
            ]
            for r, chunk in enumerate(self.space.comm.alltoall(chunks)):
                if r != rank:
                    out[dst[r]] = chunk
        return out


class RankForces:
    """Exchange participating rows between home ranks and LAMMPS owners.

    ``system_ids`` maps LAMMPS atom IDs minus one to full-system indices.
    Positions and forces use pyKMC axes in home order outside the engine.
    """

    def __init__(
        self,
        engine: LammpsEngine,
        system_ids: np.ndarray,
        space: DistributedSpace,
        start: SearchStart,
        reuse: bool,
    ) -> None:
        self.engine = engine
        if engine.lmp is None:
            raise ValueError("the force engine must be started")
        self.lmp = engine.lmp
        self.system_ids = system_ids
        self.space = space
        self.cell = start.cell
        self.pbc = start.pbc
        self.reuse = reuse
        self.previous = space.start[space.home]
        self.routes = OwnedRows(space)
        self.refresh()

    def refresh(self) -> None:
        """Read this rank's owned rows again, ghosts excluded, after each LAMMPS run."""
        lmp = self.lmp
        self.nlocal = lmp.extract_global("nlocal")
        ids = (
            self.system_ids[lmp.numpy.extract_atom("id")[: self.nlocal] - 1]
            if self.nlocal
            else self.system_ids[:0]
        )
        self.rows = np.flatnonzero(self.space.participants[ids])
        self.routes.update(ids[self.rows])

    def masses(self) -> np.ndarray:
        """Return masses in amu in home row order."""
        atoms = self.lmp.numpy
        types = (
            atoms.extract_atom("type")[self.rows]
            if len(self.rows)
            else np.empty(0, dtype=int)
        )
        return self.routes.transfer(
            np.asarray(atoms.extract_atom("mass"))[types], to_home=True
        )

    def values(self) -> tuple[float, np.ndarray]:
        """Return energy in eV and home-row forces in eV/Å in pyKMC axes."""
        engine = self.engine
        energy = float(self.lmp.get_thermo("pe"))
        local = engine._positions_from_lammps(
            self.lmp.numpy.extract_atom("f")[self.rows]
            if len(self.rows)
            else np.empty((0, 3))
        )
        # The serial force instance zeroes the frozen group's force with setforce.
        # A replay injection can give frozen atoms velocities, never a force.
        local[~self.space.mask[self.routes.previous]] = 0.0
        return energy, self.routes.transfer(local, to_home=True)

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Evaluate energy and forces at ``x`` through the current LAMMPS owners."""
        engine = self.engine
        delta = x - self.previous
        small = self.reuse and self.space.max_abs(delta) <= _NEIGHBOR_SKIN / 2
        if small and not self.pbc.all():
            fixed = x @ np.linalg.inv(self.cell)[:, ~self.pbc]
            small = self.space.all_true(bool(np.all((fixed >= 0) & (fixed < 1))))
        if small:
            local = self.routes.transfer(delta, to_home=False)
            if self.nlocal:
                velocity = self.lmp.numpy.extract_atom("v")
                velocity[: self.nlocal] = 0.0
                velocity[self.rows] = engine._positions_to_lammps(local)
            engine.command("run 1 pre no post no")
        else:
            target = self.routes.transfer(_wrap(x, self.cell, self.pbc), to_home=False)
            if len(self.rows):
                self.lmp.numpy.extract_atom("x")[self.rows] = (
                    engine._positions_to_lammps(target)
                )
            # A jump back to the saddle may cross more than one subdomain.
            # This command invokes LAMMPS's irregular atom migration.
            engine.command("displace_atoms all move 0 0 0 units box")
            engine.command("run 0 post no")
        self.previous = x.copy()
        self.refresh()
        return self.values()


def _force_instance(
    worker: LammpsEngine,
    resources: ExitStack,
    start: SearchStart,
    ids: np.ndarray,
    reuse: bool,
) -> LammpsEngine:
    """Start a force instance for the selected atoms and register its cleanup."""
    from .lammps import LammpsEngine

    name = "full" if len(ids) == len(start.positions) else "crop"
    engine = LammpsEngine(
        worker.config,
        worker.comm,
        engine_id=f"py_artn.{name}.{worker.engine_id}",
        search_instance=True,
    )
    resources.callback(engine.close)
    engine.start()
    engine.initialize_parameters()
    engine.initialize_system(
        start.types[ids],
        _wrap(start.positions[ids], start.cell, start.pbc),
        Cell(start.cell),
        start.pbc,
        species=sorted(set(start.types)),
    )
    if engine.lmp is None or int(engine.lmp.get_natoms()) != len(ids):
        raise ValueError("LAMMPS did not create every atom in the force instance")
    engine.initialize_potential()
    if reuse:
        configure_neighbor_reuse(engine)
    engine.command("run 0 post no")
    return engine


def _crop_query(
    worker: LammpsEngine,
    resources: ExitStack,
    full: RankForces,
    initial: tuple[float, np.ndarray],
    start: SearchStart,
) -> ForceQuery:
    """Use the full system permanently if the crop is unsafe or nonfinite."""
    space = full.space
    cutoff = _interaction_bound(full.engine, full.reuse)
    if cutoff is None:
        return full
    selection = _crop_selection(
        start.positions,
        start.movable,
        start.positions[start.central_atom],
        start.cell,
        start.pbc,
        cutoff,
    )
    if selection is None:
        return full
    kept, within_reach = selection
    cropped = RankForces(
        _force_instance(worker, resources, start, kept, full.reuse),
        kept,
        space,
        start,
        full.reuse,
    )
    offset = initial[0] - float(cropped.lmp.get_thermo("pe"))
    if not np.isfinite(offset):
        return full
    fell_back = False

    def crop_query(x: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal fell_back
        if not fell_back and space.all_true(within_reach(x)):
            e, f = cropped(x)
            if space.all_true(bool(np.isfinite(e) and np.isfinite(f).all())):
                return e + offset, f
        fell_back = True
        return full(x)

    return crop_query


def _full_system_vectors(
    options: dict[str, Any], mask: np.ndarray
) -> tuple[dict[str, list[np.ndarray]], np.ndarray]:
    """Extract the minimum and identify all rows needed by replay vectors."""
    n = len(mask)
    participants = mask.copy()
    injections = {}
    for key in ("minimum", "initial_push", "first_lanczos_vector", "new_chance_pushes"):
        value = options.pop(key, None) if key == "minimum" else options.get(key)
        if value is None:
            continue
        arrays = [
            np.asarray(v, dtype=float)
            for v in (value if key == "new_chance_pushes" else [value])
        ]
        if any(v.shape != (n, 3) for v in arrays):
            raise ValueError(f"{key} must supply full-system (N, 3) vectors")
        injections[key] = arrays
        if key in ("first_lanczos_vector", "new_chance_pushes"):
            for v in arrays:
                participants |= np.any(v != 0, axis=1)
    return injections, participants


def _pop_force_options(options: dict[str, Any], config: Any) -> tuple[bool, bool]:
    """Pop and check the worker options ``reuse_neighbor_list`` and ``eam_force_crop``."""
    style = search_pair_style(config)
    reuse = options.pop("reuse_neighbor_list", supports_neighbor_reuse(style))
    crop = options.pop("eam_force_crop", False)
    if not all(isinstance(x, (bool, np.bool_)) for x in (crop, reuse)):
        raise ValueError("eam_force_crop and reuse_neighbor_list must be booleans")
    if reuse:
        validate_dimer_neighbor_reuse(style)
    if crop:
        validate_dimer_eam_style(style, "eam_force_crop")
    return reuse, crop


def distributed_search(
    worker: LammpsEngine,
    start: SearchStart,
    seed: int,
    options: dict[str, Any],
    core: Callable[..., Any] = py_artn_search,
) -> Any:
    """Run the core on home rows and return the assembled result on rank zero.

    Each rank supplies the same full system with one type per atom and
    ``start.movable`` as integer indices. The core receives local positions
    and a local Boolean mask. The minimum and replay vectors must have
    shape (N, 3) in full-system order. Nonleaders return None.
    """
    comm = worker.comm
    if comm is None:
        raise ValueError("distributed Python ARTn requires the worker communicator")
    positions = np.asarray(start.positions, dtype=float)
    types = np.asarray(start.types)
    cell = np.asarray(Cell(start.cell))
    pbc = np.asarray(start.pbc, dtype=bool)
    n = len(positions)
    if positions.shape != (n, 3) or n == 0 or types.shape != (n,) or pbc.shape != (3,):
        raise ValueError("invalid Python ARTn system shape")
    if not 0 <= start.central_atom < n:
        raise ValueError("central_atom is not an atom index")
    movable = np.asarray(start.movable).ravel()
    integer = np.issubdtype(movable.dtype, np.integer)
    if movable.size and (not integer or movable.min() < 0 or movable.max() >= n):
        raise ValueError("movable must contain integer indices within the system")
    mask = np.zeros(n, dtype=bool)
    mask[movable.astype(int)] = True
    start = start._replace(
        positions=positions, cell=cell, pbc=pbc, movable=mask, types=types
    )
    options = dict(options)
    reuse, crop = _pop_force_options(options, worker.config)
    injections, participants = _full_system_vectors(options, mask)
    with ExitStack() as resources:
        ids = np.arange(n)
        engine = _force_instance(worker, resources, start, ids, reuse)
        assert engine.lmp is not None
        nlocal = engine.lmp.extract_global("nlocal")
        local = engine.lmp.numpy.extract_atom("id")[:nlocal] - 1 if nlocal else ids[:0]
        space = DistributedSpace(
            comm, local[participants[local]], mask, positions, participants
        )
        full = RankForces(engine, ids, space, start, reuse)
        first: tuple[float, np.ndarray] | None = full.values()
        masses = full.masses()
        query: ForceQuery = full
        if (
            crop
            and np.array_equal(mask, participants)
            and mask.any()
            and not mask.all()
            and space.all_true(
                bool(np.isfinite(first[0]) and np.isfinite(first[1]).all())
            )
        ):
            query = _crop_query(worker, resources, full, first, start)

        def evaluate(x: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal first
            if first is not None:
                values, first = first, None
                return values
            return query(x)

        for key, vectors in injections.items():
            local_vectors = [v[space.home] for v in vectors]
            options[key] = (
                local_vectors if key == "new_chance_pushes" else local_vectors[0]
            )
        result = core(
            start._replace(positions=positions[space.home], movable=mask[space.home]),
            seed,
            evaluate,
            masses=masses,
            vectors=space,
            **options,
        )
        return space.collect_result(result, start.cell, pbc)
