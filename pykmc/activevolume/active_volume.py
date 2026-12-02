import numpy as np
import ctypes
from typing import Protocol
from ase.cell import Cell
from ase.geometry import find_mic
from ase.geometry.geometry import naive_find_mic
from ..search_rules import map_to_full_system, move_atom


def define_AV(config, central_atom_idx: int, positions, cell):
    # Defining parameters
    # Radius of whole active volume in Ang
    r_a = config.activevolume.ract  # Ensure AV is larger than topology analysis
    # Defines the radius of atoms that can move.
    r_m = config.activevolume.rmov

    # NEED TO ADD WARNING IF R_A<R_M

    diff = positions - positions[central_atom_idx]
    # Called on one vector, find_mic takes the naive minimum image when it is
    # safe and the general one otherwise. Called on all atoms it would take the
    # general one for every atom and change distances in the last bit, so
    # choose per atom as the one-vector calls did.
    _, distance = naive_find_mic(diff, cell)
    unsafe = ~(distance < 0.5 * min(Cell(cell).lengths()))
    if unsafe.any():
        _, distance[unsafe] = find_mic(diff[unsafe], cell, pbc=True)

    movable = distance <= r_m
    buffer = ~movable & (distance <= r_a)
    buffer_idx = np.flatnonzero(buffer)
    av_idx = np.flatnonzero(movable | buffer)

    av_positions = positions[av_idx]

    # print(len(av_idx)," atoms in AV,", len(av_idx)-len(buffer_idx), "movable atoms")

    return av_positions, av_idx, buffer_idx


def make_AV(engine, av_indices, buffer_indices):

    # Define the buffer group based on the new LAMMPS IDs
    # We need to find which index in 'av_indices' corresponds to 'buffer_indices'
    engine_buffer_ids = []
    buffer_set = set(buffer_indices)
    for i, original_id in enumerate(av_indices):
        if original_id in buffer_set:
            engine_buffer_ids.append(i + 1)  # LAMMPS IDs are 1-based

    if engine_buffer_ids:
        engine.command(f"group buffer id {' '.join(map(str, engine_buffer_ids))}")
        engine.command("fix f_buffer buffer setforce 0.0 0.0 0.0")
    else:
        engine.command("group buffer empty")
        engine.command("fix f_buffer buffer setforce 0.0 0.0 0.0")
        print("No buffer atoms defined")

    engine.command("run 0 post no")


class _CommandEngine(Protocol):
    """Minimal engine surface the active-volume box rebuild drives."""

    def command(self, cmd: str) -> None:
        """Run one LAMMPS command string."""
        ...

    def initialize_potential(self) -> None:
        """Send the engine's pair_style and pair_coeff commands."""
        ...


def reset(
    engine: _CommandEngine,
    cell: np.ndarray,
    map_type: dict[str, dict],
) -> None:
    """Clear the LAMMPS instance and rebuild an empty box for the active volume.

    ``map_type`` is the ``{symbol: {"ref", "mass"}}`` map
    ``LammpsEngine.map_types`` built from the full-system types. The box gets
    one LAMMPS atom type per species and one ``mass`` per type, both before
    ``pair_coeff``: a multi-element
    ``pair_coeff`` (``eam/alloy``, ``eam/fs``) needs the full type count to
    exist, and pair styles that do not set masses themselves (``lj/cut``,
    ``mlip``, ``sw``) need them before the first ``run 0``. The potential is
    then loaded by the engine itself, as for the full system.
    """
    engine.command("clear")
    initialize_parameters(engine)
    # Create cell
    xhi, yhi, zhi = cell[0][0], cell[1, 1], cell[2, 2]
    engine.command("region box block 0.0 {} 0.0 {} 0.0 {}".format(xhi, yhi, zhi))
    engine.command("create_box {} box".format(len(map_type)))
    for entry in map_type.values():
        engine.command("mass {} {}".format(entry["ref"], entry["mass"]))
    engine.initialize_potential()


def clear(engine):
    """
    Clears lammps instance
    """
    engine.command("clear")


def redefine_atoms(engine, positions, type=None) -> None:
    """
    Check to see if current lammps system has enough atoms
    If not, deletes all atoms then redefines them
    """
    if type is None:
        type = [1] * len(positions)
    new_positions = positions.flatten().astype(np.float64)
    ids = np.arange(1, len(positions) + 1, dtype=np.int32)
    engine.lmp.create_atoms(len(positions), ids, type, x=new_positions)
    engine.command("comm_style tiled")
    engine.command("balance 1.1 rcb")
    engine.command("neigh_modify every 1 delay 0 check yes")
    engine.command("fix 1 all setforce 0.0 0.0 0.0")
    engine.command("run 0")
    engine.command("unfix 1")


def partn_search_AV(
    engine, config, central_atom_idx: int, positions, cell, type
) -> [np.array, int]:
    int_types, map_type = engine.map_types(type)
    reset(engine, cell, map_type=map_type)
    av_positions, av_idx, buffer_idx = define_AV(
        config, central_atom_idx, positions, cell
    )

    atom_map = np.array(av_idx, dtype=int)
    av_type = int_types[atom_map]

    redefine_atoms(engine, av_positions, av_type)
    make_AV(engine, av_idx, buffer_idx)
    return atom_map, np.array(np.where(atom_map == central_atom_idx)[0] + 1)


def partn_refine_AV(
    engine,
    config,
    central_atom_idx: int,
    positions,
    cell,
    type,
    saddle_idx,
    saddle_positions,
    held_idx: np.ndarray | None = None,
) -> [float, np.array, int]:
    """
    Receive the system with the central atom index, define an active volume around this atom, then update the positions
    with those for the saddle.

    This was added in order to get the activation energy for an event, as the traditional method does not work for
    Active Volumes.

    The pre-relaxation holds the rcut atoms ``saddle_idx``, the buffer, and
    the atoms of ``held_idx`` (full-system indices, such as `[frozen_atoms]`)
    that lie in the active volume.

    ``E_init`` is the potential energy of the AV relaxed at the minimum, the
    buffer and the atoms of ``held_idx`` in the AV held (``[lammps] min_style``
    and ``minimize``), so it is measured with the atoms the saddle keeps fixed. Atoms near ``rmov``
    miss their neighbours beyond ``ract``, so the minimum of the full system is
    not a minimum of the AV; the saddle is relaxed on the AV, and so is the
    minimum an AV search measures its barrier from. The step count is reset
    after this relaxation, so it counts only the pre-relaxation. The start
    sent to the refiner is unchanged: the caller's minimum with the rcut atoms
    at the saddle, then pre-relaxed.
    """

    atom_map, central_lammps_id = partn_search_AV(
        engine, config, central_atom_idx, positions, cell, type
    )
    av_positions = positions[atom_map]

    # LAMMPS ids of the held atoms in the AV, held at the minimum and the saddle.
    held_ids = (
        []
        if held_idx is None
        else (np.flatnonzero(np.isin(atom_map, held_idx)) + 1).tolist()
    )
    if config.activevolume.AV_debug:
        E_before = get_potential_energy(engine)
    if held_ids:
        engine.command(f"group held id {' '.join(map(str, held_ids))}")
        engine.command("fix f_held held setforce 0.0 0.0 0.0")
    engine.command("min_style {}".format(config.lammps.min_style))
    engine.command("minimize {}".format(config.lammps.minimize))
    if held_ids:
        engine.command("unfix f_held")
    E_init = get_potential_energy(engine)
    engine.command("reset_timestep 0")
    if config.activevolume.AV_debug:
        print("Before minimization: ", E_before, "After minimization: ", E_init)
        print("% Difference:", abs((E_before - E_init) / E_init * 100), "%")

    core_idx = []
    core_ids = []
    for i, atom_idx in enumerate(saddle_idx):
        index = int(
            np.where(atom_map == atom_idx)[0].item()
        )  # index in atom map where this value is true
        av_positions[index] = saddle_positions[i]
        core_idx.append(index)  # Atom id
        core_ids.append(index + 1)
    if held_ids:
        core_ids = np.union1d(core_ids, held_ids).astype(int).tolist()
    set_positions(engine, av_positions)

    engine.command("fix 1 all setforce 0.0 0.0 0.0")
    engine.command("run 0")
    engine.command("unfix 1")

    # Want to minimize initially to speed up refinement process
    engine.command(f"group core id {' '.join(map(str, core_ids))}")
    engine.command("fix f_core core setforce 0.0 0.0 0.0")
    engine.command("min_style {}".format(config.lammps.min_style))
    engine.command("minimize {}".format(config.lammps.frz_min))
    engine.command("unfix f_core")

    return E_init, atom_map, central_lammps_id


def position_results_AV(
    config, artn, atom_map, positions, cell, min1_is_initial: bool
) -> [np.array, np.array, np.array, int]:

    min1positions = artn.extract("tau_min1")
    min2positions = artn.extract("tau_min2")
    saddlepositions = artn.extract("tau_sad")

    # the move atom is picked from the initial minimum on the active-volume
    # arrays, then mapped to the full system; pARTn's first minimum may be the
    # final one
    index_move = move_atom(
        min1positions if min1_is_initial else min2positions,
        saddlepositions,
        cell,
        np.array([True, True, True]),
    )
    index_move_mapped = atom_map[index_move]

    return (
        map_to_full_system(min1positions, atom_map, positions),
        map_to_full_system(min2positions, atom_map, positions),
        map_to_full_system(saddlepositions, atom_map, positions),
        index_move_mapped,
    )


def initialize_parameters(engine):
    engine.command("units metal")
    engine.command("atom_style atomic")
    engine.command("dimension 3")
    engine.command("boundary p p p")
    engine.command("atom_modify map array")  # ! necessary for scatter atoms
    engine.command("atom_modify sort 0 0.0")  # ! necessary for partn


def initialize_system(engine, system):
    # system parameters
    natoms = len(system.types)
    cell = system.cell
    types = system.types
    x = system.positions.flatten()  # Lammps format

    xhi, yhi, zhi = cell[0][0], cell[1, 1], cell[2, 2]

    ind = np.linspace(0, natoms - 1, natoms).astype(int)
    ind += 1  # Lammps id start at 1
    types, map_type = engine.map_types(types)

    # lammps create system
    engine.command("region box block 0.0 {} 0.0 {} 0.0 {}".format(xhi, yhi, zhi))
    engine.command("create_box {} box".format(len(map_type)))
    engine.lmp.create_atoms(natoms, ind, types, x)
    # Set masses
    for key in map_type.keys():
        engine.command("mass {} {}".format(map_type[key]["ref"], map_type[key]["mass"]))
    # Label atoms name to type (LAMMPS refuses label maps with KOKKOS on):
    if not engine.kokkos:
        engine.command(
            "labelmap atom "
            + " ".join(f"{int(e['ref'])} {key}" for key, e in map_type.items())
        )


def minimize(engine, config, positions=None):
    if positions is not None:
        set_positions(engine=engine, positions=positions)
    engine.command("min_style {}".format(config.lammps.min_style))
    engine.command("minimize {}".format(config.lammps.minimize))


def get_total_energy(engine, positions=None):
    if positions is not None:
        set_positions(engine=engine, positions=positions)
    # Get total energy
    engine.command("run 0")
    result = engine.lmp.get_thermo("etotal")
    if engine.rank == 0:
        return result


def get_potential_energy(engine, positions=None):
    if positions is not None:
        set_positions(engine=engine, positions=positions)
    # get potential energy
    engine.command("compute c1 all pe")
    engine.command("run 0")
    result = engine.lmp.extract_compute("c1", 0, 0)
    engine.command("uncompute c1")
    return result


def get_positions(engine):
    result = engine.lmp.gather_atoms("x", 1, 3)
    if engine.rank == 0:
        # convert ctype positions into a numpy array
        result = np.ctypeslib.as_array(result)
        result = np.reshape(result, (-1, 3))
        return result


def set_positions(engine, positions):
    positions = positions.flatten().astype(np.float64)
    positions = np.ascontiguousarray(positions)
    c_array = (ctypes.c_double * len(positions))(*positions)
    engine.lmp.scatter_atoms("x", 1, 3, c_array)
