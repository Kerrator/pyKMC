"""Reconstruct an event from saddle positions."""

from pykmc.manager import Manager
from pykmc import Config
from pykmc.result import Ok, Err, ReconstructionOutput, ErrorInfo, ErrorType, Result
import numpy as np
import copy
from pykmc.utils.geometry import push_towards, compute_delr, per_atom_displacement
import ase.geometry

# TODO: Clean reconstruct/split the method


def _non_finite(
    positions: np.ndarray, energy: float | None, label: str
) -> Err[ErrorInfo] | None:
    """Reject a relaxation with any non-finite coordinate or energy.

    A NaN distance compares false against every threshold, so the
    geometric checks alone would accept it.
    """
    if np.isfinite(positions).all() and (energy is None or np.isfinite(energy)):
        return None
    return Err(
        ErrorInfo(
            type=ErrorType.RECONSTRUCTION_NON_FINITE,
            message=f"Non-finite {label} or energy ({energy})",
            variables={"energy": energy},
        )
    )


class Reconstruction:
    """Reconstruct events from saddle positions."""

    def __init__(
        self, config: Config, manager: Manager, types: list[str] | None = None
    ) -> None:
        self.config = config
        self.manager = manager  # Manager objet that can perform minimization and return minimized positions
        self.types = types

    def reconstruct(
        self,
        supposed_min1_positions: np.ndarray,
        supposed_min2_positions: np.ndarray,
        saddle_positions: np.ndarray,
        cell: np.ndarray,
        delr_thr: float,
        neighbors: np.ndarray | list[int] | None = None,
        outer_atoms: np.ndarray | None = None,
        outer_min1_positions: np.ndarray | None = None,
        pbc: bool | np.ndarray = True,
        check_exterior: bool = True,
        check_source: bool = True,
        keep_landing: bool = False,
    ) -> Result[ReconstructionOutput, ErrorInfo]:
        """Reconstruct an event from a saddle point.

        Check that it matches the expected min1 and min2 positions and that the
        two minima are connected.

        Since we generaly save only the atomic environment of the central atom
        we can specified neighbors which correspond to the list index of atoms in
        saddle positions that we need to modifie to go toward min pos.

        The reconstruction procede as follow :
        From the saddle positions
        Move the system toward the first minimum (with fraction)
        Check the recovered source over the whole cell in fixed atom order.
        Only the neighbours have a target for the product check.


        Parameters
        ----------
        supposed_min1_positions : np.ndarray
            Expected positions of the initial minimum, for the atoms in ``neighbors``.
        supposed_min2_positions : np.ndarray
            Expected positions of the final minimum, for the atoms in ``neighbors``.
        saddle_positions : np.ndarray
            Positions of the whole system at the saddle point.
        cell : np.ndarray
            Simulation cell.
        delr_thr : float
            Largest displacement allowed between a minimized position and the
            expected one.
        neighbors : np.ndarray | list[int] | None, optional
            Atoms pushed toward the minima, usually the atomic environment of the
            central atom. All atoms if None.
        outer_atoms : np.ndarray, optional
            Atom indices outside `neighbors` that sit at the saddle in
            `saddle_positions`. They are pushed toward the first minimum with the
            neighbors, and stay at the saddle for the push toward the second.
        outer_min1_positions : np.ndarray, optional
            Positions of `outer_atoms` in the first minimum.
        pbc : bool or np.ndarray, optional
            Periodic cell vectors. Distances are not wrapped along open axes.
        check_exterior : bool, optional
            Also compare the first minimum with the source outside the
            neighbours. A held basin exit turns this off: its source is a saved
            transient, which the basin loop checks itself.
        check_source : bool, optional
            Compare the first minimum with the source at all. A held
            displacement exit turns this off: the cell is only partly restored,
            so the basin loop checks every reconstruction atom against the
            saved transient instead.
        keep_landing : bool, optional
            On a miss of the expected end, also give where it landed, as a
            `ReconstructionOutput` in ``ErrorInfo.variables["landing"]``. On a miss
            of the start, give the minimum that was reached and the saddle there,
            as ``"start"`` and ``"saddle"``.

        Returns
        -------
        Result[ReconstructionOutput, ErrorInfo]
            Ok with the min1, saddle and min2 positions, Err if a minimum does
            not match.
        """
        if neighbors is None:  # len min1 == len min2 == len saddle pos
            neighbors = np.arange(len(saddle_positions))

        # Own copy of the saddle: callers pass their live system and put it back
        # in place once this returns, which would change the returned saddle.
        saddle_positions = copy.deepcopy(saddle_positions)
        tmp_positions = copy.deepcopy(saddle_positions)

        # Move toward min1 positions
        saddle_toward_min1_pos = push_towards(
            saddle_positions[neighbors],
            supposed_min1_positions,
            fraction=self.config.reconstruction.push_fraction,
            cell=cell,
            pbc=pbc,
        )
        tmp_positions[neighbors] = saddle_toward_min1_pos
        if outer_atoms is not None:
            tmp_positions[outer_atoms] = push_towards(
                saddle_positions[outer_atoms],
                outer_min1_positions,
                fraction=self.config.reconstruction.push_fraction,
                cell=cell,
                pbc=pbc,
            )
        # future = self.manager.minimize_with_results(self.config, positions=tmp_positions)
        min1_pos, min1_etot = self.manager.group_minimize_with_results(
            config=self.config, positions=tmp_positions, types=self.types
        )
        #        min1_pos, _ = future.result()
        invalid = _non_finite(min1_pos, min1_etot, "first minimum")
        if invalid is not None:
            return invalid

        # Undo the two sets of saddle edits to recover the source in atom
        # order. Atoms without a stored displacement started at the source
        # too, and can move during the full-system minimization.
        source = saddle_positions.copy()
        source[neighbors] = supposed_min1_positions
        if outer_atoms is not None:
            source[outer_atoms] = outer_min1_positions
        t1 = ase.geometry.wrap_positions(positions=min1_pos, cell=cell, pbc=pbc)
        distances = per_atom_displacement(source, t1, cell, pbc)
        reached = (
            {"start": min1_pos, "saddle": saddle_positions} if keep_landing else {}
        )
        delr1 = np.max(distances[neighbors]) if check_source else 0.0
        threshold = delr_thr
        if not np.isfinite(delr1) or delr1 > threshold:
            return Err(
                ErrorInfo(
                    type=ErrorType.RECONSTRUCTION_INVALID_MIN1,
                    message="did not retreive initial minimum : delr1 = {}".format(
                        delr1
                    ),
                    variables={"delr1": delr1} | reached,
                )
            )
        full_delr1 = np.max(distances) if check_exterior and check_source else delr1
        if not np.isfinite(full_delr1) or full_delr1 > threshold:
            return Err(
                ErrorInfo(
                    type=ErrorType.RECONSTRUCTION_INVALID_PLACEMENT,
                    message=(
                        f"Source mismatch outside the neighbourhood "
                        f"(local {delr1}, full {full_delr1}, threshold {threshold})"
                    ),
                    variables={
                        "delr1": delr1,
                        "full_delr1": full_delr1,
                        "atom": int(np.argmax(distances)),
                    }
                    | reached,
                )
            )
        else:
            # positions towards min2 :
            saddle_toward_min2_pos = push_towards(
                saddle_positions[neighbors],
                supposed_min2_positions,
                fraction=self.config.reconstruction.push_fraction,
                cell=cell,
                pbc=pbc,
            )
            tmp_positions[neighbors] = saddle_toward_min2_pos
            if outer_atoms is not None:
                # no second-minimum target outside rcut: back to the saddle
                tmp_positions[outer_atoms] = saddle_positions[outer_atoms]
            # future = self.manager.minimize_with_results(self.config, positions=tmp_positions)
            min2_pos, min2_etot = self.manager.group_minimize_with_results(
                config=self.config, positions=tmp_positions, types=self.types
            )
            #            min2_pos, _ = future.result()
            invalid = _non_finite(min2_pos, min2_etot, "second minimum")
            if invalid is not None:
                return invalid

            # Compare min2pos with expected final_positions
            t2 = ase.geometry.wrap_positions(positions=min2_pos, cell=cell, pbc=pbc)
            # delr2 = compute_delr(supposed_min2_positions, min2_pos[neighbors], cell)
            delr2 = compute_delr(supposed_min2_positions, t2[neighbors], cell, pbc)
            if not np.isfinite(delr2) or delr2 > delr_thr:
                return Err(
                    ErrorInfo(
                        type=ErrorType.RECONSTRUCTION_INVALID_MIN2,
                        message="did not retreive expected final minimum : delr2 = {}".format(
                            delr2
                        ),
                        variables={"delr2": delr2}
                        | (
                            {
                                "landing": ReconstructionOutput(
                                    min1_positions=min1_pos,
                                    saddle_positions=saddle_positions,
                                    min2_positions=min2_pos,
                                    min2_etot=min2_etot,
                                    min1_etot=min1_etot,
                                )
                            }
                            if keep_landing
                            else {}
                        ),
                    )
                )

            else:
                return Ok(
                    ReconstructionOutput(
                        min1_positions=min1_pos,
                        saddle_positions=saddle_positions,
                        min2_positions=min2_pos,
                        min2_etot=min2_etot,
                        min1_etot=min1_etot,
                    )
                )
