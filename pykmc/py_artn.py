# The ARTn search in this module is ported from pARTn v1.1.0
# (https://gitlab.com/mammasmias/artn-plugin, tag v1.1.0, commit 9b753517),
# which is distributed under the following notice:
#
#   Copyright (c) 2021, MAMMASMIAS Consortium
#   SPDX-License-Identifier: Apache-2.0
#
#   Licensed under the Apache License, Version 2.0 (the "License"); you may
#   not use this file except in compliance with the License. You may obtain a
#   copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#   WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#   License for the specific language governing permissions and limitations
#   under the License.
#
# This Python rewrite adapts pARTn's Fortran implementation.
"""Find and refine saddles with the pARTn v1.1.0 algorithm and a force callback.

Lanczos follows the lowest mode. FIRE relaxes perpendicular to each push
during the climb and along the full force after crossing the saddle.
This port uses NumPy's seeded draws, fixes ``neigen`` at one and omits
pARTn's box expansion guard. FIRE restarts reuse the saved force.

References
----------
M. Poberznik, M. Gunde, N. Salles, A. Jay, A. Hemeryck, N. Richard,
N. Mousseau and L. Martin-Samos, "pARTn: a plugin implementation of the
Activation Relaxation Technique nouveau that takes over the FIRE minimisation
algorithm", Comput. Phys. Commun. 295, 108961 (2024).

E. Cancès, F. Legoll, M.-C. Marinica, K. Minoukadeh and F. Willaime, "Some
improvements of the activation-relaxation technique method for finding
transition pathways on potential energy surfaces", J. Chem. Phys. 130, 114711
(2009).

"""

import math
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence, cast

import numpy as np

from .config import PartnConfig
from .dimer import DimerResult, SearchStart, _Failed, _Search, _minimum_image, _wrap
from .force_predictor import PREDICTORS, PerpendicularPredictor

__all__ = [
    "NumpyVectorSpace",
    "RefineAttempt",
    "RefineResult",
    "py_artn_refine",
    "py_artn_search",
    "perp_limits",
]

# pARTn's internal units, Rydberg, bohr and Rydberg atomic time
# (artn:src/h_artn_units.f90:66, :71, :76, :78).
_RY2EV = 13.605691930242388
_B2A = 0.529177210903
_AMU_RY = 911.44421386718750
_AU_PS = 4.83776865317143e-5
_HESSIAN = _RY2EV / _B2A**2  # 1 Ry/bohr² in eV/Å²
# pARTn's conversions from LAMMPS metal units (convert_units.f90:386-412).
# Lanczos takes its force differences in Ry/bohr and its eigenvalue in
# Ry/bohr² to keep the finite differences in pARTn's units.
_F2AU = (1.0 / _RY2EV) / (1.0 / _B2A)
_L2AU = 1.0 / _B2A
_AU2H = 1.0 / (_F2AU / _L2AU)

# pARTn's hard-coded constants, converted once.
# Curvature floor of the eigenvector step (block_pusheigen.f90:69), 0.48587 eV/Å².
_CURVATURE_FLOOR = 0.01 * _HESSIAN
# etot_diff_limit default (d_artn_params.f90:90), 1088.455 eV above the start.
_ENERGY_LIMIT = 80.0 * _RY2EV
# Factor of the push off the saddle (push_over_procedure.f90:31).
_PUSH_OVER_FACTOR = 0.8
# Lanczos stops growing its basis below this new-vector norm, in Ry/bohr²
# (lanczos.f90:257).
_LANCZOS_BREAKDOWN = 1.0e-12
# Alignment test of an out-of-basin perpendicular relaxation
# (check_force_convergence.f90:127): the eigenvector has turned, |e.e_prev| <
# 0.8, and the path from the start is nearly perpendicular to the push.
_ALIGNMENT_TURNED = 0.8
_ALIGNMENT_PERPENDICULAR = 0.1
# The test takes the path from the start in the positions LAMMPS holds, with no
# minimum image. LAMMPS wraps atoms into the cell only when it rebuilds its
# neighbour list, which pARTn's minimize does when an atom has moved more than
# half the skin since the last rebuild (neigh_modify every 1 delay 0 check yes;
# LAMMPS Neighbor::decide, Domain::pbc). pyKMC sets no skin for pARTn, so it is
# LAMMPS's default for metal units, 2.0 Å.
_PARTN_SKIN = 2.0
# pARTn's default perpendicular step limits (d_artn_params.f90:92).
_DEFAULT_PERP_LIMITS = (4, 8, 12, 16, -1)

# LAMMPS FIRE as pARTn's fix sets it, metal units (fix_artn.cpp:116-130, LAMMPS
# min.cpp defaults for the keys the fix does not pass).
_FTM2V = 1.0 / 1.0364269e-4  # LAMMPS metal force * time / mass to velocity
# LAMMPS's metal time step, 0.001 ps, after pARTn's move_mode converts it to
# atomic time and back (convert_units.f90:390, move_mode.f90:72, :179).
_DT0 = (1.0e-3 * (1.0 / _AU_PS)) * _AU_PS
# Fraction of a displacement that lands: move_mode writes it as the force
# displ * Mass / dt0², in bohr and Ry atomic units, the fix multiplies by the
# atom mass and FIRE moves dt0² * ftm2v * f / m (INVENTORY.md, "Units").
_DISPLACEMENT_FACTOR = _AMU_RY * _AU_PS**2 * _RY2EV * _FTM2V / _B2A**2
_ALPHA0 = 0.1
_ALPHA_SHRINK = 0.99
_DT_GROW = 1.1
_DT_SHRINK = 0.5
_DT_MAX = 10.0 * _DT0
_DT_MIN = 0.02 * _DT0
_PERP_DELAY = 5  # delaystep in perpendicular relaxation
_RELAX_DELAY = 0  # delaystep in relaxation to a minimum

# `[pARTn]` parameters the Python ARTn core takes, under the same names.
_CORE_PARAMETERS = (
    "push_mode",
    "push_dist_thr",
    "push_step_size",
    "ninit",
    "lanczos_min_size",
    "lanczos_max_size",
    "lanczos_disp",
    "lanczos_eval_conv_thr",
    "eigval_thr",
    "eigen_step_size",
    "nsmooth",
    "alpha_mix_cr",
    "nnewchance",
    "nperp",
    "nperp_limitation",
    "forc_thr",
    "convergence_property",
    "push_over",
    "nevalf_max",
    "dmax",
    "fire_step_scale",
)
# pARTn's "unset" eigenvalue, HUGE(1.0_DP) (m_block_lanczos.f90:29, :116;
# h_artn_units.f90:48).
_UNSET = float(np.finfo(float).max)

# Positions in, energy and forces out, and optionally the positions as the
# engine holds them (for the alignment test).
EnergyAndForces = Callable[[np.ndarray], tuple]
# (move, state): the move that led to the positions about to be evaluated, and
# FIRE's (dt, alpha, velocities) after a FIRE step, Lanczos's (eigenvalue,
# eigenvector) after a Lanczos move, or ("SMTH",) / ("EIGN",) after a climb push.
Observer = Callable[[str, Optional[tuple]], None]


class DrawOrder:
    """Map local rows to their ordinals in the serial PCG64 stream.

    Draws follow minimum-image offsets from the central atom, sorted by x,
    then y, then z, after rounding each to six decimals. Ties keep input order.
    """

    def __init__(self, rows: np.ndarray, ordinals: np.ndarray, total: int) -> None:
        self.rows = rows
        self.ordinals = ordinals
        self.total = total

    def draw(self, rng: np.random.Generator, size: int, *, push: bool) -> np.ndarray:
        """Consume the same PCG64 draws in the same order on every rank."""
        out = np.zeros((size, 3))
        stream = cast(np.random.PCG64, rng.bit_generator)
        # Skip other ranks' draws by advancing the stream, without generating
        # them. Each run of consecutive ordinals gets NumPy's serial values.
        consumed = 0
        for group in np.split(
            np.arange(len(self.rows)), np.flatnonzero(np.diff(self.ordinals) != 1) + 1
        ):
            if not len(group):
                continue
            start = int(self.ordinals[group[0]])
            if start != consumed:
                stream.advance(3 * (start - consumed))
            values = rng.random((len(group), 3))
            out[self.rows[group]] = 0.5 - values if push else values - 0.5
            consumed = start + len(group)
        if consumed != self.total:
            stream.advance(3 * (self.total - consumed))
        return out


def _draw_rows(
    start: SearchStart, push_mode: str, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rows of the initial push and Lanczos draws in serial order."""
    x, cell, pbc, mask, central, _ = start
    offsets = _minimum_image(x - x[central], cell, pbc)
    pushed = (
        np.arange(len(x)) == central
        if push_mode == "list"
        else np.linalg.norm(offsets, axis=1) <= radius
    )
    key = np.round(offsets, 6)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    return order[(pushed & mask)[order]], order[mask[order]]


class NumpyVectorSpace:
    """Reductions over whole-system (N, 3) arrays held on one rank."""

    def atom_count(self, local: int) -> int:
        """Return the number of atoms in the whole system."""
        return local

    def count(self, local: int) -> int:
        """Sum a count over all ranks."""
        return local

    def all_true(self, local: bool) -> bool:
        """Return whether a condition holds on every rank."""
        return local

    def draw_orders(
        self, start: SearchStart, push_mode: str, radius: float
    ) -> tuple[DrawOrder, DrawOrder]:
        """Return the push and Lanczos draw orders in serial geometric order."""
        pushed, movable = _draw_rows(start, push_mode, radius)
        return (
            DrawOrder(pushed, np.arange(len(pushed)), len(pushed)),
            DrawOrder(movable, np.arange(len(movable)), len(movable)),
        )

    def dot(self, a: np.ndarray, b: np.ndarray) -> float:
        """Return the 3N dot product of ``a`` and ``b``."""
        return float(np.vdot(a, b))

    def norm(self, a: np.ndarray) -> float:
        """Return the 3N norm of ``a``."""
        return math.sqrt(self.dot(a, a))

    def max_abs(self, a: np.ndarray) -> float:
        """Return the largest absolute component of ``a``, 0 for an empty array."""
        return float(np.max(np.abs(a))) if a.size else 0.0


def _lammps_images(
    cell: np.ndarray,
    pbc: np.ndarray,
    vec: NumpyVectorSpace,
    skin: float = _PARTN_SKIN,
) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap periodic axes at the first evaluation and after any atom moves over half a skin."""
    trigger = (skin / 2) ** 2
    rebuilt_at: Optional[np.ndarray] = None
    shift = np.zeros(0)

    def held(x: np.ndarray) -> np.ndarray:
        nonlocal rebuilt_at, shift
        if (
            rebuilt_at is None
            or vec.max_abs(np.sum((x - rebuilt_at) ** 2, axis=1)) > trigger
        ):
            rebuilt_at = x.copy()
            shift = _wrap(x, cell, pbc) - x
        return x + shift

    return held


def _wrap_result_positions(
    positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray
) -> np.ndarray:
    """Return ARTn endpoint coordinates wrapped into the periodic catalogue box."""
    result = _wrap(positions, cell, pbc)
    lengths = np.diag(cell)
    if np.array_equal(cell, np.diag(lengths)) and np.all(lengths > 0):
        for axis in np.flatnonzero(pbc):
            length = lengths[axis]
            invalid = (result[:, axis] < 0) | (result[:, axis] >= length)
            if invalid.any():
                # Adding L to a tiny negative coordinate can round to L itself.
                # Take the image from the input coordinate instead, so a point
                # just below L stays there even if the reciprocal rounded it up.
                image = np.remainder(positions[invalid, axis], length)
                result[invalid, axis] = np.where(image == length, 0.0, image)
    return result


def perp_limits(
    nperp: Optional[int], nperp_limitation: Optional[Sequence[int]]
) -> list[int]:
    """Return the basin limit followed by climb limits, repeating the last.

    -1 means unlimited. Without a list, only the basin can have a limit.
    An empty or all -2 list selects pARTn's defaults, with a nonnegative
    ``nperp`` overriding the first entry. Mixing -2 and other limits raises
    ValueError. For an explicit list, an unset or -1 ``nperp`` leaves its
    first entry as the basin limit.
    """
    nperp = -1 if nperp is None else nperp
    if nperp_limitation is None:
        return [nperp if nperp > -1 else -1, -1]
    given = list(nperp_limitation)
    if not given or all(value == -2 for value in given):
        limits = list(_DEFAULT_PERP_LIMITS)
        if nperp > -1:
            limits[0] = nperp
        return limits
    if -2 in given:
        raise ValueError("nperp_limitation cannot mix -2 with other values")
    n = sum(value > -2 for value in given)
    return ([nperp] if nperp != -1 else []) + given[:n] + [given[n - 1]]


class _ArtnSearch(_Search):
    """One Python ARTn search."""

    defaults = {
        **PartnConfig.model_construct().model_dump(include=set(_CORE_PARAMETERS)),
        "masses": None,
        "vectors": None,
        "initial_push": None,
        "first_lanczos_vector": None,
        "new_chance_pushes": None,
        "recorded_draws_only": False,
        "observe": None,
        "stop_at_saddle": False,
        "nperp_start": None,
        "zero_old_lanczos_vec": False,
        "force_predictor": "exact",
    }

    def __init__(
        self,
        start: SearchStart,
        seed: int,
        energy_and_forces: EnergyAndForces,
        options: dict,
    ) -> None:
        vectors = options.get("vectors")
        self.vec = vec = NumpyVectorSpace() if vectors is None else vectors
        super().__init__(start, seed, energy_and_forces, options)
        o = self.opt
        for given in (
            o.initial_push,
            o.first_lanczos_vector,
            *(o.new_chance_pushes or ()),
        ):
            if given is not None and np.shape(given) != (self.n_atoms, 3):
                raise ValueError(
                    "initial_push, first_lanczos_vector and new_chance_pushes must be (N, 3)"
                )
        if o.recorded_draws_only and (
            o.initial_push is None or o.first_lanczos_vector is None
        ):
            raise ValueError(
                "recorded_draws_only requires the initial push and Lanczos vector"
            )
        if o.force_predictor not in PREDICTORS:
            raise ValueError(f"unknown force_predictor {o.force_predictor!r}")
        if o.force_predictor != "exact" and o.vectors is not None:
            raise ValueError("force_predictor needs a single-rank search")

        self.weight = self.mask[:, None].astype(float)
        self.inv_mass = o.fire_step_scale / self.masses[:, None]
        self.dmax = max(o.dmax, o.push_step_size)
        self.limits = perp_limits(o.nperp, o.nperp_limitation)
        self.nlanc = min(o.lanczos_max_size, 3 * vec.count(int(self.mask.sum())))
        self.nlanc_min = min(o.lanczos_min_size, self.nlanc - 1)
        self.held = self.x_start  # the positions as the engine holds them, last call
        self.lammps_holds = _lammps_images(self.cell, self.pbc, vec)
        self.guess = (
            None
            if o.force_predictor == "exact"
            else PerpendicularPredictor(
                o.force_predictor, self.mask, o.forc_thr, _ENERGY_LIMIT
            )
        )
        self.predicted_calls = 0
        self.last_predicted = False
        # pARTn carries the eigenvalue from one Lanczos block into the next
        # block's first convergence test, from pARTn's "unset" value.
        self.lowest_previous = _UNSET  # Ry/bohr², as pARTn holds it
        self.at_saddle = False

    def atom_count(self, n_atoms: int) -> int:
        """Return the number of atoms over all ranks."""
        return self.vec.atom_count(n_atoms)

    def check_options(self) -> None:
        """Check the options in pARTn's order, the masses among them."""
        o = self.opt
        if o.push_mode not in ("list", "rad"):
            raise ValueError(f"unknown push_mode {o.push_mode!r}")
        if o.convergence_property not in ("maxval", "norm"):
            raise ValueError(f"unknown convergence_property {o.convergence_property!r}")
        if o.push_step_size <= 0 or o.lanczos_disp <= 0 or o.eigen_step_size <= 0:
            raise ValueError(
                "push_step_size, lanczos_disp and eigen_step_size must be > 0"
            )
        n_atoms = self.n_atoms
        self.masses = (
            np.ones(n_atoms) if o.masses is None else np.asarray(o.masses, dtype=float)
        )
        if not self.vec.all_true(
            self.masses.shape == (n_atoms,) and not np.any(self.masses <= 0)
        ):
            raise ValueError("masses must be (N,) and positive")
        if not o.fire_step_scale > 0:
            raise ValueError("fire_step_scale must be > 0")

    def evaluate(
        self,
        x: np.ndarray,
        move: str,
        state: Optional[tuple] = None,
        *,
        restored_energy: Optional[float] = None,
        exit_check: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Make one counted call, exact or predicted, and check what it returns."""
        self.calls += 1
        if self.opt.observe is not None:
            self.opt.observe(move, state)
        estimate = (
            None if self.guess is None else self.guess.estimate(move, x, exit_check)
        )
        if estimate is None:
            energy, forces, *engine = self.energy_and_forces(x.copy())
        else:
            (energy, forces), engine = estimate, []
            self.predicted_calls += 1
        forces = np.asarray(forces, dtype=float)
        if not self.vec.all_true(forces.shape == (self.n_atoms, 3)):
            raise ValueError("energy_and_forces must return (N, 3) forces")
        self.held = (
            np.asarray(engine[0], dtype=float) if engine else self.lammps_holds(x)
        )
        if not self.vec.all_true(
            bool(np.isfinite(energy) and np.all(np.isfinite(forces)))
        ):
            raise _Failed("non_finite_force")
        if self.guess is not None:
            self.last_predicted = estimate is not None
            self.guess.learn(move, x, float(energy), forces, self.last_predicted)
        if restored_energy is not None:
            energy = restored_energy  # block_pushover restores etot_sad on the return
        if self.e_start is not None and energy - self.e_start > _ENERGY_LIMIT:
            raise _Failed("energy_limit")
        # pARTn's step guard: its call number nevalf_max fails, whatever the
        # call found (artn.f90:729, with fix_artn.cpp:536's max_eval - 1).
        if self.calls >= self.opt.nevalf_max:
            raise _Failed("max_force_calls")
        return float(energy), forces * self.weight

    def measure(self, f: np.ndarray) -> float:
        """Return the force measure of ``convergence_property``."""
        if self.opt.convergence_property == "maxval":
            return self.vec.max_abs(f)
        return self.vec.norm(f)

    def along(self, a: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Return the part of ``a`` along ``d``."""
        return d * (self.vec.dot(a, d) / self.vec.dot(d, d))

    def displace(self, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Move by ``d`` as pARTn does, one FIRE step from rest: s² from dmax."""
        d = _DISPLACEMENT_FACTOR * d
        largest = self.vec.max_abs(d)
        s = min(1.0, self.dmax / largest) if largest > 0 else 1.0
        return x + s * s * d

    def bounded_dt(self, dt: float, velocity: np.ndarray) -> float:
        """Return the step time cut so the largest move stays within dmax."""
        largest = self.vec.max_abs(velocity)
        return self.dmax / largest if dt * largest > self.dmax else dt

    def restart_fire(
        self, x: np.ndarray, v: np.ndarray, f: np.ndarray, dt: float, shrink: bool
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Take FIRE's half-step back, then kick from rest using the saved force."""
        if shrink and _DT_SHRINK * dt >= _DT_MIN:
            dt *= _DT_SHRINK
        x = x - 0.5 * dt * v
        # The force at the half-step is discarded (fix_artn.cpp:688-693).
        ratio = _DT0 / dt
        kick = f * ratio * ratio
        dtv = self.bounded_dt(dt, dt * _FTM2V * kick * self.inv_mass)
        v = dtv * _FTM2V * kick * self.inv_mass
        return x + dtv * v, v, dt

    def fire(
        self,
        point: tuple[np.ndarray, float, np.ndarray],
        direction: Optional[np.ndarray],
        stop: Callable[[np.ndarray, int], bool],
        velocity_direction: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float, np.ndarray, float]:
        """Relax from rest, testing the full force before each FIRE step."""
        # During blending, project force perpendicular to the push and
        # velocity perpendicular to the eigenvector.
        x, energy, forces = point
        delaystep, move = (
            (_RELAX_DELAY, "relax") if direction is None else (_PERP_DELAY, "perp")
        )
        if velocity_direction is None:
            velocity_direction = direction
        v = np.zeros_like(x)
        alpha, dt, last_negative, steps = _ALPHA0, _DT0, 0, 0
        while True:
            reached = self.at_saddle
            if stop(forces, steps):
                if not self.last_predicted:
                    break
                # A predicted force never ends a relaxation: the exact force
                # at the same positions decides again.
                self.at_saddle = reached
                energy, forces = self.evaluate(
                    x, move, (dt, alpha, v.copy()), exit_check=True
                )
                continue
            f = forces if direction is None else forces - self.along(forces, direction)
            if velocity_direction is not None and steps > 0:
                v = v - self.along(v, velocity_direction)
            steps += 1
            power = self.vec.dot(v, f)
            if power > 0:
                f_sq = self.vec.dot(f, f)
                mix_v = 1.0 - alpha
                mix_f = (
                    alpha * math.sqrt(self.vec.dot(v, v) / f_sq)
                    if f_sq > 1e-20
                    else 0.0
                )
                if steps - last_negative > delaystep:
                    dt = min(_DT_GROW * dt, _DT_MAX)
                    alpha *= _ALPHA_SHRINK
                dtv = self.bounded_dt(dt, v)
                v = mix_v * (v + dtv * _FTM2V * f * self.inv_mass) + mix_f * f
                x = x + dtv * v
            else:
                last_negative = steps
                if steps >= delaystep:
                    alpha = _ALPHA0
                x, v, dt = self.restart_fire(x, v, f, dt, shrink=steps >= delaystep)
            energy, forces = self.evaluate(x, move, (dt, alpha, v.copy()))
        return x, energy, forces, dt

    def against(self, e: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Point ``e`` against the force ``f`` (block_lanczos.f90:79)."""
        return -math.copysign(1.0, self.vec.dot(f, e)) * e

    def lanczos(
        self, x0: np.ndarray, f0: np.ndarray, v_in: np.ndarray, push_dir: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return lowest curvature (eV/Å²), oriented mode, return point and last probe force."""
        vec, disp = self.vec, self.opt.lanczos_disp
        lowest, size = self.lowest_previous, self.nlanc
        basis = [v_in / vec.norm(v_in)]
        alphas: list[float] = []
        betas: list[float] = []
        eigvec = self.against(v_in, f0)
        f0_au, disp_au = f0 * _F2AU, disp * _L2AU
        x = self.displace(x0, disp * basis[0])
        k = 0
        while True:
            k += 1
            shown = lowest if lowest == _UNSET else lowest * _AU2H
            _, f = self.evaluate(x, "lanczos", (shown, eigvec.copy()))
            q = -(f * _F2AU - f0_au) / disp_au
            alpha = vec.dot(basis[k - 1], q)
            alphas.append(alpha)
            lowest_old = lowest
            if k == 1:
                # One eigenvalue, and the eigenvector is left as it was.
                lowest = alpha
                floor = self.nlanc_min
            else:
                h = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
                values, vectors_h = np.linalg.eigh(h)
                lowest = float(values[0])
                eigvec = sum(c * b for c, b in zip(vectors_h[:, 0], basis, strict=True))
                if vec.dot(eigvec, push_dir) < 0:
                    eigvec = -eigvec
                floor = self.nlanc_min - 1
            if (
                k >= floor
                and lowest_old != 0.0
                and abs((lowest - lowest_old) / lowest_old)
                <= self.opt.lanczos_eval_conv_thr
            ):
                size = k
            # pARTn's v1: the next basis vector, or zero to go back to x0.
            target = np.zeros_like(x0)
            if k < size:
                v = q - alpha * basis[k - 1]
                if k > 1:
                    v = v - betas[-1] * basis[k - 2]
                    for b in basis[: k - 1]:
                        v = v - vec.dot(v, b) * b
                v_norm = vec.norm(v)
                if v_norm >= _LANCZOS_BREAKDOWN or (k == 1 and v_norm > 0):
                    target = v / v_norm
                    basis.append(target)
                    betas.append(v_norm if k == 1 else vec.dot(q, target))
                else:
                    # pARTn moves along the small vector but stores a zero basis
                    # vector and a zero beta (lanczos.f90:257); at its first
                    # probe it has no test and divides by zero.
                    target = v
                    basis.append(np.zeros_like(x0))
                    betas.append(0.0)
            eigvec = self.against(eigvec, f)
            x = self.displace(x, disp * (target - basis[k - 1]))
            if k >= size:
                self.lowest_previous = lowest
                return lowest * _AU2H, eigvec, x, f

    def next_perp_limit(self) -> None:
        """Go to the next out-of-basin limit (nperp_limitation_step(1))."""
        if self.nperp_step == 1:
            self.limits[0] = self.nperp_now
        self.nperp_step += 1
        self.nperp_now = self.limits[min(self.nperp_step, len(self.limits)) - 1]

    def basin_done(self, _forces: np.ndarray, steps: int) -> bool:
        """Return True at the basin's perpendicular step limit."""
        return self.nperp_now > -1 and steps >= self.nperp_now

    def climb_done(self, forces: np.ndarray, steps: int) -> bool:
        """Stop at the saddle, step limit, force crossover or alignment threshold."""
        o = self.opt
        if self.measure(forces) < o.forc_thr:
            self.at_saddle = True
            return True
        if self.nperp_now >= 0 and steps >= self.nperp_now:
            return True
        parallel = self.along(forces, self.push)
        if not (o.nsmooth > 0 and self.ismooth <= o.nsmooth) and self.measure(
            forces - parallel
        ) < self.measure(parallel):
            return True
        # C4: the path from the start in the engine's positions, no minimum
        # image, against pARTn's push in bohr.
        path = self.held - self.held_start
        length = self.vec.norm(path)
        return (
            self.turned < _ALIGNMENT_TURNED
            and length > 0
            and abs(self.vec.dot(path, self.push) / (length * _B2A))
            < _ALIGNMENT_PERPENDICULAR
        )

    def relaxed(self, forces: np.ndarray, steps: int) -> bool:
        """Return True once a relaxation to a minimum has converged."""
        return steps > 0 and self.measure(forces) < self.opt.forc_thr

    def downhill(
        self, base: np.ndarray, step: np.ndarray
    ) -> tuple[np.ndarray, float, np.ndarray, float]:
        """Displace ``base`` by ``step`` and relax to a minimum."""
        x = self.displace(base, step)
        energy, f = self.evaluate(x, "over")
        return self.fire((x, energy, f), None, self.relaxed)

    def search(self) -> DimerResult:
        """Climb to the saddle, then push over it to both minima."""
        o, vec = self.opt, self.vec
        f, eigvec = self.draw_start()
        saddle, e_saddle, lowest, eigvec = self.climb(f, eigvec)
        offset = _minimum_image(saddle - self.x_start, self.cell, self.pbc)
        mode = eigvec / vec.norm(eigvec)
        self.found = dict(
            saddle_positions=_wrap_result_positions(saddle, self.cell, self.pbc),
            e_saddle=e_saddle,
            curvature=lowest,
            mode=-mode if vec.dot(mode, offset) < 0 else mode,
            force_calls_saddle=self.calls,
            delr_sad=vec.norm(offset),
        )
        if o.stop_at_saddle:
            # pARTn's saddle end with lpush_final = .false. (artn.f90:576).
            return self.result(None, **self.found, force_calls_total=self.calls)
        push = o.eigen_step_size * o.push_over * _PUSH_OVER_FACTOR * eigvec
        x_min1, e_min1, f_min1, dt = self.downhill(saddle, push)
        self.found.update(
            min1_positions=_wrap_result_positions(x_min1, self.cell, self.pbc),
            e_min1=e_min1,
            delr1=vec.norm(_minimum_image(x_min1 - self.x_start, self.cell, self.pbc)),
        )
        # ARTn restores tau_sad and zeroes v at min1 (artn.f90:661-680,
        # move_mode.f90:148-156). The fix keeps FIRE's dt at irelax == 0.
        # Its next step therefore starts at the saddle using min1's force.
        back, v, dt = self.restart_fire(
            saddle, np.zeros_like(saddle), f_min1, dt, shrink=True
        )
        self.evaluate(back, "relax", (dt, _ALPHA0, v), restored_energy=e_saddle)
        x_min2, e_min2, _, _ = self.downhill(back, -push)
        return self.result(
            None,
            **self.found,
            min2_positions=_wrap_result_positions(x_min2, self.cell, self.pbc),
            e_min2=e_min2,
            delr2=vec.norm(_minimum_image(x_min2 - self.x_start, self.cell, self.pbc)),
            force_calls_total=self.calls,
        )

    def draw_start(self) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the start; return its force and the first Lanczos vector."""
        o, vec, n_atoms = self.opt, self.vec, self.n_atoms
        self.e_start, f = self.evaluate(self.x_start, "start")
        rng = (
            None
            if o.recorded_draws_only
            else np.random.Generator(np.random.PCG64(self.seed))
        )
        pushed, mobile = vec.draw_orders(self.start, o.push_mode, o.push_dist_thr)
        if not pushed.total:
            raise _Failed("empty_push")
        push = (
            np.zeros((n_atoms, 3))
            if rng is None
            else pushed.draw(rng, n_atoms, push=True)
        )
        if o.initial_push is not None:
            push.fill(0)
            push[pushed.rows] = np.asarray(o.initial_push, dtype=float)[pushed.rows]
        push *= o.push_step_size / vec.norm(push)
        eigvec = (
            np.zeros((n_atoms, 3))
            if rng is None
            else mobile.draw(rng, n_atoms, push=False)
        )
        if o.first_lanczos_vector is not None:
            eigvec = np.array(o.first_lanczos_vector, dtype=float)
        # The perpendicular step limit in force and its place in the list, the
        # blend counter and ends, the new chances taken, and the last block's
        # eigenvector with its overlap with the one before (a1).
        self.rng, self.pushed, self.push = rng, pushed, push
        self.nperp_now = self.limits[0] if o.nperp_start is None else o.nperp_start
        self.nperp_step = 1
        self.ismooth, self.inewchance = 0, 0
        self.blend_from: Optional[np.ndarray] = None
        self.blend_to: Optional[np.ndarray] = None
        self.turned = 0.0
        self.old_lanczos_vec = (
            np.zeros_like(eigvec)
            if o.zero_old_lanczos_vec
            else eigvec / vec.norm(eigvec)
        )
        self.push_initial = push.copy()
        self.chance_pushes = iter(o.new_chance_pushes or ())
        self.held_start = self.held
        return f, eigvec

    def climb(
        self, f: np.ndarray, eigvec: np.ndarray
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Climb to the saddle; return it, its energy, eigenvalue and eigenvector."""
        x, energy = self.x_start.copy(), self.e_start
        in_basin, pushes = True, 0
        # With ninit = 0 the first Lanczos runs at the start (block_pushinit.f90:35).
        skip_push = self.opt.ninit == 0
        while not self.at_saddle:
            if in_basin and not skip_push:
                x = self.displace(x, self.push)
                energy, f = self.evaluate(x, "init")
                pushes += 1
                x, energy, f, _ = self.fire((x, energy, f), self.push, self.basin_done)
                if self.inewchance == 0:
                    self.nperp_now = self.limits[0]
                if pushes < self.opt.ninit:
                    continue
            skip_push = False
            lowest, eigvec, x, f_probe = self.lanczos(x, f, eigvec, self.push)
            self.turned = abs(self.vec.dot(eigvec, self.old_lanczos_vec))
            self.old_lanczos_vec = eigvec
            # pARTn decides at the last probe, before the move back is
            # evaluated (block_lanczos.f90:121); a lost eigenvalue stops there.
            if lowest < self.opt.eigval_thr or (not in_basin and lowest < 0):
                in_basin = False
            else:
                if not in_basin and lowest > 0:
                    self.new_chance(f_probe)
                in_basin = True
                self.nperp_step = 1
            energy, f = self.evaluate(x, "lanczos", (lowest, eigvec.copy()))
            if in_basin:
                continue
            x, energy, f = self.push_out(x, f, eigvec, lowest)
        return x, energy, lowest, eigvec

    def new_chance(self, f_probe: np.ndarray) -> None:
        """Take a new chance or fail (block_lanczos.f90:144-161)."""
        o, vec = self.opt, self.vec
        if self.inewchance >= o.nnewchance:
            raise _Failed("eigenvalue_lost")
        self.nperp_step, self.nperp_now = 1, self.limits[0]
        self.inewchance += 1
        self.ismooth = 0
        push = next(self.chance_pushes, None)
        if push is None:
            if self.rng is None:
                raise _Failed("recorded_draws_exhausted")
            draw = self.pushed.draw(self.rng, self.n_atoms, push=True)
            draw *= self.push_initial
            draw /= vec.norm(draw)
            push = (
                1.0 - o.alpha_mix_cr
            ) * self.push_initial + o.alpha_mix_cr * o.push_step_size * draw
            push = (
                -math.copysign(1.0, vec.dot(f_probe, push))
                * push
                / vec.norm(push)
                * o.push_step_size
            )
        else:
            push = np.array(push, dtype=float)
        self.push = push

    def push_out(
        self, x: np.ndarray, f: np.ndarray, eigvec: np.ndarray, lowest: float
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Push uphill, blending the basin push in bohr with the first mode for nsmooth steps."""
        o, vec = self.opt, self.vec
        self.ismooth += 1
        if o.nsmooth > 0 and self.ismooth <= o.nsmooth:
            block = "SMTH"
            if self.ismooth == 1 or self.blend_from is None:
                self.blend_from, self.blend_to = self.push / _B2A, eigvec
            s = self.ismooth / (o.nsmooth + 1)
            climb = (1.0 - s) * self.blend_from - math.copysign(
                1.0, vec.dot(f, self.blend_to)
            ) * s * self.blend_to
            if self.ismooth == o.nsmooth:
                self.blend_from = self.blend_to = None
        else:
            block = "EIGN"
            climb = eigvec
        f_para = vec.dot(f, climb)
        step = -math.copysign(1.0, f_para) * min(
            o.eigen_step_size, abs(f_para) / max(abs(lowest), _CURVATURE_FLOOR)
        )
        x = self.displace(x, climb * step)
        self.push = climb * _B2A
        energy, f = self.evaluate(x, "eigen", (block,))
        x, energy, f, _ = self.fire((x, energy, f), self.push, self.climb_done, eigvec)
        if not self.at_saddle:
            self.next_perp_limit()
        return x, energy, f


def py_artn_search(
    start: SearchStart,
    seed: int,
    energy_and_forces: EnergyAndForces,
    /,
    **options: Any,
) -> DimerResult:
    """Find a saddle and, unless ``stop_at_saddle`` is set, its two minima.

    Parameters
    ----------
    start : SearchStart
        Unwrapped positions (N, 3) and cell rows (3, 3) in Å, periodic
        axes (3,), movable mask (N,) and central atom index. Frozen atoms
        contribute neither forces nor random draws.
    seed : int
        Seeds the initial push, first Lanczos direction and new chances.
    energy_and_forces : callable
        Given unwrapped (N, 3) positions in Å, return energy in eV and
        (N, 3) forces in eV/Å. Optional third output gives engine positions
        for the alignment test, which uses the path without minimum images.
    **options
        Search settings default to the corresponding ``[pARTn]`` fields
        in :class:`pykmc.config.PartnConfig`. Direct calls check only a
        subset of the model constraints.

    Other Parameters
    ----------------
    push_mode, push_dist_thr, push_step_size
        Push the central atom (``list``) or movable atoms within the radius
        (``rad``, Å). The push has 3N norm ``push_step_size`` in Å.
    ninit, nnewchance, alpha_mix_cr
        Count initial pushes before Lanczos (zero starts with Lanczos).
        A lost negative mode permits up to ``nnewchance`` new pushes with
        random fraction ``alpha_mix_cr``.
    lanczos_min_size, lanczos_max_size, lanczos_disp, lanczos_eval_conv_thr
        Probe spacing is in Å. The basis has at most three vectors per
        movable atom. Relative eigenvalue convergence uses the effective
        minimum size on probe one and that size minus one thereafter.
        A completed block takes one more evaluation back at its origin.
    eigval_thr, eigen_step_size, nsmooth, push_over
        Leave the basin below ``eigval_thr`` (eV/Å²). The uphill step (Å)
        is capped by ``eigen_step_size``. Blend the first ``nsmooth`` pushes
        with mode weight k / (nsmooth + 1). The push past the saddle has
        length ``0.8 * eigen_step_size * push_over`` before displacement scaling.
    nperp, nperp_limitation
        See :func:`perp_limits`. An unlimited basin relaxation can exhaust
        the force budget before the next Lanczos block.
    forc_thr, convergence_property
        At a saddle or minimum the largest absolute component (``maxval``)
        or 3N norm (``norm``) must fall below ``forc_thr`` in eV/Å.
    nevalf_max
        Evaluation number ``nevalf_max`` fails even at a saddle.
    masses, fire_step_scale, dmax
        FIRE divides masses ((N,), default 1 amu each) by ``fire_step_scale``.
        The component limit (Å) is at least ``push_step_size``. Displacement
        moves are independent of mass and scale.
    vectors
        Whole-system reductions, local by default.
    initial_push, first_lanczos_vector, new_chance_pushes
        Replay with (N, 3) arrays. The initial push is masked and rescaled.
        The first Lanczos vector is unmasked and can move frozen atoms.
        New-chance pushes are used in sequence as supplied, in Å.
    recorded_draws_only, nperp_start, zero_old_lanczos_vec
        Recorded draws require both initial vectors and fail on exhaustion.
        Replay can override the first relaxation limit without replacing the
        list and compare the first mode with zero for the alignment test.
    observe
        Called before each evaluation with the move and state. FIRE gives
        (dt, alpha, velocities), Lanczos gives (curvature, mode), and uphill
        pushes give (``"SMTH"``,) or (``"EIGN"``,). Other moves give None.
    force_predictor
        Default ``exact``. On one rank, ``reuse`` or ``chemgp`` can predict
        perpendicular forces. An exact evaluation decides the exit. Predicted
        evaluations count toward both the total and ``force_calls_predicted``.

    Returns
    -------
    DimerResult
        Positions wrap only on periodic axes. Minimum 1 follows the last
        Lanczos direction and minimum 2 its opposite. Either can be the start.
        The reported mode points toward the saddle from the start. Curvature
        and mode come from the last block. ``delr_sad`` is the 3N minimum-image
        displacement norm in Å. With ``stop_at_saddle``, both counts end there.
        Failures include an empty push, lost mode, exhausted replay,
        nonfinite forces, a rise above 80 Ry from the start or exhaustion
        of the force budget. Unknown options raise TypeError,
        invalid inputs can raise ValueError and callback errors propagate.

    """
    return _ArtnSearch(start, seed, energy_and_forces, options).run()


class RefineAttempt(NamedTuple):
    """Record one attempt, including predicted evaluations in the force count.

    A saddle has no failure reason even if its 3N minimum-image distance
    ``delr_sad`` (Å) later excludes it.
    """

    seed: int
    reason: Optional[str]
    delr_sad: Optional[float]
    force_calls: int
    force_calls_predicted: int = 0


class RefineResult(NamedTuple):
    """Report the accepted saddle or the last failure, with attempts in seed order.

    Saddle positions (N, 3) in Å wrap on periodic axes. The barrier is
    ``e_saddle - e_start`` in eV and curvature is in eV/Å². A saddle at or
    beyond the distance limit gives ``far_saddle`` and retains its distance.
    The total counts predicted evaluations and any exact minimum evaluation.
    Only worker operations report pre-relaxation iterations.
    """

    success: bool
    reason: Optional[str]
    saddle_positions: Optional[np.ndarray]
    e_saddle: Optional[float]
    e_start: Optional[float]
    barrier: Optional[float]
    curvature: Optional[float]
    delr_sad: Optional[float]
    attempts: tuple[RefineAttempt, ...]
    force_calls: int
    prerelax_iterations: Optional[int] = None
    force_calls_predicted: int = 0


def py_artn_refine(
    start: SearchStart,
    seeds: Sequence[int],
    energy_and_forces: EnergyAndForces,
    *,
    delr_sad_thr: float = 0.4,
    minimum: Optional[np.ndarray] = None,
    **options: Any,
) -> RefineResult:
    """Accept the first saddle strictly within ``delr_sad_thr`` Å of the start.

    Use :func:`py_artn_search` geometry, callback and options, starting
    from the reference saddle with surrounding atoms relaxed. Each seed
    starts a fresh attempt that stops at the saddle. An optional sequence
    ``attempt_options`` overrides common options for the corresponding
    attempts. Supply at least one seed and at most one mapping per seed.

    Give exactly one of ``e_start`` (eV) or ``minimum`` ((N, 3) positions
    in Å). The callback evaluates the minimum only after acceptance.
    A nonfinite reference energy returns ``non_finite_force`` without a
    barrier. Invalid attempt counts or energy choices raise ValueError.
    """
    e_start: Optional[float] = options.pop("e_start", None)
    attempt_options: Optional[Sequence[Mapping[str, Any]]] = options.pop(
        "attempt_options", None
    )
    if (e_start is None) == (minimum is None):
        raise ValueError("give exactly one of e_start and minimum")
    seeds = [int(seed) for seed in seeds]
    extra = list(attempt_options or ())
    if not seeds or len(extra) > len(seeds):
        raise ValueError(
            "need a seed per attempt and no more attempt options than seeds"
        )
    if "stop_at_saddle" in options:
        raise ValueError("refinement always stops at the saddle")
    attempts: list[RefineAttempt] = []
    for k, seed in enumerate(seeds):
        given = {**options, **(extra[k] if k < len(extra) else {})}
        raw = py_artn_search(
            start,
            seed,
            energy_and_forces,
            stop_at_saddle=True,
            **given,
        )
        attempts.append(
            RefineAttempt(
                seed,
                raw.reason,
                raw.delr_sad,
                raw.force_calls_total,
                raw.force_calls_predicted or 0,
            )
        )
        if raw.success and raw.delr_sad < delr_sad_thr:
            break
    calls = sum(attempt.force_calls for attempt in attempts)
    failed = RefineResult(
        success=False,
        reason=None,
        saddle_positions=None,
        e_saddle=None,
        e_start=e_start,
        barrier=None,
        curvature=None,
        delr_sad=raw.delr_sad,
        attempts=tuple(attempts),
        force_calls=calls,
        force_calls_predicted=sum(a.force_calls_predicted for a in attempts),
    )
    if not (raw.success and raw.delr_sad < delr_sad_thr):
        return failed._replace(reason="far_saddle" if raw.success else raw.reason)
    if minimum is not None:
        e_start = float(energy_and_forces(np.array(minimum, dtype=float))[0])
        calls += 1
    assert e_start is not None and raw.e_saddle is not None
    if not math.isfinite(e_start):
        # The search checks every energy it takes; the start energy is outside
        # it. Only the energy is checked: it is the same on every rank.
        return failed._replace(
            reason="non_finite_force", e_start=None, force_calls=calls
        )
    return failed._replace(
        success=True,
        saddle_positions=raw.saddle_positions,
        e_saddle=raw.e_saddle,
        e_start=e_start,
        barrier=raw.e_saddle - e_start,
        curvature=raw.curvature,
        force_calls=calls,
    )
