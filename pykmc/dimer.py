# The dimer method in this module is ported from SEAKMC_py
# (https://github.com/SEAKMC/SEAKMC_py_parallel, seakmc_p/spsearch/SPSearch.py,
# class Dimer, and its dynamic active volume from class SPSearch; source file
# header: author Tao Liang, Copyright 2021), which is distributed under the
# following licence:
#
# BSD 3-Clause License
#
# Copyright (c) 2026 Haixuan Xu and Tao Liang
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Find a saddle and relax both endpoints using an energy and force callback.

The SEAKMC dimer uses one image and extrapolates the other from the centre.
Dynamic active volume (DAV) reweights the mode on movable atoms only.

References
----------
T. Liang and H. Xu, Comput. Mater. Sci. 228, 112354 (2023).
G. Henkelman and H. Jónsson, J. Chem. Phys. 111, 7010 (1999).
A. Heyden, A. T. Bell and F. J. Keil, J. Chem. Phys. 123, 224101 (2005).

"""

import math
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple, Optional

import numpy as np

from .config import DimerConfig

__all__ = ["DimerResult", "SearchStart", "dimer_search"]

# Rotation stops when the rotational force is below this (SEAKMC FMin4Rot), eV/Å².
_ROTATION_CONVERGED = 1e-3
# Rotation stops after a rotation that started below this (SEAKMC FThres4Rot), eV/Å².
_ROTATION_THRESHOLD = 0.1
# Line-search rotations per translation step (SEAKMC NMax4Rot).
_MAX_ROTATIONS = 3
# An effective force with a smaller 3N norm gives no direction to move, eV/Å.
_ZERO_FORCE = 1e-10
# Displacements along the mode tried when the start is stationary.
_MAX_KICKS = 3

# Saddle order check at the converged centre.
# A second curvature below minus this is a second unstable direction, eV/Å².
_ORDER_TOLERANCE = 1e-2
# The lowest Ritz value counts as converged once successive values agree to
# this fraction of its size, or to _ORDER_CONVERGED * _ORDER_TOLERANCE.
_ORDER_CONVERGED = 1e-2

# Dynamic active volume, SEAKMC's HandleVN defaults.
# DAV acts once more than this many translation steps are done (IgnoreSteps).
_DAV_IGNORE_STEPS = 4
# Per-atom value ln(|N_i|**_DAV_POWER + exp(_DAV_FLOOR)) (PowerOnV, MinValue4LOGV).
_DAV_POWER = 4
_DAV_FLOOR = -20.0
# Below this range of the value every weight is one (MinSpan4LOGV).
_DAV_MIN_RANGE = 4.0
# The sigmoid's argument runs over this many units across the range (XRange4LOGV).
_DAV_SIGMOID_RANGE = 20.0
# The sigmoid is centred this fraction of the range above its bottom (Ratio4Zero4LOGV).
_DAV_CENTRE = 0.2

EnergyAndForces = Callable[[np.ndarray], tuple[float, np.ndarray]]


class DimerResult(NamedTuple):
    """Saddle and endpoints in input atom order, with unreached fields set to ``None``.

    Positions are (N, 3) arrays in Å, wrapped along periodic axes only.
    The 3N unit mode points from the start towards the saddle centre and
    vanishes on frozen atoms. Minima 1 and 2 follow pushes against and along
    the mode, respectively. Distances from the start are minimum-image 3N
    norms in Å. Energies are in eV and curvature is in eV/Å².

    The saddle count includes the order check or the calls up to failure.
    The total includes both endpoint relaxations. Dimer leaves the Python
    ARTn fields ``delr_sad`` and ``force_calls_predicted`` unset.
    """

    success: bool
    reason: Optional[str]
    saddle_positions: Optional[np.ndarray]
    min1_positions: Optional[np.ndarray]
    min2_positions: Optional[np.ndarray]
    e_start: Optional[float]
    e_saddle: Optional[float]
    e_min1: Optional[float]
    e_min2: Optional[float]
    delr1: Optional[float]
    delr2: Optional[float]
    curvature: Optional[float]
    mode: Optional[np.ndarray]
    force_calls_saddle: int
    force_calls_total: int
    seed: int
    delr_sad: Optional[float] = None
    force_calls_predicted: int = 0


class SearchStart(NamedTuple):
    """Geometry in input atom order for a saddle search.

    Positions (N, 3) and cell rows (3, 3) are in Å. Periodicity (3,) refers
    to cell axes and the movable mask (N,) selects atoms. The central atom
    indexes the full system. Only drivers building a force instance use
    ``types``, one entry per full-system atom.
    """

    positions: np.ndarray
    cell: np.ndarray
    pbc: np.ndarray
    movable: np.ndarray
    central_atom: int
    types: Optional[np.ndarray] = None


class _Failed(Exception):
    """The search stops with the reason given."""


class _Search:
    """Track the start, options, force calls and result of one saddle search."""

    defaults: dict  # every option the search takes, with its default
    predicted_calls: Optional[int] = None

    def __init__(
        self,
        start: SearchStart,
        seed: int,
        energy_and_forces: Callable,
        options: dict,
    ) -> None:
        unknown = sorted(set(options) - set(self.defaults))
        if unknown:
            raise TypeError(f"unexpected search options: {', '.join(unknown)}")
        self.opt = SimpleNamespace(**{**self.defaults, **options})
        self.x_start = np.array(start.positions, dtype=float)
        self.n_atoms = n_atoms = len(self.x_start)
        full_size = self.atom_count(n_atoms)
        self.cell = np.asarray(start.cell, dtype=float)
        self.pbc = np.asarray(start.pbc, dtype=bool)
        self.mask = np.asarray(start.movable, dtype=bool)
        if self.x_start.shape != (n_atoms, 3) or full_size == 0:
            raise ValueError("positions must be a non-empty (N, 3) array")
        if (
            self.cell.shape != (3, 3)
            or self.pbc.shape != (3,)
            or self.mask.shape != (n_atoms,)
        ):
            raise ValueError("cell must be (3, 3), pbc (3,) and movable (N,)")
        if not 0 <= start.central_atom < full_size:
            raise ValueError("central_atom is not an atom index")
        self.central_atom = start.central_atom
        self.start = start._replace(
            positions=self.x_start, cell=self.cell, pbc=self.pbc, movable=self.mask
        )
        self.check_options()
        self.seed = seed
        self.energy_and_forces = energy_and_forces
        self.calls = 0
        self.e_start: Optional[float] = None
        self.found: dict = {}

    def atom_count(self, n_atoms: int) -> int:
        """Return the number of atoms in the system, given the N held here."""
        return n_atoms

    def check_options(self) -> None:
        """Validate the search options before drawing the starting mode."""
        raise NotImplementedError

    def search(self) -> DimerResult:
        """Run the search or raise :class:`_Failed` with its failure reason."""
        raise NotImplementedError

    def run(self) -> DimerResult:
        """Run the search and return its result, a failure included."""
        try:
            return self.search()
        except _Failed as failure:
            return self.result(str(failure), **self.found)

    def result(self, reason: Optional[str], **found: object) -> DimerResult:
        """Return the result with the counters so far and ``found``."""
        fields: dict = dict.fromkeys(DimerResult._fields)
        fields.update(
            success=reason is None,
            reason=reason,
            e_start=self.e_start,
            force_calls_saddle=self.calls,
            force_calls_total=self.calls,
            seed=self.seed,
            force_calls_predicted=self.predicted_calls,
        )
        fields.update(found)
        return DimerResult(**fields)


class _DimerSearch(_Search):
    """One dimer search."""

    defaults = {
        **DimerConfig.model_construct().model_dump(
            exclude={
                "reuse_neighbor_list",
                "local_system",
                "force_backend",
                "local_system_margin",
            }
        ),
        "push_off": 0.1,
        "max_translations": 1000,
        "max_minimisation_steps": 5000,
        "min_translations": 5,
        "remove_translation": False,
        "known_saddles": (),
        "angle_max_displacement": None,
        "ras_ranks": None,
    }

    def __init__(
        self,
        start: SearchStart,
        seed: int,
        energy_and_forces: EnergyAndForces,
        options: dict,
    ) -> None:
        super().__init__(start, seed, energy_and_forces, options)
        o = self.opt
        if o.angle_check:
            if not 0.0 < o.angle_cut <= 180.0 or o.angle_check_steps < 1:
                raise ValueError(
                    "angle_cut must be in (0, 180] and angle_check_steps positive"
                )
            o.known_saddles = tuple(np.asarray(v, dtype=float) for v in o.known_saddles)
            if any(
                v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
                for v in o.known_saddles
            ):
                raise ValueError(
                    "known saddle displacements must be finite (N, 3) arrays"
                )
            if (
                o.angle_max_displacement is not None
                and not o.angle_max_displacement > 0
            ):
                raise ValueError("angle_max_displacement must be positive")
        self.ras_weights = None
        if o.dav and o.dav_ras_ratio is not None:
            self.ras_weights = _ras_weights(self.start, o.dav_ras_ratio, o.ras_ranks)
        self.weight = self.mask[:, None].astype(float)

    def check_options(self) -> None:
        """Validate the starting direction, convergence and translation steps."""
        o = self.opt
        if o.start not in ("local", "region"):
            raise ValueError(f"unknown start {o.start!r}")
        if o.start == "local" and o.start_radius is None:
            raise ValueError("start='local' needs start_radius")
        if o.start_radius is not None and o.start_radius <= 0:
            raise ValueError("start_radius must be positive")
        if o.convergence not in ("max_component", "norm"):
            raise ValueError(f"unknown convergence measure {o.convergence!r}")
        self.check_steps()

    def check_steps(self) -> None:
        """Check the translation step, its decay and the step options."""
        o = self.opt
        if not 0 < o.trial_step < o.max_step:
            raise ValueError("need 0 < trial_step < max_step")
        if o.step_decay not in ("fixed", "staircase", "exponential"):
            raise ValueError("unknown translation step decay")
        steps, rate = o.decay_steps, o.decay_rate
        if steps < 1 or int(steps) != steps or not 0 < rate <= 1:
            raise ValueError(
                "need a positive integer decay_steps and 0 < decay_rate <= 1"
            )
        if not math.isfinite(o.min_trial_step) or o.min_trial_step <= 0:
            raise ValueError("min_trial_step must be positive and finite")
        if not math.isfinite(o.horizon_energy):
            raise ValueError("horizon_energy must be finite")
        relax = o.perpendicular_relaxation
        if not math.isfinite(relax) or relax < 0:
            raise ValueError("perpendicular_relaxation must be nonnegative and finite")
        step = o.negative_curvature_step
        if step is not None and not (math.isfinite(step) and step > 0):
            raise ValueError("negative_curvature_step must be positive and finite")

    def check_angle(self, k: int, point: np.ndarray) -> None:
        """Stop at an angle checkpoint that finds a known saddle direction."""
        o = self.opt
        if k >= o.min_translations and k > 0 and k % o.angle_check_steps == 0:
            reason = _angle_stop_reason(
                (point - self.x_start)[self.mask],
                o.known_saddles,
                o.angle_cut,
                o.angle_max_displacement,
            )
            if reason is not None:
                raise _Failed(reason)

    def evaluate(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Count a force evaluation and zero the frozen atoms' forces."""
        self.calls += 1
        energy, forces = self.energy_and_forces(x.copy())
        forces = np.asarray(forces, dtype=float)
        if forces.shape != (self.n_atoms, 3):
            raise ValueError("energy_and_forces must return (N, 3) forces")
        if not (np.isfinite(energy) and np.all(np.isfinite(forces))):
            raise _Failed("non_finite_force")
        return float(energy), forces * self.weight

    def measure(self, forces: np.ndarray) -> float:
        """Return the convergence measure of ``forces``."""
        if self.opt.convergence == "max_component":
            return float(np.max(np.abs(forces)))
        return float(np.linalg.norm(forces))

    def untranslated(self, v: np.ndarray) -> np.ndarray:
        """Remove the net translation when ``remove_translation`` applies."""
        # The rotational force is projected too, so every orientation the
        # dimer tries stays free of translation.
        return v - v.mean(axis=0) if self.translation_free else v

    def search(self) -> DimerResult:
        """Climb to the saddle, check its order and relax both sides."""
        o = self.opt
        self.e_start, f_start = self.evaluate(self.x_start)
        self.draw_start()
        saddle, e_saddle, self.f_saddle = self.climb(f_start)
        mode, curvature = self.mode, self.curvature
        if np.vdot(mode, saddle - self.x_start) < 0:
            mode = -mode
        self.mode, self.saddle = mode, saddle
        self.found = dict(
            saddle_positions=_wrap(saddle, self.cell, self.pbc),
            e_saddle=e_saddle,
            curvature=curvature,
            mode=mode,
        )
        # Saddle order: the dimer shows one negative curvature; a second
        # unstable direction can survive both relaxations. The mode and
        # the weighted forces are zero on frozen atoms, so ``project`` is too.
        if not o.seakmc_acceptance:
            second = _second_curvature(
                self.hessian_product,
                self.project,
                mode,
                curvature,
                self.rng.standard_normal(saddle.shape),
                o.order_max_iterations,
                support=None if self.mask.all() else self.mask,
            )
            if second is None:
                raise _Failed("saddle_order_unverified")
            if second < -_ORDER_TOLERANCE:
                raise _Failed("higher_order_saddle")
        self.found["force_calls_saddle"] = self.calls
        minima = []
        for sign in (-1.0, 1.0):
            x_min, e_min, converged = _fire(
                self.evaluate,
                saddle + sign * o.push_off * mode,
                self.measure,
                o.force_tolerance,
                o.max_minimisation_steps,
            )
            if not converged:
                raise _Failed("minimisation_not_converged")
            minima.append((x_min, e_min))
        (x_min1, e_min1), (x_min2, e_min2) = minima
        return self.result(
            None,
            **self.found,
            min1_positions=_wrap(x_min1, self.cell, self.pbc),
            min2_positions=_wrap(x_min2, self.cell, self.pbc),
            e_min1=e_min1,
            e_min2=e_min2,
            delr1=_distance(x_min1, self.x_start, self.cell, self.pbc),
            delr2=_distance(x_min2, self.x_start, self.cell, self.pbc),
            force_calls_total=self.calls,
        )

    def draw_start(self) -> None:
        """Draw a local or region mode and project out translation if requested."""
        o = self.opt
        self.rng = np.random.default_rng(self.seed)
        if o.start == "local":
            offsets = _minimum_image(
                self.x_start - self.x_start[self.central_atom], self.cell, self.pbc
            )
            selected = self.mask & (np.linalg.norm(offsets, axis=1) <= o.start_radius)
        else:
            selected = self.mask.copy()
        if not selected.any():
            raise _Failed("empty_start")
        # With no atom frozen, rigid translation of a translation-invariant
        # system is a zero-curvature mode that the rotation would turn the dimer
        # into (SEAKMC's CenterVN, off there because atoms beyond its buffer are
        # frozen); keep the mode free of it.
        self.translation_free = o.remove_translation and bool(self.mask.all())
        mode = np.zeros((self.n_atoms, 3))
        mode[selected] = self.rng.uniform(-0.5, 0.5, size=(int(selected.sum()), 3))
        mode = self.untranslated(mode)
        mode_norm = float(np.linalg.norm(mode))
        if mode_norm == 0.0:
            raise _Failed("empty_start")
        mode /= mode_norm
        self.mode = mode

    def climb(self, f0: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """Return the saddle, energy and force once the force converges."""
        o = self.opt
        x0, e0 = self.x_start.copy(), self.e_start
        self.f_last = np.zeros_like(x0)  # effective force at the last step's start
        self.search_dir = np.zeros_like(x0)  # conjugate direction
        self.line_curvature = 0.0  # from the last line search (SEAKMC's TRCURV)
        self.in_basin = True  # no step has used a negative curvature yet
        self.horizon = False
        self.kicks = 0  # displacements off a stationary start
        self.curvature = None  # along the mode, from the last rotation
        for step in range(o.max_translations):
            self.step = step
            if step > 0:
                e0, f0 = self.evaluate(x0)
            if o.angle_check:
                self.check_angle(step, x0)
            if step >= o.min_translations and self.measure(f0) < o.force_tolerance:
                if o.seakmc_acceptance and self.curvature is not None:
                    return x0, e0, f0
                self.mode, self.curvature, exact, _, _ = self.rotate(x0, f0, self.mode)
                if not exact:
                    _, f1 = self.evaluate(x0 + o.separation * self.mode)
                    _, self.curvature = _rotational_force(
                        f0, f1, self.mode, o.separation
                    )
                if self.curvature >= 0 and not o.seakmc_acceptance:
                    raise _Failed("positive_curvature")
                return x0, e0, f0
            x0 = self.translate(x0, f0, step)
        raise _Failed("max_iterations")

    def translate(self, x0: np.ndarray, f0: np.ndarray, step: int) -> np.ndarray:
        """Rotate, then take one conjugate-gradient trial step and a secant step."""
        o = self.opt
        climbing = (
            o.dav
            and self.in_basin
            and self.line_curvature < 0
            and step > _DAV_IGNORE_STEPS
        )
        self.mode, self.curvature, _, image_energy, centre_mode = self.rotate(
            x0, f0, self.mode, climbing, o.measured_curvature
        )
        if self.curvature < 0:
            self.in_basin = False
        # Native projects the centre before updating TR_HOR, and the trial after.
        f_eff = _translation_force(f0, centre_mode, self.curvature, self.horizon)
        if o.trans_horizon:
            self.horizon = _translation_horizon(
                self.in_basin,
                self.line_curvature,
                self.curvature,
                image_energy - self.e_start,
                o.horizon_energy,
            )
        # Native NTSITR advances when rotation finishes, before translation.
        trial, maximum = _translation_steps(step + 1, self.curvature, o)

        # First half: Polak-Ribiere direction with Powell restart, then a
        # trial step.
        last_sq = float(np.vdot(self.f_last, self.f_last))
        if last_sq != 0.0 and abs(np.vdot(f_eff, self.f_last)) <= 0.5 * last_sq:
            gamma = float(np.vdot(f_eff, f_eff - self.f_last)) / last_sq
        else:
            gamma = 0.0
        self.search_dir = f_eff + gamma * self.search_dir
        dir_norm = float(np.linalg.norm(self.search_dir))
        if dir_norm < _ZERO_FORCE:
            # A stationary start, such as an atom on a symmetric site,
            # gives no effective force. Before any translation, step off
            # it along the mode (zero on frozen atoms, free of translation
            # when that is removed) and search from there; the start stays
            # the reference for energies and distances.
            if step != self.kicks or self.kicks == _MAX_KICKS:
                raise _Failed("zero_force")
            self.kicks += 1
            return x0 + trial * self.mode
        unit_dir = self.search_dir / dir_norm
        self.f_last = f_eff
        x_trial = x0 + trial * unit_dir
        _, f_trial = self.evaluate(x_trial)
        if o.angle_check:
            self.check_angle(step + 1, x_trial)
        f_eff_trial = _translation_force(
            f_trial, self.mode, self.curvature, self.horizon
        )

        # Second half: secant step along the direction, capped.
        proj0 = float(np.vdot(self.f_last, unit_dir))
        proj1 = float(np.vdot(f_eff_trial, unit_dir))
        self.line_curvature = (proj0 - proj1) / trial
        x0 = x_trial + _secant_step(proj0, proj1, trial, maximum) * unit_dir
        if o.perpendicular_relaxation and not self.horizon and not self.curvature <= 0:
            x0 = _relax_perpendicular(
                x0, f_trial, self.mode, o.perpendicular_relaxation, maximum
            )
        return x0

    def rotate(
        self,
        x0: np.ndarray,
        f0: np.ndarray,
        mode: np.ndarray,
        climbing: bool = False,
        measured: bool = False,
    ) -> tuple[np.ndarray, float, bool, float, np.ndarray]:
        """Return the mode, curvature, exactness, image energy and centre force mode."""
        separation, angle_check = self.opt.separation, self.opt.angle_check
        n_rotations = 0
        while True:
            image = x0 + separation * mode
            image_energy, f1 = self.evaluate(image)
            f_rot, curvature = _rotational_force(f0, f1, mode, separation)
            f_rot = self.untranslated(f_rot)
            f_rot_norm = float(np.linalg.norm(f_rot))
            rotation_done = f_rot_norm < _ROTATION_CONVERGED
            if angle_check:
                self.check_angle(self.step + int(rotation_done), image)
            if rotation_done:
                return mode, curvature, True, image_energy, mode

            # Trial rotation by pi/4 in the plane of the mode and the
            # rotational force.
            direction = f_rot / f_rot_norm
            trial, trial_direction = _rotate(mode, direction, 0.25 * math.pi)
            trial_image = x0 + separation * trial
            trial_energy, f1_trial = self.evaluate(trial_image)
            f_rot_trial, curvature_trial = _rotational_force(
                f0, f1_trial, trial, separation
            )
            f_rot_trial = self.untranslated(f_rot_trial)
            trial_converged = np.linalg.norm(f_rot_trial) < _ROTATION_CONVERGED
            rotation_done = (
                n_rotations + 1 >= _MAX_ROTATIONS or f_rot_norm < _ROTATION_THRESHOLD
            )
            if angle_check:
                # Native NTSITR advances on the image that ends the rotation.
                self.check_angle(
                    self.step + int(trial_converged or rotation_done), trial_image
                )
            if trial_converged:
                # SEAKMC uses the pre-trial mode for the centre force here.
                if measured:
                    return trial, curvature, True, trial_energy, mode
                return trial, curvature_trial, True, trial_energy, trial

            # Rotate to the analytic angle (SEAKMC's fit of the rotational
            # force, written with atan2 so that angle is phi in (0, pi/2]).
            f_rot1 = f_rot_norm
            f_rot2 = float(np.vdot(f_rot_trial, trial_direction))
            phi = 0.5 * math.atan2(f_rot1, -f_rot2)
            mode, _ = _rotate(trial, trial_direction, phi - 0.25 * math.pi)
            if climbing and curvature > 0:
                # DAV; ``curvature`` is still the value measured before this
                # rotation (SEAKMC's ROCURV).
                dav_weights = _dav_weights(mode, self.mask)
                if self.ras_weights is not None:
                    dav_weights = np.minimum(dav_weights, self.ras_weights)
                mode = mode * dav_weights[:, None]
            mode = self.untranslated(mode * self.weight)
            mode /= np.linalg.norm(mode)

            # Curvature along the new mode from the fit
            # c(phi) = a0 + a1 cos 2phi + b1 sin 2phi through c(0), c(pi/4)
            # and dc/dphi(0) = -2 f_rot1.
            b1 = -f_rot1
            a1 = curvature - curvature_trial + b1
            a0 = curvature - a1
            before = curvature
            curvature = a0 + a1 * math.cos(2 * phi) + b1 * math.sin(2 * phi)

            n_rotations += 1
            if rotation_done:
                return (
                    mode,
                    before if measured else curvature,
                    False,
                    trial_energy,
                    mode,
                )

    def project(self, v: np.ndarray) -> np.ndarray:
        """Return ``v`` on the allowed directions, orthogonal to the mode."""
        v = self.untranslated(v * self.weight)
        return v - self.mode * np.vdot(self.mode, v)

    def hessian_product(self, v: np.ndarray) -> np.ndarray:
        """Return the finite-difference Hessian times ``v`` at the saddle."""
        _, f1 = self.evaluate(self.saddle + self.opt.separation * v)
        return (self.f_saddle - f1) / self.opt.separation


def dimer_search(
    start: SearchStart,
    seed: int,
    energy_and_forces: EnergyAndForces,
    /,
    **options: Any,
) -> DimerResult:
    """Find a saddle and relax both sides of its mode with FIRE.

    Pass the geometry, direction seed and callback positionally. The
    callback receives unwrapped (N, 3) positions in Å and returns energy
    in eV and (N, 3) forces in eV/Å. Frozen atoms stay fixed and their
    forces are discarded. A search failure returns a ``DimerResult`` with a
    reason. Invalid input and callback errors can raise exceptions.

    Algorithm keywords use :class:`pykmc.config.DimerConfig` defaults.
    Worker options are excluded. A local start needs ``start_radius`` in Å.
    The core checks angle options only with ``angle_check`` enabled.
    ``known_saddles`` holds signed displacements from this minimum in movable
    atom order, compared over the common prefix. ``angle_max_displacement``
    limits the 3N norm in Å even without previous saddles. ``ras_ranks``
    overrides the 0.3 Å spatial ranking with zero-based movable atom ranks.

    Use ``remove_translation`` for translation-invariant forces when all atoms
    move. ``min_translations=0`` tests the start itself. ``max_translations``
    caps the climb and ``max_minimisation_steps`` caps each relaxation.
    Each side starts ``push_off`` Å from the centre along the mode in 3N space.
    ``seakmc_acceptance`` skips saddle-order and curvature rejection.
    ``measured_curvature`` independently selects the pre-rotation curvature
    for translation.
    """
    return _DimerSearch(start, seed, energy_and_forces, options).run()


def _rotational_force(
    f0: np.ndarray, f1: np.ndarray, mode: np.ndarray, separation: float
) -> tuple[np.ndarray, float]:
    """Extrapolate the opposite image from the centre to get force and curvature."""
    f2 = 2.0 * f0 - f1
    df = f1 - f2
    f_rot = (df - mode * np.vdot(df, mode)) / (2.0 * separation)
    curvature = float(np.vdot(f2 - f1, mode)) / (2.0 * separation)
    return f_rot, curvature


def _second_curvature(
    hessian_product: Callable[[np.ndarray], np.ndarray],
    project: Callable[[np.ndarray], np.ndarray],
    mode: np.ndarray,
    curvature: float,
    start: np.ndarray,
    max_iterations: int,
    support: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Estimate the second curvature in eV/Å² or return None if unresolved."""
    keep = slice(None) if support is None else support

    basis: list[np.ndarray] = []
    products: list[np.ndarray] = []
    # Row i + 1 holds Lanczos vector i's product against the mode and every
    # Lanczos vector; row 0 is the mode's.
    ritz = np.full((1, 1), float(curvature))
    q = project(start)[keep]
    norm = float(np.linalg.norm(q))
    if norm == 0.0:
        return math.inf  # no direction is left beside the mode
    lowest = math.inf
    for k in range(max_iterations):
        basis.append(q / norm)
        # Store only supported rows, but evaluate the full Hessian product.
        vector = basis[-1]
        if support is not None:
            vector = np.zeros_like(mode)
            vector[support] = basis[-1]
        product = hessian_product(vector)
        products.append(product[keep])
        q = project(product)[keep]
        for _ in range(2):
            for b in basis:
                q = q - b * np.vdot(b, q)
        norm = float(np.linalg.norm(q))

        # Rayleigh-Ritz on the mode and the Lanczos vectors, symmetrised
        # since the finite-difference products are not exactly symmetric.
        grown = np.empty((k + 2, k + 2))
        grown[: k + 1, : k + 1] = ritz
        ritz = grown
        ritz[k + 1, 0] = ritz[0, k + 1] = np.vdot(product, mode)
        for j in range(k + 1):
            ritz[k + 1, j + 1] = np.vdot(products[k], basis[j])
            ritz[j + 1, k + 1] = np.vdot(products[j], basis[k])
        symmetric = 0.5 * (ritz + ritz.T)
        second = float(np.linalg.eigvalsh(symmetric)[1])
        # The second Ritz value bounds the second eigenvalue from above.
        if second < -_ORDER_TOLERANCE:
            return second
        # On the subspace orthogonal to the mode, the lowest eigenvalue
        # bounds the full Hessian's second eigenvalue from below.
        previous, lowest = lowest, float(np.linalg.eigvalsh(symmetric[1:, 1:])[0])
        # An invariant Krylov space makes its values exact.
        exhausted = norm < 1e-8 * max(1.0, abs(lowest))
        settled = abs(lowest - previous) <= _ORDER_CONVERGED * max(
            abs(lowest), _ORDER_TOLERANCE
        )
        if lowest >= -_ORDER_TOLERANCE and (settled or exhausted):
            return lowest
        if exhausted:
            return None
    return None


def _angle_stop_reason(
    displacement: np.ndarray,
    known_saddles: tuple[np.ndarray, ...],
    angle_cut: float,
    max_displacement: Optional[float] = None,
) -> Optional[str]:
    """Compare signed, flattened displacement vectors as in SEAKMC's Check_Angle."""
    if max_displacement is not None and np.linalg.norm(displacement) > max_displacement:
        return "displacement_limit"
    for known in known_saddles:
        n = min(len(displacement), len(known))
        a, b = displacement[:n], known[:n]
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm:
            cosine = float(np.clip(np.vdot(a, b) / norm, -1.0, 1.0))
            if math.degrees(math.acos(cosine)) < angle_cut:
                return "known_saddle"
    return None


def _ras_weights(
    start: SearchStart, ratio: float, ranks: Optional[np.ndarray] = None
) -> np.ndarray:
    """Return SEAKMC's fixed sigmoid of the active-volume atom ranks."""
    positions, cell, pbc, movable, central_atom, _ = start
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("dav_ras_ratio must be between 0 and 1")
    count = int(movable.sum())
    if ranks is None:
        offsets = _minimum_image(
            positions[movable] - positions[central_atom], cell, pbc
        )
        x, y, z = np.rint(offsets.T / 0.3)
        # Native df_av_sort uses D, X, Y, Z in ascending order.
        order = np.lexsort((z, y, x, x * x + y * y + z * z))
        ranks = np.empty(count, dtype=int)
        ranks[order] = np.arange(count)
    else:
        ranks = np.asarray(ranks)
        if not np.issubdtype(ranks.dtype, np.integer) or not np.array_equal(
            np.sort(ranks), np.arange(count)
        ):
            raise ValueError(
                "ras_ranks must be a permutation of the movable atom ranks"
            )

    weights = np.ones(len(positions))
    span = count - 1
    if span >= 40:  # SEAKMC MinSpan4RAS and XRange4RAS both default to 40.
        centre = 1.0 + span * ratio
        weights[movable] = 1.0 / (1.0 + np.exp(-(count - ranks - centre) / (span / 40)))
    return weights


def _dav_weights(mode: np.ndarray, movable: np.ndarray) -> np.ndarray:
    """Return (N,) DAV weights from movable modes, with unit weight on frozen atoms."""
    weights = np.ones(len(mode))
    size = np.linalg.norm(mode[movable], axis=1)
    value = np.log(size**_DAV_POWER + math.exp(_DAV_FLOOR))
    bottom = float(value.min())
    value_range = float(value.max()) - bottom
    if value_range < _DAV_MIN_RANGE:
        return weights
    scale = value_range / _DAV_SIGMOID_RANGE
    centre = bottom + _DAV_CENTRE * value_range
    weights[movable] = 1.0 / (1.0 + np.exp(-(value - centre) / scale))
    return weights


def _rotate(
    v1: np.ndarray, v2: np.ndarray, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate the orthonormal pair (v1, v2) by ``theta`` in their plane."""
    cos, sin = math.cos(theta), math.sin(theta)
    return v1 * cos + v2 * sin, v2 * cos - v1 * sin


def _effective_force(
    forces: np.ndarray, mode: np.ndarray, curvature: float
) -> np.ndarray:
    """Invert the parallel force, dropping the transverse part at nonnegative curvature."""
    parallel = mode * np.vdot(forces, mode)
    if curvature < 0:
        return forces - 2.0 * parallel
    return -parallel


def _translation_horizon(
    in_basin: bool,
    line_curvature: float,
    curvature: float,
    image_energy_delta: float,
    horizon_energy: float,
) -> bool:
    """Return the next SEAKMC translation-horizon flag at the end of a rotation."""
    return (
        not in_basin
        and line_curvature < -0.01
        and curvature > 0.01
        and image_energy_delta > horizon_energy
    )


def _translation_force(
    forces: np.ndarray, mode: np.ndarray, curvature: float, horizon: bool
) -> np.ndarray:
    """Project the translation force with the horizon flag for this force evaluation."""
    ordinary = _effective_force(forces, mode, curvature)
    if horizon and curvature >= 0:
        # At nonnegative curvature ordinary is minus the parallel component.
        return forces + ordinary
    return ordinary


def _translation_steps(step: int, curvature: float, o: Any) -> tuple[float, float]:
    """Return trial and maximum steps in Å for this one-based translation."""
    trial, maximum, style = o.trial_step, o.max_step, o.step_decay
    period, rate, floor = o.decay_steps, o.decay_rate, o.min_trial_step
    negative_maximum = o.negative_curvature_step
    if curvature < 0:
        if negative_maximum is not None:
            return negative_maximum / (maximum / trial), negative_maximum
        return trial, maximum
    if style == "fixed":
        return trial, maximum
    exponent = step // period if style == "staircase" else step / period
    factor = rate**exponent
    return trial * factor + floor, maximum * factor + floor * (maximum / trial)


def _relax_perpendicular(
    position: np.ndarray,
    trial_forces: np.ndarray,
    mode: np.ndarray,
    coefficient: float,
    maximum: float,
) -> np.ndarray:
    """Apply the positive-curvature correction after the secant step."""
    delta = coefficient * (trial_forces - mode * np.vdot(trial_forces, mode))
    length = float(np.linalg.norm(delta))
    if length > maximum:
        delta *= maximum / length
    return position + delta


def _secant_step(
    proj0: float, proj1: float, trial_step: float, max_step: float
) -> float:
    """Return the capped second step from the trial point along the search direction."""
    # Force projections along the step at the start and trial point.
    curvature = (proj0 - proj1) / trial_step
    if curvature < 0:
        return max_step
    step = 0.5 * (proj0 + proj1) / (curvature + 1.0e-12)
    if abs(step) > max_step:
        return max_step - trial_step if step >= 0 else trial_step - max_step
    return step - 0.5 * trial_step


def _fire(
    evaluate: EnergyAndForces,
    x: np.ndarray,
    measure: Callable[[np.ndarray], float],
    tolerance: float,
    max_steps: int,
) -> tuple[np.ndarray, float, bool]:
    """Return positions, energy and convergence after mass-free FIRE relaxation."""
    # Mass-free FIRE (Bitzek et al., PRL 97, 170201), 3N step cap in Å.
    dt, dt_max, max_move = 0.1, 1.0, 0.2
    n_min, f_inc, f_dec, alpha_start, f_alpha = 5, 1.1, 0.5, 0.1, 0.99
    alpha, n_uphill_free = alpha_start, 0
    x = x.copy()
    v = np.zeros_like(x)
    energy, forces = evaluate(x)
    for _ in range(max_steps):
        if measure(forces) < tolerance:
            return x, energy, True
        if np.vdot(v, forces) > 0.0:
            v = (1.0 - alpha) * v + alpha * forces * (
                np.linalg.norm(v) / np.linalg.norm(forces)
            )
            if n_uphill_free > n_min:
                dt = min(dt * f_inc, dt_max)
                alpha *= f_alpha
            n_uphill_free += 1
        else:
            v[:] = 0.0
            alpha = alpha_start
            dt *= f_dec
            n_uphill_free = 0
        v += dt * forces
        move = dt * v
        move_norm = float(np.linalg.norm(move))
        if move_norm > max_move:
            move *= max_move / move_norm
        x += move
        energy, forces = evaluate(x)
    return x, energy, measure(forces) < tolerance


def _minimum_image(
    displacements: np.ndarray, cell: np.ndarray, pbc: np.ndarray
) -> np.ndarray:
    """Return the shortest image of each displacement under the periodic cell rows."""
    basis = np.asarray(cell, dtype=float)[np.asarray(pbc, dtype=bool)]
    if not len(basis) or not len(displacements):
        return displacements.copy()
    gram = basis @ basis.T
    if np.count_nonzero(gram) == len(basis):
        shifts = np.rint((displacements @ basis.T) / gram.diagonal())
        return displacements - shifts @ basis

    # In QR coordinates column k of the lattice basis affects only axes 0..k.
    # Start with the image obtained by rounding one plane at a time.
    basis = basis[np.argsort(gram.diagonal())]
    q, r = np.linalg.qr(basis.T)
    projected = displacements @ q
    initial = np.zeros_like(projected)
    for k in reversed(range(len(basis))):
        initial[:, k] = np.rint(projected[:, k] / r[k, k])
        projected -= initial[:, k, None] * r[:, k]

    # Search only lattice planes within the current best radius. Components
    # outside the periodic span are identical for every candidate image.
    best_squared = np.sum(projected**2, axis=1)
    best_shift = np.zeros_like(projected)
    shift = np.zeros_like(projected)

    def search(k: int, residual: np.ndarray) -> None:
        centre = residual[:, k] / r[k, k]
        nearest = np.rint(centre)
        reach = 0  # On the last axis the nearest integer is optimal.
        if k:
            remaining = best_squared - np.sum(residual[:, k + 1 :] ** 2, axis=1)
            radius = np.sqrt(np.maximum(remaining, 0.0)) / abs(r[k, k])
            reach = int(np.max(radius + np.abs(centre - nearest)))
        for offset in range(-reach, reach + 1):
            shift[:, k] = nearest + offset
            trial = residual - shift[:, k, None] * r[:, k]
            squared = np.sum(trial[:, k:] ** 2, axis=1)
            improved = squared < best_squared
            if k == 0:
                best_squared[improved] = squared[improved]
                best_shift[improved] = shift[improved]
            elif improved.any():
                search(k - 1, trial)

    search(len(basis) - 1, projected)
    return displacements - (initial + best_shift) @ basis


def _wrap(positions: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
    """Return positions wrapped into the cell on the periodic axes only."""
    fractional = positions @ np.linalg.inv(cell)
    return positions - np.floor(fractional[:, pbc]) @ cell[pbc]


def _distance(a: np.ndarray, b: np.ndarray, cell: np.ndarray, pbc: np.ndarray) -> float:
    """Return the 3N minimum-image distance between two configurations."""
    return float(np.linalg.norm(_minimum_image(a - b, cell, pbc)))
