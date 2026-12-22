"""Submit Python ARTn searches with their task seeds and ``[pARTn]`` settings."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ...py_artn import _CORE_PARAMETERS, perp_limits
from ...atomic_environment import frozen_atom_indices
from ...dimer import _minimum_image
from ...engine.py_artn_search import PyArtnSearchExtension
from .base import EventSearchStrategy
from .dimer import DimerStrategy, _then, dimer_search_result

if TYPE_CHECKING:
    from ...config import Config
    from ...dimer import DimerResult
    from ...engine import EngineExtension
    from ...manager import Manager
    from ...region.defect_volume import DefectSelection
    from ...result import ErrorInfo, EventSearchOutput, Result
    from ..eventsearch import SearchRequest

__all__ = [
    "PyArtnStrategy",
    "py_artn_options",
    "py_artn_refine_options",
    "py_artn_force_options",
    "ignored_partn_parameters",
]

# The Python ARTn core's keyword options in refinement, from the `[pARTn]` r_* fields
# used by partn_refine.
# convergence_property and push_over keep the core's defaults: partn_refine sets
# neither, so pARTn uses "maxval", and push_over is unread at the saddle end.
_REFINE_PARAMETERS = {
    "push_mode": "r_push_mode",
    "push_dist_thr": "r_push_dist_thr",
    "push_step_size": "r_push_step_size",
    "ninit": "r_ninit",
    "lanczos_min_size": "r_lanczos_min_size",
    "lanczos_max_size": "r_lanczos_max_size",
    "lanczos_disp": "r_lanczos_disp",
    "lanczos_eval_conv_thr": "r_lanczos_eval_conv_thr",
    "eigval_thr": "r_eigval_thr",
    "eigen_step_size": "r_eigen_step_size",
    "nsmooth": "r_nsmooth",
    "alpha_mix_cr": "r_alpha_mix_cr",
    "nnewchance": "r_nnewchance",
    "nperp": "r_nperp",
    "nperp_limitation": "r_nperp_limitation",
    "forc_thr": "r_forc_thr",
    "nevalf_max": "r_nevalf_max",
    "dmax": "r_dmax",
}


class PyArtnSearchConfig(Protocol):
    """Configuration read by `PyArtnStrategy`."""

    control: Any
    atomicenvironment: Any
    eventsearch: Any
    partn: Any
    frozen_atoms: Any
    py_artn_force_region: str


def py_artn_force_options(
    config: PyArtnSearchConfig | Config, selection: DefectSelection | None = None
) -> dict[str, Any]:
    """Choose the same force path for searches and mapped refinements.

    A site outside every defect group keeps its movable sphere on full
    forces. Both paths bypass the per-atom active-volume evaluator.
    """
    es = config.eventsearch
    options: dict[str, Any] = {}
    if getattr(es, "defect_volume_mode", "off") != "off":
        if selection is not None:
            options["defect_selection"] = selection
            if es.py_artn_forces == "full":
                options["defect_full"] = True
        return options
    if getattr(es, "py_artn_force_backend", "lammps") == "rust":
        options["force_backend"] = "rust"
    predictor = getattr(es, "py_artn_force_predictor", "exact")
    if predictor != "exact":
        options["force_predictor"] = predictor
    if es.active_volume and config.py_artn_force_region == "av":
        options["av_radii"] = (es.rmov, es.rbuff)
        if es.py_artn_hold_buffer:
            options["av_hold_buffer"] = True
    return options


def py_artn_options(partn: Any) -> dict[str, Any]:
    """Return the supported ``[pARTn]`` search settings under their core names."""
    return {name: getattr(partn, name) for name in _CORE_PARAMETERS}


def py_artn_refine_options(partn: Any) -> dict[str, Any]:
    """Map ``[pARTn]`` refinement fields to core names.

    Only radial pushes use the forwarded ``r_push_dist_thr`` (Å).
    """
    return {name: getattr(partn, field) for name, field in _REFINE_PARAMETERS.items()}


def ignored_partn_parameters(
    partn: Any, style: str = "py_artn", refine_style: str = "partn"
) -> dict[str, str]:
    """Map ignored ``[pARTn]`` keys to their values and reasons.

    Python ARTn uses one mode. Its seeds, like pARTn's, are task seeds drawn
    from the step generator of ``[Control] seed``.
    """
    ignored = {}
    if style == "py_artn" and partn.neigen != 1:
        ignored["neigen"] = f"{partn.neigen} (fixed at 1, as pARTn's setup does)"
    if refine_style == "py_artn" and partn.r_neigen != 1:
        ignored["r_neigen"] = f"{partn.r_neigen} (fixed at 1, as pARTn's setup does)"
    return ignored


class PyArtnStrategy(EventSearchStrategy):
    """Submit seeded searches over movable atoms around each centre.

    A defect group shares its movable atoms and fixes its shell. Per-atom active
    volumes use ``rmov`` (Å) and frozen indices. ``py_artn_hold_buffer``
    fixes their whole buffer. The first submission reports ignored pARTn settings.
    """

    name = "py_artn"

    def __init__(self, config: PyArtnSearchConfig) -> None:
        self.config = config
        perp_limits(config.partn.nperp, config.partn.nperp_limitation)
        self.options = py_artn_options(config.partn)
        self.options.update(py_artn_force_options(config))
        self.requires_defect_volumes = (
            getattr(config.eventsearch, "defect_volume_mode", "off") != "off"
        )
        self._ignored_logged = False

    # The same movable set as the dimer's, from the same config sections.
    movable_atoms = DimerStrategy.movable_atoms

    @property
    def engine_extensions(self) -> list[type[EngineExtension]]:
        """Return the worker extension for Python ARTn searches."""
        return [PyArtnSearchExtension]

    def submit(self, requests: list[SearchRequest], manager: Manager) -> list[Future]:
        """Return one future per request in input order, propagating worker errors.

        Each request supplies its seed and movable atoms. Debug reports count
        atoms beyond ``[pARTn] delr_thr`` (Å), while event acceptance uses
        ``[EventSearch] delr_thr``.
        """
        if not self._ignored_logged:
            self._ignored_logged = True
            ignored = ignored_partn_parameters(
                self.config.partn, "py_artn", self.config.eventsearch.refine_style
            )
            if ignored:
                logging.getLogger("log").warning(
                    "[EventSearch] style = py_artn ignores these [pARTn] settings: "
                    + "; ".join(f"{name} = {why}" for name, why in ignored.items())
                )
        delr_threshold = self.config.eventsearch.delr_thr
        moved_threshold = self.config.partn.delr_thr
        logger = logging.getLogger("log")
        report_endpoints = self.config.partn.verbosity > 0 and logger.isEnabledFor(
            logging.DEBUG
        )

        def finish(
            raw: DimerResult, request: SearchRequest
        ) -> Result[EventSearchOutput, ErrorInfo]:
            if report_endpoints:
                for name, positions in (
                    ("saddle", raw.saddle_positions),
                    ("min1", raw.min1_positions),
                    ("min2", raw.min2_positions),
                ):
                    if positions is None:
                        continue
                    delta = _minimum_image(
                        positions - request.positions, request.cell, request.pbc
                    )
                    npart = np.count_nonzero(
                        np.linalg.norm(delta, axis=1) > moved_threshold
                    )
                    logger.debug(
                        "Python ARTn atom %d seed %d %s: delr=%.12g Å, npart=%d",
                        request.central_atom,
                        raw.seed,
                        name,
                        np.linalg.norm(delta),
                        npart,
                    )
            return dimer_search_result(raw, request, delr_threshold, backend="py_artn")

        av_frozen = "av_radii" in self.options and self.config.frozen_atoms is not None
        futures = []
        for request in requests:
            options = self.options
            if request.defect_selection is not None:
                options = {
                    **options,
                    **py_artn_force_options(self.config, request.defect_selection),
                }
            elif av_frozen:
                options = {
                    **options,
                    "av_frozen": frozen_atom_indices(
                        self.config.frozen_atoms, request.positions, request.types
                    ),
                }
            future = manager.submit(
                "py_artn_search",
                positions=request.positions,
                types=request.types,
                cell=request.cell,
                pbc=request.pbc,
                movable=request.movable,
                central_atom=request.central_atom,
                seed=request.seed,
                options=options,
            )
            futures.append(
                _then(future, lambda raw, request=request: finish(raw, request))
            )
        return futures
