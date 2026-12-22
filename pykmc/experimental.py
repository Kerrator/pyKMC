"""Opt-in experimental features: their registry, input checks and loop hooks.

Each feature owns one boolean key in the ``[Experimental]`` section. An omitted
or false key leaves the feature off; a true key permits its own selectors and
nothing else. A deck that selects a feature without its key, or turns a key on
without the keys it depends on, is refused when the configuration is read.

Some experimental features are chosen by a selector of their own that is off
unless set, and have no ``[Experimental]`` key: the adaptive event cache,
HTST prefactors, directional selection and whole-defect volumes. :data:`DOCUMENTED` lists them with
that selector, and their documentation marks them experimental. A run logs
every experimental feature in use, from both registries.

This module holds metadata only. A feature's implementation is imported, by its
dotted path, when :func:`step_hooks` builds the hooks of a run that turned it on,
so reading a configuration never needs the feature's code or its libraries.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import Config
    from .step_hooks import StepHooks


@dataclass(frozen=True)
class Experiment:
    """One experimental feature and what turning it on requires."""

    key: str
    summary: str
    owner: str
    review: str
    selected: Callable[[Any], list[str]]
    requires: tuple[str, ...] = ()
    hooks: str | None = None


def _local_basin_keys(config: Config) -> list[str]:
    """Return the basin keys of a deck that only the local-basin feature reads."""
    basin = config.basin
    if basin is None:
        return []
    optional = (
        "chain_detect_entries",
        "max_states",
        "explore_atoms",
        "d_exit",
        "one_event_clock_placeholder",
        "one_event_truncate_cap",
    )
    switches = ("whole_defect_volume_placeholder", "one_event_placeholder")
    used = [f"[Basin] {key}" for key in optional if getattr(basin, key) is not None]
    used += [f"[Basin] {key}" for key in switches if getattr(basin, key)]
    defaults = type(basin).model_fields
    used += [
        f"[Basin] {key}"
        for key in ("solver", "max_failed_fraction", "chain_detect_base_style")
        if getattr(basin, key) != defaults[key].default
    ]
    if basin.style == "chain_detect_placeholder":
        used.insert(0, "[Basin] style = chain_detect_placeholder")
    return used


def _adaptive_basin_keys(config: Config) -> list[str]:
    """Return the selection that runs the adaptive cache beside basins."""
    if (
        config.control.basin
        and config.eventcache.enabled
        and config.eventcache.strategy != "direct"
    ):
        return ["[Control] basin with an adaptive [EventCache] strategy"]
    return []


def _adaptive_cache_keys(config: Config) -> list[str]:
    """Return the adaptive [EventCache] strategy of a deck, if one is enabled."""
    cache = config.eventcache
    if cache.enabled and cache.strategy != "direct":
        return [f"[EventCache] strategy = {cache.strategy}"]
    return []


def _htst_keys(config: Config) -> list[str]:
    """Return the HTST rate style of a deck, if selected."""
    if config.rateconstant.style == "htst":
        return ["[RateConstant] style = htst"]
    return []


def _defect_volume_keys(config: Config) -> list[str]:
    """Return the whole-defect volume selectors of a deck, if enabled."""
    es = config.eventsearch
    used = []
    if es.defect_volume_mode != "off":
        used.append(f"[EventSearch] defect_volume_mode = {es.defect_volume_mode}")
    if es.search_budget != "legacy":
        used.append(f"[EventSearch] search_budget = {es.search_budget}")
    return used


def _direction_keys(config: Config) -> list[str]:
    """Return the directional selection switch of a deck, if on."""
    if config.reconstruction.preselect_directions:
        return ["[Reconstruction] preselect_directions = True"]
    return []


REGISTRY: dict[str, Experiment] = {
    experiment.key: experiment
    for experiment in (
        Experiment(
            key="local_basins",
            summary="local basins: chain lookup, whole-defect volume, closed "
            "export and basins held as one live event",
            owner="Stephen Kerr",
            review="2027-03-17",
            selected=_local_basin_keys,
            hooks="pykmc.basins.local_loop:LocalBasinLoop",
        ),
        Experiment(
            key="adaptive_basins",
            summary="adaptive event starts beside basins: every warm start, "
            "of an ordinary event or a live exit, is paired with an ordinary "
            "refinement and refused when it changes the basin trigger, the "
            "outer atoms or the built exit state",
            owner="Stephen Kerr",
            review="2027-03-17",
            selected=_adaptive_basin_keys,
            requires=("local_basins",),
        ),
    )
}


# Experimental features selected by their own default-off selector, with no
# [Experimental] key. Their keys name the features, not configuration keys.
DOCUMENTED: dict[str, Experiment] = {
    experiment.key: experiment
    for experiment in (
        Experiment(
            key="adaptive_cache",
            summary="adaptive event cache: warm Python ARTn starts checked "
            "against ordinary refinements",
            owner="Stephen Kerr",
            review="2027-03-17",
            selected=_adaptive_cache_keys,
        ),
        Experiment(
            key="htst",
            summary="harmonic TST prefactors from the LAMMPS dynamical matrix",
            owner="Stephen Kerr",
            review="2027-03-17",
            selected=_htst_keys,
        ),
        Experiment(
            key="preselect_directions",
            summary="directional selection: every placement refined and "
            "reconstructed before one rate per directed path is drawn",
            owner="Stephen Kerr",
            review="2027-03-17",
            selected=_direction_keys,
        ),
        Experiment(
            key="defect_volumes",
            summary="whole-defect volumes: one movable set and excursion guard "
            "per defect for Python ARTn and local Dimer searches and their "
            "Python ARTn refinements, with an optional scaled search budget",
            owner="Stephen Kerr",
            review="2027-03-17",
            selected=_defect_volume_keys,
        ),
    )
}


def enabled(config: Config, key: str) -> bool:
    """Return whether `key` is true in the run's ``[Experimental]`` section."""
    return bool(getattr(getattr(config, "experimental", None), key, False))


def active(config: Config) -> list[str]:
    """Return the keys turned on, in registry order."""
    return [key for key in REGISTRY if enabled(config, key)]


def in_use(config: Config) -> list[str]:
    """Return every experimental feature a run uses: keys on, then selected features."""
    return active(config) + [
        key for key, experiment in DOCUMENTED.items() if experiment.selected(config)
    ]


def check(config: Config) -> None:
    """Refuse a selection without its key and a key without its dependencies.

    Raises
    ------
    ValueError
        Naming the first unmet key.

    """
    for key, experiment in REGISTRY.items():
        selection = experiment.selected(config)
        if selection and not enabled(config, key):
            raise ValueError(
                f"{', '.join(selection)} is experimental: set "
                f"[Experimental] {key} = true to use it"
            )
        if enabled(config, key):
            for dependency in experiment.requires:
                if not enabled(config, dependency):
                    raise ValueError(
                        f"[Experimental] {key} needs [Experimental] {dependency} = true"
                    )


def step_hooks(config: Config) -> list[StepHooks]:
    """Import and build the loop hooks of every feature turned on."""
    hooks = []
    for key in active(config):
        path = REGISTRY[key].hooks
        if path is None:
            continue
        module, name = path.split(":")
        hooks.append(getattr(importlib.import_module(module), name)())
    return hooks
