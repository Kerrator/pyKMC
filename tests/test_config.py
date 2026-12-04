import pytest
from pydantic import ValidationError

from pykmc.config import EventCacheConfig, EventSearchConfig


def test_active_volume_requires_rmov_and_rbuff():
    with pytest.raises(ValidationError, match="requires rbuff"):
        EventSearchConfig(style="partn", nsearch=10, active_volume=True, rmov=15.0)


def test_event_cache_any_orientation_refuses_a_midpoint_or_mapped_centre():
    """An enabled `[EventCache]` with `orientation = any` and `centre = midpoint` or `lookup_centre = mapped` is a config error; disabled, or with `move_atom` and `stored`, it is accepted.

    Gap: before this check the refusal came only from `EventCache.__init__`
    inside `KMC.run`, after LAMMPS setup and the first minimization; every
    examples-ratchet variant uses a cache that constructs.
    """
    for centre, lookup_centre in [
        ("midpoint", "stored"),
        ("move_atom", "mapped"),
        ("midpoint", "mapped"),
    ]:
        with pytest.raises(
            ValidationError,
            match=f"orientation = any with centre = {centre}, "
            f"lookup_centre = {lookup_centre}",
        ):
            EventCacheConfig(
                enabled=True,
                orientation="any",
                centre=centre,
                lookup_centre=lookup_centre,
            )
    for enabled, centre, lookup_centre in [
        (False, "midpoint", "mapped"),
        (True, "move_atom", "stored"),
    ]:
        config = EventCacheConfig(
            enabled=enabled,
            orientation="any",
            centre=centre,
            lookup_centre=lookup_centre,
        )
        assert (config.centre, config.lookup_centre) == (centre, lookup_centre)
