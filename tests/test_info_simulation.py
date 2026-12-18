"""Check plain search records and the info-file round trip."""

import pytest
import yaml

from pykmc.info_simulation import info_event_search_records, info_refinements
from pykmc.result import (
    SEARCH_DETAIL_FIELDS,
    Err,
    ErrorInfo,
    ErrorType,
    KMCLoopInfo,
    Ok,
    ReferenceEventSearchInfo,
)
from .test_search_rules import _searches


def _plain(value: object) -> bool:
    if isinstance(value, dict):
        return all(type(k) is str and _plain(v) for k, v in value.items())
    if isinstance(value, list):
        return all(_plain(v) for v in value)
    return type(value) in (int, float, str)


@pytest.mark.parametrize("read_back_from_info_file", [False, True])
def test_records_hold_plain_values_and_the_sparse_mode(
    read_back_from_info_file: bool,
) -> None:
    """Records hold plain values and the sparse mode, and the info file keeps them after the step's other lines; a step without searches adds no key.

    Gap: the ratchet reads force calls and success counts from the info file,
    never a failed search's reason or energies, or where the records sit in the
    step.
    """
    records = info_event_search_records(*_searches())
    if read_back_from_info_file:
        counts = ReferenceEventSearchInfo(4, 2, {"no_event_found": 1})
        before = KMCLoopInfo(step=3, reference_event_searches_info=counts).output_msg()
        after = KMCLoopInfo(
            step=3,
            reference_event_searches_info=counts,
            reference_event_searches=records,
        ).output_msg()
        assert after.startswith(before.rstrip("\n"))
        decoded = yaml.safe_load(after)["reference_event_searches"]
        assert decoded == records
        records = decoded
        # A step without searches writes no new key.
        empty = KMCLoopInfo(
            step=3, reference_event_searches_info=counts, reference_event_searches=[]
        ).output_msg()
        assert empty == before

    assert _plain(records)
    assert records[0] == {
        "central_atom": 4,
        "backend": "dimer",
        "seed": 7,
        "e_initial": -10.0,
        "e_saddle": -9.4,
        "e_final": -9.8,
        "force_calls": 100,
        "force_calls_endpoints": 50,
        "curvature": -2.0,
        "mode": [[1, 0.0, 0.0, 1e-07], [3, 0.123457, -0.5, 0.0]],
    }
    assert records[1] == {
        "central_atom": 0,
        "backend": "dimer",
        "seed": 8,
        "failure_reason": "max_iterations",
        "force_calls": 40,
        "force_calls_endpoints": 0,
    }
    # Neither minimum matched: the measured saddle stays, no endpoints or mode.
    assert records[2] == {
        "central_atom": 2,
        "backend": "dimer",
        "seed": 9,
        "failure_reason": "minima_not_matching_positions",
        "e_saddle": -9.1,
        "force_calls": 90,
        "force_calls_endpoints": 60,
        "curvature": -1.0,
    }
    assert records[3] == {"central_atom": 1}
    assert list(records[0]) == ["central_atom", *SEARCH_DETAIL_FIELDS[:1]] + [
        "seed",
        "e_initial",
        "e_saddle",
        "e_final",
        "force_calls",
        "force_calls_endpoints",
        "curvature",
        "mode",
    ]


# The refinement failure fields every step report carried before invalid
# saddles were counted.
_BASE_REFINEMENT_FAILURES = [
    "no_match_found",
    "matching_score_>_matching_threshold",
    "invalid_dE",
    "invalid_minima",
    "event_not_found",
]


@pytest.mark.parametrize("invalid_saddles", [0, 2])
def test_invalid_saddles_are_reported_only_when_they_occur(
    invalid_saddles: int,
) -> None:
    """A step without invalid saddles reports exactly the base refinement fields.

    Gap: the ratchet reads counts from the info file but never compares its
    keys, so a new always-present field would change every default report.
    """
    failed = [
        Err(
            ErrorInfo(
                type=ErrorType.REFINEMENT_INVALID_SADDLE,
                message="Non-finite refined saddle or energy",
                variables={"n_ref_event": ref},
            )
        )
        for ref in (5, 8)[:invalid_saddles]
    ]
    info = info_refinements([Ok(object()), *failed])
    step = yaml.safe_load(KMCLoopInfo(step=1, refinements_info=info).output_msg())
    fields = list(step["refinements_info"]["n_fails"])
    if invalid_saddles:
        assert fields == [*_BASE_REFINEMENT_FAILURES, "invalid_saddle"]
        assert step["refinements_info"]["n_fails"]["invalid_saddle"] == {
            "n": 2,
            "ref_event": [5, 8],
        }
    else:
        assert fields == _BASE_REFINEMENT_FAILURES
    assert step["refinements_info"]["n_sucesses"] == 1
