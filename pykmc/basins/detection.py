"""Detection of events that belong to a basin."""

from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional

from ..event_table import stored_reverse


class Detector(ABC):
    """Abstract base class for basin detection algorithms."""

    @abstractmethod
    def detect(self) -> bool:
        """Detect if current configuration is in a basin."""
        pass


class DetectorThreshold(Detector):
    """Basin detection based on an energy threshold.

    ``reverse_not_known`` counts the calls that found a forward barrier below the
    threshold but no known reverse, so returned False for that reason.
    """

    def __init__(self) -> None:
        self.reverse_not_known = 0

    def detect(
        self,
        pds_selected_active_event: pd.Series,
        df_reference_table: pd.DataFrame,
        energy_threshold: float,
        is_refined: Optional[bool] = False,
    ) -> bool:
        """Check if the current configuration is in a basin.

        Returns True if the active event's barrier is below `energy_threshold`
        and its stored reverse (``idx_backward``) also has a barrier below this
        threshold. The reverse counts only if its end labels are swapped with the
        event's (:func:`pykmc.event_table.stored_reverse`). With no known reverse
        there is no basin, and the step goes on as an ordinary KMC step.

        Parameters
        ----------
        pds_selected_active_event : pd.Series
            A pandas Series of the selected active event.
        df_reference_table : pd.DataFrame
            A pandas DataFrame with all generic events.
        energy_threshold : float
            Energy threshold to considere the system in a basin.
        is_refined : bool, optional
            If True, the selected event is an active event and its reference
            event is looked up through ``num_reference_event``. By default False.
        """
        dE_forward = pds_selected_active_event["energy_barrier"]

        if dE_forward >= energy_threshold:
            # not in a basin
            return False

        else:
            # Need to check if a backward reaction with low energy barrier exists.

            if is_refined:
                # case where we need to find the generic event from the active one
                idx_reference_event = pds_selected_active_event["num_reference_event"]

                # generic event of the active one
                # pds_generic_event_forward = df_reference_table.iloc[idx_reference_event]
                df_generic_event_forward = df_reference_table[
                    df_reference_table["idx_ref"] == idx_reference_event
                ]
                # The executed row's ref may have been purged this step (a sibling
                # sharing it failed reconstruction): no generic event, no basin.
                if df_generic_event_forward.empty:
                    return False
                pds_generic_event_forward = df_generic_event_forward.iloc[0]

            else:
                pds_generic_event_forward = pds_selected_active_event

            # The event's own stored reverse, not any event leaving its end state.
            reverse = stored_reverse(df_reference_table, pds_generic_event_forward)
            if reverse is None:
                self.reverse_not_known += 1
                return False
            return bool(reverse["energy_barrier"] < energy_threshold)
