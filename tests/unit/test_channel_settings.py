"""Check per-channel DAQ settings without mutating the acquisition plan."""

import pytest

from opm_v2.engine.setup_events import single_channel_settings


@pytest.mark.parametrize("channel", range(5))
def test_single_channel_keeps_its_power_and_exposure(channel):
    states = [True] * 5
    powers = [10, 20, 30, 40, 50]
    exposures = [1, 2, 3, 4, 5]
    enabled, selected_powers, selected_exposures = single_channel_settings(
        states, powers, exposures, channel
    )
    assert enabled == [i == channel for i in range(5)]
    assert selected_powers == [powers[i] if i == channel else 0 for i in range(5)]
    assert selected_exposures == [exposures[i] if i == channel else 0 for i in range(5)]
    assert states == [True] * 5
    assert powers == [10, 20, 30, 40, 50] and exposures == [1, 2, 3, 4, 5]
