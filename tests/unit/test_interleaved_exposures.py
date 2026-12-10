"""Validate physical laser channel plans and camera-clocked exposures."""

from copy import deepcopy

import pytest

from opm_v2.engine.setup_events import get_channel_plan
from opm_v2.utils.laser_modes import validate_interleaved_exposures


@pytest.mark.parametrize(
    "values", [[20, 5, 5], [5, 5.001], [float("nan")], [float("inf")], [0], [-1]]
)
def test_invalid_interleaved_exposures(values):
    """Reject differences before rounding, and nonphysical exposures."""
    with pytest.raises(ValueError, match="Interleaved acquisition requires equal"):
        validate_interleaved_exposures(values)


@pytest.mark.parametrize("values", [[5], [5, 5], [20, 20, 20]])
def test_valid_interleaved_exposures(values):
    """Accept a single channel and equal multichannel exposures."""
    validate_interleaved_exposures(values)


@pytest.fixture
def channel_config():
    """Minimal physical channel configuration for pure planning tests."""
    return {
        "OPM": {"channel_ids": ["405nm", "488nm", "561nm", "637nm", "730nm"]},
        "acq_config": {
            "DAQ": {
                "channel_states": [True, True, True, False, False],
                "channel_powers": [15, 15, 15, 0, 0],
                "channel_exposures_ms": [20, 5, 5, 0, 0],
                "laser_mode": "interleaved",
            }
        },
    }


def test_saved_configuration_requires_equal_enabled_exposures(channel_config):
    """Reject the failing 20/5/5-ms acquisition with actionable channel names."""
    with pytest.raises(ValueError, match="405nm: 20 ms, 488nm: 5 ms, 561nm: 5 ms"):
        get_channel_plan(channel_config, round_active_exposures=True)
    channel_config["acq_config"]["DAQ"]["channel_exposures_ms"] = [20, 20, 20, 0, 99]
    assert get_channel_plan(channel_config)["active_exposures_ms"] == [20, 20, 20]


@pytest.mark.parametrize("round_active_exposures", [False, True])
def test_channel_plan_keeps_physical_channels_and_exposures_in_order(
    round_active_exposures, channel_config
):
    """Filter disabled powers without changing saved configuration or channel order."""
    channel_config["acq_config"]["DAQ"].update(
        channel_states=[False, True, False, True, False],
        channel_powers=[13, 25, 0, 35, 0],
        channel_exposures_ms=[5, 10.126, 0, 10.126, 99],
    )
    original = deepcopy(channel_config)
    plan = get_channel_plan(
        channel_config, round_active_exposures=round_active_exposures
    )
    assert channel_config == original
    assert plan["states"] == [False, True, False, True, False]
    assert plan["powers"] == [0, 25, 0, 35, 0]
    assert plan["active_indices"] == (1, 3)
    assert plan["active_names"] == ["488nm", "637nm"]
    assert plan["active_count"] == 2
    assert plan["interleaved"]
    assert plan["exposures_ms"] == original["acq_config"]["DAQ"]["channel_exposures_ms"]
    assert (
        plan["active_exposures_ms"] == [10.13 if round_active_exposures else 10.126] * 2
    )


@pytest.mark.parametrize(
    "laser_mode,pair,name",
    [
        ("simultaneous 488/637", (1, 3), "488 + 637"),
        ("simultaneous 561/637", (2, 3), "561 + 637"),
        ("simultaneous 488/561", (1, 2), "488 + 561"),
    ],
)
def test_simultaneous_plan_keeps_independent_powers_without_mutating_config(
    channel_config, laser_mode, pair, name
):
    first, second = pair
    powers = [23 if i == first else 41 if i == second else 5 for i in range(5)]
    channel_config["acq_config"]["DAQ"].update(
        laser_mode=laser_mode,
        channel_states=[True] * 5,
        channel_powers=powers,
        channel_exposures_ms=[10 if i in pair else 7 for i in range(5)],
    )
    original = deepcopy(channel_config)
    plan = get_channel_plan(channel_config)
    assert channel_config == original
    assert plan["active_count"] == 1 and plan["active_names"] == [name]
    assert plan["active_indices"] == (first,)
    assert plan["states"] == [i in pair for i in range(5)]
    assert plan["powers"] == [
        power if i in pair else 0 for i, power in enumerate(powers)
    ]
    assert plan["active_exposures_ms"] == [10]
    # This flag describes equal-exposure feasibility; the DAQ event explicitly
    # disables interleaving for simultaneous illumination.
    assert plan["interleaved"]


@pytest.mark.parametrize("exposures", [(10, 11), (0, 0), (float("nan"), 10)])
@pytest.mark.parametrize(
    "laser_mode,pair",
    [
        ("simultaneous 488/637", (1, 3)),
        ("simultaneous 561/637", (2, 3)),
        ("simultaneous 488/561", (1, 2)),
    ],
)
def test_simultaneous_rejects_invalid_exposures(
    channel_config, exposures, laser_mode, pair
):
    exposure_by_channel = dict(zip(pair, exposures, strict=True))
    channel_config["acq_config"]["DAQ"].update(
        laser_mode=laser_mode,
        channel_states=[i in pair for i in range(5)],
        channel_powers=[25 if i in pair else 0 for i in range(5)],
        channel_exposures_ms=[exposure_by_channel.get(i, 0) for i in range(5)],
    )
    with pytest.raises(ValueError, match="equal, positive exposure"):
        get_channel_plan(channel_config)
