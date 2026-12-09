"""Check the resolved camera-event channel contract independently of storage."""

import pytest
from useq import MDAEvent

from opm_v2.handlers.live_acquisition import _channel_records, _position_records


def test_channel_records_use_resolved_exposures_in_storage_order():
    config = {
        "OPM": {"channel_ids": ["405nm", "488nm", "561nm"]},
        "acq_config": {
            "DAQ": {
                "channel_states": [False, True, True],
                "channel_powers": [0, 10, 20],
                "channel_exposures_ms": [1, 7.5, 7.5],
            }
        },
    }
    events = [
        MDAEvent(index={"c": 1}, exposure=8.25),
        MDAEvent(index={"c": 0}, exposure=7.49),
    ]
    assert _channel_records(config, events, 2) == [
        {
            "name": "488nm",
            "wavelength_nm": 488.0,
            "exposure_ms": 7.49,
            "laser_power": 10.0,
        },
        {
            "name": "561nm",
            "wavelength_nm": 561.0,
            "exposure_ms": 8.25,
            "laser_power": 20.0,
        },
    ]
    with pytest.raises(ValueError, match="do not describe every acquisition channel"):
        _channel_records(config, events[:1], 2)


def test_channel_records_fall_back_to_resolved_event_metadata():
    events = [
        MDAEvent(
            index={"c": 0},
            metadata={
                "DAQ": {"current_channel": "561nm"},
                "Camera": {"exposure_ms": 6.5},
            },
        )
    ]
    assert _channel_records({}, events, 1) == [
        {
            "name": "561nm",
            "wavelength_nm": 561.0,
            "exposure_ms": 6.5,
            "laser_power": None,
        }
    ]


def test_position_records_anchor_first_laboratory_tile_and_native_positions():
    events = [
        MDAEvent(),
        MDAEvent(
            index={"p": 1, "z": 0},
            x_pos=104,
            y_pos=200,
            z_pos=7,
            metadata={"Stage": {"x_pos": 100, "y_pos": 200, "z_pos": 7}},
        ),
        MDAEvent(
            index={"p": 1, "z": 1},
            metadata={"Stage": {"x_pos": 101, "y_pos": 200, "z_pos": 7}},
        ),
        MDAEvent(index={"p": 0}, x_pos=10, y_pos=20, z_pos=3),
    ]
    assert _position_records(events, 2) == [[3, 10, 20], [7, 100, 200]]
    with pytest.raises(ValueError, match="do not describe every acquisition position"):
        _position_records(events[:-1], 2)
