"""Test speed selection through pymmcore-plus's real property interface."""

from unittest.mock import MagicMock

import pytest
from pymmcore_plus import CMMCorePlus, DeviceType
from pymmcore_plus.core import DeviceProperty

from opm_v2.hardware.stage import (
    XY_SPEED_PROPERTIES,
    constrain_stage_speed,
    resolve_stage_scan_timing,
)


@pytest.mark.parametrize(
    "requested,limits,allowed,expected",
    [
        (0.32, None, (), 0.32),
        (5.1456, (0.001, 1.2864), (), 1.2864),
        (0.0001, (0.001, 1.2864), (), 0.001),
        (0.32, None, ("0.5", "Auto", "0.1", "0.2"), 0.2),
        (0.01, None, ("0.5", "0.1"), 0.1),
        (4.0, (0.001, 0.8), ("0.5", "1.0"), 0.5),
        (0.32, None, ("Auto",), 0.32),
    ],
)
def test_constrain_stage_speed(requested, limits, allowed, expected):
    core = MagicMock(spec=CMMCorePlus)
    core.getDeviceType.return_value = DeviceType.XYStageDevice
    core.hasPropertyLimits.return_value = limits is not None
    if limits:
        (
            core.getPropertyLowerLimit.return_value,
            core.getPropertyUpperLimit.return_value,
        ) = limits
    core.getAllowedPropertyValues.return_value = allowed

    prop = DeviceProperty("XY", XY_SPEED_PROPERTIES["x"], core)
    assert constrain_stage_speed(prop, requested) == pytest.approx(expected)
    core.setProperty.assert_not_called()


@pytest.mark.parametrize("exposure_ms", [2.5, 5.0, 13.7, 25.0, 100.0])
@pytest.mark.parametrize("channel_count", [1, 3])
def test_scan_timing_retains_sub_ten_millisecond_exposure(exposure_ms, channel_count):
    core = MagicMock(spec=CMMCorePlus)
    core.hasProperty.return_value = False
    speed, actual_exposure = resolve_stage_scan_timing(
        core, 0.4, channel_count, exposure_ms
    )
    assert actual_exposure == exposure_ms
    assert speed * actual_exposure * channel_count == pytest.approx(0.4)
    core.setProperty.assert_not_called()


@pytest.mark.parametrize("fail_readback", [False, True])
def test_scan_timing_uses_adapter_readback_and_restores_speed(fail_readback):
    """Use the speed the adapter accepts, not an assumed decimal precision."""
    core = MagicMock(spec=CMMCorePlus)
    core.getXYStageDevice.return_value = "XY"
    core.getDeviceType.return_value = DeviceType.XYStageDevice
    core.hasProperty.return_value = True
    core.hasPropertyLimits.return_value = False
    core.getAllowedPropertyValues.return_value = ()
    speed = 0.1

    def set_speed(_device, _property, value):
        nonlocal speed
        speed = round(float(value), 4)

    def read_speed(_device, _property):
        if fail_readback and speed != 0.1:
            raise RuntimeError("speed readback failed")
        return str(speed)

    core.setProperty.side_effect = set_speed
    core.getProperty.side_effect = read_speed
    if fail_readback:
        with pytest.raises(RuntimeError, match="speed readback failed"):
            resolve_stage_scan_timing(core, 0.4, 3, 20.0)
    else:
        actual_speed, exposure = resolve_stage_scan_timing(core, 0.4, 3, 20.0)
        assert actual_speed == 0.0067
        assert exposure == 19.9
        assert actual_speed * exposure * 3 == pytest.approx(0.4, abs=0.0001)
    assert speed == 0.1


@pytest.mark.parametrize(
    "step,channels,exposure",
    [(0, 1, 5), (float("nan"), 1, 5), (0.4, 0, 5), (0.4, 1, 0), (0.4, 1, float("inf"))],
)
def test_scan_timing_rejects_nonphysical_inputs_before_device_access(
    step, channels, exposure
):
    core = MagicMock(spec=CMMCorePlus)
    with pytest.raises(ValueError, match="positive step, exposure, and channel count"):
        resolve_stage_scan_timing(core, step, channels, exposure)
    core.setProperty.assert_not_called()


@pytest.mark.parametrize(
    "readback,message",
    [
        ("0", "invalid scan speed"),
        ("nan", "invalid scan speed"),
        ("1000", "below the camera command precision"),
    ],
)
def test_scan_timing_rejects_invalid_adapter_results_and_restores_speed(
    readback, message
):
    core = MagicMock(spec=CMMCorePlus)
    core.getXYStageDevice.return_value = "XY"
    core.getDeviceType.return_value = DeviceType.XYStageDevice
    core.hasProperty.return_value = True
    core.hasPropertyLimits.return_value = False
    core.getAllowedPropertyValues.return_value = ()
    core.getProperty.side_effect = ["0.1", readback]
    with pytest.raises(ValueError, match=message):
        resolve_stage_scan_timing(core, 0.4, 3, 20)
    assert core.setProperty.call_args.args == ("XY", XY_SPEED_PROPERTIES["x"], "0.1")
