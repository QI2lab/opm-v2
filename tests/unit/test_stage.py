"""Test speed selection through pymmcore-plus's real property interface."""

from unittest.mock import MagicMock

import pytest
from pymmcore_plus import CMMCorePlus, DeviceType
from pymmcore_plus.core import DeviceProperty

from opm_v2.hardware.stage import XY_SPEED_PROPERTIES, constrain_stage_speed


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
