"""Verify ASI serial commands, units, and command ordering without a device."""

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from opm_v2.hardware import ASI


def test_busy_polling_restores_command_mode(monkeypatch):
    core = MagicMock()
    core.getProperty.side_effect = ["B", "B", "N"]
    delays = []
    monkeypatch.setattr(ASI, "time", SimpleNamespace(sleep=delays.append))
    ASI.check_if_busy(core)
    assert core.setProperty.call_args_list == [
        call("TigerCommHub", "OnlySendSerialCommandOnChange", "No"),
        *[call("TigerCommHub", "SerialCommand", "STATUS")] * 3,
        call("TigerCommHub", "OnlySendSerialCommandOnChange", "Yes"),
    ]
    assert delays == [0.01] * 3


def test_busy_poll_failure_restores_command_mode():
    core = MagicMock()
    core.getProperty.side_effect = OSError("serial connection lost")
    with pytest.raises(OSError, match="serial connection lost"):
        ASI.check_if_busy(core)
    assert core.setProperty.call_args == call(
        "TigerCommHub", "OnlySendSerialCommandOnChange", "Yes"
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_joystick_configuration(enabled):
    core = MagicMock()
    ASI.set_joystick_mode(core, "XY", "Z", enabled)
    assert core.setProperty.call_args_list == [
        call("XY", "JoystickEnabled", "Yes" if enabled else "No"),
        call("Z", "JoystickInput", "22 - right wheel" if enabled else "0 - none"),
    ]


@pytest.mark.parametrize("axis", ["X", "Y"])
def test_axis_speed_preserves_millimeter_units(axis):
    core = MagicMock()
    ASI.set_axis_speed(core, axis, 0.125)
    core.setProperty.assert_called_once_with(
        "TigerCommHub", "SerialCommand", f"SPEED {axis}=0.125"
    )


def test_position_moves_wait_for_the_addressed_devices():
    core = MagicMock()
    core.getXYStageDevice.return_value = "XY"
    core.getFocusDevice.return_value = "Z"
    core.getXYPosition.return_value = (1.25, -2.5)
    core.getPosition.return_value = 3.75
    ASI.set_xy_position(core, 1.25, -2.5)
    ASI.set_z_position(core, 3.75)
    core.setXYPosition.assert_called_once_with(1.25, -2.5)
    core.setZPosition.assert_called_once_with(3.75)
    assert core.waitForDevice.call_args_list == [call("XY"), call("Z")]
    assert ASI.get_xyz_position(core) == (1.25, -2.5, 3.75)


def test_scan_setup_and_trigger_commands_preserve_order():
    core = MagicMock()
    ASI.set_1d_stage_scan(core)
    ASI.set_1d_stage_scan_area(core, 1.125, 2.5)
    ASI.setup_start_trigger_output(core)
    ASI.start_1d_stage_scan(core)
    assert core.setProperty.call_args_list == [
        call("TigerCommHub", "SerialCommand", "1SCAN X? Y=0 Z=9 F=0"),
        call("TigerCommHub", "SerialCommand", "1SCANR X=1.125 Y=2.5 R=10"),
        call("PLogic:E:36", "PointerPosition", 33),
        call("PLogic:E:36", "EditCellConfig", 46),
        call("TigerCommHub", "SerialCommand", "1SCAN"),
    ]
