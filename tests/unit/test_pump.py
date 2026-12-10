"""Exercise pump behavior and physical serial framing through a protocol fake."""

from unittest.mock import MagicMock

import pytest
from tests._hardware_mocks import PumpSerial

from opm_v2.hardware.APump import APump


@pytest.mark.parametrize("simulate", [True, False])
@pytest.mark.parametrize("flip", [True, False])
def test_pump_status_tracks_commands_and_remote_control(monkeypatch, simulate, flip):
    serial = PumpSerial()
    factory = MagicMock(return_value=serial)
    monkeypatch.setattr("opm_v2.hardware.APump.serial.Serial", factory)
    pump = APump({"simulate_pump": simulate, "flip_flow_direction": flip})
    assert APump.instance() is pump
    assert pump.getIdentification() == ("SIMULATED APUMP" if simulate else "MOCK PUMP")
    for direction in ("Forward", "Reverse"):
        pump.startFlow(12.34, direction)
        status = pump.getStatus()
        assert status[:4] == ("Flowing", 12.34, direction, "Remote")
    assert pump.stopFlow()
    assert pump.getStatus()[:3] == ("Stopped", 0.0, "Not Running")
    pump.close()
    assert pump.serial.closed and not pump.serial.remote
    if simulate:
        factory.assert_not_called()
    else:
        assert serial.closed
        assert b"\x9e" in serial.writes
        assert b"\xff" in serial.writes
        assert [command for command in serial.commands if command in ("K>", "K<")] == (
            ["K<", "K<", "K>"] if flip else ["K>", "K>", "K<"]
        )
        assert serial.commands[-1] == "SK"


def test_pump_unit_selection_accepts_the_device_echo(monkeypatch):
    serial = PumpSerial()
    monkeypatch.setattr("opm_v2.hardware.APump.serial.Serial", lambda **_: serial)
    pump = APump({"simulate_pump": False})
    assert pump.selectUnit(30)
    assert serial.writes[-1] == b"\x9e"


def test_failed_pump_connection_does_not_register_a_partial_controller(monkeypatch):
    def fail(**_):
        raise OSError("COM port unavailable")

    monkeypatch.setattr("opm_v2.hardware.APump.serial.Serial", fail)
    with pytest.raises(OSError, match="COM port unavailable"):
        APump({"simulate_pump": False})
    with pytest.raises(RuntimeError, match="initialized before instance"):
        APump.instance()
