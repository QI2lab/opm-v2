"""Keep simulated shutter control independent of the vendor .NET runtime."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from tests._hardware_mocks import PicardDevice

from opm_v2.hardware import PicardShutter as shutter_module


class UsbError(RuntimeError):
    pass


@pytest.fixture
def physical_shutter(monkeypatch):
    device = PicardDevice()
    driver = SimpleNamespace(
        Shutter=lambda: device,
        ShutterState=SimpleNamespace(Open="Open", Closed="Closed"),
        UsbDeviceException=UsbError,
    )
    monkeypatch.setattr(shutter_module, "PiUsbNet", driver)
    shutter = shutter_module.PicardShutter(shutter_id=7, verbose=True)
    return shutter, device


def test_physical_shutter_uses_state_callbacks_and_verified_readback(
    physical_shutter, capsys
):
    shutter, device = physical_shutter
    assert shutter_module.PicardShutter.instance() is shutter
    assert device.identifiers == [7]
    shutter.openShutter()
    assert shutter.state == device.State == "Open"
    shutter.printShutterState()
    assert "Open" in capsys.readouterr().out
    shutter.shutDown()
    assert device.State == shutter.state == "Closed"
    assert shutter.shutter is None and not shutter.is_connected


def test_shutter_timeout_does_not_report_unapplied_state(physical_shutter, monkeypatch):
    shutter, device = physical_shutter
    device.acknowledge = False
    ticks = iter([0.0, 11.0])
    monkeypatch.setattr(
        shutter_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None),
    )
    with pytest.raises(TimeoutError, match="timeout"):
        shutter.openShutter()
    assert shutter.state == device.State == "Closed"


def test_shutter_usb_failure_reaches_the_caller(physical_shutter):
    shutter, device = physical_shutter
    device.failure = UsbError("USB disconnected")
    with pytest.raises(RuntimeError, match="USB disconnected"):
        shutter.openShutter()
    assert shutter.state == device.State == "Closed"


def test_simulated_shutter_never_loads_vendor_runtime():
    """Operate the simulated shutter even when the physical loader is unavailable."""
    with patch.object(
        shutter_module, "_load_piusb", side_effect=AssertionError("Vendor SDK loaded")
    ):
        shutter = shutter_module.PicardShutter(simulate=True)
        shutter.openShutter()
        assert shutter.state == "Open"
        shutter.closeShutter()
        assert shutter.state == "Closed"
        assert shutter.is_connected


def test_physical_shutter_reports_missing_runtime(monkeypatch):
    """Retain a useful driver error when physical mode cannot import pythonnet."""
    monkeypatch.setattr(shutter_module, "PiUsbNet", None)
    monkeypatch.setattr(shutter_module, "_piusb_import_error", None)
    monkeypatch.setitem(sys.modules, "clr", None)
    with pytest.raises(RuntimeError, match="PiUsbNet could not be loaded") as error:
        shutter_module.PicardShutter(shutter_id=1)
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    with pytest.raises(RuntimeError, match="initialized before instance"):
        shutter_module.PicardShutter.instance()


@pytest.mark.parametrize("usb_error", [False, True])
def test_failed_usb_open_does_not_publish_a_disconnected_shutter(
    monkeypatch, usb_error
):
    device = PicardDevice()
    device.IsConnected = False
    if usb_error:
        device.Open = MagicMock(side_effect=UsbError("USB unavailable"))
    monkeypatch.setattr(
        shutter_module,
        "PiUsbNet",
        SimpleNamespace(Shutter=lambda: device, UsbDeviceException=UsbError),
    )
    with pytest.raises(RuntimeError, match="connect"):
        shutter_module.PicardShutter(shutter_id=7)
    with pytest.raises(RuntimeError, match="initialized before instance"):
        shutter_module.PicardShutter.instance()
