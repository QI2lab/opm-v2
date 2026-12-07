"""Categorize the OPM test suite without loading category-specific fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

TEST_CATEGORIES = {"unit": "unit", "gui": "integration", "integration": "integration"}


@pytest.fixture(autouse=True)
def hardware_io_boundary(monkeypatch) -> None:
    """Reject instrument configuration and real device transports in every test."""
    import importlib
    from types import ModuleType, SimpleNamespace

    import pyfirmata2
    import serial

    from opm_v2 import _app

    def unmocked_transport(*_args, **_kwargs):
        raise AssertionError("Hardware I/O must use a test mock")

    monkeypatch.setattr(serial, "Serial", unmocked_transport)
    monkeypatch.setattr(pyfirmata2, "Arduino", unmocked_transport)
    initialize_store = _app.ConfigStore.__init__
    create_gui = _app.create_mmgui

    def demo_gui(*args, **kwargs):
        config = kwargs.get("mm_config")
        assert config is False or (
            config is not None and Path(config).name == "MMConfig_demo.cfg"
        ), "Instrument configuration is forbidden in tests"
        return create_gui(*args, **kwargs)

    def test_configuration(store, path):
        assert Path(path).resolve() != _app.DEFAULT_CONFIG_PATH.resolve(), (
            "Tests must use a temporary OPM configuration"
        )
        initialize_store(store, path)

    monkeypatch.setattr(_app, "create_mmgui", demo_gui)
    monkeypatch.setattr(_app.ConfigStore, "__init__", test_configuration)
    ni = importlib.import_module("opm_v2.hardware.OPMNIDAQ")
    picard = importlib.import_module("opm_v2.hardware.PicardShutter")
    mirror = importlib.import_module("opm_v2.hardware.AOMirror")
    load_ni, load_picard = ni._load_daqmx, picard._load_piusb

    def ni_driver():
        load_ni()
        if isinstance(ni.daqmx, ModuleType):
            monkeypatch.setattr(ni.daqmx, "Task", unmocked_transport)
            monkeypatch.setattr(ni.daqmx, "DAQmxResetDevice", unmocked_transport)

    def picard_driver():
        load_picard()
        assert picard.PiUsbNet is None or isinstance(
            picard.PiUsbNet, SimpleNamespace
        ), "The Picard SDK must use a test mock"

    monkeypatch.setattr(ni, "_load_daqmx", ni_driver)
    monkeypatch.setattr(picard, "_load_piusb", picard_driver)
    if mirror.wkpy is not None:
        monkeypatch.setattr(mirror.wkpy, "WavefrontCorrector", unmocked_transport)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark each test using its immediate category directory.

    Parameters
    ----------
    items : list[pytest.Item]
        Tests collected beneath the shared ``tests`` root.
    """
    tests_root = Path(__file__).parent.resolve()
    for item in items:
        try:
            relative_path = Path(str(item.path)).resolve().relative_to(tests_root)
        except ValueError:
            continue
        category = relative_path.parts[0]
        item.add_marker(TEST_CATEGORIES[category])
