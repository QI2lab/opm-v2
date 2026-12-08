"""Categorize the OPM test suite without loading category-specific fixtures."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

TEST_CATEGORIES = {"unit": "unit", "gui": "integration", "integration": "integration"}


@pytest.fixture
def thread_errors(monkeypatch):
    """Collect worker exceptions for explicit failure-path assertions."""
    errors = []
    monkeypatch.setattr(
        threading, "excepthook", lambda args: errors.append(args.exc_value)
    )
    return errors


@pytest.fixture(autouse=True)
def hardware_io_boundary(monkeypatch) -> None:
    """Reject instrument configuration and real device transports in every test."""
    import importlib

    import pyfirmata2
    import serial

    from opm_v2 import _app
    from opm_v2._update_config_widget import OPMSettingsV2

    def unmocked_transport(*_args, **_kwargs):
        """Fail any attempted direct serial hardware access."""
        raise AssertionError("Hardware I/O must use a test mock")

    monkeypatch.setattr(serial, "Serial", unmocked_transport)
    monkeypatch.setattr(pyfirmata2, "Arduino", unmocked_transport)
    # Real loaders remain testable, but can only load an explicitly installed fake.
    for module in ("PyDAQmx", "PiUsbNet", "clr", "wavekit_py"):
        monkeypatch.setitem(sys.modules, module, None)
    for module, attribute in (
        ("OPMNIDAQ", "daqmx"),
        ("PicardShutter", "PiUsbNet"),
        ("AOMirror", "wkpy"),
    ):
        monkeypatch.setattr(
            importlib.import_module(f"opm_v2.hardware.{module}"), attribute, None
        )

    initialize_store = _app.ConfigStore.__init__
    initialize_widget = OPMSettingsV2.__init__
    create_gui = _app.create_mmgui

    def demo_gui(*args, **kwargs):
        """Allow native demo GUI creation but reject instrument adapter configurations."""
        config = kwargs.get("mm_config")
        assert config is False or (
            config is not None and Path(config).name == "MMConfig_demo.cfg"
        ), "Instrument configuration is forbidden in tests"
        return create_gui(*args, **kwargs)

    def check_test_config(path):
        """Reject writes through the canonical instrument configuration path."""
        assert Path(path).resolve() != _app.DEFAULT_CONFIG_PATH.resolve(), (
            "Tests must use a temporary OPM configuration"
        )

    def test_configuration(store, path):
        """Construct the real configuration store after checking its test path."""
        check_test_config(path)
        initialize_store(store, path)

    def test_widget(widget, config_path, parent=None):
        """Construct the real settings widget after checking its test path."""
        check_test_config(config_path)
        initialize_widget(widget, config_path, parent)

    monkeypatch.setattr(_app, "create_mmgui", demo_gui)
    monkeypatch.setattr(_app.ConfigStore, "__init__", test_configuration)
    monkeypatch.setattr(OPMSettingsV2, "__init__", test_widget)


@pytest.fixture(autouse=True)
def reset_acquisition_singletons(hardware_io_boundary):
    """Give each test a fresh set of hardware controller instances."""
    from opm_v2.hardware.AOMirror import AOMirror
    from opm_v2.hardware.APump import APump
    from opm_v2.hardware.ElveFlow import OB1Controller
    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
    from opm_v2.hardware.PicardShutter import PicardShutter

    controllers = (AOMirror, APump, OB1Controller, OPMNIDAQ, PicardShutter)
    for controller in controllers:
        controller.reset_instance()
    yield
    for controller in controllers:
        controller.reset_instance()


@pytest.fixture
def physical_daq(monkeypatch):
    """Run the production NI-DAQ controller against the shared SDK fake."""
    import importlib

    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
    from tests._hardware_mocks import DAQDriver

    driver = DAQDriver()
    module = importlib.import_module("opm_v2.hardware.OPMNIDAQ")
    monkeypatch.setattr(module, "daqmx", driver)
    daq = OPMNIDAQ(simulate=False)
    yield daq, driver
    driver.failure = None
    driver.hold_reset = False
    driver.reset_in_progress = False
    daq.reset()
    daq.simulate = True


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
