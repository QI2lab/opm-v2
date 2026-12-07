"""Test launcher arguments and logging with application creation mocked."""

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from opm_v2 import _app, _main


@pytest.mark.parametrize(
    "arguments,mm_config,simulation",
    [
        ([], None, None),
        (["--demo"], "MMConfig_demo.cfg", True),
        (["--mm-config", "instrument.cfg"], "instrument.cfg", None),
    ],
)
def test_launcher_passes_arguments_without_opening_hardware(
    monkeypatch, arguments, mm_config, simulation
):
    launch = MagicMock()
    monkeypatch.setattr(_main, "launch_opm_app", launch)
    monkeypatch.setattr(_main, "configure_logging", MagicMock())
    assert _main.main(["--config", "settings.json", *arguments]) == 0
    launch.assert_called_once_with(
        config_path=Path("settings.json"),
        mm_config=mm_config,
        simulate_hardware=simulation,
    )


def test_logging_configuration_is_idempotent_and_keeps_instrument_errors_visible(
    monkeypatch,
):
    logger = logging.getLogger("opm_v2")
    before = (
        logger.handlers[:],
        logger.level,
        logger.propagate,
        logging.raiseExceptions,
    )
    other_levels = {
        name: logging.getLogger(name).level
        for name in ("pymmcore-plus", "numba", "matplotlib.font_manager")
    }
    monkeypatch.setattr(_main.warnings, "filterwarnings", MagicMock())
    try:
        logger.handlers = []
        _main.configure_logging()
        _main.configure_logging()
        assert len(logger.handlers) == 1
        assert logger.level == logging.INFO and not logger.propagate
        assert logging.getLogger("pymmcore-plus").level == logging.INFO
    finally:
        logger.handlers, logger.level, logger.propagate, logging.raiseExceptions = (
            before
        )
        for name, level in other_levels.items():
            logging.getLogger(name).setLevel(level)


def test_application_entry_point_delegates_to_the_launcher(monkeypatch):
    launch = MagicMock()
    monkeypatch.setattr(_app, "launch_opm_app", launch)
    assert _app.main() == 0
    launch.assert_called_once_with(config_path=_app.DEFAULT_CONFIG_PATH)


def test_instrument_launch_fails_before_gui_or_hardware_creation(monkeypatch):
    create_gui = MagicMock()
    monkeypatch.setattr(_app, "create_mmgui", create_gui)
    with pytest.raises(AssertionError, match="temporary OPM configuration"):
        _app.launch_opm_app(config_path=_app.DEFAULT_CONFIG_PATH)
    create_gui.assert_not_called()


def test_unmocked_serial_and_firmata_connections_are_blocked():
    import pyfirmata2
    import serial

    for transport in (serial.Serial, pyfirmata2.Arduino):
        with pytest.raises(AssertionError, match="Hardware I/O"):
            transport(port="COM1")
