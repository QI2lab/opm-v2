"""Test standalone calibration UI and closed-loop commands using a mocked SDK."""

import importlib
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from tests._wavefront_sensor import WavefrontSensorDriver


@pytest.fixture
def calibration_module(monkeypatch, tmp_path):
    module = importlib.import_module(
        "opm_v2.hardware.wfc_setup_scripts.closed_loop_main"
    )
    driver = WavefrontSensorDriver()
    monkeypatch.setattr(module, "wkpy", driver)
    for name in (
        "HASO_CONFIG_FILE_PATH",
        "WFC_CONFIG_FILE_PATH",
        "INTERACTION_MATRIX_FILE_PATH",
        "CLOSED_LOOP_UI_PATH",
    ):
        path = tmp_path / name
        path.touch()
        monkeypatch.setattr(module, name, path)
    monkeypatch.setattr(module, "output_file_path", tmp_path / "correction.wcs")
    monkeypatch.setattr(module, "time", SimpleNamespace(sleep=MagicMock()))
    return module, driver


@pytest.fixture
def calibration(calibration_module, qtbot, monkeypatch, caplog):
    module, driver = calibration_module
    caplog.set_level(logging.WARNING, logger="matplotlib")
    window = QWidget()
    layout = QVBoxLayout(window)
    controls = {
        **dict.fromkeys(
            ("AcquisitionStatus", "HasoStatus", "WFCStatus", "RMSValue", "PVValue"),
            QLabel,
        ),
        **dict.fromkeys(("HasoFilePath", "WFCFilePath", "BackupFilePath"), QLineEdit),
        **dict.fromkeys(
            (
                "StartButton",
                "WFSconnectButton",
                "WFSdisconnectButton",
                "WFCconnectButton",
                "WFCdisconnectButton",
                "getHasoFileButton",
                "getWFCFileButton",
                "getBackupFileButton",
            ),
            QPushButton,
        ),
        "nbLoop": QSpinBox,
    }
    for name, widget_type in controls.items():
        control = widget_type(window)
        setattr(window, name, control)
        layout.addWidget(control)
    window.nbLoop.setValue(2)
    for name in ("ImageDisplay", "PlotDisplay"):
        container = QWidget(window)
        QVBoxLayout(container)
        setattr(window, name, container)
        layout.addWidget(container)
    monkeypatch.setattr(module.uic, "loadUi", lambda *_: window)
    before = plt.get_fignums()
    interface = module.Interface()
    qtbot.addWidget(interface)
    qtbot.addWidget(window)
    qtbot.waitUntil(window.StartButton.isEnabled)
    yield interface, driver
    for number in set(plt.get_fignums()) - set(before):
        plt.close(number)


@pytest.mark.parametrize(
    "tilt,curvature", [(False, False), (False, True), (True, False), (True, True)]
)
def test_calibration_buttons_run_and_display_closed_loop(
    calibration, calibration_module, qtbot, monkeypatch, tilt, curvature
):
    interface, driver = calibration
    module, _ = calibration_module
    monkeypatch.setattr(module, "include_tilt", tilt)
    monkeypatch.setattr(module, "include_curvature", curvature)
    window = interface.window
    assert window.HasoStatus.isEnabled() and window.WFCStatus.isEnabled()
    assert window.HasoFilePath.text() == str(module.HASO_CONFIG_FILE_PATH)
    qtbot.mouseClick(window.StartButton, Qt.MouseButton.LeftButton)
    # After two iterations with gain 0.2, the measured, correctable
    # aberrations have decreased by (1 - 0.2)**2. The unselected
    # low-order reference groups must remain unchanged.
    target = driver.aberration.copy()
    target[3:] = 0
    if tilt:
        target[:2] = 0
    if curvature:
        target[2] = 0
    initial_error = driver.aberration - target
    residual = driver.aberration + driver.influence @ driver.voltage - target
    np.testing.assert_allclose(residual, initial_error * 0.8**2, atol=1e-4)
    manager = driver.CorrDataManager.return_value
    assert manager.compute_closed_loop_iteration.call_count == 2
    driver.WavefrontCorrector.return_value.save_current_positions_to_file.assert_called_once_with(
        str(module.output_file_path)
    )
    np.testing.assert_allclose(np.loadtxt(module.output_file_path), driver.voltage)
    driver.SlopesPostProcessorList.return_value.insert_filter.assert_any_call(
        0, tilt, tilt, curvature, True, True, True
    )
    assert not window.AcquisitionStatus.isEnabled()
    assert window.StartButton.isEnabled()
    # The display describes the last measured (not extrapolated) wavefront.
    assert float(window.RMSValue.text()) == pytest.approx(
        np.std(initial_error * 0.8), abs=1e-4
    )
    assert float(window.PVValue.text()) == pytest.approx(
        np.ptp(initial_error * 0.8), abs=1e-4
    )
    assert len(interface.image_ax.images) == 1
    assert not interface.image_ax.yaxis_inverted()
    qtbot.mouseClick(window.WFSdisconnectButton, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(window.WFCdisconnectButton, Qt.MouseButton.LeftButton)
    assert not window.HasoStatus.isEnabled() and not window.WFCStatus.isEnabled()
    assert not window.StartButton.isEnabled()


def test_calibration_file_buttons_update_paths(
    calibration, calibration_module, qtbot, monkeypatch, tmp_path
):
    interface, _ = calibration
    module, _ = calibration_module
    window = interface.window
    qtbot.mouseClick(window.WFSdisconnectButton, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(window.WFCdisconnectButton, Qt.MouseButton.LeftButton)
    path = str(tmp_path / "chosen.dat")
    dialog = MagicMock()
    dialog.return_value.getOpenFileName.return_value = (path, "")
    monkeypatch.setattr(module.QtWidgets, "QFileDialog", dialog)
    for button, field, attribute in (
        (window.getHasoFileButton, window.HasoFilePath, "haso_path"),
        (window.getWFCFileButton, window.WFCFilePath, "wfc_path"),
        (window.getBackupFileButton, window.BackupFilePath, "backup_path"),
    ):
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        assert field.text() == getattr(interface, attribute) == path


def test_failed_calibration_iteration_restores_controls(
    calibration, calibration_module, qtbot, capsys
):
    interface, driver = calibration
    module, _ = calibration_module
    driver.CorrDataManager.side_effect = RuntimeError("SDK error")
    qtbot.mouseClick(interface.window.StartButton, Qt.MouseButton.LeftButton)
    assert "SDK error" in capsys.readouterr().out
    assert interface.window.StartButton.isEnabled()
    assert not interface.window.AcquisitionStatus.isEnabled()
    module.time.sleep.assert_called_with(1.5)
    driver.WavefrontCorrector.return_value.move_to_relative_positions.assert_not_called()


@pytest.mark.parametrize("missing", ["haso_path", "wfc_path", "backup_path"])
def test_autoconnect_reports_missing_calibration_files(
    calibration, calibration_module, missing, tmp_path
):
    interface, _ = calibration
    setattr(interface, missing, str(tmp_path / "missing.dat"))
    interface.auto_connect_hardware()
    module, _ = calibration_module
    module.time.sleep.assert_called_with(1.5)


def test_sdk_connection_failures_reach_status_bar(calibration, calibration_module):
    interface, driver = calibration
    module, _ = calibration_module
    for connection in ("haso", "wfc"):
        getattr(interface, f"disconnect_{connection}")()
        factory = driver.Camera if connection == "haso" else driver.WavefrontCorrector
        factory.side_effect = RuntimeError("connection failed")
        getattr(interface, f"connect_{connection}")()
        assert not interface.window.StartButton.isEnabled()
    module.time.sleep.assert_called_with(1.5)


def test_wavekit_path_setup_and_dll_loading_are_isolated(
    calibration_module, monkeypatch, tmp_path, capsys
):
    module, _ = calibration_module
    root = tmp_path / "wavekit"
    package = root / "wavekit_py"
    dlls = root / "dlls"
    dll = dlls / "driver.dll"
    for name, path in (
        ("WAVEKIT_PYTHON_ROOT", root),
        ("WAVEKIT_PACKAGE_DIR", package),
        ("WAVEKIT_DLL_DIR", dlls),
        ("WAVEKIT_DLL_PATH", dll),
    ):
        monkeypatch.setattr(module, name, path)
    for path in (root, package, dlls, dll):
        with pytest.raises(FileNotFoundError):
            module.setup_wavekit_paths()
        if path == dll:
            path.touch()
        else:
            path.mkdir()
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setenv("PATH", module.os.environ["PATH"])
    handles = []
    monkeypatch.setattr(module, "DLL_DIRECTORY_HANDLES", handles)
    register = MagicMock()
    monkeypatch.setattr(module.os, "add_dll_directory", register)
    module.setup_wavekit_paths()
    assert sys.path[-2:] == [str(root), str(package)]
    assert handles == [register.return_value]
    register.assert_called_once_with(str(dlls))
    cwd = Path.cwd()
    loader = MagicMock(return_value=object())
    monkeypatch.setattr(module.ctypes.cdll, "LoadLibrary", loader)
    assert module.load_wavekit_dll() is loader.return_value
    assert Path.cwd() == cwd
    loader.assert_called_once_with(str(dll))
    loader.side_effect = OSError("DLL missing")
    with pytest.raises(Exception, match="DLL missing"):
        module.load_wavekit_dll()
    assert Path.cwd() == cwd
    module.print_wavekit_diagnostics()
    assert str(dll) in capsys.readouterr().out


def test_standalone_entry_point_loads_sdk_before_constructing_ui(
    calibration_module, monkeypatch
):
    module, driver = calibration_module
    setup = MagicMock()
    application = MagicMock()
    interface = MagicMock()
    library = SimpleNamespace(load_dll=None)
    monkeypatch.setattr(module, "setup_wavekit_paths", setup)
    monkeypatch.setattr(module, "QtWidgets", SimpleNamespace(QApplication=application))
    monkeypatch.setattr(module, "Interface", interface)
    monkeypatch.setitem(sys.modules, "wavekit_py", driver)
    monkeypatch.setitem(sys.modules, "io_thirdparty_load_library", library)
    module.main()
    setup.assert_called_once_with()
    assert module.wkpy is driver and library.load_dll is module.load_wavekit_dll
    application.assert_called_once_with(sys.argv)
    interface.assert_called_once_with()
    application.return_value.exec.assert_called_once_with()
