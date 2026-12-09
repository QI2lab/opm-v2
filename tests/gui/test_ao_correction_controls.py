"""Test AO mirror commands and correction-settings persistence."""

import json

import numpy as np
import pytest
from pymmcore_gui._qt.QtCore import Qt
from useq import MDASequence

from opm_v2._update_config_widget import OPMSettingsV2
from opm_v2.utils.ao_policy import PREVIOUS_AO, PREVIOUS_Z, USE_START


@pytest.mark.parametrize(
    "selection,reference",
    [
        ("system flat", "system_flat"),
        ("factory flat", "factory_flat"),
        ("zeros", "zeros_voltage"),
        ("last optimized", "factory_flat"),
    ],
)
def test_gui_mirror_selection_applies_correction(
    ao_app, qtbot, selection, reference, mock_device_drivers
):
    """Drive the real GUI connection and verify voltage and coefficient readback."""
    controller, path = ao_app
    settings = controller.opm_settings_widget
    mirror = controller.opm_ao_mirror
    assert not mirror.simulate
    combo = settings.cmbx_ao_starting_correction
    if selection == "system flat":
        qtbot.keyClick(combo, Qt.Key.Key_End)
    assert combo.currentText() != selection
    assert mirror.apply_factory_flat_voltage()
    optimized_coefficients = np.linspace(
        -0.15, 0.15, mirror.current_coeffs.size, dtype=np.float32
    )
    assert mirror.set_modal_coefficients(optimized_coefficients)
    mirror.update_optimized_array()
    optimized_voltage = mirror.current_voltage.copy()
    # Begin each case in a state different from every selectable correction.
    assert mirror.set_modal_coefficients(optimized_coefficients + 0.1)
    before = mirror.current_voltage.copy()

    target = combo.findText(selection)
    direction = Qt.Key.Key_Down if target > combo.currentIndex() else Qt.Key.Key_Up
    for _ in range(abs(target - combo.currentIndex())):
        qtbot.keyClick(combo, direction)

    assert combo.currentText() == selection
    expected_voltage = {
        "system flat": mirror.system_flat_voltage,
        "factory flat": mirror.factory_flat_voltage,
        "zeros": mirror.zeros_voltage,
        "last optimized": optimized_voltage,
    }[selection]
    assert not np.allclose(before, expected_voltage)
    np.testing.assert_allclose(mirror.current_voltage, expected_voltage)
    np.testing.assert_allclose(mock_device_drivers.mirror.voltage, expected_voltage)
    np.testing.assert_allclose(
        mirror.current_coeffs,
        optimized_coefficients if selection == "last optimized" else 0,
    )
    assert mirror._reference_state == reference
    np.testing.assert_array_equal(mirror.optimized_voltage, optimized_voltage)
    np.testing.assert_array_equal(mirror.optimized_modal_coeffs, optimized_coefficients)
    for snapshot in (
        json.loads(path.read_text()),
        controller.config,
        controller.opm_engine._config,
    ):
        assert snapshot["acq_config"]["AO"]["starting_correction"] == selection

    # Other settings must not reset the correction currently on the mirror.
    assert mirror.set_modal_coefficients(optimized_coefficients + 0.2)
    current_voltage = mirror.current_voltage.copy()
    settings.cmbx_ao_sequential_correction.setCurrentText(PREVIOUS_AO)
    settings.spbx_num_iterations.setValue(settings.spbx_num_iterations.value() + 1)
    np.testing.assert_array_equal(mirror.current_voltage, current_voltage)


@pytest.mark.parametrize("failure", ["voltage limits", "modal SDK"])
def test_gui_reports_rejected_mirror_correction(ao_app, qtbot, caplog, failure):
    """Reject invalid or failed device commands without reporting success."""
    controller, _ = ao_app
    mirror = controller.opm_ao_mirror
    combo = controller.opm_settings_widget.cmbx_ao_starting_correction
    combo.setCurrentText("last optimized")
    before = mirror.current_voltage.copy()
    if failure == "voltage limits":
        mirror.factory_flat_voltage[:] = 1.1
    else:
        mirror.modal_coeff.set_coefs_values.side_effect = OSError(
            "WaveKit disconnected"
        )
    caplog.clear()

    qtbot.keyClick(combo, Qt.Key.Key_Down)

    assert combo.currentText() == "factory flat"
    np.testing.assert_array_equal(mirror.current_voltage, before)
    assert "AO MIRROR UPDATE FAILED" in caplog.text
    assert "AO MIRROR STATE UPDATED" not in caplog.text


def test_gui_rejects_unacknowledged_actuator_command(
    ao_app, mock_device_drivers, qtbot, caplog
):
    controller, _ = ao_app
    mirror = controller.opm_ao_mirror
    combo = controller.opm_settings_widget.cmbx_ao_starting_correction
    combo.setCurrentText("last optimized")
    assert mirror.set_modal_coefficients(np.full(32, 0.5))
    before = mock_device_drivers.mirror.voltage.copy()
    mirror.wfc.move_to_absolute_positions.side_effect = lambda _: None
    caplog.clear()

    qtbot.keyClick(combo, Qt.Key.Key_Down)

    assert combo.currentText() == "factory flat"
    np.testing.assert_array_equal(mock_device_drivers.mirror.voltage, before)
    assert "AO MIRROR UPDATE FAILED" in caplog.text
    assert "AO MIRROR STATE UPDATED" not in caplog.text


def test_stop_button_requests_the_real_engine_safe_stop(ao_app, qtbot):
    controller, _ = ao_app
    settings = controller.opm_settings_widget
    engine = controller.opm_engine
    controller._opm_acquisition_active = True
    settings.set_acquisition_running(True)
    assert not engine._safe_stop_requested.is_set()
    qtbot.mouseClick(settings.stop_button, Qt.MouseButton.LeftButton)
    assert engine._safe_stop_requested.is_set()
    assert not settings.stop_button.isEnabled()
    assert "waiting for safe point" in settings.stop_button.text()
    controller.request_opm_stop()
    assert engine._safe_stop_requested.is_set()
    controller.mmc.mda.events.sequenceFinished.emit(MDASequence())
    assert not engine._safe_stop_requested.is_set()
    assert settings.run_button.isEnabled()
    assert not settings.stop_button.isEnabled()
    controller.request_opm_stop()
    assert settings.run_button.isEnabled()


@pytest.mark.parametrize(
    "mode,starting,expected",
    [
        ("at xyz position", "system flat", USE_START),
        ("at xyz position", "last optimized", PREVIOUS_AO),
        ("grid at start", "system flat", PREVIOUS_Z),
    ],
)
def test_correction_controls_restore_and_persist(
    qtbot,
    workspace_tmp_path,
    opm_config_factory,
    mode,
    starting,
    expected,
):
    """Restore explicit policies and persist edits to both correction controls."""
    config = opm_config_factory(
        mode="projection",
        updates={
            "acq_config": {
                "AO": {
                    "ao_mode": mode,
                    "starting_correction": starting,
                    "sequential_correction": expected,
                }
            }
        },
    )
    path = workspace_tmp_path / "ao-controls.json"
    path.write_text(json.dumps(config))
    widget = OPMSettingsV2(path)
    qtbot.addWidget(widget)
    assert widget.cmbx_ao_starting_correction.currentText() == starting
    assert widget.cmbx_ao_sequential_correction.currentText() == expected
    widget.cmbx_ao_starting_correction.setCurrentText("system flat")
    widget.cmbx_ao_sequential_correction.setCurrentText(PREVIOUS_AO)
    saved = json.loads(path.read_text())["acq_config"]["AO"]
    assert saved["starting_correction"] == "system flat"
    assert saved["sequential_correction"] == PREVIOUS_AO
    reopened = OPMSettingsV2(path)
    qtbot.addWidget(reopened)
    assert reopened.cmbx_ao_starting_correction.currentText() == "system flat"
    assert reopened.cmbx_ao_sequential_correction.currentText() == PREVIOUS_AO
