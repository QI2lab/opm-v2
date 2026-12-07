"""Test custom OPM GUI controls and configured end-to-end acquisitions."""

from __future__ import annotations

import json
from math import prod
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import zarr
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox
from pymmcore_plus.core._sequencing import SequencedEvent

from opm_v2._app import ConfigStore, OPMAppController, launch_opm_app
from opm_v2._update_config_widget import OPMSettingsV2
from opm_v2.engine.opm_custom_events import (
    ACTION_AO_GRID,
    ACTION_AO_OPTIMIZE,
    ACTION_ASI_SETUP_SCAN,
    ACTION_FLUIDICS,
    ACTION_O2O3_AUTOFOCUS,
)
from opm_v2.engine.opm_engine import OPMEngineV2
from opm_v2.utils.laser_modes import is_simultaneous


def _select_combo(qtbot, combo, index):
    """Select an option through the widget's keyboard event handler."""
    combo.setFocus()
    qtbot.keyClick(combo, Qt.Key.Key_Home)
    for _ in range(index):
        qtbot.keyClick(combo, Qt.Key.Key_Down)


def _edit_number(qtbot, control, value):
    """Commit typed input through the native spin box editor."""
    control.setFocus()
    control.lineEdit().selectAll()
    qtbot.keyClicks(control.lineEdit(), str(value))
    qtbot.keyClick(control.lineEdit(), Qt.Key.Key_Return)


def test_initial_channel_power_sliders_match_saved_endpoints(
    qtbot, workspace_tmp_path, opm_config_factory
):
    """Opening settings preserves the full slider range and saved laser powers."""
    config = opm_config_factory(
        mode="projection",
        active_channels=(0, 1),
        channel_powers=(0, 100),
    )
    path = opm_config_factory.write(config, workspace_tmp_path / "powers.json")
    settings = OPMSettingsV2(path)
    qtbot.addWidget(settings)

    for channel, value in (("405", 0), ("488", 100)):
        assert getattr(settings, f"sldr_{channel}_power").value() == value
        assert getattr(settings, f"spbx_{channel}_power").value() == value
    assert (
        json.loads(path.read_text())["acq_config"]["DAQ"]["channel_powers"]
        == (config["acq_config"]["DAQ"]["channel_powers"])
    )


@pytest.mark.parametrize("write_succeeds", [True, False])
def test_projection_dispatch_commits_displayed_range(
    workspace_tmp_path,
    qtbot,
    opm_config_factory,
    monkeypatch,
    write_succeeds,
):
    """Starting MDA must use the displayed range, even with a stale snapshot."""
    config_path = opm_config_factory.write(
        opm_config_factory(mode="projection", scan_range_um=10),
        workspace_tmp_path / "projection_range.json",
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)
    controller = object.__new__(OPMAppController)
    controller.config_store = ConfigStore(config_path)
    controller.config = controller.config_store.data
    controller.opm_settings_widget = settings
    controller.opm_engine = MagicMock()
    controller._opm_scan_footprint_active = False
    monkeypatch.setattr(settings, "_write_config", lambda: write_succeeds)
    settings.spbx_proj_image_range.setKeyboardTracking(False)
    settings.spbx_proj_image_range.lineEdit().setText("100")
    assert controller.config["acq_config"]["DAQ"]["scan_range_um"] == 10
    planned = []

    def capture_plan(optimize_now, mode, output):
        planned.append((mode, controller.config["acq_config"]["DAQ"]["scan_range_um"]))
        return None, None

    monkeypatch.setattr(controller, "create_opm_events", capture_plan)
    monkeypatch.setattr(controller, "timestamped_output_path", lambda path: path)
    controller.custom_execute_mda(workspace_tmp_path / "projection.ome.zarr")
    assert planned == [("projection", 100)]
    assert settings.spbx_mirror_image_range.value() == 100


def _read_config(path: Path) -> dict[str, Any]:
    """Read an OPM configuration from disk.

    Parameters
    ----------
    path : Path
        JSON configuration path.

    Returns
    -------
    dict[str, Any]
        Parsed OPM configuration.
    """
    return json.loads(path.read_text())


def _read_json_after_close(path: Path, qtbot) -> dict[str, Any]:
    """Wait for a finalized JSON document to become readable on Windows.

    Parameters
    ----------
    path : Path
        JSON document written during ome-writers finalization.
    qtbot : pytestqt.qtbot.QtBot
        Qt test helper used to process queued finalization callbacks.

    Returns
    -------
    dict[str, Any]
        Parsed finalized JSON document.
    """
    documents: list[dict[str, Any]] = []

    def json_is_available() -> bool:
        """Attempt one non-blocking read of the finalized document.

        Returns
        -------
        bool
            Whether a complete JSON document was read.
        """
        try:
            document = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        documents[:] = [document]
        return True

    qtbot.waitUntil(json_is_available, timeout=5000)
    return documents[0]


def _nested_value(config: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """Return a value from a nested configuration mapping.

    Parameters
    ----------
    config : dict[str, Any]
        OPM configuration mapping.
    keys : tuple[str, ...]
        Ordered keys leading to the requested value.

    Returns
    -------
    Any
        Value stored at the nested key path.
    """
    value: Any = config
    for key in keys:
        value = value[key]
    return value


def _combo_items(combo: QComboBox) -> list[str]:
    """Return every selectable string in a combo box.

    Parameters
    ----------
    combo : QComboBox
        Combo box to inspect.

    Returns
    -------
    list[str]
        Selectable values in display order.
    """
    return [combo.itemText(index) for index in range(combo.count())]


def _channel_widgets(settings: OPMSettingsV2) -> list[tuple[Any, ...]]:
    """Return each custom channel's slider, value, exposure, and state controls.

    Parameters
    ----------
    settings : OPMSettingsV2
        Custom OPM settings widget.

    Returns
    -------
    list[tuple[Any, ...]]
        Controls ordered according to the configuration channel arrays.
    """
    return [
        (
            settings.sldr_405_power,
            settings.spbx_405_power,
            settings.spbx_405_exp,
            settings.chx_405_state,
        ),
        (
            settings.sldr_488_power,
            settings.spbx_488_power,
            settings.spbx_488_exp,
            settings.chx_488_state,
        ),
        (
            settings.sldr_561_power,
            settings.spbx_561_power,
            settings.spbx_561_exp,
            settings.chx_561_state,
        ),
        (
            settings.sldr_638_power,
            settings.spbx_638_power,
            settings.spbx_638_exp,
            settings.chx_638_state,
        ),
        (
            settings.sldr_705_power,
            settings.spbx_705_power,
            settings.spbx_705_exp,
            settings.chx_705_state,
        ),
    ]


def test_picard_shutter_button_shows_and_emits_state(
    workspace_tmp_path, qtbot, opm_config_factory
) -> None:
    """Make the shutter's open state visually explicit and controllable."""
    config_path = opm_config_factory.write(
        opm_config_factory(mode="stage"),
        workspace_tmp_path / "picard_button.json",
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)
    requested_states: list[bool] = []
    settings.picard_shutter_requested.connect(requested_states.append)

    button = settings.picard_shutter_button
    assert not button.isChecked()
    assert "CLOSED" in button.text()
    assert "QPushButton:checked" in button.styleSheet()
    assert "#f59e0b" in button.styleSheet()

    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)

    assert button.isChecked()
    assert "OPEN" in button.text()
    assert requested_states == [True]

    settings.set_picard_shutter_open(False)

    assert not button.isChecked()
    assert "CLOSED" in button.text()
    assert requested_states == [True]


def test_opm_stop_button_reports_cooperative_stop_state(
    workspace_tmp_path, qtbot, opm_config_factory
) -> None:
    """Expose STOP only during acquisition and report its pending state."""
    config_path = opm_config_factory.write(
        opm_config_factory(mode="projection"),
        workspace_tmp_path / "stop_button.json",
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)
    stop_requests: list[bool] = []
    settings.stop_requested.connect(lambda: stop_requests.append(True))

    assert settings.run_button.isEnabled()
    assert not settings.stop_button.isEnabled()
    assert "#b71c1c" in settings.stop_button.styleSheet()

    settings.set_acquisition_running(True)
    assert not settings.run_button.isEnabled()
    assert settings.stop_button.isEnabled()
    qtbot.mouseClick(settings.stop_button, Qt.MouseButton.LeftButton)
    assert stop_requests == [True]

    settings.set_stop_pending()
    assert not settings.stop_button.isEnabled()
    assert "waiting for safe point" in settings.stop_button.text()

    settings.set_acquisition_idle()
    assert settings.run_button.isEnabled()
    assert not settings.stop_button.isEnabled()


def test_camera_crop_is_locked_during_acquisition(
    workspace_tmp_path, qtbot, opm_config_factory
) -> None:
    """Prevent unsafe ROI changes while an acquisition owns the camera."""
    config = opm_config_factory(mode="mirror", camera_shape=(64, 256))
    config_path = opm_config_factory.write(
        config, workspace_tmp_path / "locked_camera_crop.json"
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)

    settings.set_acquisition_running(True)
    assert not settings.group_camera_roi.isEnabled()
    assert not settings.spbx_roi_crop_y.isEnabled()
    assert settings.stop_button.isEnabled()

    settings.set_acquisition_idle()
    assert settings.group_camera_roi.isEnabled()
    assert settings.spbx_roi_crop_y.isEnabled()


def test_custom_widget_loads_reusable_configuration_without_resetting_it(
    workspace_tmp_path, qtbot, opm_config_factory
) -> None:
    """Verify that every persisted custom control is restored on construction."""
    config = opm_config_factory(
        mode="timelapse",
        active_channels=(0, 2),
        channel_powers=(11.0, 33.0),
        channel_exposures_ms=(6.0, 8.0),
        scan_range_um=8.0,
        scan_axis_step_um=1.25,
        updates={
            "acq_config": {
                "o2o3_mode": "per timepoint",
                "AO": {
                    "active_channel_id": "561nm",
                    "ao_mode": "once at start",
                    "starting_correction": "zeros",
                    "metric": "brightness",
                    "metric_acceptance": "accept all",
                    "modes_to_optimize": "high order first",
                    "daq_mode": "projection",
                    "lightsheet_mode": "off",
                    "num_averaged_frames": 7,
                    "num_scan_positions": 3,
                    "num_tile_positions": 4,
                },
                "stage_scan": {"max_stage_scan_range_um": 321.0},
            }
        },
    )
    config_path = opm_config_factory.write(
        config, workspace_tmp_path / "widget_restore.json"
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)

    assert settings.cmbx_opm_mode.currentText() == "timelapse"
    assert settings.cmbx_o2o3_mode.currentText() == "per timepoint"
    assert settings.cmbx_ao_active_channel.currentText() == "561nm"
    assert settings.cmbx_ao_mode.currentText() == "once at start"
    assert settings.cmbx_ao_starting_correction.currentText() == "zeros"
    assert settings.cmbx_ao_metric.currentText() == "brightness"
    assert settings.cmbx_ao_accept.currentText() == "accept all"
    assert settings.cmbx_ao_modes.currentText() == "high order first"
    assert settings.cmbx_ao_daq_mode.currentText() == "projection"
    assert settings.cmbx_ao_camera_mode.currentText() == "off"
    assert settings.spbx_averaged_frames.value() == 7
    assert settings.spbx_num_scan_positions.value() == 3
    assert settings.spbx_num_tile_positions.value() == 4
    assert settings.spbx_stage_image_range.value() == 321.0
    assert settings.spbx_scan_step_size.value() == 1.25

    persisted = _read_config(config_path)
    assert persisted["acq_config"]["DAQ"]["channel_states"] == [
        True,
        False,
        True,
        False,
        False,
    ]
    assert persisted["acq_config"]["DAQ"]["channel_powers"] == [
        11.0,
        0.0,
        33.0,
        0.0,
        0.0,
    ]
    assert persisted["acq_config"]["DAQ"]["channel_exposures_ms"] == [
        6.0,
        0.0,
        8.0,
        0.0,
        0.0,
    ]


def test_custom_widget_does_not_emit_settings_after_failed_write(
    workspace_tmp_path,
    qtbot,
    opm_config_factory,
    monkeypatch,
    capsys,
) -> None:
    """Report a write failure without publishing settings that were not saved.

    Parameters
    ----------
    workspace_tmp_path : pathlib.Path
        Workspace-local output directory.
    qtbot : pytestqt.qtbot.QtBot
        Qt test helper managing the settings widget.
    opm_config_factory : OpmConfigFactory
        Reusable OPM demo-configuration factory.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the final filesystem write.
    capsys : pytest.CaptureFixture[str]
        Fixture capturing the user-facing warning.
    """
    config_path = opm_config_factory.write(
        opm_config_factory(mode="projection"),
        workspace_tmp_path / "unwritable_widget.json",
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)
    emitted_settings = []
    settings.settings_changed.connect(emitted_settings.append)

    def fail_write(*_args, **_kwargs) -> None:
        """Simulate an operating-system write failure.

        Raises
        ------
        PermissionError
            Always, to represent an unwritable configuration file.
        """
        raise PermissionError("configuration is read-only")

    monkeypatch.setattr(Path, "write_text", fail_write)
    settings.update_config()

    assert emitted_settings == []
    assert "Could not write config file" in capsys.readouterr().out


def test_every_custom_combo_box_option_persists(
    workspace_tmp_path, qtbot, opm_config_factory
) -> None:
    """Exercise every enumerated option exposed by the custom OPM widget."""
    config = opm_config_factory(mode="stage")
    config_path = opm_config_factory.write(
        config, workspace_tmp_path / "widget_combos.json"
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)
    settings.show()

    combo_specs = [
        (settings.cmbx_opm_mode, ("acq_config", "opm_mode"), str),
        (settings.cmbx_laser_mode, ("acq_config", "DAQ", "laser_mode"), str),
        (settings.cmbx_o2o3_mode, ("acq_config", "o2o3_mode"), str),
        (settings.cmbx_fluidics_mode, ("acq_config", "fluidics"), str),
        (settings.cmbx_ao_mode, ("acq_config", "AO", "ao_mode"), str),
        (
            settings.cmbx_ao_starting_correction,
            ("acq_config", "AO", "starting_correction"),
            str,
        ),
        (
            settings.cmbx_ao_sequential_correction,
            ("acq_config", "AO", "sequential_correction"),
            str,
        ),
        (settings.cmbx_ao_metric, ("acq_config", "AO", "metric"), str),
        (
            settings.cmbx_ao_accept,
            ("acq_config", "AO", "metric_acceptance"),
            str,
        ),
        (
            settings.cmbx_ao_modes,
            ("acq_config", "AO", "modes_to_optimize"),
            str,
        ),
        (settings.cmbx_ao_daq_mode, ("acq_config", "AO", "daq_mode"), str),
        (
            settings.cmbx_ao_active_channel,
            ("acq_config", "AO", "active_channel_id"),
            str,
        ),
        (
            settings.cmbx_ao_camera_mode,
            ("acq_config", "AO", "lightsheet_mode"),
            str,
        ),
    ]
    assert {
        name
        for name in vars(settings)
        if name.startswith("cmbx_") and isinstance(getattr(settings, name), QComboBox)
    } == {
        "cmbx_opm_mode",
        "cmbx_o2o3_mode",
        "cmbx_fluidics_mode",
        "cmbx_laser_blanking",
        "cmbx_laser_mode",
        "cmbx_ao_active_channel",
        "cmbx_ao_mode",
        "cmbx_ao_starting_correction",
        "cmbx_ao_sequential_correction",
        "cmbx_ao_metric",
        "cmbx_ao_accept",
        "cmbx_ao_modes",
        "cmbx_ao_daq_mode",
        "cmbx_ao_camera_mode",
    }
    for combo, config_keys, transform in combo_specs:
        for index, option in enumerate(_combo_items(combo)):
            _select_combo(qtbot, combo, index)
            assert _nested_value(_read_config(config_path), config_keys) == transform(
                option
            )

    settings.cmbx_fluidics_mode.setCurrentText("none")
    for index, option in enumerate(_combo_items(settings.cmbx_laser_blanking)):
        _select_combo(qtbot, settings.cmbx_laser_blanking, index)
        persisted = _read_config(config_path)
        assert persisted["acq_config"]["DAQ"]["laser_blanking"] is (option == "on")


def test_every_custom_numeric_channel_and_boolean_control_persists(
    workspace_tmp_path, qtbot, opm_config_factory
) -> None:
    """Exercise both bounds of every custom numeric and channel control."""
    config = opm_config_factory(mode="stage")
    config_path = opm_config_factory.write(
        config, workspace_tmp_path / "widget_numeric.json"
    )
    settings = OPMSettingsV2(config_path)
    qtbot.addWidget(settings)
    settings.show()
    settings.cmbx_ao_mode.setCurrentText("optimize now")
    settings.cmbx_ao_daq_mode.setCurrentText("2d")

    numeric_specs = {
        "spbx_active_channel_power": ("acq_config", "AO", "active_channel_power"),
        "spbx_ao_exposure": ("acq_config", "AO", "exposure_ms"),
        "spbx_ao_mirror_range": ("acq_config", "AO", "image_mirror_range_um"),
        "spbx_num_iterations": ("acq_config", "AO", "num_iterations"),
        "spbx_num_mode_samples": ("acq_config", "AO", "num_mode_samples"),
        "spbx_mode_delta": ("acq_config", "AO", "mode_delta"),
        "spbx_mode_alpha": ("acq_config", "AO", "mode_alpha"),
        "spbx_metric_precision": ("acq_config", "AO", "metric_precision"),
        "spbx_averaged_frames": ("acq_config", "AO", "num_averaged_frames"),
        "spbx_alignment_refocus": (
            "acq_config",
            "AO",
            "alignment_refocus_every_n_modes",
        ),
        "spbx_num_scan_positions": ("acq_config", "AO", "num_scan_positions"),
        "spbx_num_tile_positions": ("acq_config", "AO", "num_tile_positions"),
        "spbx_readout_time": ("acq_config", "AO", "readout_ms"),
        "spbx_mirror_image_range": ("acq_config", "DAQ", "scan_range_um"),
        "spbx_proj_image_range": ("acq_config", "DAQ", "scan_range_um"),
        "spbx_scan_step_size": ("acq_config", "DAQ", "scan_axis_step_um"),
        "spbx_stage_image_range": (
            "acq_config",
            "stage_scan",
            "max_stage_scan_range_um",
        ),
        "spbx_excess_start_frames": (
            "acq_config",
            "stage_scan",
            "excess_start_frames",
        ),
        "spbx_excess_end_frames": (
            "acq_config",
            "stage_scan",
            "excess_end_frames",
        ),
        "spbx_stage_slope_x": ("acq_config", "Positions", "coverslip_slope_x"),
        "spbx_stage_slope_y": ("acq_config", "Positions", "coverslip_slope_y"),
        "spbx_sample_depth_start": (
            "acq_config",
            "Positions",
            "sample_depth_start_um",
        ),
        "spbx_sample_depth_end": (
            "acq_config",
            "Positions",
            "sample_depth_end_um",
        ),
        "spbx_z_axis_overlap": ("acq_config", "Positions", "z_axis_overlap"),
        "spbx_roi_center_x": ("acq_config", "camera_roi", "center_x"),
        "spbx_roi_center_y": ("acq_config", "camera_roi", "center_y"),
        "spbx_roi_crop_x": ("acq_config", "camera_roi", "crop_x"),
        "spbx_roi_crop_y": ("acq_config", "camera_roi", "crop_y"),
    }
    channel_spin_names = {
        f"spbx_{wavelength}_{kind}"
        for wavelength in ("405", "488", "561", "638", "705")
        for kind in ("power", "exp")
    }
    all_spin_names = {
        name
        for name in vars(settings)
        if name.startswith("spbx_")
        and isinstance(getattr(settings, name), (QSpinBox, QDoubleSpinBox))
    }
    assert set(numeric_specs) | channel_spin_names == all_spin_names

    for widget_name, config_keys in numeric_specs.items():
        control = getattr(settings, widget_name)
        for value in (control.minimum(), control.maximum()):
            _edit_number(qtbot, control, value)
            scale = control.property("config_scale") or 1.0
            persisted_value = _nested_value(_read_config(config_path), config_keys)
            assert persisted_value == control.value() * scale
            if (
                isinstance(control, QSpinBox)
                and control.property("config_scale") is None
            ):
                assert type(persisted_value) is int

    expected_slider_names = {
        f"sldr_{wavelength}_power" for wavelength in ("405", "488", "561", "638", "705")
    }
    assert {
        name for name in vars(settings) if name.startswith("sldr_")
    } == expected_slider_names

    for channel_index, (slider, power, exposure, checkbox) in enumerate(
        _channel_widgets(settings)
    ):
        for key, value in (
            (Qt.Key.Key_Home, slider.minimum()),
            (Qt.Key.Key_End, slider.maximum()),
        ):
            qtbot.keyClick(slider, key)
            persisted = _read_config(config_path)["acq_config"]["DAQ"]
            assert power.value() == value
            assert persisted["channel_powers"][channel_index] == value
        for control, config_key in (
            (power, "channel_powers"),
            (exposure, "channel_exposures_ms"),
        ):
            for value in (control.minimum(), control.maximum()):
                _edit_number(qtbot, control, value)
                persisted = _read_config(config_path)["acq_config"]["DAQ"]
                assert persisted[config_key][channel_index] == control.value()
        _edit_number(qtbot, power, 37.25)
        persisted = _read_config(config_path)["acq_config"]["DAQ"]
        assert slider.value() == 37
        assert power.value() == 37.25
        assert persisted["channel_powers"][channel_index] == 37.25
        for checked in (False, True):
            qtbot.mouseClick(checkbox, Qt.MouseButton.LeftButton)
            if checkbox.isChecked() != checked:
                qtbot.mouseClick(checkbox, Qt.MouseButton.LeftButton)
            persisted = _read_config(config_path)["acq_config"]["DAQ"]
            assert persisted["channel_states"][channel_index] is checked


def run_custom_gui_selection_reaches_engine_and_tensorstore(
    gui_integration_scenario,
    demo_core,
    workspace_tmp_path,
    qtbot,
    offline_icons,
    opm_config_factory,
    read_tensorstore_array,
    camera_frame_recorder,
    opm_config_from_scenario,
    sequence_for_scenario,
    simulate_devices,
) -> None:
    """Run one configured OPM mode and its options through persisted pixels."""
    scenario = gui_integration_scenario
    mode = scenario["mode"]
    ao_options = scenario["ao_options"]
    simultaneous = is_simultaneous(scenario.get("laser_mode"))
    config = opm_config_from_scenario(scenario)
    config["OPM"]["circular_buffer_mb"] = 64
    config_path = opm_config_factory.write(
        config, workspace_tmp_path / f"{scenario['name']}_gui.json"
    )

    with pytest.warns(RuntimeWarning, match="not MMQApplication"):
        window = launch_opm_app(
            config_path=config_path,
            mm_config=False,
            mmcore=demo_core,
            exec_app=False,
            simulate_hardware=True,
        )
    qtbot.addWidget(window)
    started_events = []
    demo_core.mda.events.eventStarted.connect(started_events.append)

    try:
        qtbot.waitUntil(lambda: window.opm_controller.bootstrap_complete, timeout=5000)
        controller = window.opm_controller
        settings = controller.opm_settings_widget
        devices = simulate_devices(controller)
        assert controller.opm_engine.use_hardware_sequencing
        assert not controller.opm_engine.simulate_hardware

        alternate_mode = "mirror" if mode == "stage" else "stage"
        settings.cmbx_opm_mode.setCurrentText(alternate_mode)
        settings.cmbx_opm_mode.setCurrentText(mode)
        combo_values = {
            settings.cmbx_laser_mode: scenario.get("laser_mode", "interleaved"),
            settings.cmbx_o2o3_mode: scenario["o2o3_mode"],
            settings.cmbx_fluidics_mode: scenario["fluidics"],
            settings.cmbx_ao_mode: scenario["ao_mode"],
            settings.cmbx_ao_starting_correction: ao_options["starting_correction"],
            settings.cmbx_ao_sequential_correction: ao_options["sequential_correction"],
            settings.cmbx_ao_metric: ao_options["metric"],
            settings.cmbx_ao_accept: ao_options["metric_acceptance"],
            settings.cmbx_ao_modes: ao_options["modes_to_optimize"],
            settings.cmbx_ao_daq_mode: ao_options["daq_mode"],
            settings.cmbx_ao_active_channel: ao_options["active_channel_id"],
            settings.cmbx_ao_camera_mode: ao_options["lightsheet_mode"],
        }
        for combo, value in combo_values.items():
            alternate_index = (combo.findText(value) + 1) % combo.count()
            combo.setCurrentIndex(alternate_index)
            combo.setCurrentText(value)
        settings.cmbx_laser_blanking.setCurrentText(
            "on" if scenario["laser_blanking"] else "off"
        )
        settings.spbx_mirror_image_range.setValue(
            scenario["scan_range_um"] + scenario["scan_axis_step_um"]
        )
        settings.spbx_mirror_image_range.setValue(scenario["scan_range_um"])
        settings.spbx_scan_step_size.setValue(
            max(settings.spbx_scan_step_size.minimum(), 1.0)
        )
        settings.spbx_scan_step_size.setValue(scenario["scan_axis_step_um"])

        expected_states = [False] * len(config["OPM"]["channel_ids"])
        expected_powers = [0.0] * len(expected_states)
        expected_exposures = [0.0] * len(expected_states)
        configured_channels = dict(
            zip(
                scenario["active_channels"],
                zip(
                    scenario["channel_powers"],
                    scenario["channel_exposures_ms"],
                    strict=True,
                ),
                strict=True,
            )
        )
        for channel_index, (_, power, exposure, checkbox) in enumerate(
            _channel_widgets(settings)
        ):
            checkbox.setChecked(False)
            power.setValue(0.0)
            exposure.setValue(0.0)
            if channel_index in configured_channels:
                channel_power, channel_exposure = configured_channels[channel_index]
                power.setValue(channel_power)
                exposure.setValue(channel_exposure)
                checkbox.setChecked(True)
                expected_states[channel_index] = True
                expected_powers[channel_index] = channel_power
                expected_exposures[channel_index] = channel_exposure

        settings.spbx_roi_crop_x.setValue(scenario["camera_shape"][0])
        settings.spbx_roi_crop_y.setValue(scenario["camera_shape"][1])
        settings.spbx_excess_start_frames.setValue(
            scenario.get("excess_start_frames", 0)
        )
        settings.spbx_excess_end_frames.setValue(scenario.get("excess_end_frames", 0))

        persisted = _read_config(config_path)
        assert persisted["acq_config"]["opm_mode"] == mode
        assert persisted["acq_config"]["DAQ"]["laser_mode"] == scenario.get(
            "laser_mode", "interleaved"
        )
        assert (
            persisted["acq_config"]["DAQ"]["scan_range_um"] == scenario["scan_range_um"]
        )
        assert (
            persisted["acq_config"]["DAQ"]["scan_axis_step_um"]
            == scenario["scan_axis_step_um"]
        )
        assert persisted["acq_config"]["DAQ"]["channel_states"] == expected_states
        assert persisted["acq_config"]["DAQ"]["channel_powers"] == expected_powers
        assert (
            persisted["acq_config"]["DAQ"]["channel_exposures_ms"] == expected_exposures
        )
        assert (
            persisted["acq_config"]["camera_roi"]["crop_x"]
            == scenario["camera_shape"][0]
        )
        assert (
            persisted["acq_config"]["camera_roi"]["crop_y"]
            == scenario["camera_shape"][1]
        )
        assert persisted["acq_config"]["o2o3_mode"] == scenario["o2o3_mode"]
        assert persisted["acq_config"]["fluidics"] == scenario["fluidics"]
        for option, value in {
            "ao_mode": scenario["ao_mode"],
            **ao_options,
        }.items():
            assert persisted["acq_config"]["AO"][option] == value

        sequence = sequence_for_scenario(scenario)
        controller.mda_widget.value = lambda: sequence
        requested_output = workspace_tmp_path / "data.zarr"
        controller.confirm_fluidics_ready = lambda: True
        controller.mda_widget.prepare_mda = lambda: requested_output
        with qtbot.waitSignal(demo_core.mda.events.sequenceFinished, timeout=30000):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(
            lambda: controller.data_handler.is_finalized,
            timeout=5000,
        )

        matches = list(
            workspace_tmp_path.glob(
                f"*_{requested_output.stem}/{requested_output.name}"
            )
        )
        assert len(matches) == 1
        output = matches[0]
        stored_array = read_tensorstore_array(output / "0")
        assert tuple(stored_array.shape) == tuple(scenario["expected_shape"])
        assert isinstance(demo_core.mda.engine, OPMEngineV2)

        root_metadata = _read_json_after_close(output / "zarr.json", qtbot)
        opm_metadata = root_metadata["attributes"]["opm_v2"]
        assert (
            opm_metadata["acquisition_order"] == scenario["expected_acquisition_order"]
        )
        storage_axes = [
            axis["name"]
            for axis in root_metadata["attributes"]["ome"]["multiscales"][0]["axes"]
            if axis["name"] not in {"y", "x"}
        ]
        qtbot.waitUntil(
            lambda: len(camera_frame_recorder.frames) == prod(stored_array.shape[:-2]),
            timeout=5000,
        )
        camera_frame_recorder.assert_matches_store(stored_array, storage_axes)
        stored_frames = root_metadata["attributes"]["ome_writers"]["frame_metadata"]
        assert stored_frames
        assert len(stored_frames) == len(camera_frame_recorder.frames)
        if mode == "mirror":
            arrival_order = [
                tuple(event.index.get(axis, 0) for axis in ("t", "p", "z", "c"))
                for event in camera_frame_recorder.events
            ]
            assert arrival_order == sorted(arrival_order)
        stored_config = opm_metadata["configuration"]
        assert stored_config["acq_config"] == controller.config["acq_config"]
        if simultaneous:
            assert all(
                frame["event_metadata"]["DAQ"]["laser_mode"] == "simultaneous 488/637"
                for frame in stored_frames
            )
            daq_events = [
                event
                for event in started_events
                if getattr(event.action, "name", None) == "DAQ"
            ]
            assert daq_events
            assert all(
                event.action.data["DAQ"]["laser_mode"] == "simultaneous 488/637"
                for event in daq_events
            )
        expected_policies = {
            key: ao_options[key]
            for key in ("starting_correction", "sequential_correction")
        }
        for key, expected in expected_policies.items():
            assert stored_config["acq_config"]["AO"][key] == expected
        # Follow dispatched AO through the real feedback loop and saved results.
        ao_payloads = []
        for event in started_events:
            action = event.action
            if getattr(action, "name", None) == ACTION_AO_OPTIMIZE:
                ao_payloads.append(action.data["AO"])
            elif getattr(action, "name", None) == ACTION_AO_GRID:
                ao_payloads.append(action.data["AO"]["ao_dict"])
        if scenario["ao_mode"] != "none":
            assert ao_payloads
            results = list(output.parent.rglob("ao_results.zarr"))
            assert results, "AO actions did not execute and save an optimization"
            assert devices.measurements
            for result in results:
                saved = zarr.open_group(str(result), mode="r")
                assert saved["all_images"].shape[0] > 1
                metrics = saved["all_metrics"][:]
                finite_metrics = metrics[np.isfinite(metrics)]
                assert finite_metrics.size > 1
                assert np.ptp(finite_metrics) > 0
                for key, expected in expected_policies.items():
                    assert saved.attrs["initialization"][key] == expected
            measured_coefficients = np.stack([m[0] for m in devices.measurements])
            assert np.any(np.ptp(measured_coefficients, axis=0) > 0)
            measured_voltages = np.stack([m[1] for m in devices.measurements])
            assert np.any(np.ptp(measured_voltages, axis=0) > 0)
        for payload in ao_payloads:
            for key, expected in expected_policies.items():
                assert payload[key] == expected
        assert {frame["event_metadata"]["DAQ"]["mode"] for frame in stored_frames} == {
            scenario["expected_daq_mode"]
        }
        assert all(
            frame["event_metadata"]["DAQ"]["channel_states"] == expected_states
            for frame in stored_frames
        )
        if mode == "stage":
            stage_speed_mm_s = devices.scan_starts[0]["speed_mm_s"]
            actual_exposure_ms = (
                scenario["scan_axis_step_um"]
                / 1000
                / stage_speed_mm_s
                / (1 if simultaneous else sum(expected_states))
                * 1000
            )
            stored_exposures = [actual_exposure_ms] * len(expected_states)
        else:
            stored_exposures = expected_exposures
        assert all(
            frame["event_metadata"]["DAQ"]["exposure_channels_ms"] == stored_exposures
            for frame in stored_frames
        )
        assert all(
            frame["event_metadata"]["DAQ"]["laser_powers"] == expected_powers
            for frame in stored_frames
        )
        assert {
            frame["event_metadata"]["DAQ"]["blanking"] for frame in stored_frames
        } == {scenario["laser_blanking"] or scenario["fluidics"] != "none"}
        assert {
            frame["event_metadata"]["DAQ"]["current_channel"] for frame in stored_frames
        } == (
            {"488 + 637"}
            if simultaneous
            else {
                config["OPM"]["channel_ids"][channel]
                for channel in scenario["active_channels"]
            }
        )
        assert {
            frame["event_metadata"]["Camera"]["exposure_ms"] for frame in stored_frames
        } == (
            {actual_exposure_ms}
            if mode == "stage"
            else set(scenario["channel_exposures_ms"])
        )
        assert all(
            frame["event_metadata"]["Camera"]["camera_crop_x"]
            == scenario["camera_shape"][0]
            for frame in stored_frames
        )
        expected_crop_y = (
            int(scenario["scan_range_um"] / round(demo_core.getPixelSizeUm(), 3))
            if mode == "projection"
            else scenario["camera_shape"][1]
        )
        assert all(
            frame["event_metadata"]["Camera"]["camera_crop_y"] == expected_crop_y
            for frame in stored_frames
        )
        actions = [getattr(event.action, "name", None) for event in started_events]
        sequenced_events = [
            event for event in started_events if isinstance(event, SequencedEvent)
        ]
        if mode in {"stage", "mirror"}:
            assert sequenced_events
            assert any(
                metadata.get("hardware_triggered")
                for metadata in camera_frame_recorder.metadata
            )
        assert len(devices.sequence_starts) == len(sequenced_events)
        if mode == "stage":
            assert ACTION_ASI_SETUP_SCAN in actions
            assert devices.scan_starts
            assert devices.properties[(devices.xy, "ScanState")] == "Idle"
            assert {
                frame["event_metadata"]["OPM"]["excess_scan_start_positions"]
                for frame in stored_frames
            } == {scenario.get("excess_start_frames", 0)}
            assert {
                frame["event_metadata"]["OPM"]["excess_scan_end_positions"]
                for frame in stored_frames
            } == {scenario.get("excess_end_frames", 0)}
        else:
            assert ACTION_ASI_SETUP_SCAN not in actions
            assert not devices.scan_starts
        if scenario["fluidics"] not in {"none", "1"}:
            assert ACTION_FLUIDICS in actions
        if scenario["o2o3_mode"] != "none":
            assert ACTION_O2O3_AUTOFOCUS in actions
        if "grid" in scenario["ao_mode"]:
            assert ACTION_AO_GRID in actions
        elif scenario["ao_mode"] != "none":
            assert ACTION_AO_OPTIMIZE in actions
    finally:
        demo_core.mda.events.eventStarted.disconnect(started_events.append)
        window.opm_controller.request_shutdown()
        qtbot.waitUntil(lambda: window.opm_controller._shutdown_complete, timeout=30000)
        window.close()
