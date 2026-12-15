"""Test custom OPM GUI controls and configured end-to-end acquisitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QSpinBox
from tests._fixtures import channel_widgets, wait_for_acquisition
from tests._specimen import grid_phantom
from useq import MDASequence

from opm_v2._update_config_widget import OPMSettingsV2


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
    mock_app,
    mock_microscope,
    workspace_tmp_path,
    qtbot,
    opm_config_factory,
    monkeypatch,
    write_succeeds,
    camera_frame_recorder,
    read_tensorstore_array,
):
    """Starting MDA must use the displayed range, even with a stale snapshot."""
    controller, config_path = mock_app(
        opm_config_factory(mode="projection", scan_range_um=10)
    )
    devices = mock_microscope(
        controller, grid_phantom([(0, 0, 0)], controller.mmc.getZPosition())
    )
    settings = controller.opm_settings_widget
    controller.mda_widget.setValue(MDASequence(stage_positions=[(0, 0, 0)]))
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "projection.ome.zarr")
    if not write_succeeds:
        write_text = Path.write_text

        def refuse_config_write(path, *args, **kwargs):
            if path == config_path:
                raise OSError("configuration is read-only")
            return write_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", refuse_config_write)
    settings.spbx_proj_image_range.setKeyboardTracking(False)
    settings.spbx_proj_image_range.lineEdit().setText("100")
    assert controller.config["acq_config"]["DAQ"]["scan_range_um"] == 10
    with wait_for_acquisition(controller, qtbot):
        # Dispatch without shifting keyboard focus away from the pending edit.
        settings.run_button.click()
    assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
    assert controller.config["acq_config"]["DAQ"]["scan_range_um"] == 100
    assert settings.spbx_mirror_image_range.value() == 100
    assert _read_config(config_path)["acq_config"]["DAQ"]["scan_range_um"] == (
        100 if write_succeeds else 10
    )
    assert devices.frames
    for frame in devices.frames:
        np.testing.assert_allclose(
            frame.clock.galvos[[0, -1], 0],
            np.array([-50, 50]) * devices.daq.image_mirror_calibration,
        )
        assert frame.roi[3] == int(100 / controller.mmc.getPixelSizeUm())
    camera_frame_recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )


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
                    "num_averaged_frames": 7,
                    "num_scan_positions": 3,
                    "num_tile_positions": 4,
                },
                "confocal_live": {"direction": "Bottom to top"},
                "confocal_ao": {"width_rows": 41, "roi_rows": 112},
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
    assert (
        settings.widgets["confocal_live"]["direction"].currentText() == "Bottom to top"
    )
    assert settings.value()["acq_config"]["confocal_ao"]["direction"] == "Top to bottom"
    assert settings.widgets["confocal_ao"]["roi_rows"].value() == 112
    assert settings.widgets["confocal_ao"]["width_rows"].value() == 41
    assert settings.spbx_averaged_frames.value() == 7
    assert settings.spbx_num_scan_positions.value() == 3
    assert settings.spbx_num_tile_positions.value() == 4
    assert settings.spbx_stage_image_range.value() == 321.0
    assert settings.spbx_scan_step_size.value() == 1.25
    form = settings.layout_ao_main
    fields = [
        form.itemAt(row, QFormLayout.ItemRole.FieldRole).widget()
        for row in range(form.rowCount())
    ]
    assert len(fields) == len(settings.widgets["AO"])
    assert set(fields) == set(settings.widgets["AO"].values())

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
            settings.widgets["confocal_live"]["direction"],
            ("acq_config", "confocal_live", "direction"),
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
    }
    for combo, config_keys, transform in combo_specs:
        for index, option in enumerate(_combo_items(combo)):
            _select_combo(qtbot, combo, index)
            assert _nested_value(_read_config(config_path), config_keys) == transform(
                option
            )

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
        channel_widgets(settings)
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
