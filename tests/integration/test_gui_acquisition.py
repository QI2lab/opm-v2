"""Exercise real Qt controls, SDK commands, optical feedback, and image storage."""

from __future__ import annotations

import json
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import zarr
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import QMessageBox
from pymmcore_plus.core._sequencing import SequencedEvent
from tests._fixtures import channel_widgets

from opm_v2.engine.opm_custom_events import (
    ACTION_AO_GRID,
    ACTION_AO_OPTIMIZE,
    ACTION_ASI_SETUP_SCAN,
    ACTION_FLUIDICS,
    ACTION_O2O3_AUTOFOCUS,
)
from opm_v2.engine.opm_engine import OPMEngineV2
from opm_v2.utils.laser_modes import is_simultaneous
from opm_v2.utils.sensorless_ao import load_optimization_results

if TYPE_CHECKING:
    from pathlib import Path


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


def assert_physical_frames(devices, recorder, scenario, powers):
    """Match actual SDK-clocked exposures to emitted image indices."""
    assert len(devices.frames) == len(recorder.events)
    active = scenario["active_channels"]
    simultaneous = is_simultaneous(scenario.get("laser_mode"))
    blanking = scenario["laser_blanking"] or scenario["fluidics"] != "none"
    camera_channels = 1 if simultaneous else len(active)
    step = scenario["scan_axis_step_um"]
    scan_range = scenario["scan_range_um"]
    planes = round(scan_range / step)
    mode = scenario["mode"]
    for state, event in zip(devices.frames, recorder.events, strict=True):
        c = event.index["c"]
        lines = active if simultaneous or not blanking else [active[c]]
        assert list(np.flatnonzero(state.clock.rising)) == lines
        assert list(np.flatnonzero(state.clock.falling)) == ([] if blanking else active)
        assert state.clocked and not state.alignment_open
        np.testing.assert_allclose(state.powers, powers)
        assert state.exposure_ms == pytest.approx(event.exposure)
        camera = event.metadata["Camera"]
        width, height = camera["camera_crop_x"], camera["camera_crop_y"]
        x, y = camera["camera_center_x"], camera["camera_center_y"]
        if mode != "stage":
            x -= width // 2
            y -= height // 2
        assert state.roi == (x, y, width, height)
        assert camera["offset"] == devices.optics.offset_adu
        assert camera["e_to_ADU"] == 1.0
        stage = event.metadata["Stage"]["physical_stage_command_um"]
        expected_x = stage["x"]
        if mode == "stage":
            # Colors have consecutive exposure starts during continuous motion.
            expected_x += c * step / camera_channels
        np.testing.assert_allclose(
            state.xyz_um, [expected_x, stage["y"], stage["z"]], atol=0.15
        )
        galvos = state.clock.galvos
        if mode == "projection":
            np.testing.assert_allclose(
                galvos[[0, -1], 0],
                devices.galvo_neutral[0]
                + np.array([-scan_range / 2, scan_range / 2])
                * devices.daq.image_mirror_calibration,
            )
            np.testing.assert_allclose(
                galvos[[0, -1], 1],
                np.array([scan_range / 2, -scan_range / 2])
                * devices.daq.projection_mirror_calibration,
            )
            np.testing.assert_array_equal(state.clock.galvos_after, galvos[0])
        elif mode in ("mirror", "timelapse"):
            expected_v = (
                devices.galvo_neutral[0]
                + (event.index["z"] - (planes - 1) / 2)
                * step
                * devices.daq.image_mirror_calibration
            )
            np.testing.assert_allclose(galvos, [[expected_v, devices.galvo_neutral[1]]])
        else:
            np.testing.assert_allclose(galvos, devices.galvo_neutral[None])


@pytest.mark.parametrize("focus_now", [False, True], ids=["ao-only", "focus-then-ao"])
def test_optimize_now_button_runs_the_production_optimizer(
    ao_app, qtbot, workspace_tmp_path, mock_microscope, focus_now
):
    controller, _ = ao_app
    devices = mock_microscope(controller)
    settings = controller.opm_settings_widget
    settings.cmbx_ao_mode.setCurrentText("optimize now")
    settings.cmbx_ao_daq_mode.setCurrentText("2d")
    settings.cmbx_ao_modes.setCurrentText("focusing only")
    settings.spbx_num_iterations.setValue(2)
    if focus_now:
        settings.cmbx_o2o3_mode.setCurrentText("optimize now")
        controller.mmc.setPosition(devices.o3, 1.2)
    settings.config["acq_config"]["AO"]["save_dir_path"] = str(workspace_tmp_path)
    controller.mda_widget.save_info.setChecked(False)
    with qtbot.waitSignal(controller.mmc.mda.events.sequenceFinished, timeout=30000):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not controller._acquisition_is_running(), timeout=5000)
    qtbot.waitUntil(lambda: not controller._opm_acquisition_active, timeout=5000)
    assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
    assert not controller.opm_engine.simulate_hardware
    assert len(devices.measurements) >= 10
    assert any(
        np.any(m.voltage != devices.measurements[0].voltage)
        for m in devices.measurements[1:]
    )
    assert np.any(controller.opm_ao_mirror.optimized_modal_coeffs != 0)
    assert not devices.frames and controller.data_handler is None
    if focus_now:
        alignment = [
            index
            for index, state in enumerate(devices.measurements)
            if state.alignment_open
        ]
        assert alignment and alignment[-1] < len(devices.measurements) - 1
        assert all(
            state.alignment_open for state in devices.measurements[: alignment[-1] + 1]
        )
        assert all(
            not state.alignment_open and state.clocked
            for state in devices.measurements[alignment[-1] + 1 :]
        )
        assert controller.mmc.getPosition(devices.o3) == pytest.approx(
            devices.focus_um, abs=0.1
        )
    assert not devices.daq.running()
    assert settings.run_button.isEnabled() and not settings.stop_button.isEnabled()
    stores = list(workspace_tmp_path.rglob("ao_results.zarr"))
    assert len(stores) == 1
    results = load_optimization_results(stores[0])
    assert results["metadata"]["num_iterations"] == 2
    assert results["iteration_start_images"].shape[0] == 2


def test_custom_gui_selection_reaches_engine_and_tensorstore(
    gui_integration_scenario,
    demo_core,
    workspace_tmp_path,
    qtbot,
    read_tensorstore_array,
    camera_frame_recorder,
    opm_config_from_scenario,
    sequence_for_scenario,
    mock_app,
    mock_microscope,
    mock_device_drivers,
    monkeypatch,
) -> None:
    """Run one configured OPM mode and its options through persisted pixels."""
    scenario = gui_integration_scenario
    mode = scenario["mode"]
    ao_options = scenario["ao_options"]
    simultaneous = is_simultaneous(scenario.get("laser_mode"))
    config = opm_config_from_scenario(scenario)
    controller, config_path = mock_app(config, f"{scenario['name']}_gui.json")
    window = controller.win
    started_events = []
    demo_core.mda.events.eventStarted.connect(started_events.append)

    try:
        settings = controller.opm_settings_widget
        devices = mock_microscope(controller)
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
            channel_widgets(settings)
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

        persisted = json.loads(config_path.read_text())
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
        controller.mda_widget.setValue(sequence)
        requested_output = workspace_tmp_path / "data.ome.zarr"
        controller.mda_widget.save_info.setValue(requested_output)
        monkeypatch.setattr(
            QMessageBox, "information", lambda *_args: QMessageBox.StandardButton.Yes
        )
        with qtbot.waitSignal(demo_core.mda.events.sequenceFinished, timeout=30000):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(
            lambda: controller.data_handler.is_finalized,
            timeout=5000,
        )

        output = controller.data_handler.path
        assert output.name == requested_output.name
        assert output.parent.parent == workspace_tmp_path
        stored_array = read_tensorstore_array(output / "0")
        assert tuple(stored_array.shape) == tuple(scenario["expected_shape"])
        assert isinstance(demo_core.mda.engine, OPMEngineV2)

        root_metadata = _read_json_after_close(output / "zarr.json", qtbot)
        opm_metadata = root_metadata["attributes"]["opm_v2"]
        assert (
            opm_metadata["acquisition_order"] == scenario["expected_acquisition_order"]
        )
        qtbot.waitUntil(
            lambda: len(camera_frame_recorder.frames) == prod(stored_array.shape[:-2]),
            timeout=5000,
        )
        camera_frame_recorder.assert_matches_dataset(output, read_tensorstore_array)
        qtbot.waitUntil(
            lambda: len(devices.frames) == len(camera_frame_recorder.events),
            timeout=5000,
        )
        assert_physical_frames(
            devices, camera_frame_recorder, scenario, expected_powers
        )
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
            measured_coefficients = np.stack(
                [m.coefficients for m in devices.measurements]
            )
            assert np.any(np.ptp(measured_coefficients, axis=0) > 0)
            measured_voltages = np.stack([m.voltage for m in devices.measurements])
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
                round(
                    scenario["scan_axis_step_um"]
                    / 1000
                    / stage_speed_mm_s
                    / (1 if simultaneous else sum(expected_states)),
                    5,
                )
                * 1000
            )
            assert actual_exposure_ms == pytest.approx(
                scenario["expected_stage_exposure_ms"]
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
            assert len(mock_device_drivers.boards) == int(scenario["fluidics"]) - 1
            assert all(
                board.pulses == 1 and board.closed and not board.pending_ack
                for board in mock_device_drivers.boards
            )
        if scenario["o2o3_mode"] != "none":
            assert ACTION_O2O3_AUTOFOCUS in actions
            alignment_frames = [m for m in devices.measurements if m.alignment_open]
            assert alignment_frames and not any(m.clocked for m in alignment_frames)
            assert demo_core.getPosition(devices.o3) == pytest.approx(
                devices.focus_um, abs=0.1
            )
            assert mock_device_drivers.shutter.device.State == "Closed"
        if "grid" in scenario["ao_mode"]:
            assert ACTION_AO_GRID in actions
        elif scenario["ao_mode"] != "none":
            assert ACTION_AO_OPTIMIZE in actions
    finally:
        demo_core.mda.events.eventStarted.disconnect(started_events.append)
        window.opm_controller.request_shutdown()
        qtbot.waitUntil(lambda: window.opm_controller._shutdown_complete, timeout=30000)
        window.close()
