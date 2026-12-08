"""Validate the physical dependencies of the shared microscope simulation."""

import json

import numpy as np
import pytest
from pymmcore_gui._qt.QtCore import Qt
from tests._fixtures import run_saved_acquisition, wait_for_acquisition
from useq import GridFromEdges, MDASequence

from opm_v2.engine.opm_custom_events import TILE_RETRY_ATTEMPT_METADATA_KEY
from opm_v2.utils.sensorless_ao import run_ao_optimization


@pytest.mark.parametrize("excess", [False, True], ids=["nominal", "excess-frames"])
def test_stage_sampling_uses_accepted_speed_without_inventing_stage_readbacks(
    excess,
    mock_app,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
    qtbot,
):
    """Keep short exposures and distinguish nominal geometry from actual motion."""
    channels = (1, 3, 4)
    start_frames, end_frames = (2, 1) if excess else (0, 0)
    config = opm_config_factory(
        mode="stage",
        active_channels=channels,
        channel_powers=(25, 30, 35),
        channel_exposures_ms=(7.5, 7.5, 7.5),
        camera_shape=(32, 16),
        scan_axis_step_um=0.4,
        updates={
            "acq_config": {
                "stage_scan": {
                    "excess_start_frames": start_frames,
                    "excess_end_frames": end_frames,
                }
            }
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    output = workspace_tmp_path / "stage-short.ome.zarr"
    run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(grid_plan=GridFromEdges(top=4, bottom=0, left=0, right=0)),
        output,
    )
    (scan,) = devices.scan_starts
    assert scan["start_um"] == 0 and scan["stop_um"] == 4
    exposure_ms = 7.49  # 0.0178 mm/s is the fake adapter's accepted speed.
    assert scan["speed_mm_s"] == 0.0178
    assert all(state.exposure_ms == exposure_ms for state in devices.frames)
    pitch = scan["speed_mm_s"] * exposure_ms
    planned_step = pitch * len(channels)
    manifest = json.loads(
        (controller.data_handler.path.parent / "stage-short.manifest.json").read_text()
    )
    assert manifest["scan_axis_step_um"] == pytest.approx(planned_step)
    assert [channel["exposure_ms"] for channel in manifest["channels"]] == [
        exposure_ms
    ] * len(channels)
    assert manifest["index_sizes"]["z"] == 10 + start_frames + end_frames
    assert len(devices.frames) == (10 + start_frames + end_frames) * len(channels)
    assert len(devices.scan_frame_commands) == len(devices.frames)
    assert np.ptp([state.xyz_um[0] for state in devices.frames]) > 4 - 2 * pitch
    camera_frame_recorder.assert_matches_dataset(
        controller.data_handler.path, read_tensorstore_array
    )
    path = controller.data_handler.path
    metadata = json.loads((path / "zarr.json").read_text())["attributes"]
    scale = metadata["ome"]["multiscales"][0]["datasets"][0][
        "coordinateTransformations"
    ][0]["scale"]
    assert scale[2] == pytest.approx(planned_step)
    for i, (state, event) in enumerate(
        zip(devices.frames, camera_frame_recorder.events, strict=True)
    ):
        # The bounded ideal motion model is independent of the MDA event plan.
        # Test the commanded trajectory separately from the native adapter's
        # quantized, asynchronously delivered position readbacks.
        expected_x = min(i * pitch, 4)
        assert devices.scan_frame_commands[i] == pytest.approx(
            (expected_x, min(pitch, 4 - expected_x))
        )
        assert -0.015 <= state.xyz_um[0] <= 4.015
        assert state.xyz_um[0] / 0.015 == pytest.approx(round(state.xyz_um[0] / 0.015))
        stage = event.metadata["Stage"]
        assert stage["stage_readback_um"] is None
        assert stage["x_pos"] == pytest.approx(
            event.index["z"] * planned_step, abs=0.001
        )
        assert stage["excess_image"] == (
            event.index["z"] < start_frames or event.index["z"] >= 10 + start_frames
        )
    if excess:
        assert devices.frames[-1].travel_um == 0
        assert camera_frame_recorder.events[-1].metadata["Stage"]["x_pos"] > 4


def test_optical_feedback_uses_voltage_illumination_and_exposure(
    mock_app,
    mock_microscope,
    opm_config_factory,
):
    controller, _ = mock_app(opm_config_factory(mode="mirror", camera_shape=(32, 32)))
    devices = mock_microscope(controller)
    core, daq, mirror = controller.mmc, devices.daq, devices.mirror
    x, y = map(int, devices.spot_center)
    core.setROI(x - 16, y - 16, 32, 32)
    core.setPosition(devices.o3, devices.focus_um)
    core.setExposure(10)

    assert core.snap().max() == 100
    core.setProperty(*devices.laser_keys[1], 25)
    daq.set_acquisition_params(
        scan_type="2d",
        channel_states=[False, True, False, False, False],
        exposure_ms=10,
        laser_blanking=True,
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    before = core.snap()
    coefficients = mirror.current_coeffs.copy()
    assert mirror.set_mirror_voltage(devices.target_voltage)
    corrected = core.snap()
    np.testing.assert_array_equal(mirror.current_coeffs, coefficients)
    assert corrected.max() > before.max() > 100
    core.setExposure(20)
    assert float(core.snap().max() - 100) == pytest.approx(
        2 * float(corrected.max() - 100), abs=2
    )
    core.setExposure(10)
    core.setPosition(devices.o3, devices.focus_um + 1)
    assert core.snap().max() < corrected.max()
    core.setPosition(devices.o3, devices.focus_um)
    core.setProperty(*devices.laser_keys[1], 0)
    assert core.snap().max() == 100

    core.setProperty(*devices.laser_keys[1], 25)
    core.setExposure(10)
    daq.clear_tasks()
    daq.set_acquisition_params(scan_type="projection", image_mirror_range_um=4)
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    projection = core.snap()
    # Reverse the projection output in the SDK buffer, not in the event metadata.
    task = devices.drivers.daq.active_task("TaskAO")
    task.writes[-1][1][:, 1] *= -1
    assert core.snap().max() < projection.max()
    daq.stop_waveform_playback()


def test_ao_rejects_uniform_camera_baseline_without_probing_mirror(
    mock_app, mock_microscope, opm_config_factory, workspace_tmp_path
):
    """Run the actual DCT feedback loop with clocked but dark illumination."""
    controller, _ = mock_app(opm_config_factory(mode="mirror", camera_shape=(64, 16)))
    devices = mock_microscope(controller)
    initial_voltage = devices.mirror.current_voltage.copy()
    controller.mmc.setProperty(*devices.laser_keys[1], 0)
    with pytest.raises(RuntimeError, match="Starting AO metric must be finite"):
        run_ao_optimization(
            exposure_ms=10,
            channel_states=[False, True, False, False, False],
            metric_to_use="DCT",
            daq_mode="2d",
            num_iterations=1,
            modes_to_optimize="focusing only",
            starting_mirror_state="system flat",
            num_averaged_frames=1,
            save_dir_path=workspace_tmp_path,
            verbose=False,
            mmc=controller.mmc,
            mirror=devices.mirror,
            daq=devices.daq,
        )
    assert len(devices.measurements) == 1
    assert devices.measurements[0].clocked
    np.testing.assert_array_equal(devices.mirror.current_voltage, initial_voltage)
    assert not devices.daq.running()
    assert not (workspace_tmp_path / "ao_results.zarr").exists()


def test_o2o3_optimize_now_respects_absolute_sensor_spot(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
):
    controller, _ = mock_app(opm_config_factory(mode="mirror", camera_shape=(32, 32)))
    devices = mock_microscope(controller)
    settings = controller.opm_settings_widget
    settings.cmbx_o2o3_mode.setCurrentText("optimize now")
    controller.mda_widget.save_info.setChecked(False)
    start = 1.2
    controller.mmc.setPosition(devices.o3, start)
    center_x = int(devices.spot_center[0])

    for roi_center, expected_focus in (
        (center_x + 80, start),
        (center_x, devices.focus_um),
    ):
        settings.spbx_roi_center_x.setValue(roi_center)
        with qtbot.waitSignal(
            controller.mmc.mda.events.sequenceFinished, timeout=30000
        ):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: settings.run_button.isEnabled(), timeout=5000)
        qtbot.waitUntil(
            lambda: (
                not controller._acquisition_is_running()
                and not controller._opm_acquisition_active
            ),
            timeout=5000,
        )
        assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
        assert controller.mmc.getPosition(devices.o3) == pytest.approx(
            expected_focus, abs=0.1
        )
        assert devices.drivers.shutter.device.State == "Closed"
    assert devices.drivers.shutter.device.requests.count("Open") == 2
    assert not devices.daq.running()


@pytest.mark.parametrize("mode", ["mirror", "stage", "timelapse"])
@pytest.mark.parametrize("persistent", [False, True], ids=["recover", "abort"])
def test_short_camera_tile_restarts_the_real_device_clock(
    mode,
    persistent,
    mock_app,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
    qtbot,
    monkeypatch,
    thread_errors,
):
    config = opm_config_factory(
        mode=mode,
        active_channels=(1, 3),
        camera_shape=(32, 16),
        scan_range_um=0 if mode == "timelapse" else 4,
        scan_axis_step_um=2,
        updates={
            "acq_config": {"o2o3_mode": "per xyz position" if persistent else "none"}
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    core = controller.mmc
    sequence = (
        MDASequence(
            grid_plan=GridFromEdges(
                top=4, bottom=0, left=0, right=10 if persistent else 0
            )
        )
        if mode == "stage"
        else MDASequence(
            stage_positions=[(0, 0, 0), (0, 10, 0)] if persistent else [(0, 0, 0)],
            time_plan={"loops": 2, "interval": 0} if mode == "timelapse" else None,
        )
    )
    controller.mda_widget.setValue(sequence)
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "retry.ome.zarr")
    start_sequence = core.startSequenceAcquisition
    counts = []

    def short_first_sequence(*args):
        count = int(args[-3])
        counts.append(count)
        if persistent or len(counts) == 1:
            args = (*args[:-3], 1, *args[-2:])
        return start_sequence(*args)

    monkeypatch.setattr(core, "startSequenceAcquisition", short_first_sequence)
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(
            controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
        )
    assert counts == [4, 4]
    if mode == "stage":
        assert len(devices.scan_starts) == 2
        assert [scan["start_um"] for scan in devices.scan_starts] == [0, 0]
        assert [scan["stop_um"] for scan in devices.scan_starts] == [4, 4]
        assert devices.properties[(devices.xy, "ScanState")] == "Idle"
    else:
        assert not devices.scan_starts
    if persistent:
        assert core.mda.status.finish_reason.name == "ERRORED"
        assert len(thread_errors) == 1
        assert not controller.data_handler.is_finalized
        assert len(devices.frames) == 2
        assert all(event.index["p"] == 0 for event in camera_frame_recorder.events)
        # The retry is bounded; neither the second tile nor its autofocus runs.
        assert devices.drivers.shutter.device.requests.count("Open") == 1
        assert not devices.daq.running() and not devices.drivers.daq.digital.any()
        assert controller.opm_settings_widget.run_button.isEnabled()
        return
    qtbot.waitUntil(lambda: controller.data_handler.is_finalized, timeout=5000)
    qtbot.waitUntil(lambda: len(devices.frames) == 5, timeout=5000)
    assert core.mda.status.finish_reason.name == "COMPLETED"
    assert not thread_errors
    assert [list(np.flatnonzero(frame.clock.rising)) for frame in devices.frames] == [
        [1],
        [1],
        [3],
        [1],
        [3],
    ]
    np.testing.assert_array_equal(
        devices.frames[0].clock.galvos, devices.frames[1].clock.galvos
    )
    output = controller.data_handler.path
    attrs = json.loads((output / "zarr.json").read_text())["attributes"]
    frames = attrs["ome_writers"]["frame_metadata"]
    assert len(frames) == 4
    assert all(
        frame["event_metadata"][TILE_RETRY_ATTEMPT_METADATA_KEY] == 1
        for frame in frames
    )
    array = read_tensorstore_array(output / "0")
    axes = [
        axis["name"]
        for axis in attrs["ome"]["multiscales"][0]["axes"]
        if axis["name"] not in {"y", "x"}
    ]
    for image, event in zip(
        camera_frame_recorder.frames[-4:],
        camera_frame_recorder.events[-4:],
        strict=True,
    ):
        np.testing.assert_array_equal(array[tuple(event.index[a] for a in axes)], image)
    assert not devices.daq.running()
