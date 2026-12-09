"""Drive acquisition refusal, cooperative STOP, and hardware errors through Qt."""

import json
from copy import deepcopy
from threading import Event

import numpy as np
import pytest
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import QMessageBox
from pymmcore_plus import FocusDirection
from pymmcore_plus.mda._thread_relay import MDARelayThread
from tests._fixtures import hold_exposure, run_saved_acquisition, wait_for_acquisition
from tests._hardware_mocks import FirmataBoard
from useq import GridFromEdges, MDASequence


@pytest.mark.parametrize(
    "mode,sweep,frames_in_tile",
    [
        ("projection", 8, 2),
        ("mirror", 4, 4),
        ("mirror", 0, 2),
        ("stage", 4, 4),
        ("timelapse", 4, 4),
        ("timelapse", 0, 4),
    ],
)
@pytest.mark.parametrize(
    "known_focus_direction", [True, False], ids=["restore-xyz", "no-unsafe-return"]
)
def test_stop_finishes_the_active_image_block_only(
    mode,
    sweep,
    frames_in_tile,
    known_focus_direction,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    monkeypatch,
):
    config = opm_config_factory(
        mode=mode, active_channels=(1, 3), camera_shape=(32, 16), scan_range_um=sweep
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    core = controller.mmc
    core.setFocusDirection(
        core.getFocusDevice(),
        FocusDirection.TowardSample
        if known_focus_direction
        else FocusDirection.Unknown,
    )
    core.setXYPosition(2, 3)
    core.setZPosition(1)
    core.waitForSystem()
    initial = (*core.getXYPosition(), core.getZPosition())
    spatial = (
        {"grid_plan": GridFromEdges(top=4, bottom=0, left=0, right=12)}
        if mode == "stage"
        else {"stage_positions": [(0, 0, 0), (0, 12, 0)]}
    )
    controller.mda_widget.setValue(
        MDASequence(**spatial, time_plan={"loops": 2, "interval": 0})
    )
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "stop.ome.zarr")
    settings = controller.opm_settings_widget
    with (
        wait_for_acquisition(controller, qtbot),
        hold_exposure(devices, monkeypatch) as entering,
    ):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(entering.is_set, timeout=5000)
        assert settings.stop_button.isEnabled() and not settings.run_button.isEnabled()
        qtbot.mouseClick(settings.stop_button, Qt.MouseButton.LeftButton)
    assert core.mda.status.finish_reason.name == "CANCELED"
    assert len(devices.frames) == len(camera_frame_recorder.events) == frames_in_tile
    assert all(event.index["p"] == 0 for event in camera_frame_recorder.events)
    assert not controller.data_handler.is_finalized
    output = controller.data_handler.path.parent
    records = [
        json.loads(line)
        for line in (output / "stop.log.jsonl").read_text().splitlines()
    ]
    assert records[-1]["event"] == "canceled"
    assert records[-1]["frames_saved"] == frames_in_tile
    final = (
        initial
        if known_focus_direction
        else (4, 0, 1)
        if mode == "stage"
        else (0, 0, 0)
    )
    np.testing.assert_allclose(
        (*core.getXYPosition(), core.getZPosition()), final, atol=0.02
    )
    assert devices.properties[(devices.xy, "ScanState")] == "Idle"
    assert devices.properties[(devices.camera, "TRIGGER SOURCE")] == "INTERNAL"
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    devices.assert_galvo_handoff()
    assert all(float(devices.properties[key]) == 0 for key in devices.laser_keys)
    assert settings.run_button.isEnabled() and not settings.stop_button.isEnabled()


@pytest.mark.parametrize("next_dispatch", [False, True])
def test_writer_finalizes_when_upstream_relay_stops_before_terminal_callback(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
    monkeypatch,
    next_dispatch,
):
    """Force the relay's actual lost-final-notification ordering without skipping writes."""
    controller, _ = mock_app(opm_config_factory(mode="mirror"))
    devices = mock_microscope(controller)
    stop = MDARelayThread.stop

    def stop_and_wait(relay):
        stop(relay)
        relay.join(timeout=10)
        assert not relay.is_alive()

    monkeypatch.setattr(MDARelayThread, "stop", stop_and_wait)
    sequence = MDASequence(stage_positions=[(0, 0, 0)])
    output = workspace_tmp_path / "relay.ome.zarr"
    if next_dispatch:
        # Model a user dispatching again before the fallback cleanup timer fires.
        controller._mda_state_timer.stop()
        controller.mda_widget.setValue(sequence)
        controller.mda_widget.save_info.setValue(output)
        settings = controller.opm_settings_widget
        with qtbot.waitSignal(
            controller.mmc.mda.events.sequenceFinished, timeout=30000
        ):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        worker = controller._opm_mda_thread
        worker.join(timeout=10)
        assert not worker.is_alive()
        handler = controller.data_handler
        assert not handler.is_finalized
        first_frames = deepcopy(camera_frame_recorder)
        controller.mda_widget.save_info.setValue(workspace_tmp_path / "next.ome.zarr")
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
            assert handler.is_finalized
            assert controller.data_handler is not handler
            controller._mda_state_timer.start()
        assert controller.data_handler.is_finalized
        first_frames.assert_matches_dataset(handler.path, read_tensorstore_array)
        assert len(devices.frames) == 8
    else:
        run_saved_acquisition(controller, qtbot, sequence, output)
        handler = controller.data_handler
        camera_frame_recorder.assert_matches_dataset(
            handler.path, read_tensorstore_array
        )
        assert len(devices.frames) == 4
    records = [
        json.loads(line)
        for line in (handler.path.parent / "relay.log.jsonl").read_text().splitlines()
    ]
    assert [record["event"] for record in records] == ["started", "completed"]
    assert records[-1]["frames_saved"] == 4


@pytest.mark.parametrize("ao_mode", ["optimize now", "grid at start"])
def test_stop_during_a_real_ao_probe_restores_the_retained_mirror(
    ao_mode,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
):
    config = opm_config_factory(
        mode="mirror",
        camera_shape=(32, 16),
        updates={
            "acq_config": {
                "AO": {
                    "ao_mode": ao_mode,
                    "daq_mode": "2d",
                    "metric": "brightness",
                    "modes_to_optimize": "focusing only",
                    "num_iterations": 1,
                    "num_averaged_frames": 1,
                }
            }
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    core = controller.mmc
    retained = devices.drivers.mirror.voltage.copy()
    if ao_mode == "optimize now":
        controller.mda_widget.save_info.setChecked(False)
    else:
        controller.mda_widget.setValue(MDASequence(stage_positions=[(0, 0, 0)]))
        controller.mda_widget.save_info.setValue(workspace_tmp_path / "stopao.ome.zarr")
    settings = controller.opm_settings_widget
    with (
        wait_for_acquisition(controller, qtbot),
        hold_exposure(devices, monkeypatch, number=2) as entering,
    ):
        qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(entering.is_set, timeout=5000)
        assert np.any(devices.drivers.mirror.voltage != retained)
        qtbot.mouseClick(settings.stop_button, Qt.MouseButton.LeftButton)
    assert core.mda.status.finish_reason.name == "CANCELED"
    np.testing.assert_allclose(devices.drivers.mirror.voltage, retained, atol=1e-8)
    assert devices.measurements and not devices.frames and not devices.sequence_attempts
    assert not list(workspace_tmp_path.rglob("ao_results.zarr"))
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert settings.run_button.isEnabled() and not settings.stop_button.isEnabled()


def test_stage_trigger_refusal_stops_before_camera_sequence(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
    thread_errors,
):
    controller, _ = mock_app(opm_config_factory(mode="stage", camera_shape=(32, 16)))
    devices = mock_microscope(controller)
    core = controller.mmc
    set_property = core.setProperty

    def refuse_external_trigger(device, prop, value):
        if (device, prop, value) != (devices.camera, "TRIGGER SOURCE", "EXTERNAL"):
            return set_property(device, prop, value)
        return None

    monkeypatch.setattr(core, "setProperty", refuse_external_trigger)
    monkeypatch.setattr(core, "getTimeoutMs", lambda: 20)
    controller.mda_widget.setValue(
        MDASequence(grid_plan=GridFromEdges(top=4, bottom=0, left=0, right=0))
    )
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "trigger.ome.zarr")
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(
            controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
        )
    assert core.mda.status.finish_reason.name == "ERRORED"
    assert len(thread_errors) == 1 and "Could not arm stage camera" in str(
        thread_errors[0]
    )
    assert (
        not devices.frames and not devices.sequence_attempts and not devices.scan_starts
    )
    assert devices.properties[(devices.xy, "ScanState")] == "Idle"
    assert devices.properties[(devices.camera, "TRIGGER SOURCE")] == "INTERNAL"
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert not controller.data_handler.is_finalized


@pytest.mark.parametrize("stop", [False, True], ids=["position-error", "stop"])
def test_ao_grid_does_not_measure_after_failed_or_stopped_stage_move(
    stop,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
    thread_errors,
):
    """Stop before optical measurement when the shared motion setup cannot finish."""
    controller, _ = mock_app(
        opm_config_factory(
            mode="stage",
            camera_shape=(32, 16),
            updates={"acq_config": {"AO": {"ao_mode": "grid at start"}}},
        )
    )
    devices = mock_microscope(controller)
    core = controller.mmc
    retained = devices.drivers.mirror.voltage.copy()
    move = core.setXYPosition
    entered, release = Event(), Event()

    def move_to_target(*args):
        # The cell center is not a scan origin. Inject only device behavior
        # there; keep the normal event setup, waits and position checks.
        if args == (2.0, 6.0):
            if not stop:
                entered.set()
                return move(4.0, 6.0)
            move(*args)
            entered.set()
            assert release.wait(10), "Grid stage move was not released"
            return None
        return move(*args)

    monkeypatch.setattr(core, "setXYPosition", move_to_target)
    controller.mda_widget.setValue(
        MDASequence(grid_plan=GridFromEdges(top=4, bottom=0, left=0, right=12))
    )
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "grid.ome.zarr")
    settings = controller.opm_settings_widget
    with wait_for_acquisition(controller, qtbot):
        try:
            qtbot.mouseClick(settings.run_button, Qt.MouseButton.LeftButton)
            if stop:
                qtbot.waitUntil(entered.is_set, timeout=5000)
                qtbot.mouseClick(settings.stop_button, Qt.MouseButton.LeftButton)
        finally:
            release.set()
    assert entered.is_set()
    assert core.mda.status.finish_reason.name == ("CANCELED" if stop else "ERRORED")
    if stop:
        assert not thread_errors
    else:
        assert len(thread_errors) == 1
        assert "Stage stopped outside the target tolerance" in str(thread_errors[0])
    assert not devices.measurements and not devices.sequence_attempts
    assert not controller.data_handler.is_finalized
    np.testing.assert_allclose(devices.drivers.mirror.voltage, retained, atol=1e-8)
    assert not list(workspace_tmp_path.rglob("ao_results.zarr"))
    assert devices.properties[(devices.xy, "ScanState")] == "Idle"
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
    assert settings.run_button.isEnabled() and not settings.stop_button.isEnabled()


@pytest.mark.parametrize("mode", ["projection", "mirror", "stage", "timelapse"])
@pytest.mark.parametrize(
    "laser_mode,pair",
    [
        ("interleaved", (1, 3)),
        ("simultaneous 488/637", (1, 3)),
        ("simultaneous 561/637", (2, 3)),
        ("simultaneous 488/561", (1, 2)),
    ],
)
def test_unequal_exposures_are_rejected_before_hardware(
    mode,
    laser_mode,
    pair,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    caplog,
):
    config = opm_config_factory(
        mode=mode,
        active_channels=pair,
        channel_exposures_ms=(10, 12),
        updates={"acq_config": {"DAQ": {"laser_mode": laser_mode}}},
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    spatial = (
        {"grid_plan": GridFromEdges(top=4, bottom=0, left=0, right=0)}
        if mode == "stage"
        else {"stage_positions": [(0, 0, 0)]}
    )
    controller.mda_widget.setValue(
        MDASequence(**spatial, time_plan={"loops": 2, "interval": 0})
    )
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "invalid.ome.zarr")
    qtbot.mouseClick(
        controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
    )
    assert "ACQUISITION NOT STARTED" in caplog.text
    assert "exposure" in caplog.text.lower()
    assert controller.data_handler is None and not controller._acquisition_is_running()
    assert (
        not devices.frames
        and not devices.measurements
        and not devices.sequence_attempts
    )
    assert not devices.daq.running()


@pytest.mark.parametrize(
    "case,expected",
    [
        ("no channels", "equal, positive exposure"),
        ("zero power", "All lasers set to 0"),
        ("no time plan", "requires an MDA Time plan"),
        ("timelapse fluidics", "Fluidics rounds require"),
        ("zero stage span", "Stage scan range is zero"),
        ("relative grid Z", "Native MDA Z requires absolute top/bottom"),
        ("relative stage Z", "Native MDA Z requires absolute top/bottom"),
        ("literal Z", "Native MDA Z requires absolute top/bottom"),
        ("competing depth", "OPM sample depth cannot be combined"),
    ],
)
def test_invalid_acquisition_refused_from_run_button(
    case,
    expected,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    caplog,
    monkeypatch,
):
    mode = (
        "timelapse"
        if case in {"no time plan", "timelapse fluidics"}
        else "stage"
        if case in {"zero stage span", "relative stage Z"}
        else "mirror"
    )
    active = () if case == "no channels" else (1,)
    config = opm_config_factory(
        mode=mode,
        active_channels=active,
        channel_powers=tuple(0 if case == "zero power" else 25 for _ in active),
        channel_exposures_ms=(10,) * len(active),
        updates={
            "acq_config": {
                "fluidics": "2" if case == "timelapse fluidics" else "none",
                "Positions": {
                    "sample_depth_end_um": 5 if case == "competing depth" else 0
                },
            }
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    spatial = (
        {
            "grid_plan": GridFromEdges(
                top=0 if case == "zero stage span" else 4, bottom=0, left=0, right=10
            )
        }
        if mode == "stage" or case in {"relative grid Z", "competing depth"}
        else {"stage_positions": [(0, 0, 0)]}
    )
    time_plan = None if case == "no time plan" else {"loops": 2, "interval": 0}
    z_plan = (
        {"range": 4, "step": 2}
        if case in {"relative grid Z", "relative stage Z", "competing depth"}
        else {"top": 4, "bottom": 0, "step": 2}
        if case == "literal Z"
        else None
    )
    controller.mda_widget.setValue(
        MDASequence(**spatial, time_plan=time_plan, z_plan=z_plan)
    )
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "invalid.ome.zarr")
    monkeypatch.setattr(
        QMessageBox, "information", lambda *_: QMessageBox.StandardButton.Yes
    )
    qtbot.mouseClick(
        controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
    )
    assert expected in caplog.text
    assert controller.data_handler is None and not controller._acquisition_is_running()
    assert (
        not devices.frames
        and not devices.measurements
        and not devices.sequence_attempts
    )
    assert not devices.daq.running() and not devices.drivers.boards


@pytest.mark.parametrize("grid", [False, True], ids=["single", "grid"])
def test_rejected_stored_ao_correction_aborts_before_imaging(
    grid,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
    thread_errors,
):
    config = opm_config_factory(
        mode="mirror",
        camera_shape=(32, 16),
        updates={
            "acq_config": {
                "AO": {
                    "ao_mode": "grid at start" if grid else "once at start",
                    "daq_mode": "2d",
                    "metric": "brightness",
                    "modes_to_optimize": "focusing only",
                    "num_iterations": 1,
                    "num_averaged_frames": 1,
                }
            }
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    devices.core.setPosition(devices.o3, devices.focus_um)
    core = controller.mmc
    controller.mda_widget.setValue(MDASequence(stage_positions=[(0, 0, 0)]))
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "reject.ome.zarr")

    def reject_voltage(_voltage):
        raise RuntimeError("mock WaveKit rejected saved correction")

    reapply = devices.mirror.apply_positions_array
    attempts = []

    def reapply_with_rejected_sdk_write(index):
        attempts.append(index)
        sdk = devices.mirror.wfc.move_to_absolute_positions
        original = sdk.side_effect
        sdk.side_effect = reject_voltage
        try:
            return reapply(index)
        finally:
            sdk.side_effect = original

    monkeypatch.setattr(
        devices.mirror, "apply_positions_array", reapply_with_rejected_sdk_write
    )
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(
            controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
        )
    assert attempts == [0]
    assert core.mda.status.finish_reason.name == "ERRORED"
    assert (
        len(thread_errors) == 1
        and "apply" in str(thread_errors[0])
        and "correction" in str(thread_errors[0])
    )
    assert devices.measurements and not devices.frames and not devices.sequence_attempts
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()


@pytest.mark.parametrize(
    "reject_round", [False, True], ids=["cancel-confirmation", "transport-error"]
)
def test_fluidics_boundary_does_not_acquire_the_next_round(
    reject_round,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
    thread_errors,
):
    config = opm_config_factory(
        mode="projection",
        active_channels=(1,),
        channel_powers=(25,),
        channel_exposures_ms=(10,),
        scan_range_um=8,
        updates={"acq_config": {"fluidics": "2"}},
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    core = controller.mmc
    controller.mda_widget.setValue(MDASequence(stage_positions=[(0, 0, 0)]))
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "fluid.ome.zarr")
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *_: (
            QMessageBox.StandardButton.Yes
            if reject_round
            else QMessageBox.StandardButton.Cancel
        ),
    )
    if reject_round:

        def disconnect(_self):
            raise OSError("mock OB1 input transport disconnected")

        monkeypatch.setattr(FirmataBoard, "iterate", disconnect)
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(
                controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
            )
        assert core.mda.status.finish_reason.name == "ERRORED"
        assert len(thread_errors) == 1 and isinstance(thread_errors[0], OSError)
        assert len(devices.frames) == 1
        assert len(devices.drivers.boards) == 1
        assert (
            devices.drivers.boards[0].pulses == 1 and devices.drivers.boards[0].closed
        )
    else:
        qtbot.mouseClick(
            controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
        )
        assert (
            not controller._acquisition_is_running() and controller.data_handler is None
        )
        assert not devices.frames and not devices.drivers.boards
        assert not thread_errors
    assert not devices.daq.running() and not devices.drivers.daq.digital.any()
