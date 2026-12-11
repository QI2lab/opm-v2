"""Exercise staged fluidics and real OPM MDA imaging with simulated hardware."""

import json

import pytest
from pymmcore_gui._qt.QtCore import Qt
from tests._fixtures import (
    CameraFrameRecorder,
    ao_settings,
    channel_widgets,
    hold_exposure,
    wait_for_acquisition,
)
from useq import AbsolutePosition, GridFromEdges, GridFromPolygon, MDASequence

from opm_v2.engine.iterative_events import ACTION_FLUIDICS, ACTION_IMAGE_END
from opm_v2.handlers.iterative_data_handler import ITERATIVE_METADATA_KEY
from opm_v2.handlers.live_acquisition import acquisition_sidecar_paths
from opm_v2.handlers.opm_data_handler import OpmDataHandler
from opm_v2.hardware.fluidics import FluidicsController
from opm_v2.utils.coverslip import COVERSLIP_METADATA_KEY, CoverslipPlane


def load_program(widget, directory, text):
    path = directory / "program.csv"
    path.write_text("round,source,time,pump\n" + text)
    widget.load_program(path)


@pytest.mark.parametrize(
    "mode,ao_mode",
    [("projection", "none"), ("stage", "none"), ("mirror", "grid at start")],
)
def test_initial_labeling_then_two_saved_rounds(
    mode,
    ao_mode,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
    monkeypatch,
):
    config = opm_config_factory(
        mode=mode,
        camera_shape=(32, 16),
        updates={
            "Fluidics": {"elveflow": {"backend": "Simulator"}, "settle_time_s": 0},
            "acq_config": {"AO": ao_settings(ao_mode, "use starting correction")},
        },
    )
    controller, _ = mock_app(config)
    pump = controller.elveflow_device
    assert pump is not None and pump.config.backend == "Simulator"
    assert controller.mmc.isPyDevice("Elveflow")
    devices = mock_microscope(controller)
    widget = controller.iterative_widget
    assert widget.table.horizontalHeaderItem(3).text() == "Flow (µL/min)"
    load_program(
        widget,
        workspace_tmp_path,
        "1,B01,0.0001,100\n1,PAUSE,0.0001,0\n1,SETUP,0,0\n"
        "1,IMAGE,0,0\n2,B15,0.0001,120\n2,RUN,0,0\n",
    )
    executed = []
    execute = FluidicsController.execute

    def observe(fluidics, step):
        execute(fluidics, step)
        executed.append((step.source, fluidics.flow_ul_min))

    monkeypatch.setattr(FluidicsController, "execute", observe)
    started = []
    controller.mmc.mda.events.eventStarted.connect(started.append)
    try:
        # Neither output nor spatial plan is configured during labeling.
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(widget.label_button, Qt.MouseButton.LeftButton)
        controller._poll_iterative_state()
        assert widget.cursor == 3
        assert widget.run_button.isEnabled()
        assert controller.opm_settings_widget.run_button.isEnabled()
        assert not camera_frame_recorder.frames
        assert not devices.measurements
        assert [source for source, _ in executed] == ["B01", "PAUSE", "SETUP"]
        assert all(pressure == 0 for _, pressure in executed)

        # The fluorescence-dependent geometry is selected only after SETUP.
        spatial = (
            {"grid_plan": GridFromEdges(top=10, bottom=0, left=0, right=0)}
            if mode == "stage"
            else {"stage_positions": [(0, 0, 0)]}
        )
        controller.mda_widget.setValue(
            MDASequence(**spatial, time_plan={"loops": 2, "interval": 0.025})
        )
        controller.mda_widget.save_info.setValue(workspace_tmp_path / "images.ome.zarr")
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(widget.run_button, Qt.MouseButton.LeftButton)
        controller._poll_iterative_state()
        assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
        assert widget.cursor == len(widget.program)
        assert controller.elveflow_device is pump
        assert pump.status_snapshot()["mode"] == "Off"
        assert [source for source, _ in executed] == [
            "B01",
            "PAUSE",
            "SETUP",
            "IMAGE",
            "B15",
            "RUN",
        ]
        assert all(pressure == 0 for _, pressure in executed)
        assert not widget.run_button.isEnabled()

        output = controller.data_handler
        assert set(output.handlers) == {1, 2}
        for round_id, handler in output.handlers.items():
            assert handler.path.parent.name == f"round_{round_id:04}"
            assert handler.path.exists()
            assert handler._is_finalized
            assert handler._stream is None
            manifest_path, log_path = acquisition_sidecar_paths(handler.path)
            manifest = json.loads(manifest_path.read_text())
            assert manifest
            terminal = json.loads(log_path.read_text().splitlines()[-1])
            assert terminal["event"] == "completed"
            assert terminal["frames_saved"] == terminal["frames_expected"]
            frames = [
                event
                for event in camera_frame_recorder.events
                if event.metadata[ITERATIVE_METADATA_KEY]["round"] == round_id
            ]
            assert {event.index["t"] for event in frames} == {0, 1}
            round_recorder = CameraFrameRecorder(
                frames=[
                    frame
                    for frame, event in zip(
                        camera_frame_recorder.frames,
                        camera_frame_recorder.events,
                        strict=True,
                    )
                    if event.metadata[ITERATIVE_METADATA_KEY]["round"] == round_id
                ],
                events=frames,
            )
            round_recorder.assert_matches_dataset(handler.path, read_tensorstore_array)
            assert handler.get_preview_state()[0] == len(frames)
            assert list(handler.path.parent.glob("ao_position_*.json"))
            if ao_mode != "none":
                assert list(handler.path.parent.rglob("ao_results.zarr"))
        actions = [
            event.action.name for event in started if event.action.type == "custom"
        ]
        assert actions.count(ACTION_IMAGE_END) == 2
        assert actions.count(ACTION_FLUIDICS) == 6
        assert devices.frames
    finally:
        controller.mmc.mda.events.eventStarted.disconnect(started.append)


def test_dispatch_preserves_current_hardware_settings_and_valve_edits(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
):
    from opm_v2.hardware.HamiltonMVP import HamiltonMVP

    controller, _ = mock_app(opm_config_factory(mode="projection"))
    mock_microscope(controller)
    widget = controller.iterative_widget
    # Change the current settings after the iterative tab has been constructed.
    current = controller.opm_settings_widget.config["Fluidics"]
    current["elveflow"]["flow_limit_ul_min"] = 500
    current["source_routes"] = {"B01": [3, 0]}
    widget.valve_port.setText("selected-valve-port")
    widget.simulate_valves.setChecked(True)
    moves = []
    original_move = HamiltonMVP.changePort

    def move(valve, valve_id, port_id, **kwargs):
        moves.append((valve_id, port_id))
        return original_move(valve, valve_id, port_id, **kwargs)

    monkeypatch.setattr(HamiltonMVP, "changePort", move)
    load_program(widget, workspace_tmp_path, "1,B01,0.0001,50\n1,SETUP,0,0\n")
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.label_button, Qt.MouseButton.LeftButton)
    selected = controller.opm_engine._config["Fluidics"]
    assert moves == [(0, 3), (1, 0)]
    assert selected["elveflow"]["flow_limit_ul_min"] == 500
    assert selected["source_routes"] == {"B01": [3, 0]}
    assert (
        selected["simulate_valves"]
        and selected["valve_com_port"] == "selected-valve-port"
    )


def test_dispatch_uses_runtime_mode_without_overwriting_saved_preference(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
):
    controller, path = mock_app(opm_config_factory(mode="projection"))
    mock_microscope(controller)
    assert controller.simulate_hardware is False
    controller.opm_settings_widget.config["OPM"]["simulate_hardware"] = True
    widget = controller.iterative_widget
    widget.simulate_valves.setChecked(False)
    widget.valve_port.setText("not-opened-for-pause")
    load_program(widget, workspace_tmp_path, "1,PAUSE,0.0001,0\n1,SETUP,0,0\n")
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.label_button, Qt.MouseButton.LeftButton)
    assert controller.opm_engine._config["OPM"]["simulate_hardware"] is False
    assert controller.opm_engine._config["Fluidics"]["simulate_valves"] is False
    assert json.loads(path.read_text())["OPM"]["simulate_hardware"] is True


def test_gui_uses_fractional_flow_and_recovery_preserves_the_same_route(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
):
    from time import monotonic

    from opm_v2.hardware.HamiltonMVP import HamiltonMVP

    journal = workspace_tmp_path / "pump.jsonl"
    config = opm_config_factory(
        mode="projection",
        updates={
            "Fluidics": {
                "settle_time_s": 0,
                "elveflow": {
                    "backend": "Simulator",
                    "heartbeat_interval_s": 0.02,
                    "recovery_backoff_s": 0.03,
                    "event_log_path": str(journal),
                },
            }
        },
    )
    controller, _ = mock_app(config)
    mock_microscope(controller)
    pump = controller.elveflow_device
    assert pump.flow_only
    with pytest.raises((ValueError, RuntimeError)):
        controller.mmc.setProperty("Elveflow", "PressureSetpoint0", 1)
    assert pump.status_snapshot()["mode"] == "Off"
    widget = controller.iterative_widget
    load_program(widget, workspace_tmp_path, "1,B15,0.005,50.25\n1,SETUP,0,0\n")
    original_wait, original_move = FluidicsController.wait, HamiltonMVP.changePort
    injected, routes = [], []

    def lose_worker_once(fluidics, seconds):
        if seconds > 0 and fluidics.flow_ul_min and not injected:
            worker = pump._client._client._process
            injected.append(worker.pid)
            worker.terminate()
            worker.join(2)
        return original_wait(fluidics, seconds)

    def move(valve, valve_id, port_id, **kwargs):
        routes.append((valve_id, port_id))
        return original_move(valve, valve_id, port_id, **kwargs)

    monkeypatch.setattr(FluidicsController, "wait", lose_worker_once)
    monkeypatch.setattr(HamiltonMVP, "changePort", move)
    began = monotonic()
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.label_button, Qt.MouseButton.LeftButton)
    controller._poll_iterative_state()
    status = pump.status_snapshot()
    assert widget.cursor == 2
    assert status["recovery_count"] == 1 and status["mode"] == "Off"
    assert monotonic() - began >= 0.3 + status["recovery_pause_s"] - 0.03
    assert routes == [(0, 0), (1, 7)]
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert any(row["event"] == "recovered" and row["resumed"] for row in records)
    assert any(
        row["event"] == "command"
        and row.get("operation") == "flow"
        and row["value"] == 50.25
        for row in records
    )


def test_pump_fault_during_image_cancels_before_next_reagent(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
):
    controller, _ = mock_app(
        opm_config_factory(mode="projection", camera_shape=(32, 16))
    )
    devices = mock_microscope(controller)
    widget = controller.iterative_widget
    load_program(widget, workspace_tmp_path, "1,IMAGE,0,0\n2,B15,1,50\n2,IMAGE,0,0\n")
    controller.mda_widget.setValue(MDASequence(stage_positions=[(0, 0, 0)]))
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "images.ome.zarr")
    pump = controller.elveflow_device
    with wait_for_acquisition(controller, qtbot):
        with hold_exposure(devices, monkeypatch) as entering:
            qtbot.mouseClick(widget.run_button, Qt.MouseButton.LeftButton)
            qtbot.waitUntil(entering.is_set, timeout=10000)
            # Exercise the supervisor-to-application callback while an actual
            # simulated camera exposure is held, independent of GUI status polling.
            pump._client._latch("Injected sensor fault during IMAGE")
            assert controller.mmc.mda.status.cancel_requested
    controller._poll_iterative_state()
    assert controller.mmc.mda.status.finish_reason.name == "CANCELED"
    assert widget.cursor == 0
    assert "sensor fault" in controller._pump_fault_reason
    assert pump.status_snapshot()["mode"] == "Fault"
    assert pump.status_snapshot()["output_state"] == "Off"
    assert pump.status_snapshot()["flow_target_ul_min"] == 0


def test_setup_command_stops_run_without_an_imaging_plan(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="projection",
            updates={"Fluidics": {"elveflow": {"backend": "Simulator"}}},
        )
    )
    mock_microscope(controller)
    widget = controller.iterative_widget
    load_program(widget, workspace_tmp_path, "1,PAUSE,0,0\n1,SETUP,0,0\n1,IMAGE,0,0\n")
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.run_button, Qt.MouseButton.LeftButton)
    controller._poll_iterative_state()
    assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
    assert widget.cursor == 2
    assert "Setup checkpoint" in widget.status_label.text()
    assert controller.data_handler is None


def test_initial_labeling_without_explicit_setup_stops_before_run(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="projection",
            updates={"Fluidics": {"elveflow": {"backend": "Simulator"}}},
        )
    )
    mock_microscope(controller)
    widget = controller.iterative_widget
    load_program(widget, workspace_tmp_path, "1,PAUSE,0,0\n1,RUN,0,0\n")
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.label_button, Qt.MouseButton.LeftButton)
    controller._poll_iterative_state()
    assert widget.cursor == 1
    assert widget.program[widget.cursor].source == "RUN"


@pytest.mark.parametrize("native_cancel", [False, True])
def test_stop_during_long_pause_does_not_advance_program(
    native_cancel,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="projection",
            updates={"Fluidics": {"elveflow": {"backend": "Simulator"}}},
        )
    )
    mock_microscope(controller)
    widget = controller.iterative_widget
    load_program(widget, workspace_tmp_path, "1,PAUSE,60,0\n1,SETUP,0,0\n")
    original = FluidicsController.wait

    def cancel_during_wait(fluidics, seconds):
        if seconds > 0:
            if native_cancel:
                controller.mmc.mda.cancel()
            else:
                controller.opm_engine.request_safe_stop()
        return original(fluidics, seconds)

    monkeypatch.setattr(FluidicsController, "wait", cancel_during_wait)
    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.label_button, Qt.MouseButton.LeftButton)
    controller._poll_iterative_state()
    assert controller.mmc.mda.status.finish_reason.name == "CANCELED"
    assert widget.cursor == 0
    assert not widget.run_button.isEnabled()
    assert widget.reset_button.isEnabled()
    assert controller.opm_engine._fluidics is None


def test_writer_failure_preserves_completed_round_and_stops_next_reagent(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    monkeypatch,
    thread_errors,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="projection",
            camera_shape=(32, 16),
            updates={
                "Fluidics": {"elveflow": {"backend": "Simulator"}, "settle_time_s": 0}
            },
        )
    )
    mock_microscope(controller)
    widget = controller.iterative_widget
    load_program(
        widget,
        workspace_tmp_path,
        "1,IMAGE,0,0\n2,B15,0.0001,100\n2,IMAGE,0,0\n3,B07,0.0001,100\n3,IMAGE,0,0\n",
    )
    controller.mda_widget.setValue(MDASequence(stage_positions=[(0, 0, 0)]))
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "images.ome.zarr")
    write_frame = OpmDataHandler._write_frame

    def fail_round_two(handler, frame, event, meta):
        if event.metadata[ITERATIVE_METADATA_KEY]["round"] == 2:
            raise OSError("injected iterative storage failure")
        return write_frame(handler, frame, event, meta)

    monkeypatch.setattr(OpmDataHandler, "_write_frame", fail_round_two)
    executed = []
    execute = FluidicsController.execute

    def record_step(fluidics, step):
        execute(fluidics, step)
        executed.append((step.source, fluidics.flow_ul_min))

    monkeypatch.setattr(FluidicsController, "execute", record_step)
    with qtbot.captureExceptions() as writer_errors:
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(widget.run_button, Qt.MouseButton.LeftButton)
    controller._poll_iterative_state()
    assert controller.mmc.mda.status.finish_reason.name == "ERRORED"
    assert thread_errors
    assert writer_errors and all(
        isinstance(error[1], OSError) for error in writer_errors
    )
    assert [source for source, _ in executed] == ["IMAGE", "B15", "IMAGE"]
    assert all(pressure == 0 for _, pressure in executed)
    assert not widget.run_button.isEnabled()
    for round_id, expected in [(1, "completed"), (2, "errored")]:
        handler = controller.data_handler.handlers[round_id]
        _, log_path = acquisition_sidecar_paths(handler.path)
        terminal = json.loads(log_path.read_text().splitlines()[-1])
        assert terminal["event"] == expected


def test_later_setup_continues_in_the_same_experiment_directory(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="projection",
            camera_shape=(32, 16),
            updates={"Fluidics": {"elveflow": {"backend": "Simulator"}}},
        )
    )
    mock_microscope(controller)
    widget = controller.iterative_widget
    load_program(widget, workspace_tmp_path, "1,IMAGE,0,0\n1,SETUP,0,0\n2,IMAGE,0,0\n")
    controller.mda_widget.setValue(MDASequence(stage_positions=[(0, 0, 0)]))
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "images.ome.zarr")
    paths = []
    for expected_cursor, round_id in [(2, 1), (3, 2)]:
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(widget.run_button, Qt.MouseButton.LeftButton)
        controller._poll_iterative_state()
        assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
        assert widget.cursor == expected_cursor
        paths.append(controller.data_handler.handlers[round_id].path)
    assert paths[0] != paths[1]
    assert paths[0].parent.parent == paths[1].parent.parent
    assert all(path.exists() for path in paths)


@pytest.mark.parametrize("mode", ["projection", "stage"])
@pytest.mark.parametrize("polygon", [False, True], ids=["rectangle", "polygon"])
def test_later_setup_retains_rois_with_new_power_and_exposure(
    mode,
    polygon,
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
):
    """Retain exported ROI geometry while repeating real MDA with new illumination."""
    controller, _ = mock_app(
        opm_config_factory(
            mode=mode,
            camera_shape=(32, 16),
            updates={"Fluidics": {"elveflow": {"backend": "Simulator"}}},
        )
    )
    devices = mock_microscope(controller)
    widget = controller.iterative_widget
    settings = controller.opm_settings_widget
    load_program(widget, workspace_tmp_path, "1,IMAGE,0,0\n1,SETUP,0,0\n2,IMAGE,0,0\n")
    grid = (
        GridFromPolygon(vertices=[(0, 0), (12, 0), (0, 10)])
        if polygon
        else GridFromEdges(left=0, right=12, top=0, bottom=10)
    )
    plane = CoverslipPlane(0, 0, 5, 0.01, -0.02)
    controller.mda_widget.setValue(
        MDASequence(
            stage_positions=[
                AbsolutePosition(
                    z=5,
                    name="sample_roi",
                    sequence=MDASequence(
                        grid_plan=grid,
                        metadata={COVERSLIP_METADATA_KEY: plane.to_metadata()},
                    ),
                )
            ],
        )
    )
    controller.mda_widget.save_info.setValue(workspace_tmp_path / "images.ome.zarr")

    def roi_geometry():
        # Native MDA refreshes display fields as imaging/live camera crops change.
        # Physical bounds/vertices, position names, Z and coverslip metadata stay.
        return [
            position.model_dump(
                exclude={"sequence": {"grid_plan": {"fov_width", "fov_height"}}}
            )
            for position in controller.mda_widget.value().stage_positions
        ]

    retained_positions = roi_geometry()
    camera_roi = settings.acquisition_snapshot()["acq_config"]["camera_roi"]

    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.run_button, Qt.MouseButton.LeftButton)
    controller._poll_iterative_state()
    assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
    assert widget.cursor == 2
    assert roi_geometry() == retained_positions
    assert controller.mda_widget.tab_wdg.isChecked(
        controller.mda_widget.stage_positions
    )
    assert "ROIs and imaging geometry are retained" in widget.status_label.text()
    first_handler = controller.data_handler.handlers[1]
    first_frames = len(devices.frames)
    assert first_frames > 0

    # Only the two enabled channels' powers and exposure times are edited.
    for index, (_, power, exposure, enabled) in enumerate(channel_widgets(settings)):
        if enabled.isChecked():
            power.setValue(25 + 10 * index)
            exposure.setValue(20)
    assert roi_geometry() == retained_positions
    assert settings.acquisition_snapshot()["acq_config"]["camera_roi"] == camera_roi

    with wait_for_acquisition(controller, qtbot):
        qtbot.mouseClick(widget.run_button, Qt.MouseButton.LeftButton)
    controller._poll_iterative_state()
    assert controller.mmc.mda.status.finish_reason.name == "COMPLETED"
    assert widget.cursor == 3
    assert roi_geometry() == retained_positions
    second_handler = controller.data_handler.handlers[2]
    assert first_handler.path.parent.parent == second_handler.path.parent.parent

    rounds = {}
    for round_id, handler in [(1, first_handler), (2, second_handler)]:
        selection = [
            (frame, event)
            for frame, event in zip(
                camera_frame_recorder.frames, camera_frame_recorder.events, strict=True
            )
            if event.metadata[ITERATIVE_METADATA_KEY]["round"] == round_id
        ]
        rounds[round_id] = [event for _, event in selection]
        CameraFrameRecorder(
            frames=[frame for frame, _ in selection], events=rounds[round_id]
        ).assert_matches_dataset(handler.path, read_tensorstore_array)
    assert [dict(event.index) for event in rounds[1]] == [
        dict(event.index) for event in rounds[2]
    ]
    assert [event.metadata["Stage"] for event in rounds[1]] == [
        event.metadata["Stage"] for event in rounds[2]
    ]
    assert all(
        state.exposure_ms == pytest.approx(10)
        for state in devices.frames[:first_frames]
    )
    assert all(
        state.exposure_ms == pytest.approx(20)
        for state in devices.frames[first_frames:]
    )
    assert all(
        state.powers.tolist() == [10, 20, 0, 0, 0]
        for state in devices.frames[:first_frames]
    )
    assert all(
        state.powers.tolist() == [25, 35, 0, 0, 0]
        for state in devices.frames[first_frames:]
    )
