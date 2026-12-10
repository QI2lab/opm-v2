"""Exercise staged fluidics and real OPM MDA imaging with simulated hardware."""

import json

import pytest
from pymmcore_gui._qt.QtCore import Qt
from tests._fixtures import CameraFrameRecorder, ao_settings, wait_for_acquisition
from useq import GridFromEdges, MDASequence

from opm_v2.engine.iterative_events import ACTION_FLUIDICS, ACTION_IMAGE_END
from opm_v2.handlers.iterative_data_handler import ITERATIVE_METADATA_KEY
from opm_v2.handlers.live_acquisition import acquisition_sidecar_paths
from opm_v2.handlers.opm_data_handler import OpmDataHandler
from opm_v2.hardware.fluidics import FluidicsController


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
            "Fluidics": {"simulate_pump": True, "settle_time_s": 0},
            "acq_config": {"AO": ao_settings(ao_mode, "use starting correction")},
        },
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    widget = controller.iterative_widget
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
        executed.append((step.source, fluidics.pressure_mbar))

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


def test_setup_command_stops_run_without_an_imaging_plan(
    mock_app,
    mock_microscope,
    opm_config_factory,
    qtbot,
    workspace_tmp_path,
):
    controller, _ = mock_app(
        opm_config_factory(
            mode="projection", updates={"Fluidics": {"simulate_pump": True}}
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
            mode="projection", updates={"Fluidics": {"simulate_pump": True}}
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
            mode="projection", updates={"Fluidics": {"simulate_pump": True}}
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
            updates={"Fluidics": {"simulate_pump": True, "settle_time_s": 0}},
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
        executed.append((step.source, fluidics.pressure_mbar))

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
            updates={"Fluidics": {"simulate_pump": True}},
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
