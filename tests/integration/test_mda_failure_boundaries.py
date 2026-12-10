"""Exercise camera failures and tile recovery through the real acquisition stack."""

import json
from threading import Event

import numpy as np
import pytest
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_plus.core import SequencedEvent
from tests._fixtures import (
    CameraFrameRecorder,
    run_saved_acquisition,
    wait_for_acquisition,
)
from useq import GridFromEdges, MDASequence

from opm_v2.engine.opm_custom_events import TILE_RETRY_ATTEMPT_METADATA_KEY
from opm_v2.engine.opm_engine import IncompleteHardwareSequenceError
from opm_v2.handlers.opm_data_handler import OpmDataHandler


def _interrupt_camera_tiles(
    core, monkeypatch, *, failure, persistent=False, received_frames=1
):
    """Shorten the native camera sequence or leave it waiting for a missing frame."""
    start = core.startSequenceAcquisition
    stop = core.stopSequenceAcquisition
    running = core.isSequenceRunning
    requests = []
    stalled = False

    def start_sequence(*args):
        nonlocal stalled
        requests.append(int(args[-3]))
        interrupted = persistent or len(requests) == 1
        if interrupted:
            args = (*args[:-3], received_frames, *args[-2:])
        start(*args)
        stalled = interrupted and failure == "timeout"

    def stop_sequence(*args):
        nonlocal stalled
        stalled = False
        return stop(*args)

    monkeypatch.setattr(core, "startSequenceAcquisition", start_sequence)
    monkeypatch.setattr(core, "stopSequenceAcquisition", stop_sequence)
    monkeypatch.setattr(
        core, "isSequenceRunning", lambda *args: stalled or running(*args)
    )
    return requests


@pytest.mark.parametrize("mode", ["mirror", "stage", "timelapse"])
@pytest.mark.parametrize("persistent", [False, True], ids=["recover", "abort"])
@pytest.mark.parametrize("failure", ["short", "timeout"])
def test_incomplete_camera_tile_restarts_real_device_clock(
    mode,
    persistent,
    failure,
    mock_app,
    mock_microscope,
    opm_config_factory,
    workspace_tmp_path,
    camera_frame_recorder,
    read_tensorstore_array,
    qtbot,
    monkeypatch,
    thread_errors,
    caplog,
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

    requests = _interrupt_camera_tiles(
        core, monkeypatch, failure=failure, persistent=persistent
    )
    if failure == "timeout":
        controller.opm_engine.timeout_base = 0.5
        controller.opm_engine.timeout_first_frame = 5

    started = []
    core.mda.events.eventStarted.connect(started.append)
    try:
        with wait_for_acquisition(controller, qtbot):
            qtbot.mouseClick(
                controller.opm_settings_widget.run_button, Qt.MouseButton.LeftButton
            )
    finally:
        core.mda.events.eventStarted.disconnect(started.append)
    assert requests == [4, 4]
    assert (
        "Acquisition timed out"
        if failure == "timeout"
        else "Incomplete OPM hardware sequence"
    ) in caplog.text
    if mode == "stage":
        assert len(devices.scan_starts) == 2
        assert [scan["start_um"] for scan in devices.scan_starts] == [0, 0]
        assert [scan["stop_um"] for scan in devices.scan_starts] == [4, 4]
        assert devices.properties[(devices.xy, "ScanState")] == "Idle"
    else:
        assert not devices.scan_starts
    if persistent:
        assert core.mda.status.finish_reason.name == "ERRORED"
        (error,) = thread_errors
        assert isinstance(
            error,
            TimeoutError if failure == "timeout" else IncompleteHardwareSequenceError,
        )
        assert error.opm_received_frames == 1
        assert not controller.data_handler._is_finalized
        assert len(devices.frames) == 2
        assert all(event.index["p"] == 0 for event in camera_frame_recorder.events)
        # Neither the next tile nor its autofocus may run after a failed retry.
        assert isinstance(started[-1], SequencedEvent)
        assert all(event.index["p"] == 0 for event in started[-1].events)
        assert devices.drivers.shutter.device.requests.count("Open") == 1
        assert not devices.daq.running() and not devices.drivers.daq.digital.any()
        assert controller.opm_settings_widget.run_button.isEnabled()
        return

    qtbot.waitUntil(lambda: controller.data_handler._is_finalized, timeout=5000)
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
    retained = CameraFrameRecorder(
        frames=camera_frame_recorder.frames[1:],
        events=camera_frame_recorder.events[1:],
    )
    retained.assert_matches_dataset(output, read_tensorstore_array)
    assert not devices.daq.running()


def test_real_runner_waits_for_lagging_writer_before_next_tile(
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
    """Delay an emitted camera frame while the real engine prepares a complete retry."""
    config = opm_config_factory(
        mode="mirror",
        active_channels=(1, 3),
        camera_shape=(32, 16),
        scan_range_um=4,
        scan_axis_step_um=2,
        updates={"acq_config": {"o2o3_mode": "per xyz position"}},
    )
    controller, _ = mock_app(config)
    devices = mock_microscope(controller)
    core = devices.core
    requests = _interrupt_camera_tiles(
        core, monkeypatch, failure="short", received_frames=2
    )

    # A transient camera bias on the failed pass makes stale pixels detectable.
    pop = core.popNextImageAndMD

    def biased_readout(*args, **kwargs):
        image, metadata = pop(*args, **kwargs)
        if len(requests) == 1:
            image += 17
        return image, metadata

    monkeypatch.setattr(core, "popNextImageAndMD", biased_readout)

    blocked, release = Event(), Event()
    real_write = OpmDataHandler.frameReady
    real_prepare = OpmDataHandler.prepare_tile_retry
    callbacks = 0
    preparations = []
    waits = []

    def frame_ready(handler, frame, event, metadata):
        nonlocal callbacks
        callbacks += 1
        if callbacks == 2:
            blocked.set()
            assert release.wait(10), "Queued write was not released during retry"
        return real_write(handler, frame, event, metadata)

    def prepare(handler, events, attempt, received_frames=None):
        assert blocked.wait(10), "The second output callback was not queued"
        preparations.append((attempt, received_frames, handler.get_preview_state()[0]))
        wait = handler._write_condition.wait

        def release_writer(timeout=None):
            waits.append(timeout)
            release.set()
            return wait(timeout)

        # The production writer must actually enter its condition wait before
        # the blocked relay callback is allowed to commit the second frame.
        try:
            with monkeypatch.context() as patch:
                patch.setattr(handler._write_condition, "wait", release_writer)
                return real_prepare(handler, events, attempt, received_frames)
        finally:
            release.set()

    monkeypatch.setattr(OpmDataHandler, "frameReady", frame_ready)
    monkeypatch.setattr(OpmDataHandler, "prepare_tile_retry", prepare)
    run_saved_acquisition(
        controller,
        qtbot,
        MDASequence(stage_positions=[(0, 0, 0), (0, 10, 0)]),
        workspace_tmp_path / "async-retry.ome.zarr",
    )

    assert requests == [4, 4, 4]
    assert preparations == [(1, 2, 1)]
    assert waits
    assert core.mda.status.finish_reason.name == "COMPLETED"
    assert not thread_errors
    assert devices.drivers.shutter.device.requests.count("Open") == 2
    assert len(devices.frames) == 10
    assert [event.index["p"] for event in camera_frame_recorder.events] == [0] * 6 + [
        1
    ] * 4
    np.testing.assert_allclose(
        [frame.xyz_um[1] for frame in devices.frames], [0] * 6 + [10] * 4, atol=0.02
    )
    for failed, retried in zip(
        camera_frame_recorder.frames[:2], camera_frame_recorder.frames[2:4], strict=True
    ):
        assert not np.array_equal(failed, retried)
    retained = CameraFrameRecorder(
        frames=camera_frame_recorder.frames[2:],
        events=camera_frame_recorder.events[2:],
    )
    output = controller.data_handler.path
    retained.assert_matches_dataset(output, read_tensorstore_array)
    series = json.loads((output / "OME" / "zarr.json").read_text())["attributes"][
        "ome"
    ]["series"]
    for p, name in enumerate(series):
        records = json.loads((output / name / "zarr.json").read_text())["attributes"][
            "ome_writers"
        ]["frame_metadata"]
        assert (
            len(records)
            == len({tuple(record["storage_index"]) for record in records})
            == 4
        )
        assert all(
            record["event_metadata"].get(TILE_RETRY_ATTEMPT_METADATA_KEY, 0)
            == (1 if p == 0 else 0)
            for record in records
        )
    assert not devices.daq.running()
