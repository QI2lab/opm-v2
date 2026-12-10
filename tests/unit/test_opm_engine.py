"""Unit-test OPM engine dispatch independently of devices and the GUI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
from pymmcore_plus import CMMCorePlus
from pymmcore_plus.core import SequencedEvent
from pymmcore_plus.mda import MDAEngine, SkipEvent
from tests._hardware_mocks import make_mock_engine
from useq import CustomAction, MDAEvent, MDASequence

from opm_v2.engine.opm_custom_events import (
    ACQUISITION_STATE_METADATA_KEY,
    ACTION_AO_GRID,
    ACTION_AO_OPTIMIZE,
    ACTION_ASI_SETUP_SCAN,
    ACTION_DAQ,
    ACTION_O2O3_AUTOFOCUS,
    ACTION_STAGE_MOVE,
    STAGE_MOVE_SPEED_METADATA_KEY,
    TILE_RETRY_ATTEMPT_METADATA_KEY,
    create_ao_mirror_update_event,
    create_asi_scan_setup_event,
    create_daq_move_event,
    create_o2o3_autofocus_event,
    create_stage_event,
)
from opm_v2.engine.opm_engine import (
    IncompleteHardwareSequenceError,
    OPMEngineV2,
)
from opm_v2.hardware.AOMirror import AOMirror
from opm_v2.utils.position_tools import plan_ao_grid


def test_engine_reloads_configuration_without_replacing_device_state(tmp_path):
    engine = make_mock_engine()
    engine._config_path = tmp_path / "settings.json"
    engine._config_path.write_text(json.dumps({"OPM": {"value": 2}}))
    mirror = engine.AOMirror
    engine.update_config()
    assert engine._config == {"OPM": {"value": 2}}
    assert engine.AOMirror is mirror


def test_laser_power_properties_follow_configured_hardware_order():
    engine = make_mock_engine(
        config={"Lasers": {"name": "Laser controller", "laser_names": ["405", "488"]}}
    )
    engine._set_laser_powers([12.5, 23.0])
    assert engine.mmcore.setProperty.call_args_list == [
        call("Laser controller", "405 - PowerSetpoint (%)", 12.5),
        call("Laser controller", "488 - PowerSetpoint (%)", 23.0),
    ]


@pytest.mark.parametrize("busy", [False, True, RuntimeError("serial disconnected")])
def test_teardown_only_halts_a_stage_known_to_be_moving(busy):
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XY"
    if isinstance(busy, Exception):
        mmcore.deviceBusy.side_effect = busy
    else:
        mmcore.deviceBusy.return_value = busy
    engine._halt_xy_stage = MagicMock()
    engine._halt_xy_stage_if_busy("stop")
    assert engine._halt_xy_stage.call_count == (1 if busy is True else 0)


def test_autofocus_setup_delegates_standard_fields_to_mda_engine() -> None:
    """Let MDAEngine apply autofocus camera fields before custom execution."""
    engine = make_mock_engine()
    engine.opmDAQ = MagicMock()
    event = create_o2o3_autofocus_event(
        exposure_ms=10,
        camera_center=(100, 200),
        camera_crop=(40, 60),
        camera_id="Camera",
    )

    with patch.object(MDAEngine, "setup_event") as upstream_setup:
        engine.setup_event(event)

    upstream_setup.assert_called_once_with(event)
    engine.opmDAQ.reset_ao_channels.assert_called_once_with()
    assert event.action.name == ACTION_O2O3_AUTOFOCUS


@pytest.mark.parametrize("frame_count", [1, 14])
def test_sequence_drains_last_frame_arriving_as_camera_stops(frame_count):
    """Reproduce the final-frame race without changing acquisition sequencing."""
    core = MagicMock()
    engine = make_mock_engine(core=core)
    events = tuple(MDAEvent(index={"z": i}, exposure=1) for i in range(frame_count))
    event = SequencedEvent(events=events)
    frames = list(range(frame_count - 1))
    final_frame_published = False

    def sequence_running():
        nonlocal final_frame_published
        if frames:
            return True
        if not final_frame_published:
            frames.append(frame_count - 1)
            final_frame_published = True
        return False

    core.isSequenceRunning.side_effect = sequence_running
    core.getRemainingImageCount.side_effect = lambda: len(frames)
    core.popNextImageAndMD.side_effect = lambda: (frames.pop(0), {})
    core.isBufferOverflowed.return_value = False
    engine._create_seqimg_payload_from_popped = lambda img, meta, **kw: (
        img,
        kw["event"],
        meta,
    )

    payloads = list(engine._exec_single_camera_sequence(event, 0))

    assert all(payload is not None for payload in payloads)
    assert [payload[0] for payload in payloads] == list(range(frame_count))
    assert [payload[1] for payload in payloads] == list(events)
    assert not frames


@pytest.mark.parametrize("received", [0, 13])
def test_real_camera_reader_rejects_genuinely_incomplete_sequence(received):
    core = MagicMock()
    engine = make_mock_engine(core=core)
    event = SequencedEvent(events=tuple(MDAEvent(index={"z": i}) for i in range(14)))
    frames = list(range(received))
    core.getNumberOfCameraChannels.return_value = 1
    core.isSequenceRunning.return_value = False
    core.getRemainingImageCount.side_effect = lambda: len(frames)
    core.popNextImageAndMD.side_effect = lambda: (frames.pop(0), {})
    core.isBufferOverflowed.return_value = False
    engine._create_seqimg_payload_from_popped = lambda image, meta, **kw: (
        image,
        kw["event"],
        meta,
    )

    with pytest.raises(IncompleteHardwareSequenceError) as error:
        list(engine._exec_complete_hardware_sequence(event))

    assert error.value.opm_received_frames == received
    assert error.value.expected_frames == 14


def test_camera_reader_honors_cancellation_before_consuming_next_frame():
    core = MagicMock()
    engine = make_mock_engine(core=core)
    event = SequencedEvent(events=(MDAEvent(), MDAEvent()))
    core.isSequenceRunning.return_value = True
    core.getRemainingImageCount.return_value = 2
    core.popNextImageAndMD.return_value = (np.ones((2, 2)), {})
    engine._create_seqimg_payload_from_popped = lambda image, meta, **kw: (
        image,
        kw["event"],
        meta,
    )
    stream = engine._exec_single_camera_sequence(event, 0)
    assert next(stream) is not None

    with pytest.raises(StopIteration):
        stream.send("cancel")

    core.stopSequenceAcquisition.assert_called_once_with()
    core.popNextImageAndMD.assert_called_once_with()


def test_sequenced_timeout_restarts_complete_tile_once() -> None:
    """Retry a failed hardware tile while preserving generator payload order."""
    engine = make_mock_engine()
    image_events = tuple(
        MDAEvent(index={"p": 2, "z": plane, "c": 0}) for plane in range(2)
    )
    event = SequencedEvent(events=image_events)
    engine._tile_retry_prepare = MagicMock()
    engine._tile_setup_events = {
        ACTION_STAGE_MOVE: create_stage_event({"x": 1, "y": 2, "z": 3}),
        ACTION_DAQ: MDAEvent(action=CustomAction(name=ACTION_DAQ, data={})),
    }

    def _failed_attempt():
        yield ("failed-pass-frame", image_events[0], {})
        raise TimeoutError("one-off camera timeout")

    def _successful_attempt():
        yield ("retry-frame-0", image_events[0], {})
        yield ("retry-frame-1", image_events[1], {})

    with (
        patch.object(
            MDAEngine,
            "exec_event",
            side_effect=[_failed_attempt(), _successful_attempt()],
        ) as upstream_exec,
        patch.object(engine, "_restart_hardware_tile") as restart,
    ):
        result = list(engine.exec_event(event))

    assert [payload[0] for payload in result] == [
        "failed-pass-frame",
        "retry-frame-0",
        "retry-frame-1",
    ]
    assert upstream_exec.call_count == 2
    restart.assert_called_once_with(event, 1, received_frames=1)


def test_repeated_sequenced_timeout_propagates_after_one_retry() -> None:
    """Bound recovery to one complete tile restart."""
    engine = make_mock_engine()
    image_event = MDAEvent(index={"p": 0, "z": 0, "c": 0})
    event = SequencedEvent(events=(image_event,))
    engine._tile_retry_prepare = MagicMock()
    engine._tile_setup_events = {
        ACTION_STAGE_MOVE: create_stage_event({"x": 1, "y": 2, "z": 3}),
        ACTION_DAQ: MDAEvent(action=CustomAction(name=ACTION_DAQ, data={})),
    }

    def _timeout():
        raise TimeoutError("camera timeout")
        yield  # pragma: no cover

    with (
        patch.object(
            MDAEngine,
            "exec_event",
            side_effect=[_timeout(), _timeout()],
        ),
        patch.object(engine, "_restart_hardware_tile") as restart,
        pytest.raises(TimeoutError, match="camera timeout"),
    ):
        list(engine.exec_event(event))

    restart.assert_called_once_with(event, 1, received_frames=0)


def test_missing_frame_sentinel_triggers_complete_tile_retry() -> None:
    """Treat upstream missing-frame placeholders as a failed atomic tile."""
    engine = make_mock_engine()
    image_events = tuple(
        MDAEvent(index={"p": 3, "z": plane, "c": 0}) for plane in range(2)
    )
    event = SequencedEvent(events=image_events)
    engine._tile_retry_prepare = MagicMock()
    engine._tile_setup_events = {
        ACTION_STAGE_MOVE: create_stage_event({"x": 1, "y": 2, "z": 3}),
        ACTION_DAQ: MDAEvent(action=CustomAction(name=ACTION_DAQ, data={})),
    }

    def _incomplete_attempt():
        yield ("failed-pass-frame", image_events[0], {})
        yield None

    def _successful_attempt():
        yield ("retry-frame-0", image_events[0], {})
        yield ("retry-frame-1", image_events[1], {})

    with (
        patch.object(
            MDAEngine,
            "exec_event",
            side_effect=[_incomplete_attempt(), _successful_attempt()],
        ),
        patch.object(engine, "_restart_hardware_tile") as restart,
    ):
        result = list(engine.exec_event(event))

    assert [payload[0] for payload in result] == [
        "failed-pass-frame",
        "retry-frame-0",
        "retry-frame-1",
    ]
    restart.assert_called_once_with(event, 1, received_frames=1)


def test_repeated_incomplete_hardware_tile_aborts_after_retry() -> None:
    """Propagate a repeated short tile instead of advancing the MDA."""
    engine = make_mock_engine()
    image_events = tuple(
        MDAEvent(index={"p": 3, "z": plane, "c": 0}) for plane in range(2)
    )
    event = SequencedEvent(events=image_events)
    engine._tile_retry_prepare = MagicMock()
    engine._tile_setup_events = {
        ACTION_STAGE_MOVE: create_stage_event({"x": 1, "y": 2, "z": 3}),
        ACTION_DAQ: MDAEvent(action=CustomAction(name=ACTION_DAQ, data={})),
    }

    def _incomplete_attempt():
        yield ("partial-frame", image_events[0], {})
        yield None

    with (
        patch.object(
            MDAEngine,
            "exec_event",
            side_effect=[_incomplete_attempt(), _incomplete_attempt()],
        ),
        patch.object(engine, "_restart_hardware_tile") as restart,
        pytest.raises(
            IncompleteHardwareSequenceError,
            match="expected 2 frames, received 1",
        ),
    ):
        list(engine.exec_event(event))

    restart.assert_called_once_with(event, 1, received_frames=1)


def test_incomplete_sequence_without_retry_propagates_immediately() -> None:
    """Never let an incomplete sequence return normally without retry support."""
    engine = make_mock_engine()
    image_events = tuple(
        MDAEvent(index={"p": 4, "z": plane, "c": 0}) for plane in range(2)
    )
    event = SequencedEvent(events=image_events)

    def _incomplete_attempt():
        yield ("only-frame", image_events[0], {})
        yield None

    with (
        patch.object(MDAEngine, "exec_event", return_value=_incomplete_attempt()),
        pytest.raises(
            IncompleteHardwareSequenceError,
            match="expected 2 frames, received 1",
        ),
    ):
        list(engine.exec_event(event))


def test_camera_recovery_snap_clears_buffer_when_snap_fails() -> None:
    """Leave no stale frames behind when the direct recovery snap fails."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.isSequenceRunning.return_value = False
    mmcore.hasProperty.return_value = False
    # Retain the real upstream snap convenience call around the mocked adapter.
    mmcore.snap.side_effect = lambda: CMMCorePlus.snap(mmcore)
    mmcore.snapImage.side_effect = RuntimeError("camera snap failed")
    engine._config = {"Camera": {"camera_id": "Camera"}}

    with pytest.raises(RuntimeError, match="camera snap failed"):
        engine._snap_camera_for_retry()

    assert mmcore.clearCircularBuffer.call_count == 2
    mmcore.snapImage.assert_called_once_with()
    mmcore.startContinuousSequenceAcquisition.assert_not_called()


def test_tile_restart_replays_full_hardware_startup_order(physical_daq) -> None:
    """Reset DAQ/camera, return to origin, and re-arm the original sequence."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    engine._config = {"Camera": {"camera_id": "Camera"}}
    daq, driver = physical_daq
    engine.opmDAQ = daq
    daq.set_acquisition_params(channel_states=[True, False, False, False, False])
    daq.prepare_waveforms()
    daq.start_waveform_playback()
    tasks = [driver.active_task(f"Task{name}") for name in ("DI", "DO", "AO")]
    engine._prepare_xy_for_point_move = MagicMock()
    engine._snap_camera_for_retry = MagicMock()

    def prepare_storage(*_args):
        assert not daq.running() and not daq.programmed()
        assert all(task.cleared and not task.running for task in tasks)
        assert not driver.digital.any()
        np.testing.assert_array_equal(driver.galvos, daq._ao_neutral_positions)

    engine._tile_retry_prepare = MagicMock(side_effect=prepare_storage)
    stage_event = create_stage_event({"x": 1, "y": 2, "z": 3})
    daq_event = MDAEvent(action=CustomAction(name=ACTION_DAQ, data={}))
    asi_event = create_asi_scan_setup_event(
        start_mm=0.001,
        end_mm=0.002,
        speed_mm_s=0.01,
    )
    engine._tile_setup_events = {
        ACTION_STAGE_MOVE: stage_event,
        ACTION_DAQ: daq_event,
        ACTION_ASI_SETUP_SCAN: asi_event,
    }
    image_events = tuple(
        MDAEvent(index={"p": 4, "z": plane, "c": 0}) for plane in range(2)
    )
    event = SequencedEvent(events=image_events)

    with (
        patch.object(engine, "setup_event") as replay_setup,
        patch.object(engine, "exec_event", return_value=()) as replay_exec,
        patch.object(MDAEngine, "setup_event") as upstream_setup,
    ):
        engine._restart_hardware_tile(event, attempt=1)

    driver.DAQmxResetDevice.assert_called_once_with(daq._dev_name)
    for task in tasks:
        assert driver.commands.count((task.name, "StopTask")) == 1
        assert driver.commands.count((task.name, "ClearTask")) == 1
    engine._prepare_xy_for_point_move.assert_called_once_with()
    engine._tile_retry_prepare.assert_called_once_with(image_events, 1, None)
    engine._snap_camera_for_retry.assert_called_once_with()
    mmcore.clearCircularBuffer.assert_called_once_with()
    assert [
        replay_call.args[0].action.name for replay_call in replay_setup.call_args_list
    ] == [ACTION_STAGE_MOVE, ACTION_DAQ, ACTION_ASI_SETUP_SCAN]
    assert replay_exec.call_count == 3
    upstream_setup.assert_called_once_with(event)
    assert all(
        image.metadata[TILE_RETRY_ATTEMPT_METADATA_KEY] == 1 for image in image_events
    )


def test_safe_stop_waits_for_and_skips_next_software_command() -> None:
    """Leave camera events alone, then cancel before the next custom command."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    image_event = MDAEvent(index={"p": 0})

    assert engine.request_safe_stop()
    assert not engine.request_safe_stop()
    with patch.object(MDAEngine, "setup_event") as upstream_setup:
        engine.setup_event(image_event)

    upstream_setup.assert_called_once_with(image_event)
    mmcore.mda.cancel.assert_not_called()
    assert engine._safe_stop_requested.is_set()

    stage_event = create_stage_event({"x": 10.0, "y": 20.0, "z": 30.0})
    with pytest.raises(SkipEvent, match="OPM STOP before software command") as exc:
        engine.setup_event(stage_event)

    assert exc.value.num_frames == 0
    mmcore.mda.cancel.assert_called_once_with()
    mmcore.setXYPosition.assert_not_called()
    assert not engine._safe_stop_requested.is_set()


def test_stage_move_uses_standard_mda_position_fields() -> None:
    """Expose XYZ to pymmcore-plus while retaining the OPM action marker."""
    event = create_stage_event({"x": 10.123, "y": 20.456, "z": 30.789})

    assert event.x_pos == pytest.approx(10.123)
    assert event.y_pos == pytest.approx(20.456)
    assert event.z_pos == pytest.approx(30.789)
    assert event.action.data["Stage"] == {
        "x_pos": 10.123,
        "y_pos": 20.456,
        "z_pos": 30.789,
    }


@pytest.mark.parametrize("axis", ["x_pos", "y_pos", "z_pos"])
def test_invalid_stage_event_does_not_start_motion(axis):
    engine = make_mock_engine(config={"OPM": {"stage_move_speed": 0.5}})
    event = create_stage_event({"x": 10, "y": 20, "z": 30}).model_copy(
        update={axis: None}
    )
    with pytest.raises(ValueError, match="require standard MDAEvent XYZ"):
        engine._setup_stage_move(event)
    engine.mmcore.setXYPosition.assert_not_called()
    engine.mmcore.setPosition.assert_not_called()
    engine.mmcore.setProperty.assert_not_called()


@pytest.mark.parametrize("exposure_ms", [0, -1, 0.001, float("nan"), float("inf")])
def test_invalid_camera_exposure_does_not_change_roi(exposure_ms):
    engine = make_mock_engine(config={"Camera": {"camera_id": "camera"}})
    engine.mmcore.getROI.return_value = (0, 0, 100, 100)
    with pytest.raises(ValueError, match="Camera exposure must be greater than 0"):
        engine.configure_camera((10, 10, 20, 20), exposure_ms)
    engine.mmcore.clearROI.assert_not_called()
    engine.mmcore.setROI.assert_not_called()
    engine.mmcore.setProperty.assert_not_called()


@pytest.mark.parametrize("accept", [True, False])
def test_stage_trigger_readback_retries_are_bounded(accept):
    engine = make_mock_engine(config={"Camera": {"camera_id": "camera"}})
    core = engine.mmcore
    core.hasProperty.side_effect = lambda _device, prop: prop == "Trigger"
    core.getTimeoutMs.return_value = 100
    core.getProperty.side_effect = ["NORMAL", "START" if accept else "NORMAL"]
    with (
        patch("opm_v2.engine.opm_engine.monotonic", side_effect=[0.0, 0.01, 0.2]),
        patch("opm_v2.engine.opm_engine.sleep"),
    ):
        if accept:
            engine.configure_stage_camera_trigger()
        else:
            with pytest.raises(RuntimeError, match="Could not arm stage camera"):
                engine.configure_stage_camera_trigger()
    assert core.setProperty.call_args_list == [call("camera", "Trigger", "START")] * 2
    assert core.waitForDevice.call_args_list == [call("camera")] * 2


@pytest.fixture
def asi_engine():
    """Expose ASI and camera readbacks to the production setup action."""
    engine = make_mock_engine(
        config={
            "PLC": {
                "name": "PLogic",
                "position": "PointerPosition",
                "cellconfig": "EditCellConfig",
                "pin": 33,
                "signalid": 46,
            },
            "OPM": {"stage_move_speed": 0.05},
            "Camera": {"camera_id": "Camera"},
        }
    )
    core = engine.mmcore
    core.getXYStageDevice.return_value = "XYStage"
    properties = {
        ("Camera", "Trigger"): "NORMAL",
        ("Camera", "TRIGGER SOURCE"): "INTERNAL",
        ("Camera", "TriggerPolarity"): "NEGATIVE",
    }
    core.getProperty.side_effect = lambda device, prop: properties[device, prop]
    core.hasProperty.side_effect = lambda device, prop: (device, prop) in properties

    def set_property(device, prop, value):
        properties[device, prop] = str(value)

    core.setProperty.side_effect = set_property
    return engine, properties


def test_asi_setup_waits_for_post_camera_sequence_hook(asi_engine) -> None:
    """Verify ASI coordinates hardware only after camera sequencing has started."""
    engine, properties = asi_engine
    event = create_asi_scan_setup_event(start_mm=1.0, end_mm=2.0, speed_mm_s=0.5)

    engine.setup_event(event)

    assert properties["XYStage", "ScanFastAxisStartPosition(mm)"] == "1.0"
    assert properties["XYStage", "ScanFastAxisStopPosition(mm)"] == "2.0"
    assert properties["XYStage", "MotorSpeedX-S(mm/s)"] == "0.5"
    assert properties["XYStage", "ScanState"] == "Idle"
    assert properties["Camera", "TRIGGER SOURCE"] == "EXTERNAL"
    assert properties["Camera", "Trigger"] == "START"
    assert engine.start_asi_scan_after_camera_sequence is True

    engine.post_sequence_started(MDAEvent())

    assert properties["XYStage", "ScanState"] == "Running"
    assert engine.start_asi_scan_after_camera_sequence is False


def test_stage_scan_logs_planned_progress_only_after_scan_starts(asi_engine) -> None:
    """Report physical position and Z progress at the ASI start boundary."""
    engine, _ = asi_engine
    event = create_asi_scan_setup_event(
        start_mm=1.0,
        end_mm=2.0,
        speed_mm_s=0.5,
        progress={
            "time_index": 1,
            "time_count": 3,
            "position_index": 5,
            "position_count": 12,
            "z_level_index": 1,
            "z_level_count": 4,
            "x_um": 1000.0,
            "y_um": 250.5,
            "z_um": 30.25,
        },
    )

    with patch("opm_v2.engine.opm_engine.info") as log_info:
        engine.setup_event(event)
        log_info.assert_not_called()

        engine.post_sequence_started(MDAEvent())

    log_info.assert_called_once_with(
        "OPM STAGE SCAN STARTED",
        "position: 6/12",
        "Z level: 2/4",
        "timepoint: 2/3",
        "XYZ origin: (1000.00, 250.50, 30.25) um",
    )
    assert engine._pending_stage_scan_progress is None


@pytest.mark.parametrize(
    "raw_x_um,command_mm,stored_x_um",
    [(107.79422863405995, 0.107794, 107.794), (99.36087325200708, 0.099361, 99.361)],
)
def test_asi_progress_matches_command_precision_without_mutating_plan(
    raw_x_um, command_mm, stored_x_um
) -> None:
    """Keep compensated trajectory metadata consistent across um/mm units."""
    progress = {
        "x_um": raw_x_um,
        "y_um": -15.123456,
        "z_um": 2409.360987,
        "position_index": 2,
        "position_count": 14,
    }
    original = progress.copy()
    event = create_asi_scan_setup_event(
        start_mm=raw_x_um / 1000.0,
        end_mm=(raw_x_um + 697.776) / 1000.0,
        speed_mm_s=0.0123456789,
        progress=progress,
    )
    payload = event.action.data
    assert payload["ASI"]["scan_axis_start_mm"] == command_mm
    assert payload["StageScan"] == {
        "x_um": stored_x_um,
        "y_um": -15.123,
        "z_um": 2409.361,
        "position_index": 2,
        "position_count": 14,
    }
    assert payload["StageScan"]["x_um"] / 1000 == pytest.approx(command_mm, abs=1e-12)
    assert payload["ASI"]["scan_axis_speed_mm_s"] == 0.0123456789
    assert progress == original


def test_stage_scan_does_not_log_when_driver_rejects_start() -> None:
    """Do not report a scan start before Micro-Manager accepts the command."""
    engine = make_mock_engine()
    engine.start_asi_scan_after_camera_sequence = True
    engine._pending_stage_scan_progress = {
        "time_index": 0,
        "time_count": 1,
        "position_index": 0,
        "position_count": 1,
        "z_level_index": 0,
        "z_level_count": 1,
        "x_um": 0.0,
        "y_um": 0.0,
        "z_um": 0.0,
    }
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.setProperty.side_effect = RuntimeError("driver rejected scan start")

    with (
        patch("opm_v2.engine.opm_engine.info") as log_info,
        pytest.raises(RuntimeError, match="driver rejected scan start"),
    ):
        engine.post_sequence_started(MDAEvent())

    log_info.assert_not_called()


@pytest.mark.parametrize("actual_speed", [0.0067, 0.0068], ids=["accepted", "changed"])
def test_asi_hardware_setup_preserves_millimetre_position_precision(
    actual_speed,
) -> None:
    """Send sub-0.01 mm stage coordinates to the ASI adapter unchanged."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.getProperty.side_effect = lambda _device, prop: {
        "MotorSpeedX-S(mm/s)": str(actual_speed),
        "ScanFastAxisStartPosition(mm)": "3.167460",
        "ScanFastAxisStopPosition(mm)": "3.168460",
        "ScanSettlingTime(ms)": "3000",
    }[prop]
    engine._config = {
        "PLC": {
            "name": "PLogic",
            "position": "PointerPosition",
            "cellconfig": "EditCellConfig",
            "pin": 33,
            "signalid": 46,
        },
        "OPM": {"stage_move_speed": 0.05},
    }
    engine.configure_stage_camera_trigger = MagicMock()
    engine.start_asi_scan_after_camera_sequence = False
    event = create_asi_scan_setup_event(
        start_mm=3.167460,
        end_mm=3.168460,
        speed_mm_s=0.0067,
    )

    if actual_speed != 0.0067:
        with pytest.raises(RuntimeError, match="spatial sampling would be incorrect"):
            engine.setup_event(event)
        engine.configure_stage_camera_trigger.assert_not_called()
        assert not engine.start_asi_scan_after_camera_sequence
        return

    engine.setup_event(event)

    assert (
        call("XYStage", "ScanFastAxisStartPosition(mm)", pytest.approx(3.167460))
        in mmcore.setProperty.call_args_list
    )
    assert (
        call("XYStage", "ScanFastAxisStopPosition(mm)", pytest.approx(3.168460))
        in mmcore.setProperty.call_args_list
    )
    engine.configure_stage_camera_trigger.assert_called_once_with()


def _grid_event(z_idx: int, output: Path | None = None) -> MDAEvent:
    return MDAEvent(
        action=CustomAction(
            name=ACTION_AO_GRID,
            data={
                "AO": {
                    "apply_ao_map": False,
                    "pos_idx": 0,
                    "time_idx": 0,
                    "z_idx": z_idx,
                    **plan_ao_grid(
                        [{"x": 0.0, "y": 0.0, "z": z_idx}],
                        position_indices=[z_idx],
                        grid_bounds_um={"x": [0.0, 100.0], "y": [-10.0, 10.0]},
                        tile_bounds_um=[[0.0, 100.0, -10.0, 10.0]],
                        angle_deg=30.0,
                        camera_zstage_orientation="positive",
                        num_tile_positions=1,
                        num_scan_positions=2,
                    ),
                    "ao_dict": {
                        "starting_correction": "system flat",
                        "sequential_correction": "corresponding position in previous Z layer",
                    },
                    "output_path": output,
                }
            },
        )
    )


def test_ao_grid_engine_shares_acquisition_history_across_layers() -> None:
    """Dispatch geometry and the same acquisition history to each grid."""
    engine = make_mock_engine()
    with patch("opm_v2.engine.opm_engine.run_ao_grid_mapping") as run_grid:
        engine.exec_event(_grid_event(0))
        engine.exec_event(_grid_event(1))

    assert run_grid.call_count == 2
    first, second = (call.kwargs for call in run_grid.call_args_list)
    assert first["correction_history"] is second["correction_history"]
    assert (first["time_idx"], first["z_idx"]) == (0, 0)
    assert (second["time_idx"], second["z_idx"]) == (0, 1)
    assert first["move_stage"] == second["move_stage"] == engine._setup_stage_move
    plan = first["grid_plan"]
    assert plan["grid_bounds_um"] == {
        "x": [0.0, 100.0],
        "y": [-10.0, 10.0],
    }
    assert plan["tile_bounds_um"] == [[0.0, 100.0, -10.0, 10.0]]
    assert plan["angle_deg"] == 30.0
    assert plan["camera_zstage_orientation"] == "positive"
    assert plan["ao_stage_positions"] == [
        {"x": 25.0, "y": 0.0, "z": 0.0},
        {"x": 75.0, "y": 0.0, "z": 0.0},
    ]


@pytest.mark.parametrize(
    "partial", [False, True], ids=["missing-grid", "missing-point"]
)
def test_ao_grid_engine_rejects_missing_previous_z_result(tmp_path, partial) -> None:
    """Resolve every previous-layer match before any stage motion."""
    engine = make_mock_engine()
    engine.AOMirror.positions_modal_array = np.zeros((2, 2))
    engine.AOMirror.positions_voltage_array = np.zeros((2, 3))
    event = _grid_event(1, tmp_path)
    if partial:
        history = engine._ao_history(event.action.data["AO"]["ao_dict"])
        history.complete(np.ones(2), position=("grid", 2, 1, 0))
    with pytest.raises(RuntimeError, match="Missing previous-Z AO correction"):
        engine.exec_event(event)

    engine.mmcore.setPosition.assert_not_called()
    engine.mmcore.setZPosition.assert_not_called()
    engine.mmcore.setXYPosition.assert_not_called()
    assert not (tmp_path / "ao_grid_geometry.json").exists()


@pytest.mark.parametrize(
    "action,apply_key",
    [(ACTION_AO_GRID, "apply_ao_map"), (ACTION_AO_OPTIMIZE, "apply_existing")],
)
def test_engine_applies_global_position_correction(action, apply_key) -> None:
    """Apply the mapped mirror state for the exact acquisition position index."""
    engine = make_mock_engine()
    engine.AOMirror.apply_positions_array.return_value = True
    engine.AOMirror.current_coeffs = np.asarray([1.0, 2.0])
    event = MDAEvent(
        action=CustomAction(
            name=action,
            data={"AO": {apply_key: True, "pos_idx": 7}},
        )
    )

    engine.exec_event(event)

    engine.AOMirror.apply_positions_array.assert_called_once_with(7)


@pytest.mark.parametrize(
    "action,apply_key",
    [(ACTION_AO_GRID, "apply_ao_map"), (ACTION_AO_OPTIMIZE, "apply_existing")],
)
def test_engine_stops_when_position_correction_fails(action, apply_key) -> None:
    """Do not proceed to imaging after a requested mirror state is rejected."""
    engine = make_mock_engine()
    engine.AOMirror.apply_positions_array.return_value = False
    event = MDAEvent(
        action=CustomAction(
            name=action,
            data={"AO": {apply_key: True, "pos_idx": 3}},
        )
    )

    with pytest.raises(RuntimeError, match="acquisition position 3"):
        engine.exec_event(event)


def test_preview_stage_move_speed_override_is_restored() -> None:
    """Apply Explorer sequence speeds and restore captured normal values."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    engine._config = {"OPM": {"stage_move_speed": 0.05, "circular_buffer_mb": 64}}
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasProperty.return_value = True
    mmcore.isPropertyReadOnly.return_value = False
    property_values = {
        "MotorSpeedX-S(mm/s)": "0.05",
        "MotorSpeedY-S(mm/s)": "0.08",
    }
    mmcore.getProperty.side_effect = lambda _device, prop: property_values[prop]

    def _set_property(_device: str, prop: str, value: object) -> None:
        property_values[prop] = str(value)

    mmcore.setProperty.side_effect = _set_property
    sequence = MDASequence(
        metadata={
            STAGE_MOVE_SPEED_METADATA_KEY: {
                "move_speed_x_mm_s": 0.2,
                "move_speed_y_mm_s": 0.32,
            }
        }
    )

    with patch.object(MDAEngine, "setup_sequence") as upstream_setup:
        engine.setup_sequence(sequence)

    upstream_setup.assert_called_once_with(sequence)
    mmcore.setTimeoutMs.assert_not_called()
    mmcore.setDeviceTimeoutMs.assert_not_called()
    assert call("XYStage", "MotorSpeedX-S(mm/s)", 0.2) in (
        mmcore.setProperty.call_args_list
    )
    assert call("XYStage", "MotorSpeedY-S(mm/s)", 0.32) in (
        mmcore.setProperty.call_args_list
    )
    assert property_values == {
        "MotorSpeedX-S(mm/s)": "0.2",
        "MotorSpeedY-S(mm/s)": "0.32",
    }
    assert engine._stage_speeds_before_sequence == {
        "MotorSpeedX-S(mm/s)": "0.05",
        "MotorSpeedY-S(mm/s)": "0.08",
    }

    engine._restore_stage_speeds()

    assert call("XYStage", "MotorSpeedX-S(mm/s)", "0.05") in (
        mmcore.setProperty.call_args_list
    )
    assert call("XYStage", "MotorSpeedY-S(mm/s)", "0.08") in (
        mmcore.setProperty.call_args_list
    )
    assert engine._stage_speeds_before_sequence == {}
    mmcore.setTimeoutMs.assert_not_called()


def test_saved_acquisition_restores_pre_sequence_manual_speeds() -> None:
    """Do not leave Stage Explorer at the slow acquisition move speed."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    engine._config = {"OPM": {"stage_move_speed": 0.05, "circular_buffer_mb": 64}}
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasProperty.return_value = True
    mmcore.isPropertyReadOnly.return_value = False
    property_values = {
        "MotorSpeedX-S(mm/s)": "1.5",
        "MotorSpeedY-S(mm/s)": "1.2",
    }
    mmcore.getProperty.side_effect = lambda _device, prop: property_values[prop]

    def _set_property(_device: str, prop: str, value: object) -> None:
        property_values[prop] = str(value)

    mmcore.setProperty.side_effect = _set_property
    sequence = MDASequence()

    with patch.object(MDAEngine, "setup_sequence"):
        engine.setup_sequence(sequence)

    engine._apply_stage_move_speeds(
        {
            "move_speed_x_mm_s": 0.0067,
            "move_speed_y_mm_s": 0.05,
        }
    )
    engine._restore_stage_speeds()

    assert property_values == {
        "MotorSpeedX-S(mm/s)": "1.5",
        "MotorSpeedY-S(mm/s)": "1.2",
    }
    assert engine._stage_speeds_before_sequence == {}


def test_stage_move_speed_is_clamped_to_adapter_limits() -> None:
    """Never send an accelerated speed above the device property's limit."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasProperty.return_value = True
    mmcore.isPropertyReadOnly.return_value = False
    mmcore.hasPropertyLimits.return_value = True
    mmcore.getPropertyLowerLimit.return_value = 0.001
    mmcore.getPropertyUpperLimit.return_value = 1.2864
    mmcore.getAllowedPropertyValues.return_value = ()
    mmcore.getProperty.return_value = "1.2864"

    applied = engine._apply_stage_move_speeds(
        {
            "move_speed_x_mm_s": 5.1456,
            "move_speed_y_mm_s": 5.1456,
        }
    )

    assert applied == pytest.approx({"x": 1.2864, "y": 1.2864})
    assert call("XYStage", "MotorSpeedX-S(mm/s)", 1.2864) in (
        mmcore.setProperty.call_args_list
    )
    assert call("XYStage", "MotorSpeedY-S(mm/s)", 1.2864) in (
        mmcore.setProperty.call_args_list
    )


def test_rejected_stage_speed_keeps_current_adapter_value() -> None:
    """Treat an optional speed override rejection as non-fatal."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasProperty.return_value = True
    mmcore.isPropertyReadOnly.return_value = False
    mmcore.hasPropertyLimits.return_value = False
    mmcore.getAllowedPropertyValues.return_value = ()
    mmcore.getProperty.return_value = "1.2864"
    mmcore.setProperty.side_effect = RuntimeError("speed rejected")

    applied = engine._apply_stage_move_speeds({"move_speed_x_mm_s": 5.1456})

    assert applied == pytest.approx({"x": 1.2864})


def test_explorer_teardown_returns_xy_before_restoring_normal_speed() -> None:
    """Allow the upstream XY return at 4x speed before restoring speed/timeout."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    engine._config = {
        "NIDAQ": {"image_mirror_neutral_v": 0.0},
        "Camera": {"camera_id": "Camera"},
    }
    engine.opmDAQ = MagicMock()
    engine.AOMirror = MagicMock()
    engine.AOMirror.output_path = None
    engine._post_teardown = None
    mmcore.hasProperty.return_value = False
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasDeviceTimeout.return_value = False
    mmcore.getDeviceTimeoutMs.return_value = 5000
    sequence = MDASequence(metadata={STAGE_MOVE_SPEED_METADATA_KEY: {}})
    teardown_order: list[str] = []

    with (
        patch.object(
            MDAEngine,
            "teardown_sequence",
            side_effect=lambda _sequence: teardown_order.append("return_xy"),
        ),
        patch.object(
            engine,
            "_restore_stage_speeds",
            side_effect=lambda: teardown_order.append("restore_speed"),
        ),
        patch.object(engine, "_prepare_xy_for_point_move"),
    ):
        engine.teardown_sequence(sequence)

    assert teardown_order == ["return_xy", "restore_speed"]
    mmcore.setTimeoutMs.assert_not_called()
    mmcore.setDeviceTimeoutMs.assert_called_once_with("XYStage", 5000)
    mmcore.unsetDeviceTimeout.assert_called_once_with("XYStage")


def test_explorer_short_return_keeps_accelerated_preview_speed() -> None:
    """Keep the 4x preview speed until even a short return move completes."""
    engine = make_mock_engine()
    engine._is_stage_explorer_preview = True
    engine._stage_move_count = 1
    engine._initial_state = {"xy_position": (10.0, 20.0)}
    engine._stage_speeds_before_sequence = {
        "MotorSpeedX-S(mm/s)": "0.08",
        "MotorSpeedY-S(mm/s)": "0.08",
    }
    engine._config = {"OPM": {"stage_move_speed": 0.05}}
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.getXYPosition.return_value = (0.0, 0.0)
    mmcore.getDeviceTimeoutMs.return_value = 5000

    with patch.object(
        engine,
        "_apply_stage_move_speeds",
        return_value={"x": 0.32, "y": 0.32},
    ) as apply_speeds:
        engine._teardown_return_timeout_ms()

    apply_speeds.assert_called_once_with(
        {
            "move_speed_x_mm_s": 0.32,
            "move_speed_y_mm_s": 0.32,
        }
    )


def test_stage_speed_restore_uses_configured_fallback_without_readback() -> None:
    """Use the configured move speed only when no pre-sequence speed was read."""
    engine = make_mock_engine()
    engine._is_stage_explorer_preview = False
    engine._stage_speeds_before_sequence = {}
    engine._config = {"OPM": {"stage_move_speed": 0.05}}
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasProperty.return_value = True

    engine._restore_stage_speeds()

    assert call("XYStage", "MotorSpeedX-S(mm/s)", 0.05) in (
        mmcore.setProperty.call_args_list
    )
    assert call("XYStage", "MotorSpeedY-S(mm/s)", 0.05) in (
        mmcore.setProperty.call_args_list
    )


@pytest.mark.parametrize(
    (
        "move_count",
        "target_x_um",
        "expected_speed_mm_s",
        "expected_timeout_ms",
    ),
    (
        pytest.param(0, 1000.0, 0.2, 120_000, id="initial-large-move"),
        pytest.param(1, 100.0, 0.05, 5000, id="adjacent-tile"),
        pytest.param(3, 1000.0, 0.2, 120_000, id="later-large-move"),
    ),
)
def test_stage_move_selects_speed_and_timeout_from_motion_context(
    move_count: int,
    target_x_um: float,
    expected_speed_mm_s: float,
    expected_timeout_ms: int,
) -> None:
    """Use normal tile motion and accelerate initial or non-adjacent moves."""
    engine = make_mock_engine()
    engine._stage_move_count = move_count
    engine._config = {"OPM": {"stage_move_speed": 0.05}}
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.getFocusDevice.return_value = "ZStage"
    mmcore.getXYPosition.side_effect = [
        (0.0, 0.0),
        (target_x_um, 0.0),
    ]
    mmcore.getDeviceTimeoutMs.return_value = 5000
    mmcore.hasDeviceTimeout.return_value = False
    event = create_stage_event({"x": target_x_um, "y": 0.0, "z": 25.0})

    with (
        patch.object(engine, "_prepare_xy_for_point_move"),
        patch.object(MDAEngine, "setup_event") as upstream_setup,
        patch.object(
            engine,
            "_apply_stage_move_speeds",
            return_value={
                "x": expected_speed_mm_s,
                "y": expected_speed_mm_s,
            },
        ) as apply_speeds,
    ):
        engine.setup_event(event)

    mmcore.setTimeoutMs.assert_not_called()
    mmcore.setDeviceTimeoutMs.assert_called_once_with("XYStage", expected_timeout_ms)
    mmcore.unsetDeviceTimeout.assert_called_once_with("XYStage")
    apply_speeds.assert_called_once_with(
        {
            "move_speed_x_mm_s": expected_speed_mm_s,
            "move_speed_y_mm_s": expected_speed_mm_s,
        }
    )
    upstream_setup.assert_called_once_with(event)
    mmcore.setXYPosition.assert_not_called()
    assert engine._stage_move_count == move_count + 1


def test_stage_move_timeout_covers_estimated_slow_move_duration() -> None:
    """Do not cap a very long distance-derived move at two minutes."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.getDeviceTimeoutMs.return_value = 5000

    timeout_ms, estimated_s = engine._stage_move_timeout_ms(
        current_x_um=0.0,
        current_y_um=0.0,
        target_x_um=10_000.0,
        target_y_um=0.0,
        speed_x_mm_s=0.05,
        speed_y_mm_s=0.05,
    )

    assert estimated_s == pytest.approx(200.0)
    assert timeout_ms == 202_000


def test_scan_state_cleanup_does_not_conflate_physical_busy() -> None:
    """Stop the ASI scan state machine without polling point-move Busy."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasProperty.return_value = True
    mmcore.getProperty.side_effect = ["Running", "Idle"]

    engine._stop_active_stage_scan()

    mmcore.setProperty.assert_called_once_with("XYStage", "ScanState", "Idle")
    mmcore.deviceBusy.assert_not_called()
    mmcore.waitForDevice.assert_not_called()


def test_xy_timeout_restores_an_existing_device_override() -> None:
    """Preserve a pre-existing XY-specific timeout instead of changing Core."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.hasDeviceTimeout.return_value = True
    mmcore.getDeviceTimeoutMs.return_value = 15_000

    with engine._temporary_xy_stage_timeout(300_000):
        pass

    assert mmcore.setDeviceTimeoutMs.call_args_list == [
        call("XYStage", 300_000),
        call("XYStage", 15_000),
    ]
    mmcore.unsetDeviceTimeout.assert_not_called()
    mmcore.setTimeoutMs.assert_not_called()


def test_failed_initial_move_halts_stage_before_teardown() -> None:
    """Stop and confirm idle before propagating a failed startup move."""
    engine = make_mock_engine()
    engine._config = {"OPM": {"stage_move_speed": 0.05}}
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.getFocusDevice.return_value = "ZStage"
    mmcore.getXYPosition.return_value = (0.0, 0.0)
    mmcore.getDeviceTimeoutMs.return_value = 5000
    mmcore.hasDeviceTimeout.return_value = False
    mmcore.waitForDevice.side_effect = [
        None,
        RuntimeError("stage timeout"),
        None,
    ]
    event = create_stage_event({"x": 1000.0, "y": 0.0, "z": 25.0})

    with (
        patch.object(engine, "_prepare_xy_for_point_move"),
        patch.object(
            MDAEngine,
            "setup_event",
            side_effect=RuntimeError("stage timeout"),
        ),
        patch.object(
            engine,
            "_apply_stage_move_speeds",
            return_value={"x": 0.2, "y": 0.2},
        ),
        pytest.raises(RuntimeError, match="stage timeout"),
    ):
        engine.setup_event(event)

    mmcore.stop.assert_called_once_with("XYStage")
    assert mmcore.setDeviceTimeoutMs.call_args_list == [
        call("XYStage", 120_000),
        call("XYStage", 120_000),
    ]
    assert mmcore.unsetDeviceTimeout.call_args_list == [
        call("XYStage"),
        call("XYStage"),
    ]
    mmcore.setTimeoutMs.assert_not_called()


def test_saved_teardown_uses_4x_speed_for_large_return_then_restores() -> None:
    """Accelerate the return-to-start command and restore normal XY speed."""
    engine = make_mock_engine()
    engine._initial_state = {"xy_position": (1000.0, 0.0)}
    engine._config = {
        "OPM": {"stage_move_speed": 0.05},
        "NIDAQ": {"image_mirror_neutral_v": 0.0},
        "Camera": {"camera_id": "Camera"},
        "Lasers": {"laser_names": []},
    }
    engine.opmDAQ = MagicMock()
    engine.AOMirror = MagicMock()
    engine.AOMirror.output_path = None
    engine._post_teardown = None
    mmcore = engine.mmcore
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.getXYPosition.return_value = (0.0, 0.0)
    mmcore.getDeviceTimeoutMs.return_value = 5000
    mmcore.hasDeviceTimeout.return_value = False
    mmcore.getProperty.return_value = "0.2"
    speed_properties = {
        "MotorSpeedX-S(mm/s)",
        "MotorSpeedY-S(mm/s)",
    }
    mmcore.hasProperty.side_effect = lambda _device, prop: prop in speed_properties
    mmcore.isPropertyReadOnly.return_value = False
    order: list[str] = []

    def _set_property(_device: str, prop: str, value: object) -> None:
        order.append(f"{prop}={value}")

    mmcore.setProperty.side_effect = _set_property
    with (
        patch.object(
            MDAEngine,
            "teardown_sequence",
            side_effect=lambda _sequence: order.append("return"),
        ),
        patch.object(engine, "_prepare_xy_for_point_move"),
    ):
        engine.teardown_sequence(MDASequence())

    fast_x = "MotorSpeedX-S(mm/s)=0.2"
    fast_y = "MotorSpeedY-S(mm/s)=0.2"
    normal_x = "MotorSpeedX-S(mm/s)=0.05"
    normal_y = "MotorSpeedY-S(mm/s)=0.05"
    return_idx = order.index("return")
    assert fast_x in order[:return_idx]
    assert fast_y in order[:return_idx]
    assert normal_x in order[return_idx + 1 :]
    assert normal_y in order[return_idx + 1 :]
    mmcore.setTimeoutMs.assert_not_called()
    mmcore.setDeviceTimeoutMs.assert_called_once_with("XYStage", 120_000)
    mmcore.unsetDeviceTimeout.assert_called_once_with("XYStage")


@pytest.mark.parametrize("save_error", [False, True])
def test_saved_acquisition_teardown_uses_extended_return_timeout(save_error) -> None:
    """Extend the timeout for the upstream return after a saved acquisition."""
    engine = make_mock_engine()
    mmcore = engine.mmcore
    engine._config = {
        "NIDAQ": {"image_mirror_neutral_v": 0.0},
        "Camera": {"camera_id": "Camera"},
        "Lasers": {"laser_names": []},
    }
    engine.opmDAQ = MagicMock()
    engine.AOMirror = MagicMock()
    engine.AOMirror.output_path = None
    if save_error:
        engine.AOMirror.output_path = Path("acquisition")
        engine.AOMirror.save_positions_array.side_effect = OSError("disk unavailable")
    engine._post_teardown = None
    mmcore.hasProperty.return_value = False
    mmcore.getXYStageDevice.return_value = "XYStage"
    mmcore.getDeviceTimeoutMs.return_value = 5000
    mmcore.hasDeviceTimeout.return_value = False

    with (
        patch.object(MDAEngine, "teardown_sequence") as upstream_teardown,
        patch.object(engine, "_prepare_xy_for_point_move"),
        patch.object(engine, "_restore_stage_speeds"),
    ):
        engine.teardown_sequence(MDASequence())

    upstream_teardown.assert_called_once()
    mmcore.clearCircularBuffer.assert_called_once()
    mmcore.setTimeoutMs.assert_not_called()
    mmcore.setDeviceTimeoutMs.assert_called_once_with("XYStage", 5000)
    mmcore.unsetDeviceTimeout.assert_called_once_with("XYStage")


@pytest.mark.parametrize(
    "ao_mode",
    ["none", "once at start"],
)
def test_ao_position_sidecars_are_mode_neutral_and_always_saved(
    ao_mode: str,
    tmp_path: Path,
) -> None:
    """Initialize run-owned slots once, including when the first tile is replayed."""
    mirror = AOMirror(simulate=True, n_modes=4, n_positions=3)
    mirror.output_path = tmp_path / "previous"
    assert mirror.set_modal_coefficients(np.full(4, 0.1))
    engine = make_mock_engine(
        mirror=mirror, config={"acq_config": {"AO": {"ao_mode": ao_mode}}}
    )
    destination = tmp_path / "acquisition"
    event = create_ao_mirror_update_event(
        mirror_coeffs=mirror.current_coeffs
    ).model_copy(
        update={
            "metadata": {
                ACQUISITION_STATE_METADATA_KEY: {
                    "position_count": 2,
                    "output_directory": str(destination),
                }
            }
        }
    )
    engine._save_ao_position_arrays()
    assert not mirror.output_path.exists()
    engine.setup_event(event)
    expected = mirror.current_coeffs if ao_mode == "none" else np.zeros(4)
    np.testing.assert_array_equal(
        mirror.positions_modal_array, np.tile(expected, (2, 1))
    )
    mirror.update_positions_array(1)
    retained = mirror.positions_modal_array.copy()
    engine.setup_event(event)
    np.testing.assert_array_equal(mirror.positions_modal_array, retained)
    engine._save_ao_position_arrays()
    np.testing.assert_array_equal(
        json.loads((destination / "ao_position_mode_amplitude.json").read_text()),
        retained,
    )
    assert (destination / "ao_position_voltage.json").is_file()
    assert not mirror.output_path.exists()


@pytest.mark.parametrize("representation", ["modal", "voltage"])
@pytest.mark.parametrize("valid", [True, False])
def test_mirror_update_event_applies_or_rejects_real_correction(representation, valid):
    mirror = AOMirror(simulate=True, n_modes=4)
    assert mirror.set_modal_coefficients(np.full(4, 0.2))
    before = mirror.current_voltage.copy()
    engine = make_mock_engine(mirror=mirror)
    if representation == "modal":
        values = np.full(4, 0.5 if valid else 1000)
        event = create_ao_mirror_update_event(mirror_coeffs=values)
    else:
        values = np.full(mirror.n_actuators, 0.3 if valid else 1.1)
        event = create_ao_mirror_update_event(mirror_positions=values)

    if valid:
        assert not tuple(engine.exec_event(event))
        if representation == "modal":
            np.testing.assert_array_equal(mirror.current_coeffs, values)
            assert not np.array_equal(mirror.current_voltage, before)
        else:
            np.testing.assert_allclose(mirror.current_voltage, values)
    else:
        with pytest.raises(RuntimeError, match="Could not apply the acquisition AO"):
            engine.exec_event(event)
        np.testing.assert_array_equal(mirror.current_voltage, before)


def test_daq_exposure_validation_uses_only_enabled_channels() -> None:
    """Validate DAQ exposure arrays before any camera or laser operation."""
    payload = {
        "DAQ": {"channel_states": [True, False, True]},
        "Camera": {"exposure_channels": [5.0, 0.0, 5.0]},
    }
    assert OPMEngineV2._active_daq_exposures(payload) == [5.0, 5.0]

    payload["Camera"]["exposure_channels"] = [20.0, 0.0, 5.0]
    with pytest.raises(ValueError, match="Interleaved acquisition requires equal"):
        OPMEngineV2._active_daq_exposures(payload)

    payload["DAQ"]["channel_states"] = [False, False, False]
    with pytest.raises(ValueError, match="no active acquisition channels"):
        OPMEngineV2._active_daq_exposures(payload)

    payload["DAQ"]["channel_states"] = [True, False, False]
    payload["Camera"]["exposure_channels"] = [0.0, 4.0, 4.0]
    with pytest.raises(ValueError, match="greater than 0 ms"):
        OPMEngineV2._active_daq_exposures(payload)

    payload["Camera"]["exposure_channels"] = [4.0]
    with pytest.raises(ValueError, match="equal lengths"):
        OPMEngineV2._active_daq_exposures(payload)


def test_mirror_move_programs_a_fresh_daq_without_planning_side_effects(physical_daq):
    daq, _driver = physical_daq
    engine = make_mock_engine()
    engine.opmDAQ = daq
    states = [False, True, False, True, False]
    engine.setup_event(create_daq_move_event(0.15, states))
    assert daq.channel_states == states
    assert daq.scan_type == "2d"
    assert daq.programmed() and not daq.running()
    np.testing.assert_allclose(daq.analog_waveform[0], [0.15, 0])
    np.testing.assert_array_equal(np.flatnonzero(daq.digital_waveform[0]), [1])
    np.testing.assert_array_equal(np.flatnonzero(daq.digital_waveform[2]), [3])
