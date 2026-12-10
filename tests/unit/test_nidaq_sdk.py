"""Run the physical NI task-programming paths against a device-boundary fake."""

from itertools import combinations
from unittest.mock import call

import numpy as np
import pytest


@pytest.mark.parametrize("mode", ["2d", "projection", "mirror", "stage"])
@pytest.mark.parametrize(
    "active,simultaneous",
    [
        pytest.param(channels, False, id="interleaved-" + "".join(map(str, channels)))
        for count in range(1, 6)
        for channels in combinations(range(5), count)
    ]
    + [
        pytest.param(pair, True, id="simultaneous-" + "".join(map(str, pair)))
        for pair in ((1, 3), (2, 3), (1, 2))
    ],
)
@pytest.mark.parametrize("blanking", [False, True])
def test_physical_task_programming_preserves_waveforms_and_timing(
    physical_daq, mode, active, simultaneous, blanking
):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type=mode,
        channel_states=[index in active for index in range(5)],
        exposure_ms=10,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
        simultaneous=simultaneous,
        laser_blanking=blanking,
    )
    daq.generate_waveforms()
    digital = daq.digital_waveform.copy()
    analog = daq.analog_waveform.copy()
    daq.program_daq_waveforms()
    assert daq.programmed()
    tasks = {task.name: task for task in driver.tasks}
    np.testing.assert_array_equal(tasks["TaskDO"].writes[-1][1], digital)
    for name, channel_names in (
        ("TaskInitAO", ("initialize_ao0", "initialize_ao1")),
        ("TaskAO", ("AO_ImageScanning", "AO_ProjectionScanning")),
    ):
        assert tasks[name].CreateAOVoltageChan.call_args_list == [
            call(address, label, -limit, limit, driver.DAQmx_Val_Volts, None)
            for address, label, limit in zip(
                daq._address_ao_mirrors, channel_names, (6.0, 1.0), strict=True
            )
        ]
    np.testing.assert_array_equal(tasks["TaskInitAO"].writes[0][1][0], analog[0])
    if mode in {"projection", "mirror"}:
        np.testing.assert_array_equal(tasks["TaskAO"].writes[-1][1], analog)
    if mode == "projection":
        tasks["TaskAO"].SetStartTrigRetriggerable.assert_called_once_with(True)
        assert tasks["TaskAO"].CfgSampClkTiming.call_args.args[0] == ""
    elif mode == "mirror":
        assert (
            tasks["TaskAO"].CfgSampClkTiming.call_args.args[0]
            == daq._channel_di_change_trigger
        )
    else:
        tasks["TaskAO"].CfgSampClkTiming.assert_not_called()
    daq.start_waveform_playback()
    assert daq.running()
    assert all(tasks[name].running for name in ("TaskDI", "TaskDO", "TaskAO"))
    channels = [list(active)] if simultaneous else [[index] for index in active]
    n_planes = 4 if mode == "mirror" else 1
    assert digital.shape == (2 * n_planes * len(channels), 8)
    # Clock two complete cycles, including the last-to-first plane transition.
    for plane_index in range(2 * n_planes):
        plane = plane_index % n_planes
        for lines in channels:
            frame = driver.expose(10)
            assert list(np.flatnonzero(frame.rising)) == (
                lines if blanking else list(active)
            )
            assert list(np.flatnonzero(frame.falling)) == (
                [] if blanking else list(active)
            )
            if mode == "mirror":
                assert frame.galvos[0, 0] == pytest.approx(
                    (plane - 1.5) * daq.image_mirror_calibration
                )
                assert frame.galvos[0, 1] == 0
            elif mode == "projection":
                np.testing.assert_allclose(
                    frame.galvos[[0, -1], 0],
                    np.array([-2, 2]) * daq.image_mirror_calibration,
                )
                np.testing.assert_allclose(
                    frame.galvos[[0, -1], 1],
                    np.array([2, -2]) * daq.projection_mirror_calibration,
                )
                np.testing.assert_array_equal(frame.galvos_after, frame.galvos[0])
            else:
                np.testing.assert_array_equal(frame.galvos, [[0, 0]])
    assert driver.camera_edges == 4 * n_planes * len(channels)
    daq.stop_waveform_playback()
    assert not daq.running()
    assert all(not task.running for task in tasks.values())
    daq.clear_tasks()
    assert not daq.programmed()
    assert all(tasks[name].cleared for name in ("TaskDI", "TaskDO", "TaskAO"))
    daq.reset()
    driver.DAQmxResetDevice.assert_called_with(daq._dev_name)
    resets = {task.name: task for task in driver.tasks}
    assert not resets["ResetDO"].writes[-1][1].any()
    assert resets["ResetDO"].writes[-1][1].shape == (1, 8)
    np.testing.assert_allclose(
        resets["ResetAO"].writes[-1][1][0], daq._ao_neutral_positions
    )
    assert resets["ResetAO"].CreateAOVoltageChan.call_args_list == [
        call(address, f"reset_ao{index}", -limit, limit, driver.DAQmx_Val_Volts, None)
        for index, (address, limit) in enumerate(
            zip(daq._address_ao_mirrors, (6.0, 1.0), strict=True)
        )
    ]


def test_camera_clock_detects_disconnected_route_and_unarmed_tasks(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type="mirror",
        channel_states=[True] + [False] * 4,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    with pytest.raises(AssertionError, match="not running"):
        driver.expose(daq.exposure_ms)
    daq.start_waveform_playback()
    task = driver.active_task("TaskDO")
    clock = task.CfgSampClkTiming.call_args.args
    task.CfgSampClkTiming("wrong-clock", *clock[1:])
    with pytest.raises(AssertionError):
        driver.expose(daq.exposure_ms)


def test_reset_outputs_disables_lasers_before_returning_galvos(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type="mirror",
        channel_states=[True, False, False, False, False],
        laser_blanking=False,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
    )
    daq.prepare_waveforms()
    daq.start_waveform_playback()
    driver.expose(daq.exposure_ms)
    assert driver.digital.any()
    assert np.any(driver.galvos != daq._ao_neutral_positions)
    daq.reset_outputs()
    assert not daq.running() and not daq.programmed()
    assert all(task.cleared for task in driver.tasks)
    assert not driver.digital.any()
    np.testing.assert_array_equal(driver.galvos, daq._ao_neutral_positions)
    assert driver.commands.index(("ResetDO", "WriteDigitalLines")) < (
        driver.commands.index(("ResetAO", "WriteAnalogF64"))
    )


def test_failed_programming_releases_partial_tasks(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type="projection",
        channel_states=[True] + [False] * 4,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
    )
    daq.generate_waveforms()
    driver.failure = ("TaskDO", "WriteDigitalLines")
    with pytest.raises(RuntimeError, match="Could not program DAQ waveforms") as error:
        daq.program_daq_waveforms()
    assert isinstance(error.value.__cause__, driver.DAQmxFunctions.InvalidTaskError)
    assert not daq.programmed()
    assert daq._task_di is None and daq._task_do is None and daq._task_ao is None
    assert all(task.cleared for task in driver.tasks)
    with pytest.raises(RuntimeError, match="must be programmed"):
        daq.start_waveform_playback()
    assert not daq.running()


def test_reset_invalidates_tasks_and_routing_waits_for_device(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(scan_type="stage", channel_states=[True] + [False] * 4)
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    old_tasks = [driver.active_task(f"Task{name}") for name in ("DI", "DO", "AO")]
    driver.hold_reset = True
    daq.reset()
    assert driver.reset_in_progress
    assert not daq.programmed() and not daq.running()
    assert all(task.cleared and not task.running for task in old_tasks)
    with pytest.raises(driver.DAQmxFunctions.InvalidTaskError, match="cleared task"):
        old_tasks[0].StartTask()
    daq.generate_waveforms()
    with pytest.raises(RuntimeError, match="Could not program DAQ waveforms"):
        daq.program_daq_waveforms()
    assert driver.task_attempts[-1] == "TaskDI"
    assert not daq.programmed()
    driver.reset_in_progress = False
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    assert daq.running() and daq.programmed()
    assert driver.expose(daq.exposure_ms).rising[0]


def test_digital_reset_recovers_after_failed_sdk_write(physical_daq):
    daq, driver = physical_daq
    driver.digital[:] = 1
    driver.failure = ("ResetDO", "WriteDigitalLines")
    daq.reset_do_channels()
    assert driver.digital.all()
    assert not daq.programmed() and not daq.running()
    driver.failure = None
    daq.reset_do_channels()
    assert not driver.digital.any()


def test_failed_start_stops_tasks_already_started(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type="projection",
        channel_states=[True] + [False] * 4,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    driver.failure = ("TaskAO", "StartTask")
    with pytest.raises(
        RuntimeError, match="Could not start DAQ waveform playback"
    ) as error:
        daq.start_waveform_playback()
    assert isinstance(error.value.__cause__, driver.DAQmxFunctions.InvalidTaskError)
    assert not daq.running()
    assert all(not task.running for task in driver.tasks)


def test_invalid_task_does_not_prevent_remaining_tasks_being_cleared(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type="mirror",
        channel_states=[True] + [False] * 4,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    driver.failure = ("TaskDI", "ClearTask")
    daq.clear_tasks()
    assert daq._task_di is None and daq._task_do is None and daq._task_ao is None
    tasks = {task.name: task for task in driver.tasks}
    assert tasks["TaskDO"].cleared and tasks["TaskAO"].cleared


def test_stop_failure_still_stops_remaining_tasks(physical_daq):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type="2d",
        channel_states=[True] + [False] * 4,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
    )
    daq.generate_waveforms()
    daq.program_daq_waveforms()
    daq.start_waveform_playback()
    driver.failure = ("TaskDI", "StopTask")
    daq.stop_waveform_playback()
    tasks = {task.name: task for task in driver.tasks}
    assert not tasks["TaskDO"].running and not tasks["TaskAO"].running
    assert not daq.running() and not daq.programmed()
