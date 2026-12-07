"""Run the physical NI task-programming paths against a device-boundary fake."""

import importlib
from unittest.mock import call

import numpy as np
import pytest
from tests._hardware_mocks import DAQDriver

from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ


@pytest.fixture
def physical_daq(monkeypatch):
    module = importlib.import_module("opm_v2.hardware.OPMNIDAQ")
    driver = DAQDriver()
    monkeypatch.setattr(module, "daqmx", driver)
    daq = OPMNIDAQ(simulate=False)
    yield daq, driver
    driver.failure = None
    daq.reset()
    daq.simulate = True


@pytest.mark.parametrize("mode", ["2d", "projection", "mirror", "stage"])
@pytest.mark.parametrize("simultaneous", [False, True])
def test_physical_task_programming_preserves_waveforms_and_timing(
    physical_daq, mode, simultaneous
):
    daq, driver = physical_daq
    daq.set_acquisition_params(
        scan_type=mode,
        channel_states=[False, True, False, True, False],
        exposure_ms=10,
        image_mirror_range_um=4,
        image_mirror_step_um=1,
        simultaneous=simultaneous,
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
    daq.program_daq_waveforms()
    assert not daq.programmed()
    assert daq._task_di is None and daq._task_do is None and daq._task_ao is None
    assert all(task.cleared for task in driver.tasks)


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
    daq.start_waveform_playback()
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
