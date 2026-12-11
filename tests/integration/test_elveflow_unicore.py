"""Exercise a real UniMMCore with the isolated simulated Elveflow device."""

from argparse import Namespace
from threading import Thread
from time import monotonic, sleep

import pytest
from pymmcore_plus.experimental.unicore import UniMMCore
from pymmcore_plus.mda import MDAEngine
from scripts import monitor_elveflow
from tests._fixtures import workspace_tmp_path as workspace_tmp_path
from useq import CustomAction, MDAEvent

from opm_v2.hardware import elveflow_sdk
from opm_v2.hardware.elveflow_app import load_elveflow
from opm_v2.hardware.elveflow_sdk import ElveflowClient, ElveflowConfig
from opm_v2.hardware.elveflow_supervisor import ElveflowSupervisor
from opm_v2.hardware.elveflow_unicore import ElveflowOB1


def eventually(predicate, timeout=8):
    deadline = monotonic() + timeout
    while not predicate():
        assert monotonic() < deadline, "Adapter failed to recover"
        sleep(0.01)


@pytest.fixture
def device():
    return ElveflowOB1(
        ElveflowConfig(
            heartbeat_interval_s=0.02,
            recovery_backoff_s=0.03,
            recovery_max_backoff_s=0.05,
        )
    )


@pytest.fixture
def core(device):
    core = UniMMCore()
    device.stop_requested = lambda: core.mda.status.cancel_requested
    core.loadDevice("BenchCamera", "DemoCamera", "DCam")
    core.initializeDevice("BenchCamera")
    core.setCameraDevice("BenchCamera")
    core.loadPyDevice("Elveflow", device)
    core.initializeDevice("Elveflow")
    assert core.getProperty("Elveflow", "ConnectionState") == "Ready"
    yield core
    core.unloadAllDevices()


def test_units_and_fractional_targets_are_exposed_through_core(core):
    assert core.getProperty("Elveflow", "FlowUnits") == "uL/min"
    assert float(core.getProperty("Elveflow", "SensorFullScaleULMin")) == 5000
    core.setProperty("Elveflow", "FlowRateSetpoint0", 50.25)
    assert float(core.getProperty("Elveflow", "FlowRateSetpoint0")) == 50.25
    assert core.getProperty("Elveflow", "ControlMode0") == "Flow"
    core.setProperty("Elveflow", "PressureSetpoint0", 0)
    assert core.getProperty("Elveflow", "ControlMode0") == "Off"
    assert float(core.getProperty("Elveflow", "LastSDKReadAgeMs")) >= 0


def test_standalone_adapter_rejects_pressure_control_and_retains_zero_stop(core):
    core.setProperty("Elveflow", "FlowRateSetpoint0", 50)
    with pytest.raises((ValueError, RuntimeError)):
        core.setProperty("Elveflow", "PressureSetpoint0", 1)
    assert core.getProperty("Elveflow", "ControlMode0") == "Flow"
    assert float(core.getProperty("Elveflow", "FlowRateSetpoint0")) == 50
    core.setProperty("Elveflow", "PressureSetpoint0", 0)
    assert core.getProperty("Elveflow", "ControlMode0") == "Off"


def test_app_loader_cleans_up_a_failed_initialization(monkeypatch):
    from opm_v2.hardware.elveflow_sdk import ElveflowError

    def fail(_device):
        raise ElveflowError("Injected SDK startup failure")

    monkeypatch.setattr(ElveflowOB1, "initialize", fail)
    core = UniMMCore()
    try:
        with pytest.raises(ElveflowError):
            load_elveflow(
                core,
                {"Fluidics": {"elveflow": {"backend": "Simulator"}}},
                stop_requested=lambda: False,
                fault_callback=lambda _reason: None,
            )
        assert "Elveflow" not in core.getLoadedDevices()
    finally:
        core.unloadAllDevices()


def test_app_shutdown_releases_sdk_worker_and_preserves_supplied_native_devices(
    mock_app,
    opm_config_factory,
):
    controller, _ = mock_app(opm_config_factory(mode="projection"))
    core, pump = controller.mmc, controller.elveflow_device
    worker = pump._client._client._process
    camera = core.getCameraDevice()
    controller.shutdown()
    assert not worker.is_alive()
    assert pump.status_snapshot()["connection_state"] == "Disconnected"
    assert "Elveflow" not in core.getLoadedDevices()
    assert camera in core.getLoadedDevices()


def test_native_configuration_reload_recreates_the_app_pump(
    mock_app,
    opm_config_factory,
    qtbot,
):
    controller, _ = mock_app(opm_config_factory(mode="projection"))
    pump = controller.elveflow_device
    worker = pump._client._client._process
    controller.mmc.loadSystemConfiguration()
    qtbot.waitUntil(lambda: controller.elveflow_device is not pump, timeout=5000)
    assert not worker.is_alive()
    assert controller.elveflow_device.status_snapshot()["connection_state"] == "Ready"
    assert controller.elveflow_device.status_snapshot()["mode"] == "Off"


def test_native_mda_property_events_start_and_stop_flow(core):
    core.register_mda_engine(
        MDAEngine(core, use_hardware_sequencing=False, restore_initial_state=False)
    )
    seen = []

    def events():
        yield MDAEvent(
            action=CustomAction(name="start"),
            properties=[("Elveflow", "FlowRateSetpoint0", 50)],
        )
        seen.append(core.getProperty("Elveflow", "ControlMode0"))
        yield MDAEvent(
            action=CustomAction(name="stop"),
            properties=[("Elveflow", "PressureSetpoint0", 0)],
        )

    core.run_mda(events(), block=True)
    assert "Flow" in seen
    assert core.getProperty("Elveflow", "ControlMode0") == "Off"


def test_gain_change_while_flowing_stops_and_latches_fault(core):
    core.setProperty("Elveflow", "FlowRateSetpoint0", 50)
    with pytest.raises(RuntimeError):
        core.setProperty("Elveflow", "PIGainP0", 0.1)
    assert core.getProperty("Elveflow", "ControlMode0") == "Fault"
    core.setProperty("Elveflow", "PressureSetpoint0", 0)
    with pytest.raises(RuntimeError):
        core.setProperty("Elveflow", "FlowRateSetpoint0", 50)


def test_background_read_failure_latches_once_and_stops_without_recovery():
    faults = []
    device = ElveflowOB1(
        ElveflowConfig(
            pressure_limit_mbar=2.5, heartbeat_interval_s=0.02, poll_interval_s=0.02
        ),
        fault_callback=faults.append,
    )
    core = UniMMCore()
    try:
        core.loadPyDevice("Elveflow", device)
        core.initializeDevice("Elveflow")
        assert core.getProperty("Elveflow", "ConnectionState") == "Ready"
        core.setProperty("Elveflow", "FlowRateSetpoint0", 50)
        eventually(lambda: device.status_snapshot()["connection_state"] == "Fault")
        eventually(lambda: device.status_snapshot()["output_state"] == "Off")
        status = device.status_snapshot()
        assert status["recovery_count"] == 0 and status["worker_generation"] == 1
        assert status["flow_target_ul_min"] == 0
        assert len(faults) == 1 and "threshold exceeded" in faults[0]
    finally:
        core.unloadAllDevices()


@pytest.mark.parametrize("active", [False, True])
def test_worker_exit_is_recovered_without_gui_polling(core, device, active):
    if active:
        core.setProperty("Elveflow", "FlowRateSetpoint0", 50.25)
    old = device._client._client
    old._process.terminate()  # Only this test's simulated SDK worker.
    old._process.join(2)
    eventually(lambda: device.status_snapshot()["recovery_count"] == 1)
    status = device.status_snapshot()
    assert status["connection_state"] == "Ready"
    assert status["worker_pid"] != old.worker_pid
    assert status["worker_generation"] == 2
    assert status["flow_target_ul_min"] == (50.25 if active else 0)
    assert (status["recovery_pause_s"] > 0) is active
    core.setProperty("Elveflow", "PressureSetpoint0", 0)
    assert core.getProperty("Elveflow", "ControlMode0") == "Off"


def _stalled_snapshot_worker(connection, config):
    """A real child process that accepts commands but drops snapshot replies."""
    session = elveflow_sdk.SimulatedSession(config)
    session.initialize()
    connection.send((0, True, elveflow_sdk._sample(session, config, "")))
    try:
        while True:
            request_id, operation, value = connection.recv()
            if operation == "snapshot":
                continue  # Force a real parent IPC deadline.
            if operation == "shutdown":
                session.close()
                connection.send((request_id, True, None))
                return
            if operation == "flow":
                session.set_flow(value)
            elif operation == "stop":
                session.stop()
            connection.send(
                (request_id, True, elveflow_sdk._sample(session, config, ""))
            )
    finally:
        connection.close()


def test_real_ipc_deadline_replaces_stalled_worker_and_restores_flow(monkeypatch):
    calls = []

    def factory(config, **kwargs):
        calls.append(config)
        if len(calls) == 1:
            with monkeypatch.context() as patch:
                patch.setattr(elveflow_sdk, "_worker", _stalled_snapshot_worker)
                return ElveflowClient(config, **kwargs)
        return ElveflowClient(config, **kwargs)

    config = ElveflowConfig(
        heartbeat_interval_s=10,
        command_timeout_s=0.15,
        zero_timeout_s=0.05,
        recovery_backoff_s=0.01,
    )
    device = ElveflowSupervisor(config, client_factory=factory)
    try:
        device.request("flow", 50)
        result = device.check()
        assert result["mode"] == "Flow" and result["flow_target_ul_min"] == 50
        assert result["recovery_count"] == 1
        assert "deadline exceeded" in result["last_failure"]
        assert result["recovery_pause_s"] >= config.command_timeout_s
    finally:
        device.close()


def test_native_mda_monitor_preserves_remaining_time_after_worker_loss(
    monkeypatch, workspace_tmp_path
):
    devices, threads = [], []

    def factory(config, **kwargs):
        device = ElveflowOB1(config, **kwargs)
        devices.append(device)

        def fail_once():
            eventually(lambda: device.status_snapshot()["mode"] == "Flow")
            worker = device._client._client._process
            worker.terminate()
            worker.join(2)

        thread = Thread(target=fail_once)
        thread.start()
        threads.append(thread)
        return device

    monkeypatch.setattr(monitor_elveflow, "ElveflowOB1", factory)
    args = Namespace(
        output=workspace_tmp_path / "monitor",
        flow_ul_min=50,
        duration_s=0.35,
        interval_s=0.02,
        warmup_s=0.05,
    )
    config = ElveflowConfig(
        heartbeat_interval_s=0.02,
        recovery_backoff_s=0.03,
        recovery_max_backoff_s=0.05,
    )
    result = monitor_elveflow.run_monitor(config, args)
    for thread in threads:
        thread.join(2)
    assert result["errors"] == []
    assert result["recovery_count"] == 1 and result["active_recovery_pause_s"] > 0
    assert result["zero_acknowledged"] and result["shutdown_acknowledged"]
    import csv

    with (args.output / "measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[-1]["phase"] == "flow-stop"
    assert (
        float(rows[-1]["elapsed_s"])
        >= args.warmup_s + args.duration_s + result["active_recovery_pause_s"] - 0.03
    )
    assert devices[0].status_snapshot()["connection_state"] == "Disconnected"
