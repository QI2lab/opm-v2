"""Inject communication, cancellation, and terminal failures without hardware."""

import json
from dataclasses import replace
from threading import Event, Thread
from time import monotonic, sleep

import pytest
from tests._fixtures import workspace_tmp_path as workspace_tmp_path

from opm_v2.hardware.elveflow_sdk import (
    ElveflowConfig,
    ElveflowConnectionError,
    ElveflowError,
    SimulatedSession,
    _sample,
)
from opm_v2.hardware.elveflow_supervisor import ElveflowSupervisor
from opm_v2.hardware.elveflow_unicore import ElveflowOB1


def eventually(predicate, timeout=3):
    deadline = monotonic() + timeout
    while not predicate():
        assert monotonic() < deadline, "Recovery did not reach the expected state"
        sleep(0.005)


class Client:
    def __init__(self, config, calls, index):
        self.config, self.calls, self.index = config, calls, index
        self.session = SimulatedSession(config)
        self.session.initialize()
        self.initial_snapshot = _sample(self.session, config, "")
        self.failure = None
        self.after_apply = False
        self.worker_pid = index + 100
        self.closed = False
        calls.append((index, "initialize", "Off"))

    def request(self, operation, value=None):
        self.calls.append((self.index, operation, value))
        failure, self.failure = self.failure, None
        if failure and not self.after_apply:
            raise failure
        if operation == "flow":
            self.session.set_flow(value)
        elif operation == "gains":
            self.session.set_gains(*value)
        elif operation == "stop":
            self.session.stop()
        elif operation != "snapshot":
            raise ElveflowError(f"Unknown operation: {operation}")
        if failure:
            raise failure
        return _sample(self.session, self.config, "")

    def close(self):
        self.calls.append((self.index, "close", None))
        self.session.close()
        self.closed = True

    def abort(self):
        self.closed = True


class Factory:
    def __init__(self):
        self.clients, self.calls, self.configs = [], [], []
        self.fail_reconnections = False
        self.entered, self.release = Event(), Event()
        self.release.set()

    def __call__(self, config, **_kwargs):
        self.configs.append(config)
        if self.clients:
            self.entered.set()
            assert self.release.wait(3)
            if self.fail_reconnections:
                raise ElveflowConnectionError("Simulated missing controller")
        client = Client(config, self.calls, len(self.clients))
        self.clients.append(client)
        return client


@pytest.fixture
def rig():
    factory = Factory()
    config = ElveflowConfig(
        heartbeat_interval_s=10,
        recovery_backoff_s=0.04,
        recovery_max_backoff_s=0.05,
        recovery_attempts=2,
        recovery_timeout_s=2,
    )
    supervisor = ElveflowSupervisor(config, client_factory=factory)
    yield supervisor, factory
    factory.release.set()
    supervisor.close()


def test_uncertain_command_reconnects_at_zero_then_restores_exact_target(rig):
    device, factory = rig
    old = factory.clients[0]
    old.failure = ElveflowConnectionError("Flow acknowledgement timed out")
    old.after_apply = True  # The controller may have applied an unacknowledged command.
    result = device.request("flow", 50.25)
    assert old.closed
    assert result["mode"] == "Flow" and result["flow_target_ul_min"] == 50.25
    assert result["recovery_count"] == 1 and result["recovery_pause_s"] >= 0.01
    replacement = [call for call in factory.calls if call[0] == 1]
    assert replacement == [(1, "initialize", "Off"), (1, "flow", 50.25)]
    assert factory.configs[-1].gain_p == factory.configs[-1].gain_i == 0.01


def test_flow_target_and_updated_gains_survive_reconnect(rig):
    device, factory = rig
    device.request("gains", (0.02, 0.03))
    device.request("flow", 50.25)
    factory.clients[0].failure = ElveflowConnectionError("Lost connection")
    result = device.check()
    assert result["mode"] == "Flow" and result["flow_target_ul_min"] == 50.25
    assert factory.configs[-1].gain_p == 0.02
    assert factory.configs[-1].gain_i == 0.03


def test_reconnected_session_must_be_off_before_restoring_flow(rig):
    device, factory = rig
    device.request("flow", 50)
    original_factory = device._factory

    def start_with_unexpected_output(config, **kwargs):
        client = original_factory(config, **kwargs)
        client.session.set_flow(1)
        client.initial_snapshot = _sample(client.session, config, "")
        return client

    device._factory = start_with_unexpected_output
    factory.clients[0].failure = ElveflowConnectionError("Lost connection")
    with pytest.raises(ElveflowError, match="did not initialize off"):
        device.check()
    assert (1, "flow", 50) not in factory.calls
    assert factory.clients[-1].session.mode == "Off"
    assert device.snapshot()["connection_state"] == "Fault"
    assert device.snapshot()["recovery_count"] == 0


def test_idle_recovery_does_not_start_output_or_pause_incubation(rig):
    device, factory = rig
    factory.clients[0].failure = ElveflowConnectionError("Idle timeout")
    result = device.check()
    assert result["mode"] == "Off" and result["recovery_count"] == 1
    assert result["recovery_pause_s"] == 0
    assert not any(call[1] == "flow" for call in factory.calls)


def test_stop_during_reinitialization_revokes_pending_resume(rig):
    device, factory = rig
    device.request("flow", 50)
    factory.release.clear()
    factory.clients[0].failure = ElveflowConnectionError("Timeout")
    errors = []

    def request(operation):
        try:
            device.request(operation)
        except Exception as error:
            errors.append(error)

    recovery = Thread(target=request, args=("snapshot",))
    recovery.start()
    assert factory.entered.wait(2)
    stop = Thread(target=request, args=("stop",))
    stop.start()
    eventually(lambda: device._desired_flow == 0)
    factory.release.set()
    recovery.join(2)
    stop.join(2)
    assert not errors and not recovery.is_alive() and not stop.is_alive()
    assert device.snapshot()["mode"] == "Off"
    assert (1, "flow", 50) not in factory.calls


def test_stop_during_resume_requires_compensating_zero_before_ready(rig):
    device, factory = rig
    device.request("flow", 50)
    original_factory = device._factory
    entered, release = Event(), Event()

    def factory_with_slow_resume(config, **kwargs):
        client = original_factory(config, **kwargs)
        original_request = client.request

        def request(operation, value=None):
            if operation == "flow":
                entered.set()
                assert release.wait(2)
            return original_request(operation, value)

        client.request = request
        return client

    device._factory = factory_with_slow_resume
    factory.clients[-1].failure = ElveflowConnectionError("Another timeout")
    recovery = Thread(target=device.check)
    recovery.start()
    assert entered.wait(2)
    stop = Thread(target=device.request, args=("stop",))
    stop.start()
    eventually(lambda: device._desired_flow == 0)
    release.set()
    recovery.join(2)
    stop.join(2)
    assert device.snapshot()["mode"] == "Off"
    last_commands = [call[1] for call in factory.calls if call[0] == 1]
    assert last_commands[:3] == ["initialize", "flow", "stop"]


def test_retry_budget_exhaustion_latches_and_never_restarts(rig):
    device, factory = rig
    device.request("flow", 50)
    factory.fail_reconnections = True
    factory.clients[0].failure = ElveflowConnectionError("Timeout")
    with pytest.raises(ElveflowError, match="Recovery exhausted"):
        device.check()
    status = device.snapshot()
    assert status["connection_state"] == "Fault"
    assert status["recovery_attempt"] == 2 and len(factory.configs) == 3
    assert status["output_state"] == "Unknown"
    with pytest.raises(ElveflowError):
        device.request("flow", 50)
    assert device._desired_flow == 0


def test_repeated_short_recoveries_open_circuit(rig):
    device, factory = rig
    device.config = replace(device.config, recovery_incident_limit=2)
    for _ in range(2):
        factory.clients[-1].failure = ElveflowConnectionError("Repeated timeout")
        device.check()
    factory.clients[-1].failure = ElveflowConnectionError("Repeated timeout")
    with pytest.raises(ElveflowError, match="repeated-failure"):
        device.check()
    assert len(factory.clients) == 3 and device.snapshot()["recovery_count"] == 2


def test_terminal_fault_is_stopped_and_not_reconnected(rig):
    device, factory = rig
    device.request("flow", 50)
    factory.clients[0].failure = ElveflowError("Software stop threshold exceeded")
    with pytest.raises(ElveflowError, match="threshold"):
        device.check()
    assert len(factory.clients) == 1
    assert device.snapshot()["connection_state"] == "Fault"
    assert factory.clients[0].session.mode == "Off"
    device.request("stop")
    with pytest.raises(ElveflowError):
        device.request("flow", 50)


def test_heartbeat_recovers_without_gui_polling(workspace_tmp_path):
    factory = Factory()
    config = ElveflowConfig(
        heartbeat_interval_s=0.01,
        recovery_backoff_s=0.01,
        event_log_path=str(workspace_tmp_path / "events.jsonl"),
    )
    device = ElveflowSupervisor(config, client_factory=factory)
    try:
        factory.clients[0].failure = ElveflowConnectionError("Idle timeout")
        eventually(lambda: len(factory.clients) == 2)
        eventually(lambda: device.snapshot()["connection_state"] == "Ready")
        eventually(
            lambda: (
                '"event": "recovered"'
                in (workspace_tmp_path / "events.jsonl").read_text()
            )
        )
        records = [
            json.loads(line)
            for line in (workspace_tmp_path / "events.jsonl").read_text().splitlines()
        ]
        assert [row["event"] for row in records].index("reconnected_at_zero") < [
            row["event"] for row in records
        ].index("recovered")
        assert records[-1]["resumed"] is False
    finally:
        device.close()


def test_shutdown_during_recovery_never_resumes(rig):
    device, factory = rig
    device.request("flow", 50)
    factory.release.clear()
    factory.clients[0].failure = ElveflowConnectionError("Timeout")
    errors = []

    def recover():
        try:
            device.check()
        except ElveflowError as error:
            errors.append(error)

    recovery = Thread(target=recover)
    recovery.start()
    assert factory.entered.wait(2)
    close = Thread(target=device.close)
    close.start()
    eventually(device._closing.is_set)
    factory.release.set()
    recovery.join(2)
    close.join(2)
    assert not recovery.is_alive() and not close.is_alive()
    assert errors and device.snapshot()["connection_state"] == "Disconnected"
    assert (1, "flow", 50) not in factory.calls
    assert all(client.closed for client in factory.clients)


def test_disabled_automatic_recovery_stays_faulted(rig):
    device, factory = rig
    device.config = replace(device.config, auto_reconnect=False)
    factory.clients[0].failure = ElveflowConnectionError("Timeout")
    with pytest.raises(ElveflowError, match="disabled"):
        device.check()
    assert len(factory.clients) == 1
    assert device.snapshot()["connection_state"] == "Fault"


def test_mda_cancel_flag_revokes_resume_without_accessing_the_device_lock(rig):
    device, factory = rig
    cancelled = Event()
    device._stop_requested = cancelled.is_set
    device.request("flow", 50)
    factory.release.clear()
    factory.clients[0].failure = ElveflowConnectionError("Timeout in property setter")
    recovery = Thread(target=device.check)
    recovery.start()
    assert factory.entered.wait(2)
    cancelled.set()
    factory.release.set()
    recovery.join(2)
    assert not recovery.is_alive() and device.snapshot()["mode"] == "Off"
    assert (1, "flow", 50) not in factory.calls


def test_unconfirmed_shutdown_reports_unknown_output(rig, monkeypatch):
    supervisor, factory = rig

    def fail():
        raise ElveflowConnectionError("Stop acknowledgement timed out")

    monkeypatch.setattr(factory.clients[0], "close", fail)
    device = ElveflowOB1()
    device._client = supervisor
    with pytest.raises(ElveflowConnectionError):
        device.shutdown()
    status = device.status_snapshot()
    assert status["connection_state"] == "Fault"
    assert status["output_state"] == "Unknown"
    assert "Shutdown unconfirmed" in status["fault"]


def test_cancelled_request_does_not_become_a_false_offline_fault(rig):
    supervisor, _factory = rig
    supervisor._stop_requested = lambda: True
    device = ElveflowOB1()
    device._client = supervisor
    with pytest.raises(ElveflowError, match="cancelled"):
        device._set_flow(50)
    device.shutdown()
    status = device.status_snapshot()
    assert status["connection_state"] == "Disconnected" and status["mode"] == "Off"
    assert status["fault"] == "" and status["last_failure"] == ""


def test_offline_status_retains_unpolled_recovery_diagnostics(rig):
    supervisor, factory = rig
    device = ElveflowOB1()
    device._client = supervisor
    supervisor.request("flow", 50)
    factory.clients[0].failure = ElveflowConnectionError("Unpolled timeout")
    supervisor.check()
    device.shutdown()
    status = device.status_snapshot()
    assert status["recovery_count"] == 1 and status["worker_generation"] == 2
    assert status["flow_target_ul_min"] == 0 and status["mode"] == "Off"
    assert "Unpolled timeout" in status["last_failure"]
    status["mode"] = "modified by reader"
    assert device.status_snapshot()["mode"] == "Off"


def test_initialization_failure_remains_visible_without_a_supervisor(monkeypatch):
    from opm_v2.hardware import elveflow_unicore

    def fail(*_args, **_kwargs):
        raise ElveflowError("Invalid SDK installation")

    monkeypatch.setattr(elveflow_unicore, "ElveflowSupervisor", fail)
    device = ElveflowOB1()
    with pytest.raises(ElveflowError, match="Invalid SDK installation"):
        device.initialize()
    assert device.status_snapshot()["connection_state"] == "Fault"
    assert device.status_snapshot()["output_state"] == "Unknown"
    assert device.status_snapshot()["fault"] == "Invalid SDK installation"
