"""Check SDK units, PI parameters, and pressure/feedback ordering without hardware."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from opm_v2.hardware.elveflow_sdk import (
    SENSOR_FULL_SCALE_UL_MIN,
    ElveflowClient,
    ElveflowConfig,
    ElveflowConnectionError,
    ElveflowError,
    ElveflowSafetyError,
    SDKSession,
    SimulatedSession,
    _sample,
    _stop_after_failure,
    bounded,
)


class Function:
    def __init__(self, sdk, name):
        self.sdk, self.name = sdk, name

    def __call__(self, *args):
        self.sdk.calls.append((self.name, args))
        if self.name == "OB1_Initialization":
            args[-1]._obj.value = 0
        if self.name == "OB1_Get_Data":
            args[-2]._obj.value = self.sdk.pressure
            args[-1]._obj.value = self.sdk.flow
        return self.sdk.failures.get(self.name, 0)


class FakeSDK:
    def __init__(self):
        self.calls, self.failures = [], {}
        self.pressure, self.flow = 0.8, 49.9

    def __getattr__(self, name):
        function = Function(self, name)
        setattr(self, name, function)
        return function


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def session():
    sdk = FakeSDK()
    clock = Clock()
    session = SDKSession(
        ElveflowConfig(), library=sdk, clock=clock, sleeper=clock.sleep
    )
    session.initialize()
    sdk.calls.clear()
    yield session, sdk
    sdk.failures.clear()
    session.close()


def test_50_ul_min_is_not_converted_to_ml_or_sensor_full_scale(session):
    device, sdk = session
    device.set_flow(50.0)
    flow_calls = [args for name, args in sdk.calls if name == "OB1_Set_Sens"]
    assert flow_calls[-1][1:] == (1, 50.0)
    assert 50 / SENSOR_FULL_SCALE_UL_MIN == 0.01
    assert device.read() == (0.8, 49.9)


def test_feedback_enabled_before_setting_sensor_target(session):
    device, sdk = session
    device.set_flow(50)
    calls = [(name, args[-1]) for name, args in sdk.calls]
    enable = calls.index(("PID_Set_Running_Remote", 1))
    target = calls.index(("OB1_Set_Sens", 50.0))
    assert enable < target
    params = [args for name, args in sdk.calls if name == "PID_Set_Params_Remote"]
    assert params[-1][1:] == (1, 1, 0.01, 0.01)


def test_stop_disables_flow_feedback_before_applying_zero_pressure(session):
    device, sdk = session
    device.set_flow(50)
    sdk.calls.clear()
    device.stop()
    assert [name for name, _ in sdk.calls] == [
        "PID_Set_Running_Remote",
        "OB1_Set_Press",
    ]
    assert sdk.calls[0][1][-1] == 0
    assert sdk.calls[1][1][-1] == 0.0
    assert device.mode == "Off" and device.flow_target == 0


@pytest.mark.parametrize("failed_command", ["PID_Set_Running_Remote", "OB1_Set_Press"])
def test_stop_requires_both_command_acknowledgements(session, failed_command):
    device, sdk = session
    device.set_flow(50)
    sdk.calls.clear()
    sdk.failures[failed_command] = 8007
    with pytest.raises(ElveflowError, match="8007"):
        device.stop()
    assert [name for name, _ in sdk.calls] == [
        "PID_Set_Running_Remote",
        "OB1_Set_Press",
    ]
    assert device.mode == "Flow"


@pytest.mark.parametrize("pressure", [-5.01, 7.5, 24.0])
def test_stop_accepts_nonzero_pressure_readback_after_command_acknowledgements(
    session, pressure
):
    device, sdk = session
    device.set_flow(50)
    sdk.pressure = pressure
    sdk.calls.clear()
    try:
        device.stop()
        assert [name for name, _ in sdk.calls] == [
            "PID_Set_Running_Remote",
            "OB1_Set_Press",
        ]
        status = _sample(device, device.config, "")
        assert status["mode"] == "Off" and status["flow_target_ul_min"] == 0
        assert status["pressure_mbar"] == pressure
    finally:
        sdk.pressure = 0.8


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 50000])
def test_invalid_flow_never_reaches_sdk(session, value):
    device, sdk = session
    with pytest.raises(ValueError):
        device.set_flow(value)
    assert sdk.calls == []


def test_live_gains_rejected(session):
    device, _ = session
    device.set_flow(50)
    with pytest.raises(ElveflowError, match="Stop"):
        device.set_gains(0.1, 0.1)


def test_software_pressure_and_flow_guards(session):
    device, sdk = session
    config = replace(device.config, flow_limit_ul_min=250)
    device.set_flow(50)
    sdk.pressure = 101
    with pytest.raises(ElveflowError, match="threshold"):
        _sample(device, config, "")
    sdk.pressure, sdk.flow = 1, 251
    with pytest.raises(ElveflowError, match="threshold"):
        _sample(device, config, "")


def test_simulator_requires_no_sdk_and_stops_from_flow():
    simulator = SimulatedSession(ElveflowConfig())
    simulator.initialize()
    simulator.set_flow(50)
    assert simulator.flow_target == 50
    simulator.stop()
    assert simulator.read() == (0, 0)


def test_nonfinite_gains_and_invalid_deadline_rejected():
    with pytest.raises(ValueError):
        ElveflowConfig(gain_p=float("nan"))
    with pytest.raises(ValueError):
        ElveflowConfig(command_timeout_s=0)
    assert bounded(50, 5000, "Flow") == 50


def test_real_sdk_is_blocked_during_pytest():
    device = SDKSession(ElveflowConfig(backend="SDK"))
    with pytest.raises(ElveflowError, match="forbidden in pytest"):
        device.initialize()


@pytest.mark.parametrize(
    "code,retryable",
    [
        (8007, True),
        (-8030, True),
        (-8033, True),
        (-1073807339, True),
        (-8007, False),
        (-8005, False),
    ],
)
def test_sdk_communication_classification_preserves_error_sign(
    session, code, retryable
):
    device, sdk = session
    sdk.failures["OB1_Get_Data"] = code
    with pytest.raises(ElveflowError) as info:
        device.read()
    assert isinstance(info.value, ElveflowConnectionError) is retryable
    assert str(code) in str(info.value)


def test_missing_configured_usb_port_is_detected_before_reading_sdk_cache(
    session, monkeypatch
):
    from serial.tools import list_ports

    device, sdk = session
    monkeypatch.setattr(
        list_ports, "comports", lambda: [SimpleNamespace(device="COM4")]
    )
    device._real_hardware = True
    try:
        with pytest.raises(ElveflowConnectionError, match="COM3 is absent"):
            device.read()
        assert sdk.calls == []
    finally:
        device._real_hardware = False


def test_late_reply_cannot_acknowledge_a_later_command():
    replies = iter([(1, True, {"target": 5000}), (2, True, {"target": 50})])
    client = ElveflowClient.__new__(ElveflowClient)
    client._connection = SimpleNamespace(
        poll=lambda _timeout: True, recv=lambda: next(replies)
    )
    assert client._receive(2, 1) == {"target": 50}


@pytest.mark.parametrize(
    "failure_type,recoverable",
    [
        (ElveflowConnectionError, True),
        (ElveflowSafetyError, False),
    ],
)
@pytest.mark.parametrize("stop_fails", [False, True])
def test_worker_failure_policy_preserves_stop_diagnostics_and_classification(
    failure_type, recoverable, stop_fails
):
    stop = Mock(
        side_effect=ElveflowConnectionError("zero timed out") if stop_fails else None
    )
    snapshot = {"mode": "Flow", "flow_target_ul_min": 50}
    result = _stop_after_failure(
        SimpleNamespace(stop=stop), snapshot, failure_type("original failure")
    )
    stop.assert_called_once_with()
    assert snapshot["mode"] == "Fault"
    assert snapshot["fault"] == result["message"]
    assert snapshot["recoverable"] is result["recoverable"] is recoverable
    assert result["message"].startswith("original failure")
    assert ("stop unconfirmed: zero timed out" in result["message"]) is stop_fails
