"""Validate CSV compatibility, MVP routing, and pump stop behavior."""

import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from tests._fixtures import workspace_tmp_path as workspace_tmp_path

from opm_v2.hardware.fluidics import FluidicsController, fluidics_settings
from opm_v2.hardware.HamiltonMVP import HamiltonMVP, ValveOperationCancelled
from opm_v2.utils.fluidics_program import FluidicsStep, load_fluidics_program


@pytest.fixture
def pump_core():
    core = MagicMock()
    properties = {
        "FlowRateSetpoint0": 0.0,
        "PressureSetpoint0": 0.0,
        "ConnectionState": "Ready",
        "RecoveryPauseS": 0.0,
        "CheckConnection": 0,
        "LastError": "",
    }
    core.hasProperty.side_effect = lambda _device, prop: prop in properties
    core.isPropertyReadOnly.return_value = False
    core.hasPropertyLimits.return_value = False
    core.getProperty.side_effect = lambda _device, prop: properties[prop]
    core.setProperty.side_effect = lambda _device, prop, value: properties.__setitem__(
        prop, value
    )
    return core


def test_reference_csv_units_and_commands_are_preserved(workspace_tmp_path):
    path = workspace_tmp_path / "program.csv"
    path.write_text(
        "Round;Source;Time;Pump;Notes\n"
        "1;b01;0.5;100;label\n1;pause;0.25;0;incubate\n"
        "1;setup;0;0;configure\n1;run;0;0;image\n2;IMAGE;0;0;image\n"
    )
    program = load_fluidics_program(path)
    assert [step.command for step in program] == [
        "FLOW",
        "PAUSE",
        "SETUP",
        "IMAGE",
        "IMAGE",
    ]
    assert program[0].duration_s == 30
    assert program[1].duration_s == 15
    assert program[0].pump == 100
    assert program[3].source == "RUN"


@pytest.mark.parametrize(
    "row",
    [
        "1,B01,-1,100",
        "1,B01,nan,100",
        "1,B01,inf,100",
        "1,B01,1,-1",
        "1,B01,1,nan",
        "1,B01,1,5001",
        "1,B01,0,10",
        "1,PAUSE,1,10",
        "1,IMAGE,1,0",
        "1,SETUP,0,10",
        "1.5,B01,1,10",
        "1,,1,10",
        "1,B01,1,10,extra",
        "1,B01,1",
        "1,B01,,10",
    ],
)
def test_invalid_csv_fails_before_execution(workspace_tmp_path, row):
    path = workspace_tmp_path / "program.csv"
    path.write_text(f"round,source,time,pump\n{row}\n")
    with pytest.raises(ValueError, match="line 2"):
        load_fluidics_program(path)


def test_all_fifteen_routes_use_the_upstream_simulated_driver(pump_core):
    controller = FluidicsController(
        pump_core,
        fluidics_settings(
            {"Fluidics": {"elveflow": {"backend": "Simulator"}, "settle_time_s": 0}}
        ),
        stop_requested=lambda: False,
    )
    routes = []
    for index in range(1, 16):
        controller.execute(FluidicsStep(1, f"B{index:02}", 0.000001, 100))
        assert isinstance(controller.valves, HamiltonMVP)
        routes.append(tuple(controller.valves.current_port))
        assert controller.flow_ul_min == 0
    assert len(set(routes)) == 15
    assert routes[:7] == [(port, 0) for port in range(1, 8)]
    assert routes[7:] == [(0, port) for port in range(8)]
    assert controller.valves.howManyValves() == 2
    assert not controller.valves.changePort(-1, 0)
    assert not controller.valves.changePort(2, 0)
    assert not controller.valves.changePort(0, -1)
    assert not controller.valves.changePort(0, 8)
    controller.close()


def test_real_pump_uses_micro_manager_while_valves_are_simulated(pump_core):
    core = pump_core
    controller = FluidicsController(
        core,
        fluidics_settings({"Fluidics": {"settle_time_s": 0}}),
        stop_requested=lambda: False,
    )
    program = [
        FluidicsStep(1, "B15", 0.000001, 123),
        FluidicsStep(1, "PAUSE"),
        FluidicsStep(1, "IMAGE"),
    ]
    controller.validate_program(program)
    for step in program:
        controller.execute(step)
    output_commands = [
        item
        for item in core.setProperty.call_args_list
        if item.args[1] != "CheckConnection"
    ]
    assert output_commands[:3] == [
        call("Elveflow", "PressureSetpoint0", 0),
        call("Elveflow", "FlowRateSetpoint0", 123),
        call("Elveflow", "PressureSetpoint0", 0),
    ]
    assert all(item.args[-1] == 0 for item in output_commands[3:])
    assert controller.valves.current_port == [0, 7]
    controller.close()


def test_native_cancel_during_flow_zeros_pressure_promptly(pump_core):
    stop = Event()
    core = pump_core
    set_property = core.setProperty.side_effect

    def set_output(device, prop, value):
        set_property(device, prop, value)
        if prop == "FlowRateSetpoint0" and value:
            stop.set()

    core.setProperty.side_effect = set_output
    controller = FluidicsController(
        core,
        fluidics_settings({"Fluidics": {"settle_time_s": 0}}),
        stop_requested=stop.is_set,
    )
    with pytest.raises(ValveOperationCancelled):
        controller.execute(FluidicsStep(1, "B01", 60, 100))
    assert core.setProperty.call_args_list[-1] == call(
        "Elveflow", "PressureSetpoint0", 0
    )
    assert controller.flow_ul_min == 0
    controller.close()


def test_rejected_valve_move_never_applies_pressure(monkeypatch, pump_core):
    core = pump_core
    controller = FluidicsController(
        core,
        fluidics_settings({"Fluidics": {"elveflow": {"backend": "Simulator"}}}),
        stop_requested=lambda: False,
    )
    monkeypatch.setattr(HamiltonMVP, "changePort", lambda *args, **kwargs: False)
    with pytest.raises(RuntimeError, match="rejected"):
        controller.execute(FluidicsStep(1, "B01", 1, 100))
    assert core.setProperty.call_args_list
    assert all(
        item.args == ("Elveflow", "PressureSetpoint0", 0)
        for item in core.setProperty.call_args_list
        if item.args[1] != "CheckConnection"
    )
    controller.close()


def test_unknown_source_and_missing_pump_fail_preflight():
    core = MagicMock()
    core.hasProperty.return_value = False
    controller = FluidicsController(
        core, fluidics_settings({}), stop_requested=lambda: False
    )
    with pytest.raises(ValueError, match="unavailable"):
        controller.validate_program([FluidicsStep(1, "B01", 1, 100)])
    core.hasProperty.return_value = True
    core.isPropertyReadOnly.return_value = False
    with pytest.raises(ValueError, match="Unknown fluidics source"):
        controller.validate_program([FluidicsStep(1, "B16", 1, 100)])
    core.setProperty.assert_not_called()
    assert controller.valves is None


@pytest.mark.parametrize(
    "missing", ["ConnectionState", "RecoveryPauseS", "CheckConnection", "LastError"]
)
def test_missing_recovery_interface_fails_before_hardware_commands(pump_core, missing):
    pump_core.hasProperty.side_effect = lambda _device, prop: prop != missing
    controller = FluidicsController(
        pump_core, fluidics_settings({}), stop_requested=lambda: False
    )
    with pytest.raises(ValueError, match=rf"unavailable: Elveflow\.{missing}"):
        controller.validate_program([FluidicsStep(1, "B01", 1, 50)])
    pump_core.setProperty.assert_not_called()
    assert controller.valves is None


def test_read_only_connection_probe_fails_before_hardware_commands(pump_core):
    pump_core.isPropertyReadOnly.side_effect = lambda _device, prop: (
        prop == "CheckConnection"
    )
    controller = FluidicsController(
        pump_core, fluidics_settings({}), stop_requested=lambda: False
    )
    with pytest.raises(ValueError, match=r"read only: Elveflow\.CheckConnection"):
        controller.validate_program([FluidicsStep(1, "B01", 1, 50)])
    pump_core.setProperty.assert_not_called()


def test_valve_serial_protocol_discovery_and_motion(monkeypatch):
    transports = []

    class Serial:
        def __init__(self, **kwargs):
            self.options = kwargs
            self.commands = []
            self.response = b""
            self.closed = False
            transports.append(self)

        def write(self, message):
            self.commands.append(message)
            command = message.decode()
            if command == "1a\r":
                answer = "\x06"
            elif command[0] not in "ab":
                answer = ""
            elif command.endswith("LQT\r"):
                answer = "2"
            elif command.endswith("F\r"):
                answer = "Y"
            else:
                answer = "\x06"
            self.response = (command + answer + "\x13").encode() if answer else b""

        def read(self, _length):
            return self.response

        def close(self):
            self.closed = True

    monkeypatch.setitem(
        sys.modules,
        "serial",
        SimpleNamespace(Serial=Serial, SEVENBITS=7, PARITY_ODD="O", STOPBITS_ONE=1),
    )
    valves = HamiltonMVP(com_port="TEST", move_timeout_s=0.01)
    assert valves.howManyValves() == 2
    assert valves.changePort(1, 7, wait_until_done=True)
    assert b"bLP08R\r" in transports[0].commands
    assert transports[0].options["baudrate"] == 9600
    assert transports[0].options["bytesize"] == 7
    assert transports[0].options["parity"] == "O"
    monkeypatch.setattr(valves, "isMovementFinished", lambda _valve: False)
    with pytest.raises(TimeoutError):
        valves.waitUntilNotMoving(0, pause_time=0.001)
    valves.close()
    assert transports[0].closed


def test_recovery_pauses_remaining_step_time_and_keeps_the_same_valve(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    core = MagicMock()
    core.hasProperty.return_value = True

    def property_value(_device, name):
        if name == "ConnectionState":
            return "Recovering" if 0.2 <= clock.now < 0.7 else "Ready"
        if name == "RecoveryPauseS":
            return max(0.0, min(clock.now - 0.2, 0.5))
        if name == "FlowRateSetpoint0":
            return 20
        return ""

    core.getProperty.side_effect = property_value
    monkeypatch.setattr("opm_v2.hardware.fluidics.monotonic", lambda: clock.now)
    monkeypatch.setattr(
        "opm_v2.hardware.fluidics.sleep",
        lambda seconds: setattr(clock, "now", clock.now + seconds),
    )
    moves = []
    original_move = HamiltonMVP.changePort

    def move(valve, valve_id, port_id, **kwargs):
        moves.append((valve_id, port_id))
        return original_move(valve, valve_id, port_id, **kwargs)

    monkeypatch.setattr(HamiltonMVP, "changePort", move)
    controller = FluidicsController(
        core,
        fluidics_settings({"Fluidics": {"settle_time_s": 0}}),
        stop_requested=lambda: False,
    )
    controller.execute(FluidicsStep(1, "B15", 1 / 60, 20))
    assert clock.now == pytest.approx(1.5, abs=0.002)
    assert moves == [(0, 0), (1, 7)]
    assert [
        item
        for item in core.setProperty.call_args_list
        if item.args[1] != "CheckConnection"
    ] == [
        call("Elveflow", "PressureSetpoint0", 0),
        call("Elveflow", "FlowRateSetpoint0", 20),
        call("Elveflow", "PressureSetpoint0", 0),
    ]
    assert core.setProperty.call_args_list[-1] == call(
        "Elveflow", "PressureSetpoint0", 0
    )
    controller.close()


def test_exhausted_recovery_ends_the_fluidics_step_and_zeros_pressure():
    core = MagicMock()
    core.hasProperty.return_value = True
    core.getProperty.side_effect = lambda _device, prop: {
        "ConnectionState": "Fault",
        "RecoveryPauseS": 0,
        "LastError": "Recovery exhausted",
    }[prop]
    controller = FluidicsController(
        core, fluidics_settings({}), stop_requested=lambda: False
    )
    with pytest.raises(RuntimeError, match="Recovery exhausted"):
        controller.execute(FluidicsStep(1, "B15", 1, 20))
    assert controller.valves is None
    assert core.setProperty.call_args_list[-1] == call(
        "Elveflow", "PressureSetpoint0", 0
    )
