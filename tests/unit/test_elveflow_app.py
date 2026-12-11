"""Validate pump startup configuration without opening instrument transports."""

import pytest
from tests._fixtures import workspace_tmp_path as workspace_tmp_path

from opm_v2.hardware.elveflow_app import check_native_pump_config, configured_elveflow
from opm_v2.hardware.fluidics import fluidics_settings


@pytest.mark.parametrize(
    "line",
    [
        "Device,Elveflow,Elveflow,OB1_MK4\n",
        "Device,OtherName,Elveflow,OB1_MK4\n",
        "Device,Serial,SerialManager,COM3\n",
        "#py Device,Elveflow,opm_v2.hardware.elveflow_unicore,ElveflowOB1\n",
    ],
)
def test_native_ob1_port_owner_is_rejected_before_loading(line, workspace_tmp_path):
    path = workspace_tmp_path / "native.cfg"
    path.write_text(line)
    with pytest.raises(ValueError, match="SDK must own"):
        check_native_pump_config(path, configured_elveflow({}))


def test_unrelated_serial_ports_are_preserved(workspace_tmp_path):
    path = workspace_tmp_path / "native.cfg"
    path.write_text("Device,COM4,SerialManager,COM4\nDevice,Camera,DemoCamera,DCam\n")
    check_native_pump_config(path, configured_elveflow({}))


def test_complete_demo_forces_simulator_without_mutating_instrument_config():
    config = {"Fluidics": {"elveflow": {"backend": "SDK", "port": "COM3"}}}
    assert configured_elveflow(config, simulate=True).backend == "Simulator"
    assert config["Fluidics"]["elveflow"]["backend"] == "SDK"


@pytest.mark.parametrize(
    "configured,override,expected",
    [
        (True, False, False),
        (True, None, True),
        (True, True, True),
        (False, False, False),
        (False, None, False),
        (False, True, True),
    ],
)
def test_simulation_override_controls_pump_and_valves_together(
    configured, override, expected
):
    config = {
        "OPM": {"simulate_hardware": configured},
        "Fluidics": {"simulate_valves": False, "elveflow": {"backend": "SDK"}},
    }
    assert configured_elveflow(config, simulate=override).backend == (
        "Simulator" if expected else "SDK"
    )
    assert fluidics_settings(config, simulate=override)["simulate_valves"] is expected
    assert config["OPM"]["simulate_hardware"] is configured
    assert config["Fluidics"]["elveflow"]["backend"] == "SDK"


@pytest.mark.parametrize("override", [False, True])
def test_controller_normalizes_startup_override_without_writing_config(
    override, workspace_tmp_path
):
    import json

    from opm_v2._app import OPMAppController

    config = {
        "OPM": {"simulate_hardware": not override},
        "Fluidics": {"elveflow": {"backend": "SDK"}},
    }
    path = workspace_tmp_path / "runtime.json"
    path.write_text(json.dumps(config))
    controller = OPMAppController(path, exec_app=False, simulate_hardware=override)
    assert controller.config["OPM"]["simulate_hardware"] is override
    assert configured_elveflow(controller.config).backend == (
        "Simulator" if override else "SDK"
    )
    assert json.loads(path.read_text()) == config


def test_fractional_flow_is_preserved_in_csv_and_events(workspace_tmp_path):
    from opm_v2.utils.fluidics_program import load_fluidics_program

    path = workspace_tmp_path / "flow.csv"
    path.write_text("round,source,time,pump\n1,B01,0.5,50.25\n1,IMAGE,0,0\n")
    step = load_fluidics_program(path)[0]
    assert step.pump == 50.25 and step.duration_s == 30
    assert step.to_dict()["pump"] == 50.25
