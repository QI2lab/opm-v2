"""Validate pump startup configuration without opening instrument transports."""

import pytest
from tests._fixtures import workspace_tmp_path as workspace_tmp_path

from opm_v2.hardware.elveflow_app import check_native_pump_config, configured_elveflow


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


def test_fractional_flow_is_preserved_in_csv_and_events(workspace_tmp_path):
    from opm_v2.utils.fluidics_program import load_fluidics_program

    path = workspace_tmp_path / "flow.csv"
    path.write_text("round,source,time,pump\n1,B01,0.5,50.25\n1,IMAGE,0,0\n")
    step = load_fluidics_program(path)[0]
    assert step.pump == 50.25 and step.duration_s == 30
    assert step.to_dict()["pump"] == 50.25
