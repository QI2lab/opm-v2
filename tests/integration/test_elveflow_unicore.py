"""Exercise a real UniMMCore with the isolated simulated Elveflow device."""

import pytest
from pymmcore_plus.experimental.unicore import UniMMCore
from pymmcore_plus.mda import MDAEngine
from useq import CustomAction, MDAEvent

from opm_v2.hardware.elveflow_unicore import ElveflowOB1


@pytest.fixture
def core():
    core = UniMMCore()
    core.loadDevice("BenchCamera", "DemoCamera", "DCam")
    core.initializeDevice("BenchCamera")
    core.setCameraDevice("BenchCamera")
    core.loadPyDevice("Elveflow", ElveflowOB1())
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
