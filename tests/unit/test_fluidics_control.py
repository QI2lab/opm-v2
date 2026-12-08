"""Execute valve routing and calibrated pump programs with mocked transports."""

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np
import pytest
from tests._hardware_mocks import PumpSerial

from opm_v2.hardware.APump import APump
from opm_v2.utils import fluidics_control as fluidics


class Program:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        if isinstance(key, str):
            return np.array([row[key] for row in self.rows])
        return Program([row for row, keep in zip(self.rows, key, strict=True) if keep])

    def iterrows(self):
        return enumerate(self.rows)


@pytest.mark.parametrize("well", range(1, 25))
def test_well_names_route_to_the_correct_valve(well):
    assert fluidics.lookup_valve(f"B{well:02}") == [(well - 1) // 7, (well - 1) % 7 + 1]


@pytest.mark.parametrize(
    "source,port",
    [("SSC", 0), ("READOUT WASH", 4), ("IMAGING BUFFER", 5), ("CLEAVE", 7)],
)
def test_buffer_valves(source, port):
    assert fluidics.lookup_valve(source) == [3, port]
    assert fluidics.lookup_valve("unknown") is None


@pytest.mark.parametrize(
    "source,unit,port", [("B01", 0, 1), ("B08", 1, 1), ("B15", 2, 1), ("CLEAVE", 3, 7)]
)
@pytest.mark.parametrize(
    "rate,speed",
    [(1, 48), (0.5, 11), (0.4, 10), (0.36, 9.5), (0.33, 9), (0.22, 5), (0.2, 4)],
)
def test_program_routes_valves_and_runs_the_calibrated_flow(
    monkeypatch, source, unit, port, rate, speed
):
    serial = PumpSerial()
    monkeypatch.setattr("opm_v2.hardware.APump.serial.Serial", lambda **_: serial)
    pump = APump({"simulate_pump": False, "flip_flow_direction": False})
    start = MagicMock(wraps=pump.startFlow)
    monkeypatch.setattr(pump, "startFlow", start)
    valves = MagicMock()
    sleep = MagicMock()
    monkeypatch.setattr(fluidics, "time", SimpleNamespace(sleep=sleep))
    program = Program(
        [
            {"round": 1, "source": source, "volume": rate, "time": 1},
            {"round": 1, "source": "PAUSE", "volume": 0, "time": 0.5},
            {"round": 1, "source": "RUN", "volume": 0, "time": 0},
            {"round": 2, "source": "B01", "volume": 1, "time": 1},
        ]
    )
    assert fluidics.run_fluidic_program(0, program, valves, pump)
    assert valves.changePort.call_args_list == [
        call(valve_ID=i, port_ID=port if i == unit else 0) for i in range(4)
    ]
    start.assert_called_once_with(speed, direction="Forward")
    assert sleep.call_args_list == [call(3), call(60), call(30)]
    assert pump.getStatus()[:3] == ("Stopped", 0.0, "Not Running")
    assert f"R{int(speed * 100):04d}" in serial.commands
    assert serial.speed == 0


def test_uncalibrated_flow_stops_before_starting_the_pump(monkeypatch):
    sleep = MagicMock()
    monkeypatch.setattr(fluidics, "time", SimpleNamespace(sleep=sleep))
    pump = MagicMock()
    program = Program([{"round": 1, "source": "B01", "volume": 0.7, "time": 1}])
    with pytest.raises(SystemExit):
        fluidics.run_fluidic_program(0, program, MagicMock(), pump)
    pump.startFlow.assert_not_called()
