"""Control manual and MDA fluidics using Micro-Manager and the MVP driver."""

from __future__ import annotations

import math
from copy import deepcopy
from time import monotonic, sleep
from typing import TYPE_CHECKING

from opm_v2.hardware.elveflow_sdk import ElveflowConfig
from opm_v2.hardware.HamiltonMVP import HamiltonMVP, ValveOperationCancelled

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pymmcore_plus import CMMCorePlus

    from opm_v2.utils.fluidics_program import FluidicsStep


def default_source_routes() -> dict[str, list[int]]:
    """Map reagent names and B01..B15 to two eight-port MVPs.

    Lists contain zero-based physical port indices for every valve in the
    chain, matching HamiltonMVP.changePort. The last valve has eight sources;
    the first has seven sources and the link.
    """
    routes = {
        **{f"B{index:02}": [index, 0] for index in range(1, 8)},
        **{f"B{index:02}": [0, index - 8] for index in range(8, 16)},
    }
    names = ("AB1", "ADPT1", "IRI1", "DNASE", "AB2", "ADPT2", "IRI2", "PBS", "BLK")
    for index, name in enumerate(names, start=1):
        routes[name] = routes[f"B{index:02}"].copy()
    return routes


def fluidics_settings(config: dict, *, simulate: bool | None = None) -> dict:
    """Resolve flow control and valve simulation without opening devices."""
    settings = {
        "pump_device": "Elveflow",
        "enabled": False,
        "flow_property": "FlowRateSetpoint0",
        "pressure_property": "PressureSetpoint0",
        "elveflow": {},
        "simulate_valves": True,
        "valve_com_port": "",
        "valve_count": 2,
        "valve_move_timeout_s": 30.0,
        "settle_time_s": 0.25,
        "source_routes": default_source_routes(),
        **deepcopy(config.get("Fluidics", {})),
    }
    if simulate is None:
        simulate = bool(config.get("OPM", {}).get("simulate_hardware", False))
    if simulate:
        settings["simulate_valves"] = True
        settings["elveflow"]["backend"] = "Simulator"
    return settings


class FluidicsController:
    """Own lazy MVP access and zero pressure at every command boundary."""

    def __init__(
        self,
        mmc: CMMCorePlus,
        settings: dict,
        *,
        stop_requested: Callable[[], bool],
    ) -> None:
        """Keep a separate hardware configuration for each controller."""
        self.mmc = mmc
        self.settings = deepcopy(settings)
        self.stop_requested = stop_requested
        self.valves: HamiltonMVP | None = None
        self.flow_ul_min = 0.0
        self._pump_used = False

    def _route(self, source: str) -> list[int]:
        route = self.settings["source_routes"].get(source)
        if route is None:
            raise ValueError(
                f"Unknown fluidics source {source!r}; configure source_routes"
            )
        if len(route) != self.settings["valve_count"] or any(
            not isinstance(port, int) or not 0 <= port < 8 for port in route
        ):
            raise ValueError(f"Invalid MVP route for {source!r}")
        return route

    def validate_program(self, program: Sequence[FluidicsStep]) -> None:
        """Check every source and setpoint before the first hardware command."""
        settings = self.settings
        count = settings["valve_count"]
        if not isinstance(count, int) or not 1 <= count <= 16:
            raise ValueError("Fluidics.valve_count must be an integer from 1 to 16")
        for key in ("valve_move_timeout_s", "settle_time_s"):
            value = float(settings[key])
            if (
                not math.isfinite(value)
                or value < 0
                or (key == "valve_move_timeout_s" and value == 0)
            ):
                raise ValueError(f"Invalid Fluidics.{key}")
        if not settings["simulate_valves"] and not settings["valve_com_port"].strip():
            raise ValueError(
                "Set the Hamilton MVP serial port before using real valves"
            )
        device = settings["pump_device"]
        writable = (
            settings["flow_property"],
            settings["pressure_property"],
            "CheckConnection",
        )
        for prop in (*writable, "ConnectionState", "RecoveryPauseS", "LastError"):
            if not self.mmc.hasProperty(device, prop):
                raise ValueError(
                    f"Micro-Manager pump property is unavailable: {device}.{prop}"
                )
            if prop in writable and self.mmc.isPropertyReadOnly(device, prop):
                raise ValueError(f"Pump property is read only: {device}.{prop}")
        for step in program:
            if step.command == "FLOW":
                self._route(step.source)
            prop = settings["flow_property"]
            if self.mmc.hasPropertyLimits(device, prop):
                low = self.mmc.getPropertyLowerLimit(device, prop)
                high = self.mmc.getPropertyUpperLimit(device, prop)
                if not low <= step.pump <= high or not low <= 0 <= high:
                    raise ValueError(
                        f"Pump flow must be within {low}..{high} uL/min, including zero"
                    )
        if self._pump_health()[0] == "Recovering":
            raise ValueError(
                "The pump is reconnecting; wait before starting the program"
            )

    def set_pi(self, p: float, i: float) -> None:
        """Apply changed gains while the pump is stopped."""
        device = self.settings["pump_device"]
        for prop, value in (("PIGainP0", p), ("PIGainI0", i)):
            if not self.mmc.hasProperty(device, prop):
                continue
            current = self.mmc.getProperty(device, prop)
            if current != "" and float(current) != value:
                self.mmc.setProperty(device, prop, value)

    def set_flow(self, flow_ul_min: float) -> None:
        """Request flow in uL/min; zero disables feedback and applies zero pressure."""
        if not math.isfinite(flow_ul_min) or not 0 <= flow_ul_min <= 5000:
            raise ValueError("Flow must be within 0..5000 uL/min")
        self._pump_used = True
        self.mmc.setProperty(
            self.settings["pump_device"],
            self.settings["flow_property"]
            if flow_ul_min
            else self.settings["pressure_property"],
            float(flow_ul_min),
        )
        self.mmc.waitForDevice(self.settings["pump_device"])
        self.flow_ul_min = float(flow_ul_min)

    def _pump_health(self, *, probe: bool = False) -> tuple[str, float]:
        device = self.settings["pump_device"]
        if probe:
            self.mmc.setProperty(device, "CheckConnection", 1)
        state = self.mmc.getProperty(device, "ConnectionState")
        pause = float(self.mmc.getProperty(device, "RecoveryPauseS"))
        if state not in {"Ready", "Recovering"}:
            reason = self.mmc.getProperty(device, "LastError")
            raise RuntimeError(f"Fluidics pump is {state}: {reason}")
        if not math.isfinite(pause) or pause < 0:
            raise RuntimeError("Invalid fluidics recovery clock")
        if state == "Ready" and self.flow_ul_min > 0:
            target = float(self.mmc.getProperty(device, self.settings["flow_property"]))
            if target != self.flow_ul_min:
                # A pressure stop can zero the target between the two reads.
                state = self.mmc.getProperty(device, "ConnectionState")
                if state != "Recovering":
                    raise RuntimeError(
                        "Fluidics pump did not restore the requested flow"
                    )
        return state, pause

    def wait(self, seconds: float) -> None:
        """Count healthy step time across pressure stops and reconnections."""
        deadline = monotonic() + seconds
        _, last_pause = self._pump_health()
        while True:
            if self.stop_requested():
                raise ValveOperationCancelled("Fluidics operation cancelled")
            state, paused = self._pump_health()
            deadline += max(0.0, paused - last_pause)
            last_pause = paused
            remaining = deadline - monotonic()
            if remaining <= 0 and state == "Ready":
                # Probe at the boundary so an unobserved worker timeout cannot
                # finish a reagent step and advance to a different valve.
                state, paused = self._pump_health(probe=True)
                deadline += max(0.0, paused - last_pause)
                last_pause = paused
                if self.stop_requested():
                    raise ValveOperationCancelled("Fluidics operation cancelled")
                if state == "Ready" and monotonic() >= deadline:
                    return
            sleep(min(max(deadline - monotonic(), 0.001), 0.05))

    def select_source(self, source: str, *, valves_only: bool = False) -> None:
        """Stop the connected pump and route both valves without starting flow."""
        route = self._route(source)
        if not valves_only:
            self.set_flow(0)
            self.wait(0)
        if self.valves is None:
            self.valves = HamiltonMVP(
                com_port=self.settings["valve_com_port"],
                num_simulated_valves=(
                    self.settings["valve_count"]
                    if self.settings["simulate_valves"]
                    else 0
                ),
                move_timeout_s=self.settings["valve_move_timeout_s"],
                stop_requested=self.stop_requested,
            )
            if self.valves.howManyValves() != self.settings["valve_count"]:
                self.release_valves()
                raise RuntimeError("The detected MVP chain does not match valve_count")
        for valve_id, port_id in enumerate(route):
            if not valves_only:
                self.wait(0)
            if self.stop_requested():
                raise ValveOperationCancelled("Valve selection cancelled")
            if not self.valves.changePort(valve_id, port_id, wait_until_done=True):
                raise RuntimeError(f"MVP valve {valve_id} rejected port {port_id + 1}")
        settle = float(self.settings["settle_time_s"])
        if valves_only:
            sleep(settle)
        else:
            self.wait(settle)

    def execute(self, step: FluidicsStep) -> None:
        """Execute exactly one event; pressure is zero before valve movement."""
        try:
            if step.command == "FLOW":
                self.select_source(step.source)
                # Manual tuning must not change the gains used by a program.
                config = self.settings["elveflow"]
                self.set_pi(
                    config.get("gain_p", ElveflowConfig.gain_p),
                    config.get("gain_i", ElveflowConfig.gain_i),
                )
                self.set_flow(step.pump)
            else:
                self.set_flow(0)
                self.wait(0)
            self.wait(step.duration_s)
        finally:
            self.set_flow(0)

    def release_valves(self) -> None:
        """Release the serial port so another controller can take ownership."""
        if self.valves is not None:
            self.valves.close()
            self.valves = None

    def close(self) -> None:
        """Release pressure even if the valve transport cannot be closed."""
        try:
            if self._pump_used:
                self.set_flow(0)
        finally:
            self.release_valves()
