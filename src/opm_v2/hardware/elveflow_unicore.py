"""Expose an Elveflow OB1 pressure/flow session as a UniMMCore device."""

from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import Any

from pymmcore_plus.experimental.unicore import GenericDevice

from opm_v2.hardware.elveflow_sdk import (
    SENSOR_FULL_SCALE_UL_MIN,
    ElveflowClient,
    ElveflowConfig,
    ElveflowError,
    bounded,
)


class ElveflowOB1(GenericDevice):
    """Control SDK channel 1 through properties ending in 0.

    Flow values use uL/min and pressure values use mbar. A zero pressure or flow
    request disables SDK feedback and applies zero pressure in either mode.
    The default backend is simulated; real SDK use must be selected explicitly.
    """

    def __init__(self, config: ElveflowConfig | None = None) -> None:
        super().__init__()
        self.config = config or ElveflowConfig()
        self._client: ElveflowClient | None = None
        self._fault = ""
        self._last: dict = {
            "pressure_mbar": 0.0,
            "flow_ul_min": 0.0,
            "pressure_target_mbar": 0.0,
            "flow_target_ul_min": 0.0,
            "mode": "Off",
            "fault": "",
            "sdk_read_completed_s": monotonic(),
            "physical_freshness": "Unverified",
        }
        for prop, field, kind in (
            ("Backend", "backend", str),
            ("Port", "port", str),
            ("SDKPath", "sdk_path", str),
            ("RuntimeDirectory", "runtime_directory", str),
            ("PressureLimitMbar", "pressure_limit_mbar", float),
            ("FlowLimitULMin", "flow_limit_ul_min", float),
            ("MKLDebugCPUType", "mkl_debug_cpu_type", str),
        ):
            self.register_property(
                prop,
                default_value=getattr(self.config, field),
                property_type=kind,
                is_pre_init=True,
                getter=lambda device, key=field: getattr(device.config, key),
                setter=lambda device, value, key=field: device._configure(key, value),
            )
        for prop, field in (("PIGainP0", "gain_p"), ("PIGainI0", "gain_i")):
            self.register_property(
                prop,
                default_value=getattr(self.config, field),
                property_type=float,
                getter=lambda device, key=field: getattr(device.config, key),
                setter=lambda device, value, key=field: device._set_gain(key, value),
            )
        for prop, operation, target in (
            ("PressureSetpoint0", "pressure", "pressure_target_mbar"),
            ("FlowRateSetpoint0", "flow", "flow_target_ul_min"),
        ):
            self.register_property(
                prop,
                default_value=0.0,
                property_type=float,
                limits=(
                    0.0,
                    self.config.flow_limit_ul_min
                    if operation == "flow"
                    else self.config.pressure_limit_mbar,
                ),
                getter=lambda device, key=target: device._snapshot()[key],
                setter=lambda device, value, action=operation: device._set_output(
                    action, value
                ),
            )
        for prop, field, kind in (
            ("RegulatorValue0", "pressure_mbar", float),
            ("SensorValue0", "flow_ul_min", float),
            ("ControlMode0", "mode", str),
            ("LastError", "fault", str),
            ("PhysicalDataFreshness", "physical_freshness", str),
        ):
            self.register_property(
                prop,
                property_type=kind,
                is_read_only=True,
                getter=lambda device, key=field: device._snapshot()[key],
            )
        self.register_property(
            "SensorFullScaleULMin",
            default_value=SENSOR_FULL_SCALE_UL_MIN,
            property_type=float,
            is_read_only=True,
        )
        self.register_property(
            "FlowUnits",
            default_value="uL/min",
            property_type=str,
            is_read_only=True,
        )
        self.register_property(
            "PressureUnits",
            default_value="mbar",
            property_type=str,
            is_read_only=True,
        )
        self.register_property(
            "LastSDKReadAgeMs",
            property_type=float,
            is_read_only=True,
            getter=lambda device: device._read_age_ms(),
        )
        self.register_property(
            "ConnectionState",
            property_type=str,
            is_read_only=True,
            getter=lambda device: device._connection_state(),
        )

    def _configure(self, field: str, value: Any) -> None:
        if self._client is not None:
            raise ElveflowError("Configuration changes require unloading the device")
        self.config = replace(self.config, **{field: value})
        if field in {"pressure_limit_mbar", "flow_limit_ul_min"}:
            prop = (
                "PressureSetpoint0"
                if field == "pressure_limit_mbar"
                else "FlowRateSetpoint0"
            )
            self.get_property_info(prop).limits = (0.0, float(value))

    def initialize(self) -> None:
        """Start one isolated SDK worker in stopped mode."""
        if self._client is not None:
            raise ElveflowError("The Elveflow device is already initialized")
        try:
            client = ElveflowClient(self.config)
        except Exception as error:
            self._fault = str(error)
            self._last.update(mode="Fault", fault=self._fault)
            raise
        self._client = client
        self._last = client.initial_snapshot
        self._fault = ""

    def _request(self, operation: str, value: Any = None) -> dict:
        if self._client is None:
            raise ElveflowError("The Elveflow device is not initialized")
        try:
            result = self._client.request(operation, value)
            self._last = result
            self._fault = result.get("fault", "")
            return result
        except ElveflowError as error:
            self._fault = str(error)
            self._last.update(mode="Fault", fault=self._fault)
            raise

    def _snapshot(self) -> dict:
        if self._client is not None and not self._fault:
            try:
                self._request("snapshot")
            except ElveflowError:
                pass
        return self._last

    def _read_age_ms(self) -> float:
        snapshot = self._snapshot()
        return max(0.0, 1000 * (monotonic() - snapshot["sdk_read_completed_s"]))

    def _connection_state(self) -> str:
        snapshot = self._snapshot()
        if snapshot["fault"]:
            return "Fault"
        return "Ready" if self._client is not None else "Disconnected"

    def _set_output(self, operation: str, value: float) -> None:
        maximum = (
            self.config.flow_limit_ul_min
            if operation == "flow"
            else self.config.pressure_limit_mbar
        )
        value = bounded(
            value, maximum, "Flow in uL/min" if operation == "flow" else "Pressure"
        )
        if value == 0:
            self._request("stop")
        else:
            if self._fault:
                raise ElveflowError(
                    "Reload the device after a fault before starting output"
                )
            self._request(operation, value)

    def _set_gain(self, field: str, value: float) -> None:
        value = bounded(value, 1000, "PI gain")
        config = replace(self.config, **{field: value})
        if self._client is not None:
            self._request("gains", (config.gain_p, config.gain_i))
        self.config = config

    def shutdown(self) -> None:
        """Acknowledge stopped output and destroy the SDK before releasing the worker."""
        if self._client is not None:
            client, self._client = self._client, None
            client.close()
            self._last.update(
                mode="Off", pressure_target_mbar=0.0, flow_target_ul_min=0.0
            )
