"""Run Elveflow flow feedback in one supervised SDK process.

Flow targets and sensor readings are always in microliters per minute. The
attached 5 mL/min sensor has a full scale of 5000 microliters per minute.
"""

from __future__ import annotations

import atexit
import ctypes as ct
import logging
import math
import multiprocessing as mp
import os
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from multiprocessing.connection import Connection

SENSOR_FULL_SCALE_UL_MIN = 5000.0


def bounded(value: float, upper: float, label: str) -> float:
    """Validate a finite, nonnegative setpoint without changing its units."""
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"{label} must be finite and within 0..{upper}")
    return value


@dataclass(frozen=True)
class ElveflowConfig:
    """Explicit SDK selection, PI parameters, and software stop thresholds."""

    backend: str = "Simulator"
    port: str = "COM3"
    sdk_path: str = ""
    runtime_directory: str = ""
    gain_p: float = 0.01
    gain_i: float = 0.01
    pressure_limit_mbar: float = 100.0
    flow_limit_ul_min: float = SENSOR_FULL_SCALE_UL_MIN
    poll_interval_s: float = 0.1
    command_timeout_s: float = 5.0
    initialization_timeout_s: float = 20.0
    zero_timeout_s: float = 4.0
    zero_pressure_tolerance_mbar: float = 2.0
    mkl_debug_cpu_type: str = "4"
    auto_reconnect: bool = True
    heartbeat_interval_s: float = 0.5
    recovery_timeout_s: float = 90.0
    recovery_attempts: int = 5
    recovery_backoff_s: float = 1.0
    recovery_max_backoff_s: float = 5.0
    recovery_incident_limit: int = 3
    recovery_incident_window_s: float = 300.0
    event_log_path: str = ""

    def __post_init__(self) -> None:
        """Validate ranges and finite timing values before hardware access."""
        if self.backend not in {"SDK", "Simulator"}:
            raise ValueError("Backend must be SDK or Simulator")
        bounded(self.gain_p, 1000, "P gain")
        bounded(self.gain_i, 1000, "I gain")
        for name, upper in (
            ("pressure_limit_mbar", 2000.0),
            ("flow_limit_ul_min", SENSOR_FULL_SCALE_UL_MIN),
            ("poll_interval_s", 10.0),
            ("command_timeout_s", 60.0),
            ("initialization_timeout_s", 60.0),
            ("zero_timeout_s", 30.0),
            ("zero_pressure_tolerance_mbar", 10.0),
            ("heartbeat_interval_s", 10.0),
            ("recovery_timeout_s", 600.0),
            ("recovery_backoff_s", 60.0),
            ("recovery_max_backoff_s", 60.0),
            ("recovery_incident_window_s", 86400.0),
        ):
            if bounded(getattr(self, name), upper, name) == 0:
                raise ValueError(f"{name} must be positive")
        for name in ("recovery_attempts", "recovery_incident_limit"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 100:
                raise ValueError(f"{name} must be an integer within 1..100")
        if self.recovery_max_backoff_s < self.recovery_backoff_s:
            raise ValueError("Maximum recovery backoff must be >= initial backoff")
        if not self.port.strip():
            raise ValueError("An instrument port is required")
        if self.zero_timeout_s >= self.command_timeout_s:
            raise ValueError(
                "Zero-pressure verification must fit within the command deadline"
            )


class ElveflowError(RuntimeError):
    """Preserve SDK failure codes and the operation that failed."""


class ElveflowConnectionError(ElveflowError):
    """Report a communication failure eligible for bounded reconnection."""


class ElveflowSafetyError(ElveflowError):
    """Latch an unsafe readback or unconfirmed zero; never resume automatically."""


def _failure(error: Exception) -> dict:
    return {
        "message": str(error),
        "recoverable": isinstance(error, ElveflowConnectionError),
    }


class SDKSession:
    """Own one channel-1 SDK session; construct only inside the SDK worker."""

    def __init__(
        self,
        config: ElveflowConfig,
        *,
        library: Any = None,
        clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], None] = sleep,
    ) -> None:
        self.config = config
        self.library = library
        self._real_hardware = library is None
        self._last_port_check = -math.inf
        self.identifier = ct.c_int32(-1)
        self.mode = "Off"
        self.pressure_target = 0.0
        self.flow_target = 0.0
        self.pid_configured = False
        self._directories: list[Any] = []
        self._analysis: Any = None
        self._clock, self._sleep = clock, sleeper

    def _bind(self, name: str, arguments: list[Any]) -> Any:
        function = getattr(self.library, name)
        function.argtypes = arguments
        function.restype = ct.c_int32
        return function

    def _call(self, name: str, *arguments: Any) -> None:
        code = int(getattr(self.library, name)(*arguments))
        if code:
            # Preserve signs: positive 8007 was observed on this MK4; -8007
            # means an incompatible MUX, not a communication timeout.
            retryable = code in {
                8007,
                -8000,
                -8030,
                -8033,
                -1073807339,
                -1073807194,
                -1073807346,
                -1073807343,
            }
            kind = ElveflowConnectionError if retryable else ElveflowError
            raise kind(f"{name} returned SDK error {code}")

    def initialize(self) -> None:
        """Load dependencies, validate the library, and initialize stopped output."""
        if self.library is None:
            if (
                os.getenv("PYTEST_RUNNING") == "1"
                or "PYTEST_CURRENT_TEST" in os.environ
            ):
                raise ElveflowError("Real Elveflow SDK access is forbidden in pytest")
            if sys.platform != "win32":
                raise ElveflowError("The Elveflow SDK backend requires Windows")
            sdk = Path(self.config.sdk_path).resolve(strict=True)
            runtime = Path(self.config.runtime_directory).resolve(strict=True)
            if self.config.mkl_debug_cpu_type:
                os.environ["MKL_DEBUG_CPU_TYPE"] = self.config.mkl_debug_cpu_type
            self._directories = [
                os.add_dll_directory(str(sdk.parent)),
                os.add_dll_directory(str(runtime)),
            ]
            self._analysis = ct.CDLL(str(runtime / "lvanlys.dll"))
            self.library = ct.CDLL(str(sdk))
        i32, u16, double = ct.c_int32, ct.c_uint16, ct.c_double
        self._bind("LVDLLStatus", [ct.c_char_p, ct.c_int, ct.c_void_p])
        self._bind(
            "OB1_Initialization",
            [ct.c_char_p, u16, u16, u16, u16, ct.POINTER(i32)],
        )
        self._bind("OB1_Destructor", [i32])
        self._bind("OB1_Set_Press", [i32, i32, double])
        self._bind("OB1_Set_Sens", [i32, i32, double])
        self._bind("OB1_Add_Sens", [i32, i32, u16, u16, u16, u16, double])
        self._bind("OB1_Get_Data", [i32, i32, ct.POINTER(double), ct.POINTER(double)])
        self._bind("PID_Add_Remote", [i32, i32, i32, i32, double, double, i32])
        self._bind("PID_Set_Running_Remote", [i32, i32, i32])
        self._bind("PID_Set_Params_Remote", [i32, i32, i32, double, double])
        message = ct.create_string_buffer(2048)
        code = self.library.LVDLLStatus(message, len(message), None)
        if code:
            raise ElveflowError(
                f"LVDLLStatus {code}: {message.value.decode(errors='replace')}"
            )
        self._call(
            "OB1_Initialization",
            self.config.port.encode("ascii"),
            0,
            0,
            0,
            0,
            ct.byref(self.identifier),
        )
        if self.identifier.value < 0:
            raise ElveflowError("SDK returned an invalid instrument ID")
        self._call("OB1_Set_Press", self.identifier, 1, 0.0)
        # Type 6 = 5000 uL/min. Digital, water calibration, existing resolution 0.
        self._call("OB1_Add_Sens", self.identifier, 1, 6, 1, 0, 0, 0.0)
        # Initialization can initially expose all-zero SDK buffers before the
        # remote acquisition supplies measurements from the instrument.
        self._sleep(3.0)
        self._call(
            "PID_Add_Remote",
            self.identifier,
            1,
            self.identifier,
            1,
            self.config.gain_p,
            self.config.gain_i,
            0,
        )
        self.pid_configured = True
        self.stop()

    def stop(self) -> None:
        """Disable feedback, then apply zero pressure, attempting both operations."""
        errors = []
        if self.pid_configured:
            try:
                self._call("PID_Set_Running_Remote", self.identifier, 1, 0)
            except ElveflowError as error:
                errors.append(error)
        try:
            self._call("OB1_Set_Press", self.identifier, 1, 0.0)
        except ElveflowError as error:
            errors.append(error)
        if errors:
            kind = (
                ElveflowConnectionError
                if all(isinstance(error, ElveflowConnectionError) for error in errors)
                else ElveflowError
            )
            raise kind("; ".join(map(str, errors)))
        began = self._clock()
        consecutive = 0
        pressure = math.nan
        while self._clock() - began < self.config.zero_timeout_s:
            pressure, _ = self.read()
            if (
                self._clock() - began >= 0.3
                and math.isfinite(pressure)
                and abs(pressure) <= self.config.zero_pressure_tolerance_mbar
            ):
                consecutive += 1
                if consecutive >= 3:
                    break
            else:
                consecutive = 0
            self._sleep(0.1)
        else:
            raise ElveflowSafetyError(
                f"Zero-pressure readback not confirmed: {pressure} mbar"
            )
        self.mode, self.pressure_target, self.flow_target = "Off", 0.0, 0.0

    def set_pressure(self, pressure_mbar: float) -> None:
        """Set pressure in mbar, with zero stopping either control mode."""
        value = bounded(pressure_mbar, self.config.pressure_limit_mbar, "Pressure")
        self.stop()
        if value:
            self._call("OB1_Set_Press", self.identifier, 1, value)
            self.mode, self.pressure_target = "Pressure", value

    def set_flow(self, flow_ul_min: float) -> None:
        """Request flow in uL/min directly; never convert the target to mL/min."""
        value = bounded(flow_ul_min, self.config.flow_limit_ul_min, "Flow in uL/min")
        self.stop()
        if value:
            # Set_Sens interprets its value as pressure while feedback is disabled.
            # Enable the freshly configured loop first, following the SDK example.
            self._call(
                "PID_Set_Params_Remote",
                self.identifier,
                1,
                1,
                self.config.gain_p,
                self.config.gain_i,
            )
            self._call("PID_Set_Running_Remote", self.identifier, 1, 1)
            self._call("OB1_Set_Sens", self.identifier, 1, value)
            self.mode, self.flow_target = "Flow", value

    def set_gains(self, p: float, i: float) -> None:
        """Change gains while stopped and reset accumulated integral error."""
        if self.mode != "Off":
            raise ElveflowError("Stop output before changing PI gains")
        p, i = bounded(p, 1000, "P gain"), bounded(i, 1000, "I gain")
        self._call("PID_Set_Params_Remote", self.identifier, 1, 1, p, i)
        self.config = replace(self.config, gain_p=p, gain_i=i)

    def read(self) -> tuple[float, float]:
        """Return cached SDK pressure in mbar and flow in uL/min."""
        if self._real_hardware and self._clock() - self._last_port_check >= 1:
            from serial.tools.list_ports import comports

            # Get_Data can succeed against the SDK cache after USB removal.
            # Enumerate without opening any other instrument's serial port.
            if self.config.port.upper() not in {
                port.device.upper() for port in comports()
            }:
                raise ElveflowConnectionError(
                    f"Configured OB1 port {self.config.port} is absent"
                )
            self._last_port_check = self._clock()
        pressure, flow = ct.c_double(), ct.c_double()
        self._call(
            "OB1_Get_Data", self.identifier, 1, ct.byref(pressure), ct.byref(flow)
        )
        return pressure.value, flow.value

    def close(self) -> None:
        """Stop and destroy the session, preserving shutdown errors."""
        errors = []
        if self.identifier.value >= 0:
            try:
                self.stop()
            except ElveflowError as error:
                errors.append(str(error))
            try:
                self._call("OB1_Destructor", self.identifier)
            except ElveflowError as error:
                errors.append(str(error))
            finally:
                self.identifier.value = -1
        for directory in self._directories:
            directory.close()
        self._directories.clear()
        if errors:
            raise ElveflowError("; ".join(errors))


class SimulatedSession:
    """Simulate the adapter's units and control state without loading a DLL."""

    def __init__(self, config: ElveflowConfig) -> None:
        self.config = config
        self.mode = "Off"
        self.pressure_target = self.flow_target = 0.0
        self._flow = 0.0
        self._last = monotonic()

    def initialize(self) -> None:
        """Start stopped."""
        self.stop()

    def stop(self) -> None:
        """Stop both simulated outputs."""
        self.mode = "Off"
        self.pressure_target = self.flow_target = self._flow = 0.0

    def set_pressure(self, pressure_mbar: float) -> None:
        """Apply simulated pressure in mbar."""
        value = bounded(pressure_mbar, self.config.pressure_limit_mbar, "Pressure")
        self.stop()
        if value:
            self.mode, self.pressure_target = "Pressure", value

    def set_flow(self, flow_ul_min: float) -> None:
        """Apply a simulated flow target in uL/min."""
        value = bounded(flow_ul_min, self.config.flow_limit_ul_min, "Flow in uL/min")
        self.stop()
        if value:
            self.mode, self.flow_target = "Flow", value

    def set_gains(self, p: float, i: float) -> None:
        """Keep the simulator's gain contract identical to the SDK contract."""
        if self.mode != "Off":
            raise ElveflowError("Stop output before changing PI gains")
        self.config = replace(self.config, gain_p=p, gain_i=i)

    def read(self) -> tuple[float, float]:
        """Return a first-order simulated response in explicit physical units."""
        now = monotonic()
        target = self.flow_target if self.mode == "Flow" else 10 * self.pressure_target
        self._flow += (target - self._flow) * (1 - math.exp(-(now - self._last)))
        self._last = now
        pressure = self._flow / 10 if self.mode == "Flow" else self.pressure_target
        return pressure, self._flow

    def close(self) -> None:
        """Close stopped."""
        self.stop()


def _sample(session: Any, config: ElveflowConfig, fault: str) -> dict:
    pressure, flow = session.read()
    if not math.isfinite(pressure) or not math.isfinite(flow):
        raise ElveflowSafetyError("Non-finite pressure or flow readback")
    if abs(flow) > SENSOR_FULL_SCALE_UL_MIN:
        raise ElveflowSafetyError("Flow readback exceeds the 5000 uL/min sensor range")
    if session.mode != "Off" and (
        pressure > config.pressure_limit_mbar or abs(flow) > config.flow_limit_ul_min
    ):
        raise ElveflowSafetyError(
            f"Software stop threshold exceeded: {pressure} mbar, {flow} uL/min"
        )
    return {
        "pressure_mbar": pressure,
        "flow_ul_min": flow,
        "pressure_target_mbar": session.pressure_target,
        "flow_target_ul_min": session.flow_target,
        "mode": "Fault" if fault else session.mode,
        "fault": fault,
        "sdk_read_completed_s": monotonic(),
        "physical_freshness": "Unverified" if config.backend == "SDK" else "Simulated",
    }


def _stop_after_failure(session: Any, snapshot: dict, error: Exception) -> dict:
    """Stop after any worker failure, preserving its recovery classification."""
    failure = _failure(error)
    try:
        session.stop()
    except Exception as stop_error:
        failure["message"] += f"; stop unconfirmed: {stop_error}"
    snapshot.update(mode="Fault", fault=failure["message"], **failure)
    return failure


def _worker(connection: Connection, config: ElveflowConfig) -> None:
    """Serialize SDK calls and monitor software limits independently of the GUI."""
    # Spawn may import the CLI's core module. Never share its rotating log file.
    worker_logger = logging.getLogger("pymmcore-plus")
    for handler in list(worker_logger.handlers):
        if isinstance(handler, logging.FileHandler):
            worker_logger.removeHandler(handler)
            handler.close()
    session = (SDKSession if config.backend == "SDK" else SimulatedSession)(config)
    fault, snapshot = "", {}
    try:
        session.initialize()
        snapshot = _sample(session, config, fault)
        connection.send((0, True, snapshot))
        next_poll = monotonic() + config.poll_interval_s
        while True:
            if connection.poll(max(0.0, next_poll - monotonic())):
                request_id, operation, value = connection.recv()
                try:
                    if operation == "shutdown":
                        session.close()
                        connection.send((request_id, True, None))
                        return
                    if fault and operation == "snapshot":
                        connection.send((request_id, True, snapshot))
                        continue
                    if fault and operation not in {"stop", "snapshot"}:
                        raise ElveflowError(fault)
                    if operation == "pressure":
                        session.set_pressure(value)
                    elif operation == "flow":
                        session.set_flow(value)
                    elif operation == "gains":
                        session.set_gains(*value)
                    elif operation == "stop":
                        session.stop()
                    elif operation != "snapshot":
                        raise ElveflowError(f"Unknown operation: {operation}")
                    snapshot.update(_sample(session, config, fault))
                    connection.send((request_id, True, snapshot))
                except Exception as error:
                    failure = _stop_after_failure(session, snapshot, error)
                    fault = failure["message"]
                    connection.send((request_id, False, failure))
            if monotonic() >= next_poll:
                try:
                    snapshot.update(_sample(session, config, fault))
                except Exception as error:
                    fault = _stop_after_failure(session, snapshot, error)["message"]
                next_poll = monotonic() + config.poll_interval_s
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        try:
            connection.send((0, False, _failure(error)))
        except (OSError, EOFError):
            pass
    finally:
        try:
            session.close()
        finally:
            connection.close()


class ElveflowClient:
    """Bound SDK requests and keep native library state outside the main process."""

    def __init__(
        self, config: ElveflowConfig, *, cancelled: threading.Event | None = None
    ) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._request_id = 0
        self._closed = False
        context = mp.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_worker, args=(child, config), daemon=False
        )
        self._process.start()
        child.close()
        try:
            self.initial_snapshot = self._receive(
                0, config.initialization_timeout_s, cancelled=cancelled
            )
        except Exception:
            self._terminate()
            raise
        atexit.register(self.close)

    def _receive(
        self,
        request_id: int,
        timeout_s: float,
        *,
        cancelled: threading.Event | None = None,
    ) -> Any:
        deadline = monotonic() + timeout_s
        while True:
            remaining = deadline - monotonic()
            if cancelled is not None and cancelled.is_set():
                raise ElveflowError("SDK initialization cancelled")
            if remaining <= 0:
                raise ElveflowConnectionError(
                    "SDK worker deadline exceeded; output state unknown"
                )
            try:
                if not self._connection.poll(min(remaining, 0.1)):
                    continue
                received_id, success, value = self._connection.recv()
            except (EOFError, OSError) as error:
                raise ElveflowConnectionError(
                    "SDK worker exited; output state unknown"
                ) from error
            if received_id != request_id:
                continue
            if not success:
                kind = (
                    ElveflowConnectionError
                    if value.get("recoverable")
                    else ElveflowError
                )
                raise kind(value["message"])
            return value

    def request(self, operation: str, value: Any = None) -> Any:
        """Run one serialized request; never retry an uncertain nonzero command."""
        with self._lock:
            if self._closed:
                raise ElveflowConnectionError("SDK worker is closed")
            self._request_id += 1
            try:
                self._connection.send((self._request_id, operation, value))
            except (BrokenPipeError, OSError) as error:
                raise ElveflowConnectionError(
                    "SDK worker unavailable; output state unknown"
                ) from error
            return self._receive(self._request_id, self.config.command_timeout_s)

    def _terminate(self) -> None:
        self._process.join(timeout=1)
        if self._process.is_alive():
            self._process.terminate()
        self._process.join(timeout=2)
        self._connection.close()
        self._closed = True

    @property
    def worker_pid(self) -> int | None:
        """Identify the isolated worker for diagnostics and bench fault injection."""
        return self._process.pid

    def abort(self) -> None:
        """Reap an unresponsive worker; this alone cannot confirm zero pressure."""
        if not self._closed:
            self._terminate()
            atexit.unregister(self.close)

    def close(self) -> None:
        """Request acknowledged stop/destruction before releasing the worker."""
        if self._closed:
            return
        try:
            self.request("shutdown")
        finally:
            self._terminate()
            atexit.unregister(self.close)
