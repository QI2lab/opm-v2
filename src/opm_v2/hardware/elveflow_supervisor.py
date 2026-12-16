"""Recover isolated Elveflow sessions without advancing the fluidics program."""

from __future__ import annotations

import atexit
import json
import logging
import threading
from collections import deque
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from opm_v2.hardware.elveflow_sdk import (
    ElveflowClient,
    ElveflowConfig,
    ElveflowConnectionError,
    ElveflowError,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_LOG = logging.getLogger(__name__)
_PRESSURE_PAUSE_S = 10.0


class ElveflowSupervisor:
    """Monitor pump sessions and resume interrupted program flow.

    The IO lock serializes heartbeat, user commands, and recovery. A separate
    state lock lets STOP revoke the pending output before waiting for that IO
    lock. Property getters read the cache without waiting for vendor calls.
    """

    def __init__(
        self,
        config: ElveflowConfig,
        *,
        client_factory: Callable[..., ElveflowClient] = ElveflowClient,
        stop_requested: Callable[[], bool] | None = None,
        fault_callback: Callable[[str], None] | None = None,
        program_active: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self._factory = client_factory
        self._stop_requested = stop_requested
        self._fault_callback = fault_callback
        self._program_active = program_active or (lambda: False)
        self._io_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._closing = threading.Event()
        self._client: ElveflowClient | None = None
        self._state = "Starting"
        self._desired_flow = 0.0
        self._intent = 0
        self._last: dict = {}
        self._last_good = monotonic()
        self._pause_started: float | None = None
        self._pause_total = 0.0
        self._incidents: deque[float] = deque()
        self._recoveries = self._errors = self._attempts = self._generation = 0
        self._last_failure = ""
        self._output_state = "Unknown"
        self._journal_path = config.event_log_path
        if not self._journal_path and config.backend == "SDK":
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
            self._journal_path = str(Path("reports") / f"elveflow_{stamp}.jsonl")
        try:
            self._client = self._new_client(config)
            self._accept(self._client.initial_snapshot)
            self._state = "Ready"
        except ElveflowConnectionError as error:
            try:
                with self._io_lock:
                    self._recover(error)
            except Exception:
                self._discard_client()
                raise
        except Exception:
            self._discard_client()
            raise
        self._journal("initialized")
        self._thread = threading.Thread(
            target=self._heartbeat, name="Elveflow-heartbeat", daemon=True
        )
        self._thread.start()
        atexit.register(self.close)

    def _journal(self, event: str, **details: Any) -> None:
        if not self._journal_path:
            return
        record = {
            "utc": datetime.now(UTC).isoformat(),
            "monotonic_s": monotonic(),
            "event": event,
            "generation": self._generation,
            "worker_pid": self._client.worker_pid if self._client else None,
            **details,
        }
        try:
            path = Path(self._journal_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
        except OSError:
            _LOG.exception("Could not write Elveflow recovery journal")

    def _new_client(self, config: ElveflowConfig) -> ElveflowClient:
        client = self._factory(config, cancelled=self._closing)
        self._generation += 1
        return client

    def _accept(self, snapshot: dict) -> dict:
        stopped_at = snapshot.get("pressure_stopped_at")
        if snapshot.get("fault"):
            kind = (
                ElveflowConnectionError
                if snapshot.get("recoverable") and stopped_at is None
                else ElveflowError
            )
            raise kind(snapshot["fault"])
        with self._state_lock:
            if stopped_at is not None and self._state == "Ready":
                self._pause_started = stopped_at
                self._state = "Recovering"
                self._last_failure = "Pressure limit reached. Pausing for 10 seconds."
                self._record_incident(stopped_at)
                self._journal("pressure_stop", desired_flow_ul_min=self._desired_flow)
            elif stopped_at is None and "pressure_stopped_at" in self._last:
                self._finish_pause()
                self._state = "Ready"
            self._last = dict(snapshot)
            self._last_good = monotonic()
            self._output_state = snapshot["mode"]
        return snapshot

    def snapshot(self) -> dict:
        """Return nonblocking status, including active-step interruption time."""
        with self._state_lock:
            paused = self._pause_total
            if self._pause_started is not None:
                paused += monotonic() - self._pause_started
            snapshot = dict(self._last)
            snapshot.update(
                connection_state=self._state,
                recovery_pause_s=paused,
                recovery_count=self._recoveries,
                communication_error_count=self._errors,
                recovery_attempt=self._attempts,
                worker_generation=self._generation,
                worker_pid=self._client.worker_pid if self._client else 0,
                last_failure=self._last_failure,
                output_state=self._output_state,
                event_log_path=self._journal_path,
            )
            if self._state in {"Recovering", "Fault"}:
                snapshot.update(mode=self._state, fault=self._last_failure)
            return snapshot

    def _exchange(self, operation: str, value: Any = None) -> dict:
        if self._client is None:
            raise ElveflowConnectionError("No SDK session is connected")
        try:
            if operation == "flow" and self._program_active():
                operation = "program_flow"
            return self._accept(self._client.request(operation, value))
        except Exception:
            with self._state_lock:
                self._output_state = "Unknown"
            raise

    def _finish_pause(self) -> None:
        if self._pause_started is not None:
            self._pause_total += monotonic() - self._pause_started
            self._pause_started = None

    def _revoke_if_cancelled(self) -> bool:
        # UniMMCore holds its device lock during setters. Read an independent
        # cancellation flag so an MDA cancellation can revoke resume even while
        # a property setter is blocked waiting for reconnection.
        try:
            cancelled = self._stop_requested is not None and self._stop_requested()
        except Exception:
            _LOG.exception("Elveflow cancellation callback failed; stopping output")
            cancelled = True
        if cancelled:
            with self._state_lock:
                if self._desired_flow:
                    self._desired_flow = 0.0
                    self._intent += 1
        return cancelled

    def _latch(self, reason: str) -> None:
        with self._state_lock:
            self._desired_flow = 0.0
            self._intent += 1
            self._state = "Fault"
            self._last_failure = reason
            self._output_state = "Unknown"
            self._finish_pause()
        if self._fault_callback is not None:
            try:
                self._fault_callback(reason)
            except Exception:
                _LOG.exception("Elveflow fault callback failed")
        if self._client is not None:
            try:
                result = self._client.request("stop")
                with self._state_lock:
                    self._last = result
                    self._output_state = "Off"
            except ElveflowError as error:
                with self._state_lock:
                    self._last_failure += f"; stop unconfirmed: {error}"
        self._journal("fault", reason=self._last_failure)

    def _discard_client(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
                self._journal("old_session_closed", old_worker_pid=client.worker_pid)
            except ElveflowError as error:
                self._journal("old_stop_unconfirmed", reason=str(error))
                client.abort()

    def _connect_stopped_session(self, deadline: float) -> None:
        """Initialize a replacement within the remaining recovery budget."""
        config = replace(
            self.config,
            initialization_timeout_s=min(
                self.config.initialization_timeout_s,
                max(0.01, deadline - monotonic()),
            ),
        )
        self._client = self._new_client(config)
        self._accept(self._client.initial_snapshot)
        if self._last["mode"] != "Off":
            raise ElveflowError("Reconnected session did not initialize off")
        self._journal("reconnected_at_zero")

    def _restore_flow(self) -> bool:
        """Restore the current target, compensating with STOP if it is revoked."""
        self._revoke_if_cancelled()
        with self._state_lock:
            flow = self._desired_flow
            intent = self._intent
        if self._closing.is_set():
            return False
        if flow and "pressure_stopped_at" in self._exchange("flow", flow):
            raise ElveflowError("Pressure limit reached immediately on restart")
        # STOP can arrive while the vendor is acknowledging resume.
        # Confirm it before declaring the session recovered.
        self._revoke_if_cancelled()
        with self._state_lock:
            revoked = intent != self._intent or self._closing.is_set()
        if revoked:
            self._exchange("stop")
        return bool(flow) and not revoked

    def _record_incident(self, began: float) -> None:
        while self._incidents and (
            began - self._incidents[0] > self.config.recovery_incident_window_s
        ):
            self._incidents.popleft()
        self._incidents.append(began)

    def _resume_after_pressure_stop(self, sample: dict) -> None:
        """Use the heartbeat to keep STOP responsive throughout the pause."""
        if not self._desired_flow:
            self._exchange("stop")
            return
        if not self._program_active():
            raise ElveflowError("Program ended during pressure pause")
        if len(self._incidents) > self.config.recovery_incident_limit:
            raise ElveflowError("Repeated recovery limit reached")
        if (
            sample["sdk_read_completed_s"]
            < sample["pressure_stopped_at"] + _PRESSURE_PAUSE_S
        ):
            return
        if sample["pressure_mbar"] >= self.config.pressure_limit_mbar:
            raise ElveflowError("Pressure still at the limit after 10 seconds")
        if abs(sample["flow_ul_min"]) > self.config.flow_limit_ul_min:
            raise ElveflowError("Flow above the limit after pressure stop")
        if self._restore_flow():
            self._recoveries += 1
            self._journal("pressure_resumed", active_pause_s=self._pause_total)

    def _recover(self, error: ElveflowConnectionError) -> None:
        began = monotonic()
        deadline = began + self.config.recovery_timeout_s
        with self._state_lock:
            self._state = "Recovering"
            self._errors += 1
            self._last_failure = str(error)
            self._output_state = "Unknown"
            if self._desired_flow:
                # Include the failed request's detection/deadline interval.
                self._pause_started = self._last_good
            self._record_incident(began)
        self._journal(
            "recovery_started",
            reason=str(error),
            desired_flow_ul_min=self._desired_flow,
        )
        self._discard_client()
        if not self.config.auto_reconnect or (
            len(self._incidents) > self.config.recovery_incident_limit
        ):
            reason = "Automatic recovery disabled or repeated-failure limit reached"
        else:
            reason = str(error)
            for attempt in range(self.config.recovery_attempts):
                if self._closing.is_set() or monotonic() >= deadline:
                    break
                delay = min(
                    self.config.recovery_backoff_s * 2**attempt,
                    self.config.recovery_max_backoff_s,
                    max(0.0, deadline - monotonic()),
                )
                if self._closing.wait(delay) or monotonic() >= deadline:
                    break
                self._attempts += 1
                self._journal("reconnect_attempt", attempt=attempt + 1)
                try:
                    self._connect_stopped_session(deadline)
                    resumed = self._restore_flow()
                    if self._closing.is_set():
                        break
                    with self._state_lock:
                        self._finish_pause()
                        self._recoveries += 1
                        self._state = "Ready"
                    self._journal(
                        "recovered",
                        duration_s=monotonic() - began,
                        resumed=resumed,
                        active_pause_s=self._pause_total,
                    )
                    return
                except ElveflowConnectionError as failure:
                    reason = str(failure)
                    with self._state_lock:
                        self._errors += 1
                        self._last_failure = reason
                    self._journal("reconnect_failed", reason=reason)
                    self._discard_client()
                except Exception as failure:
                    reason = str(failure)
                    break  # Configuration and safety failures are not retryable.
        self._latch(f"Recovery exhausted: {reason}")
        raise ElveflowError(self._last_failure)

    def request(self, operation: str, value: Any = None) -> dict:
        """Acknowledge a command, including bounded recovery when necessary."""
        if self._revoke_if_cancelled() and operation == "flow":
            raise ElveflowError("Experiment cancelled before starting output")
        with self._state_lock:
            if self._closing.is_set():
                raise ElveflowError("The Elveflow supervisor is closed")
            if operation == "flow":
                if self._state != "Ready":
                    raise ElveflowError("Nonzero output requires a ready session")
                self._desired_flow = float(value)
                self._intent += 1
            elif operation == "stop":
                self._desired_flow = 0.0
                self._intent += 1
            intent = self._intent
        with self._io_lock:
            if self._closing.is_set():
                raise ElveflowError("The Elveflow supervisor is closed")
            if self._state == "Fault":
                if operation == "stop" and self._client is not None:
                    # A zero request never clears a latched safety/exhaustion fault.
                    result = self._client.request("stop")
                    with self._state_lock:
                        self._last = result
                        self._output_state = "Off"
                    return self.snapshot()
                raise ElveflowError(self._last_failure)
            if operation == "flow" and intent != self._intent:
                raise ElveflowError("Output request superseded by STOP")
            try:
                sample = self._exchange(operation, value)
                if "pressure_stopped_at" in sample:
                    self._resume_after_pressure_stop(sample)
                if self._revoke_if_cancelled() and operation == "flow":
                    self._exchange("stop")
            except ElveflowConnectionError as error:
                if self._state == "Recovering":
                    self._latch(str(error))
                    raise
                self._recover(error)
                if operation == "gains":
                    try:
                        self._exchange(operation, value)
                    except Exception as failure:
                        self._latch(str(failure))
                        raise
            except Exception as error:
                self._latch(str(error))
                raise
            if operation == "gains":
                self.config = replace(self.config, gain_p=value[0], gain_i=value[1])
            if operation not in {"snapshot", "gains"}:
                self._journal("command", operation=operation, value=value)
            return self.snapshot()

    def _heartbeat(self) -> None:
        delay = self.config.heartbeat_interval_s
        while not self._closing.wait(delay):
            delay = self.config.heartbeat_interval_s
            if self._state == "Fault":
                continue
            try:
                # No GUI polling or image acquisition is required for monitoring.
                cancelled = self._revoke_if_cancelled()
                status = self.request(
                    "stop" if cancelled and self._output_state != "Off" else "snapshot"
                )
                if "pressure_stopped_at" in status:
                    resume_at = status["pressure_stopped_at"] + _PRESSURE_PAUSE_S
                    delay = min(delay, max(0.0, resume_at - monotonic()))
            except Exception:
                pass  # request() either recovered or latched and journaled the fault.

    def check(self) -> dict:
        """Probe the worker before completing a timed fluidics step."""
        return self.request("snapshot")

    def close(self) -> None:
        """Revoke resumption immediately, then stop and release the SDK worker."""
        with self._state_lock:
            if self._closing.is_set():
                return
            self._desired_flow = 0.0
            self._intent += 1
            self._closing.set()
        try:
            with self._io_lock:
                client, self._client = self._client, None
                if client is not None:
                    client.close()
                with self._state_lock:
                    self._finish_pause()
                    self._last.update(
                        mode="Off",
                        flow_target_ul_min=0.0,
                    )
                    self._state, self._output_state = "Disconnected", "Off"
        except Exception as error:
            with self._state_lock:
                self._state, self._output_state = "Fault", "Unknown"
                self._last_failure = f"Shutdown unconfirmed: {error}"
            raise
        finally:
            self._thread.join(timeout=1)
            atexit.unregister(self.close)
            self._journal("closed")
