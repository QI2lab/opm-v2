"""Simulated shutter, fluidics handshake, and pump serial interfaces."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any


class DeviceSignal:
    """Synchronous callback interface matching a Picard SDK event."""

    def __init__(self) -> None:
        self.callbacks: list = []

    def __iadd__(self, callback: Any) -> DeviceSignal:
        """Register a callback using the SDK event syntax."""
        self.callbacks.append(callback)
        return self

    def emit(self, sender: Any, args: Any) -> None:
        """Notify the registered SDK listeners."""
        for callback in self.callbacks:
            callback(sender, args)


class PicardDevice:
    """USB shutter device retaining the acknowledged state."""

    def __init__(self) -> None:
        self.StateChanged = DeviceSignal()
        self.IsConnected = False
        self._state = "Closed"

    def Open(self, _identifier: int | None) -> None:
        """Connect to the simulated shutter."""
        self.IsConnected = True

    @property
    def State(self) -> str:
        """Return the acknowledged device state."""
        return self._state

    @State.setter
    def State(self, value: str) -> None:
        if not self.IsConnected:
            raise UsbError("Shutter is disconnected")
        self._state = value
        self.StateChanged.emit(self, SimpleNamespace(State=value))


class UsbError(RuntimeError):
    """Simulated Picard USB exception."""


class PicardDriver(SimpleNamespace):
    """Provide the Picard SDK's device constructor and state enumeration."""

    def __init__(self, device: PicardDevice | None = None) -> None:
        self.device = device if device is not None else PicardDevice()
        super().__init__(
            Shutter=lambda: self.device,
            ShutterState=SimpleNamespace(Open="Open", Closed="Closed"),
            UsbDeviceException=UsbError,
        )


class FirmataPin:
    """Digital pin with input reporting and edge-triggered acknowledgement."""

    def __init__(self, board: FirmataBoard) -> None:
        self.board = board
        self.value = False
        self.callback: Any = None
        self.reporting = False

    def write(self, value: bool) -> None:
        """Notify the fluidics controller on a falling edge."""
        if self.value and not value:
            self.board.pending_ack = True
        self.value = bool(value)

    def register_callback(self, callback: Any) -> None:
        """Register the acknowledgement input callback."""
        self.callback = callback

    def enable_reporting(self) -> None:
        """Enable input event delivery."""
        self.reporting = True


class FirmataBoard:
    """Deliver an OB1 acknowledgement only after a complete output pulse."""

    pin_type = FirmataPin

    def __init__(self, _port: str = "") -> None:
        self.output = self.pin_type(self)
        self.input = self.pin_type(self)
        self.pending_ack = False
        self.closed = False
        self.interval_ms = 1000

    def get_pin(self, location: str) -> FirmataPin:
        """Return the requested digital input or output."""
        return self.output if location.endswith(":o") else self.input

    def setSamplingInterval(self, interval: int) -> None:
        """Configure the input sampling interval."""
        self.interval_ms = interval

    def iterate(self) -> None:
        """Deliver a pending acknowledgement to the enabled input."""
        if not self.pending_ack or not self.input.reporting:
            raise RuntimeError("Simulated OB1 has not been triggered")
        self.pending_ack = False
        self.input.callback(1)

    def exit(self) -> None:
        """Release the simulated board after its output returns low."""
        assert not self.output.value
        self.closed = True


class PumpSerial:
    """Emulate the pump's byte-level address, ACK, and response protocol."""

    identification = "SIMULATED APUMP"

    def __init__(self, **_settings: Any) -> None:
        self.replies: deque[bytes] = deque()
        self.pending: deque[bytes] = deque()
        self.buffer: str | None = None
        self.speed = 0.0
        self.forward = True
        self.remote = False
        self.closed = False

    def write(self, data: bytes) -> None:
        """Process a serial command byte and queue the device response."""
        assert isinstance(data, bytes) and len(data) == 1
        if data[0] & 0x80:
            self.replies.append(data)
        elif data == b"\n":
            self.buffer = ""
            self.replies.append(b"\x06")
        elif self.buffer is not None:
            if data == b"\r":
                command, self.buffer = self.buffer, None
                self._command(command)
            else:
                self.buffer += data.decode("ascii")
            self.replies.append(b"\x06")
        elif data in {b"%", b"R"}:
            sign = " " if self.speed == 0 else "+" if self.forward else "-"
            message = (
                self.identification
                if data == b"%"
                else f"{sign}{self.speed:.2f}{'R' if self.remote else 'K'}"
            ).encode("ascii")
            self.pending = deque(bytes([byte]) for byte in message[:-1])
            self.pending.append(bytes([message[-1] | 0x80]))
            self.replies.append(self.pending.popleft())
        elif data == b"\x06" and self.pending:
            self.replies.append(self.pending.popleft())
        else:
            raise ValueError(f"Unexpected pump byte: {data!r}")

    def _command(self, command: str) -> None:
        if command in {"SR", "SK"}:
            self.remote = command == "SR"
        elif command in {"K>", "K<"}:
            self.forward = command == "K>"
        elif command.startswith("R") and command[1:].isdigit():
            self.speed = int(command[1:]) / 100
        else:
            raise ValueError(f"Unexpected pump command: {command}")

    def read(self) -> bytes:
        """Read the next response byte."""
        return self.replies.popleft() if self.replies else b""

    def close(self) -> None:
        """Close the simulated serial connection."""
        self.closed = True
