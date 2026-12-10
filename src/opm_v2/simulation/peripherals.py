"""Simulated Picard shutter SDK."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class DeviceSignal:
    """Synchronous callback interface matching a Picard SDK event."""

    def __init__(self) -> None:
        """Initialize an event without listeners."""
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
        """Initialize a disconnected, closed shutter."""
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
        """Apply and acknowledge a shutter state over the simulated connection."""
        if not self.IsConnected:
            raise UsbError("Shutter is disconnected")
        self._state = value
        self.StateChanged.emit(self, SimpleNamespace(State=value))


class UsbError(RuntimeError):
    """Simulated Picard USB exception."""


class PicardDriver(SimpleNamespace):
    """Provide the Picard SDK's device constructor and state enumeration."""

    def __init__(self, device: PicardDevice | None = None) -> None:
        """Expose the SDK interface for the supplied or newly created shutter."""
        self.device = device if device is not None else PicardDevice()
        super().__init__(
            Shutter=lambda: self.device,
            ShutterState=SimpleNamespace(Open="Open", Closed="Closed"),
            UsbDeviceException=UsbError,
        )
