#!/usr/bin/python
"""Control a Gibson peristaltic pump with an in-memory simulation backend."""

from __future__ import annotations

# ----------------------------------------------------------------------------------------
# The basic I/O class for a Gibson peristaltic pump
# ----------------------------------------------------------------------------------------
# Modified by qi2lab (Douglas Shepherd)
# 2025/02
# douglas.shepherd@asu.edu
#
# Original code:
# George Emanuel with modifications by Jeff Moffitt
# 11/16/15
# jeffmoffitt@gmail.com
# ----------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------
# Import
# ----------------------------------------------------------------------------------------
import serial

acknowledge = "\x06"
start = "\x0a"
stop = "\x0d"

_instance_pump = None


# ----------------------------------------------------------------------------------------
# GlisonMP3 Class Definition
# ----------------------------------------------------------------------------------------
class APump:
    """Control a peristaltic pump through its serial command protocol."""

    @classmethod
    def instance(cls) -> APump:
        """Return the process-wide pump instance.

        Returns
        -------
        APump
            Existing initialized instance.

        Raises
        ------
        RuntimeError
            If no pump has been initialized by the application.
        """
        global _instance_pump
        if _instance_pump is None:
            raise RuntimeError("APump must be initialized before instance()")
        return _instance_pump

    @classmethod
    def reset_instance(cls) -> None:
        """Release the process singleton reference for controlled teardown."""
        global _instance_pump
        _instance_pump = None

    def __init__(self, parameters: dict | None = None) -> None:
        """Initialize pump state and its selected backend.

        Parameters
        ----------
        parameters : dict or None
            Pump port, identifier, direction, and simulation settings.

        Raises
        ------
        RuntimeError
            If another pump controller already owns the process singleton.
        """
        parameters = parameters or {}

        # Set the first instance of this class as the global singleton
        global _instance_pump
        if _instance_pump is not None:
            raise RuntimeError("APump is already initialized; use instance()")

        # Define attributes
        self.com_port = parameters.get("pump_com_port", "COM3")
        self.pump_ID = parameters.get("pump_ID", 30)
        self.flip_flow_direction = parameters.get("flip_flow_direction", False)

        if parameters.get("simulate_pump", True):
            from opm_v2.simulation.peripherals import PumpSerial

            serial_factory = PumpSerial
        else:
            serial_factory = serial.Serial
        self.serial = serial_factory(
            port=self.com_port,
            baudrate=19200,
            parity=serial.PARITY_EVEN,
            bytesize=serial.EIGHTBITS,
            stopbits=serial.STOPBITS_TWO,
            timeout=0.1,
        )

        self.disconnect()
        self.enableRemoteControl(True)
        self.startFlow(0.0)
        self.identification = self.getIdentification()
        _instance_pump = self

    def getIdentification(self) -> str:
        """Read the pump identification string.

        Returns
        -------
        str
            Pump identification response.
        """
        return self.sendImmediate(self.pump_ID, "%")

    def enableRemoteControl(self, remote: bool) -> None:
        """Enable or disable remote pump control.

        Parameters
        ----------
        remote : bool
            Requested remote-control state.
        """
        self.sendBuffered(self.pump_ID, "SR" if remote else "SK")

    def readDisplay(self) -> str:
        """Read the pump display.

        Returns
        -------
        str
            Pump display response.
        """
        return self.sendImmediate(self.pump_ID, "R")

    def getStatus(self) -> tuple[str, float, str, str, str, str]:
        """Decode the current pump status.

        Returns
        -------
        tuple
            Flow status, speed, direction, control mode, auto-start state,
            and error state.
        """
        message = self.readDisplay()

        forward, reverse = ("-", "+") if self.flip_flow_direction else ("+", "-")
        direction = {" ": "Not Running", forward: "Forward", reverse: "Reverse"}.get(
            message[0], "Unknown"
        )

        status = "Stopped" if direction == "Not Running" else "Flowing"

        control = {"K": "Keypad", "R": "Remote"}.get(message[-1], "Unknown")

        auto_start = "Disabled"

        speed = float(message[1:-1])

        return (status, speed, direction, control, auto_start, "No Error")

    def close(self) -> None:
        """Disable remote control and close the serial connection."""
        self.enableRemoteControl(False)
        self.serial.close()

    def setFlowDirection(self, forward: bool) -> None:
        """Set the pump flow direction.

        Parameters
        ----------
        forward : bool
            ``True`` for forward flow and ``False`` for reverse flow.
        """
        direction = "K>" if forward != self.flip_flow_direction else "K<"
        self.sendBuffered(self.pump_ID, direction)

    def setSpeed(self, rotation_speed: float) -> None:
        """Set pump rotation speed.

        Parameters
        ----------
        rotation_speed : float
            Rotation speed between 0 and 48.
        """
        if rotation_speed >= 0 and rotation_speed <= 48:
            rotation_int = int(rotation_speed * 100)
            self.sendBuffered(self.pump_ID, f"R{rotation_int:04d}")

    def startFlow(self, speed: float, direction: str = "Forward") -> None:
        """Start flow at a requested speed and direction.

        Parameters
        ----------
        speed : float
            Rotation speed between 0 and 48.
        direction : str
            ``"Forward"`` or ``"Reverse"``.
        """
        self.setSpeed(speed)
        self.setFlowDirection(direction == "Forward")

    def stopFlow(self) -> bool:
        """Stop pump flow.

        Returns
        -------
        bool
            ``True`` after the stop command is issued.
        """
        self.setSpeed(0.0)
        return True

    def sendImmediate(self, unitNumber: int, command: str) -> str:
        """Send an immediate pump command.

        Parameters
        ----------
        unitNumber : int
            Pump unit identifier.
        command : str
            Immediate command text.

        Returns
        -------
        str
            Pump response.
        """
        self.selectUnit(unitNumber)
        self.sendString(command[0])
        newCharacter = self.getResponse()
        response = ""
        while not (ord(newCharacter) & 0x80):
            response += newCharacter.decode()
            self.sendString(acknowledge)
            newCharacter = self.getResponse()

        response += chr(ord(newCharacter) & ~0x80)
        self.disconnect()

        return response

    def sendBuffered(self, unitNumber: int, command: str) -> None:
        """Send a buffered pump command.

        Parameters
        ----------
        unitNumber : int
            Pump unit identifier.
        command : str
            Buffered command text.
        """
        self.selectUnit(unitNumber)
        self.sendAndAcknowledge(start + command + stop)
        self.disconnect()

    def disconnect(self) -> None:
        """End the current pump command session."""
        self.sendAndAcknowledge("\xff")

    def selectUnit(self, unitNumber: int) -> bool:
        """Select a pump unit.

        Parameters
        ----------
        unitNumber : int
            Pump unit identifier.

        Returns
        -------
        bool
            Whether the pump acknowledged the selection.
        """
        devSelect = chr(0x80 | unitNumber)
        self.sendString(devSelect)

        return self.getResponse() == devSelect.encode("latin-1")

    def sendAndAcknowledge(self, string: str) -> None:
        """Send command characters and read each acknowledgement.

        Parameters
        ----------
        string : str
            Command text.
        """
        for char in string:
            self.sendString(char)
            self.getResponse()

    def sendString(self, string: str) -> None:
        """Write text to the serial connection.

        Parameters
        ----------
        string : str
            Text to write.
        """
        self.serial.write(string.encode("latin-1"))

    def getResponse(self) -> bytes:
        """Read a response byte from the serial connection.

        Returns
        -------
        bytes
            Response byte.
        """
        return self.serial.read()
