"""Hamilton MVP driver adapted from QI2lab/merfish3d-wfacq.

Source: adf691109611fcd4348607edc52421ea9fc7a347, hardware/HamiltonMVP.py.
Original serial API and simulation are retained. OPM adds bounded, cancellable
motion waits and strict validation. See LICENSE.HamiltonMVP for the MIT license.
"""

# ruff: noqa: ANN001, ANN201, ANN204

# ----------------------------------------------------------------------------------------
# A basic class for serial interface with a series of daisy chained Hamilton MVP devices
# ----------------------------------------------------------------------------------------
# Jeff Moffitt
# 12/17/13
# jeffmoffitt@gmail.com
#
# TODO: Simulated port should be in a different class
# ----------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------
# Import
# ----------------------------------------------------------------------------------------
import time

from opm_v2.hardware.AbstractValve import AbstractValve


class ValveOperationCancelled(RuntimeError):
    """A software-controlled valve operation was cancelled."""


# ----------------------------------------------------------------------------------------
# HamiltonMVP Class Definition
# ----------------------------------------------------------------------------------------
class HamiltonMVP(AbstractValve):
    """Control or simulate the original daisy-chained Hamilton MVP devices."""

    def __init__(
        self,
        com_port="",
        num_simulated_valves=0,
        verbose=False,
        *,
        move_timeout_s=30.0,
        stop_requested=None,
    ):
        """Create a real or simulated Hamilton MVP valve chain.

        Parameters
        ----------
        com_port : str, optional
            Serial port for the valve chain.
        num_simulated_valves : int, optional
            Number of simulated valves to expose.
        verbose : bool, optional
            Whether to print verbose serial diagnostics.
        """
        self.move_timeout_s = float(move_timeout_s)
        self._stop_requested = stop_requested or (lambda: False)
        self._discovering = True
        # Define attributes
        self.com_port = com_port
        self.verbose = verbose
        self.num_simulated_valves = num_simulated_valves

        # Determine simulation mode
        self.simulate = self.num_simulated_valves > 0

        # Create serial port (if not in simulation mode)
        if not self.simulate:
            import serial

            self.serial = serial.Serial(
                port=self.com_port,
                baudrate=9600,
                bytesize=serial.SEVENBITS,
                parity=serial.PARITY_ODD,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.1,
            )

        # Define important serial characters
        self.acknowledge = "\x06"
        self.carriage_return = "\r"
        self.negative_acknowledge = "\x15"
        self.read_length = 64
        self.char_offset = 97  # offset to convert int current_device
        # to ascii addresses (0=a, 1=b, ...)

        # Define valve and port properties
        self.max_valves = 16  # Maximum number of daisy chains
        self.valve_names = []
        self.num_valves = 0
        self.valve_configs = []
        self.max_ports_per_valve = []
        self.current_port = []

        # Configure device
        try:
            self.autoAddress()
            if not self.autoDetectValves():
                raise RuntimeError("No Hamilton MVP valves discovered")
        except Exception:
            self.close()
            raise
        finally:
            self._discovering = False

    # ------------------------------------------------------------------------------------
    # Define Device Addresses: Must be First Command Issued
    # ------------------------------------------------------------------------------------
    def autoAddress(self):
        """Assign serial addresses to the daisy-chained valves."""
        if not self.simulate:
            auto_address_cmd = "1a\r"
            if self.verbose:
                print("Addressing Hamilton Valves")
            self.write(auto_address_cmd)
            self.read()  # Clear buffer
        else:
            print("Simulating Hamilton MVP")

    # ------------------------------------------------------------------------------------
    # Auto Detect and Configure Valves: Devices are detected by acknowledgement of
    # initialization command
    # ------------------------------------------------------------------------------------
    def autoDetectValves(self):
        """Detect attached valves and cache their configuration.

        Returns
        -------
        bool
            ``True`` when at least one valve is initialized successfully.
        """
        if not self.simulate:
            print(
                "----------------------------------------------------------------------"
            )
            print("Opening the Hamilton MVP Valve Daisy Chain")
            print("   " + "COM Port: " + str(self.com_port))
            for valve_ID in range(self.max_valves):  # Loop over all possible valves
                # Generate address character (0=a, 1=b, ...)
                device_address_character = chr(valve_ID + self.char_offset)

                if self.verbose:
                    print(
                        "Looking for device with address: "
                        + str(valve_ID)
                        + "="
                        + device_address_character
                    )

                self.valve_names.append(
                    device_address_character
                )  # Save device characters

                # Send initialization command to valve: if it acknowledges, then it exists
                found_valve = self.initializeValve(valve_ID)
                if found_valve:
                    # Determine valve configuration
                    valve_config = self.howIsValveConfigured(valve_ID)

                    if self.numPortsPerConfiguration(valve_config) > 0:
                        self.valve_configs.append(valve_config)
                        self.max_ports_per_valve.append(
                            self.numPortsPerConfiguration(valve_config)
                        )
                        self.current_port.append(0)

                        if self.verbose:
                            print(
                                "Found "
                                + valve_config
                                + " device at address "
                                + str(valve_ID)
                            )
                else:
                    break

            self.num_valves = len(self.valve_configs)

            if self.num_valves == 0:
                self.valve_names = "0"
                print("Error: no valves discovered")
                return False  # Return failure

            # Display found valves
            print("Found " + str(self.num_valves) + " Hamilton MVP Valves")
            for valve_ID in range(self.num_valves):
                print(
                    "   "
                    + "Device "
                    + self.valve_names[valve_ID]
                    + " is configured with "
                    + self.valve_configs[valve_ID]
                )

            print("Initializing valves...")

            # Wait for final device to stop moving
            for valve_ID in range(self.num_valves):
                self.waitUntilNotMoving(valve_ID, pause_time=0.05)

            return True

        else:  # Simulation code
            for valve_ID in range(self.num_simulated_valves):
                self.valve_configs.append(self.howIsValveConfigured(valve_ID))
                self.max_ports_per_valve.append(
                    self.numPortsPerConfiguration(self.howIsValveConfigured(valve_ID))
                )
                self.current_port.append(0)
            self.num_valves = self.num_simulated_valves
            print(
                "Created "
                + str(self.num_simulated_valves)
                + " simulated Hamilton MVP valves"
            )
            return True

    # ------------------------------------------------------------------------------------
    # Change Port Position
    # ------------------------------------------------------------------------------------
    def changePort(self, valve_ID, port_ID, direction=0, wait_until_done=False):
        """Move one valve to the requested port.

        Parameters
        ----------
        valve_ID : int
            Valve index to move.
        port_ID : int
            Destination port index.
        direction : int, optional
            Hamilton rotation direction code.
        wait_until_done : bool, optional
            Whether to block until movement completes.

        Returns
        -------
        bool
            ``True`` when the move command is acknowledged.
        """
        # Check validity if valve and port IDs
        if not self.isValidValve(valve_ID):
            return False
        if not self.isValidPort(valve_ID, port_ID):
            return False

        if not self.simulate:
            # Compose message and increment port_ID (starts at 1)
            message = "LP" + str(direction) + str(port_ID + 1) + "R\r"

            response = self.inquireAndRespond(valve_ID, message)
            if response[0] == "Negative Acknowledge":
                print("Move failed: " + str(response))

            if response[1]:  # Acknowledged move
                self.current_port[valve_ID] = port_ID

            if wait_until_done:
                self.waitUntilNotMoving(valve_ID, pause_time=0.05)

            return response[1]
        else:  ## simulation code
            self.current_port[valve_ID] = port_ID
            return True

    # ------------------------------------------------------------------------------------
    # Close Serial Port
    # ------------------------------------------------------------------------------------
    def close(self):
        """Close the serial backend or simulated valve chain."""
        if not self.simulate:
            self.serial.close()
            if self.verbose:
                print("Closed hamilton valves")
        else:  ## simulation code
            if self.verbose:
                print("Closed simulated hamilton valves")

    # ------------------------------------------------------------------------------------
    # Initialize Port Position of Given Valve
    # ------------------------------------------------------------------------------------
    def initializeValve(self, valve_ID):
        """Initialize one valve and confirm it is reachable.

        Parameters
        ----------
        valve_ID : int
            Valve index to initialize.

        Returns
        -------
        bool
            ``True`` when the valve acknowledges initialization.
        """
        if not self.simulate:
            response = self.inquireAndRespond(
                valve_ID, message="LXR\r", dictionary={}, default=""
            )
            if self.verbose:
                if response[1]:
                    print("Initialized Valve: " + str(valve_ID + 1))
                else:
                    print("Did not find valve: " + str(valve_ID + 1))
            return response[1]
        else:
            return True

    # ------------------------------------------------------------------------------------
    # Basic I/O with Serial Port
    #  This function returns a response tuple used by this class
    #     (dictionary entry, affirmative response?, raw response string)
    # ------------------------------------------------------------------------------------
    def inquireAndRespond(self, valve_ID, message, dictionary=None, default="Unknown"):
        """Send one valve command and decode the returned response.

        Parameters
        ----------
        valve_ID : int
            Valve index to address.
        message : str
            Command string without the address prefix.
        dictionary : dict or None, optional
            Response lookup table.
        default : str, optional
            Fallback label when the response is unknown.

        Returns
        -------
        tuple[Any, bool, str]
            Decoded response, acknowledgement flag, and raw response string.
        """
        # Check if the valve_ID valve is initialized
        if dictionary is None:
            dictionary = {}
        if not self.isValidValve(valve_ID):
            return ("", False, "")

        # Prepend address of provided valve (0=a, 1=b, ...)
        message = self.valve_names[valve_ID] + message

        # Write message and read response
        self.write(message)
        response = self.read()

        # Accept the legacy XOFF delimiter as well as CR-terminated replies.
        # Some controllers echo commands; neither an echo nor an empty reply
        # constitutes an acknowledgement.
        actual_response = response
        echo = message.rstrip("\r")
        if actual_response.startswith(echo):
            actual_response = actual_response[len(echo) :]
        actual_response = actual_response.strip("\r\n\x13")

        # Accept both ASCII NAK and the legacy 0x21 response.
        if actual_response in (self.negative_acknowledge, "\x21"):
            return ("Negative Acknowledge", False, response)

        # Queries need a value after the ACK. Commands only need the ACK.
        if dictionary:
            actual_response = actual_response.removeprefix(self.acknowledge)
        elif actual_response == self.acknowledge:
            return ("Acknowledge", True, response)

        # Parse provided dictionary with response
        return_value = dictionary.get(actual_response, default)
        if return_value == default:
            return (default, False, response)
        else:
            return (return_value, True, response)

    # ------------------------------------------------------------------------------------
    # Generate Default Port Names
    # ------------------------------------------------------------------------------------
    def getDefaultPortNames(self, valve_ID):
        """Return default port labels for one valve.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        list[str] or str
            Default port labels, or an empty string for invalid valves.
        """
        if not self.isValidValve(valve_ID):
            return ""
        default_names = []
        for port_ID in range(self.max_ports_per_valve[valve_ID]):
            default_names.append("Port " + str(port_ID + 1))
        return default_names

    # ------------------------------------------------------------------------------------
    # Generate Rotation Direction Labels
    # ------------------------------------------------------------------------------------
    def getRotationDirections(self, valve_ID):
        """Return human-readable rotation direction labels.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        tuple[str, str] or str
            Rotation direction labels, or an empty string for invalid valves.
        """
        if not self.isValidValve(valve_ID):
            return ""
        return ("Clockwise", "Counter Clockwise")

    # ------------------------------------------------------------------------------------
    # Get Valve Status
    # ------------------------------------------------------------------------------------
    def getStatus(self, valve_ID):
        """Return the current port and movement state for one valve.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        tuple[Any, bool]
            Current port label and movement flag.
        """
        return (self.whereIsValve(valve_ID), not self.isMovementFinished(valve_ID))

    # ------------------------------------------------------------------------------------
    # Poll Valve Configuration
    # ------------------------------------------------------------------------------------
    def howIsValveConfigured(self, valve_ID):
        """Return the port configuration string for one valve.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        str
            Port configuration string.
        """
        if not self.simulate:
            response = self.inquireAndRespond(
                valve_ID,
                message="LQT\r",
                dictionary={
                    "2": "8 ports",
                    "3": "6 ports",
                    "4": "3 ports",
                    "5": "2 ports @180",
                    "6": "2 ports @90",
                    "7": "4 ports",
                },
                default="Unknown response",
            )
            return response[0]
        else:  ## simulation code
            return "8 ports"

    # ------------------------------------------------------------------------------------
    # Determine number of active valves
    # ------------------------------------------------------------------------------------
    def howManyValves(self):
        """Return the number of discovered valves.

        Returns
        -------
        int
            Number of discovered valves.
        """
        return self.num_valves

    # ------------------------------------------------------------------------------------
    # Poll Movement of Valve
    # ------------------------------------------------------------------------------------
    def isMovementFinished(self, valve_ID):
        """Return whether a valve has finished moving.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        Any
            Movement-finished status.
        """
        if not self.simulate:
            response = self.inquireAndRespond(
                valve_ID,
                message="F\r",
                dictionary={"*": False, "N": False, "Y": True},
                default="Unknown response",
            )
            if not response[1]:
                raise RuntimeError(f"Invalid Hamilton motion response: {response[2]!r}")
            return response[0]
        else:  ## simulation code
            return True

    # ------------------------------------------------------------------------------------
    # Poll Overload Status of Valve
    # ------------------------------------------------------------------------------------
    def isValveOverloaded(self, valve_ID):
        """Return overload status for one valve.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        Any
            Overload status payload.
        """
        if not self.simulate:
            return self.inquireAndRespond(
                valve_ID,
                message="G\r",
                dictionary={"*": False, "N": False, "Y": True},
                default="Unknown response",
            )
        else:  ## simulation code
            return ("N", False, "Simulation")

    # ------------------------------------------------------------------------------------
    # Check if Port is Valid
    # ------------------------------------------------------------------------------------
    def isValidPort(self, valve_ID, port_ID):
        """Return whether a port index is valid for a valve.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.
        port_ID : int
            Port index to validate.

        Returns
        -------
        bool
            ``True`` when the port index is valid.
        """
        if not self.isValidValve(valve_ID):
            return False
        elif not (0 <= port_ID < self.max_ports_per_valve[valve_ID]):
            if self.verbose:
                print(str(port_ID) + " is not a valid port on valve " + str(valve_ID))
            return False
        else:
            return True

    # ------------------------------------------------------------------------------------
    # Check if Valve is Valid
    # ------------------------------------------------------------------------------------
    def isValidValve(self, valve_ID):
        """Return whether a valve index is valid for the chain.

        Parameters
        ----------
        valve_ID : int
            Valve index to validate.

        Returns
        -------
        bool
            ``True`` when the valve index is valid.
        """
        limit = self.max_valves if self._discovering else self.num_valves
        if not (0 <= valve_ID < limit):
            if self.verbose:
                print(str(valve_ID) + " is not a valid valve")
            return False
        else:
            return True

    # ------------------------------------------------------------------------------------
    # Convert Port Configuration String to Number of Ports
    # ------------------------------------------------------------------------------------
    def numPortsPerConfiguration(self, configuration_string):
        """Return the port count for a Hamilton configuration label.

        Parameters
        ----------
        configuration_string : str
            Hamilton configuration label.

        Returns
        -------
        int
            Number of ports for the configuration.
        """
        return {
            "8 ports": 8,
            "6 ports": 6,
            "3 ports": 3,
            "2 ports @180": 2,
            "2 ports @90": 2,
            "4 ports": 4,
        }.get(configuration_string, 0)

    # ------------------------------------------------------------------------------------
    # Read from Serial Port
    # ------------------------------------------------------------------------------------
    def read(self):
        """Read a response string from the serial backend.

        Returns
        -------
        str
            Raw response string.
        """
        response = self.serial.read(self.read_length).decode()
        if self.verbose:
            print("Received: " + str((response, "")))
        return response

    # ------------------------------------------------------------------------------------
    # Reset Chain: Readdress and redetect valves
    # ------------------------------------------------------------------------------------
    def resetChain(self):
        """Reset cached valve state and rediscover the chain."""
        # Reset device configuration
        self.valve_names = []
        self.num_valves = 0
        self.valve_configs = []
        self.max_ports_per_valve = []
        self.current_port = []
        self._discovering = True

        # Configure Device
        self.autoAddress()
        self.autoDetectValves()

    # ------------------------------------------------------------------------------------
    # Halt Hamilton Class Until Movement is Finished
    # ------------------------------------------------------------------------------------
    def waitUntilNotMoving(self, valve_ID, pause_time=1):
        """Block until the requested valve finishes moving.

        Parameters
        ----------
        valve_ID : int
            Valve index to wait on.
        pause_time : float, optional
            Poll interval in seconds.
        """
        deadline = time.monotonic() + self.move_timeout_s
        while True:
            if self._stop_requested():
                raise ValveOperationCancelled("Hamilton valve move cancelled")
            if self.isMovementFinished(valve_ID) is True:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Hamilton valve {valve_ID} did not finish moving")
            time.sleep(min(pause_time, 0.05))

    # ------------------------------------------------------------------------------------
    # Poll Valve Configuration
    # ------------------------------------------------------------------------------------
    def whatIsValveConfiguration(self, valve_ID):
        """Return the cached configuration string for one valve.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        str
            Cached configuration string.
        """
        if not self.isValidValve(valve_ID):
            return ""
        else:
            return self.valve_configs[valve_ID]

    # ------------------------------------------------------------------------------------
    # Poll Valve Location
    # ------------------------------------------------------------------------------------
    def whereIsValve(self, valve_ID):
        """Return the current port label for one valve.

        Parameters
        ----------
        valve_ID : int
            Valve index to inspect.

        Returns
        -------
        str
            Current port label.
        """
        if not self.simulate:
            response = self.inquireAndRespond(
                valve_ID,
                message="LQP\r",
                dictionary={
                    "1": "Port 1",
                    "2": "Port 2",
                    "3": "Port 3",
                    "4": "Port 4",
                    "5": "Port 5",
                    "6": "Port 6",
                    "7": "Port 7",
                    "8": "Port 8",
                },
                default="Unknown Port",
            )
            return response[0]
        else:  ## simulation code
            return {
                "1": "Port 1",
                "2": "Port 2",
                "3": "Port 3",
                "4": "Port 4",
                "5": "Port 5",
                "6": "Port 6",
                "7": "Port 7",
                "8": "Port 8",
            }.get(str(self.current_port[valve_ID] + 1))

    # ------------------------------------------------------------------------------------
    # Write to Serial Port
    # ------------------------------------------------------------------------------------
    def write(self, message):
        """Write one command string to the serial backend.

        Parameters
        ----------
        message : str
            Command string to send.
        """
        self.serial.write(message.encode())
        if self.verbose:
            print("Wrote: " + message[:-1])  # Display all but final carriage return


# ----------------------------------------------------------------------------------------
# Test/Demo of Class
# ----------------------------------------------------------------------------------------
if __name__ == "__main__":
    hamilton = HamiltonMVP(verbose=True)

    for valve_ID in range(hamilton.howManyValves()):
        text = "Valve " + str(valve_ID + 1)
        text = " is configured with " + hamilton.howIsValveConfigured(valve_ID)

    hamilton.close()

#
# The MIT License
#
# Copyright (c) 2013 Zhuang Lab, Harvard University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
