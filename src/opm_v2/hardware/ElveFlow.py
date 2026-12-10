#!/usr/bin/python
"""Control the Arduino interface to an Elveflow OB1 controller."""

from time import perf_counter

import pyfirmata2

_instance_ob1 = None


class OB1Controller:
    """Control OB1 handshake signals through Arduino pins."""

    @classmethod
    def instance(cls) -> "OB1Controller":
        """Return the process-wide OB1 controller instance.

        Returns
        -------
        OB1Controller
            Existing initialized instance.

        Raises
        ------
        RuntimeError
            If no OB1 controller has been initialized by the application.
        """
        global _instance_ob1
        if _instance_ob1 is None:
            raise RuntimeError("OB1Controller must be initialized before instance()")
        return _instance_ob1

    @classmethod
    def reset_instance(cls) -> None:
        """Release the process singleton reference for controlled teardown."""
        global _instance_ob1
        _instance_ob1 = None

    def __init__(
        self,
        port: str = "COM9",
        to_OB1_pin: int = 7,
        from_OB1_pin: int = 8,
        simulate: bool = False,
    ) -> None:
        """Initialize the Arduino interface to the OB1 controller.

        Parameters
        ----------
        port : str
            Arduino serial port.
        to_OB1_pin : int
            Arduino output pin connected to the OB1.
        from_OB1_pin : int
            Arduino input pin receiving the OB1 acknowledgement.
        simulate : bool
            Whether to use the in-memory backend.

        Raises
        ------
        RuntimeError
            If another OB1 controller already owns the process singleton.
        """
        global _instance_ob1
        if _instance_ob1 is not None:
            raise RuntimeError("OB1Controller is already initialized; use instance()")
        _instance_ob1 = self

        self.port = port
        if simulate:
            from opm_v2.simulation.peripherals import FirmataBoard

            self._board_factory = FirmataBoard
        else:
            self._board_factory = pyfirmata2.Arduino
        self.to_OB1_pin_location = f"d:{to_OB1_pin}:o"
        self.from_OB1_pin_location = f"d:{from_OB1_pin}:i"
        self._from_OB1_pin_high = False
        self.board = None
        self.from_OB1_pin = None
        self.to_OB1_pin = None
        self.polling_rate_ms = 1000

    def init_board(self) -> None:
        """Initialize the Arduino connection and configure OB1 pins."""
        self._from_OB1_pin_high = False
        self.board = self._board_factory(self.port)

        # start polling
        self.set_polling_rate()

        # Configure DO pin to ElveFlow controller
        self.to_OB1_pin = self.board.get_pin(self.to_OB1_pin_location)
        self.to_OB1_pin.write(False)

        # Configure DI pin received from ElveFlow controller
        self.from_OB1_pin = self.board.get_pin(self.from_OB1_pin_location)
        self.from_OB1_pin.register_callback(self._input_callback)
        self.from_OB1_pin.enable_reporting()

    def close_board(self) -> None:
        """Close the Arduino connection and reset pin state."""
        self.to_OB1_pin.write(False)
        self.board.exit()
        self.board = None
        self.from_OB1_pin = None
        self.to_OB1_pin = None
        self._from_OB1_pin_high = False

    def set_polling_rate(self, polling_rate_ms: int = 1000) -> None:
        """Set the Arduino sampling interval.

        The interval should be short enough to observe every OB1 output pulse.

        Parameters
        ----------
        polling_rate_ms : int
            Sampling interval in milliseconds.
        """
        self.polling_rate_ms = polling_rate_ms
        self.board.setSamplingInterval(polling_rate_ms)

    def _input_callback(self, data: float | None = None, verbose: bool = False) -> None:
        """Record an OB1 input-state transition.

        Parameters
        ----------
        data : float or None
            Digital input value supplied by pyfirmata2.
        verbose : bool
            Whether to print received triggers.
        """
        if data == 1:
            self._from_OB1_pin_high = True
            if verbose:
                print("received trigger")
        else:
            self._from_OB1_pin_high = False

    def wait_for_OB1(self) -> None:
        """Wait until the OB1 acknowledgement input goes high."""
        while not self._from_OB1_pin_high:
            self.board.iterate()

        # reset the input to false
        self._from_OB1_pin_high = False

    def trigger_OB1(self, pulse_duration: float = 0.500) -> None:
        """Send a high pulse to the OB1 controller.

        Parameters
        ----------
        pulse_duration : float
            Pulse duration in seconds.
        """
        timer_start = perf_counter()
        self.to_OB1_pin.write(True)
        while perf_counter() - timer_start < pulse_duration:
            continue
        self.to_OB1_pin.write(False)
