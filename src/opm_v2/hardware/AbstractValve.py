"""Valve interface from QI2lab/merfish3d-wfacq (adf691109611fcd4).

Original interface: George Emanuel, 2018-02-16.
See LICENSE.merfish3d-wfacq for the source repository license; the Hamilton
driver also retains its original MIT license in LICENSE.HamiltonMVP.
"""

# ruff: noqa: ANN001, ANN201

from abc import ABC, abstractmethod


class AbstractValve(ABC):
    """Preserve the public API of the upstream Hamilton valve driver."""

    @abstractmethod
    def changePort(self, valve_ID, port_ID, direction=0):
        """Move one valve to the requested port.

        Parameters
        ----------
        valve_ID : Any
            Valve identifier.
        port_ID : Any
            Target port identifier.
        direction : Any, optional
            Requested rotation direction.
        """
        pass

    @abstractmethod
    def howManyValves(self):
        """Return the number of valves in the chain.

        Returns
        -------
        Any
            Number of valves in the chain.
        """
        pass

    @abstractmethod
    def close(self):
        """Close the valve controller."""
        pass

    @abstractmethod
    def getDefaultPortNames(self, valve_ID):
        """Return default labels for the requested valve ports.

        Parameters
        ----------
        valve_ID : Any
            Valve identifier.

        Returns
        -------
        Any
            Default port labels.
        """
        pass

    @abstractmethod
    def howIsValveConfigured(self, valve_ID):
        """Return the configuration string for one valve.

        Parameters
        ----------
        valve_ID : Any
            Valve identifier.

        Returns
        -------
        Any
            Valve configuration string.
        """
        pass

    @abstractmethod
    def getStatus(self, valve_ID):
        """Return movement and location status for one valve.

        Parameters
        ----------
        valve_ID : Any
            Valve identifier.

        Returns
        -------
        Any
            Valve status payload.
        """
        pass

    @abstractmethod
    def resetChain(self):
        """Reinitialize the valve chain."""
        pass

    @abstractmethod
    def getRotationDirections(self, valve_ID):
        """Return human-readable rotation directions for one valve.

        Parameters
        ----------
        valve_ID : Any
            Valve identifier.

        Returns
        -------
        Any
            Rotation direction labels.
        """
        pass
