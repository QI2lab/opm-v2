"""Load the SDK pump alongside native devices in the application's UniMMCore."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

from pymmcore_plus.experimental.unicore import UniMMCore

from opm_v2.hardware.elveflow_sdk import ElveflowConfig, ElveflowError
from opm_v2.hardware.elveflow_unicore import ElveflowOB1
from opm_v2.hardware.fluidics import fluidics_settings

if TYPE_CHECKING:
    from collections.abc import Callable


def configured_elveflow(
    config: dict, *, simulate: bool | None = None
) -> ElveflowConfig:
    """Use explicit SDK settings, with a simulator for the complete demo mode."""
    options = {
        "backend": "SDK",
        **fluidics_settings(config, simulate=simulate)["elveflow"],
    }
    return ElveflowConfig(**options)


def check_native_pump_config(path: Path | str, config: ElveflowConfig) -> None:
    """Reject a native OB1/serial owner before loading the microscope config."""
    if not Path(path).is_file():
        return  # Upstream resolves bundled demo configs and reports path errors.
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for fields in csv.reader(stream):
            row = [field.strip() for field in fields]
            if row:
                row[0] = row[0].removeprefix("#py ")
            if (
                len(row) >= 4
                and row[0] == "Device"
                and (
                    row[2] == "Elveflow"
                    or row[2] == "opm_v2.hardware.elveflow_unicore"
                    or (
                        row[2] == "SerialManager"
                        and row[3].upper() == config.port.upper()
                    )
                )
            ):
                raise ValueError(
                    f"Remove Elveflow declarations and the {config.port} serial device "
                    "from the MM configuration; the application loads the pump "
                    "and the SDK must own the OB1 port"
                )


def load_elveflow(
    core: UniMMCore,
    config: dict,
    *,
    stop_requested: Callable[[], bool],
    fault_callback: Callable[[str], None],
    program_active: Callable[[], bool] | None = None,
    simulate: bool | None = None,
) -> ElveflowOB1:
    """Initialize one explicitly configured pump at zero, cleaning up on failure."""
    if not isinstance(core, UniMMCore):
        raise TypeError("The SDK fluidics device requires UniMMCore")
    settings = fluidics_settings(config, simulate=simulate)
    sdk = configured_elveflow(config, simulate=simulate)
    label = settings["pump_device"]
    for device in core.getLoadedDevices():
        library = core.getDeviceLibrary(device)
        if (
            device == label
            or library == "Elveflow"
            or (
                library == "SerialManager"
                and core.getDeviceName(device).upper() == sdk.port.upper()
            )
        ):
            raise ValueError(f"Pump/serial device {device!r} is already loaded")
    pump = ElveflowOB1(
        sdk,
        stop_requested=stop_requested,
        fault_callback=fault_callback,
        program_active=program_active,
    )
    core.loadPyDevice(label, pump)
    try:
        core.initializeDevice(label)
        # Upstream logs Python initialization errors instead of raising.
        if core.getProperty(label, "ConnectionState") != "Ready":
            raise ElveflowError(core.getProperty(label, "LastError"))
        core.setProperty(label, settings["pressure_property"], 0.0)
    except Exception:
        core.unloadDevice(label)
        raise
    return pump
