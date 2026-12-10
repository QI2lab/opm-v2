"""Run or simulate an Imagine Optic mirror push/pull calibration sequence."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from opm_v2.hardware._wavekit import calibration_commands, connected_corrector

if TYPE_CHECKING:
    from collections.abc import Sequence


def run_hardware_calibration(
    wfs_config: Path | None,
    wfc_config: Path | None,
    *,
    amplitude: float,
    settle_seconds: float,
    driver: Any = None,
) -> int:
    """Run a push/pull calibration against connected Imagine Optic hardware.

    Parameters
    ----------
    wfs_config : Path
        HASO wavefront-sensor configuration.
    wfc_config : Path
        Wavefront-corrector configuration.
    amplitude : float
        Calibration push/pull amplitude.
    settle_seconds : float
        Delay after every mirror command.
    driver : object or None
        WaveKit-compatible SDK; None loads the installed hardware SDK.

    Returns
    -------
    int
        Number of calibrated actuators.

    Raises
    ------
    RuntimeError
        If the vendor WaveKit module is unavailable.
    """
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Calibration amplitude must be finite and positive")
    if not math.isfinite(settle_seconds) or settle_seconds < 0:
        raise ValueError("Settling time must be finite and nonnegative")
    if driver is None:
        try:
            import wavekit_py as driver
        except ImportError as error:
            raise RuntimeError(
                "Imagine Optic wavekit_py is required for hardware calibration"
            ) from error
    manager = driver.CorrDataManager(
        haso_config_file_path=str(wfs_config),
        wfc_config_file_path=str(wfc_config),
    )
    calibrated = 0
    with connected_corrector(driver, wfc_config) as corrector:
        corrector.move_to_absolute_positions(np.zeros(corrector.nb_actuators))
        manager.set_calibration_prefs(amplitude)
        for _, push, pull in calibration_commands(driver, manager):
            corrector.move_to_absolute_positions(push)
            time.sleep(settle_seconds)
            corrector.move_to_absolute_positions(pull)
            time.sleep(settle_seconds)
            calibrated += 1
    return calibrated


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wfs-config", type=Path)
    parser.add_argument("--wfc-config", type=Path)
    parser.add_argument("--amplitude", type=float, default=0.5)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--simulate-actuators", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a physical or simulated push/pull calibration.

    Parameters
    ----------
    argv : Sequence[str] or None
        Command-line arguments, excluding the executable name.

    Returns
    -------
    int
        Process exit status.

    Raises
    ------
    SystemExit
        If physical operation is requested without both configuration files.
    """
    args = build_parser().parse_args(argv)
    driver = None
    if args.simulate_actuators is not None:
        from opm_v2.simulation.wavekit import WaveKitDriver

        driver = WaveKitDriver(actuator_count=args.simulate_actuators)
    elif args.wfs_config is None or args.wfc_config is None:
        raise SystemExit("--wfs-config and --wfc-config are required for hardware use")
    calibrated = run_hardware_calibration(
        args.wfs_config,
        args.wfc_config,
        amplitude=args.amplitude,
        settle_seconds=0.0 if driver is not None else args.settle_seconds,
        driver=driver,
    )
    print(f"Calibrated {calibrated} actuators")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
