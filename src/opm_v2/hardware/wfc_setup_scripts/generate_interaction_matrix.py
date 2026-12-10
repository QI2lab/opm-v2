"""Measure push/pull wavefronts and save a WaveKit interaction matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import tifffile

from opm_v2.hardware._wavekit import (
    calibration_commands,
    connected_corrector,
    connected_haso,
)
from opm_v2.utils.script_io import load_json

if TYPE_CHECKING:
    from collections.abc import Sequence


def generate_interaction_matrix(
    driver: Any,
    wfs_config: Path,
    wfc_config: Path,
    output_prefix: Path,
) -> np.ndarray:
    """Save the measured interaction matrix and its raw sensor images.

    Each valid actuator contributes two measured slopes at opposite displacements;
    invalid actuators retain empty entries as required by WaveKit.
    """
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    manager = driver.CorrDataManager(
        haso_config_file_path=str(wfs_config), wfc_config_file_path=str(wfc_config)
    )
    with (
        connected_haso(driver, wfs_config) as camera,
        connected_corrector(driver, wfc_config) as corrector,
    ):
        camera.set_parameter_value("exposure_duration_us", 8000)
        print("Exposure (us):", camera.get_parameter_value("exposure_duration_us"))
        manager.set_calibration_prefs(0.5)
        specs = manager.get_specifications()
        slopes = [
            driver.HasoSlopes(
                dimensions=specs.dimensions, serial_number=specs.haso_serial_number
            )
            for _ in range(2 * specs.nb_actuators)
        ]
        start_subpupil = driver.uint2D(20, 16)
        images = []
        for index, push, pull in calibration_commands(driver, manager):
            for offset, command in enumerate((push, pull)):
                corrector.move_to_absolute_positions(command)
                image = camera.snap_raw_image()
                images.append(image.get_data().astype(np.uint16))
                slopes[2 * index + offset] = driver.HasoSlopes(
                    image=image,
                    config_file_path=str(wfs_config),
                    start_subpupil=start_subpupil,
                )
            print(f"Calibrated actuator {index + 1}/{specs.nb_actuators}")
        if not images:
            raise RuntimeError("No valid mirror actuators to calibrate")
        manager.compute_interaction_matrix(slopes)
        matrix_path = output_prefix.with_name(
            f"{output_prefix.name}_interaction_matrix.aoc"
        )
        manager.save_backup_file(str(matrix_path), output_prefix.name)
        manager.set_command_matrix_prefs(32, False)
        manager.compute_command_matrix()
        print(
            "Command matrix singular values:",
            manager.get_diagnostic_singular_vector()[:32],
        )

    data = np.stack(images)
    tifffile.imwrite(
        output_prefix.with_name(f"{output_prefix.name}_interaction_images.tiff"), data
    )
    return data


def main(argv: Sequence[str] | None = None) -> None:
    """Load the configured WFC and WFS and run the measurement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_prefix", type=Path)
    parser.add_argument("--config", type=Path, default=Path("opm_config.json"))
    parser.add_argument(
        "--show", action="store_true", help="Display raw calibration images"
    )
    args = parser.parse_args(argv)
    config = load_json(args.config)["AOMirror"]
    import wavekit_py as driver

    images = generate_interaction_matrix(
        driver,
        Path(config["haso_config_path"]),
        Path(config["wfc_config_path"]),
        args.output_prefix,
    )
    if args.show:
        import ndv

        ndv.imshow(images, channel_mode="grayscale")


if __name__ == "__main__":
    main()
