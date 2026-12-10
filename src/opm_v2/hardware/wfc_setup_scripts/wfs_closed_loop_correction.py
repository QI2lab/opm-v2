"""Measure a reference wavefront and save the best measured closed-loop state."""

from __future__ import annotations

import argparse
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from opm_v2.hardware._wavekit import connected_corrector, connected_haso
from opm_v2.utils.script_io import load_json

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence


def correct_wavefront(
    driver: Any,
    wfs_config: Path,
    wfc_config: Path,
    interaction_matrix: Path,
    output_file: Path,
    iterations: Iterable[int],
) -> None:
    """Run the reference-based WaveKit loop and restore its lowest measured RMS.

    Existing output voltages provide the initial mirror state; otherwise start
    at zero. Stop on Ctrl+C or when the supplied iterations end.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    manager = driver.CorrDataManager(
        haso_config_file_path=str(wfs_config),
        interaction_matrix_file_path=str(interaction_matrix),
    )
    with (
        connected_haso(driver, wfs_config) as camera,
        connected_corrector(driver, wfc_config) as corrector,
    ):
        camera.set_parameter_value("exposure_duration_us", 8000)
        positions = (
            np.asarray(
                corrector.get_positions_from_file(str(output_file)), dtype=np.float32
            )
            if output_file.exists()
            else np.zeros(corrector.nb_actuators, dtype=np.float32)
        )
        corrector.move_to_absolute_positions(positions)

        reference = driver.HasoSlopes(
            image=camera.snap_raw_image(),
            config_file_path=str(wfs_config),
            start_subpupil=driver.uint2D(20, 16),
        )
        corrector.set_temporization(100)
        manager.set_command_matrix_prefs(32, False)
        manager.compute_command_matrix()
        smoothing = driver.LoopSmoothing(level="HIGH")
        best_value = np.inf
        best_commands = corrector.get_current_positions()
        try:
            for _ in iterations:
                slopes = driver.HasoSlopes(
                    image=camera.snap_raw_image(),
                    config_file_path=str(wfs_config),
                    start_subpupil=driver.uint2D(20, 16),
                )
                delta_slopes = driver.SlopesPostProcessor.apply_substractor(
                    slopes, reference
                )
                phase = driver.Phase(
                    hasoslopes=delta_slopes,
                    type_=driver.E_COMPUTEPHASESET.ZONAL,
                    filter_=[True, True, True, False, False],
                )
                rms = round(phase.get_statistics().rms, 5)
                if rms < best_value:
                    best_value = rms
                    best_commands = corrector.get_current_positions()
                    print("Best RMS:", best_value)
                delta, _gain = manager.compute_closed_loop_iteration(
                    delta_slopes, False, smoothing, 0.8
                )
                corrector.move_to_relative_positions(delta)
        except KeyboardInterrupt:
            pass
        corrector.move_to_absolute_positions(
            np.asarray(best_commands, dtype=np.float32)
        )
        corrector.save_current_positions_to_file(str(output_file))


def _until_keypress() -> Iterator[int]:
    """Continue the console loop until the operator presses a key."""
    import msvcrt

    for index in count():
        yield index
        if msvcrt.kbhit():
            return


def main(argv: Sequence[str] | None = None) -> None:
    """Run the configured WFS closed loop, optionally for a finite iteration count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--config", type=Path, default=Path("opm_config.json"))
    parser.add_argument(
        "--iterations", type=int, help="Stop after this many measurements"
    )
    args = parser.parse_args(argv)
    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")
    config = load_json(args.config)["AOMirror"]
    import wavekit_py as driver

    print("Press any key or Ctrl+C to stop the closed loop.")
    correct_wavefront(
        driver,
        Path(config["haso_config_path"]),
        Path(config["wfc_config_path"]),
        Path(config["wfc_correction_path"]),
        args.output_file,
        _until_keypress() if args.iterations is None else range(args.iterations),
    )


if __name__ == "__main__":
    main()
