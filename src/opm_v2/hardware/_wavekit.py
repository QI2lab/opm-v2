"""Shared WaveKit calibration and device connection operations."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray


def create_modal_model(
    driver: Any,
    haso_config: Path | None,
    interaction_matrix: Path | None,
    mode_indices: NDArray,
    ignored_modes: list[int] | None,
    tilt_filtering: bool,
) -> tuple[Any, Any, Any]:
    """Initialize the WaveKit command matrix, HASO configuration, pupil and modes.

    Returns the command manager, pupil, and modal coefficients used by the corrector.
    """
    manager = driver.CorrDataManager(
        haso_config_file_path=str(haso_config),
        interaction_matrix_file_path=str(interaction_matrix),
    )
    manager.set_command_matrix_prefs(len(mode_indices), tilt_filtering)
    manager.compute_command_matrix()
    _, specs, _ = driver.HasoConfig.get_config(config_file_path=str(haso_config))
    pupil = driver.Pupil(
        dimensions=driver.dimensions(specs.nb_subapertures, specs.ulens_step),
        value=False,
    )
    pupil.set_data(manager.get_greatest_common_pupil())
    center, radius = driver.ComputePupil.fit_zernike_pupil(
        pupil,
        driver.E_PUPIL_DETECTION.AUTOMATIC,
        driver.E_PUPIL_COVERING.CIRCUMSCRIBED,
        False,
    )
    modal = driver.ModalCoef(modal_type=driver.E_MODAL.ZERNIKE)
    modal.set_zernike_prefs(
        zernike_normalisation=driver.E_ZERNIKE_NORM.RMS,
        nb_zernike_coefs_total=len(mode_indices),
        coefs_to_filter=ignored_modes,
        projection_pupil=driver.ZernikePupil_t(center, radius),
    )
    modal.set_data(
        coef_array=np.zeros(len(mode_indices)), index_array=mode_indices, pupil=pupil
    )
    return manager, pupil, modal


@contextmanager
def connected_corrector(driver: Any, config: Path | None) -> Iterator[Any]:
    """Own a connected WaveKit corrector for a standalone operation."""
    corrector = driver.WavefrontCorrector(config_file_path=str(config))
    corrector.connect(True)
    try:
        yield corrector
    finally:
        corrector.disconnect()


@contextmanager
def connected_haso(driver: Any, config: Path) -> Iterator[Any]:
    """Own a HASO camera used for synchronous snapshots (no start/stop needed)."""
    camera = driver.Camera(config_file_path=str(config))
    camera.connect()
    try:
        yield camera
    finally:
        camera.disconnect()


def calibration_commands(driver: Any, manager: Any) -> Iterator[tuple[int, Any, Any]]:
    """Yield the vendor's push and pull commands for every valid actuator."""
    for index in range(manager.get_specifications().nb_actuators):
        if (
            manager.get_actuator_prefs(index).validity
            == driver.E_ACTUATOR_CONDITIONS.VALID
        ):
            push, pull = manager.get_calibration_commands(index)
            yield index, push, pull
