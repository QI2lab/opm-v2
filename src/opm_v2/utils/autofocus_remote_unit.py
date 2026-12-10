#!/usr/bin/env python
"""Optimize O2-O3 coupling using images of a collimated alignment laser.

The 532 nm laser is injected through the back of the pentaband dichroic while
O3 moves along the tilted optical axis.

Shepherd 11/2022
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


import numpy as np
from pymmcore_plus import CMMCorePlus
from pymmcore_plus.core import StageDevice
from scipy import ndimage

from opm_v2.engine.debug_printing import warning
from opm_v2.hardware.camera import snap_with_recovery
from opm_v2.hardware.PicardShutter import PicardShutter
from opm_v2.utils.ao_cancel import check_ao_stop


def _snap_autofocus_image(mmc: CMMCorePlus) -> np.ndarray:
    """Recover a failed alignment snap without changing its trigger settings."""

    def recover(first_error: Exception) -> None:
        """Clear the failed camera sequence and buffer without changing triggers.

        Parameters
        ----------
        first_error : Exception
            Error from the initial camera snap.
        """
        warning(
            "O2/O3 AUTOFOCUS CAMERA SNAP FAILED",
            f"Camera error: {first_error}",
            "Clearing the Micro-Manager camera sequence and retrying once",
        )
        if mmc.isSequenceRunning():
            mmc.stopSequenceAcquisition()
        mmc.clearCircularBuffer()

    return snap_with_recovery(mmc, recover, label="O2/O3 autofocus")


def calculate_focus_metric(image: np.ndarray) -> float:
    """Score a spatially supported peak without modifying the camera frame.

    Mask low-intensity and saturated 16-bit pixels, then require support from
    the four neighboring pixels to suppress isolated hot pixels.

    Parameters
    ----------
    image : numpy.ndarray
        Camera image to score.

    Returns
    -------
    float
        Maximum filtered intensity.
    """
    valid_image = np.where((image >= 100) & (image <= 2**16 - 10), image, 0)
    kernel = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]
    return float(np.max(ndimage.minimum_filter(valid_image, footprint=kernel)))


def find_best_O3_focus_metric(
    mmc: CMMCorePlus,
    shutter_controller: PicardShutter,
    O3_stage_name: str,
    verbose: bool = False,
    *,
    control_shutter: bool = True,
    stop_requested: Callable[[], bool] | None = None,
) -> float:
    """Optimize the position of O3 with respect to O2.

    Using a maximum intensity metric, this function first performs a rough search to find
    a guess at the best focus, then re-runs with a fine search to determine the best focus.

    Parameters
    ----------
    mmc : CMMCorePlus
        Shared Micro-Manager core instance.
    shutter_controller : PicardShutter
        Alignment-laser shutter controller.
    O3_stage_name : str
        Micro-Manager device name for the O3 stage.
    verbose : bool
        Whether to print autofocus progress.
    control_shutter : bool
        Open and close the alignment shutter; False leaves all shutters untouched.
    stop_requested : callable or None
        Cancellation predicate checked between stage moves and camera frames.

    Returns
    -------
    float
        Automatically determined O3 focus position.

    """
    experiment_focus_device = str(mmc.getFocusDevice())
    o3_stage = mmc.getDeviceObject(O3_stage_name, StageDevice)
    o3_stage.wait()
    start_um = float(o3_stage.getPosition())
    if verbose:
        print(
            f"Experiment focus device remains {experiment_focus_device}; "
            f"O3 stage {O3_stage_name} starts at {start_um} um"
        )

    def _measure(
        center_um: float, half_range_um: float, step_um: float, label: str
    ) -> float:
        """Sweep from center_um - half_range_um to center_um + half_range_um (exclusive).

        Sample every step_um. Return the position with the highest metric, or the center
        if the metric stays below the acceptance threshold. Label identifies the
        sweep in the diagnostic output.
        """
        if verbose:
            print(f"Starting {label} alignment.")
        positions_um = np.round(
            np.arange(center_um - half_range_um, center_um + half_range_um, step_um),
            2,
        ).astype(np.float64)
        metrics = np.zeros(positions_um.shape[0])
        for index, position_um in enumerate(positions_um):
            check_ao_stop(stop_requested)
            o3_stage.setPosition(float(position_um))
            o3_stage.wait()
            check_ao_stop(stop_requested)
            image = _snap_autofocus_image(mmc)
            check_ao_stop(stop_requested)
            metrics[index] = calculate_focus_metric(image)
            if verbose:
                print(
                    f"Current position: {position_um}; Focus metric: {metrics[index]}"
                )
        if np.max(metrics) < 150:
            print(f"AF failed on {label} align, check shutter!")
            return center_um
        return float(positions_um[int(np.argmax(metrics))])

    shutter_open = False
    completed = False
    try:
        check_ao_stop(stop_requested)
        if control_shutter:
            shutter_controller.openShutter()
            shutter_open = True

        rough_best_um = _measure(start_um, 2.5, 0.25, "rough")
        if verbose:
            print(f"Rough align position: {rough_best_um} vs starting: {start_um}")

        if np.abs(rough_best_um - start_um) >= 2.0:
            if verbose:
                print("Rough focus failed to find better position.")
            best_um = start_um
        else:
            o3_stage.setPosition(rough_best_um)
            o3_stage.wait()
            fine_best_um = _measure(rough_best_um, 0.5, 0.1, "fine")
            if verbose:
                print(f"Fine align position: {fine_best_um} vs rough: {rough_best_um}")
            if np.abs(fine_best_um - rough_best_um) < 0.5:
                best_um = fine_best_um
            else:
                if verbose:
                    print("Fine focus failed to find better position.")
                best_um = start_um

        check_ao_stop(stop_requested)
        o3_stage.setPosition(best_um)
        o3_stage.wait()
        completed = True
        return best_um
    finally:
        if shutter_open:
            try:
                shutter_controller.closeShutter()
            except Exception as exc:
                warning("O2/O3 AUTOFOCUS CLEANUP", f"Could not close shutter: {exc}")
        if not completed:
            try:
                o3_stage.setPosition(start_um)
                o3_stage.wait()
            except Exception as exc:
                warning(
                    "O2/O3 AUTOFOCUS CLEANUP",
                    f"Could not return {O3_stage_name!r} to {start_um} um: {exc}",
                )


def manage_O3_focus(
    O3_stage_name: str,
    verbose: bool = False,
    mmc: CMMCorePlus | None = None,
    *,
    control_shutter: bool = True,
    stop_requested: Callable[[], bool] | None = None,
) -> float:
    """Manage the focus of O3 with respect to fixed O2.

    Parameters
    ----------
    O3_stage_name : str
        Micro-Manager device name for the O3 piezo stage.
    verbose : bool
        Whether to print autofocus progress.
    mmc : CMMCorePlus or None
        Core owned by the active MDA engine. Falls back to the shared instance
        for direct utility use.
    control_shutter : bool
        False leaves shutters untouched and does not instantiate their controller.
    stop_requested : callable or None
        Cancellation predicate passed to the autofocus scan.

    Returns
    -------
    float
        Best O3 focus position, or the original position if focus is not found.
    """
    # get instances of core and shutter controller. Assumes they are already initialized.
    mmc = mmc or CMMCorePlus.instance()
    shutter_controller = PicardShutter.instance() if control_shutter else None

    # determine optimal O3 stage position
    updated_O3_stage_position = find_best_O3_focus_metric(
        mmc,
        shutter_controller,
        O3_stage_name,
        verbose,
        control_shutter=control_shutter,
        stop_requested=stop_requested,
    )

    return updated_O3_stage_position
