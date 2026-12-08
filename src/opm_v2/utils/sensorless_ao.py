"""
Sensorless adaptive optics and tools.

2024/12 DPS: initial work
2025/09/05 SJS: updates to synchronize with opm_custom_events and opm_config
"""

from __future__ import annotations

import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import zarr
from localize_psf.fit import gauss2d as Gaussian2D
from scipy.fft import dctn
from scipy.ndimage import center_of_mass, laplace
from scipy.optimize import curve_fit

from opm_v2.engine.debug_printing import info, warning
from opm_v2.hardware.AOMirror import ZERNIKE_MODE_NAMES
from opm_v2.hardware.camera import prepare_internal_snap, snap_with_recovery
from opm_v2.utils.ao_cancel import AOCancelled, check_ao_stop
from opm_v2.utils.ao_policy import PREVIOUS_Z, initial_correction
from opm_v2.utils.metadata_serialization import json_metadata
from opm_v2.utils.position_tools import (
    ao_grid_cells,
    ao_grid_positions,
    nearest_ao_grid_indices,
    rounded_geometry_metadata,
    stage_coordinate_metadata,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from typing import Any

    from matplotlib.axes import Axes
    from numpy.typing import NDArray
    from pymmcore_plus import CMMCorePlus

    from opm_v2.hardware.AOMirror import AOMirror
    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ
    from opm_v2.utils.ao_policy import AOCorrectionHistory


DEBUGGING = True

# Metric global parameters
MAXIMUM_MODE_DELTA = 0.5
DEFAULT_PSF_RADIUS_PX = 3
DEFAULT_SIGN_FIGS = 6
_GAUSSIAN_2D = Gaussian2D()


@dataclass
class GaussianSpotPrior:
    """Fixed Gaussian center and fitting window for one AO run.

    The threshold locates the initial spot; center_radius_px bounds later fitted
    centers in camera pixels. A None center is initialized from the first image.
    """

    center: tuple[float, float] | None = None
    threshold: float = 1000.0
    center_radius_px: float = 16.0


@dataclass(frozen=True)
class AOGridResult:
    """Completed coarse-grid modal coefficients, actuator voltages, and reference state in grid-point order."""

    modal_coefficients: NDArray
    actuator_positions: NDArray
    reference_state: str


# Modes to optimize lists
focusing_modes = [2, 7, 14, 23]
spherical_modes = [7, 14, 23]
spherical_modes_first = [
    7,
    14,
    23,
    3,
    4,
    5,
    6,
    8,
    9,
    10,
    11,
    12,
    13,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
]
stationary_modes = [
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
]
all_modes = [2, 3, 4, 5, 6, 7, 2, 10, 11, 14, 15, 2, 16, 30, 31]
mode_names = list(ZERNIKE_MODE_NAMES)


# -------------------------------------------------#
# Modal AO optimization
# -------------------------------------------------#


def get_metric(
    image: NDArray,
    metric_to_use: str,
    psf_radius_px: int = DEFAULT_PSF_RADIUS_PX,
    *,
    gaussian_prior: GaussianSpotPrior | None = None,
) -> float:
    """Score an image with the selected AO metric.

    Parameters
    ----------
    image : NDArray
        Camera image to score.
    metric_to_use : str
        Configured metric label. The historical fourier_ratio label selects
        Laplacian variance.
    psf_radius_px : int
        Estimated PSF radius in pixels for the DCT metric.
    gaussian_prior : GaussianSpotPrior or None
        Fixed spot location and center bounds for Gaussian fitting.

    Returns
    -------
    float
        Metric value, or NaN if the metric is unsupported or fails.
    """
    try:
        if metric_to_use == "DCT":
            return metric_shannon_dct(image, psf_radius_px) * 100
        if metric_to_use == "localize_gauss_2d":
            return metric_localize_gauss2d(image)
        if metric_to_use == "gauss_2d":
            if gaussian_prior is not None:
                return metric_gauss2d(
                    image,
                    image_center=gaussian_prior.center,
                    threshold=gaussian_prior.threshold,
                    center_radius_px=gaussian_prior.center_radius_px,
                )
            return metric_gauss2d(image)
        if metric_to_use == "brightness":
            return metric_brightness(image, percentile=None)
        if metric_to_use == "fourier_ratio":  # Historical GUI label.
            return metric_laplacian_variance(image)
        print(
            f"------- SensorlessAO -------ERROR: AO metric {metric_to_use} not supported"
        )
    except Exception as e:
        print(
            "------- SensorlessAO -------"
            f"\nERROR: AO metric {metric_to_use} calculation failed with exception:"
            f"\n{e}"
        )
    return np.nan


def _recover_ao_camera_snap(
    mmc: CMMCorePlus,
    opm_nidaq: OPMNIDAQ,
    camera_error: Exception,
) -> None:
    """Reset camera snap state and re-arm the unchanged AO DAQ waveform.

    Parameters
    ----------
    mmc : CMMCorePlus
        Camera core whose internal-trigger state is restored.
    opm_nidaq : OPMNIDAQ
        Active DAQ whose unchanged parameters are re-armed.
    camera_error : Exception
        Initial snap failure, included in diagnostics.

    Raises
    ------
    RuntimeError
        If the retained DAQ waveform cannot be reprogrammed or restarted.
    """
    scan_type = opm_nidaq.scan_type
    warning(
        "AO CAMERA SNAP FAILED",
        f"DAQ mode: {scan_type}",
        f"Camera error: {camera_error}",
        "Resetting internal trigger state and retrying once",
    )
    opm_nidaq.stop_waveform_playback()
    prepare_internal_snap(mmc)

    # Stopping and restarting valid tasks preserves every acquisition
    # parameter, including the two-galvo projection waveform.  If the tasks
    # were invalidated, rebuild them from the parameters already held by the
    # DAQ object rather than falling back to a different scan type.
    if not opm_nidaq.programmed():
        opm_nidaq.prepare_waveforms()

    opm_nidaq.start_waveform_playback()


def _snap_ao_image(
    mmc: CMMCorePlus,
    opm_nidaq: OPMNIDAQ | None,
) -> NDArray:
    """Snap an AO image, re-arming the same DAQ waveform if recovery is needed."""
    recover = (
        partial(_recover_ao_camera_snap, mmc, opm_nidaq)
        if opm_nidaq is not None
        else None
    )
    return snap_with_recovery(mmc, recover, label="AO")


def acquire_metric_image(
    mmc: CMMCorePlus,
    metric_to_use: str,
    num_averaged_frames: int = 1,
    opm_nidaq: OPMNIDAQ | None = None,
    *,
    gaussian_prior: GaussianSpotPrior | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> tuple[NDArray, float]:
    """Acquire a metric image under one retained AO correction.

    Parameters
    ----------
    mmc : CMMCorePlus
        Core controlling the camera.
    metric_to_use : str
        Configured image metric.
    num_averaged_frames : int
        Number of camera frames to sample.
    opm_nidaq : OPMNIDAQ or None
        Optional DAQ controller used to re-arm the same waveform on snap failure.
    gaussian_prior : GaussianSpotPrior or None
        Initialize the spot center once from the first averaged image.
    stop_requested : callable or None
        Cancellation predicate checked between snaps and before returning.

    Returns
    -------
    tuple[NDArray, float]
        Mean camera image and mean of the individually scored frame metrics.

    Raises
    ------
    AOCancelled
        If cooperative cancellation is requested.
    RuntimeError
        If a retried camera snap or recovery fails.
    """

    def snap() -> np.ndarray:
        """Check cancellation before taking one recoverable camera exposure."""
        check_ao_stop(stop_requested)
        return _snap_ao_image(mmc, opm_nidaq)

    check_ao_stop(stop_requested)
    if num_averaged_frames > 1:
        images = [snap() for _ in range(num_averaged_frames)]
        image_stack = np.stack(images, axis=0).astype(np.float32)
        image = np.mean(image_stack, axis=0)
    else:
        image = snap()
        images = [image]

    metric_options = {}
    if metric_to_use == "gauss_2d" and gaussian_prior is not None:
        if gaussian_prior.center is None:
            gaussian_prior.center = _initial_gaussian_center(
                image, gaussian_prior.threshold
            )
        metric_options["gaussian_prior"] = gaussian_prior
    metric = float(
        np.mean([get_metric(im, metric_to_use, **metric_options) for im in images])
    )

    check_ao_stop(stop_requested)
    return image, metric


def round_to_sigfigs(x: float, signif_figs: int = DEFAULT_SIGN_FIGS) -> float:
    """Round value to given significant figures.

    Parameters
    ----------
    x : float
        value to round
    signif_figs : int, optional
        number of significant figures, by default DEFAULT_SIGN_FIGS

    Returns
    -------
    float
        given value rounded to significant figures
    """
    if x == 0:
        return 0
    else:
        digits = signif_figs - int(np.floor(np.log10(abs(x)))) - 1
        return np.round(x, digits)


def _restore_ao_correction(mirror: AOMirror, coefficients: NDArray) -> None:
    """Restore the accepted correction or raise RuntimeError."""
    try:
        if not mirror.set_modal_coefficients(coefficients.copy()):
            raise RuntimeError("Mirror rejected the accepted correction")
    except Exception as exc:
        raise RuntimeError(
            "Failed to restore last accepted AO mirror correction"
        ) from exc


def _measure_restored_correction(
    mirror: AOMirror,
    mmc: CMMCorePlus,
    daq: OPMNIDAQ | None,
    metric_to_use: str,
    num_averaged_frames: int,
    metric_options: dict[str, Any],
    record: dict[str, Any],
    save_dir_path: Path | None,
) -> None:
    """Measure the restored state without changing the accepted AO history.

    Write each check immediately to a separate journal, including invalid fits.
    Controller positions are readbacks, not independent optical feedback.

    Parameters
    ----------
    mirror : AOMirror
        Mirror whose restored state is measured.
    mmc : CMMCorePlus
        Core controlling the camera.
    daq : OPMNIDAQ or None
        Active illumination controller, if used.
    metric_to_use : str
        Metric used for the original AO probes.
    num_averaged_frames : int
        Camera frames averaged for this measurement.
    metric_options : dict
        Shared metric arguments and cancellation predicate.
    record : dict
        Restoration provenance, including the attempted mode and step index.
    save_dir_path : Path or None
        Directory for the restoration journal; None measures without saving.
    """
    check_ao_stop(metric_options.get("stop_requested"))
    time.sleep(0.1)  # Same additional settling delay as candidate measurements.
    mirror._update_current_state()
    record = {
        **record,
        "timestamp_unix_s": time.time(),
        "num_averaged_frames": num_averaged_frames,
        "metric_name": metric_to_use,
        "requested_voltage": mirror.last_requested_voltage.copy(),
        "reported_voltage_before": mirror.current_voltage.copy(),
    }
    image, metric = acquire_metric_image(
        mmc, metric_to_use, num_averaged_frames, opm_nidaq=daq, **metric_options
    )
    mirror._update_current_state()
    record.update(
        measured_metric=float(metric),
        metric_valid=bool(np.isfinite(metric)),
        reported_voltage_after=mirror.current_voltage.copy(),
    )
    record["max_voltage_readback_error"] = float(
        max(
            np.max(np.abs(record[key] - record["requested_voltage"]))
            for key in ("reported_voltage_before", "reported_voltage_after")
        )
    )
    if save_dir_path is not None:
        save_dir_path.mkdir(parents=True, exist_ok=True)
        root = zarr.open_group(str(save_dir_path / "ao_restore_checks.zarr"), mode="a")
        group = root.create_group(f"check_{record['step_index']:06d}")
        group.create_array("image", data=np.asarray(image))
        group.attrs.update(json_metadata(record))
    print(
        f"    Restored correction measured metric: {metric:.6f}; "
        f"iteration best: {record['historical_best_metric']:.6f}; "
        f"zero probe: {record['zero_probe_metric']:.6f}; "
        f"max actuator readback error: {record['max_voltage_readback_error']:.6g}"
    )


def _apply_ao_trial(mirror: AOMirror, coefficients: NDArray, retained: NDArray) -> bool:
    """Apply a trial, restoring the accepted correction on a command error."""
    try:
        return mirror.set_modal_coefficients(coefficients)
    except Exception:
        _restore_ao_correction(mirror, retained)
        raise


def _measure_ao_trial(
    mirror: AOMirror,
    mmc: CMMCorePlus,
    daq: OPMNIDAQ,
    coefficients: NDArray,
    retained: NDArray,
    metric_to_use: str,
    num_averaged_frames: int,
    metric_options: dict[str, Any],
    *,
    error_message: str,
    settle_s: float = 0.0,
) -> tuple[NDArray, float] | None:
    """Apply and score a probe or fitted candidate.

    Restore the retained coefficients if a command or acquisition raises, and
    on cancellation. A rejected mirror command returns None; the caller owns DAQ
    cleanup and decides whether the candidate should be accepted.

    Parameters
    ----------
    mirror, mmc, daq : AOMirror, CMMCorePlus, OPMNIDAQ
        Active mirror, camera core, and camera-clocked waveform controller.
    coefficients, retained : NDArray
        Trial and last accepted modal coefficients in the active reference.
    metric_to_use : str
        Configured scoring method.
    num_averaged_frames : int
        Frames to measure per trial.
    metric_options : dict
        Gaussian prior and cancellation options for acquire_metric_image.
    error_message : str
        Context used when an image acquisition fails.
    settle_s : float
        Additional settling delay in seconds after applying the trial.

    Returns
    -------
    tuple[NDArray, float] or None
        Measured image and score, or None for a rejected mirror command.
    """
    if not _apply_ao_trial(mirror, coefficients, retained):
        return None
    if settle_s:
        time.sleep(settle_s)
    if not daq.running():
        _restore_ao_correction(mirror, retained)
        raise ConnectionError("DAQ is not running, check for errors")
    try:
        return acquire_metric_image(
            mmc,
            metric_to_use,
            num_averaged_frames,
            opm_nidaq=daq,
            **metric_options,
        )
    except AOCancelled:
        _restore_ao_correction(mirror, retained)
        raise
    except Exception as exc:
        _restore_ao_correction(mirror, retained)
        raise RuntimeError(error_message) from exc


def _measure_ao_baseline(
    mmc: CMMCorePlus,
    daq: OPMNIDAQ,
    metric_to_use: str,
    num_averaged_frames: int,
    metric_options: dict[str, Any],
    precision: int,
    *,
    iteration: int = 1,
) -> tuple[NDArray, float]:
    """Measure a fresh finite baseline at the retained correction.

    This is the acceptance reference for one iteration, so bleaching does not
    carry an earlier iteration's maximum into the next round.

    Parameters
    ----------
    mmc, daq : CMMCorePlus, OPMNIDAQ
        Active camera and DAQ controller.
    metric_to_use : str
        Configured metric name.
    num_averaged_frames : int
        Frames to score at the retained state.
    metric_options : dict
        Gaussian prior and cancellation options.
    precision : int
        Significant figures retained in the acceptance metric.
    iteration : int
        One-based iteration number for error reporting.

    Returns
    -------
    tuple[NDArray, float]
        Independent baseline image and metric rounded to the requested precision.

    Raises
    ------
    RuntimeError
        If the baseline cannot be acquired or is nonfinite.
    AOCancelled
        If a stop is requested.
    """
    try:
        if not daq.running():
            raise ConnectionError("DAQ is not running at iteration start")
        image, metric = acquire_metric_image(
            mmc,
            metric_to_use,
            num_averaged_frames,
            opm_nidaq=daq,
            **metric_options,
        )
        if not np.isfinite(metric):
            raise ValueError("Starting AO metric must be finite")
        return image.copy(), round_to_sigfigs(metric, precision)
    except AOCancelled:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed to get starting metric for AO iteration {iteration}: {exc}"
        ) from exc


def _fitted_ao_delta(deltas: NDArray, metrics: Sequence[float], verbose: bool) -> float:
    """Choose a bounded quadratic peak or the best monotonic/convex probe.

    Parameters
    ----------
    deltas, metrics : NDArray, Sequence[float]
        Sampled coefficient perturbations and their finite scores in probe order.
    verbose : bool
        Print fit selection diagnostics.

    Returns
    -------
    float
        Proposed perturbation clipped to the sampled interval.
    """
    changes = np.diff(metrics)
    if np.all(changes > 0) or np.all(changes < 0):
        if verbose:
            print("Metrics increasing/decreasing; using maximum")
        return float(deltas[np.argmax(metrics)])
    a, b, c = quadratic_fit(deltas, metrics)
    if not np.all(np.isfinite([a, b, c])):
        raise ValueError("AO fit coefficients must be finite")
    if a >= 0:
        delta = deltas[np.argmax(metrics)]
        if verbose:
            print("Metrics have positive curvature; using maximum")
    else:
        delta = -b / (2 * a)
    if not np.isfinite(delta):
        raise ValueError("AO fitted delta must be finite")
    return float(np.clip(delta, deltas.min(), deltas.max()))


def _refocus_ao_alignment(
    mirror: AOMirror,
    mmc: CMMCorePlus,
    coefficients: NDArray,
    completed_modes: int,
    *,
    stage_name: str,
    records: list[dict],
    save_dir_path: Path | None,
    verbose: bool,
    stop_requested: Callable[[], bool] | None,
) -> None:
    """Refocus O3 using the accepted mirror state and current illumination.

    Record the completed focus scan together with the number of attempted modes;
    no alignment shutter or independent illumination change is performed.

    Parameters
    ----------
    mirror : AOMirror
        AO mirror to restore before refocusing.
    mmc : CMMCorePlus
        Core providing the O3 stage and camera.
    coefficients : NDArray
        Accepted mirror coefficients.
    completed_modes : int
        Number of attempted mode optimizations so far.
    stage_name : str
        O3 stage device label.
    records : list of dict
        Focus history to append to.
    save_dir_path : Path or None
        Directory for the focus journal, if enabled.
    verbose : bool
        Print additional focus progress.
    stop_requested : callable or None
        Cooperative cancellation predicate.
    """
    from opm_v2.utils.autofocus_remote_unit import manage_O3_focus

    _restore_ao_correction(mirror, coefficients)
    stage = mmc.getDeviceObject(stage_name)
    stage.wait()
    start_um = float(stage.getPosition())
    best_um = manage_O3_focus(
        stage_name,
        verbose=verbose,
        mmc=mmc,
        control_shutter=False,
        stop_requested=stop_requested,
    )
    record = {
        "after_modes": completed_modes,
        "start_um": start_um,
        "best_um": float(best_um),
        "timestamp_unix_s": time.time(),
        "modal_coefficients": coefficients.tolist(),
    }
    records.append(record)
    if save_dir_path is not None:
        save_dir_path.mkdir(parents=True, exist_ok=True)
        journal = zarr.open_group(
            str(save_dir_path / "ao_alignment_focus.zarr"), mode="a"
        )
        journal.create_group(f"after_{completed_modes:06d}").attrs.update(
            json_metadata(record)
        )
    print(
        f"AO alignment refocus after {completed_modes} modes: {start_um:.3f} -> {best_um:.3f} um"
    )


def _save_and_plot_ao_run(
    mirror: AOMirror,
    save_dir_path: Path,
    starting_coef_delta: float,
    metadata: dict,
    arrays: dict[str, Any],
) -> None:
    """Save the completed mirror state and result arrays before rendering plots.

    The supplied metadata and arrays form the AO Zarr record. Plot or reload
    failures are reported without replacing an already saved successful result.

    Parameters
    ----------
    mirror : AOMirror
        Mirror supplying the retained state and position arrays.
    save_dir_path : Path
        Destination for the state, Zarr results, and plots.
    starting_coef_delta : float
        Horizontal coefficient extent for the diagnostic plot.
    metadata : dict
        Optimization settings and provenance.
    arrays : dict
        Measurement and coefficient histories to store.
    """
    save_dir_path.mkdir(parents=True, exist_ok=True)
    mirror.save_current_state("optimized")
    mirror.save_positions_array("optimized")
    step = "Saving AO results"
    try:
        save_optimization_results(
            **{name: np.asarray(values) for name, values in arrays.items()},
            metadata=metadata,
            save_dir_path=save_dir_path,
        )
        step = "Loading saved AO results"
        results = load_optimization_results(save_dir_path / "ao_results.zarr")
        step = "Plotting AO Zernike coefficients (results already saved)"
        plot_zernike_coeffs(
            ao_results=results,
            zernike_mode_names=results["mode_names"],
            save_dir_path=save_dir_path,
            show_fig=False,
            x_range=starting_coef_delta,
        )
        step = "Plotting AO metric progress (results already saved)"
        plot_metric_progress(
            ao_results=results,
            zernike_mode_names=results["mode_names"],
            save_dir_path=save_dir_path,
            show_fig=False,
        )
    except Exception as exc:
        print(f"{step} failed: {exc}")
        traceback.print_exc()


def run_ao_optimization(
    exposure_ms: float,
    channel_states: Sequence[bool],
    metric_to_use: str = "DCT",
    daq_mode: str = "projection",
    image_mirror_range_um: float = 100,
    num_iterations: int = 3,
    num_mode_samples: int = 3,
    starting_coef_delta: float = 0.25,
    coef_delta_scale: float = 0.9,
    metric_precision: int = DEFAULT_SIGN_FIGS,
    modes_to_optimize: str = "spherical first",
    starting_mirror_state: str = "last optimized",
    starting_mirror_coefficients: NDArray | None = None,
    starting_reference_state: str = "system_flat",
    starting_coefficients_source: str | None = None,
    mode_acceptance: str = "zero",
    num_averaged_frames: int = 50,
    pos_idx: int | None = None,
    save_dir_path: Path | None = None,
    verbose: bool = True,
    initialization_metadata: dict | None = None,
    alignment_stage_name: str = "MCL NanoDrive Z Stage",
    alignment_refocus_every_n_modes: int = 0,
    stop_requested: Callable[[], bool] | None = None,
    *,
    mmc: CMMCorePlus,
    mirror: AOMirror,
    daq: OPMNIDAQ,
) -> bool:
    """Run sensorless adaptive optics.

    Parameters
    ----------
    exposure_ms : float
        Camera exposure in milliseconds.
    channel_states : Sequence[bool]
        Enabled excitation channels in physical DAQ order.
    metric_to_use : str
        Camera-image metric used to score mirror states.
    daq_mode : str
        DAQ scan mode.
    image_mirror_range_um : float
        Projection-mode image-mirror scan range in micrometers.
    num_iterations : int
        Number of optimization passes.
    num_mode_samples : int
        Number of perturbations sampled per mirror mode.
    starting_coef_delta : float
        Initial modal perturbation magnitude.
    coef_delta_scale : float
        Per-iteration reduction applied to modal perturbations.
    metric_precision : int
        Significant figures retained in metric values.
    modes_to_optimize : str
        Named set of mirror modes to optimize.
    starting_mirror_state : str
        Initial mirror state, such as ``system flat`` or ``last optimized``.
    starting_mirror_coefficients : numpy.ndarray or None
        Explicit modal coefficients used instead of a named mirror state. This
        supports point-matched initialization from the preceding AO Z level.
    starting_reference_state : str
        Mirror reference associated with explicit starting coefficients.
    starting_coefficients_source : str or None
        Description recorded for an explicit coefficient initializer.
    initialization_metadata : dict or None
        Acquisition policies and logical time, layer, and position identifiers.
    alignment_stage_name : str
        O3 stage used for periodic alignment autofocus.
    alignment_refocus_every_n_modes : int
        Initial 2D alignment only: refocus O3 between each N attempted modes.
        Zero disables. Uses current illumination without shutter control.
    mode_acceptance : str
        Acceptance rule: all valid candidates, the retained iteration best,
        or the measured zero-perturbation score.
    num_averaged_frames : int
        Number of camera frames averaged for each metric.
    pos_idx : int or None
        Optional acquisition-position index included in saved results.
    save_dir_path : Path or None
        Directory for AO results; None runs the feedback loop without saving.
    verbose : bool
        Whether to print optimization progress.

    stop_requested : callable or None
        Cooperative cancellation predicate checked between hardware operations.
    mmc : CMMCorePlus
        Camera and stages owned by the acquisition engine.
    mirror : AOMirror
        Adaptive optics mirror.
    daq : OPMNIDAQ
        Camera-clocked laser and galvo controller.

    Returns
    -------
    bool
        Whether optimization completed successfully; False on cooperative STOP.

    Raises
    ------
    ConnectionError
        If DAQ waveform playback stops during image acquisition.
    RuntimeError
        If a starting or candidate metric image cannot be acquired.
    ValueError
        If a mirror state or mode selection is invalid.
    """
    if (
        isinstance(alignment_refocus_every_n_modes, bool)
        or not isinstance(alignment_refocus_every_n_modes, (int, np.integer))
        or alignment_refocus_every_n_modes < 0
    ):
        raise ValueError("Alignment refocus interval must be a nonnegative integer")
    if alignment_refocus_every_n_modes and daq_mode != "2d":
        raise ValueError("Periodic alignment autofocus requires 2D AO")
    if not isinstance(modes_to_optimize, str):
        raise ValueError("modes_to_optimize must be a valid string")
    mode_groups = {
        "focusing only": focusing_modes,
        "spherical only": spherical_modes,
        "spherical first": spherical_modes_first,
        "all modes": all_modes,
        "stationary only": stationary_modes,
        "high order first": stationary_modes[::-1],
    }
    try:
        modes_to_optimize = mode_groups[modes_to_optimize]
    except KeyError as exc:
        raise ValueError(f"Invalid modes_to_optimize:{modes_to_optimize}") from exc

    if starting_mirror_coefficients is not None:
        starting_mirror_coefficients = np.asarray(
            starting_mirror_coefficients, dtype=np.float32
        )
        if starting_mirror_coefficients.shape != mirror.current_coeffs.shape:
            raise ValueError(
                "Inherited AO coefficients do not match the configured mirror modes"
            )
    if verbose:
        print("\n+++++++++++      RUNNING SENSORLESS AO      +++++++++++\n")

    mirror.output_path = save_dir_path
    # This routine executes the feedback loop behind the AO custom event.  Use
    # the active camera and the Core exposure API; only adapter-specific
    # trigger properties require direct property access.
    prepare_internal_snap(mmc)
    mmc.setExposure(float(exposure_ms))

    # get the current stage position
    stage_position = {
        "z": float(np.round(mmc.getZPosition(), 3)),
        "y": float(np.round(mmc.getYPosition(), 3)),
        "x": float(np.round(mmc.getXPosition(), 3)),
    }

    if "projection" not in daq_mode:
        image_mirror_range_um = None
    try:
        daq.set_acquisition_params(
            scan_type=daq_mode,
            channel_states=channel_states,
            image_mirror_range_um=image_mirror_range_um,
            laser_blanking=True,
            exposure_ms=exposure_ms,
        )
        daq.prepare_waveforms()
        daq.start_waveform_playback()

        if starting_mirror_coefficients is not None:
            mirror.set_reference_state(starting_reference_state)
            if not mirror.set_modal_coefficients(starting_mirror_coefficients.copy()):
                raise RuntimeError("Failed to apply inherited AO mirror coefficients")
            coefficient_source = starting_coefficients_source or "explicit coefficients"
            starting_state_label = f"{coefficient_source} ({starting_reference_state})"
        else:
            if not mirror.apply_correction(starting_mirror_state):
                raise RuntimeError("Failed to apply starting AO mirror correction")
            starting_state_label = starting_mirror_state

        if initialization_metadata:
            info("AO INITIALIZATION", initialization_metadata)
        if verbose:
            print(
                f"\n------- INFO -------\nStarting mirror state: {starting_state_label}"
            )

        all_images = []
        all_metrics = []
        optimal_metrics = []
        optimal_images = []
        optimal_coeffs = []
        iteration_start_images = []
        iteration_start_metrics = []
        starting_coeffs = mirror.current_coeffs.copy()
        update_status = []

        mode_deltas = [
            starting_coef_delta * (coef_delta_scale**k) for k in range(num_iterations)
        ]
        metadata = {
            "initialization": initialization_metadata or {},
            "starting_mirror_state": starting_state_label,
            "starting_coeffs": starting_coeffs.tolist(),
            "stage_position": stage_position,
            "stage_position_kind": "measured_readback",
            "stage_coordinate_units": "um",
            "physical_stage_readback_um": stage_position.copy(),
            "opm_mode": daq_mode,
            "metric_name": metric_to_use,
            "num_averaged_frames": num_averaged_frames,
            "restoration_verification_store": "ao_restore_checks.zarr",
            "alignment_refocus_every_n_modes": alignment_refocus_every_n_modes,
            "alignment_refocus": [],
            "num_iterations": num_iterations,
            "metric_baseline_policy": "fresh measurement at each iteration start",
            "num_mode_samples": num_mode_samples,
            "mode_deltas": list(mode_deltas),
            "modes_to_optimize": list(modes_to_optimize),
            "modes_to_optimize_names": [mode_names[i] for i in modes_to_optimize],
            "mode_acceptance": mode_acceptance,
            "channel_states": channel_states,
            "channel_exposure_ms": exposure_ms,
            "image_mirror_range_um": image_mirror_range_um,
            "pos_idx": 0 if pos_idx is None else pos_idx,
        }
        if verbose:
            print("\n++++++++    STARTING SENSORLESS AO LOOP    ++++++++\n")

        # A new prior for each AO position/run, held fixed across all its probes.
        metric_options = (
            {"gaussian_prior": GaussianSpotPrior()}
            if metric_to_use == "gauss_2d"
            else {}
        )
        metric_options["stop_requested"] = stop_requested
        # Acquire starting image and metric
        starting_image, starting_metric = _measure_ao_baseline(
            mmc,
            daq,
            metric_to_use,
            num_averaged_frames,
            metric_options,
            metric_precision,
        )
        all_images.append(starting_image)
        all_metrics.append(starting_metric)

        # Start AO iterations, carrying coefficients forward while remeasuring the
        # acceptance baseline each round to account for photobleaching.
        current_coeffs = starting_coeffs.copy()
        current_opt_image = starting_image.copy()
        current_opt_metric = starting_metric
        for k in range(num_iterations):
            if verbose:
                print(
                    "\n\n",
                    "-------------------------------------------------------------------",
                    f"Optimization iteration: {k + 1} / {num_iterations}",
                    f"Coeff perturbation amplitude: {mode_deltas[k]:.6f}",
                    f"Starting mirror coefficients: \n{current_coeffs}",
                    "-------------------------------------------------------------------",
                    sep="\n",
                )

            # Iterate over modes to optimize
            for mode_index, mode in enumerate(modes_to_optimize):
                if stop_requested is not None and stop_requested():
                    _restore_ao_correction(mirror, current_coeffs)
                    return False
                completed_modes = len(optimal_metrics)
                if (
                    alignment_refocus_every_n_modes
                    and completed_modes
                    and completed_modes % alignment_refocus_every_n_modes == 0
                ):
                    _refocus_ao_alignment(
                        mirror,
                        mmc,
                        current_coeffs,
                        completed_modes,
                        stage_name=alignment_stage_name,
                        records=metadata["alignment_refocus"],
                        save_dir_path=save_dir_path,
                        verbose=verbose,
                        stop_requested=stop_requested,
                    )

                if mode_index == 0:
                    if k > 0:
                        _restore_ao_correction(mirror, current_coeffs)
                        current_opt_image, current_opt_metric = _measure_ao_baseline(
                            mmc,
                            daq,
                            metric_to_use,
                            num_averaged_frames,
                            metric_options,
                            metric_precision,
                            iteration=k + 1,
                        )
                    iteration_start_images.append(current_opt_image)
                    iteration_start_metrics.append(current_opt_metric)
                    if verbose:
                        print(
                            f"Iteration {k + 1} starting metric: {current_opt_metric:.6f}"
                        )
                if verbose:
                    print(
                        f"\nOptimizing Zernike mode: {mode + 1}:{mode_names[mode]} . . ."
                    )

                # Add deltas to the current mirror coeffs.
                modal_coeff_deltas = np.linspace(
                    -mode_deltas[k], mode_deltas[k], num_mode_samples
                )
                # Even sample counts must also include a true reference measurement.
                modal_coeff_deltas[num_mode_samples // 2] = 0.0
                perturbed_modal_coeffs = np.tile(current_coeffs, (num_mode_samples, 1))
                perturbed_modal_coeffs[:, mode] += modal_coeff_deltas

                mode_success = True
                metrics = []
                probe_images = []
                for ii, modal_coeff in enumerate(perturbed_modal_coeffs):
                    sample = (
                        _measure_ao_trial(
                            mirror,
                            mmc,
                            daq,
                            modal_coeff,
                            current_coeffs,
                            metric_to_use,
                            num_averaged_frames,
                            metric_options,
                            error_message="Exception in acquiring image",
                        )
                        if mode_success
                        else None
                    )
                    if sample is None:
                        mode_success = False
                        metric = np.nan
                        image = np.zeros_like(starting_image)
                    else:
                        image, metric = sample
                        try:
                            metric = round_to_sigfigs(metric, metric_precision)
                        except Exception:
                            metric = np.nan
                            image = np.zeros_like(starting_image)
                            mode_success = False

                        # Catch bad metric calculations
                        if not np.isfinite(metric):
                            mode_success = False
                            if verbose:
                                print(
                                    "\n------- WARNING -------",
                                    "\n Metrics calculation failed",
                                )

                    # Update all metrics / images
                    metrics.append(metric)
                    probe_images.append(image)
                    all_metrics.append(metric)
                    all_images.append(image)
                    if verbose:
                        print(
                            f"    Delta={modal_coeff_deltas[ii]:.6f}, Metric={metric:.6f}"
                        )

                fit_valid = mode_success
                optimal_delta = 0.0
                optimal_metric = np.nan
                optimal_image = np.zeros_like(starting_image)
                if mode_success:
                    try:
                        optimal_delta = _fitted_ao_delta(
                            modal_coeff_deltas, metrics, verbose
                        )
                    except Exception as exc:
                        fit_valid = False
                        if verbose:
                            print(f"AO fit failed: {exc}")

                zero_metric_index = num_mode_samples // 2
                # Zero delta is the same correction already accepted. Retain a
                # higher observed score and its image even when the candidate loses.
                if (
                    np.isfinite(metrics[zero_metric_index])
                    and metrics[zero_metric_index] > current_opt_metric
                ):
                    current_opt_metric = metrics[zero_metric_index]
                    current_opt_image = probe_images[zero_metric_index]
                update = False
                candidate_valid = False

                if np.isfinite(optimal_delta) and optimal_delta != 0:
                    # remeasure metric to verify new position
                    active_coeffs = current_coeffs.copy()
                    active_coeffs[mode] += optimal_delta
                    sample = _measure_ao_trial(
                        mirror,
                        mmc,
                        daq,
                        active_coeffs,
                        current_coeffs,
                        metric_to_use,
                        num_averaged_frames,
                        metric_options,
                        settle_s=0.1,
                        error_message="Exception in acquiring optimal image",
                    )
                    if sample is not None:
                        optimal_image, optimal_metric = sample

                        if np.isfinite(optimal_metric):
                            optimal_metric = round_to_sigfigs(
                                optimal_metric, metric_precision
                            )

                        if verbose:
                            print(
                                f"    Candidate delta: {optimal_delta:.6f}",
                                f"    Candidate metric: {optimal_metric:.5f}\n",
                                sep="\n",
                            )

                        # Acceptance policies only compare valid, applied states.
                        if np.isfinite(optimal_metric):
                            candidate_valid = True
                            if "all" in mode_acceptance:
                                update = True
                            elif "optimal" in mode_acceptance:
                                update = optimal_metric >= current_opt_metric
                            elif "zero" in mode_acceptance:
                                update = optimal_metric >= metrics[zero_metric_index]

                # A quadratic vertex is a proposal, not necessarily the best
                # observed correction. Under "optimal", keep a better valid probe
                # rather than discarding it in favor of the fitted candidate.
                # Failed fits/commands/measurements still invalidate the mode.
                if (
                    "optimal" in mode_acceptance
                    and fit_valid
                    and (candidate_valid or optimal_delta == 0)
                ):
                    best_probe = int(np.argmax(metrics))
                    candidate_score = optimal_metric if candidate_valid else -np.inf
                    if metrics[best_probe] > max(current_opt_metric, candidate_score):
                        selected_delta = float(modal_coeff_deltas[best_probe])
                        selected_coeffs = current_coeffs.copy()
                        selected_coeffs[mode] += selected_delta
                        update = _apply_ao_trial(
                            mirror, selected_coeffs, current_coeffs
                        )
                        if update:
                            optimal_delta = selected_delta
                            optimal_metric = metrics[best_probe]
                            optimal_image = probe_images[best_probe]
                            if verbose:
                                print(
                                    f"    Keeping measured delta: {optimal_delta:.6f}, "
                                    f"metric: {optimal_metric:.6f}"
                                )

                # Update lists dependant on update status
                if update:
                    current_coeffs[mode] += optimal_delta
                else:
                    _restore_ao_correction(mirror, current_coeffs)
                    try:
                        _measure_restored_correction(
                            mirror,
                            mmc,
                            daq,
                            metric_to_use,
                            num_averaged_frames,
                            metric_options,
                            {
                                "step_index": len(optimal_metrics),
                                "iteration": k + 1,
                                "mode_index": int(mode),
                                "mode_name": mode_names[mode],
                                "modal_coefficients": current_coeffs.copy(),
                                "historical_best_metric": float(current_opt_metric),
                                "zero_probe_metric": float(metrics[zero_metric_index]),
                            },
                            save_dir_path,
                        )
                    except AOCancelled:
                        raise
                    except Exception as exc:
                        raise RuntimeError(
                            "Failed to verify restored AO correction"
                        ) from exc
                    optimal_image = current_opt_image
                    optimal_metric = current_opt_metric

                optimal_images.append(optimal_image)
                optimal_metrics.append(optimal_metric)
                current_opt_image = optimal_image
                current_opt_metric = optimal_metric
                all_images.append(optimal_image)
                all_metrics.append(optimal_metric)
                optimal_coeffs.append(current_coeffs.copy())

                update_status.append(update)

                if verbose:
                    print(
                        f"\n+++++     Was mirror updated: {update}     +++++",
                        f"Retained best metric (current iteration): {current_opt_metric:.6f}",
                        sep="\n",
                    )

        # Update the mirror state and positions arrays
        _restore_ao_correction(mirror, optimal_coeffs[-1])
        mirror.update_optimized_array()
        if pos_idx is not None:
            mirror.update_positions_array(pos_idx)

        if verbose:
            print(
                "\n+++++     SENSORLESS AO COMPLETE     +++++",
                f"\nStarting Zernike mode amplitude: \n{starting_coeffs}",
                f"\nFinal optimized Zernike mode amplitude: \n{current_coeffs}",
            )
    except AOCancelled:
        return False
    finally:
        daq.stop_waveform_playback()

    if save_dir_path:
        _save_and_plot_ao_run(
            mirror,
            save_dir_path,
            starting_coef_delta,
            metadata,
            {
                "all_images": all_images,
                "all_metrics": all_metrics,
                "optimal_images": optimal_images,
                "optimal_metrics": optimal_metrics,
                "optimal_coeffs": optimal_coeffs,
                "starting_coeffs": starting_coeffs,
                "starting_metric": [starting_metric],
                "starting_image": starting_image,
                "update_status": update_status,
                "iteration_start_images": iteration_start_images,
                "iteration_start_metrics": iteration_start_metrics,
            },
        )

    return True


# -------------------------------------------------#
# Plotting functions
# -------------------------------------------------#


_PLOT_COLORS = ("b", "g", "r", "c", "m")
_PLOT_MARKERS = ("x", "o", "^", "s", "*")


@contextmanager
def _ao_plot(
    figsize: tuple[float, float],
    save_dir_path: Path | None,
    filename: str,
    show_fig: bool | None,
) -> Iterator[Axes]:
    """Render AO diagnostics without changing the GUI's Matplotlib backend.

    Parameters
    ----------
    figsize : tuple[float, float]
        Figure width and height in inches.
    save_dir_path : Path or None
        Directory for the PNG, or None to skip saving.
    filename : str
        Plot filename.
    show_fig : bool or None
        Use an interactive pyplot figure when true; otherwise render with Agg.

    Yields
    ------
    Axes
        Axes to populate before layout, saving, and optional display.
    """
    from matplotlib import rc_context

    with rc_context(
        {
            "font.size": 14,
            "axes.titlesize": 18,
            "axes.labelsize": 15,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 14,
        }
    ):
        if show_fig:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=figsize)
        else:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            fig = Figure(figsize=figsize)
            FigureCanvasAgg(fig)
            ax = fig.subplots()
        yield ax
        fig.tight_layout()
        if show_fig:
            plt.show()
        if save_dir_path:
            fig.savefig(save_dir_path / filename)


def plot_zernike_coeffs(
    ao_results: dict,
    zernike_mode_names: Sequence[str],
    save_dir_path: Path | None = None,
    show_fig: bool | None = False,
    x_range: float = 0.1,
) -> None:
    """Plot starting and retained Zernike coefficients per iteration.

    Parameters
    ----------
    ao_results : dict
        Loaded AO results and iteration metadata.
    zernike_mode_names : Sequence[str]
        Display labels in coefficient order.
    save_dir_path : Path or None
        Directory for ao_zernike_coeffs.png, or None to skip saving.
    show_fig : bool or None
        Display interactively when true; otherwise use offscreen rendering.
    x_range : float
        Symmetric horizontal coefficient extent.
    """
    from matplotlib.ticker import FormatStrFormatter

    metadata = ao_results["metadata"]
    num_iterations = int(metadata["num_iterations"])
    optimal_coeffs = np.array(ao_results["optimal_coeffs"])
    starting_coeffs = np.array(ao_results["starting_coeffs"])
    # Current stores contain one correction per mode update. Older stores
    # contain only the final correction from each iteration.
    if optimal_coeffs.shape[0] != num_iterations:
        num_modes = len(metadata["modes_to_optimize"])
        optimal_coeffs = optimal_coeffs.reshape(num_iterations, num_modes, -1)[:, -1, :]

    indices = np.arange(len(zernike_mode_names))
    with _ao_plot((7.5, 8), save_dir_path, "ao_zernike_coeffs.png", show_fig) as ax:
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.scatter(
            starting_coeffs[indices],
            indices,
            s=140,
            marker="*",
            color="k",
            label="Starting Coeffs",
        )
        for j in range(num_iterations):
            ax.scatter(
                optimal_coeffs[j, indices],
                indices,
                color=_PLOT_COLORS[j % len(_PLOT_COLORS)],
                s=125,
                marker=_PLOT_MARKERS[j % len(_PLOT_MARKERS)],
                alpha=0.5,
                label=f"Iter.: {j + 1}",
            )
        for i in indices:
            ax.axhline(y=i, linestyle="--", linewidth=1, color="k")
        ax.axvline(0, color="k", linestyle="-", linewidth=1)
        ax.set(
            yticks=indices,
            yticklabels=zernike_mode_names,
            xlabel=r"$\vert Z_n \vert$",
            title="Zernike Coefficients per Iteration",
            xlim=(-x_range, x_range),
        )
        ax.legend(loc="upper right")
        ax.grid(False)


def plot_metric_progress(
    ao_results: dict,
    zernike_mode_names: Sequence[str],
    display_optimal: bool = True,
    display_zero: bool = True,
    save_dir_path: Path | None = None,
    show_fig: bool | None = False,
) -> None:
    """Plot zero-probe and retained metrics for each optimized mode.

    Parameters
    ----------
    ao_results : dict
        Loaded AO results with the per-probe metric history.
    zernike_mode_names : Sequence[str]
        Fallback mode labels when names are absent from stored metadata.
    display_optimal, display_zero : bool
        Include retained and zero-perturbation metrics, respectively.
    save_dir_path : Path or None
        Directory for ao_metrics.png, or None to skip saving.
    show_fig : bool or None
        Display interactively when true; otherwise use offscreen rendering.
    """
    metadata = ao_results["metadata"]
    num_mode_samples = int(metadata["num_mode_samples"])
    num_iterations = int(metadata["num_iterations"])
    modes_to_optimize = metadata["modes_to_optimize"]
    num_modes = len(modes_to_optimize)
    mode_names = metadata.get("modes_to_optimize_names")
    if mode_names is None:
        mode_names = [zernike_mode_names[i] for i in modes_to_optimize]

    optimal_metrics = np.array(ao_results["optimal_metrics"]).reshape(
        num_iterations, num_modes
    )
    metrics = np.array(ao_results["all_metrics"][1:]).reshape(
        num_iterations, num_modes, num_mode_samples + 1
    )
    zero_metrics = metrics[:, :, num_mode_samples // 2]
    indices = np.arange(num_modes)

    with _ao_plot((10, 6), save_dir_path, "ao_metrics.png", show_fig) as ax:
        for i in range(num_iterations):
            color = _PLOT_COLORS[i % len(_PLOT_COLORS)]
            marker = _PLOT_MARKERS[i % len(_PLOT_MARKERS)]
            if display_zero:
                ax.plot(
                    indices,
                    zero_metrics[i],
                    color=color,
                    marker=marker,
                    label=f"\u0394=0, iteration {i}",
                    linestyle="--",
                    linewidth=1,
                )
            if display_optimal:
                ax.plot(
                    indices,
                    optimal_metrics[i],
                    color=color,
                    marker=marker,
                    label=f"optimal iteration {i}",
                    linestyle="-",
                    linewidth=1,
                )
        ax.set(
            title="Metric Progress per Iteration",
            ylabel=str(metadata["metric_name"]),
            xticks=indices,
        )
        ax.set_xticklabels(mode_names, rotation=60, ha="right", fontsize=16)
        ax.legend()


# -------------------------------------------------#
# Functions for preparing data
# -------------------------------------------------#


def get_image_center(image: NDArray, threshold: float | None) -> tuple[int, int]:
    """Find the center of an above-threshold binary mask.

    Parameters
    ----------
    image : NDArray
        Two-dimensional camera image.
    threshold : float or None
        Foreground intensity threshold; None uses the image midpoint.

    Returns
    -------
    tuple[int, int]
        Estimated (x, y) pixel center, or the image midpoint when localization
        fails or the mask is empty.
    """
    try:
        binary_image = image > threshold
        center_y, center_x = center_of_mass(binary_image)
        if not np.isfinite(center_x) or not np.isfinite(center_y):
            raise ValueError("Could not determine image center from threshold mask")
        center = (int(center_x), int(center_y))
    except Exception:
        center = (image.shape[1] // 2, image.shape[0] // 2)
    return center


def get_cropped_image(
    image: NDArray, crop_size: int, center: tuple[int, int] | None
) -> NDArray:
    """Crop the final Y/X axes around a pixel center.

    Parameters
    ----------
    image : NDArray
        Image or stack with spatial axes last.
    crop_size : int
        Half-width of the requested crop in pixels.
    center : tuple[int, int] or None
        (x, y) pixel center; None locates it using the default threshold.

    Returns
    -------
    NDArray
        Crop view, clipped to the image bounds.
    """
    if center is None:
        center = get_image_center(image, threshold=1000)

    height, width = image.shape[-2:]
    x, y = center
    return image[
        ...,
        max(y - crop_size, 0) : min(y + crop_size, height),
        max(x - crop_size, 0) : min(x + crop_size, width),
    ]


# -------------------------------------------------#
# Functions for fitting and calculations
# -------------------------------------------------#


def gauss2d(
    coords_xy: NDArray,
    amplitude: float,
    center_x: float,
    center_y: float,
    sigma_x: float,
    sigma_y: float,
    offset: float,
) -> NDArray:
    """Adapt the upstream Gaussian model to SciPy's axis-aligned curve fit.

    Parameters
    ----------
    coords_xy : NDArray
        X and Y coordinate arrays in pixels.
    amplitude, offset : float
        Gaussian peak above background and constant background.
    center_x, center_y : float
        Spot center coordinates in pixels.
    sigma_x, sigma_y : float
        Gaussian standard deviations in pixels.

    Returns
    -------
    NDArray
        Flattened model intensities in image order.
    """
    x, y = coords_xy
    return _GAUSSIAN_2D.model(
        (y, x), np.array([amplitude, center_x, center_y, sigma_x, sigma_y, offset, 0.0])
    ).ravel()


def compute_otf_support_px(img: NDArray, psf_radius_px: float) -> int:
    """Compute the DCT cutoff in bins of the shorter image dimension.

    Parameters
    ----------
    img : NDArray
        2D image.
    psf_radius_px : float
        Estimated point spread function (PSF) radius in pixels.

    Returns
    -------
    cutoff : int
        OTF support radius in shorter-axis DCT frequency bins.
    """
    w = min(img.shape)
    psf_radius_px = max(1, np.ceil(psf_radius_px))  # clip all PSF radii below 1 px to 1
    cutoff = np.ceil(w / (2 * psf_radius_px)).astype(int)

    return cutoff


def shannon(spectrum_2d: NDArray, otf_support_px: int = 100) -> float:
    """Score logarithmic Shannon entropy within the DCT's OTF support.

    Parameters
    ----------
    spectrum_2d : NDArray
        Two-dimensional DCT spectrum in unshifted frequency order.
    otf_support_px : int
        OTF support radius in bins of the shorter image dimension.

    Returns
    -------
    float
        Base-10 logarithm of spectral entropy, or NaN with no measurable entropy.
    """
    h, w = spectrum_2d.shape
    y, x = np.ogrid[:h, :w]

    # DCT bin spacing is inversely proportional to the corresponding image
    # dimension. A circular cutoff in spatial frequency is an ellipse in
    # coefficient indices for a rectangular sensor ROI.
    short_axis = min(h, w)
    support = ((x * short_axis / w) ** 2 + (y * short_axis / h) ** 2) < (
        otf_support_px**2
    )
    spectrum_values = np.abs(spectrum_2d[support])

    # Calculate total energy
    total_energy = np.sum(spectrum_values)
    if total_energy <= 0:
        return np.nan

    # Define probabilities
    p = spectrum_values / total_energy
    p = p[p > 0]

    # Calculate entropy and metric
    entropy = -np.sum(p * np.log2(p))
    return float(np.log10(entropy)) if entropy > 0 else np.nan


def quadratic_fit(x: NDArray, y: NDArray) -> Sequence[float]:
    """
    Quadratic function for curve fitting.

    Parameters
    ----------
    x : NDArray
        1D x-axis data.
    y : NDArray
        1D y-axis data.

    Returns
    -------
    coeffs : Sequence[float]
        Fitting parameters.
    """
    A = np.vstack([x**2, x, np.ones_like(x)]).T
    coeffs = np.linalg.lstsq(A, y, rcond=None)[0]

    return coeffs


# -------------------------------------------------#
# Functions to calculate image metrics
# -------------------------------------------------#


def metric_brightness(
    image: NDArray,
    crop_size: int | None = None,
    threshold: float | None = 100,
    percentile: float | None = None,
    image_center: tuple[int, int] | None = None,
    return_image: bool | None = False,
) -> float | tuple[float, NDArray]:
    """Score maximum brightness or the mean of an upper intensity percentile.

    Parameters
    ----------
    image : NDArray
        2D image or stack, reduced by maximum projection when three-dimensional.
    crop_size : int or None
        Optional crop half-width in pixels.
    threshold : float or None
        Threshold used to localize the crop center.
    percentile : float or None
        Average pixels at or above this percentile; None uses the maximum.
    image_center : tuple[int, int] or None
        Optional (x, y) crop center.
    return_image : bool or None
        Also return the processed image when true.

    Returns
    -------
    float or tuple[float, NDArray]
        Brightness score, optionally paired with the cropped or projected image.
    """
    if crop_size:
        if image_center is None:
            center = get_image_center(image, threshold)
        else:
            center = image_center
        image = get_cropped_image(image, crop_size, center)

    if len(image.shape) == 3:
        image = np.max(image, axis=0)

    if percentile:
        image_perc = np.percentile(image, percentile)
        max_pixels = image[image >= image_perc]
        image_max = np.mean(max_pixels)
    else:
        image_max = np.max(image)

    if return_image:
        return float(image_max), image
    else:
        return float(image_max)


def metric_shannon_dct(
    image: NDArray,
    psf_radius_px: float = 3,
    crop_size: int | None = None,
    threshold: float | None = 300,
    image_center: tuple[int, int] | None = None,
    return_image: bool | None = False,
) -> float | tuple[float, NDArray]:
    """Compute Shannon entropy of the DCT within the estimated OTF support.

    Parameters
    ----------
    image : NDArray
        Two-dimensional camera image.
    psf_radius_px : float
        Estimated PSF radius in pixels.
    crop_size : int or None
        Optional crop half-width in pixels; None uses the full image.
    threshold : float or None
        Foreground threshold for locating the crop center.
    image_center : tuple[int, int] or None
        Optional (x, y) center in camera pixels.
    return_image : bool or None
        Also return the processed image when true.

    Returns
    -------
    float or tuple[float, NDArray]
        DCT entropy score, or NaN for a uniform image; optionally paired with the
        image used for the transform.
    """
    # Crop image if necessary
    if crop_size:
        if image_center is None:
            center = get_image_center(image, threshold)
        else:
            center = image_center
        image = get_cropped_image(image, crop_size, center)

    # Uniform images contain no focus information (including DCT roundoff).
    score = (
        np.nan
        if np.ptp(image) == 0
        else shannon(
            dctn(image.astype(np.float32), norm="ortho"),
            compute_otf_support_px(image, psf_radius_px),
        )
    )
    return (score, image) if return_image else score


def metric_laplacian_variance(
    image: NDArray,
    crop_size: int | None = None,
    threshold: float | None = 1000,
    image_center: tuple[int, int] | None = None,
    bg_percentile: float = 10.0,
    normalize: bool = True,
    return_image: bool | None = False,
) -> float | tuple[float, NDArray]:
    """Compute a focus metric from the variance of the image Laplacian.

    Larger values indicate sharper images. The optional background subtraction
    and normalization make the metric less dependent on camera offset and laser
    power while preserving high-frequency structure.

    Parameters
    ----------
    image : NDArray
        Two- or three-dimensional camera image.
    crop_size : int or None
        Half-width of the optional crop in pixels.
    threshold : float or None
        Intensity threshold used to locate the image center.
    image_center : tuple[int, int] or None
        Optional center coordinates for cropping.
    bg_percentile : float
        Percentile subtracted as camera background.
    normalize : bool
        Whether to normalize by the upper intensity percentile.
    return_image : bool or None
        Whether to return the processed image with the metric.

    Returns
    -------
    float or tuple[float, NDArray]
        Laplacian-variance metric, optionally paired with the processed image.
    """
    if crop_size:
        center = image_center or get_image_center(image, threshold)
        image = get_cropped_image(image, crop_size, center)

    if len(image.shape) == 3:
        image = np.max(image, axis=0)

    image = image.astype(np.float32, copy=False)
    image = image - np.percentile(image, bg_percentile)
    image[image < 0] = 0

    if normalize:
        scale = np.percentile(image, 99.9)
        if not np.isfinite(scale) or scale <= 0:
            metric = np.nan
            return (metric, image) if return_image else metric
        image = image / scale

    laplacian = laplace(image)
    metric = float(np.var(laplacian))
    if not np.isfinite(metric) or metric <= 0:
        metric = np.nan

    if return_image:
        return metric, image
    return metric


def _initial_gaussian_center(image: NDArray, threshold: float) -> tuple[float, float]:
    """Locate the initial spot using an intensity threshold, without a fallback.

    Parameters
    ----------
    image : NDArray
        Finite two-dimensional camera image.
    threshold : float
        Intensity above which a spot contributes to its weighted center.

    Returns
    -------
    tuple[float, float]
        Intensity-weighted center (x, y) of the above-threshold pixels.

    Raises
    ------
    ValueError
        If the image is invalid or contains no signal above the threshold.
    """
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not image.size or not np.all(np.isfinite(image)):
        raise ValueError("Gaussian AO requires a finite, nonempty 2D image")
    mask = image > threshold
    if not np.any(mask):
        raise ValueError(
            f"Gaussian AO starting image has no spot above threshold {threshold:g}"
        )
    ys, xs = np.nonzero(mask)
    weights = image[mask] - threshold
    return float(np.average(xs, weights=weights)), float(
        np.average(ys, weights=weights)
    )


def metric_gauss2d(
    image: NDArray,
    crop_size: int = 128,
    threshold: float = 1000,
    image_center: tuple[float, float] | None = None,
    return_image: bool = False,
    *,
    center_radius_px: float = 16.0,
) -> float | tuple[float, NDArray]:
    """Fit a single Gaussian spot constrained by its initial AO location.

    Parameters
    ----------
    image : NDArray
        2D image.
    crop_size : int, optional
        Half-width of the fixed crop in pixels; zero uses the full image.
    threshold : float, optional
        Threshold for locating the spot when no initial center is supplied.
        AO determines this center once from its starting image.
    image_center : tuple[float, float] or None
        Initial spot center (x, y), held fixed throughout an AO optimization.
    return_image : bool, optional
        Also return the normalized crop, including when a fit fails.
    center_radius_px : float, optional
        Maximum fitted-center displacement on each axis from the initial
        center. Both Gaussian FWHM widths must exceed one pixel. Fits pinned to
        the center or sigma bounds are invalid rather than rewarded.

    Returns
    -------
    float or tuple[float, NDArray]
        Weighted amplitude/width/symmetry score (NaN for invalid fits),
        optionally with the normalized crop.
    """
    image = np.asarray(image, dtype=float)
    weighted_metric = np.nan
    try:
        if image.ndim != 2 or not image.size or not np.all(np.isfinite(image)):
            raise ValueError("Expected a finite, nonempty 2D image")
        center = (
            _initial_gaussian_center(image, threshold)
            if image_center is None
            else image_center
        )
        if (
            len(center) != 2
            or not np.all(np.isfinite(center))
            or not 0 <= center[0] < image.shape[1]
            or not 0 <= center[1] < image.shape[0]
            or not np.isfinite(center_radius_px)
            or center_radius_px <= 0
        ):
            raise ValueError("Invalid initial spot center or center bounding box")
        origin_x = origin_y = 0
        if crop_size:
            crop_center = (round(center[0]), round(center[1]))
            origin_x = max(crop_center[0] - crop_size, 0)
            origin_y = max(crop_center[1] - crop_size, 0)
            image = get_cropped_image(image, crop_size, crop_center)
        prior_x, prior_y = center[0] - origin_x, center[1] - origin_y
        image_max = np.max(image)
        if image_max <= 0 or np.ptp(image) == 0:
            raise ValueError("No spot contrast in the initial spot crop")
        image = image / image_max
        y, x = np.indices(image.shape, dtype=float)
        background = float(np.median(image))
        # Clip bounds in crop coordinates, including crops at camera edges.
        lower_x = max(0.0, prior_x - center_radius_px)
        upper_x = min(image.shape[1] - 1.0, prior_x + center_radius_px)
        lower_y = max(0.0, prior_y - center_radius_px)
        upper_y = min(image.shape[0] - 1.0, prior_y + center_radius_px)
        # The requested minimum is a full width, while gauss2d fits sigma.
        fwhm_per_sigma = 2.0 * np.sqrt(2.0 * np.log(2.0))
        sigma_floor = (1.0 + 1e-6) / fwhm_per_sigma
        lower = [0, lower_x, lower_y, sigma_floor, sigma_floor, 0]
        upper = [1.5, upper_x, upper_y, 100, 100, 10]
        initial_guess = (
            image.max() - background,
            prior_x,
            prior_y,
            3,
            3,
            max(background, 0.0),
        )
        popt, _ = curve_fit(
            gauss2d,
            (x, y),
            image.ravel(),
            p0=initial_guess,
            bounds=(lower, upper),
            maxfev=1000,
        )
        if not np.all(np.isfinite(popt)):
            raise ValueError("Nonfinite Gaussian fit parameters")
        # A boundary solution can represent a hot pixel or a spot outside
        # the allowed region; neither should drive the mirror correction.
        bound_hits = []
        for index, name in enumerate(("center_x", "center_y", "sigma_x", "sigma_y"), 1):
            for side, bounds in (("lower", lower), ("upper", upper)):
                if np.isclose(popt[index], bounds[index], atol=1e-4, rtol=0):
                    bound_hits.append(
                        f"{name}={popt[index]:.6g} px ({side} bound {bounds[index]:.6g})"
                    )
                    if index in (3, 4):
                        bound_hits[-1] += (
                            f"; FWHM={popt[index] * fwhm_per_sigma:.6g} px"
                            f" ({side} bound {bounds[index] * fwhm_per_sigma:.6g} px)"
                        )
        if bound_hits:
            raise ValueError("Gaussian fit reached a bound: " + "; ".join(bound_hits))
        amplitude, _, _, sigma_x, sigma_y, _ = popt
        sigma_area = sigma_x * sigma_y
        ellipticity = abs(sigma_x - sigma_y) / (sigma_x + sigma_y)
        score = amplitude / sigma_area**2 * np.exp(-4.0 * ellipticity**2)
        if not np.isfinite(score) or score <= 0:
            raise ValueError("Invalid Gaussian metric")
        weighted_metric = float(score)
    except Exception as exc:
        warning("AO GAUSSIAN FIT INVALID", str(exc))

    return (weighted_metric, image) if return_image else weighted_metric


def metric_localize_gauss2d(image: NDArray) -> float:
    """Score localized spots by inverse median fitted lateral sigma.

    Parameters
    ----------
    image : NDArray
        Two-dimensional camera image passed to the calibrated spot localizer.

    Returns
    -------
    float
        Inverse median accepted fitted lateral sigma, or NaN on failure.
    """
    from localize_psf.fit_psf import gaussian3d_psf_model
    from localize_psf.localize import (
        get_coords,
        get_param_filter,
        localize_beads_generic,
    )

    dxy = 0.115
    spacing = (1, dxy, dxy)
    try:
        param_filter = get_param_filter(
            get_coords((1, *image.shape), spacing),
            fit_dist_max_err=(0, dxy * 2),
            min_spot_sep=(0, 1),
            amp_bounds=(1000, 65000),
            dist_boundary_min=(0, 1.0),
            sigma_bounds=((0, 0.100), (1, 2.0)),
        )
        _, fit_results, _ = localize_beads_generic(
            image,
            spacing,
            threshold=1000,
            roi_size=(1, int(dxy * 9), int(dxy * 9)),
            filter_sigma_small=None,
            filter_sigma_large=None,
            min_spot_sep=(0, 1),
            model=gaussian3d_psf_model(),
            filter=param_filter,
            max_nfit_iterations=100,
            use_gpu_fit=False,
            use_gpu_filter=False,
            return_filtered_images=False,
            fit_filtered_images=False,
            verbose=False,
        )
        return 1.0 / np.median(fit_results["fit_params"][fit_results["to_keep"], 4])
    except Exception as e:
        print(f"2d localization and fit exceptions: {e}")
        return np.nan


# -------------------------------------------------#
# Helper function for generating grid
# -------------------------------------------------#


def run_ao_grid_mapping(
    ao_dict: dict,
    stage_positions: list,
    position_indices: list[int] | None = None,
    previous_grid_coefficients: NDArray | None = None,
    previous_grid_reference_state: str | None = None,
    num_tile_positions: int = 1,
    num_scan_positions: int = 1,
    verbose: bool = True,
    correction_history: AOCorrectionHistory | None = None,
    time_idx: int = 0,
    z_idx: int = 0,
    stop_requested: Callable[[], bool] | None = None,
    *,
    save_dir_path: Path,
    mmc: CMMCorePlus,
    mirror: AOMirror,
    daq: OPMNIDAQ,
    grid_bounds_um: dict,
    tile_bounds_um: NDArray,
    angle_deg: float,
    camera_zstage_orientation: str,
    spatial_geometry: dict | None = None,
) -> AOGridResult | None:
    """Measure equal spatial cells and assign one correction to each whole tile.

    Parameters
    ----------
    stage_positions : list
        Experimental stage positions. Optimized for stage scan acquisitions
    position_indices : list[int] or None
        Global AO position-array indices represented by ``stage_positions``.
        ``None`` maps the positions contiguously from index zero.
    previous_grid_coefficients : numpy.ndarray or None
        Coarse AO-grid coefficients from the preceding logical Z level, in the
        same grid-point order. ``None`` starts every AO point from the GUI state.
    previous_grid_reference_state : str or None
        Mirror reference associated with ``previous_grid_coefficients``.
    ao_dict : dict
        A dictionary containing AO optimization parameters
    num_tile_positions : int
        Number of lateral tile positions represented in the grid.
    num_scan_positions : int
        Number of scan-axis positions represented in the grid.
    save_dir_path : Path
        Explicit destination for grid geometry and optimization results.
    verbose : bool, optional
        Print additional optimization progress.

    correction_history : AOCorrectionHistory or None
        Acquisition-scoped initializer and completed-result history.
    time_idx : int
        Logical acquisition timepoint.
    z_idx : int
        Logical acquisition depth layer.

    stop_requested : callable or None
        Cooperative cancellation predicate checked between grid positions.
    mmc : CMMCorePlus
        Camera and stages owned by the acquisition engine.
    mirror : AOMirror
        Adaptive optics mirror.
    daq : OPMNIDAQ
        Camera-clocked laser and galvo controller.
    grid_bounds_um : dict
        Explicit overall acquisition bounds in laboratory scan X/stage Y, um.
    tile_bounds_um : numpy.ndarray
        Camera-extended tile footprints in that same frame, as xmin/xmax/ymin/ymax.
    angle_deg : float
        Calibrated OPM angle for the laboratory-to-stage transform.
    camera_zstage_orientation : str
        Configured sign of physical Z for increasing sample depth.
    spatial_geometry : dict or None
        Planner's explicit requested-bound provenance and commanded support.

    Returns
    -------
    AOGridResult or None
        Completed coarse-grid corrections, or None on cooperative stop.

    Raises
    ------
    RuntimeError
        If a grid-point optimization fails to complete.
    KeyError
        If the AO configuration omits a required optimization setting.
    ValueError
        If global position indices do not match the supplied stage positions.
    """
    if verbose:
        print(
            "\n++++++++++++++++ RUNNING SENSORLESS GRID AO ++++++++++++++++\n",
            f"\nAO save directory: {save_dir_path}",
            f"\nNumber of experiment stage positions: {len(stage_positions)}\n",
        )
    if position_indices is None:
        position_indices = list(range(len(stage_positions)))
    if len(position_indices) != len(stage_positions):
        raise ValueError(
            "AO grid position indices must match the number of stage positions"
        )

    ao_stage_positions = ao_grid_positions(
        stage_positions,
        num_scan_positions=num_scan_positions,
        num_tile_positions=num_tile_positions,
        bounds_um=grid_bounds_um,
        angle_deg=angle_deg,
        camera_zstage_orientation=camera_zstage_orientation,
    )
    cells = ao_grid_cells(grid_bounds_um, num_scan_positions, num_tile_positions)
    # Validate the complete mapping before moving or optimizing any grid point.
    ao_grid_indices = nearest_ao_grid_indices(
        stage_positions,
        ao_stage_positions,
        cell_bounds_um=cells,
        tile_bounds_um=tile_bounds_um,
    )

    # Save AO optimization results here
    num_ao_pos = len(ao_stage_positions)
    ao_grid_wfc_coeffs = np.zeros(
        (
            num_ao_pos,
            mirror.positions_modal_array.shape[1],
        )
    )
    ao_grid_wfc_positions = np.zeros(
        (
            num_ao_pos,
            mirror.positions_voltage_array.shape[1],
        )
    )
    if previous_grid_coefficients is not None:
        previous_grid_coefficients = np.asarray(previous_grid_coefficients)
        if previous_grid_coefficients.shape != ao_grid_wfc_coeffs.shape:
            raise ValueError(
                "Previous-Z AO grid coefficients must match the current coarse grid"
            )
        if previous_grid_reference_state is None:
            raise ValueError(
                "Previous-Z AO grid coefficients require a mirror reference state"
            )

    mirror_state = ao_dict["starting_correction"]
    contexts = [
        {
            "time_idx": time_idx,
            "z_idx": z_idx,
            "position": ("grid", num_scan_positions, num_tile_positions, i),
        }
        for i in range(num_ao_pos)
    ]
    layer_initializers = None
    if correction_history is None:
        gui_start_coefficients, grid_reference_state = initial_correction(
            mirror, mirror_state
        )
        if previous_grid_reference_state is not None:
            grid_reference_state = previous_grid_reference_state
    else:
        grid_reference_state = correction_history.reference_state
        if correction_history.settings["sequential_correction"] == PREVIOUS_Z:
            # Resolve all previous-layer matches before moving to any grid point.
            layer_initializers = [
                correction_history.initializer(**context) for context in contexts
            ]

    # Run AO optimization for each stage position
    if verbose:
        print(
            "---------------- AO GRID GENERATION ---------------",
            f"\nNumber of positions for AO GRID: {num_ao_pos}",
            f"\nNum. AO Tile positions (Y): {num_tile_positions}",
            f"\nNum. AO Scan positions (X): {num_scan_positions}\n",
        )

    save_dir_path.mkdir(parents=True, exist_ok=True)

    print(
        "---------------- AO Save path ---------------"
        f"\nSaving AO grid mapping data to: {save_dir_path} \n"
    )
    # save stage positions
    import json

    ao_positions_path = save_dir_path / Path("ao_stage_positions.json")
    exp_positions_path = save_dir_path / Path("exp_stage_positions.json")
    with open(ao_positions_path, "w") as file:
        json.dump(ao_stage_positions, file, indent=4)
    with open(exp_positions_path, "w") as file:
        json.dump(
            [
                {
                    key: (
                        float(np.round(value, 3))
                        if key
                        in {
                            "x",
                            "y",
                            "z",
                            "lab_scan_um",
                            "scan_reference_z_um",
                            "sample_depth_um",
                            "stage_depth_offset_um",
                        }
                        else value
                    )
                    for key, value in position.items()
                }
                for position in stage_positions
            ],
            file,
            indent=4,
        )

    geometry_path = save_dir_path / "ao_grid_geometry.json"
    geometry_metadata = {
        "schema_version": 1,
        "units": "um",
        "coordinate_frame": "depth_normalized_laboratory_scan_x_stage_y",
        "grid_bounds_um": {
            axis: np.round(values, 3).tolist()
            for axis, values in grid_bounds_um.items()
        },
        "cell_bounds_um": np.round(cells, 3).tolist(),
        "tile_bounds_um": np.round(tile_bounds_um, 3).tolist(),
        "position_indices": list(position_indices),
        "tile_ao_indices": ao_grid_indices.tolist(),
        "assignment": "largest_xy_overlap_area",
        "tie_break": "lowest_grid_index_y_major_x_minor",
        "correction_scope": "entire_tile",
        "spatial_geometry": rounded_geometry_metadata(spatial_geometry),
        "ao_positions": [
            stage_coordinate_metadata(
                position,
                angle_deg=angle_deg,
                camera_zstage_orientation=camera_zstage_orientation,
            )
            for position in ao_stage_positions
        ],
    }
    with open(geometry_path, "w") as file:
        json.dump(geometry_metadata, file, indent=4)

    # Visit AO stage positions and measure best WFC positions
    if verbose:
        print("\n\nStarting AO grid optimization . . .")
    for ao_pos_idx, context in enumerate(contexts):
        if stop_requested is not None and stop_requested():
            return None
        if verbose:
            print(
                f"+++ \nMoving stage to position {ao_pos_idx + 1}/{num_ao_pos}: \n{ao_stage_positions[ao_pos_idx]}+++"
            )

        target_x = ao_stage_positions[ao_pos_idx]["x"]
        target_y = ao_stage_positions[ao_pos_idx]["y"]
        target_z = ao_stage_positions[ao_pos_idx]["z"]

        mmc.setPosition(np.round(target_z, 3))
        mmc.waitForDevice(mmc.getFocusDevice())
        mmc.setXYPosition(np.round(float(target_x), 3), np.round(float(target_y), 3))
        current_x, current_y = mmc.getXYPosition()

        while not (np.isclose(current_x, target_x, 0.0, 1.0)) or not (
            np.isclose(current_y, target_y, 0.0, 1.0)
        ):
            current_x, current_y = mmc.getXYPosition()
            time.sleep(0.5)

        geometry_metadata["ao_positions"][ao_pos_idx]["stage_readback_um"] = {
            "x": float(np.round(current_x, 3)),
            "y": float(np.round(current_y, 3)),
            "z": float(np.round(mmc.getZPosition(), 3)),
        }
        with open(geometry_path, "w") as file:
            json.dump(geometry_metadata, file, indent=4)

        current_save_dir = save_dir_path / Path(f"grid_pos_{int(ao_pos_idx)}")
        current_save_dir.mkdir(exist_ok=True)

        if layer_initializers is not None:
            initializer = layer_initializers[ao_pos_idx]
        elif correction_history is not None:
            initializer = correction_history.initializer(**context)
        else:
            initializer = {
                "starting_mirror_coefficients": (
                    gui_start_coefficients
                    if previous_grid_coefficients is None
                    else previous_grid_coefficients[ao_pos_idx]
                ),
                "starting_reference_state": grid_reference_state,
                "starting_coefficients_source": (
                    "GUI state" if previous_grid_coefficients is None else "previous Z"
                ),
            }
        completed = run_ao_optimization(
            mmc=mmc,
            mirror=mirror,
            daq=daq,
            stop_requested=stop_requested,
            exposure_ms=ao_dict["exposure_ms"],
            channel_states=ao_dict["channel_states"],
            metric_to_use=ao_dict["metric"],
            daq_mode=ao_dict["daq_mode"],
            image_mirror_range_um=ao_dict["image_mirror_range_um"],
            num_iterations=ao_dict["iterations"],
            num_mode_samples=ao_dict["num_mode_samples"],
            starting_coef_delta=ao_dict["modal_delta"],
            coef_delta_scale=ao_dict["modal_alpha"],
            metric_precision=ao_dict["metric_precision"],
            modes_to_optimize=ao_dict["modes_to_optimize"],
            starting_mirror_state=mirror_state,
            **initializer,
            mode_acceptance=ao_dict["metric_acceptance"],
            num_averaged_frames=ao_dict["num_averaged_frames"],
            pos_idx=None,
            save_dir_path=current_save_dir,
            verbose=verbose,
        )
        if completed is not True:
            if stop_requested is not None and stop_requested():
                return None
            raise RuntimeError("AO grid optimization did not complete")
        if correction_history is not None:
            correction_history.complete(mirror.current_coeffs, **context)
        ao_grid_wfc_coeffs[ao_pos_idx] = mirror.current_coeffs.copy()
        ao_grid_wfc_positions[ao_pos_idx] = mirror.current_voltage.copy()

    if verbose:
        print("\n++++++++++++++++ AO GRID OPTIMIZATION COMPLETE ++++++++++++++++\n")

    # Map ao_grid_wfc_coeffs to experiment stage positions.
    position_wfc_coeffs = mirror.positions_modal_array.copy()
    position_wfc_positions = mirror.positions_voltage_array.copy()
    for local_pos_idx, ao_grid_idx in enumerate(ao_grid_indices):
        # Assign AO data
        pos_idx = int(position_indices[local_pos_idx])
        position_wfc_positions[pos_idx] = ao_grid_wfc_positions[ao_grid_idx]
        position_wfc_coeffs[pos_idx] = ao_grid_wfc_coeffs[ao_grid_idx]

        if DEBUGGING:
            print(
                f"\n\n ++++ AO grid position: {ao_stage_positions[ao_grid_idx]} ++++",
                f"\n ++++ Exp. stage position: {stage_positions[local_pos_idx]} ++++",
            )
    mirror.positions_modal_array = position_wfc_coeffs
    mirror.positions_voltage_array = position_wfc_positions

    if verbose:
        print("\nAO grid mapping complete. Mirror positions array updated.")
    return AOGridResult(
        modal_coefficients=ao_grid_wfc_coeffs.copy(),
        actuator_positions=ao_grid_wfc_positions.copy(),
        reference_state=grid_reference_state,
    )


# -------------------------------------------------#
# Helper functions for saving optimization results
# -------------------------------------------------#


def save_optimization_results(
    all_images: NDArray,
    all_metrics: NDArray,
    optimal_images: NDArray,
    optimal_metrics: NDArray,
    optimal_coeffs: NDArray,
    starting_coeffs: NDArray,
    starting_metric: float | NDArray,
    starting_image: NDArray,
    update_status: NDArray,
    metadata: dict,
    save_dir_path: Path,
    iteration_start_images: NDArray | None = None,
    iteration_start_metrics: NDArray | None = None,
) -> None:
    """Write AO images, metrics, coefficients, and metadata to ao_results.zarr.

    Parameters
    ----------
    all_images, all_metrics : NDArray
        Initial measurement followed by every mode's probe and retained-state
        records. Later iteration baselines are stored separately.
    optimal_images, optimal_metrics : NDArray
        Retained image and acceptance score after each attempted mode.
    optimal_coeffs : NDArray
        Retained modal coefficients after each attempted mode.
    starting_coeffs : NDArray
        Modal coefficients before the first iteration.
    starting_metric : float or NDArray
        Single initial metric, represented as a scalar or one-element array.
    starting_image : NDArray
        Initial camera image.
    update_status : NDArray
        Boolean acceptance status for each attempted mode.
    metadata : dict
        Run settings and initialization provenance, normalized to JSON values.
    save_dir_path : Path
        Parent directory of the AO Zarr store.
    iteration_start_images, iteration_start_metrics : NDArray or None
        Fresh baseline measurements at the beginning of each iteration.
    """
    results_path = save_dir_path / Path("ao_results.zarr")
    # Validate before mode="w" can replace an existing result store.
    attributes = json_metadata(
        {**metadata, "zernike_mode_names": mode_names[: starting_coeffs.size]}
    )
    root = zarr.open_group(
        str(results_path),
        mode="w",
        attributes=attributes,
    )

    # Create datasets in the Zarr store
    root.create_array("all_images", data=all_images)
    root.create_array("all_metrics", data=all_metrics)
    root.create_array("optimal_images", data=optimal_images)
    root.create_array("optimal_metrics", data=optimal_metrics)
    root.create_array("optimal_coeffs", data=optimal_coeffs)
    root.create_array("starting_coeffs", data=starting_coeffs)
    root.create_array("starting_metric", data=np.asarray(starting_metric))
    root.create_array("starting_image", data=starting_image)
    root.create_array("update_status", data=update_status)
    if iteration_start_images is not None:
        root.create_array("iteration_start_images", data=iteration_start_images)
    if iteration_start_metrics is not None:
        root.create_array("iteration_start_metrics", data=iteration_start_metrics)


def load_optimization_results(results_path: Path) -> dict:
    """Load AO results from a Zarr store, including legacy mode-name arrays.

    Parameters
    ----------
    results_path : Path
        Path to the ao_results.zarr directory.

    Returns
    -------
    dict
        Image and metric histories, coefficients, acceptance flags, mode names,
        optional iteration baselines, and stored metadata.
    """
    results = zarr.open_group(str(results_path), mode="r")

    ao_results = {
        name: results[name][:]
        for name in (
            "all_images",
            "all_metrics",
            "optimal_images",
            "optimal_metrics",
            "optimal_coeffs",
            "starting_coeffs",
            "starting_image",
            "update_status",
        )
    }
    ao_results["starting_metric"] = float(
        np.asarray(results["starting_metric"][...]).squeeze().item()
    )
    metadata = dict(results.attrs)
    if "zernike_mode_names" in metadata:
        zernike_mode_names = list(metadata["zernike_mode_names"])
    else:
        zernike_mode_names = [
            name.decode("utf-8") if isinstance(name, bytes) else str(name)
            for name in results["zernike_mode_names"][:]
        ]

    ao_results.update(mode_names=zernike_mode_names, metadata=metadata)
    for name in ("iteration_start_images", "iteration_start_metrics"):
        if name in results:
            ao_results[name] = results[name][:]
    ao_results.update(metadata)

    return ao_results
