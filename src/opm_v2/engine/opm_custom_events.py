"""Provide factories and constants for canonical OPM custom MDA events."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from useq import CustomAction, MDAEvent

from opm_v2.hardware.camera import INTERNAL_TRIGGER_PROPERTIES, camera_roi_from_center
from opm_v2.hardware.confocal import CONFOCAL, plan_confocal
from opm_v2.utils.laser_modes import is_simultaneous

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

ACTION_AO_OPTIMIZE = "AO-optimize"
ACTION_AO_GRID = "AO-grid"
ACTION_AO_MIRROR_UPDATE = "AO-mirrorUpdate"
ACTION_O2O3_AUTOFOCUS = "O2O3-autofocus"
ACTION_MIRROR_MOVE = "Mirror-Move"
ACTION_DAQ = "DAQ"
ACTION_STAGE_MOVE = "Stage-Move"
ACTION_ASI_SETUP_SCAN = "ASI-setupscan"
ACTION_FLUIDICS = "Fluidics"
ACTION_IMAGE_END = "Iterative-Image-End"

# MDASequence metadata used only by Stage Explorer preview scans.  The OPM
# engine consumes this before ordinary useq image events are delegated to the
# upstream engine, then restores the captured speeds during teardown.
STAGE_MOVE_SPEED_METADATA_KEY = "opm_stage_move_speeds_mm_s"

# The first custom action owns the acquisition's position slots and sidecar
# destination. Unlike the mirror's default output path, this belongs to one run.
ACQUISITION_STATE_METADATA_KEY = "opm_acquisition_state"

# Added to camera events emitted by a restarted hardware-triggered tile.  The
# OPM data handler uses this marker to overwrite every frame already written by
# the failed attempt instead of treating the repeated indices as duplicates.
TILE_RETRY_ATTEMPT_METADATA_KEY = "opm_tile_retry_attempt"

VALID_DAQ_MODES = {"2d", "projection", "mirror", "stage"}


def _as_list(value: Any) -> list | None:
    """Convert an optional sequence or NumPy array to a JSON list."""
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _custom_event(
    name: str,
    data: Mapping[str, Any],
    **event_fields: Any,
) -> MDAEvent:
    """Wrap named action data, forwarding event_fields to the useq MDAEvent."""
    return MDAEvent(
        action=CustomAction(name=name, data=dict(data)),
        **event_fields,
    )


def _ao_camera_payload(config: dict, ao: dict, pixel_size_um: float) -> dict:
    """Resolve the AO camera settings from the imaging center and AO scan mode.

    Parameters
    ----------
    config : dict
        Configuration containing the imaging ROI.
    ao : dict
        AO exposure and sweep settings.
    pixel_size_um : float
        Active sample-plane pixel size used for the projection crop.

    Returns
    -------
    dict
        Exposure in milliseconds and camera ROI as pixel (x, y, width, height).

    Raises
    ------
    ValueError
        If the AO scan mode or confocal timing is invalid.
    """
    roi = config["acq_config"]["camera_roi"]
    daq_mode = ao["daq_mode"]
    if daq_mode == "2d":
        camera_crop_y = int(roi["crop_y"])
    elif daq_mode == "projection":
        camera_crop_y = int(ao["image_mirror_range_um"] / pixel_size_um)
    elif daq_mode == CONFOCAL:
        return {
            "exposure_ms": ao["confocal"]["exposure_ms"],
            "camera_crop": list(ao["confocal"]["roi"]),
        }
    else:
        raise ValueError(f"Unknown AO daq mode: {daq_mode}")

    return {
        "exposure_ms": ao["exposure_ms"],
        "camera_crop": camera_roi_from_center(
            [int(roi["center_x"]), int(roi["center_y"])],
            [int(roi["crop_x"]), camera_crop_y],
        ),
    }


def _ao_channel_settings(config: dict) -> tuple[list[bool], list[float]]:
    """Return enabled-line flags and powers in the configured physical laser order."""
    ao_config = config["acq_config"]["AO"]
    channel_ids = config["OPM"]["channel_ids"]
    active_channel_id = ao_config["active_channel_id"]

    channel_states = [channel_id == active_channel_id for channel_id in channel_ids]
    channel_powers = [
        float(ao_config["active_channel_power"]) if active else 0.0
        for active in channel_states
    ]

    if sum(channel_powers) == 0:
        raise ValueError("All AO laser powers are set to 0.")

    return channel_states, channel_powers


def _ao_payload(
    config: dict, output_dir_path: Path | None, pixel_size_um: float
) -> dict:
    """Build the shared AO optimization and grid settings.

    Parameters
    ----------
    config : dict
        OPM acquisition settings.
    output_dir_path : Path or None
        Optional AO output directory.
    pixel_size_um : float
        Active sensor calibration for confocal sweeps.

    Returns
    -------
    dict
        Shared AO event settings.
    """
    ao_config = config["acq_config"]["AO"]
    channel_states, channel_powers = _ao_channel_settings(config)
    payload = {
        "channel_states": channel_states,
        "channel_powers": channel_powers,
        "starting_correction": ao_config["starting_correction"],
        "sequential_correction": ao_config["sequential_correction"],
        "metric_acceptance": ao_config["metric_acceptance"],
        "daq_mode": ao_config["daq_mode"],
        "alignment_stage_name": config["O2O3-autofocus"]["O3_stage_name"],
        "exposure_ms": round(float(ao_config["exposure_ms"]), 2),
        "modal_delta": ao_config["mode_delta"],
        "metric_precision": ao_config["metric_precision"],
        "num_averaged_frames": ao_config["num_averaged_frames"],
        "alignment_refocus_every_n_modes": (
            ao_config["alignment_refocus_every_n_modes"]
            if ao_config["ao_mode"] == "optimize now" and ao_config["daq_mode"] == "2d"
            else 0
        ),
        "modal_alpha": ao_config["mode_alpha"],
        "iterations": ao_config["num_iterations"],
        "num_mode_samples": ao_config["num_mode_samples"],
        "metric": ao_config["metric"],
        "modes_to_optimize": ao_config["modes_to_optimize"],
        "image_mirror_range_um": ao_config["image_mirror_range_um"],
        "apply_existing": False,
        "pos_idx": 0,
        "scan_idx": 0,
        "time_idx": 0,
        "output_path": output_dir_path,
    }
    if ao_config["daq_mode"] == CONFOCAL:
        timing = plan_confocal(
            config,
            payload["image_mirror_range_um"],
            pixel_size_um,
            payload["exposure_ms"],
            ao=True,
        )
        payload["confocal"] = asdict(timing)
    return payload


def create_ao_optimize_event(
    config: dict,
    output_dir_path: Path | None = None,
    *,
    pixel_size_um: float,
) -> MDAEvent:
    """Create a sensorless AO optimization event.

    Parameters
    ----------
    config : dict
        OPM configuration.
    output_dir_path : Path or None
        AO result directory.
    pixel_size_um : float
        Active camera pixel calibration in micrometers.

    Returns
    -------
    MDAEvent
        AO optimization event.
    """
    ao = _ao_payload(config, output_dir_path, pixel_size_um)
    return _custom_event(
        ACTION_AO_OPTIMIZE,
        {
            "AO": ao,
            "Camera": _ao_camera_payload(config, ao, pixel_size_um),
        },
    )


def create_ao_grid_event(
    config: dict,
    output_dir_path: Path | None = None,
    *,
    pixel_size_um: float,
) -> MDAEvent:
    """Create an AO grid-optimization event.

    Parameters
    ----------
    config : dict
        OPM configuration.
    output_dir_path : Path or None
        AO result directory.
    pixel_size_um : float
        Active camera pixel calibration in micrometers.

    Returns
    -------
    MDAEvent
        AO grid event.
    """
    ao_config = config["acq_config"]["AO"]
    ao_payload = _ao_payload(config, output_dir_path, pixel_size_um)
    return _custom_event(
        ACTION_AO_GRID,
        {
            "AO": {
                "stage_positions": None,
                "num_scan_positions": ao_config["num_scan_positions"],
                "num_tile_positions": ao_config["num_tile_positions"],
                "output_path": output_dir_path,
                "apply_ao_map": False,
                "pos_idx": 0,
                "scan_idx": 0,
                "time_idx": 0,
                "ao_dict": ao_payload,
            },
            "Camera": _ao_camera_payload(config, ao_payload, pixel_size_um),
        },
    )


def create_ao_mirror_update_event(
    mirror_coeffs: Sequence[float] | None = None,
    mirror_positions: Sequence[float] | None = None,
) -> MDAEvent | None:
    """Create an event to apply a known AO mirror state.

    Parameters
    ----------
    mirror_coeffs : Sequence[float] or None
        Modal coefficients to apply.
    mirror_positions : Sequence[float] or None
        Direct actuator positions to apply.

    Returns
    -------
    MDAEvent or None
        Mirror-update event, or ``None`` when no state was supplied.
    """
    if mirror_coeffs is None and mirror_positions is None:
        return None
    return _custom_event(
        ACTION_AO_MIRROR_UPDATE,
        {
            "AOmirror": {
                "modal_coeffs": _as_list(mirror_coeffs),
                "positions": _as_list(mirror_positions),
            }
        },
    )


def create_o2o3_autofocus_event(
    exposure_ms: float,
    camera_center: Sequence[int],
    camera_crop: Sequence[int],
    camera_id: str,
) -> MDAEvent:
    """Create an O2/O3 autofocus event.

    Parameters
    ----------
    exposure_ms : float
        Autofocus exposure in milliseconds.
    camera_center : Sequence[int]
        Camera ROI center in X/Y pixels.
    camera_crop : Sequence[int]
        Camera ROI width and height in pixels.
    camera_id : str
        Active Micro-Manager camera device label.

    Returns
    -------
    MDAEvent
        Autofocus event.
    """
    roi = camera_roi_from_center(camera_center, camera_crop)
    return _custom_event(
        ACTION_O2O3_AUTOFOCUS,
        {},
        exposure=float(exposure_ms),
        roi=roi,
        properties=[
            (str(camera_id), prop, value) for prop, value in INTERNAL_TRIGGER_PROPERTIES
        ],
    )


def create_daq_move_event(
    image_mirror_v: float, channel_states: Sequence[bool]
) -> MDAEvent:
    """Create an event that changes the image-mirror neutral voltage.

    Parameters
    ----------
    image_mirror_v : float
        Requested image-mirror voltage.
    channel_states : sequence of bool
        Planned imaging channels for the held-plane waveform.

    Returns
    -------
    MDAEvent
        Mirror-move event.
    """
    return _custom_event(
        ACTION_MIRROR_MOVE,
        {
            "DAQ": {
                "image_mirror_v": float(image_mirror_v),
                "channel_states": list(channel_states),
            }
        },
    )


def create_daq_event(
    mode: str = "2d",
    channel_states: Sequence[bool] | None = None,
    channel_powers: Sequence[float] | None = None,
    channel_exposures_ms: Sequence[float] | None = None,
    camera_center: Sequence[int] | None = None,
    camera_crop: Sequence[int] | None = None,
    interleaved: bool = False,
    laser_mode: str = "interleaved",
    laser_blanking: bool = True,
    image_mirror_range_um: float | None = 0,
    image_mirror_step_um: float | None = 0.4,
) -> MDAEvent:
    """Create an event that programs DAQ and camera acquisition state.

    Parameters
    ----------
    mode : str
        DAQ acquisition mode.
    channel_states : Sequence[bool] or None
        Enabled laser channels.
    channel_powers : Sequence[float] or None
        Laser powers for each channel.
    channel_exposures_ms : Sequence[float] or None
        Camera exposures for each channel.
    camera_center : Sequence[int] or None
        Camera ROI center.
    camera_crop : Sequence[int] or None
        Camera ROI width and height.
    interleaved : bool
        Whether channels share an interleaved scan.
    laser_mode : str
        Interleaved physical lasers or simultaneous 488 + 637 illumination.
    laser_blanking : bool
        Whether camera exposure gates laser output.
    image_mirror_range_um : float or None
        Image-mirror scan range in micrometers.
    image_mirror_step_um : float or None
        Image-mirror step in micrometers.

    Returns
    -------
    MDAEvent
        DAQ configuration event.

    Raises
    ------
    ValueError
        If ``mode`` is not a supported DAQ mode.
    """
    if mode not in VALID_DAQ_MODES:
        raise ValueError(f"Unknown DAQ mode: {mode}")

    channel_states = list(channel_states or [False] * 5)
    channel_powers = list(channel_powers or [0.0] * len(channel_states))
    channel_exposures_ms = list(channel_exposures_ms or [0.0] * len(channel_states))
    camera_center = list(camera_center or [0, 0])
    camera_crop = list(camera_crop or [0, 0])

    return _custom_event(
        ACTION_DAQ,
        {
            "DAQ": {
                "mode": mode,
                "channel_states": channel_states,
                "channel_powers": channel_powers,
                "interleaved": bool(interleaved) and not is_simultaneous(laser_mode),
                "laser_mode": laser_mode,
                "blanking": bool(laser_blanking),
                "image_mirror_range_um": image_mirror_range_um,
                "image_mirror_step_um": image_mirror_step_um,
            },
            "Camera": {
                "exposure_channels": channel_exposures_ms,
                "camera_crop": camera_roi_from_center(camera_center, camera_crop),
            },
        },
    )


def create_stage_event(stage_position: Mapping[str, float]) -> MDAEvent:
    """Create an event that moves the XYZ stage.

    Parameters
    ----------
    stage_position : Mapping[str, float]
        Target X, Y, and Z coordinates.

    Returns
    -------
    MDAEvent
        Stage-move event.
    """
    x_pos = round(float(stage_position["x"]), 3)
    y_pos = round(float(stage_position["y"]), 3)
    z_pos = round(float(stage_position["z"]), 3)
    return MDAEvent(
        x_pos=x_pos,
        y_pos=y_pos,
        z_pos=z_pos,
        action=CustomAction(
            name=ACTION_STAGE_MOVE,
            data={
                "Stage": {
                    "x_pos": x_pos,
                    "y_pos": y_pos,
                    "z_pos": z_pos,
                }
            },
        ),
    )


def create_asi_scan_setup_event(
    start_mm: float,
    end_mm: float,
    speed_mm_s: float,
    *,
    progress: Mapping[str, object] | None = None,
) -> MDAEvent:
    """Create an event that configures ASI stage-scan hardware.

    Parameters
    ----------
    start_mm : float
        Stage-scan start coordinate in millimeters.
    end_mm : float
        Stage-scan end coordinate in millimeters.
    speed_mm_s : float
        Stage speed in millimeters per second.
    progress : Mapping[str, object] or None
        Planned acquisition progress associated with this physical stage scan.
        The engine reports it only after the ASI driver accepts the scan-start
        command.

    Returns
    -------
    MDAEvent
        ASI hardware-configuration event.
    """
    data: dict[str, object] = {
        "ASI": {
            "mode": "scan",
            "scan_axis_start_mm": round(float(start_mm), 6),
            "scan_axis_end_mm": round(float(end_mm), 6),
            "scan_axis_speed_mm_s": float(speed_mm_s),
        }
    }
    if progress is not None:
        # Commands are stored in mm to six places. Convert/round the copied
        # micrometer progress coordinates to the equivalent precision too.
        data["StageScan"] = {
            key: round(float(value), 3) if key in {"x_um", "y_um", "z_um"} else value
            for key, value in progress.items()
        }
    return _custom_event(ACTION_ASI_SETUP_SCAN, data)
