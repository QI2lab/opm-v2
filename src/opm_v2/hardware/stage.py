"""Shared ASI stage adapter settings."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from pymmcore_plus.core import DeviceProperty

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus

XY_SPEED_PROPERTIES = {
    "x": "MotorSpeedX-S(mm/s)",
    "y": "MotorSpeedY-S(mm/s)",
}


def constrain_stage_speed(prop: DeviceProperty, speed: float) -> float:
    """Clamp a speed to the adapter's range and supported numeric values.

    Parameters
    ----------
    prop : DeviceProperty
        Numeric stage-speed property supplied by the adapter.
    speed : float
        Requested speed in the property's units (mm/s for the ASI axes).

    Returns
    -------
    float
        The nearest supported speed not exceeding the request, or the minimum
        supported speed when the request is below the adapter's range.
    """
    if prop.hasLimits():
        lower, upper = prop.range()
        speed = min(max(speed, lower), upper)

    allowed = []
    for value in prop.allowedValues():
        try:
            allowed.append(float(value))
        except ValueError:
            continue
    if allowed:
        speed = max(
            (value for value in allowed if value <= speed), default=min(allowed)
        )
    return speed


def resolve_stage_scan_timing(
    mmc: CMMCorePlus,
    step_um: float,
    channel_count: int,
    exposure_ms: float,
) -> tuple[float, float]:
    """Resolve constant-speed stage sampling against the adapter's speed readback.

    The scan assumes an exposure-limited camera frame period. Probe the motor's
    supported speed, restore its previous setting, and adjust the camera exposure
    to match the requested displacement per complete channel cycle.

    Parameters
    ----------
    mmc : CMMCorePlus
        Core controlling the XY stage.
    step_um : float
        Requested displacement per channel cycle in micrometers.
    channel_count : int
        Camera exposures per cycle (a simultaneous laser pair counts once).
    exposure_ms : float
        Requested frame exposure in milliseconds.

    Returns
    -------
    tuple[float, float]
        Accepted scan speed in mm/s and camera exposure in milliseconds, rounded
        to the precision used by the acquisition engine.

    Raises
    ------
    ValueError
        If the resulting speed or exposure cannot produce a positive scan step.
    """
    if (
        not isfinite(step_um)
        or not isfinite(exposure_ms)
        or step_um <= 0
        or channel_count <= 0
        or exposure_ms <= 0
    ):
        raise ValueError(
            "Stage scan requires positive step, exposure, and channel count"
        )

    # Micrometers per millisecond and millimeters per second have equal values.
    speed = step_um / (channel_count * exposure_ms)
    xy_stage = mmc.getXYStageDevice()
    property_name = XY_SPEED_PROPERTIES["x"]
    if mmc.hasProperty(xy_stage, property_name):
        prop = DeviceProperty(xy_stage, property_name, mmc)
        original_speed = mmc.getProperty(xy_stage, property_name)
        try:
            mmc.setProperty(xy_stage, property_name, constrain_stage_speed(prop, speed))
            mmc.waitForDevice(xy_stage)
            speed = float(mmc.getProperty(xy_stage, property_name))
        finally:
            mmc.setProperty(xy_stage, property_name, original_speed)
            mmc.waitForDevice(xy_stage)

    if not isfinite(speed) or speed <= 0:
        raise ValueError("Stage adapter returned an invalid scan speed")
    exposure_ms = round(step_um / (speed * channel_count), 2)
    if exposure_ms <= 0:
        raise ValueError("Stage scan exposure is below the camera command precision")
    return speed, exposure_ms
