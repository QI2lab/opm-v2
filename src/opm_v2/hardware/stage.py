"""Shared ASI stage adapter settings."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymmcore_plus.core import DeviceProperty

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
