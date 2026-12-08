"""Camera ROI and Hamamatsu trigger settings shared by OPM acquisitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from opm_v2.engine.debug_printing import info

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray
    from pymmcore_plus import CMMCorePlus

INTERNAL_TRIGGER_PROPERTIES = (
    ("Trigger", "NORMAL"),
    ("TriggerPolarity", "POSITIVE"),
    ("TRIGGER SOURCE", "INTERNAL"),
)
STAGE_TRIGGER_PROPERTIES = (
    ("Trigger", "START"),
    ("TriggerPolarity", "POSITIVE"),
    ("TRIGGER SOURCE", "EXTERNAL"),
)


def camera_roi_from_center(center: Sequence[float], crop: Sequence[float]) -> list[int]:
    """Return the integer camera ROI as x, y, width, height."""
    return [
        int(center[0] - crop[0] // 2),
        int(center[1] - crop[1] // 2),
        int(crop[0]),
        int(crop[1]),
    ]


def prepare_internal_snap(mmc: CMMCorePlus, camera: str | None = None) -> None:
    """Stop streaming, restore supported internal triggers, and clear the buffer."""
    camera = camera or mmc.getCameraDevice()
    if not camera:
        raise RuntimeError("No active camera is configured for an internal snap")
    if mmc.isSequenceRunning():
        mmc.stopSequenceAcquisition()
    for prop, value in INTERNAL_TRIGGER_PROPERTIES:
        if mmc.hasProperty(camera, prop):
            allowed = mmc.getAllowedPropertyValues(camera, prop)
            if not allowed or value in allowed:
                mmc.setProperty(camera, prop, value)
                mmc.waitForDevice(camera)
    mmc.clearCircularBuffer()


def snap_with_recovery(
    mmc: CMMCorePlus,
    recover: Callable[[Exception], None] | None,
    *,
    label: str,
) -> NDArray:
    """Snap once, allowing one caller-specific camera recovery and retry."""
    try:
        return mmc.snap()
    except (RuntimeError, TimeoutError) as exc:
        if recover is None:
            raise
        recover(exc)
    try:
        image = mmc.snap()
    except (RuntimeError, TimeoutError) as exc:
        raise RuntimeError(
            f"{label} camera snap failed after one recovery attempt"
        ) from exc
    info(f"{label.upper()} CAMERA RECOVERED", "Snap received after one retry")
    return image
