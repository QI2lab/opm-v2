"""Rolling-shutter timing for one confocal OPM projection on an ORCA-Fusion BT."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import ceil, isfinite
from time import sleep
from typing import TYPE_CHECKING

from opm_v2.hardware.camera import (
    INTERNAL_TRIGGER_PROPERTIES,
    apply_camera_settings,
    camera_roi_from_center,
    prepare_internal_snap,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pymmcore_plus import CMMCorePlus


CONFOCAL = "confocal projection"
DIRECTIONS = {"Top to bottom": "FORWARD", "Bottom to top": "BACKWARD"}
DEFAULT_CONFOCAL = {
    "direction": "Top to bottom",
    "width_rows": 32,
    "roi_rows": 0,
    "sweep_ms": 300.0,
    "offset_rows": 0.0,
}

# C15440-20UP manual, sections 11-2-3 through 11-2-6. VSYNC marks the
# beginning of readout, when the first row has already finished exposing.
EXPOSURE_OFFSET_US = 3.029411
MIN_LINE_US = 4.867647
MAX_LINE_US = 963.8
LINE = "INTERNAL LINE INTERVAL"
KIND = "OUTPUT TRIGGER KIND[1]"  # TIMING 2 -> Dev1/PFI0
SOURCE = "OUTPUT TRIGGER SOURCE[1]"
POLARITY = "OUTPUT TRIGGER POLARITY[1]"
DELAY = "OUTPUT TRIGGER DELAY[1]"
PERIOD = "OUTPUT TRIGGER PERIOD[1]"


@dataclass(frozen=True)
class ConfocalTiming:
    """One ROI sweep, with sensor, slit and waveform times kept distinct."""

    roi: tuple[int, int, int, int]
    direction: str
    width_rows: int
    offset_rows: float
    scan_rows: int
    line_us: float
    exposure_ms: float
    delay_ms: float
    gate_ms: float

    @property
    def sweep_ms(self) -> float:
        """Time to read the entire camera ROI, including the margins."""
        return self.roi[3] * self.line_us / 1000

    @property
    def projection_ms(self) -> float:
        """Duration of the existing 10 kHz Projection ramp."""
        return round(self.gate_ms, 1)


def plan_confocal(
    config: dict, scan_um: float, pixel_um: float, *, ao: bool = False
) -> ConfocalTiming:
    """Resolve the same shutter geometry for Live and every AO schedule."""
    acq = config["acq_config"]
    settings = {
        **DEFAULT_CONFOCAL,
        **acq.get("confocal_ao" if ao else "confocal_live", {}),
    }
    direction = settings["direction"]
    width = int(settings["width_rows"])
    offset = float(settings["offset_rows"])
    sweep_ms = float(settings["sweep_ms"])
    if direction not in DIRECTIONS:
        raise ValueError(f"Invalid confocal readout direction {direction!r}")
    if ao and DIRECTIONS[direction] != "FORWARD":
        raise ValueError("Use Top to bottom for AO to match the projection sweep")
    if width < 3 or width != settings["width_rows"] or not isfinite(offset):
        raise ValueError(
            "Confocal slit requires at least 3 whole rows and a finite offset"
        )
    if not all(isfinite(v) and v > 0 for v in (scan_um, pixel_um, sweep_ms)):
        raise ValueError("Confocal range, pixel size and sweep time must be positive")
    # Match the AREA Projection subarray after the Fusion BT rounds down to
    # multiples of four. Equal margins preserve the same physical center.
    scan_rows = 4 * (int(scan_um / pixel_um) // 4)
    margin = 4 * ceil((width / 2 + abs(offset)) / 4)
    height = int(settings["roi_rows"]) or scan_rows + 2 * margin
    if scan_rows <= 0 or height % 4 or height < scan_rows + width + 2 * abs(offset):
        raise ValueError(
            f"Use Auto or a multiple of 4 with at least {scan_rows + width + 2 * abs(offset):g} ROI rows"
        )
    crop = acq["camera_roi"]
    x, y, w, h = camera_roi_from_center(
        (crop["center_x"], crop["center_y"]), (int(crop["crop_x"]), height)
    )
    y = 4 * (y // 4)
    if h <= width or w <= 0 or min(x, y) < 0 or max(x + w, y + h) > 2304:
        raise ValueError(
            f"Confocal sweep and slit do not fit the sensor ROI {(x, y, w, h)}"
        )
    line_us = 1000 * sweep_ms / h
    if not MIN_LINE_US <= line_us <= MAX_LINE_US:
        raise ValueError(
            f"For {h} rows, set ROI sweep between "
            f"{h * MIN_LINE_US / 1000:.4f} and {h * MAX_LINE_US / 1000:.4f} ms"
        )
    if scan_rows * line_us < 200:
        raise ValueError(
            "Use a slower sweep for at least two 10 kHz projection samples"
        )
    return ConfocalTiming(
        (x, y, w, h),
        direction,
        width,
        offset,
        scan_rows,
        line_us,
        (width * line_us + EXPOSURE_OFFSET_US) / 1000,
        ((h - scan_rows - width) / 2 + offset) * line_us / 1000,
        scan_rows * line_us / 1000,
    )


def _write(core: CMMCorePlus, camera: str, prop: str, value: str | float) -> str:
    """Wait for the camera and verify enumerated properties after every change."""
    core.setProperty(camera, prop, value)
    core.waitForDevice(camera)
    actual = core.getProperty(camera, prop)
    if isinstance(value, str) and actual != value:
        raise RuntimeError(f"{prop} read back {actual!r}, requested {value!r}")
    return actual


def _program_readout(
    core: CMMCorePlus, camera: str, plan: ConfocalTiming
) -> ConfocalTiming:
    """Program the rolling slit and use the measured row interval for the DAQ."""
    prepare_internal_snap(core, camera)
    # HamamatsuHam rejects clearROI in PROGRESSIVE mode.
    apply_camera_settings(core, camera, roi=plan.roi)
    for prop, value in (
        (KIND, "LOW"),
        ("SENSOR MODE", "PROGRESSIVE"),
        ("READOUT DIRECTION", DIRECTIONS[plan.direction]),
        (f"{LINE} UNITS", "MICROSECONDS"),
        ("OUTPUT TRIGGER PERIOD UNITS", "MILLISECONDS"),
        ("OUTPUT TRIGGER DELAY UNITS", "MILLISECONDS"),
    ):
        _write(core, camera, prop, value)
    if tuple(core.getROI()) != plan.roi:
        raise RuntimeError(f"Confocal ROI {plan.roi} was changed to {core.getROI()}")
    line_us = float(_write(core, camera, LINE, plan.line_us))
    # The adapter reports line time to 0.0001 us and the camera quantizes
    # in ~0.206 us steps. Reject stale or clamped intervals.
    if not (0 < line_us and abs(line_us - plan.line_us) <= 0.21):
        raise RuntimeError(f"Unexpected camera line interval {line_us} us")
    requested = (plan.width_rows * line_us + EXPOSURE_OFFSET_US) / 1000
    core.setExposure(requested)
    core.waitForDevice(camera)
    exposure = core.getExposure()
    width = (exposure * 1000 - EXPOSURE_OFFSET_US) / line_us
    if not abs(width - plan.width_rows) < 0.1:
        raise RuntimeError(
            f"Camera accepted a {width:.2f}-row slit, requested {plan.width_rows}"
        )
    _write(core, camera, POLARITY, "POSITIVE")
    # PROGRAMABLE is the spelling exposed by HamamatsuHam.
    _write(core, camera, KIND, "PROGRAMABLE")
    _write(core, camera, SOURCE, "VSYNC")
    # The pulse replaces the global exposure signal for ordinary Projection.
    requested_delay = plan.delay_ms * line_us / plan.line_us
    delay = float(_write(core, camera, DELAY, requested_delay))
    gate = plan.scan_rows * line_us / 1000
    actual_gate = float(_write(core, camera, PERIOD, gate))
    if not (
        abs(delay - requested_delay) <= 0.0021
        and actual_gate > 0
        and abs(actual_gate - gate) <= 0.0021
    ):
        raise RuntimeError(f"Unexpected TIMING 2 pulse {delay} ms + {actual_gate} ms")
    # HamamatsuHam emits one setup pulse even with acquisition stopped. On
    # PFI0 it rises one exposure + delay after the last write. Let it fall
    # with the DAQ disarmed, once per configuration, before any real snap.
    sleep((exposure + delay + actual_gate) / 1000 + 0.05)
    return replace(
        plan, line_us=line_us, exposure_ms=exposure, delay_ms=delay, gate_ms=actual_gate
    )


@contextmanager
def confocal_readout(
    core: CMMCorePlus, plan: ConfocalTiming
) -> Iterator[ConfocalTiming]:
    """Own a stopped camera until the caller has stopped its confocal DAQ tasks."""
    camera = core.getCameraDevice()
    if core.isSequenceRunning():
        raise RuntimeError("Stop the camera before changing light-sheet readout")
    if not core.hasProperty(camera, "SENSOR MODE"):
        raise RuntimeError(f"{camera} does not support light-sheet readout")
    if core.getProperty(camera, "SENSOR MODE") != "AREA":
        raise RuntimeError("Confocal projection must start from AREA sensor mode")
    roi, exposure = tuple(core.getROI()), core.getExposure()
    # Save the pulse in the original units. Switching back to AREA alone
    # leaves the programmable output enabled on the Fusion BT.
    props = (
        "SENSOR MODE",
        f"{LINE} UNITS",
        "OUTPUT TRIGGER PERIOD UNITS",
        "OUTPUT TRIGGER DELAY UNITS",
        PERIOD,
        DELAY,
        SOURCE,
        POLARITY,
        KIND,
        *(prop for prop, _ in INTERNAL_TRIGGER_PROPERTIES),
    )
    saved = {p: core.getProperty(camera, p) for p in props}
    try:
        yield _program_readout(core, camera, plan)
    finally:
        if core.isSequenceRunning():
            core.stopSequenceAcquisition()
        core.clearCircularBuffer()
        for prop, value in saved.items():
            if core.getProperty(camera, prop) != value:
                _write(
                    core,
                    camera,
                    prop,
                    float(value) if prop in (PERIOD, DELAY) else value,
                )
        apply_camera_settings(core, camera, roi=roi)
        core.setExposure(exposure)
        core.waitForDevice(camera)
