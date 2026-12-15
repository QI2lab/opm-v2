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

    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ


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
UNITS = {
    f"{LINE} UNITS": "MICROSECONDS",
    "OUTPUT TRIGGER PERIOD UNITS": "MILLISECONDS",
    "OUTPUT TRIGGER DELAY UNITS": "MILLISECONDS",
}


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
    section = "confocal_ao" if ao else "confocal_live"
    settings = DEFAULT_CONFOCAL | acq.get(section, {})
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
    # Fusion BT rounds the standard Projection crop down to four-row blocks.
    scan_rows = 4 * (int(scan_um / pixel_um) // 4)
    padding = width + 2 * abs(offset)
    minimum = scan_rows + padding
    height = int(settings["roi_rows"]) or scan_rows + 8 * ceil(padding / 8)
    if not scan_rows or height % 4 or height < minimum:
        raise ValueError(
            f"Use Auto or a multiple of 4 with at least {minimum:g} ROI rows"
        )
    crop = acq["camera_roi"]
    x, y, w, h = camera_roi_from_center(
        (crop["center_x"], crop["center_y"]), (crop["crop_x"], height)
    )
    y -= y % 4
    if w <= 0 or min(x, y) < 0 or max(x + w, y + h) > 2304:
        raise ValueError(f"Confocal ROI {(x, y, w, h)} does not fit the sensor")
    line_us = 1000 * sweep_ms / h
    if not MIN_LINE_US <= line_us <= MAX_LINE_US or scan_rows * line_us < 200:
        raise ValueError(
            f"Use {MIN_LINE_US:g} to {MAX_LINE_US:g} µs per row and at least 0.2 ms per projection"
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


@contextmanager
def confocal_readout(
    core: CMMCorePlus, daq: OPMNIDAQ, plan: ConfocalTiming
) -> Iterator[ConfocalTiming]:
    """Disarm the DAQ around both changes of the Fusion BT timing output."""
    camera = core.getCameraDevice()
    if core.isSequenceRunning():
        raise RuntimeError("Stop the camera before changing light-sheet readout")
    if not core.hasProperty(camera, "SENSOR MODE"):
        raise RuntimeError(f"{camera} does not support light-sheet readout")
    if core.getProperty(camera, "SENSOR MODE") != "AREA":
        raise RuntimeError("Confocal projection must start from AREA sensor mode")

    def write(prop: str, value: str | float) -> str:
        core.setProperty(camera, prop, value)
        core.waitForDevice(camera)
        actual = core.getProperty(camera, prop)
        if isinstance(value, str) and actual != value:
            raise RuntimeError(f"{prop} read back {actual!r}, requested {value!r}")
        return actual

    # Switching to AREA alone leaves the programmable pulse enabled. Restore
    # the original units before their values and enable the output last.
    roi, exposure = tuple(core.getROI()), core.getExposure()
    triggers = dict(INTERNAL_TRIGGER_PROPERTIES)
    props = ("SENSOR MODE", *UNITS, PERIOD, DELAY, SOURCE, POLARITY, KIND, *triggers)
    saved = {p: core.getProperty(camera, p) for p in props}
    daq.reset_outputs()
    try:
        prepare_internal_snap(core, camera)
        # HamamatsuHam rejects clearROI in PROGRESSIVE mode.
        apply_camera_settings(core, camera, roi=plan.roi)
        write(KIND, "LOW")
        write("SENSOR MODE", "PROGRESSIVE")
        write("READOUT DIRECTION", DIRECTIONS[plan.direction])
        for prop, unit in UNITS.items():
            write(prop, unit)
        if tuple(core.getROI()) != plan.roi:
            raise RuntimeError(f"Confocal ROI {plan.roi} changed to {core.getROI()}")

        # The camera quantizes line time in steps of about 0.206 µs.
        line = float(write(LINE, plan.line_us))
        if not (line > 0 and abs(line - plan.line_us) <= 0.21):
            raise RuntimeError(f"Unexpected camera line interval {line} us")
        core.setExposure((plan.width_rows * line + EXPOSURE_OFFSET_US) / 1000)
        core.waitForDevice(camera)
        row_ms = core.getExposure()
        width = (row_ms * 1000 - EXPOSURE_OFFSET_US) / line
        if not abs(width - plan.width_rows) < 0.1:
            raise RuntimeError(
                f"Camera accepted a {width:.2f}-row slit, requested {plan.width_rows}"
            )

        write(POLARITY, "POSITIVE")
        write(KIND, "PROGRAMABLE")  # Adapter spelling.
        write(SOURCE, "VSYNC")
        requested = plan.delay_ms * line / plan.line_us
        gate = plan.scan_rows * line / 1000
        delay = float(write(DELAY, requested))
        period = float(write(PERIOD, gate))
        if not (abs(delay - requested) <= 0.0021 and abs(period - gate) <= 0.0021):
            raise RuntimeError(f"Unexpected TIMING 2 pulse {delay} ms + {period} ms")
        # Let the adapter's setup pulse fall before arming projection.
        sleep((row_ms + delay + period) / 1000 + 0.05)
        try:
            yield replace(
                plan, line_us=line, exposure_ms=row_ms, delay_ms=delay, gate_ms=period
            )
        finally:
            daq.reset_outputs()
    finally:
        if core.isSequenceRunning():
            core.stopSequenceAcquisition()
        core.clearCircularBuffer()
        for prop, value in saved.items():
            if core.getProperty(camera, prop) != value:
                write(prop, float(value) if prop in (PERIOD, DELAY) else value)
        apply_camera_settings(core, camera, roi=roi)
        core.setExposure(exposure)
        core.waitForDevice(camera)
