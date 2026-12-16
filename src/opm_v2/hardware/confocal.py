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
from opm_v2.hardware.OPMNIDAQ import DAQ_SAMPLE_RATE_HZ

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pymmcore_plus import CMMCorePlus

    from opm_v2.hardware.OPMNIDAQ import OPMNIDAQ


CONFOCAL = "confocal projection"
DEFAULT_CONFOCAL = {"width_rows": 32, "offset_rows": 0.0}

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
    """Requested projection field and the camera and galvo settings that cover it."""

    roi: tuple[int, int, int, int]
    width_rows: int
    offset_rows: float
    scan_rows: int
    projection_ms: float
    sweep_um: float
    line_us: float
    exposure_ms: float
    delay_ms: float
    gate_ms: float

    @property
    def image_rows(self) -> slice:
        """Return the same centered field as ordinary Projection."""
        start = (self.roi[3] - self.scan_rows) // 2
        return slice(start, start + self.scan_rows)


def plan_confocal(
    config: dict,
    scan_um: float,
    pixel_um: float,
    projection_ms: float,
    *,
    ao: bool = False,
) -> ConfocalTiming:
    """Match the rolling shutter to the standard projection's range and exposure."""
    acq = config["acq_config"]
    section = "confocal_ao" if ao else "confocal_live"
    settings = DEFAULT_CONFOCAL | acq.get(section, {})
    width = int(settings["width_rows"])
    offset = float(settings["offset_rows"])
    if width < 3 or width != settings["width_rows"] or not isfinite(offset):
        raise ValueError(
            "Confocal slit requires at least 3 whole rows and a finite offset"
        )
    if not all(isfinite(v) and v > 0 for v in (scan_um, pixel_um, projection_ms)):
        raise ValueError("Projection range, pixel size and exposure must be positive")
    # Fusion BT rounds the standard Projection crop down to four-row blocks.
    scan_rows = 4 * (int(scan_um / pixel_um) // 4)
    if not scan_rows:
        raise ValueError("Projection must cover at least four sensor rows")
    line_us = 1000 * projection_ms / scan_rows
    if not MIN_LINE_US <= line_us <= MAX_LINE_US or projection_ms < 0.2:
        raise ValueError(
            f"For {scan_um:g} µm use a projection exposure of "
            f"{max(0.2, MIN_LINE_US * scan_rows / 1000):.3f} to "
            f"{MAX_LINE_US * scan_rows / 1000:.3f} ms"
        )
    # VSYNC ends row zero's exposure. Start both galvos half a slit before
    # the field and finish half a slit past it, allowing either offset sign.
    # One extra line covers the camera's fractional-line exposure overhead.
    # A slit wider than the entire scan is the ordinary projection reference.
    half_slit = width / 2 + abs(offset)
    lead = ceil(half_slit) + 1 if width < scan_rows else 0
    # Round the gate up to a whole DAQ sample, keeping the scan speed fixed.
    samples_per_ms = DAQ_SAMPLE_RATE_HZ / 1000
    samples = ceil((scan_rows + 2 * lead) * projection_ms * samples_per_ms / scan_rows)
    gate_ms = samples / samples_per_ms
    margin = 4 * ceil((half_slit + lead) / 4)
    height = scan_rows + 2 * margin
    crop = acq["camera_roi"]
    x, y, w, h = camera_roi_from_center(
        (crop["center_x"], crop["center_y"]), (crop["crop_x"], height)
    )
    y -= y % 4
    if w <= 0 or min(x, y) < 0 or max(x + w, y + h) > 2304:
        raise ValueError("Projection, slit and offset do not fit the camera sensor")
    return ConfocalTiming(
        (x, y, w, h),
        width,
        offset,
        scan_rows,
        projection_ms,
        scan_um * gate_ms / projection_ms,
        line_us,
        (width * line_us + EXPOSURE_OFFSET_US) / 1000,
        (margin - lead - width / 2 + offset) * line_us / 1000,
        gate_ms,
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
        write("READOUT DIRECTION", "FORWARD")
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
        delay = float(write(DELAY, requested))
        period = float(write(PERIOD, plan.gate_ms))
        if not (
            abs(delay - requested) <= 0.0021 and abs(period - plan.gate_ms) <= 0.0021
        ):
            raise RuntimeError(f"Unexpected TIMING 2 pulse {delay} ms + {period} ms")
        field = plan.image_rows
        if plan.width_rows < plan.scan_rows and (
            field.start * line / 1000 - row_ms < delay
            or (field.stop - 1) * line / 1000 > delay + period
        ):
            raise RuntimeError("Camera timing clips the confocal projection field")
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
