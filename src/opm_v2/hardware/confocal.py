"""Rolling-shutter timing for one confocal OPM projection on an ORCA-Fusion BT."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

from opm_v2.hardware.camera import camera_roi_from_center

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
