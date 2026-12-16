"""A fixed fluorescent bead phantom and an oblique-plane camera model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from opm_v2.simulation.microscope import FrameState


@dataclass(frozen=True)
class FluorescentBeads:
    """Fixed stage-world XY, laboratory Z (um), and full-power emission rates."""

    xyz_um: np.ndarray
    spectra: np.ndarray
    lateral_sigma_um: float = 0.55
    sheet_sigma_um: float = 0.6


@dataclass(frozen=True)
class ObliqueCamera:
    """Camera calibration, independent of planned events and output metadata."""

    pixel_size_um: float
    angle_deg: float
    sensor_center: tuple[float, float]
    reference_z_um: float
    depth_sign: float = 1.0
    lateral_sign: float = 1.0
    mirror_sign: float = 1.0
    offset_adu: float = 100.0

    def image(
        self,
        sample: FluorescentBeads,
        state: FrameState,
        galvo_um: np.ndarray,
        blur: float,
    ) -> np.ndarray:
        """Integrate Gaussian fluorescence over the illuminated oblique planes.

        The sheet has finite thickness and the detector has a lateral PSF.
        During an exposure the stage or image galvo moves the sheet; the
        projection galvo shifts its image in the detector plane. Bead positions
        remain fixed in the specimen, including across tiles, depths and colors.
        """
        theta = np.deg2rad(self.angle_deg)
        sine, cosine = np.sin(theta), np.cos(theta)
        x, y, z = state.xyz_um
        depth = -self.depth_sign * (z - self.reference_z_um)
        origin = np.array([x + depth * cosine / sine, y, depth])
        dx, dy, dz = (sample.xyz_um - origin).T

        # Camera rows increase opposite physical stage X at the instrument's
        # positive XY orientation. Galvo calibration is in camera-scan units.
        scan_sign = -self.lateral_sign
        # Integrate a moving stage across the exposure, or use the actual
        # internally clocked projection ramp (with its reset excluded).
        if state.slit_rows is not None:
            # Integrate at row resolution, independent of the DAC oversampling.
            count = state.scan_rows
            galvo_um = galvo_um[np.arange(count) * len(galvo_um) // count]
        sheet = galvo_um[:, 0] * self.mirror_sign
        projection = galvo_um[:, 1] * self.mirror_sign
        if state.travel_um:
            sheet = sheet + scan_sign * state.travel_um * (np.arange(5) + 0.5) / 5
        relative_x = scan_sign * dx[:, None] - sheet
        normal = relative_x * sine - dz[:, None] * cosine
        row = (relative_x - projection) * cosine + dz[:, None] * sine

        roi_x, roi_y, width, height = state.roi
        center_x, center_y = self.sensor_center
        u = (roi_x + np.arange(width) - center_x) * self.pixel_size_um
        v = (roi_y + np.arange(height) - center_y) * self.pixel_size_um
        sigma = sample.lateral_sigma_um * (1 + blur)
        column_psf = np.exp(-0.5 * ((u - dy[:, None] * self.lateral_sign) / sigma) ** 2)
        sheet_psf = np.exp(-0.5 * (normal / sample.sheet_sigma_um) ** 2)
        row_psf = np.exp(-0.5 * ((v - row[..., None]) / sigma) ** 2)
        if state.slit_rows is not None:
            rows = np.arange(height)
            if state.reverse:
                rows = rows[::-1]
            distance = rows[None, :] - (
                np.arange(len(sheet))[:, None] + state.delay_rows
            )
            row_psf *= (distance >= 0) & (distance < state.slit_rows)
            row_psf *= len(sheet) / state.slit_rows
        illuminated_rows = np.mean(sheet_psf[..., None] * row_psf, axis=1)
        dose = state.exposure_ms * (state.powers * state.clock.rising[:5]) / 100
        brightness = (sample.spectra @ dose) / (1 + blur) ** 2
        image = self.offset_adu + (illuminated_rows.T * brightness) @ column_psf
        return np.clip(image, 0, 65535).astype(np.uint16)
