"""A fixed fluorescent bead phantom and an oblique-plane camera model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

if TYPE_CHECKING:
    from tests._simulated_opm import FrameState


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
        illuminated_rows = np.mean(sheet_psf[..., None] * row_psf, axis=1)
        dose = state.exposure_ms * (state.powers * state.clock.rising[:5]) / 100
        brightness = (sample.spectra @ dose) / (1 + blur) ** 2
        image = self.offset_adu + (illuminated_rows.T * brightness) @ column_psf
        return np.clip(image, 0, 65535).astype(np.uint16)


def assert_landmarks(image, coordinates, expected, *, tolerance_um=1.0):
    """Recover every isolated fluorescent object, with no missing or extra peaks."""
    peaks = (image == ndi.maximum_filter(image, size=5)) & (image > 0.25 * image.max())
    labels, count = ndi.label(peaks)
    assert count == len(expected)
    centers = np.array(ndi.center_of_mass(image, labels, list(range(1, count + 1))))
    recovered = np.stack(
        [ndi.map_coordinates(axis, centers.T, order=1) for axis in coordinates], axis=1
    )
    distances = np.linalg.norm(recovered[:, None] - expected[None], axis=2)
    assert distances.min(axis=0).max() <= tolerance_um, (recovered, expected)
    assert distances.min(axis=1).max() <= tolerance_um, (recovered, expected)
