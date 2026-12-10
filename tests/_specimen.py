"""Landmark assertions for the shared simulated specimen and optics."""

import numpy as np
from scipy import ndimage as ndi

from opm_v2.simulation.optics import FluorescentBeads as FluorescentBeads
from opm_v2.simulation.optics import ObliqueCamera as ObliqueCamera


def grid_phantom(physical_xyz, reference_z_um, *, angle_deg=30.0):
    """Place fixed fluorescent targets at independent physical grid coordinates."""
    xyz = np.array(physical_xyz, dtype=float)
    xyz[:, 2] = reference_z_um - xyz[:, 2]
    xyz[:, 0] += xyz[:, 2] / np.tan(np.deg2rad(angle_deg))
    return FluorescentBeads(xyz, np.full((len(xyz), 5), 2000.0))


def set_grid_aberration(devices, physical_xyz):
    """Give each physical target a different defocus optimum in actuator space."""
    xyz = np.asarray(physical_xyz)
    amplitudes = np.linspace(-0.35, 0.35, len(xyz))
    flat = devices.drivers.mirror.system_flat.copy()

    def target(position):
        index = np.argmin(np.sum((xyz - position) ** 2, axis=1))
        voltage = flat.copy()
        voltage[2] += amplitudes[index] * 0.01
        return voltage

    devices.wavefront_target = target
    devices.core.setPosition(devices.o3, devices.focus_um)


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
