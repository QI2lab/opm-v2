"""Landmark assertions for the shared simulated specimen and optics."""

import numpy as np
from scipy import ndimage as ndi

from opm_v2.simulation.optics import FluorescentBeads as FluorescentBeads
from opm_v2.simulation.optics import ObliqueCamera as ObliqueCamera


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
